"""Prepare a grouped training-only development set and score locked checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Sample:
    path: Path
    label: int
    digest: str


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_samples(manifest: Path) -> list[Sample]:
    samples = []
    for line in manifest.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            name, label = line.rsplit("\t", 1)
            path = Path(name)
            samples.append(Sample(path, int(label), file_digest(path)))
    return samples


def grouped_dev_split(
    rows: list[Sample], dev_per_class: int, seed: int
) -> tuple[list[Sample], list[Sample]]:
    """Reserve whole unique-content groups, never holding out conflicting labels."""
    if dev_per_class < 1:
        raise ValueError("dev_per_class must be positive")
    groups = defaultdict(set)
    for row in rows:
        groups[row.digest].add(row.label)
    by_label = defaultdict(list)
    for digest, labels in groups.items():
        if len(labels) == 1:
            by_label[next(iter(labels))].append(digest)
    rng = random.Random(seed)
    held_out = set()
    for label in sorted({row.label for row in rows}):
        groups_for_label = sorted(by_label[label])
        if len(groups_for_label) <= dev_per_class:
            raise ValueError(f"Not enough groups for class {label}")
        held_out.update(rng.sample(groups_for_label, dev_per_class))
    return (
        [row for row in rows if row.digest not in held_out],
        [row for row in rows if row.digest in held_out],
    )


def independent_by_content(train: list[Sample], evaluation: list[Sample]) -> list[Sample]:
    """Remove train overlaps and ambiguous evaluation duplicates; keep one per group."""
    seen = {row.digest for row in train}
    labels = defaultdict(set)
    for row in evaluation:
        labels[row.digest].add(row.label)
    result = []
    for row in evaluation:
        if row.digest not in seen and len(labels[row.digest]) == 1:
            result.append(row)
            seen.add(row.digest)
    return result


def classification_metrics(labels: list[int], preds: list[int]) -> dict:
    if not labels or len(labels) != len(preds):
        raise ValueError("Need nonempty, aligned labels and predictions")
    labels_seen = sorted(set(labels) | set(preds))
    confusion = {label: dict.fromkeys(labels_seen, 0) for label in labels_seen}
    for truth, predicted in zip(labels, preds):
        confusion[truth][predicted] += 1
    correct = sum(confusion[c][c] for c in labels_seen)
    per_class = {}
    for c in sorted(set(labels)):
        tp = confusion[c][c]
        support = sum(confusion[c].values())
        predicted = sum(row[c] for row in confusion.values())
        per_class[c] = {"support": support, "recall": tp / support,
                        "f1": 2 * tp / (support + predicted)}
    return {"correct": correct, "total": len(labels), "accuracy": correct / len(labels),
            "macro_f1": sum(m["f1"] for m in per_class.values()) / len(per_class),
            "per_class": per_class, "confusion": confusion}


def write_manifest(path: Path, rows: list[Sample]) -> None:
    path.write_text("".join(f"{row.path.as_posix()}\t{row.label}\n" for row in rows),
                    encoding="utf-8")


def prepare(args: argparse.Namespace) -> None:
    train = read_samples(args.train)
    fit, dev = grouped_dev_split(train, args.per_class, args.seed)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    write_manifest(out / "fit.txt", fit)
    write_manifest(out / "dev.txt", dev)
    settings = {"source_manifest": str(args.train), "source_sha256": file_digest(args.train),
                "seed": args.seed, "dev_groups_per_class": args.per_class,
                "fit_samples": len(fit), "dev_samples": len(dev)}
    (out / "split.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(json.dumps(settings))


def score(args: argparse.Namespace) -> None:
    import numpy as np
    import paddle

    from optimization.train_eval import CLASS_NAMES, ImageDataset, build_model

    eval_samples = read_samples(args.evaluation)
    unique = independent_by_content(read_samples(args.train), eval_samples)
    paddle.set_device("gpu:0" if paddle.device.is_compiled_with_cuda() else "cpu")
    probs = []
    sources = []
    rows = [(sample.path, sample.label) for sample in eval_samples]
    for checkpoint in args.checkpoint:
        config = json.loads((checkpoint.parent / "config.json").read_text(encoding="utf-8"))
        dataset = ImageDataset(rows, "eval", aug=config["aug"],
                               use_imagenet_norm=config["model_name"] != "mycnn",
                               input_size=config["input_size"], resize_size=config["resize_size"])
        loader = paddle.io.DataLoader(dataset, batch_size=16, shuffle=False)
        model = build_model(config["model_name"], False, checkpoint.parent / ".paddle_cache")
        model.set_state_dict(paddle.load(str(checkpoint)))
        model.eval()
        with paddle.no_grad():
            probs.append(np.concatenate([
                paddle.nn.functional.softmax(model(images), axis=1).numpy()
                for images, _ in loader
            ]))
        sources.append({"checkpoint": str(checkpoint), "sha256": file_digest(checkpoint),
                        "config": config})
    predictions = np.mean(probs, axis=0).argmax(1).tolist()
    eligible = {sample.digest for sample in unique}
    indices = []
    for index, sample in enumerate(eval_samples):
        if sample.digest in eligible:
            indices.append(index)
            eligible.remove(sample.digest)
    report = {"train_sha256": file_digest(args.train), "eval_sha256": file_digest(args.evaluation),
              "sources": sources,
              "historical_eval": classification_metrics([s.label for s in eval_samples], predictions),
              "hash_filtered_eval": classification_metrics(
                  [eval_samples[i].label for i in indices], [predictions[i] for i in indices]),
              "rows": [{"path": str(s.path), "true": CLASS_NAMES[s.label],
                        "prediction": CLASS_NAMES[predictions[i]], "hash_filtered": i in indices}
                       for i, s in enumerate(eval_samples)]}
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, ensure_ascii=False)
    for key in ("historical_eval", "hash_filtered_eval"):
        m = report[key]
        print(f"{key}: {m['correct']}/{m['total']} ({m['accuracy']:.4%}), "
              f"macro_f1={m['macro_f1']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    split = sub.add_parser("prepare")
    split.add_argument("--train", type=Path, default=Path("train.txt"))
    split.add_argument("--per-class", type=int, default=4)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--output", type=Path, required=True)
    split.set_defaults(run=prepare)
    evaluator = sub.add_parser("score")
    evaluator.add_argument("--train", type=Path, default=Path("train.txt"))
    evaluator.add_argument("--evaluation", type=Path, default=Path("eval.txt"))
    evaluator.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    evaluator.add_argument("--output", type=Path, required=True)
    evaluator.set_defaults(run=score)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
