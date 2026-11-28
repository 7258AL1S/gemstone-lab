"""Evaluate checkpoints, optionally with horizontal-flip TTA and ensembling."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import paddle
import paddle.nn as nn
import paddle.vision.transforms as T
from paddle.io import Dataset
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from optimization.train_eval import (
    CLASS_NAMES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_model,
    parse_list,
)


class EvalDataset(Dataset):
    def __init__(self, rows: list[tuple[Path, int]], normalize: bool = True):
        super().__init__()
        self.rows = rows
        transforms = [T.Resize(256), T.CenterCrop(224), T.ToTensor()]
        if normalize:
            transforms.append(T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
        self.transform = T.Compose(transforms)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        path, label = self.rows[index]
        with Image.open(path) as image:
            if image.mode != "RGB":
                image = image.convert("RGB")
            tensor = self.transform(image)
        return tensor, label


@paddle.no_grad()
def predict_dataset(
    model: nn.Layer,
    loader: paddle.io.DataLoader,
    tta_mode: str,
) -> tuple[list[int], list[int], np.ndarray]:
    model.eval()
    all_labels: list[int] = []
    all_preds: list[int] = []
    all_probs: list[np.ndarray] = []
    for images, labels in loader:
        if tta_mode == "none":
            probs = paddle.nn.functional.softmax(model(images), axis=1)
        elif tta_mode == "hflip":
            probs = paddle.nn.functional.softmax(model(images), axis=1)
            flipped = paddle.flip(images, axis=[3])
            probs = (
                probs + paddle.nn.functional.softmax(model(flipped), axis=1)
            ) / 2.0
        elif tta_mode == "rot90":
            probs = None
            for k in range(4):
                rotated = paddle.rot90(images, k=k, axes=[2, 3])
                current = paddle.nn.functional.softmax(model(rotated), axis=1)
                probs = current if probs is None else probs + current
            probs = probs / 4.0
        elif tta_mode == "full":
            probs = None
            for k in range(4):
                rotated = paddle.rot90(images, k=k, axes=[2, 3])
                current = paddle.nn.functional.softmax(model(rotated), axis=1)
                probs = current if probs is None else probs + current
                flipped = paddle.flip(rotated, axis=[3])
                current = paddle.nn.functional.softmax(model(flipped), axis=1)
                probs = probs + current
            probs = probs / 8.0
        else:
            raise ValueError(f"Unknown tta_mode: {tta_mode}")
        preds = paddle.argmax(probs, axis=1).numpy().tolist()
        labels_flat = labels
        all_labels.extend(labels_flat if isinstance(labels_flat, list) else labels_flat.tolist())
        all_preds.extend(preds)
        all_probs.append(probs.numpy())
    return all_labels, all_preds, np.concatenate(all_probs, axis=0)


def compute_metrics(labels: list[int], preds: list[int]) -> dict[str, Any]:
    correct = sum(a == b for a, b in zip(labels, preds))
    total = len(labels)
    per_class_correct: dict[int, int] = defaultdict(int)
    per_class_total: dict[int, int] = defaultdict(int)
    for true, pred in zip(labels, preds):
        per_class_total[true] += 1
        per_class_correct[true] += int(true == pred)
    return {
        "accuracy": correct / max(total, 1),
        "correct": correct,
        "total": total,
        "per_class": {
            CLASS_NAMES[label]: round(
                per_class_correct[label] / max(per_class_total[label], 1), 4
            )
            for label in sorted(per_class_total)
        },
        "errors": [
            {
                "index": i,
                "true": labels[i],
                "true_class": CLASS_NAMES[labels[i]],
                "pred": preds[i],
                "pred_class": CLASS_NAMES[preds[i]],
            }
            for i in range(total)
            if labels[i] != preds[i]
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", required=True, help="comma-separated checkpoint paths")
    parser.add_argument("--model_names", required=True, help="comma-separated model names matching checkpoints")
    parser.add_argument("--eval_list", type=Path, default=Path("eval.txt"))
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--tta_mode", choices=["none", "hflip", "rot90", "full"], default="hflip")
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()

    paddle.set_device("gpu:0" if paddle.device.is_compiled_with_cuda() else "cpu")
    rows = parse_list(args.eval_list)
    dataset = EvalDataset(rows, normalize=True)
    loader = paddle.io.DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    checkpoint_paths = [Path(p.strip()) for p in args.checkpoints.split(",")]
    model_names = [p.strip() for p in args.model_names.split(",")]
    if len(checkpoint_paths) != len(model_names):
        raise ValueError("--checkpoints and --model_names must have the same length")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    models: list[nn.Layer] = []
    model_metrics = {}
    for name, checkpoint in zip(model_names, checkpoint_paths):
        model = build_model(name, pretrained=False, cache_dir=output_dir / ".cache")
        model.set_state_dict(paddle.load(str(checkpoint)))
        labels, preds, probs = predict_dataset(model, loader, args.tta_mode)
        metrics = compute_metrics(labels, preds)
        model_metrics[name] = {
            "checkpoint": str(checkpoint),
            **metrics,
        }
        models.append((name, model))
        print(f"{name}: {metrics['accuracy']:.4f} ({metrics['correct']}/{metrics['total']})")

    labels, _, probs_per_model = None, None, []
    for name, model in models:
        labels, preds, probs = predict_dataset(model, loader, args.tta_mode)
        probs_per_model.append(probs)
    ensemble_probs = np.mean(np.stack(probs_per_model, axis=0), axis=0)
    ensemble_preds = ensemble_probs.argmax(axis=1).tolist()
    ensemble_metrics = compute_metrics(labels or [], ensemble_preds)
    print(f"ensemble: {ensemble_metrics['accuracy']:.4f} ({ensemble_metrics['correct']}/{ensemble_metrics['total']})")

    result = {
        "tta_mode": args.tta_mode,
        "models": model_metrics,
        "ensemble": ensemble_metrics,
    }
    (output_dir / "ensemble_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
