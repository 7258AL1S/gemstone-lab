"""Train and evaluate a CNN on the gemstone dataset.

This script is intentionally self-contained.  It keeps the original project
files intact and writes all experiment artifacts under a caller-provided
``output_dir``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import paddle
import paddle.nn as nn
import paddle.vision.models as vision_models
import paddle.vision.transforms as T
from paddle.io import Dataset
from PIL import Image, ImageOps


try:
    from optimization.feishu import send as feishu_send
except Exception:  # pragma: no cover - script can run without notifier
    feishu_send = None


CLASS_NAMES = [
    "Alexandrite",
    "Almandine",
    "Benitoite",
    "Beryl Golden",
    "Carnelian",
    "Cats Eye",
    "Danburite",
    "Diamond",
    "Emerald",
    "Fluorite",
    "Garnet Red",
    "Hessonite",
    "Iolite",
    "Jade",
    "Kunzite",
    "Labradorite",
    "Malachite",
    "Onyx Black",
    "Pearl",
    "Quartz Beer",
    "Rhodochrosite",
    "Sapphire Blue",
    "Tanzanite",
    "Variscite",
    "Zircon",
]


class MyCNN(nn.Layer):
    """Original VGG-style CNN kept for baseline/reference experiments."""

    def __init__(self, num_classes: int = 25):
        super().__init__()
        self.conv0a = nn.Conv2D(3, 64, 3, 1, 1)
        self.bn0a = nn.BatchNorm2D(64)
        self.conv0b = nn.Conv2D(64, 64, 3, 1, 1)
        self.bn0b = nn.BatchNorm2D(64)
        self.pool0 = nn.MaxPool2D(2, 2)

        self.conv1a = nn.Conv2D(64, 128, 3, 1, 1)
        self.bn1a = nn.BatchNorm2D(128)
        self.conv1b = nn.Conv2D(128, 128, 3, 1, 1)
        self.bn1b = nn.BatchNorm2D(128)
        self.pool1 = nn.MaxPool2D(2, 2)

        self.conv2a = nn.Conv2D(128, 256, 3, 1, 1)
        self.bn2a = nn.BatchNorm2D(256)
        self.conv2b = nn.Conv2D(256, 256, 3, 1, 1)
        self.bn2b = nn.BatchNorm2D(256)
        self.pool2 = nn.MaxPool2D(2, 2)

        self.conv3a = nn.Conv2D(256, 512, 3, 1, 1)
        self.bn3a = nn.BatchNorm2D(512)
        self.conv3b = nn.Conv2D(512, 512, 3, 1, 1)
        self.bn3b = nn.BatchNorm2D(512)
        self.pool3 = nn.MaxPool2D(2, 2)

        self.gap = nn.AdaptiveAvgPool2D(1)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = nn.functional.relu(self.bn0a(self.conv0a(x)))
        x = self.pool0(nn.functional.relu(self.bn0b(self.conv0b(x))))
        x = nn.functional.relu(self.bn1a(self.conv1a(x)))
        x = self.pool1(nn.functional.relu(self.bn1b(self.conv1b(x))))
        x = nn.functional.relu(self.bn2a(self.conv2a(x)))
        x = self.pool2(nn.functional.relu(self.bn2b(self.conv2b(x))))
        x = nn.functional.relu(self.bn3a(self.conv3a(x)))
        x = self.pool3(nn.functional.relu(self.bn3b(self.conv3b(x))))
        x = self.gap(x)
        x = paddle.reshape(x, [x.shape[0], -1])
        x = self.dropout(x)
        x = self.fc(x)
        return x


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    paddle.seed(seed)
    try:
        os.environ["PYTHONHASHSEED"] = str(seed)
    except Exception:
        pass


def parse_list(path: Path) -> list[tuple[Path, int]]:
    rows: list[tuple[Path, int]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        image_path, label = line.rsplit("\t", 1)
        rows.append((Path(image_path.replace("\\", "/")), int(label)))
    return rows


def balance_rows(rows: list[tuple[Path, int]], seed: int) -> list[tuple[Path, int]]:
    groups: dict[int, list[tuple[Path, int]]] = defaultdict(list)
    for row in rows:
        groups[row[1]].append(row)

    max_count = max(len(items) for items in groups.values())
    rng = random.Random(seed)
    balanced: list[tuple[Path, int]] = []
    for label in sorted(groups):
        items = groups[label]
        balanced.extend(items)
        extra_needed = max_count - len(items)
        if extra_needed > 0:
            balanced.extend(rng.choices(items, k=extra_needed))
    rng.shuffle(balanced)
    return balanced


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class RandomRotate90:
    """Randomly rotate by 0, 90, 180 or 270 degrees."""

    def __call__(self, image: Image.Image) -> Image.Image:
        angle = random.choice([0, 90, 180, 270])
        if angle:
            return image.rotate(angle)
        return image


class WholeImage:
    """Resize to fit the square canvas, padding with edge pixels only if needed."""

    def __init__(self, size: int, random_scale: bool = False):
        self.size = size
        self.random_scale = random_scale

    def __call__(self, image: Image.Image) -> Image.Image:
        bound = self.size
        if self.random_scale:
            bound = max(1, round(self.size * np.random.uniform(0.9, 1.0)))
        image = ImageOps.contain(image, (bound, bound), Image.Resampling.BILINEAR)
        dx, dy = self.size - image.width, self.size - image.height
        if not (dx or dy):
            return image
        padding = ((dy // 2, dy - dy // 2), (dx // 2, dx - dx // 2), (0, 0))
        return Image.fromarray(np.pad(np.asarray(image), padding, mode="edge"))


def build_transform(
    mode: str,
    aug: str,
    use_imagenet_norm: bool,
    input_size: int = 224,
    resize_size: int = 256,
):
    if aug in ("whole", "whole_scale"):
        random_scale = mode == "train" and aug == "whole_scale"
        transforms = [WholeImage(input_size, random_scale=random_scale)]
        if mode == "train":
            transforms.append(T.RandomHorizontalFlip())
        transforms.append(T.ToTensor())
        if use_imagenet_norm:
            transforms.append(T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
        return T.Compose(transforms)

    if mode == "eval":
        transforms = [T.Resize(resize_size), T.CenterCrop(input_size), T.ToTensor()]
        if use_imagenet_norm:
            transforms.append(T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
        return T.Compose(transforms)

    if aug == "flip_only":
        transforms = [
            T.Resize(resize_size),
            T.CenterCrop(input_size),
            T.RandomHorizontalFlip(),
        ]
    elif aug == "crop":
        transforms = [
            T.Resize(resize_size),
            T.RandomCrop(input_size),
            T.RandomHorizontalFlip(),
        ]
    elif aug == "mild":
        transforms = [
            T.Resize(resize_size),
            T.RandomCrop(input_size),
            T.RandomHorizontalFlip(),
            T.ColorJitter(0.05, 0.05, 0.05, 0.02),
        ]
    elif aug == "rot90":
        transforms = [
            T.Resize(resize_size),
            T.RandomCrop(input_size),
            RandomRotate90(),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
        ]
    elif aug == "none":
        transforms = [T.Resize(resize_size), T.CenterCrop(input_size)]
    else:
        raise ValueError(f"Unknown aug mode: {aug}")

    transforms.append(T.ToTensor())
    if use_imagenet_norm:
        transforms.append(T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return T.Compose(transforms)


class ImageDataset(Dataset):
    def __init__(
        self,
        rows: list[tuple[Path, int]],
        mode: str,
        aug: str = "crop",
        use_imagenet_norm: bool = True,
        input_size: int = 224,
        resize_size: int = 256,
    ):
        super().__init__()
        self.rows = rows
        self.transform = build_transform(
            mode, aug, use_imagenet_norm, input_size=input_size, resize_size=resize_size
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        image_path, label = self.rows[index]
        with Image.open(image_path) as image:
            if image.mode != "RGB":
                image = image.convert("RGB")
            image = self.transform(image)
        return image, np.array([label], dtype="int64")


class ResNeXtMultiscale(nn.Layer):
    """Pool stage 3 and stage 4 separately before learning the 25-class head."""

    def __init__(self, backbone: nn.Layer, num_classes: int = 25):
        super().__init__()
        self.backbone = backbone
        self.pool = nn.AdaptiveAvgPool2D(1)
        self.fc = nn.Linear(1024 + 2048, num_classes)

    def forward(self, images: paddle.Tensor) -> paddle.Tensor:
        b = self.backbone
        x = b.maxpool(b.relu(b.bn1(b.conv1(images))))
        stage3 = b.layer3(b.layer2(b.layer1(x)))
        stage4 = b.layer4(stage3)
        pooled = [paddle.flatten(self.pool(stage), start_axis=1) for stage in (stage3, stage4)]
        return self.fc(paddle.concat(pooled, axis=1))


def build_model(model_name: str, pretrained: bool, cache_dir: Path) -> nn.Layer:
    if model_name == "mycnn":
        return MyCNN(num_classes=25)

    if model_name == "convnext_tiny":
        if __package__:
            from .convnext import build_convnext_tiny
        else:
            from convnext import build_convnext_tiny
        return build_convnext_tiny(pretrained, cache_dir)

    # Round 9 dispatch start
    if model_name == "convnext_tiny_covariance":
        if __package__:
            from .local_covariance import ConvNeXtCovariance
        else:
            from local_covariance import ConvNeXtCovariance
        backbone = build_model("convnext_tiny", pretrained, cache_dir)
        return ConvNeXtCovariance(backbone, num_classes=25)
    # Round 9 dispatch end

    # Keep downloaded weights inside the repo to respect the user's file boundary.
    import paddle.utils.download as paddle_download

    paddle_download.WEIGHTS_HOME = str(cache_dir)

    if model_name == "resnext50_multiscale":
        backbone = vision_models.resnext50_32x4d(pretrained=pretrained)
        backbone.fc = nn.Identity()
        return ResNeXtMultiscale(backbone)

    model_fn = getattr(vision_models, model_name)
    try:
        return model_fn(pretrained=pretrained, num_classes=25)
    except TypeError:
        # Fallback for model builders that do not expose num_classes directly.
        model = model_fn(pretrained=pretrained)
        classifier = getattr(model, "fc", None) or getattr(model, "classifier", None)
        if classifier is None:
            raise RuntimeError(f"Cannot locate classifier head for {model_name}")
        in_features = classifier.weight.shape[1]
        new_classifier = nn.Linear(in_features, 25)
        if isinstance(classifier, nn.Sequential):
            classifier[-1] = new_classifier
        else:
            setattr(model, "fc", new_classifier)
        return model


def set_backbone_trainable(model: nn.Layer, trainable: bool) -> None:
    """Freeze/unfreeze the backbone while always leaving the classifier head trainable."""
    head_tokens = ("fc", "classifier", "_fc")
    for name, parameter in model.named_parameters():
        is_head = any(token in name for token in head_tokens)
        should_train = trainable or is_head
        parameter.trainable = should_train
        parameter.stop_gradient = not should_train


def set_backbone_lr_scale(model: nn.Layer, scale: float) -> None:
    """Scale non-head updates without splitting AdamW or global gradient clipping."""
    if not 0 < scale <= 1:
        raise ValueError("expected 0 < backbone LR scale <= 1")
    head = getattr(model, "head", None)
    if not isinstance(head, nn.Layer):
        raise ValueError("expected an explicit classifier at model.head")
    head_parameters = {id(p) for p in head.parameters()}
    for parameter in model.parameters():
        parameter.optimize_attr["learning_rate"] = 1.0 if id(parameter) in head_parameters else scale


def accuracy_from_logits(logits: paddle.Tensor, labels: paddle.Tensor) -> int:
    predictions = paddle.argmax(logits, axis=1)
    labels = labels.reshape([-1])
    return int(paddle.sum(paddle.cast(predictions == labels, "int64")).item())


def train_one_epoch(
    model: nn.Layer,
    loader: paddle.io.DataLoader,
    criterion: nn.Layer,
    optimizer: paddle.optimizer.Optimizer,
    label_smoothing: float = 0.0,
    num_classes: int = 25,
    class_weights: paddle.Tensor | None = None,
    *,
    epoch: int = 0,
    step_log: TextIO | None = None,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for step, (images, labels) in enumerate(loader):
        logits = model(images)
        if label_smoothing > 0:
            labels_flat = labels.reshape([-1])
            one_hot = paddle.nn.functional.one_hot(labels_flat, num_classes).astype("float32")
            smoothed = (1.0 - label_smoothing) * one_hot + label_smoothing / num_classes
            log_probs = paddle.nn.functional.log_softmax(logits, axis=1)
            per_sample_loss = -paddle.sum(smoothed * log_probs, axis=1)
            if class_weights is not None:
                per_sample_loss = per_sample_loss * class_weights[labels_flat]
            loss = paddle.mean(per_sample_loss)
        else:
            loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        optimizer.clear_grad()

        batch_size = images.shape[0]
        batch_loss = float(loss.item())
        batch_correct = accuracy_from_logits(logits, labels)
        total_loss += batch_loss * batch_size
        total_correct += batch_correct
        total_samples += batch_size
        if step_log is not None:
            step_log.write(json.dumps({"epoch": epoch, "step": step, "loss": batch_loss,
                                       "correct": batch_correct, "samples": batch_size}) + "\n")
    return total_loss / max(total_samples, 1), total_correct / max(total_samples, 1)


@paddle.no_grad()
def evaluate(
    model: nn.Layer,
    loader: paddle.io.DataLoader,
) -> tuple[float, dict[str, Any], float]:
    model.eval()
    total_correct = 0
    total_eval_loss = 0.0
    total_samples = 0
    per_class_correct: dict[int, int] = defaultdict(int)
    per_class_total: dict[int, int] = defaultdict(int)

    for images, labels in loader:
        logits = model(images)
        total_eval_loss += nn.functional.cross_entropy(logits, labels, reduction="sum").item()
        predictions = paddle.argmax(logits, axis=1)
        labels_flat = labels.reshape([-1])
        matches = predictions == labels_flat
        total_correct += int(paddle.sum(paddle.cast(matches, "int64")).item())
        total_samples += images.shape[0]

        for true, pred in zip(
            labels_flat.numpy().tolist(), predictions.numpy().tolist()
        ):
            per_class_total[true] += 1
            per_class_correct[true] += int(true == pred)

    per_class = {
        CLASS_NAMES[label]: round(
            per_class_correct[label] / max(per_class_total[label], 1), 4
        )
        for label in sorted(per_class_total)
    }
    return (total_correct / max(total_samples, 1), per_class,
            total_eval_loss / max(total_samples, 1))


def write_json_line(path: Path, data: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(data, ensure_ascii=False) + "\n")


def notify(message: str) -> None:
    if feishu_send is None:
        return
    try:
        result = feishu_send(message)
        code = result.get("code", result.get("StatusCode"))
        if code not in (0, None):
            print(f"[feishu] non-zero response: {result}")
    except Exception as exc:  # never fail training because of notifier
        print(f"[feishu] notify failed: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="resnet18")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--backbone_lr_scale", type=float, default=1.0,
                        help="ConvNeXt backbone multiplier relative to the head learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--optimizer", choices=["adam", "adamw"], default="adamw")
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--class_weight_mode", choices=["none", "balanced"], default="none")
    parser.add_argument(
        "--aug", choices=["flip_only", "crop", "mild", "rot90", "none", "whole", "whole_scale"],
        default="crop",
    )
    parser.add_argument("--balanced", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--input_size", type=int, default=224)
    parser.add_argument("--resize_size", type=int, default=256)
    parser.add_argument("--freeze_backbone_epochs", type=int, default=0)
    parser.add_argument("--unfreeze_lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_list", type=Path, default=Path("train.txt"))
    parser.add_argument("--eval_list", type=Path, default=Path("eval.txt"))
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--notify_every_minutes", type=float, default=15.0)
    parser.add_argument("--no_feishu", action="store_true")
    parser.add_argument("--no_validation", action="store_true",
                        help="Train to a locked final epoch without reading an evaluation list")
    parser.add_argument("--schedule_epochs", type=int,
                        help="Keep the longer cosine schedule when refitting")
    args = parser.parse_args()
    schedule_epochs = args.schedule_epochs if args.schedule_epochs is not None else args.epochs
    if not 0 < args.backbone_lr_scale <= 1:
        parser.error("expected 0 < --backbone_lr_scale <= 1")
    if args.backbone_lr_scale != 1 and (args.model_name != "convnext_tiny" or args.freeze_backbone_epochs):
        parser.error("scaled backbone LR requires convnext_tiny without backbone freezing")
    if not 1 <= args.epochs <= schedule_epochs:
        parser.error("expected 1 <= --epochs <= --schedule_epochs")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / ".paddle_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(args.seed)
    device = "gpu:0" if paddle.device.is_compiled_with_cuda() else "cpu"
    paddle.set_device(device)

    original_train_rows = parse_list(args.train_list)
    train_rows = original_train_rows
    eval_rows = [] if args.no_validation else parse_list(args.eval_list)
    if args.balanced:
        train_rows = balance_rows(train_rows, args.seed)

    use_imagenet_norm = args.model_name != "mycnn"
    train_dataset = ImageDataset(
        train_rows,
        "train",
        aug=args.aug,
        use_imagenet_norm=use_imagenet_norm,
        input_size=args.input_size,
        resize_size=args.resize_size,
    )
    eval_dataset = ImageDataset(
        eval_rows,
        "eval",
        aug=args.aug,
        use_imagenet_norm=use_imagenet_norm,
        input_size=args.input_size,
        resize_size=args.resize_size,
    )

    train_loader = paddle.io.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    eval_loader = None if args.no_validation else paddle.io.DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = build_model(args.model_name, args.pretrained, cache_dir)
    if args.backbone_lr_scale != 1:
        set_backbone_lr_scale(model, args.backbone_lr_scale)
    class_weights = None
    if args.class_weight_mode == "balanced":
        counts = np.bincount([label for _, label in original_train_rows], minlength=25)
        weights = counts.sum() / (25.0 * counts.astype("float32"))
        class_weights = paddle.to_tensor(weights, dtype="float32")
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    if args.freeze_backbone_epochs > 0:
        set_backbone_trainable(model, trainable=False)

    grad_clip = paddle.nn.ClipGradByGlobalNorm(clip_norm=args.grad_clip) if args.grad_clip > 0 else None
    optimizer_cls = (
        paddle.optimizer.AdamW if args.optimizer == "adamw" else paddle.optimizer.Adam
    )
    scheduler = paddle.optimizer.lr.CosineAnnealingDecay(
        learning_rate=args.lr,
        T_max=max(schedule_epochs - args.freeze_backbone_epochs, 1),
    )
    optimizer = optimizer_cls(
        learning_rate=scheduler,
        parameters=model.parameters(),
        weight_decay=args.weight_decay,
        grad_clip=grad_clip,
    )

    config = {
        "model_name": args.model_name,
        "pretrained": args.pretrained,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "optimizer": args.optimizer,
        "grad_clip": args.grad_clip,
        "label_smoothing": args.label_smoothing,
        "aug": args.aug,
        "balanced": args.balanced,
        "input_size": args.input_size,
        "resize_size": args.resize_size,
        "freeze_backbone_epochs": args.freeze_backbone_epochs,
        "unfreeze_lr": args.unfreeze_lr,
        "seed": args.seed,
        "device": device,
        "train_samples": len(train_rows),
        "eval_samples": len(eval_rows),
        "train_manifest": str(args.train_list),
        "eval_manifest": None if args.no_validation else str(args.eval_list),
        "schedule_epochs": schedule_epochs,
    }
    if args.backbone_lr_scale != 1:
        config["backbone_lr_scale"] = args.backbone_lr_scale
    metrics_path = output_dir / "metrics.jsonl"
    step_metrics_path = output_dir / "train_steps.jsonl"
    with (output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2)

    if not args.no_feishu:
        notify(
            "开始训练："
            f"{args.model_name} | epochs={args.epochs} | lr={args.lr} | "
            f"train={len(train_rows)} eval={len(eval_rows)} | device={device}"
        )

    best_acc = 0.0
    best_epoch = -1
    best_model_path = output_dir / "best_model.pdparams"
    last_model_path = output_dir / "last_model.pdparams"
    start_time = time.time()
    last_notify = time.monotonic()

    for epoch in range(args.epochs):
        if (
            args.freeze_backbone_epochs > 0
            and epoch == args.freeze_backbone_epochs
        ):
            set_backbone_trainable(model, trainable=True)
            scheduler = paddle.optimizer.lr.CosineAnnealingDecay(
                learning_rate=args.unfreeze_lr,
                T_max=max(schedule_epochs - args.freeze_backbone_epochs, 1),
            )
            optimizer = optimizer_cls(
                learning_rate=scheduler,
                parameters=model.parameters(),
                weight_decay=args.weight_decay,
                grad_clip=grad_clip,
            )

        epoch_start = time.time()
        with step_metrics_path.open("a", buffering=1, encoding="utf-8") as step_log:
            train_loss, train_acc = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                label_smoothing=args.label_smoothing,
                num_classes=25,
                class_weights=class_weights,
                epoch=epoch,
                step_log=step_log,
            )
        val_acc, _, val_loss = (
            evaluate(model, eval_loader) if eval_loader is not None else (None, {}, None)
        )
        current_lr = scheduler.get_lr() if hasattr(scheduler, "get_lr") else float(scheduler())
        scheduler.step()

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "eval_acc": round(val_acc, 6) if val_acc is not None else None,
            "eval_loss": round(val_loss, 6) if val_loss is not None else None,
            "lr": current_lr,
            "elapsed_epoch_s": round(time.time() - epoch_start, 2),
            "elapsed_total_s": round(time.time() - start_time, 2),
        }
        if val_acc is not None and (val_acc > best_acc or best_epoch == -1):
            best_acc = val_acc
            best_epoch = epoch
            paddle.save(model.state_dict(), str(best_model_path))
            record["best"] = True
        write_json_line(metrics_path, record)

        val_message = f"{val_acc:.4f}" if val_acc is not None else "disabled"
        print(
            f"epoch={epoch:02d} loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"eval_acc={val_message} best={best_acc:.4f}@{best_epoch} "
            f"lr={current_lr:.7f}"
        )

        now = time.monotonic()
        should_notify = (not args.no_feishu) and (
            record.get("best", False)
            or (now - last_notify) >= args.notify_every_minutes * 60
        )
        if should_notify:
            last_notify = now
            notify(
                f"epoch {epoch}/{args.epochs - 1} | eval_acc={val_message} | "
                f"best={best_acc:.4f}@{best_epoch} | train_acc={train_acc:.4f}"
            )

    paddle.save(model.state_dict(), str(last_model_path))

    if eval_loader is None:
        final_record = {"event": "final", "completed_epochs": args.epochs,
                        "checkpoint": last_model_path.name}
        write_json_line(metrics_path, final_record)
        with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
            json.dump({**config, **final_record}, handle, ensure_ascii=False, indent=2)
        print(f"FINAL refit_epochs={args.epochs} checkpoint={last_model_path.name}")
        return

    # Reload the best checkpoint and perform one final clean evaluation.
    best_state = paddle.load(str(best_model_path))
    model.set_state_dict(best_state)
    final_acc, final_per_class, final_eval_loss = evaluate(model, eval_loader)
    final_record = {
        "event": "final",
        "best_epoch": best_epoch,
        "best_eval_acc": round(final_acc, 6),
        "best_eval_loss": round(final_eval_loss, 6),
        "per_class_acc": final_per_class,
    }
    write_json_line(metrics_path, final_record)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump({**config, **final_record}, handle, ensure_ascii=False, indent=2)

    print(f"FINAL eval_acc={final_acc:.4f} best_epoch={best_epoch}")
    if not args.no_feishu:
        notify(
            f"训练完成：{args.model_name} | final_eval_acc={final_acc:.4f} | "
            f"best_epoch={best_epoch} | output={output_dir}"
        )


if __name__ == "__main__":
    main()
