"""Usage example: classify one picture with the copied CNN (CPU by default)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import paddle
from PIL import Image

if __package__:
    from .optimization.train_eval import CLASS_NAMES, build_model, build_transform
else:
    from optimization.train_eval import CLASS_NAMES, build_model, build_transform

PACKAGE_DIR = Path(__file__).resolve().parent


class GemstoneClassifier:
    """Load once, then re-use for individual images."""

    def __init__(self, device: str = "cpu") -> None:
        paddle.set_device(device)
        config = json.loads((PACKAGE_DIR / "config.json").read_text(encoding="utf-8"))
        self._transform = build_transform(
            mode="eval",
            aug=config["aug"],
            use_imagenet_norm=True,
            input_size=config["input_size"],
            resize_size=config["resize_size"],
        )
        self._model = build_model(
            config["model_name"], pretrained=False, cache_dir=PACKAGE_DIR / ".paddle_cache"
        )
        state = paddle.load(str(PACKAGE_DIR / "best_model.pdparams"))
        missing, unexpected = self._model.set_state_dict(state)
        if missing or unexpected:
            raise RuntimeError(f"Incompatible checkpoint: missing={missing}, unexpected={unexpected}")
        self._model.eval()

    @paddle.no_grad()
    def predict(self, image: Image.Image, top_k: int = 3) -> list[dict[str, int | str | float]]:
        if not 1 <= top_k <= len(CLASS_NAMES):
            raise ValueError(f"top_k must be between 1 and {len(CLASS_NAMES)}")
        batch = self._transform(image.convert("RGB")).unsqueeze(0)
        probabilities = paddle.nn.functional.softmax(self._model(batch), axis=1)[0]
        scores, class_ids = paddle.topk(probabilities, k=top_k)
        return [
            {"class_id": i, "class_name": CLASS_NAMES[i], "score": score}
            for i, score in zip(class_ids.tolist(), scores.tolist())
        ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to a JPG, PNG or other Pillow-readable image")
    parser.add_argument("--top-k", type=int, default=3, help="Number of results (1-25)")
    parser.add_argument("--device", default="cpu", help="Paddle device (cpu or gpu:0)")
    args = parser.parse_args()
    if not 1 <= args.top_k <= len(CLASS_NAMES):
        parser.error(f"--top-k must be between 1 and {len(CLASS_NAMES)}")
    with Image.open(args.image) as image:
        predictions = GemstoneClassifier(device=args.device).predict(image, top_k=args.top_k)
    print(json.dumps(predictions, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
