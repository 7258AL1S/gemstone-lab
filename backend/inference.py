import logging
from time import perf_counter

from .settings import EXAMPLES_DIR, MODEL_DIR
from .uploads import read_image


logger = logging.getLogger(__name__)


class InferenceService:
    """Created and used on a single dedicated thread; the model package owns inference."""

    def __init__(self, device: str, labels: list[str], first_example: str | None):
        import paddle

        from CNN_Model.predict_example import CLASS_NAMES, GemstoneClassifier

        if list(CLASS_NAMES) != labels:
            raise RuntimeError("labels.json does not match the classifier class order")
        if device.startswith("gpu:"):
            index = int(device.split(":")[1])
            if not paddle.is_compiled_with_cuda() or index >= paddle.device.cuda.device_count():
                raise RuntimeError(
                    f"{device} unavailable: use the environment with paddlepaddle-gpu and a visible CUDA GPU. "
                    "For CPU-only debugging, explicitly set GEMSTONE_DEVICE=cpu."
                )
        self.classifier = GemstoneClassifier(device=device)
        self.device = paddle.get_device()
        if self.device != device:
            raise RuntimeError(f"Requested {device}, but Paddle selected {self.device}")
        from .image_checks import ImageChecks

        try:
            self.checks = ImageChecks(self.classifier._model)
        except Exception:
            self.checks = None
            logger.warning("Image checks unavailable; classification will continue", exc_info=True)
        sample = EXAMPLES_DIR / first_example if first_example else MODEL_DIR / "demo.png"
        self.predict(sample.read_bytes())  # Fail startup if a real forward pass cannot run.

    def predict(self, data: bytes) -> dict:
        with read_image(data) as image:
            first = "check_unavailable"
            if self.checks is not None:
                try:
                    first = self.checks.inspect(image)
                except Exception:
                    logger.warning("Pre-classification image check failed", exc_info=True)
            start = perf_counter()
            prediction = self.classifier.predict(image, top_k=5)
            elapsed = (perf_counter() - start) * 1000
            warning = first
            if first == "clear":
                try:
                    warning = self.checks.scope()
                except Exception:
                    warning = "check_unavailable"
                    logger.warning("Support-range image check failed", exc_info=True)
        top = [{"class_id": p["class_id"], "class_name": p["class_name"],
                "probability": p["score"]} for p in prediction]
        result = {"success": True, "predicted_class": top[0]["class_name"],
                "confidence": top[0]["probability"], "inference_time_ms": round(elapsed, 2),
                "device": self.device, "top5": top}
        if warning is not None:
            result["warning"] = warning
        return result
