import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.staticfiles import StaticFiles

from .funnel import FunnelMiddleware
from .inference import InferenceService
from .settings import (ARCHITECTURES, EXAMPLES_DIR, FORMATS, MAX_EDGE, MAX_FILE_BYTES,
                       MAX_PIXELS, MODEL_DIR, ROOT, example_catalog, funnel_host, read_json, requested_device, trusted_hosts)
from .uploads import read_upload

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    state = app.state
    state.labels = read_json(MODEL_DIR / "labels.json")
    state.config = read_json(MODEL_DIR / "config.json")
    state.examples = example_catalog(state.labels)
    state.predict_lock = asyncio.Lock()
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="gemstone") as executor:
        state.executor = executor
        state.model = await loop.run_in_executor(executor, InferenceService, requested_device(),
                                                 state.labels, next(iter(state.examples), None))
        logger.info("Gemstone model loaded and warmed up on %s (%d classes)",
                    state.model.device, len(state.labels))
        try:
            yield
        finally:
            state.model = None


app = FastAPI(title="Gemstone Lab", version="1.0.0", lifespan=lifespan)
if hostname := funnel_host():
    app.add_middleware(FunnelMiddleware, hostname=hostname)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=trusted_hosts())


@app.get("/api/health")
async def health(request: Request):
    state = request.app.state
    return {"status": "ok", "model_loaded": True, "device": state.model.device,
            "class_count": len(state.labels)}


@app.get("/api/model")
async def model_info(request: Request):
    state = request.app.state
    config = state.config
    return {"architecture": ARCHITECTURES.get(config["model_name"], config["model_name"]),
            "class_count": len(state.labels), "input_size": config["input_size"],
            "resize_size": config["resize_size"], "max_file_bytes": MAX_FILE_BYTES,
            "max_edge": MAX_EDGE, "max_pixels": MAX_PIXELS, "formats": FORMATS}


@app.get("/api/classes")
async def classes(request: Request):
    return {"classes": [{"class_id": i, "class_name": name}
                        for i, name in enumerate(request.app.state.labels)]}


@app.get("/api/examples")
async def examples(request: Request):
    return {"examples": list(request.app.state.examples.values())}


@app.get("/api/examples/images/{name}", response_class=FileResponse)
async def example_image(name: str, request: Request):
    if name not in request.app.state.examples:
        raise HTTPException(404, "未找到这张示例图片。")
    return FileResponse(EXAMPLES_DIR / name, media_type="image/jpeg",
                        headers={"X-Content-Type-Options": "nosniff"})


@app.post("/api/predict", openapi_extra={"requestBody": {"required": True, "content": {
    "multipart/form-data": {"schema": {"type": "object", "required": ["file"],
                                       "properties": {"file": {"type": "string", "format": "binary"}}}}
}}})
async def predict(request: Request):
    state = request.app.state
    if state.predict_lock.locked():
        raise HTTPException(503, "识别设备正忙，请稍后重试。", headers={"Retry-After": "1"})
    async with state.predict_lock:
        if request.scope.get('gemstone.public_funnel'):
            try:
                async with asyncio.timeout(30):
                    data = await read_upload(request)
            except TimeoutError as exc:
                raise HTTPException(408, "???????????") from exc
        else:
            data = await read_upload(request)
        future = asyncio.get_running_loop().run_in_executor(state.executor, state.model.predict, data)
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            # Keep the slot occupied until the GPU work completes even if the request is cancelled.
            try:
                await asyncio.shield(future)
            except Exception:
                logger.exception("Inference failed after request cancellation")
            raise
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Model inference failed")
            raise HTTPException(500, "识别暂时失败，请重试或查看本地服务日志。") from exc


# Register last so API routes and docs always take precedence.
frontend_dist = ROOT / "frontend" / "dist"
if (frontend_dist / "index.html").is_file():
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")
