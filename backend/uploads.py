from collections.abc import AsyncIterator
from io import BytesIO

from fastapi import HTTPException, Request
from PIL import Image, UnidentifiedImageError
from python_multipart.multipart import parse_options_header
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from .settings import FORMATS, MAX_EDGE, MAX_FILE_BYTES, MAX_PIXELS, MAX_REQUEST_BYTES

TOO_LARGE = "图片不能超过 8 MB，请缩小文件后再试。"
FORM_ERROR = "请通过 file 字段提交一张图片。"
FORMAT_ERROR = "无法读取这张图片，请选择有效的 JPG、PNG 或 WEBP 文件。"
DIMENSION_ERROR = "图片尺寸过大，请将长边缩小至 6000 像素以内、总像素数降至 2000 万以内。"


class MemoryMultipartParser(MultiPartParser):
    # The request stream is capped before it reaches the parser; never spool an upload to disk.
    spool_max_size = MAX_REQUEST_BYTES


async def bounded_stream(request: Request) -> AsyncIterator[bytes]:
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > MAX_REQUEST_BYTES:
            raise HTTPException(413, TOO_LARGE)
        yield chunk


async def read_upload(request: Request) -> bytes:
    content_type, _ = parse_options_header(request.headers.get("content-type", ""))
    if content_type != b"multipart/form-data":
        raise HTTPException(415, FORM_ERROR)
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            size = int(content_length)
        except ValueError as exc:
            raise HTTPException(400, FORM_ERROR) from exc
        if size < 0:
            raise HTTPException(400, FORM_ERROR)
        if size > MAX_REQUEST_BYTES:
            raise HTTPException(413, TOO_LARGE)

    try:
        form = await MemoryMultipartParser(request.headers, bounded_stream(request),
                                           max_files=1, max_fields=0).parse()
    except MultiPartException as exc:
        raise HTTPException(400, FORM_ERROR) from exc

    try:
        file = form.get("file")
        if not isinstance(file, UploadFile):
            raise HTTPException(400, FORM_ERROR)
        if file.size is not None and file.size > MAX_FILE_BYTES:
            raise HTTPException(413, TOO_LARGE)
        data = await file.read(MAX_FILE_BYTES + 1)
        if not data:
            raise HTTPException(400, "图片文件是空的，请重新选择。")
        if len(data) > MAX_FILE_BYTES:
            raise HTTPException(413, TOO_LARGE)
        return data
    finally:
        await form.close()


def read_image(data: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(data), formats=FORMATS) as image:
            width, height = image.size
            if max(width, height) > MAX_EDGE or width * height > MAX_PIXELS:
                raise HTTPException(413, DIMENSION_ERROR)
            if getattr(image, "is_animated", False):
                raise HTTPException(415, "请选择静态图片，不支持动画 PNG 或 WEBP。")
            image.verify()
        image = Image.open(BytesIO(data), formats=FORMATS)
        try:
            image.load()
            return image
        except Exception:
            image.close()
            raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise HTTPException(413, DIMENSION_ERROR) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError) as exc:
        raise HTTPException(415, FORMAT_ERROR) from exc
