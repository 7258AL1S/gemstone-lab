const MAX_UPLOAD_EDGE = 512;
const SMALL_IMAGE_BYTES = 64 * 1024;
const JPEG_QUALITY = 0.85;
const INVALID_IMAGE = '无法读取这张图片，请换一张 JPG、PNG 或 WEBP 图片。';
const ANIMATED_IMAGE = '请选择静态图片，不支持动画 PNG 或 WEBP。';

async function checkStaticImage(file: File) {
  const bytes = new DataView(await file.slice(0, 21).arrayBuffer());
  if (bytes.byteLength >= 3 && bytes.getUint16(0) === 0xffd8 && bytes.getUint8(2) === 0xff) return;
  if (bytes.byteLength >= 21 && bytes.getUint32(0) === 0x52494646 && bytes.getUint32(8) === 0x57454250) {
    // Animated WebP sets bit 1 in the VP8X flags byte.
    if (bytes.getUint32(12) === 0x56503858 && (bytes.getUint8(20) & 0x02)) throw new Error(ANIMATED_IMAGE);
    return;
  }
  if (bytes.byteLength >= 8 && bytes.getUint32(0) === 0x89504e47 && bytes.getUint32(4) === 0x0d0a1a0a) {
    // APNG declares its animation before the first IDAT image-data chunk.
    const png = new DataView(await file.arrayBuffer());
    for (let offset = 8; offset + 12 <= png.byteLength;) {
      const type = png.getUint32(offset + 4);
      if (type === 0x6163544c) throw new Error(ANIMATED_IMAGE); // acTL
      if (type === 0x49444154) return; // IDAT
      offset += 12 + png.getUint32(offset);
    }
  }
  throw new Error(INVALID_IMAGE);
}

export async function prepareUpload(file: File): Promise<File> {
  await checkStaticImage(file);
  const url = URL.createObjectURL(file);
  const image = new Image();
  try {
    image.src = url;
    await image.decode().catch(() => { throw new Error(INVALID_IMAGE); });
    const { naturalWidth: width, naturalHeight: height } = image;
    const longEdge = Math.max(width, height);
    if (!width || !height) throw new Error(INVALID_IMAGE);
    if (longEdge <= MAX_UPLOAD_EDGE && file.size <= SMALL_IMAGE_BYTES) return file;

    const scale = Math.min(1, MAX_UPLOAD_EDGE / longEdge);
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(width * scale));
    canvas.height = Math.max(1, Math.round(height * scale));
    const context = canvas.getContext('2d', { alpha: false });
    const compressionError = '无法压缩这张图片，请换一张图片重试。';
    if (!context) throw new Error(compressionError);
    // JPEG has no transparency; match the page's light background.
    context.fillStyle = '#fff';
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.imageSmoothingQuality = 'high';
    context.drawImage(image, 0, 0, canvas.width, canvas.height);
    const jpeg = await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob((blob) => {
        if (blob?.type === 'image/jpeg' && blob.size > 0) resolve(blob);
        else reject(new Error(compressionError));
      }, 'image/jpeg', JPEG_QUALITY);
    });
    if (scale === 1 && jpeg.size >= file.size) return file;
    const name = file.name.replace(/\.[^.]*$/, '') || 'image';
    return new File([jpeg], `${name}.jpg`, { type: 'image/jpeg' });
  } finally {
    URL.revokeObjectURL(url);
  }
}
