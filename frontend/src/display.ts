export function formatProbability(value: number) {
  const percent = value * 100;
  if (percent > 0 && percent < 0.01) return '<0.01%';
  if (percent > 99.99 && percent < 100) return '>99.99%';
  return `${percent.toFixed(2)}%`;
}

export function validateFile(file: File, maxBytes: number, formats: readonly string[]) {
  if (!file.size) return '图片文件是空的，请重新选择。';
  if (file.size > maxBytes) return `图片不能超过 ${maxBytes / 1024 ** 2} MB。`;
  const extension = file.name.split('.').pop()?.toUpperCase();
  if (!extension || !formats.includes(extension === 'JPG' ? 'JPEG' : extension)) {
    return '请选择 JPG、JPEG、PNG 或 WEBP 图片。';
  }
  return null;
}
