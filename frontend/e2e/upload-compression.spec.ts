import { expect, test } from '@playwright/test';
import type { Page } from '@playwright/test';
import { readFileSync } from 'node:fs';

declare global { interface Window { sentImage?: File } }

async function postedFile(page: Page) {
  return page.evaluate(async () => {
    const file = window.sentImage;
    if (!file) throw new Error('Missing multipart image');
    return { name: file.name, type: file.type, size: file.size, bytes: [...new Uint8Array(await file.arrayBuffer())] };
  });
}

const emerald = readFileSync(new URL('../../examples/emerald.jpg', import.meta.url));

test.beforeEach(async ({ page }) => {
  // Chromium's network events omit binary form parts. Observe the FormData
  // passed to fetch and forward it unmodified to the real backend.
  await page.addInitScript(() => {
    const fetchOriginal = window.fetch;
    window.fetch = (input, init) => {
      if (input === '/api/predict' && init?.body instanceof FormData) {
        const file = init.body.get('file');
        if (file instanceof File) window.sentImage = file;
      }
      return fetchOriginal(input, init);
    };
  });
  await page.goto('/');
  await expect(page.getByText('本地模型已就绪')).toBeVisible();
});

test('large upload shrinks to 512 px before reaching the real GPU API; preview stays original', async ({ page }, info) => {
  const dataURL = await page.evaluate(async (bytes) => {
    const source = await createImageBitmap(new Blob([new Uint8Array(bytes)], { type: 'image/jpeg' }));
    const canvas = document.createElement('canvas');
    canvas.width = 2400;
    canvas.height = 1600;
    canvas.getContext('2d')!.drawImage(source, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL('image/png');
  }, [...emerald]);
  const original = Buffer.from(dataURL.split(',')[1], 'base64');
  await page.locator('input[type=file]').setInputFiles({ name: 'camera.png', mimeType: 'image/png', buffer: original });
  const preview = page.getByAltText('待识别图片预览');
  expect(await preview.evaluate(async (image: HTMLImageElement) => { await image.decode(); return image.naturalWidth; })).toBe(2400);

  const response = page.waitForResponse((res) => res.url().endsWith('/api/predict'));
  const identify = page.getByRole('button', { name: '开始识别' });
  if (info.project.name === 'mobile') await identify.tap(); else await identify.click();
  const result = await response;
  const sent = await postedFile(page);
  expect(sent.type).toBe('image/jpeg');
  expect(sent.name).toBe('camera.jpg');
  expect(sent.size).toBeLessThan(original.length / 3);
  const size = await page.evaluate(async (bytes) => {
    const bitmap = await createImageBitmap(new Blob([new Uint8Array(bytes)], { type: 'image/jpeg' }));
    return [bitmap.width, bitmap.height];
  }, sent.bytes);
  expect(size).toEqual([512, 341]);
  expect(result.ok()).toBe(true);
  expect(await result.json()).toMatchObject({ device: 'gpu:0' });
  await expect(page.getByRole('list', { name: 'Top 5 预测' }).getByRole('listitem')).toHaveCount(5);
  await expect(page.getByAltText('本次识别的原始图片')).toHaveAttribute('src', (await preview.getAttribute('src'))!);
});

test('small JPEG is not enlarged or sent with extra bytes', async ({ page }) => {
  await page.locator('input[type=file]').setInputFiles({ name: 'small.jpg', mimeType: 'image/jpeg', buffer: emerald });
  const pending = page.waitForResponse((res) => res.url().endsWith('/api/predict'));
  await page.getByRole('button', { name: '开始识别' }).click();
  const result = await pending;
  expect(result.ok()).toBe(true);
  expect(Buffer.from((await postedFile(page)).bytes)).toEqual(emerald);
});

test('selecting an example still sends the source bytes unchanged', async ({ page }) => {
  const quick = page.locator('.examples .example-grid');
  const more = quick.getByRole('button', { name: '更多实例图片', exact: true });
  await expect(more).toBeVisible();
  const emeraldTile = quick.getByRole('button', { name: 'Emerald', exact: true });
  if (await emeraldTile.count()) await emeraldTile.click();
  else {
    await more.click();
    await page.getByRole('dialog').getByRole('button', { name: 'Emerald', exact: true }).click();
  }
  const pending = page.waitForResponse((res) => res.url().endsWith('/api/predict'));
  await page.getByRole('button', { name: '开始识别' }).click();
  const result = await pending;
  expect(result.ok()).toBe(true);
  expect(Buffer.from((await postedFile(page)).bytes)).toEqual(emerald);
});

test('a vertical phone photo keeps its EXIF orientation after compression', async ({ page }) => {
  const dataURL = await page.evaluate(() => {
    const canvas = document.createElement('canvas');
    canvas.width = 900;
    canvas.height = 600;
    const context = canvas.getContext('2d')!;
    context.fillStyle = 'red';
    context.fillRect(0, 0, 450, 600);
    context.fillStyle = 'blue';
    context.fillRect(450, 0, 450, 600);
    return canvas.toDataURL('image/jpeg');
  });
  const jpeg = Buffer.from(dataURL.split(',')[1], 'base64');
  // EXIF APP1, orientation 6 = 90 degrees clockwise.
  const exif = Buffer.from('ffe1002245786966000049492a0008000000010012010300010000000600000000000000', 'hex');
  const original = Buffer.concat([jpeg.subarray(0, 2), exif, jpeg.subarray(2)]);
  await page.locator('input[type=file]').setInputFiles({ name: 'vertical.jpg', mimeType: 'image/jpeg', buffer: original });
  const pending = page.waitForResponse((response) => response.url().endsWith('/api/predict'));
  await page.getByRole('button', { name: '开始识别' }).click();
  expect((await pending).ok()).toBe(true);
  const sent = await postedFile(page);
  const output = await page.evaluate(async (bytes) => {
    const bitmap = await createImageBitmap(new Blob([new Uint8Array(bytes)], { type: 'image/jpeg' }));
    const canvas = document.createElement('canvas');
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const context = canvas.getContext('2d')!;
    context.drawImage(bitmap, 0, 0);
    const top = context.getImageData(100, 100, 1, 1).data;
    const bottom = context.getImageData(100, 400, 1, 1).data;
    return { size: [bitmap.width, bitmap.height], redOnTop: top[0] > top[2], blueOnBottom: bottom[2] > bottom[0] };
  }, sent.bytes);
  expect(output).toEqual({ size: [341, 512], redOnTop: true, blueOnBottom: true });
});

for (const [extension, encoded] of [
  ['png', 'iVBORw0KGgoAAAANSUhEUgAAAAQAAAAICAIAAABRUclSAAAACGFjVEwAAAACAAAAAPONk3AAAAAaZmNUTAAAAAAAAAAEAAAACAAAAAAAAAAAAAIABQAAXnuX6AAAABFJREFUeJxj/M+AAExIbCpzAGpBAQ+IhoXdAAAAGmZjVEwAAAABAAAABAAAAAgAAAAAAAAAAAACAAUAAMUIfTwAAAAXZmRBVAAAAAJ4nGNkYPjPAANMcBbVOQBoQwEPt+HBDgAAAABJRU5ErkJggg=='],
  ['webp', 'UklGRsQAAABXRUJQVlA4WAoAAAACAAAAAwAABwAAQU5JTQYAAAAAAAAAAABBTk1GSgAAAAAAAAAAAAMAAAcAAJABAAJWUDggMgAAADABAJ0BKgQACAABQCYloAADcAD+8ut///mwP/bz/wR6Af//0uD//pcH//S4P/SkAAAAQU5NRkYAAAAAAAAAAAADAAAHAACQAQAAVlA4IC4AAAA0AQCdASoEAAgAAAAmJaAAA3AA/vtV4///S4P/+lwf/9Lg/9Lg//rV5Vesq6AA'],
] as const) {
  test(`animated ${extension} is rejected before sending it`, async ({ page }) => {
    await page.locator('input[type=file]').setInputFiles({ name: `animated.${extension}`, mimeType: `image/${extension}`, buffer: Buffer.from(encoded, 'base64') });
    await page.getByRole('button', { name: '开始识别' }).click();
    await expect(page.getByRole('alert')).toHaveText('请选择静态图片，不支持动画 PNG 或 WEBP。');
    expect(await page.evaluate(() => window.sentImage)).toBeUndefined();
  });
}
