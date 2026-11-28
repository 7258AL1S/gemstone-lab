import { expect, test } from '@playwright/test';
import type { Page } from '@playwright/test';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const sample = fileURLToPath(new URL('../../examples/labradorite.jpg', import.meta.url));

const quickExamples = (page: Page) => page.locator('.examples .example-grid');
const moreExamples = (page: Page) => quickExamples(page).getByRole('button', { name: '更多实例图片', exact: true });

async function selectExample(page: Page, name: string, touch = false) {
  const activate = (button: ReturnType<Page['getByRole']>) => touch ? button.tap() : button.click();
  await expect(moreExamples(page)).toBeVisible();
  const quick = quickExamples(page).getByRole('button', { name, exact: true });
  if (await quick.count()) {
    await activate(quick);
    return;
  }
  await activate(moreExamples(page));
  await activate(page.getByRole('dialog').getByRole('button', { name, exact: true }));
}

async function detect(page: Page) {
  const pending = page.waitForResponse((response) => response.url().endsWith('/api/predict'));
  await page.getByRole('button', { name: '开始识别' }).click();
  return pending;
}

test.beforeEach(async ({ page }) => {
  await page.goto('/');
  await expect(page.getByText('本地模型已就绪')).toBeVisible();
  await expect(page.getByRole('button', { name: '开始识别' })).toBeDisabled();
});

test('select a real example and display the response from the GPU API', async ({ page }, testInfo) => {
  await selectExample(page, 'Emerald', testInfo.project.name === 'mobile');
  await expect(page.getByAltText('待识别图片预览')).toBeVisible();
  const response = await detect(page);
  expect(response.ok()).toBeTruthy();
  const data = await response.json();
  expect(data.device).toBe('gpu:0');
  await expect(page.getByRole('heading', { name: data.predicted_class, exact: true })).toBeVisible();
  await expect(page.getByRole('list', { name: 'Top 5 预测' }).getByRole('listitem')).toHaveCount(5);
  await expect(page.getByAltText('本次识别的原始图片')).toBeVisible();
  await expect(page.getByText(/推理耗时/)).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(await page.evaluate(() => innerWidth));
  const boxes = await page.locator('.panel').evaluateAll((nodes) => nodes.map((node) => {
    const { x, y, bottom } = node.getBoundingClientRect();
    return { x, y, bottom };
  }));
  if (testInfo.project.name === 'mobile') {
    expect(boxes[1].y).toBeGreaterThan(boxes[0].bottom);
    await expect(page.getByRole('heading', { name: '识别结果' })).toBeInViewport();
    await expect(page.getByText(/推理耗时/)).toBeInViewport();
  }
  else expect(boxes[1].x).toBeGreaterThan(boxes[0].x);
  await page.screenshot({ path: testInfo.outputPath('recognized.png'), fullPage: true });
});

test('tap the selected example again to clear it and its result', async ({ page }, info) => {
  const tiles = quickExamples(page).locator('button[aria-pressed]');
  await expect(tiles).toHaveCount(4);
  const first = tiles.nth(0);
  const second = tiles.nth(1);
  const activate = (button: typeof first) => info.project.name === 'mobile' ? button.tap() : button.click();

  await activate(first);
  await expect(first).toHaveAttribute('aria-pressed', 'true');
  await activate(second);
  await expect(second).toHaveAttribute('aria-pressed', 'true');
  await expect(first).toHaveAttribute('aria-pressed', 'false');
  await expect(page.getByAltText('待识别图片预览')).toBeVisible();
  expect((await detect(page)).ok()).toBeTruthy();
  const ranking = page.getByRole('list', { name: 'Top 5 预测' });
  await expect(ranking).toBeVisible();

  await activate(second);
  await expect(second).toHaveAttribute('aria-pressed', 'false');
  await expect(page.getByAltText('待识别图片预览')).toHaveCount(0);
  await expect(ranking).toHaveCount(0);
  await expect(page.getByRole('button', { name: '开始识别' })).toBeDisabled();

  await activate(second);
  await expect(second).toHaveAttribute('aria-pressed', 'true');
  await expect(page.getByRole('button', { name: '开始识别' })).toBeEnabled();
});

test('upload, preview, replace and clear a local file; reject a corrupt file', async ({ page }, info) => {
  const upload = page.getByRole('button', { name: /点击上传图片/ });
  const hint = '请选择主体清晰、构图居中的宝石图片。';
  await expect(upload.getByText(hint, { exact: true })).toBeVisible();
  await expect(upload).toHaveAccessibleDescription(hint);
  const chooser = page.waitForEvent('filechooser');
  await upload.click();
  await (await chooser).setFiles(sample);
  await expect(page.getByAltText('待识别图片预览')).toBeVisible();
  expect(await page.getByAltText('待识别图片预览').evaluate((image: HTMLImageElement) => image.decode().then(() => image.naturalWidth))).toBeGreaterThan(0);
  const response = await detect(page);
  expect(response.ok()).toBeTruthy();
  await expect(page.getByRole('heading', { name: 'Labradorite', exact: true })).toBeVisible();
  const replacement = page.waitForEvent('filechooser');
  await page.getByRole('button', { name: '更换' }).click();
  await (await replacement).setFiles({ name: 'broken.jpg', mimeType: 'image/jpeg', buffer: Buffer.from('not a picture') });
  let sent = false;
  await page.route('**/api/predict', (route) => { sent = true; return route.abort(); });
  await page.getByRole('button', { name: '开始识别' }).click();
  const errorArea = info.project.name === 'mobile'
    ? page.getByRole('region', { name: '识别结果' }) : page.locator('.input');
  await expect(errorArea.getByRole('alert')).toContainText('无法读取这张图片');
  expect(sent).toBe(false);
  await page.getByRole('button', { name: '删除已选图片' }).click();
  await expect(page.getByRole('button', { name: '开始识别' })).toBeDisabled();
  await expect(page.getByRole('heading', { name: '等待识别' })).toBeVisible();
});

test('drop an actual sample image into the upload area', async ({ page }, info) => {
  test.skip(info.project.name === 'mobile', 'Desktop drag and drop');
  const files = await page.evaluateHandle((bytes) => {
    const transfer = new DataTransfer();
    transfer.items.add(new File([new Uint8Array(bytes)], 'drop.jpg', { type: 'image/jpeg' }));
    return transfer;
  }, [...readFileSync(sample)]);
  await page.locator('.image-area').dispatchEvent('drop', { dataTransfer: files });
  await expect(page.getByAltText('待识别图片预览')).toBeVisible();
  expect((await detect(page)).ok()).toBeTruthy();
});

async function watchScroll(page: Page) {
  const button = page.getByRole('button', { name: '开始识别' });
  await button.scrollIntoViewIfNeeded();
  return page.evaluateHandle(() => {
    const positions = [window.scrollY];
    window.addEventListener('scroll', () => positions.push(window.scrollY), { passive: true });
    return positions;
  });
}

for (const reducedMotion of ['no-preference', 'reduce'] as const) {
  for (const outcome of ['success', 'failure'] as const) {
    test(`mobile ${outcome} scroll animates with motion setting ${reducedMotion}`, async ({ page }, info) => {
      test.skip(info.project.name !== 'mobile', 'Mobile result behavior');
      await page.emulateMedia({ reducedMotion });
      await selectExample(page, 'Emerald', true);
      if (outcome === 'failure') {
        await page.route('**/api/predict', (route) => route.fulfill({ status: 503, json: { detail: '模型暂时忙碌，请重试。' } }));
      }
      const positions = await watchScroll(page);
      expect((await detect(page)).ok()).toBe(outcome === 'success');
      const result = page.getByRole('region', { name: '识别结果' });
      if (outcome === 'failure') {
        await expect(result.getByRole('heading', { name: '识别失败' })).toBeVisible();
        await expect(result.getByRole('alert')).toHaveText('模型暂时忙碌，请重试。');
        await expect(page.locator('.input').getByRole('alert')).toHaveCount(0);
      } else await expect(result.getByRole('list', { name: 'Top 5 预测' })).toBeVisible();

      await expect(result.getByRole('heading', { name: '识别结果' })).toBeInViewport();
      await expect.poll(() => result.evaluate((panel) => {
        const root = document.documentElement;
        const target = Math.min(window.scrollY + panel.getBoundingClientRect().top - 12, root.scrollHeight - root.clientHeight);
        return Math.abs(window.scrollY - target);
      })).toBeLessThan(2);
      const path = await positions.jsonValue();
      const initial = path[0];
      const final = path[path.length - 1];
      expect(final - initial).toBeGreaterThan(20);
      expect(new Set(path.filter((position) => position > initial + 2 && position < final - 2)).size).toBeGreaterThan(1);
    });
  }
}

test('desktop recognition failure stays in the input panel and does not auto-scroll', async ({ page }, info) => {
  test.skip(info.project.name !== 'desktop', 'Desktop result behavior');
  await page.setViewportSize({ width: 1440, height: 540 });
  await selectExample(page, 'Emerald');
  await page.route('**/api/predict', (route) => route.fulfill({ status: 503, json: { detail: '模型暂时忙碌，请重试。' } }));
  const positions = await watchScroll(page);
  expect((await detect(page)).status()).toBe(503);
  await expect(page.locator('.input').getByRole('alert')).toHaveText('模型暂时忙碌，请重试。');
  await expect(page.getByRole('heading', { name: '等待识别' })).toBeVisible();
  expect(new Set(await positions.jsonValue()).size).toBe(1);
});

for (const [warning, text] of [
  ['non_gem', '这张图很可能不包含宝石'],
  ['out_of_scope', '无法确认是否属于系统支持的 25 类'],
  ['uncertain', '暂无法确认图片是否适合识别'],
  ['check_unavailable', '暂无法确认图片是否适合识别'],
] as const) {
  test(`shows ${warning} before all five real candidates`, async ({ page }) => {
    await page.route('**/api/predict', async (route) => {
      const response = await route.fetch();
      await route.fulfill({ response, json: { ...await response.json(), warning } });
    });
    await selectExample(page, 'Emerald');
    expect((await detect(page)).ok()).toBeTruthy();
    const warningBox = page.locator('.result-warning');
    const ranking = page.getByRole('list', { name: 'Top 5 预测' });
    await expect(warningBox).toContainText(text);
    await expect(ranking.getByRole('listitem')).toHaveCount(5);
    await expect(page.getByText('第一候选', { exact: true })).toBeVisible();
    expect(await warningBox.evaluate((el) => el.compareDocumentPosition(document.querySelector('.top-result')!) & Node.DOCUMENT_POSITION_FOLLOWING)).toBeTruthy();
  });
}

test('real emerald with weak auxiliary evidence is not flagged as non-gem', async ({ page }) => {
  const audit = new URL('../../research_artifacts/ood_audit_2026-11-28/images/si_nmnhmineralsciences_1082279.jpg', import.meta.url);
  await page.locator('input[type=file]').setInputFiles(fileURLToPath(audit));
  const response = await detect(page);
  expect(response.ok()).toBeTruthy();
  const data = await response.json();
  expect(data).toMatchObject({ device: 'gpu:0', predicted_class: 'Emerald' });
  expect(data.warning).toBeUndefined();
  await expect(page.locator('.result-warning')).toHaveCount(0);
  await expect(page.getByRole('list', { name: 'Top 5 预测' }).getByRole('listitem')).toHaveCount(5);
});

test('real sandwich upload shows an advisory before the unchanged GPU candidates', async ({ page }, info) => {
  const audit = new URL('../../research_artifacts/ood_audit_2026-11-28/images/oi_25a694ee730ba3c2.jpg', import.meta.url);
  await page.locator('input[type=file]').setInputFiles(fileURLToPath(audit));
  const response = await detect(page);
  expect(response.ok()).toBeTruthy();
  expect(await response.json()).toMatchObject({ device: 'gpu:0', predicted_class: 'Beryl Golden', warning: 'uncertain' });
  const notice = page.getByRole('heading', { name: '暂无法确认图片是否适合识别' });
  await expect(notice).toBeVisible();
  await expect(page.getByText('第一候选', { exact: true })).toBeVisible();
  await expect(page.getByRole('list', { name: 'Top 5 预测' }).getByRole('listitem')).toHaveCount(5);
  if (info.project.name === 'mobile') await expect(notice).toBeInViewport();
});

for (const [confidence, hasWarning] of [[0.49999, true], [0.5, false], [0.50001, false]] as const) {
  test('low-confidence warning at ' + confidence + ' matches the strict 50% cutoff', async ({ page }) => {
    await page.route('**/api/predict', async (route) => {
      const response = await route.fetch();
      const data = await response.json();
      const top5 = [{ ...data.top5[0], probability: confidence }, ...data.top5.slice(1)];
      await route.fulfill({ response, json: { ...data, confidence, top5, warning: undefined } });
    });
    await selectExample(page, 'Emerald');
    expect((await detect(page)).ok()).toBeTruthy();
    await expect(page.getByRole('list', { name: 'Top 5 预测' }).getByRole('listitem')).toHaveCount(5);
    await expect(page.locator('.top-text strong')).toHaveText('50.00%');
    await expect(page.getByRole('heading', { name: '识别置信度较低' })).toHaveCount(hasWarning ? 1 : 0);
    await expect(page.getByText(hasWarning ? '第一候选' : '最可能的类别', { exact: true })).toBeVisible();
  });
}

test('real low-confidence GPU result keeps both warnings and all scores', async ({ page }, info) => {
  const audit = new URL('../../research_artifacts/ood_audit_2026-11-28/images/si_nmnhmineralsciences_1077007.jpg', import.meta.url);
  await page.locator('input[type=file]').setInputFiles(fileURLToPath(audit));
  const response = await detect(page);
  expect(response.ok()).toBeTruthy();
  const data = await response.json();
  expect(data).toMatchObject({ device: 'gpu:0', warning: 'out_of_scope' });
  expect(data.confidence).toBeLessThan(0.5);
  const warning = page.locator('.result-warning');
  const low = warning.getByRole('heading', { name: '识别置信度较低' });
  await expect(warning.getByRole('heading', { name: '无法确认是否属于系统支持的 25 类' })).toBeVisible();
  await expect(low).toBeVisible();
  const rows = page.getByRole('list', { name: 'Top 5 预测' }).getByRole('listitem');
  await expect(rows).toHaveCount(5);
  for (const [i, item] of data.top5.entries()) {
    await expect(rows.nth(i)).toContainText(item.class_name);
    await expect(rows.nth(i)).toContainText((item.probability * 100).toFixed(2) + '%');
  }
  if (info.project.name === 'mobile') await expect(low).toBeInViewport();
});


test('five example slots lead to twenty unique photos and the picker uses real GPU inference', async ({ page }, info) => {
  if (info.project.name === 'mobile') await page.setViewportSize({ width: 390, height: 480 });
  const quick = quickExamples(page);
  const more = moreExamples(page);
  await expect(more).toBeVisible();
  await expect(quick.getByRole('button')).toHaveCount(5);
  const quickPhotos = quick.locator('button[aria-pressed]');
  await expect(quickPhotos).toHaveCount(4);
  const quickNames = await quickPhotos.allTextContents();
  await more.click();
  const dialog = page.getByRole('dialog', { name: '更多实例图片' });
  await expect(dialog).toBeVisible();
  const photos = dialog.locator('button[aria-pressed]');
  await expect(photos).toHaveCount(16);
  const names = [...quickNames, ...await photos.allTextContents()];
  const response = await page.request.get('/api/examples');
  const catalog = (await response.json()).examples;
  expect(new Set(names).size).toBe(20);
  expect(names.toSorted()).toEqual(catalog.map((row: { class_name: string }) => row.class_name).toSorted());
  if (info.project.name === 'desktop') await page.keyboard.press('Escape');
  else await dialog.getByRole('button', { name: '关闭更多实例图片' }).tap();
  await expect(dialog).not.toBeVisible();
  await expect(more).toBeFocused();
  await more.click();
  if (info.project.name === 'mobile') {
    const grid = dialog.locator('.example-picker-grid');
    expect(await grid.evaluate((el) => el.scrollHeight)).toBeGreaterThan(await grid.evaluate((el) => el.clientHeight));
  }
  const chosen = photos.last();
  await chosen.scrollIntoViewIfNeeded();
  expect(await chosen.locator('img').evaluate((el: HTMLImageElement) => el.decode().then(() => el.naturalWidth))).toBeGreaterThan(0);
  const name = (await chosen.textContent())!.trim();
  const image = catalog.find((row: { class_name: string }) => row.class_name === name);
  let predictions = 0;
  page.on('request', (req) => { if (req.url().endsWith('/api/predict')) predictions++; });
  if (info.project.name === 'mobile') await chosen.tap();
  else await chosen.click();
  await expect(dialog).not.toBeVisible();
  await expect(page.getByAltText('待识别图片预览')).toHaveAttribute('src', image.url);
  expect(predictions).toBe(0);
  const result = await detect(page);
  expect(result.ok()).toBeTruthy();
  expect(await result.json()).toMatchObject({ device: 'gpu:0' });
  await expect(page.getByRole('list', { name: 'Top 5 预测' }).getByRole('listitem')).toHaveCount(5);
  await more.click();
  await expect(dialog.getByRole('button', { name, exact: true })).toHaveAttribute('aria-pressed', 'true');
  await dialog.getByRole('button', { name, exact: true }).click();
  await expect(dialog).not.toBeVisible();
  await expect(page.getByAltText('待识别图片预览')).toHaveCount(0);
  await expect(page.getByRole('button', { name: '开始识别' })).toBeDisabled();
  await expect(quickPhotos).toHaveText(quickNames);
});
