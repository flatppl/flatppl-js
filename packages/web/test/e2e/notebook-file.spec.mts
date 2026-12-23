import { expect, test, type Page } from '@playwright/test';
import { readFile } from 'node:fs/promises';
import { tableFromIPC } from 'apache-arrow';

const model = 'index.html#/files/examples/hierarchical-logistic.flatppl?target=Pi_post';
const post = (page: Page) => page.locator('.nb-cell[data-cell="Pi_post"]');

async function menu(page: Page, action: string) {
  await page.getByRole('button', { name: 'Notebook file' }).click();
  await page.locator('.nb-popup [data-cmd=' + action + ']').click();
}

async function download(page: Page, action: string) {
  const ready = page.waitForEvent('download', { timeout: 10000 });
  await menu(page, action);
  const file = await ready;
  return { name: file.suggestedFilename(), buffer: await readFile(await file.path()), mimeType: 'application/octet-stream' };
}

async function upload(page: Page, ...files: Awaited<ReturnType<typeof download>>[]) {
  const ready = page.waitForEvent('filechooser');
  await page.locator('#upload-btn').click();
  await (await ready).setFiles(files);
  await expect(page.locator('[data-mode=notebook]')).toHaveAttribute('aria-pressed', 'true');
}

test('reopen a weighted notebook with its table and generated contrasts without sampling', async ({ page, browser }) => {
  const errors: string[] = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.goto(model);
  await page.locator('[data-mode=notebook]').click();
  const panel = post(page);
  await panel.locator('.nb-run').click();
  await panel.locator('select[name=sampler]').selectOption('is');
  const count = panel.locator('input[name=draws]:visible');
  if (!(await count.count())) await panel.locator('.nb-picker button[aria-expanded]').click();
  await count.fill('800');
  await count.press('Tab');
  await panel.locator('input[name=seed]:visible').fill('827');
  await panel.locator('input[name=seed]:visible').press('Tab');
  await panel.locator('[data-sample]').click();
  await panel.getByRole('button', { name: 'Scratch', exact: true }).click();
  const expression = panel.getByLabel('Scratch expression');
  await expression.fill('a[1] - a[3]');
  await expression.press('Enter');
  await panel.locator('.fp-scratch summary').click();
  const key = panel.getByLabel('New binding name');
  await key.fill('contrast');
  await key.press('Enter');
  await expect(page.locator('.nb-cell[data-cell=contrast]')).toBeVisible();
  await panel.locator('.nb-generated summary').click();
  await panel.locator('[data-generated=contrast]').check();
  await panel.locator('[data-view=table]').click();
  const rows = panel.locator('tbody tr');
  await expect(rows).toHaveCount(7);
  const original = await rows.allTextContents();
  const setup = await download(page, 'standalone');
  const { runs } = JSON.parse(setup.buffer.toString());
  expect(runs.Pi_post.settings.draws).toBe(800);
  expect(runs.Pi_post.generated).toEqual(['contrast']);
  const file = await download(page, 'bundle');
  expect(file.name).toBe('hierarchical-logistic.flatnb.zip');
  const { values, settings } = await page.evaluate(async data => {
    const zip = await window.FlatPPLEngine.readArchive(new Uint8Array(data), { id: 'notebook.zip' });
    try {
      const { runs } = JSON.parse(new TextDecoder().decode(await zip.read('runs.json')));
      return { values: Array.from(await zip.read('runs/1.arrow') as Uint8Array), settings: runs[0].settings };
    }
    finally { await zip.close(); }
  }, [...file.buffer]);
  expect(settings).toEqual({ backend: 'is', draws: 800, seed: 827 });
  const draws = tableFromIPC(Uint8Array.from(values));
  expect(draws.numRows).toBe(800);
  for (const i of [0, 317, 799]) {
    expect(draws.getChild('contrast')!.get(i)).toBe(draws.getChild('a[1]')!.get(i) - draws.getChild('a[3]')!.get(i));
  }
  const fresh = await browser.newPage();
  fresh.on('pageerror', e => errors.push(e.message));
  await fresh.goto(new URL(model, page.url()).href);
  await upload(fresh, file);
  const saved = post(fresh);
  await expect(saved.locator('.nb-stathead')).toContainText('800 weighted draws · Saved run');
  await expect(saved.locator('select[name=sampler]')).toHaveValue('is');
  await expect(saved.locator('[data-generated=contrast]')).toBeChecked();
  expect(await saved.locator('tbody tr').allTextContents()).toEqual(original);
  await saved.locator('[data-view=summary]').click();
  await expect(saved.locator('.nb-hist').first()).toBeVisible();
  await expect(saved.locator('.nb-stathead')).toContainText('Saved run');
  await fresh.reload();
  await upload(fresh, setup);
  await expect(saved.locator('select[name=sampler]')).toHaveValue('is');
  await expect(saved.locator('table')).toHaveCount(0);
  await saved.locator('[data-sample]').click();
  await expect(saved.locator('[data-generated=contrast]')).toBeChecked();
  await expect(saved.locator('tbody tr')).toHaveCount(7);
  await fresh.close();
  expect(errors).toEqual([]);
});

test('standalone and linked notebooks keep layout separate from the model and results', async ({ page }) => {
  await page.goto(model);
  await page.locator('[data-mode=notebook]').click();
  await post(page).locator('.nb-run').click();
  await post(page).locator('select[name=sampler]').selectOption('nuts');
  await menu(page, 'arrange');
  const dialog = page.getByRole('dialog', { name: 'Arrange cells' });
  await dialog.getByLabel('G', { exact: true }).uncheck();
  await dialog.getByRole('button', { name: 'Move Pi_post up' }).click();
  await dialog.getByText('Apply', { exact: true }).click();
  const standalone = await download(page, 'standalone');
  const linked = await download(page, 'linked');
  const doc = JSON.parse(standalone.buffer.toString());
  expect(doc.runs.Pi_post.sampler).toBe('nuts');
  expect(doc.source).toBeNull();
  expect(doc.cells.model.lines).toContain('G = 3');
  expect(JSON.parse(linked.buffer.toString()).cells.model).toBeUndefined();
  for (const files of [[standalone], [linked, { name: 'hierarchical-logistic.flatppl', mimeType: 'text/plain',
    buffer: Buffer.from(doc.cells.model.lines.join('\n')) }]]) {
    await page.reload();
    await upload(page, ...files);
    await expect(post(page).locator('select[name=sampler]')).toHaveValue('nuts');
    await expect(post(page).locator('table')).toHaveCount(0);
    await expect(page.locator('.nb-cell[data-cell=G]')).toHaveCount(0);
    await expect(page.locator('.nb-cell').last()).toHaveAttribute('data-cell', 'L');
  }
});
