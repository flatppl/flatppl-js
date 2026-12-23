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
test('notebook cells share draws and keep alternate priors out of the model file', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.goto(model);
  await page.locator('[data-mode=notebook]').click();
  const dialog = page.locator('.nb-edit-cell');
  const add = async (type: string, value: string) => {
    await page.locator('[data-cmd=add-cell]').click();
    await page.locator('[data-cmd=new-' + type + ']').click();
    await dialog.locator('textarea,input:not([type=checkbox])').first().fill(value);
    await dialog.getByRole('button', { name: 'Add', exact: true }).click();
  };
  await add('code', 'contrast = a[1] - a[3]\nn_groups = G + 1');
  await expect(page.locator('.nb-code .nb-eq')).toHaveCount(2);
  await add('typst', '*Groups:* {{n_groups}}. Mean: {{Pi_post.contrast.mean}}');
  const prose = page.locator('.nb-typst');
  await expect(prose).toContainText('4. Mean: [missing]');
  const panel = post(page);
  await panel.locator('.nb-run').click();
  await panel.locator('select[name=sampler]').selectOption('is');
  const count = panel.locator('input[name=draws]:visible');
  if (!(await count.count())) await panel.locator('.nb-picker button[aria-expanded]').click();
  await count.fill('800');
  await count.press('Tab');
  await panel.locator('[data-sample]').click();
  await panel.locator('.nb-generated summary').click();
  await panel.locator('[data-generated=contrast]').check();
  await expect(prose).not.toContainText('[missing]');
  await add('plot', 'contrast');
  await add('table', 'contrast');
  await expect(page.locator('.nb-pair .nb-hist')).toHaveCount(1);
  const mean = page.locator('[data-extra=table] tbody td').first();
  const expected = await mean.innerText();
  await add('variant', 'narrow');
  await page.locator('.nb-cell[data-cell=b] .nb-face').click();
  await dialog.locator('textarea').fill('b ~ Normal(0.0, 0.1)');
  await dialog.getByText('Add', { exact: true }).click();
  await expect(page.locator('.nb-code [data-cell=b]')).toHaveCount(1);
  await expect(post(page).locator('.nb-stathead')).toHaveCount(0);
  await page.getByLabel('Model variant').selectOption('baseline');
  await expect(mean).toHaveText(expected);
  const standalone = await download(page, 'standalone');
  const doc = JSON.parse(standalone.buffer.toString());
  expect(doc.cells.model.lines.join('\n')).not.toContain('contrast =');
  expect(doc.cells.model.lines.join('\n')).toContain('b ~ locscale(');
  expect(doc.cells[doc.variants.narrow.overrides.b].lines).toEqual(['b ~ Normal(0.0, 0.1)']);
  await page.getByLabel('Model variant').selectOption('narrow');
  const zip = await download(page, 'bundle');
  await page.reload();
  await upload(page, zip);
  // A view can use a saved run before its variant has been opened.
  await expect(page.getByLabel('Model variant')).toHaveValue('narrow');
  await expect(mean).toHaveText(expected);
  await expect(post(page).locator('.nb-stathead')).toHaveCount(0);
  await page.getByLabel('Model variant').selectOption('baseline');
  await expect(post(page).locator('.nb-stathead')).toContainText('Saved run');
  await add('code', 'unrelated = 12.0');
  await expect(mean).toHaveText(expected);
  await expect(prose).not.toContainText('[missing]');
  expect(errors).toEqual([]);
});
test('external values affect every variant and become defaults only on request', async ({ page }) => {
  await page.goto(model);
  const doc = {
    format: 'flatnb', version: 1, language: 'flatppl', source: null,
    inputPresets: { bench: { reading: 8 } }, inputPreset: 'bench',
    variants: { high: { overrides: { gain: 'alt' } } },
    cells: {
      model: { kind: 'code', base: true, lines: [
        'reading = external(reals)', 'gain = 2.0', 'calibrated = gain * reading',
      ] },
      gain: { kind: 'binding', binding: 'gain' },
      alt: { kind: 'code', variant: 'high', lines: ['gain = 3.0'] },
      result: { kind: 'markdown', lines: ['Calibrated value **{{calibrated}}**'] },
    },
    layout: ['gain', 'alt', 'result'],
  };
  await upload(page, { name: 'calibration.flatnb', buffer: Buffer.from(JSON.stringify(doc)), mimeType: 'application/json' });
  const result = page.locator('[data-extra=markdown] strong');
  await expect(result).toHaveText('16');
  await page.getByLabel('Model variant').selectOption('high');
  await expect(result).toHaveText('24');
  const dialog = page.getByRole('dialog', { name: 'External inputs' });
  await page.getByRole('button', { name: 'Inputs', exact: true }).click();
  await dialog.getByLabel('reading').fill('10');
  await dialog.getByText('Apply', { exact: true }).click();
  await expect(result).toHaveText('30');
  const first = JSON.parse((await download(page, 'standalone')).buffer.toString());
  expect(first.inputPresets.bench.reading).toBe(8);
  expect(first.cells.model.lines).toEqual(doc.cells.model.lines);
  await page.getByRole('button', { name: 'Inputs', exact: true }).click();
  await dialog.getByLabel('Save as default in this notebook').check();
  await dialog.getByText('Apply', { exact: true }).click();
  await page.getByLabel('Model variant').selectOption('baseline');
  await expect(result).toHaveText('20');
  const second = JSON.parse((await download(page, 'standalone')).buffer.toString());
  expect(second.inputPresets.bench.reading).toBe(10);
});
