import { expect, test, type Page } from '@playwright/test';
import { readFile } from 'node:fs/promises';
import { zstdDecompressSync } from 'node:zlib';
import { ZipReader, Uint8ArrayReader, Uint8ArrayWriter, TextWriter } from '@zip.js/zip.js';

// Inspect the exported traces independently of the browser reader.
function tensors(bytes: number[]) {
  const block = zstdDecompressSync(Uint8Array.from(bytes));
  const offset = Number(block.readBigUInt64LE(0)) + 8;
  const header = JSON.parse(block.toString('utf8', 8, offset));
  return (key: string, ...shape: number[]) => {
    if (!header[key]) throw Error('Missing tensor ' + key);
    const { dtype, data_offsets: [start, end] } = header[key];
    expect(dtype).toBe('F64');
    expect(header[key].shape).toEqual(shape);
    return new Float64Array(block.buffer, block.byteOffset + offset + start, (end - start) / 8);
  };
}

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
      return { values: Array.from(await zip.read('runs/1/1.safetensors.zst') as Uint8Array), settings: runs[0].settings };
    }
    finally { await zip.close(); }
  }, [...file.buffer]);
  expect(settings).toEqual({ backend: 'is', draws: 800, seed: 827 });
  const read = tensors(values);
  const a = read('a', 3, 800), contrast = read('contrast', 800);
  for (const i of [0, 317, 799]) expect(contrast[i]).toBe(a[i] - a[1600 + i]);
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

test('attach a Plots run, preserve the recipe and reject different observations', async ({ page }) => {
  await page.goto(model);
  await page.getByTitle(/^Posterior inference backend/).selectOption('is');
  await page.getByRole('button', { name: /^Sample(?: ●)?$/ }).click();
  await expect(page.locator('.plot-overview')).toContainText('sigma_a');
  const ready = page.waitForEvent('download');
  await page.locator('#analysis-btn').click();
  await page.getByText('Download model with draws', { exact: true }).click();
  const file = await (await ready).path();
  const attach = async () => {
    const picker = page.waitForEvent('filechooser');
    await menu(page, 'attach-run');
    await (await picker).setFiles(file);
  };
  await page.locator('[data-mode=notebook]').click();
  const panel = post(page);
  await panel.locator('.nb-run').click();
  const sampler = panel.locator('select[name=sampler]');
  await sampler.selectOption('nuts');
  const setup = await download(page, 'standalone');
  const doc = JSON.parse(setup.buffer.toString());
  doc.cells.delta = { kind: 'code', lines: ['delta = a[1] - a[3]'] };
  doc.layout.push('delta');
  doc.runs.Pi_post.generated = ['delta'];
  doc.runs.Pi_post.view = 'table';
  await page.reload();
  await upload(page, { ...setup, buffer: Buffer.from(JSON.stringify(doc)) });
  await expect(sampler).toHaveValue('nuts');
  await attach();
  await expect(panel.locator('.nb-stathead')).toContainText('weighted draws · Attached run');
  await expect(panel.locator('[data-generated=delta]')).toBeChecked();
  await expect(panel.locator('tbody tr')).toHaveCount(7);
  await expect(sampler).toHaveValue('nuts');
  const rows = await panel.locator('tbody tr').allTextContents();
  const bundle = await download(page, 'bundle');
  await page.reload();
  await upload(page, bundle);
  await expect(panel.locator('.nb-stathead')).toContainText('Attached run');
  await expect(sampler).toHaveValue('nuts');
  expect(await panel.locator('tbody tr').allTextContents()).toEqual(rows);

  doc.cells.model.lines = doc.cells.model.lines.map((s: string) => s.replace('outcome = [0,', 'outcome = [1,'));
  await page.reload();
  await upload(page, { ...setup, buffer: Buffer.from(JSON.stringify(doc)) });
  await expect(sampler).toHaveValue('nuts');
  await attach();
  await expect(page.getByText(/saved posterior or its input data differ/)).toBeVisible();
  await expect(panel.locator('.nb-stathead')).toHaveCount(0);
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
  // The toolbar appears before the initial model opens and resets its menus.
  await expect(post(page)).toBeVisible();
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
  await page.locator('[data-cmd=export]').click();
  const exported = page.waitForEvent('download');
  await page.locator('[data-cmd=tex-zip]').click();
  const latex = await readFile(await (await exported).path());
  const archive = new ZipReader(new Uint8ArrayReader(latex));
  try {
    const entries = (await archive.getEntries()).filter(entry => !entry.directory);
    const cell = entries.find(entry => entry.filename.endsWith('.pdf'))!;
    const tex = await entries.find(entry => entry.filename === 'main.tex')!.getData(new TextWriter());
    const pdf = await cell.getData(new Uint8ArrayWriter());
    expect(Buffer.from(pdf).subarray(0, 5).toString()).toBe('%PDF-');
    expect(tex).toContain(cell.filename);
    expect(tex).not.toContain('undefined');
    expect(tex).not.toMatch(/[\u2061\u2062]/);
  } finally { await archive.close(); }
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

test('saving a plain model keeps Rename available, while variant references stay protected', async ({ page }) => {
  await page.goto(model);
  await page.locator('[data-mode=notebook]').click();
  await expect(post(page)).toBeVisible();
  await download(page, 'standalone');
  await page.locator('[data-cell=G] .nb-face').press('F2');
  await page.getByLabel('New name').fill('groups');
  await page.getByLabel('New name').press('Enter');
  await expect(page.locator('[data-cell=groups]')).toBeVisible();

  await page.locator('[data-cmd=add-cell]').click();
  await page.locator('[data-cmd=new-variant]').click();
  await page.getByLabel('Variant name').fill('narrow');
  await page.getByLabel('Variant name').press('Enter');
  await page.locator('[data-cell=b] .nb-face').click();
  await page.locator('.nb-edit-cell textarea').fill('b ~ Normal(0.0, 0.1)');
  await page.locator('.nb-edit-cell button[type=submit]').click();
  await page.getByLabel('Model variant').selectOption('baseline');
  await page.locator('[data-cell=b] .nb-face').press('F2');
  await expect(page.locator('.nb-toast')).toContainText('cannot update notebook references');
  await expect(page.locator('.nb-rename')).toBeHidden();
  const doc = JSON.parse((await download(page, 'standalone')).buffer.toString());
  expect(doc.cells.model.lines).toContain('groups = 3');
  expect(doc.cells[doc.variants.narrow.overrides.b].lines).toEqual(['b ~ Normal(0.0, 0.1)']);
});

test('Scratch adds a variant cell without changing the model', async ({ page }) => {
  await page.goto(model);
  await page.locator('[data-mode=notebook]').click();
  await expect(post(page)).toBeVisible();
  const book = JSON.parse((await download(page, 'standalone')).buffer.toString());
  book.variants = { narrow: { overrides: { b: 'alt' } } };
  book.activeVariant = 'narrow';
  book.cells.alt = { kind: 'code', variant: 'narrow', lines: ['b ~ Normal(0.0, 0.1)'] };
  book.layout.push('alt');
  await page.reload();
  await upload(page, { name: 'study.flatnb', buffer: Buffer.from(JSON.stringify(book)), mimeType: 'application/json' });
  const prior = page.locator('[data-cell=Pi_prior]');
  await prior.locator('.nb-run').click();
  await prior.getByRole('button', { name: 'Scratch', exact: true }).click();
  await prior.getByLabel('Scratch expression').fill('a[1] - a[3]');
  await prior.getByLabel('Scratch expression').press('Enter');
  await prior.getByText('Add to notebook…').click();
  await prior.getByLabel('New binding name').fill('contrast');
  await prior.getByLabel('New binding name').press('Enter');
  await expect(page.locator('.nb-code [data-cell=contrast]')).toBeVisible();
  await page.getByLabel('Model variant').selectOption('baseline');
  await expect(page.locator('[data-cell=contrast]')).toHaveCount(0);
  const saved = JSON.parse((await download(page, 'standalone')).buffer.toString());
  expect(saved.cells.model.lines).toEqual(book.cells.model.lines);
  expect(Object.values(saved.cells)).toContainEqual({
    kind: 'code', variant: 'narrow', lines: ['contrast = a[1] - a[3]'],
  });
});

test('notebook edits survive a file switch and count as unsaved until download', async ({ page }) => {
  await page.goto(model);
  await page.locator('[data-mode=notebook]').click();
  await page.locator('[data-cmd=add-cell]').click();
  await page.locator('[data-cmd=new-markdown]').click();
  await page.locator('.nb-edit-cell textarea').fill('Keep this text');
  await page.locator('.nb-edit-cell button[type=submit]').click();
  const unsaved = () => page.evaluate(() => !window.dispatchEvent(new Event('beforeunload', { cancelable: true })));
  await expect(page.locator('[data-extra=markdown]')).toContainText('Keep this text');
  await page.goto('index.html#/files/demo/table-editor.flatppl');
  await expect(page.locator('[data-extra=markdown]')).toHaveCount(0);
  expect(await unsaved()).toBe(true);
  await page.goto(model);
  await expect(page.locator('[data-extra=markdown]')).toContainText('Keep this text');
  await download(page, 'standalone');
  expect(await unsaved()).toBe(false);
});

test('changing a projection between equal priors recomputes on the same posterior rows', async ({ page }) => {
  await page.goto(model);
  const study = {
    format: 'flatnb', version: 1, language: 'flatppl', source: null,
    cells: {
      model: { kind: 'code', base: true, lines: [
        '###', '| Quantity | Mean |', '| --- | --- |', '| `delta` | 0 |', '###',
        'z ~ Normal(0.0,1.0)', 'w ~ Normal(0.0,1.0)', 'Pi_prior = lawof(record(z=z,w=w))',
        'y ~ Normal(z-w,noise)', 'K_model=kernelof(record(y=y),z=z,w=w)',
        'L=likelihoodof(K_model,record(y=3.0))', 'Pi_post=bayesupdate(L,Pi_prior)',
      ] },
      posterior: { kind: 'binding', binding: 'Pi_post' },
      note: { kind: 'source', line: 1 },
      extra: { kind: 'code', lines: ['noise = 1.0', 'delta = 2.0 * z'] },
      result: { kind: 'markdown', lines: ['Mean {{Pi_post.delta.mean}}'] },
    },
    layout: ['note','posterior','extra','result'],
    runs: { Pi_post: { target:'Pi_post', sampler:'is', settings:{ draws:800, seed:827 }, generated:['delta'] } },
  };
  await upload(page, { name:'projection.flatnb', buffer:Buffer.from(JSON.stringify(study)), mimeType:'application/json' });
  await post(page).locator('[data-sample]').click();
  const result = page.locator('[data-extra=markdown] .nb-extra-body');
  await expect(result).toHaveText(/Mean [0-9]/);
  const compared = page.locator('.nb-doc tbody .nb-sampled');
  await expect(compared).toHaveText(/^\d.* ± /);
  const rows = async () => {
    const file = await download(page, 'bundle');
    const data = await page.evaluate(async bytes => {
      const zip = await window.FlatPPLEngine.readArchive(new Uint8Array(bytes), { id: 'snapshot.zip' });
      try { return Array.from(await zip.read('runs/1/1.safetensors.zst') as Uint8Array); }
      finally { await zip.close(); }
    }, [...file.buffer]);
    return tensors(data);
  };
  const before = await rows();
  const arrange = async (shown: boolean) => {
    await menu(page, 'arrange');
    const dialog = page.getByRole('dialog', { name: 'Arrange cells' });
    await dialog.getByLabel('Pi_post', { exact: true }).setChecked(shown);
    await dialog.getByText('Apply', { exact: true }).click();
  };
  await arrange(false);
  await expect(post(page)).toHaveCount(0);
  const edit = async (text: string) => {
    await page.getByRole('button', { name:'Edit code cell' }).click();
    await page.locator('.nb-edit-cell textarea').fill(text);
    await page.locator('.nb-edit-cell button[type=submit]').click();
  };
  await edit('noise = ???\ndelta = 2.0 * z');
  await expect(page.locator('.nb-notice')).toBeVisible();
  await edit('noise = 1.0\ndelta = 2.0 * w');
  await expect(result).toHaveText(/Mean -[0-9]/);
  await expect(compared).toHaveText(/^−\d.* ± /);
  const after = await rows();
  for (const name of ['z','w']) expect(after(name, 800)).toEqual(before(name, 800));
  for (const i of [0,317,799]) {
    expect(before('delta', 800)[i]).toBe(2 * before('z', 800)[i]);
    expect(after('delta', 800)[i]).toBe(2 * before('w', 800)[i]);
  }
  await arrange(true);
  await edit('noise = 1.0');
  await post(page).locator('[data-sample]').click();
  await expect(post(page).locator('.nb-wait')).toHaveCount(0);
  const saved = await rows();
  expect(() => saved('delta')).toThrow('Missing tensor delta');
});

test('Save offers notebook formats and a source save keeps the notebook at the new path', async ({ page }) => {
  await page.goto(model);
  const book = {
    format: 'flatnb', version: 1, language: 'flatppl', source: null,
    cells: {
      model: { kind: 'code', base: true, lines: ['x = 8'] },
      x: { kind: 'binding', binding: 'x' },
      extra: { kind: 'code', lines: ['y = 2 * x'] },
      result: { kind: 'markdown', lines: ['Value {{y}}'] },
    },
    layout: ['x', 'extra', 'result'],
  };
  await upload(page, { name: 'study.flatnb', buffer: Buffer.from(JSON.stringify(book)), mimeType: 'application/json' });
  await page.getByRole('button', { name: 'Edit code cell' }).click();
  await page.locator('.nb-edit-cell textarea').fill('y = 3 * x');
  await page.locator('.nb-edit-cell button[type=submit]').click();
  const result = page.locator('[data-extra=markdown]');
  await expect(result).toContainText('Value 24');
  await page.locator('[data-cell=x] .nb-face').press('ControlOrMeta+s');
  await expect(page.locator('.nb-popup [data-cmd=standalone]')).toBeVisible();
  await page.keyboard.press('Escape');
  await page.locator('#save-btn').click();
  await expect(page.locator('.nb-popup [data-cmd=bundle]')).toBeVisible();
  await page.keyboard.press('Escape');

  await page.locator('[data-mode=source]').click();
  page.once('dialog', dialog => dialog.accept('savedstudy'));
  await page.locator('#save-btn').click();
  await expect(page.locator('#source-header')).toHaveText('user/savedstudy.flatppl');
  await page.locator('[data-mode=notebook]').click();
  await expect(result).toContainText('Value 24');
  const file = await download(page, 'standalone');
  expect(file.name).toBe('savedstudy.flatnb');
  expect(JSON.parse(file.buffer.toString()).cells.extra.lines).toEqual(['y = 3 * x']);
  expect(await page.evaluate(() => window.dispatchEvent(new Event('beforeunload', { cancelable: true })))).toBe(true);
});

test('renaming a source file moves its notebook draft', async ({ page }) => {
  await page.goto(model);
  await page.locator('[data-mode=notebook]').click();
  await upload(page, { name: 'original.flatppl', buffer: Buffer.from('x = 8'), mimeType: 'text/plain' });
  await expect(page.locator('[data-cell=x] .nb-face')).toBeVisible();
  await page.locator('[data-cmd=add-cell]').click();
  await page.locator('[data-cmd=new-markdown]').click();
  await page.locator('.nb-edit-cell textarea').fill('Kept {{x}}');
  await page.locator('.nb-edit-cell button[type=submit]').click();
  await page.locator('#source-header').click();
  await page.locator('#source-header input').fill('renamed.flatppl');
  await page.locator('#source-header input').press('Enter');
  await expect(page.locator('#source-header')).toHaveText('user/renamed.flatppl');
  await expect(page.locator('[data-extra=markdown]')).toContainText('Kept 8');
  expect((await download(page, 'linked')).name).toBe('renamed.flatnb');
});
