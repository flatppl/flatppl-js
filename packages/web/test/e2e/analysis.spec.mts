import { readFile } from 'node:fs/promises';
import { expect, test, type Page } from '@playwright/test';

async function action(page: Page, name: string) {
  await page.locator('#analysis-btn').click();
  await page.getByText(name, { exact: true }).click();
}

async function download(page: Page, name: string) {
  const ready = page.waitForEvent('download');
  await action(page, name);
  const file = await ready;
  expect(file.suggestedFilename()).toMatch(/\.flatpplrun\.zip$/);
  return file.path();
}

async function open(page: Page, path: string) {
  const ready = page.waitForEvent('filechooser');
  await action(page, 'Open analysis…');
  await (await ready).setFiles(path);
}

const model = 'index.html#/files/examples/linear-regression.flatppl?target=Pi_post';

test('Analysis loads Arrow on demand and keeps a weighted fit through Plots, Inspect and Compare', async ({ page }) => {
  const requests: string[] = [];
  page.on('request', r => { if (r.url().endsWith('/analysis.js')) requests.push(r.url()); });
  await page.goto(model);
  await page.getByTitle(/^Posterior inference backend/).selectOption('is');
  await page.getByRole('button', { name: /^Sample(?: ●)?$/ }).click();
  const overview = page.locator('.plot-overview');
  await expect(overview).toContainText('beta');
  const before = await overview.innerText();
  expect(requests).toHaveLength(0);
  const fit = await download(page, 'Download model with draws');
  expect(requests).toHaveLength(1);
  await page.reload();
  await expect(overview).toBeHidden();
  await open(page, fit);
  await expect(overview).toContainText('beta');
  expect(await overview.innerText()).toBe(before);
  await page.locator('#ix-tab').click();
  await expect(page.locator('#ix-base')).toHaveValue('draw:Posterior');
  await page.locator('#cp-pin-model').click();
  await page.locator('#cp-tab').click();
  const pane = page.locator('#cp-pane');
  await pane.getByLabel('Branch actions M1').click();
  await pane.getByRole('button', { name: 'Duplicate', exact: true }).click();
  await pane.getByLabel('Sampler M2').selectOption('nuts');
  await pane.locator('.cp-choice input[value=beta]').check();
  const partial = await download(page, 'Download comparison with draws');
  await page.goto('index.html');
  await open(page, partial);
  await expect(pane).toContainText('2 models');
  await expect(pane.locator('[data-fit]')).toHaveCount(1);
  await expect(pane.getByLabel('Sampler M2')).toHaveValue('nuts');
  await pane.locator('[data-sample]').nth(1).click();
  await expect(pane).toContainText('NUTS ·');
  const pair = await download(page, 'Download comparison with draws');
  await page.goto('index.html');
  await open(page, pair);
  await expect(pane).toContainText('2 models');
  await expect(pane).toContainText('NUTS ·');
  await expect(pane.locator('.cp-pair code')).toHaveText(['beta', 'beta']);
  await expect(page.locator('#analysis-btn')).toBeVisible();
});

test('Analysis opens an unsampled setup without starting a fit', async ({ page }) => {
  await page.goto(model);
  const sample = page.getByRole('button', { name: /^Sample(?: ●)?$/ });
  await expect(sample).toBeVisible();
  const setup = await download(page, 'Download setup without draws');
  await open(page, setup);
  await expect(page).toHaveURL(/\/run\/.*linear-regression\.flatppl\?target=Pi_post/);
  await expect(sample).toBeVisible();
  await expect(page.locator('.plot-overview')).toBeHidden();
});

test('Prior results keep their draws and a fixed setup waits for Sample and respects appended batches', async ({page}) => {
  await page.goto(model.replace('Pi_post', 'Pi_prior'));
  const plots = page.locator('#plot-panel');
  const stats = plots.locator('.plot-stats');
  const count = plots.getByLabel('Draws', {exact:true});
  const sample = plots.getByRole('button', {name:/^Sample(?: ●)?$/});
  const overview = plots.locator('.plot-overview');
  await plots.getByRole('button', {name:'Prior ▾'}).click();
  await plots.getByLabel('Prior seed').fill('42');
  await count.fill('100');
  await sample.click();
  await expect(stats).toContainText('100 draws');
  await count.fill('37');
  await plots.getByRole('button', {name:'+ Add'}).click();
  await expect(stats).toContainText('137 draws');
  const before = await overview.innerText();
  const fit = await download(page, 'Download model with draws');
  const setup = await download(page, 'Download setup without draws');
  const prefix = await page.evaluate(async bytes => {
    const archive = await window.FlatPPLEngine.readArchive(new Uint8Array(bytes), {id:'prior.zip', entryPath:'run.json'});
    try {
      return [...(await archive.read('M1/draws.arrow')).subarray(0, 4)];
    } finally { await archive.close(); }
  }, [...await readFile(fit)]);
  // The IPC stream starts with a message, so readers can see the schema before the first batch.
  expect(prefix).toEqual([255, 255, 255, 255]);
  await open(page, fit);
  await expect(page).toHaveURL(/\/run\/.*linear-regression\.flatppl\?target=Pi_prior/);
  await expect(stats).toContainText('Prior · 137 draws');
  expect(await overview.innerText()).toBe(before);
  await open(page, setup);
  await expect(plots).toContainText('saved prior setup');
  await expect(overview).toBeHidden();
  await expect(count).toHaveValue('137');
  await sample.click();
  await expect(stats).toContainText('Seed 42');
  await expect(stats).toContainText('137 draws');
  expect(await overview.innerText()).toBe(before);
});
