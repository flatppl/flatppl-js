import { expect, test } from '@playwright/test';

async function selectOnlyCurve(page, name) {
  await page.getByRole('button', { name: /^Curves \(/ }).click();
  const curves = page.getByRole('group', { name: 'Curves', exact: true });
  await curves.getByRole('checkbox', { name, exact: true }).check();
  const selectedNames = await curves.getByRole('checkbox', { checked: true })
    .evaluateAll(inputs => inputs.map(input => input.labels[0].textContent.trim()));
  for (const other of selectedNames) {
    if (other !== name) await curves.getByRole('checkbox', { name: other, exact: true }).uncheck();
  }
  await page.keyboard.press('Escape');
}

test('vector display settings change the bands and scale on a fitted quantity', async ({ page }) => {
  await page.goto('index.html#/files/examples/linear-regression.flatppl?target=Pi_post');
  await page.getByTitle(/^Posterior inference backend/).selectOption('is');
  await page.getByRole('button', { name: /^Sample(?: ●)?$/ }).click();
  await page.getByTitle('View mode for this record measure').selectOption({ label: 'Intervals by index' });
  await selectOnlyCurve(page, 'means');
  // A redraw disposes the chart and builds a new one, so a read can land between the two.
  const read = () => page.locator('#plot-panel [_echarts_instance_]').evaluate(el => {
    const chart = window.echarts.getInstanceByDom(el);
    return chart ? chart.getOption().series.map(s => ({ name: s.name, value: s.data[0] })) : null;
  });
  const series = async () => {
    for (;;) {
      const found = await read().catch(() => null);
      if (found) return found;
      await page.waitForTimeout(50);
    }
  };
  await expect.poll(async () => (await series()).map(s => s.name)).toContain('Median');
  const median = (await series()).find(s => s.name === 'Median').value;

  await page.getByRole('button', { name: 'Show ▾' }).click();
  await page.getByRole('checkbox', { name: 'Mean', exact: true }).check();
  await page.getByRole('checkbox', { name: 'Standard deviation band' }).check();
  const percent = page.getByRole('spinbutton', { name: 'Central interval percentage' });
  await percent.fill('68.3');
  await percent.press('Tab');
  const multiplier = page.getByRole('spinbutton', { name: 'Standard deviation multiplier' });
  await multiplier.fill('2.5');
  await multiplier.press('Tab');
  await expect.poll(async () => (await series()).map(s => s.name).filter(Boolean))
    .toEqual(['68.3% pointwise interval', 'Mean ± 2.5 SD', 'Median', 'Mean']);
  const [base, width] = await series();

  await page.getByRole('combobox', { name: 'Y scale' }).selectOption('log');
  const [logBase, logWidth] = await series();
  expect(logBase.value).toBeCloseTo(Math.log10(base.value), 10);
  expect(logBase.value + logWidth.value).toBeCloseTo(Math.log10(base.value + width.value), 10);
  expect((await series()).find(s => s.name === 'Median').value).toBeCloseTo(Math.log10(median), 10);

  await page.getByRole('checkbox', { name: 'Median', exact: true }).uncheck();
  await page.keyboard.press('Escape');
  await expect.poll(async () => (await series()).map(s => s.name)).not.toContain('Median');
});

test('scalar and vector generated quantities use the same fitted draws', async ({ page }) => {
  await page.route('**/examples/linear-regression.flatppl', async route => {
    const response = await route.fetch();
    const body = await response.text() + '\ntwice_noise = 2.0 * sigma\nnoise_pair = [sigma, 2.0 * sigma]\n';
    await route.fulfill({ response, body });
  });
  await page.goto('index.html#/files/examples/linear-regression.flatppl?target=Pi_post');
  await page.getByTitle(/^Posterior inference backend/).selectOption('is');
  await page.getByRole('button', { name: /^Sample(?: ●)?$/ }).click();
  await page.getByTitle('View mode for this record measure').selectOption({ label: 'Intervals by index' });
  const medians = () => page.locator('#plot-panel [_echarts_instance_]').evaluate(el =>
    window.echarts.getInstanceByDom(el)?.getOption().series.find(s => s.name === 'Median').data);

  await selectOnlyCurve(page, 'noise_pair');
  await expect.poll(async () => (await medians())?.length).toBe(2);
  const [noise, doubled] = await medians();
  expect(noise).toBeGreaterThan(0);
  expect(doubled).toBeCloseTo(2 * noise, 12);

  await selectOnlyCurve(page, 'twice_noise');
  await expect.poll(medians).toEqual([doubled]);
  const [lower, upper] = await page.locator('#plot-panel [_echarts_instance_]').evaluate(el =>
    window.echarts.getInstanceByDom(el).getOption().series.find(s => s.name === '90% pointwise interval').data);
  expect(lower[0]).toBe(upper[0]);
  expect(lower[1]).toBeLessThan(doubled);
  expect(upper[1]).toBeGreaterThan(doubled);
});
