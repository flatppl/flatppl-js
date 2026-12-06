import { expect, test } from '@playwright/test';

test('vector display settings change the bands and scale on a fitted quantity', async ({ page }) => {
  await page.goto('index.html#/files/examples/linear-regression.flatppl?target=Pi_post');
  await page.getByTitle(/^Posterior inference backend/).selectOption('is');
  await page.getByRole('button', { name: /^Sample(?: ●)?$/ }).click();
  await page.getByTitle('View mode for this record measure').selectOption({ label: 'Intervals by index' });
  await page.getByRole('combobox', { name: 'Quantity' }).selectOption('means');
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
