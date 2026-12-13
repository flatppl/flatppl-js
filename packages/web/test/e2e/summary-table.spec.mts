import { expect, test } from '@playwright/test';

test('summary table selects columns and ordered quantiles without resampling', async ({ page }) => {
  await page.goto('index.html#/files/examples/linear-regression.flatppl?target=Pi_post');
  await page.getByTitle(/^Posterior inference backend/).selectOption('is');
  await page.getByRole('button', { name: /^Sample(?: ●)?$/ }).click();
  const mode = page.getByTitle('View mode for this record measure');
  await mode.selectOption('table');
  const headers = page.locator('#plot-panel th');
  const initial = ['variate', 'mean', 'std', 'median', '5%', '95%', 'ess', 'R̂', 'mcse', 'histogram'];
  await expect(headers).toHaveText(initial);
  const mean = await page.locator('#plot-panel tbody tr').first().getByRole('cell').nth(1).textContent();

  await page.getByRole('button', { name: 'Show ▾' }).click();
  const settings = page.getByRole('group', { name: 'Summary table settings' });
  const quantiles = settings.getByRole('textbox', { name: 'Quantile probabilities' });
  await quantiles.fill('0.9, 0.1, 0.025');
  await quantiles.press('Enter');
  const selected = ['variate', 'mean', 'std', '90%', '10%', '2.5%', 'ess', 'R̂', 'mcse', 'histogram'];
  await expect(headers).toHaveText(selected);
  await expect(page.locator('#plot-panel tbody tr').first().getByRole('cell').nth(1)).toHaveText(mean!);

  await quantiles.fill('0, 0.9');
  await quantiles.press('Enter');
  await expect.poll(() => quantiles.evaluate((input: HTMLInputElement) => input.validity.valid)).toBe(false);
  await expect(headers).toHaveText(selected);

  await settings.getByRole('checkbox', { name: 'Standard deviation' }).uncheck();
  await settings.getByRole('checkbox', { name: 'Histogram' }).uncheck();
  await settings.getByRole('checkbox', { name: 'Quantiles' }).uncheck();
  await expect(headers).toHaveText(['variate', 'mean', 'ess', 'R̂', 'mcse']);
  await expect(quantiles).toBeDisabled();
  await page.keyboard.press('Escape');
  await mode.selectOption('marginals');
  await mode.selectOption('table');
  await expect(headers).toHaveText(['variate', 'mean', 'ess', 'R̂', 'mcse']);
});
