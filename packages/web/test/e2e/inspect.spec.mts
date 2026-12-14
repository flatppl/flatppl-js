import { expect, test, type Page } from '@playwright/test';

async function ready(page: Page) {
  const button = page.locator('#ix-pane [data-action=retry]');
  await page.locator('#ix-chart').or(button).first().waitFor();
  if (await button.isVisible()) await button.click();
  await expect(page.locator('#ix-chart svg')).toBeVisible();
}

test('Inspect keeps the anchor while zooming, ranks observations, and projects a generated component', async ({
  page,
}) => {
  await page.goto('index.html#/files/examples/linear-regression.flatppl?target=Pi_post');
  await page.locator('#ix-tab').click();
  await ready(page);
  await expect(page.locator('#ix-pane')).toContainText('Prior · seed');
  const anchor = await page.locator('#ix-point').inputValue();
  await page.locator('#ix-lo').fill('-1');
  await page.locator('#ix-hi').fill('1');
  await page.locator('#ix-pane [data-action=bounds]').click();
  await expect(page.locator('#ix-pane [role=status]')).toBeEmpty();
  await expect(page.locator('#ix-chart')).toContainText('-1');
  await expect(page.locator('#ix-point')).toHaveValue(anchor);
  await page.locator('#ix-view').selectOption('Observations');
  await expect(page.locator('#ix-table tbody tr')).toHaveCount(4);
  await page.locator('#ix-labels').setInputFiles({
    name: 'linear.analysis.json',
    mimeType: 'application/json',
    buffer: Buffer.from(
      JSON.stringify({
        labels: { y: 'Response' },
        groups: { A: [{ binding: 'y', rows: [2, 4] }], B: [{ binding: 'y', rows: [2] }] },
      })
    ),
  });
  await page.locator('#ix-group').selectOption('A');
  await expect(page.locator('#ix-table tbody tr')).toHaveCount(2);
  await page.getByRole('button', { name: 'Response [2]' }).click();
  await expect(page.locator('#ix-source')).toContainText('Normal.');
  await page.locator('#ix-quantity').selectOption('means');
  await expect(page.locator('#ix-component')).toBeVisible();
  await page.locator('#ix-vary').selectOption('beta');
  await expect(page.locator('#ix-pane')).toContainText('Fixed scan · beta');
  await page.locator('#cp-tab').click();
  await expect(page.locator('#ix-pane')).toBeHidden();
  await page.locator('#graph-toggle').click();
  await expect(page.locator('#main')).toBeVisible();
});

test('a Plots distribution and a pinned branch open their retained draws in Inspect', async ({ page }) => {
  await page.goto('index.html#/files/examples/linear-regression.flatppl?target=Pi_post');
  await page.getByTitle(/^Posterior inference backend/).selectOption('is');
  await page.getByRole('button', { name: /^Sample(?: ●)?$/ }).click();
  await page.getByRole('button', { name: 'Open distribution of alpha' }).click();
  await page.locator('#plot-panel').getByRole('button', { name: 'Inspect', exact: true }).click();
  await ready(page);
  await expect(page.locator('#ix-pane')).toContainText('Posterior');
  const anchor = await page.locator('#ix-point').inputValue();
  await page.locator('#ix-tab').click();
  await page.locator('#cp-pin-model').click();
  await page.locator('#cp-tab').click();
  await page.locator('#cp-pane .cp-actions summary').first().click();
  await page.locator('#cp-pane [data-do=inspect]').first().click();
  await ready(page);
  await expect(page.locator('#ix-point')).toHaveValue(anchor);
});

test('profiles require a click, mark failures and clear when the coordinate changes', async ({ page }) => {
  await page.goto('index.html#/files/examples/linear-regression.flatppl?target=Pi_post');
  await page.locator('#ix-tab').click();
  await ready(page);
  const button = page.locator('#ix-pane [data-action=profile]');
  const legend = page.locator('#ix-pane .ix-legend');
  await expect(legend).not.toContainText('Profile');
  await button.click();
  await expect(legend).toContainText('Profile posterior');
  await expect(page.locator('#ix-pane')).toContainText('Analytic gradient');
  await page.locator('#ix-objective').selectOption('likelihood');
  await button.click();
  await expect(legend).toContainText('Profile likelihood');
  await page.locator('#ix-quantity').selectOption('means');
  await expect(page.locator('#ix-component')).toBeVisible();
  await expect(legend).not.toContainText('Profile');
  await button.click();
  await expect(legend).toContainText('Profile posterior');
  await expect(page.locator('#ix-pane')).toContainText('Numerical gradient');
  await page.locator('#ix-pane [data-action=unprofile]').click();
  await expect(legend).not.toContainText('Profile');
});

test('estimate on retained draws then open a fresh branch with the original intact', async ({ page }) => {
  await page.goto('index.html#/files/examples/linear-regression.flatppl?target=Pi_post');
  await page.getByTitle(/^Posterior inference backend/).selectOption('is');
  await page.getByRole('button', { name: /^Sample(?: ●)?$/ }).click();
  await page.getByRole('button', { name: 'Open distribution of alpha' }).click();
  await page.locator('#ix-tab').click();
  await ready(page);
  await page.locator('#ix-pane [data-action=change]').first().click();
  await expect(page.locator('#ix-refit')).toBeDisabled();
  await expect(page.locator('#ix-editor .cm-content')).toBeEditable();
  await page.locator('#ix-propose').click();
  await expect(page.locator('#ix-diff')).toContainText('sigma * 6');
  await page.locator('#ix-estimate').click();
  await expect(page.locator('#ix-result')).toContainText('Weight ESS');
  await expect(page.locator('#ix-result')).toContainText('Reweighted');
  await page.locator('#ix-refit').click();
  const pane = page.locator('#cp-pane');
  await expect(pane).toBeVisible();
  await expect(pane.locator('.cp-model')).toHaveCount(2);
  await expect(pane.getByLabel('Sampler M2', { exact: true })).toHaveValue('is');
  await expect(pane.locator('.cp-stat tbody tr').last()).toContainText('No draws');
  await pane.getByLabel('Source M1').click();
  await expect(pane.locator('.cp-source')).toContainText('sigma * 3');
  await pane.getByLabel('Source M2').click();
  await expect(pane.locator('.cp-source')).toContainText('sigma * 6');
  await pane.locator('[data-sample]').last().click();
  await expect(pane.locator('.cp-pair b')).toHaveCount(2);
});
