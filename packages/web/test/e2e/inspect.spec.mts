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
  for (const [model, text] of [
    ['M1', 'sigma * 3'],
    ['M2', 'sigma * 6'],
  ]) {
    await pane.getByLabel('Source ' + model).click();
    const source = pane.getByRole('region', { name: 'Source for ' + model });
    // The editor renders only the lines in view.
    await expect(async () => {
      await source.locator('.cm-scroller').evaluate((el) => {
        const end = el.scrollTop + el.clientHeight >= el.scrollHeight - 1;
        el.scrollTop = end ? 0 : el.scrollTop + el.clientHeight / 2;
      });
      await expect(source).toContainText(text, { timeout: 500 });
    }).toPass({ timeout: 20000 });
  }
  await pane.locator('[data-sample]').last().click();
  await expect(pane.locator('.cp-pair b')).toHaveCount(2);
});

async function inspectPoint(page: Page) {
  await expect(page.locator('#ix-pane [role=status]')).toBeEmpty();
  return JSON.parse(await page.locator('#ix-point').inputValue());
}

test('Inspect separates the prior batch from the scan grid and preserves manual fixes across draws', async ({
  page,
}) => {
  await page.goto('index.html#/files/examples/linear-regression.flatppl?target=Pi_post');
  await page.locator('#ix-tab').click();
  await ready(page);
  const prior = page.locator('#ix-prior');
  const draws = prior.getByLabel('Draws', { exact: true });
  await expect(draws).toHaveValue('48');
  await draws.fill('0');
  await expect(prior.getByRole('button', { name: /^Sample/ })).toBeDisabled();
  await draws.fill('73');
  await prior.getByText('Prior ▾').click();
  await prior.getByLabel('Prior seed').fill('123');
  await prior.getByRole('button', { name: /^Sample/ }).click();
  await expect(page.locator('#ix-index')).toHaveAttribute('max', '73');
  await expect(page.locator('.ix-draws')).toContainText('Prior · seed 123');
  const first = await inspectPoint(page);
  await prior.getByText('+ Add').click();
  await expect(page.locator('#ix-index')).toHaveAttribute('max', '146');
  expect(await inspectPoint(page)).toEqual(first);
  await page.locator('#ix-resolution').fill('31');
  await page.locator('#ix-pane [data-action=bounds]').click();
  expect(await inspectPoint(page)).toEqual(first);
  await expect(page.locator('#ix-pane [data-action=profile]')).toHaveText(/3[12] fits/);
  const beta = page.getByLabel('beta value', { exact: true });
  await beta.fill('2.25');
  await beta.press('Enter');
  const held = await inspectPoint(page);
  expect(held).toEqual({ ...first, beta: 2.25 });
  const index = page.locator('#ix-index');
  await index.fill((await index.inputValue()) === '1' ? '2' : '1');
  await index.press('Enter');
  const next = await inspectPoint(page);
  expect(next.sigma).not.toEqual(held.sigma);
  expect(next.beta).toEqual(2.25);
  await expect(page.getByLabel('beta value source')).toHaveValue('manual');
  await page.locator('#ix-pane [data-action=clear-values]').click();
  const raw = await inspectPoint(page);
  expect(raw.beta).not.toEqual(2.25);
  expect(+(await beta.inputValue())).toBeCloseTo(raw.beta, 5);
  await page.locator('#ix-pane [data-action=median]').click();
  await expect(page.locator('#ix-pane [data-action=median]')).toBeDisabled();
});

test('Inspect uses named points, the real fitted MLE and MAP, and session points', async ({ page }) => {
  await page.goto('index.html#/files/examples/linear-regression.flatppl?target=Pi_post');
  await page.locator('#ix-tab').click();
  await ready(page);
  const base = page.locator('#ix-base');
  const actions = (s: string) => page.locator('#ix-pane [data-action=' + s + ']');
  const draw = await inspectPoint(page);
  await page.getByLabel('beta value source').selectOption('fit:mle');
  const fixed = await inspectPoint(page);
  expect(fixed.alpha).toEqual(draw.alpha);
  expect(fixed.sigma).toEqual(draw.sigma);
  expect(fixed.beta).toBeCloseTo(2.342857143, 5);
  await base.selectOption('L_input');
  expect(await inspectPoint(page)).toEqual({ alpha: 0.55, beta: 2.34, sigma: 0.11 });
  await actions('mle').click();
  const mle = await inspectPoint(page);
  // Least squares on the four data rows. The MLE variance uses n, not n-2.
  expect(mle.alpha).toBeCloseTo(0.545714286, 5);
  expect(mle.beta).toBeCloseTo(2.342857143, 5);
  expect(mle.sigma).toBeCloseTo(0.111483503, 5);
  await actions('save').click();
  await expect(base).toHaveValue('Point 1');
  await actions('map').click();
  const map = await inspectPoint(page);
  expect(map.sigma).toBeGreaterThan(mle.sigma);
  await base.selectOption('Point 1');
  expect(await inspectPoint(page)).toEqual(mle);
  await base.selectOption('draw:Prior');
  expect(await inspectPoint(page)).toEqual(draw);
  await page.getByLabel('sigma value source').selectOption({ label: 'MAP' });
  expect(await inspectPoint(page)).toEqual({ ...draw, sigma: map.sigma });
  await page.getByLabel('beta value source').selectOption({ label: 'L_input' });
  expect(await inspectPoint(page)).toEqual({ ...draw, beta: 2.34, sigma: map.sigma });
});

test('Inspect fixes beta to posterior summaries, profiles only sigma and keeps retained draws', async ({ page }) => {
  await page.goto('index.html#/files/examples/linear-regression.flatppl?target=Pi_post');
  await page.locator('#ix-tab').click();
  await ready(page);
  await page.locator('#ix-pane [data-action=plots]').click();
  await page.getByTitle(/^Posterior inference backend/).selectOption('is');
  await page.getByRole('button', { name: /^Sample(?: ●)?$/ }).click();
  await page.getByRole('button', { name: 'Open distribution of alpha' }).waitFor();
  await page.locator('#ix-tab').click();
  await ready(page);
  const base = page.locator('#ix-base');
  await expect(base).toHaveValue('draw:Posterior');
  const start = await inspectPoint(page);
  const source = page.getByLabel('beta value source');
  const stats = [];
  for (const key of ['mean', '0.5', '0.75', '0.99']) {
    await source.selectOption(key);
    const point = await inspectPoint(page);
    expect(point.sigma).toEqual(start.sigma);
    stats.push(point.beta);
  }
  expect(stats[3]).toBeGreaterThan(stats[2]);
  expect(stats[2]).toBeGreaterThan(stats[1]);
  await source.selectOption('custom');
  await page.getByLabel('beta quantile').fill('0.875');
  await page.locator('#ix-apply').click();
  const point = await inspectPoint(page);
  expect(point.beta).toBeGreaterThanOrEqual(stats[2]);
  expect(point.beta).toBeLessThanOrEqual(stats[3]);
  await expect(page.locator('#ix-pane')).toContainText('Refit sigma at each grid point');
  await page.locator('#ix-pane [data-action=profile]').click();
  await expect(page.locator('.ix-legend')).toContainText('Profile posterior');
  await base.selectOption('draw:Prior');
  await expect(page.locator('#ix-pane')).toContainText('Prior · seed');
  await expect(source.locator('option[value=mean]')).toHaveCount(0);
  await base.selectOption('draw:Posterior');
  expect(await inspectPoint(page)).toEqual(start);
});

test('vector values stay editable when the scan projects a generated quantity', async ({ page }) => {
  await page.goto('index.html#/files/examples/eight-schools.flatppl?target=Pi_post');
  await page.locator('#ix-tab').click();
  await ready(page);
  const fields = page.locator('details[data-vector]').filter({ hasText: 'school_offset' });
  await fields.locator('summary').click();
  const cell = page.getByLabel('school_offset[6] value', { exact: true });
  await cell.fill('1.125');
  await cell.press('Enter');
  expect((await inspectPoint(page)).school_offset[5]).toEqual(1.125);
  await page.locator('#ix-quantity').selectOption('theta');
  await expect(page.locator('#ix-component')).toBeVisible();
  await page.locator('#ix-component').fill('6');
  await page.locator('#ix-component').blur();
  const ref = await inspectPoint(page);
  expect(ref.school_offset[5]).toEqual(1.125);
  await expect(page.locator('.ix-help')).toContainText(
    'theta[6] = ' + Number((ref.mu + ref.tau * 1.125).toPrecision(5))
  );
});
