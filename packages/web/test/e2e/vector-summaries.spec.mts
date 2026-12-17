import { expect, test } from '@playwright/test';

type Series = { name: string; data: number[] | [number, number][] };
declare global {
  interface Window {
    echarts: { getInstanceByDom(el: Element): {
      getOption(): { series: Series[]; xAxis: { data: string[] }[] };
    } | undefined };
    releasePredictive(): void;
    predictiveCalls: number;
  }
}

async function selectOnlyCurve(page: import('@playwright/test').Page, name: string) {
  await page.getByRole('button', { name: /^Curves \(/ }).click();
  const curves = page.getByRole('group', { name: 'Curves', exact: true });
  await curves.getByRole('checkbox', { name, exact: true }).check();
  const selectedNames = await curves.getByRole('checkbox', { checked: true })
    .evaluateAll(inputs => inputs.map(input => (input as HTMLInputElement).labels![0].textContent!.trim()));
  for (const other of selectedNames) {
    if (other !== name) await curves.getByRole('checkbox', { name: other, exact: true }).uncheck();
  }
  await page.keyboard.press('Escape');
}

test('Fit starts from the selected model preset and keeps edits', async ({ page }) => {
  await page.route('**/examples/linear-regression.flatppl', async route => {
    const response = await route.fetch();
    const body = await response.text() + '\nPi_post_fit_start = [0.2, 1.8, 0.3]\n';
    await route.fulfill({ response, body });
  });
  await page.goto('index.html#/files/examples/linear-regression.flatppl?target=Pi_post');
  await page.getByRole('button', { name: 'Fit…' }).click();
  await expect(page.getByLabel('Start alpha')).toHaveValue('0.2');
  await expect(page.getByLabel('Start beta')).toHaveValue('1.8');
  await expect(page.getByLabel('Start sigma')).toHaveValue('0.3');
  await page.getByLabel('Start alpha').fill('0.4');
  await page.getByLabel('Objective', { exact: true }).selectOption('mle');
  await expect(page.getByLabel('Start alpha')).toHaveValue('0.4');
});

test('Fit overlays fitted responses and measurements without sampling', async ({ page }) => {
  await page.goto('index.html#/files/examples/linear-regression.flatppl?target=Pi_post');
  await page.getByRole('button', { name: 'Fit…' }).click();
  await page.getByLabel('Objective', { exact: true }).selectOption('mle');
  await page.locator('.fit-run').click();
  const fit = page.locator('.fit-results');
  await fit.getByLabel('Generated quantity').selectOption('means');
  await fit.getByRole('button', { name: 'Plot curves' }).click();
  const series = () => fit.locator('[_echarts_instance_]').evaluate(el =>
    window.echarts.getInstanceByDom(el)?.getOption().series.map(s => s.data as [number, number][]));
  // The straight-line MLE passes through (1.325, 3.65) with slope 0.205 / 0.0875.
  await expect.poll(async () => (await series())?.[0]?.map(p => p[0])).toEqual([1, 2, 3, 4]);
  const rows = fit.getByRole('group', { name: 'Fit curve' });
  await rows.first().getByLabel('X', { exact: true }).selectOption('observations.x');
  await fit.getByRole('button', { name: 'Add curve' }).click();
  await rows.last().getByLabel('Y', { exact: true }).selectOption('observations.response');
  const xs = [1.1, 1.5, 1.3, 1.4];
  await expect.poll(async () => (await series())?.[1]).toEqual(xs.map((x, i) => [x, [3.2, 4.1, 3.4, 3.9][i]]));
  const [line] = (await series())!;
  expect(line.map(p => p[0])).toEqual(xs);
  for (const [x, y] of line) expect(y).toBeCloseTo(3.65 + (x - 1.325) * 0.205 / 0.0875, 4);
  const draw = rows.last().getByLabel('Draw as');
  await draw.selectOption('residual');
  await rows.last().getByLabel('Reference').selectOption('means');
  const residuals = [3.2, 4.1, 3.4, 3.9].map((y, i) => y - line[i][1]);
  await expect.poll(async () => (await series())?.[1].map(p => p[1])).toEqual(residuals);
  await draw.selectOption('pull');
  await rows.last().getByLabel('Y uncertainty').selectOption('sigma');
  const sigma = Math.sqrt(residuals.reduce((sum, r) => sum + r * r, 0) / 4);
  await expect.poll(async () => (await series())?.[1][2][1]).toBeCloseTo(residuals[2] / sigma, 4);
  await draw.selectOption('errors');
  await expect.poll(async () => (await series())?.[1][0].length).toBe(4);
  const point: number[] = (await series())![1][0];
  expect(point[2]).toBeCloseTo(3.2 - sigma, 4);
  expect(point[3]).toBeCloseTo(3.2 + sigma, 4);
  await draw.selectOption('ratio');
  await expect.poll(async () => (await series())?.[1][1][1]).toBeCloseTo(4.1 / line[1][1], 5);
  for (const style of ['step', 'bar']) {
    await draw.selectOption(style);
    await expect.poll(async () => (await series())?.[1][0]).toEqual([1.1, 3.2]);
  }
  await rows.last().getByRole('button', { name: 'Remove curve' }).click();
  await expect(rows).toHaveCount(1);
  await fit.getByRole('button', { name: 'Values' }).click();
  await expect(fit.locator('output')).toContainText('3.122');
  await expect(fit.locator('canvas')).toHaveCount(0);
});

test('Fit combines joint contours, a fitted point, and two separate profiles', async ({ page }) => {
  await page.goto('index.html#/files/examples/linear-regression.flatppl?target=Pi_post');
  await page.getByRole('button', { name: 'Fit…' }).click();
  await page.getByLabel('Objective', { exact: true }).selectOption('mle');
  await page.getByLabel('Uncertainty', { exact: true }).selectOption('contour-profiles');
  await page.getByLabel('Parameter', { exact: true }).selectOption({ label: 'alpha' });
  await page.getByLabel('Second parameter').selectOption({ label: 'beta' });
  await page.locator('.fit-run').click();
  const fit = page.locator('.fit-results');
  await expect(fit.getByRole('status').first()).toContainText('alpha · 1σ');
  await expect(fit.getByRole('status').first()).toContainText('beta · 1σ');
  const result = await fit.locator('[_echarts_instance_]').evaluate(el => {
    const option = window.echarts.getInstanceByDom(el)!.getOption();
    return { axes: option.xAxis.length, lines: option.series.filter(s => s.data.length > 2).map(s => s.name) };
  });
  expect(result.axes).toBe(3);
  expect(result.lines).toEqual(['1σ', '2σ', '3σ', 'alpha', 'beta']);
});

test('Fit scans a user grid and distinguishes its best point from the continuous fit', async ({ page }) => {
  await page.goto('index.html#/files/examples/linear-regression.flatppl?target=Pi_post');
  await page.getByRole('button', { name: 'Fit…' }).click();
  await page.getByLabel('Uncertainty', { exact: true }).selectOption('grid');
  await page.getByLabel('X grid').fill('0, 0.5, 1');
  await expect(page.getByLabel('Restart each point from Start')).not.toBeChecked();
  await expect(page.getByLabel('Fit tolerance')).toHaveValue('0.0003');
  await page.getByLabel('Y grid').fill('2, 2.3, 2.5, 3');
  await page.locator('.fit-run').click();
  const fit = page.locator('.fit-results');
  await expect(fit.getByRole('status').first()).toContainText('3 × 4 profile grid · Best grid point');
  await expect(fit.locator('canvas').first()).toBeVisible();
  await page.getByLabel('Optimizer', { exact: true }).selectOption('migrad');
  await expect(page.getByLabel('Uncertainty', { exact: true })).toHaveValue('grid');
  await expect(page.getByLabel('X grid')).toHaveValue('0, 0.5, 1');
  await expect(page.getByLabel('Fit tolerance')).toBeHidden();
  await page.locator('.fit-run').click();
  await expect(fit.getByRole('status').first()).toContainText('MIGRAD');
  await expect(fit.getByRole('status').first()).toContainText('3 × 4 profile grid · Best grid point');
  await expect(fit.locator('canvas').first()).toBeVisible();
  await page.getByLabel('Optimizer', { exact: true }).selectOption('lbfgs');
  await expect(page.getByLabel('Fit tolerance')).toBeVisible();
});

test('Fit scans model parameters and interpolates contours on the supplied display axes', async ({ page }) => {
  await page.route('**/examples/linear-regression.flatppl', async route => {
    const response = await route.fetch();
    const body = await response.text() + `
alpha_grid = record(alpha = [0.0, 0.5, 1.0], offset = [10.0, 8.0, 2.0])
profile_grid_settings = record(tolerance = 1e-6, restart = true)
beta_grid = record(beta = [2.0, 2.3, 2.5, 3.0], slope = [20.0, 23.0, 25.0, 30.0])
bad_grid = record(alpha = [0.0, 0.5, 1.0], offset = [1.0, 1.0, 2.0])
`;
    await route.fulfill({ response, body });
  });
  await page.goto('index.html#/files/examples/linear-regression.flatppl?target=Pi_post');
  await page.getByRole('button', { name: 'Fit…' }).click();
  await page.getByLabel('Uncertainty', { exact: true }).selectOption('grid');
  await expect(page.getByLabel('X grid')).toHaveValue('alpha_grid');
  await expect(page.getByLabel('Restart each point from Start')).toBeChecked();
  await expect(page.getByLabel('Fit tolerance')).toHaveValue('0.000001');
  await expect(page.getByLabel('Y grid')).toHaveValue('beta_grid');
  const fit = page.locator('.fit-results');
  await page.locator('.fit-run').click();
  await expect(fit.getByRole('status').first()).toContainText('3 × 4 profile grid');
  const best = await fit.locator('[_echarts_instance_]').first().evaluate(el => {
    const chart = window.echarts.getInstanceByDom(el)!.getOption();
    return chart.series.find(s => s.name === 'Best grid point')?.data[0];
  });
  // The minimum of the penalized residual sum of squares is at (1, 2).
  expect(best).toEqual([2, 20]);
  await page.getByLabel('X grid').fill('bad_grid');
  await page.locator('.fit-run').click();
  await expect(fit.getByRole('status').first()).toContainText('increase or decrease strictly');
});

test('vector display settings change the bands and scale on a fitted quantity', async ({ page }) => {
  await page.goto('index.html#/files/examples/linear-regression.flatppl?target=Pi_post');
  await page.getByTitle(/^Posterior inference backend/).selectOption('is');
  await page.getByRole('button', { name: /^Sample(?: ●)?$/ }).click();
  await page.getByTitle('View mode for this record measure').selectOption({ label: 'Intervals by index' });
  await selectOnlyCurve(page, 'means');
  // A redraw disposes the chart and builds a new one, so a read can land between the two.
  const read = () => page.locator('#plot-panel [_echarts_instance_]').evaluate(el => {
    const chart = window.echarts.getInstanceByDom(el);
    return chart ? chart.getOption().series.map(s => ({ name: s.name, value: s.data[0] as number })) : null;
  });
  const series = async () => {
    for (;;) {
      const found = await read().catch(() => null);
      if (found) return found;
      await page.waitForTimeout(50);
    }
  };
  await expect.poll(async () => (await series()).map(s => s.name)).toContain('Median');
  const median = (await series()).find(s => s.name === 'Median')!.value;

  await page.getByRole('button', { name: 'Quantiles ▾' }).click();
  const levels = page.getByRole('textbox', { name: 'Quantiles' });
  await levels.fill('0.1585, 0.5, 0.8415');
  await levels.press('Enter');
  await page.getByRole('button', { name: 'Quantiles ▾' }).click();

  await page.getByRole('button', { name: 'Show ▾' }).click();
  await page.getByRole('combobox', { name: 'Plot', exact: true }).selectOption('band');
  await page.getByRole('checkbox', { name: 'Mean', exact: true }).check();
  await page.getByRole('checkbox', { name: 'Standard deviation band' }).check();
  const multiplier = page.getByRole('spinbutton', { name: 'Standard deviation multiplier' });
  await multiplier.fill('2.5');
  await multiplier.press('Tab');
  await expect.poll(async () => (await series()).map(s => s.name).filter(Boolean))
    .toEqual(['Q0.1585–Q0.8415', 'Mean ± 2.5 SD', 'Median', 'Mean']);
  const [base, width] = await series();

  await page.keyboard.press('Escape');
  await page.getByRole('button', { name: 'Axes ▾' }).click();
  await page.getByRole('combobox', { name: 'Y scale' }).selectOption('log');
  const [logBase, logWidth] = await series();
  expect(logBase.value).toBeCloseTo(Math.log10(base.value), 10);
  expect(logBase.value + logWidth.value).toBeCloseTo(Math.log10(base.value + width.value), 10);
  expect((await series()).find(s => s.name === 'Median')!.value).toBeCloseTo(Math.log10(median), 10);

  await page.getByRole('button', { name: 'Axes ▾' }).click();
  await page.getByRole('button', { name: 'Show ▾' }).click();
  await page.getByRole('checkbox', { name: 'Median', exact: true }).uncheck();
  await page.keyboard.press('Escape');
  await expect.poll(async () => (await series()).map(s => s.name)).not.toContain('Median');
});

test('posterior predictions run on demand and a late result preserves the active curve selection', async ({ page }) => {
  await page.goto('index.html#/files/examples/linear-regression.flatppl?target=Pi_post');
  const backend = page.getByTitle(/^Posterior inference backend/);
  await backend.waitFor();
  await page.evaluate(() => {
    window.predictiveCalls = 0;
    const predictive = window.FlatPPLEngine.posteriorPredictive;
    const build = predictive.buildPosteriorPredictive;
    const ready = new Promise<void>(resolve => { window.releasePredictive = resolve; });
    predictive.buildPosteriorPredictive = async (...args: unknown[]) => {
      window.predictiveCalls++;
      const result = await build(...args);
      await ready;
      return result;
    };
  });
  await backend.selectOption('is');
  await page.getByRole('button', { name: /^Sample(?: ●)?$/ }).click();
  const mode = page.getByTitle('View mode for this record measure');
  await expect(mode.locator('option[value="ppc"]')).toHaveCount(1);
  expect(await page.evaluate(() => window.predictiveCalls)).toBe(0);
  await mode.selectOption('ppc');
  await expect(page.getByText('Drawing posterior predictions…')).toBeVisible();
  expect(await page.evaluate(() => window.predictiveCalls)).toBe(1);
  await mode.selectOption({ label: 'Intervals by index' });
  await page.getByRole('button', { name: /^Curves \(/ }).click();
  const curves = page.getByRole('group', { name: 'Curves', exact: true });
  const means = curves.getByRole('checkbox', { name: 'means', exact: true });
  await means.uncheck();
  await means.focus();

  await page.evaluate(() => window.releasePredictive());
  await expect(mode.locator('option[value="ppc"]')).toHaveCount(1);
  await expect(mode).toHaveValue('intervals');
  await expect(curves).toBeVisible();
  await expect(means).toBeFocused();
  await expect(means).not.toBeChecked();
  await means.check();
  await page.keyboard.press('Escape');
  await mode.selectOption('ppc');
  await expect(page.locator('#plot-panel').getByText('y', { exact: true })).toBeVisible();
  await expect(page.locator('#plot-panel .plot-values')).toContainText('of 4 observed');
  await page.getByLabel('Predictive check').selectOption('mean');
  await expect(page.locator('#plot-panel .plot-median')).toContainText('Observed 3.65');
  expect(await page.evaluate(() => window.predictiveCalls)).toBe(1);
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
  async function fittedSummary(size: number) {
    const snapshot = await page.waitForFunction(count => {
      const el = document.querySelector('#plot-panel .vector-summary-chart');
      const series = el && window.echarts.getInstanceByDom(el)?.getOption()?.series;
      const medians = series?.find(s => s.name === 'Median')?.data as number[] | undefined;
      const interval = series?.find(s => s.name === 'Q0.05–Q0.95')?.data as [number, number][] | undefined;
      return medians?.length === count && interval ? { medians, interval } : null;
    }, size);
    return (await snapshot.jsonValue())!;
  }

  await selectOnlyCurve(page, 'noise_pair');
  const { medians: [noise, doubled] } = await fittedSummary(2);
  expect(noise).toBeGreaterThan(0);
  expect(doubled).toBeCloseTo(2 * noise, 12);

  await selectOnlyCurve(page, 'twice_noise');
  const { medians, interval: [lower, upper] } = await fittedSummary(1);
  expect(medians).toEqual([doubled]);
  expect(lower[0]).toBe(upper[0]);
  expect(lower[1]).toBeLessThan(doubled);
  expect(upper[1]).toBeGreaterThan(doubled);
});

for (const target of ['Pi_prior', 'Pi_post']) {
  test(`generated scalar quantities from vector and scalar draws appear in tables and marginals for ${target}`, async ({ page }) => {
    await page.goto('index.html#/files/physics/historical/Brookhaven-Kaons/cp-violation.flatppl?target=' + target);
    if (target === 'Pi_post') {
      await page.getByTitle(/^Posterior inference backend/).selectOption('nuts');
      await page.getByRole('button', { name: /^Sample(?: ●)?$/ }).click();
    }
    const mode = page.getByTitle('View mode for this record measure');
    await mode.selectOption('table');
    const generated = page.getByText('Generated:', { exact: true }).locator('..');
    await generated.getByRole('button').click();
    const ratio = 'charged_branching_ratio';
    await generated.getByRole('checkbox', { name: ratio }).check();
    await generated.getByRole('checkbox', { name: 'central_rate' }).check();

    const table = page.locator('#plot-panel table');
    const mean = (name: string) => table.getByRole('row').filter({ has: page.getByRole('cell', { name, exact: true }) })
      .getByRole('cell').nth(1).innerText().then(Number);
    expect(await mean('central_rate')).toBeGreaterThan(0);
    // The table rounds the displayed means to four decimal places below one.
    expect(await mean(ratio)).toBeCloseTo((await mean('signal_events')) / 22700, 4);

    await mode.selectOption('marginals');
    const labels = await page.locator('#plot-panel [_echarts_instance_]').evaluate(el =>
      window.echarts.getInstanceByDom(el)!.getOption().xAxis[0].data);
    expect(labels).toContain('central_rate');
    expect(labels).toContain(ratio);
  });
}

test('prior predictive uses the chosen draws on demand and keeps the selected quantiles', async ({ page }) => {
  await page.goto('index.html#/files/examples/linear-regression.flatppl?target=Pi_prior');
  const panel = page.locator('#plot-panel');
  const mode = panel.getByLabel('Plot view');
  await mode.waitFor();
  await page.evaluate(() => {
    window.predictiveCalls = 0;
    const predictive = window.FlatPPLEngine.posteriorPredictive;
    const build = predictive.buildPosteriorPredictive;
    predictive.buildPosteriorPredictive = async (...args: unknown[]) => {
      window.predictiveCalls++;
      return build(...args);
    };
  });
  await panel.getByRole('button', { name: '+ Add' }).click();
  await expect(panel.locator('.plot-stats')).toContainText('2,000 draws');
  await mode.selectOption('intervals');
  await selectOnlyCurve(page, 'means');
  await panel.getByRole('button', { name: 'Quantiles ▾' }).click();
  await panel.getByLabel('Quantile presets').selectOption('0.25, 0.5, 0.75');
  expect(await page.evaluate(() => window.predictiveCalls)).toBe(0);
  await mode.selectOption({ label: 'Prior predictive' });
  await expect(panel.locator('.plot-values')).toContainText('of 4 observed inside Q0.25–Q0.75');
  await panel.getByLabel('Predictive check').selectOption('mean');
  await expect(panel.locator('.plot-median')).toContainText('Observed 3.65');
  await mode.selectOption('overview');
  await mode.selectOption('ppc');
  await expect(panel.locator('.plot-median')).toContainText('Observed 3.65');
  expect(await page.evaluate(() => window.predictiveCalls)).toBe(1);
});

test('Compare can sample two posteriors from one source and change one independently', async ({ page }) => {
  await page.goto('index.html#/files/physics/MADMAX/axion-coupling.flatppl?target=Pi_post');
  const pin = page.locator('#cp-pin-model');
  await pin.click();
  await page.locator('#cp-tab').click();
  await pin.click();
  const pane = page.locator('#cp-pane');
  const second = pane.getByLabel('Posterior M2');
  await pane.getByLabel('Sampler M1', { exact: true }).selectOption('is');
  await pane.getByLabel('Sampler M2', { exact: true }).selectOption('is');
  await second.selectOption('Pi_conservative');
  await expect(pane.getByLabel('Posterior M1')).toHaveValue('Pi_post');
  await expect(page.getByLabel('Posterior to compare')).toHaveValue('Pi_post');
  await expect(pane.locator('.cp-id').nth(1)).toContainText('2 fields');
  await expect(pane.locator('.cp-choice input[value=calibration_1]')).toBeDisabled();
  await pane.getByRole('checkbox', { name: 'coupling_1', exact: true }).check();
  await pane.getByRole('button', { name: 'Sample pending' }).click();
  const results = pane.locator('.cp-pair');
  await expect(results).toHaveCount(2);
  const first = await results.first().textContent();
  expect(await results.last().textContent()).not.toBe(first);
  await second.selectOption('Pi_post');
  await expect(pane.locator('.cp-id').nth(1)).toContainText('4 fields');
  await expect(pane.getByLabel('Sampler M2', { exact: true })).toHaveValue('is');
  await expect(results).toHaveCount(1);
  await expect(results.first()).toHaveText(first!);
  await expect(pane.locator('.cp-stat tbody tr').last()).toContainText('No draws');
});

test('Sample pending queues branches in order and skips a cancelled fit', async ({ page }) => {
  await page.goto('index.html#/files/examples/linear-regression.flatppl?target=Pi_post');
  const pane = page.locator('#cp-pane');
  await page.locator('#cp-pin-model').click();
  await page.locator('#cp-tab').click();
  await pane.getByLabel('Sampler M1', { exact: true }).selectOption('is');
  for (let i = 0; i < 2; i++) {
    await pane.getByLabel('Branch actions M1').click();
    await pane.getByRole('button', { name: 'Duplicate', exact: true }).click();
  }
  await pane.locator('.cp-choice input[value=alpha]').check();
  // Check and cancel in the same event turn, even if the first fit is very fast.
  const initial = await pane.getByRole('button', { name: 'Sample pending' }).evaluate(button => {
    (button as HTMLButtonElement).click();
    const actions = document.querySelectorAll<HTMLButtonElement>('#cp-pane [data-do=stop]');
    const labels = Array.from(actions, b => b.textContent);
    actions[1].click();
    return labels;
  });
  expect(initial).toEqual(['Stop', 'Cancel', 'Cancel']);
  const rows = pane.locator('.cp-stat tbody tr');
  await expect(rows.nth(2).locator('.cp-prob')).toBeVisible();
  await expect(rows.first().locator('.cp-prob')).toBeVisible();
  await expect(rows.nth(1)).toContainText('No draws');
  await expect(pane.locator('[data-do=stop]')).toHaveCount(0);
});

test('Compare shows every sampled and generated vector component with its own controls', async ({ page }) => {
  await page.goto('index.html#/files/examples/eight-schools.flatppl?target=Pi_post');
  const pane = page.locator('#cp-pane');
  await page.locator('#cp-pin-model').click();
  await page.locator('#cp-tab').click();
  await pane.getByLabel('Sampler M1', { exact: true }).selectOption('is');
  await pane.getByRole('button', { name: 'Select all' }).click();
  await pane.locator('[data-sample]').click();
  const labels = ['mu', 'tau', ...['school_offset', 'theta'].flatMap(name =>
    Array.from({ length: 8 }, (_, i) => name + '[' + (i + 1) + ']'))];
  await expect(pane.locator('.cp-qhead code')).toHaveText(labels);
  await expect(pane.locator('.cp-pair code')).toHaveText(labels);
  const first = pane.getByLabel('Threshold for theta[1]', { exact: true });
  const last = pane.getByLabel('Threshold for theta[8]', { exact: true });
  const cutoff = await last.getAttribute('title');
  await first.fill('1.234567890123456');
  await pane.getByLabel('Large plot for theta[8]').selectOption('ecdf');
  await expect(pane.locator('.cp-graph')).toHaveCount(1);
  await pane.getByRole('button', { name: 'Clear all' }).click();
  await expect(pane.locator('.cp-output')).toHaveCount(0);
  await pane.locator('.cp-choice input[value=theta]').check();
  await expect(pane.locator('.cp-output')).toHaveCount(8);
  await expect(first).toHaveAttribute('title', '1.234567890123456');
  await expect(last).toHaveAttribute('title', cutoff!);
  await expect(pane.getByLabel('Large plot for theta[8]')).toHaveValue('ecdf');
});

test('Compare keeps named setups, exact thresholds and directed differences independent', async ({ page }) => {
  await page.goto('index.html#/files/examples/linear-regression.flatppl?target=Pi_post');
  const pane = page.locator('#cp-pane');
  const pin = page.locator('#cp-pin-model');
  await pin.click();
  await page.locator('#cp-tab').click();
  await pane.getByLabel('Rename M1').fill('Original');
  await pane.getByLabel('Sampler M1', { exact: true }).selectOption('nuts');
  await pane.locator('[data-do=edit]').click();
  await pane.locator('#cp-binding').selectOption('beta');
  await pane.locator('#cp-stmt').fill('beta ~ Normal(0, sigma * 2)');
  await pane.locator('[data-do=apply]').click();
  await pin.click();
  await pane.getByLabel('Sampler M2', { exact: true }).selectOption('nuts');
  await pane.getByRole('checkbox', { name: 'alpha', exact: true }).check();
  await pane.getByRole('button', { name: 'Differences' }).click();
  const sample = pane.locator('[data-sample]');
  const auto = pane.getByRole('button', { name: 'Automatic threshold for alpha' });
  await sample.nth(1).click();
  await expect(auto).toHaveText('Auto · 1/2');
  await sample.first().click();
  const delta = pane.locator('.cp-delta-prob');
  await expect(delta).toHaveText(/^\+.* pp$/);
  const medians = pane.locator('.cp-stat tbody td:nth-child(7)');
  const cutoff = pane.getByLabel('Threshold for alpha', { exact: true });
  const first = await cutoff.getAttribute('title');
  expect(Number(first)).toBeCloseTo((Number(await medians.first().textContent()) + Number(await medians.last().textContent())) / 2, 2);
  await pane.getByLabel('Probability condition').selectOption('between');
  const upper = pane.getByLabel('Upper threshold for alpha');
  const high = await upper.getAttribute('title');
  await cutoff.fill('1.234567890123456');
  const change = await delta.innerText();
  await pane.getByRole('button', { name: 'Swap difference direction' }).click();
  await expect(pane.locator('tfoot th')).toHaveText('M1 − M2');
  expect(parseFloat(await delta.innerText())).toBe(-parseFloat(change));
  await expect(cutoff).toHaveAttribute('title', '1.234567890123456');
  await expect(upper).toHaveAttribute('title', high!);
  await pane.getByLabel('Probability condition').selectOption('<');
  await expect(cutoff).toHaveAttribute('title', first!);
  await pane.getByLabel('Sampler M1', { exact: true }).selectOption('mgvi');
  await expect(pane.getByText('Showing NUTS · MGVI pending')).toBeVisible();
  await pane.getByLabel('Branch actions M1').click();
  await pane.getByRole('button', { name: 'Duplicate', exact: true }).click();
  await expect(pane.getByLabel('Sampler M3', { exact: true })).toHaveValue('mgvi');
  await expect(pane.locator('.cp-stat tbody tr').last()).toContainText('No draws');
  await pane.getByLabel('Branch actions M2').click();
  await pane.getByRole('button', { name: 'Remove', exact: true }).click();
  await expect(pane.getByLabel('Difference from')).toHaveValue('');
  await expect(delta).toHaveCount(0);
  await pane.getByLabel('Probability condition').selectOption('between');
  await expect(cutoff).toHaveAttribute('title', '1.234567890123456');
  await expect(upper).toHaveAttribute('title', high!);
  await auto.click();
  await expect(cutoff).not.toHaveAttribute('title', '1.234567890123456');
});

test('generated arrays appear in Overview and retain their components in Table', async ({page}) => {
  await page.goto('index.html#/files/examples/linear-regression.flatppl?target=Pi_post');
  await page.getByTitle(/^Posterior inference backend/).selectOption('is');
  await page.getByRole('button', { name: /^Sample(?: ●)?$/ }).click();
  const generated = page.getByText('Generated:', { exact: true }).locator('..');
  await generated.getByRole('button').click();
  await generated.getByRole('checkbox', { name: 'means', exact: true }).check();
  await page.keyboard.press('Escape');
  await page.getByRole('checkbox', { name: 'Select means[3]', exact: true }).check();
  await page.getByTitle('View mode for this record measure').selectOption('table');
  await expect(page.locator('#plot-panel tbody tr')).toHaveCount(1);
  await expect(page.locator('#plot-panel tbody tr')).toContainText('means[3]');
});

test('wide count vectors keep zeros visible and offer a histogram and exact mass', async ({page}) => {
  await page.goto('index.html#/files/statistics/shakespeare.flatppl?target=frequency');
  const panel = page.locator('#plot-panel');
  await expect(panel.locator('.plot-group')).toContainText('Shared symmetric log');
  await expect(panel.locator('.plot-atoms')).toHaveCount(100);
  const bars = await panel.locator('.plot-atoms').evaluateAll(rows => rows.map(row => row.querySelectorAll('span').length));
  expect(Math.min(...bars)).toBeGreaterThan(1);
  expect(Math.max(...bars)).toBeLessThanOrEqual(100);
  await panel.getByRole('button', { name: 'Open distribution of [1]', exact: true }).click();
  const kind = panel.getByLabel('Distribution plot');
  await expect(kind).toHaveValue('Histogram');
  await expect(panel.getByLabel('Bins', {exact:true})).toBeVisible();
  await kind.selectOption('Mass');
  await expect(panel.getByLabel('Bins', {exact:true})).toBeHidden();
  await kind.selectOption('ECDF');
  await expect(panel.locator('.plot-detail-chart canvas').first()).toBeVisible();
});
