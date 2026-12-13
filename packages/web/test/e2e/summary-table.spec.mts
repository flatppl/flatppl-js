import { expect, test } from '@playwright/test';

test('summary table shares sorted quantiles with Overview without resampling', async ({ page }) => {
  await page.goto('index.html#/files/examples/linear-regression.flatppl?target=Pi_post');
  await page.getByTitle(/^Posterior inference backend/).selectOption('is');
  await page.getByRole('button', { name: /^Sample(?: ●)?$/ }).click();
  const mode = page.getByTitle('View mode for this record measure');
  await mode.selectOption('table');
  const headers = page.locator('#plot-panel th');
  const initial = ['variate', 'mean', 'std', 'Q0.05', 'median', 'Q0.95', 'ess', 'R̂', 'mcse', 'histogram'];
  await expect(headers).toHaveText(initial);
  const mean = await page.locator('#plot-panel tbody tr').first().getByRole('cell').nth(1).textContent();

  await page.getByRole('button', { name: 'Quantiles ▾' }).click();
  const quantiles = page.getByRole('textbox', { name: 'Quantiles' });
  await quantiles.fill('0.9, 0.1, 0.025');
  await quantiles.press('Enter');
  const selected = ['variate', 'mean', 'std', 'Q0.025', 'Q0.1', 'Q0.9', 'ess', 'R̂', 'mcse', 'histogram'];
  await expect(headers).toHaveText(selected);
  await expect(page.locator('#plot-panel tbody tr').first().getByRole('cell').nth(1)).toHaveText(mean!);

  await quantiles.fill('-0.1, 0.9');
  await quantiles.press('Enter');
  await expect.poll(() => quantiles.evaluate((input: HTMLInputElement) => input.validity.valid)).toBe(false);
  await expect(headers).toHaveText(selected);

  await page.getByRole('button', { name: 'Quantiles ▾' }).click();
  await page.getByRole('button', { name: 'Show ▾' }).click();
  const settings = page.getByRole('group', { name: 'Summary table settings' });
  await settings.getByRole('checkbox', { name: 'Standard deviation' }).uncheck();
  await settings.getByRole('checkbox', { name: 'Histogram' }).uncheck();
  await settings.getByRole('checkbox', { name: 'Quantiles' }).uncheck();
  await expect(headers).toHaveText(['variate', 'mean', 'ess', 'R̂', 'mcse']);
  await page.keyboard.press('Escape');
  await mode.selectOption('overview');
  await expect(headers).toHaveText(['Quantity', 'Plot', 'Mean', 'SD', 'Q0.025', 'Q0.1', 'Q0.9']);
  await mode.selectOption('table');
  await expect(headers).toHaveText(['variate', 'mean', 'ess', 'R̂', 'mcse']);
});

test('Single keeps both draggable probability thresholds across plot types and quantile changes', async ({ page }) => {
  await page.goto('index.html#/files/examples/linear-regression.flatppl?target=Pi_post');
  await page.getByTitle(/^Posterior inference backend/).selectOption('is');
  await page.getByRole('button', { name: /^Sample(?: ●)?$/ }).click();
  await page.getByRole('button', { name: 'Open distribution of alpha' }).click();
  const panel = page.locator('#plot-panel');
  await expect(panel.getByLabel('Distribution plot')).toHaveValue('Histogram');
  const condition = panel.getByLabel('Probability condition');
  const result = panel.locator('.cp-prob');
  const lower = panel.getByLabel('Threshold for alpha', { exact: true });
  const upper = panel.getByLabel('Upper threshold for alpha');
  await lower.fill('0');
  const above = parseFloat(await result.innerText());
  await condition.selectOption('<');
  expect(above + parseFloat(await result.innerText())).toBeCloseTo(100, 1);
  await condition.selectOption('between');
  await upper.fill('1');
  const bar = panel.locator('[data-cut="high"]');
  await expect(bar.locator('span')).toHaveText('1');
  const box = (await bar.boundingBox())!;
  await page.mouse.move(box.x, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x + 40, box.y + box.height / 2);
  await page.mouse.up();
  const moved = await upper.inputValue();
  expect(Number(moved)).toBeGreaterThan(1);
  await expect(lower).toHaveValue('0');
  await expect(bar.locator('span')).toHaveText(moved);
  const probability = await result.innerText();
  await panel.getByLabel('Distribution plot').selectOption('ECDF');
  await panel.getByRole('button', { name: 'Quantiles ▾' }).click();
  await panel.getByLabel('Quantile presets').selectOption('0.25, 0.5, 0.75');
  await expect(upper).toHaveValue(moved);
  await expect(result).toHaveText(probability);
});

test('Overview selects whole vectors or individual components for Table, Marginals and Scatter', async ({ page }) => {
  await page.goto('index.html#/files/examples/plant-growth-group-effects.flatppl?target=Pi_prior');
  const panel = page.locator('#plot-panel');
  const mode = panel.getByLabel('Plot view');
  const group = panel.getByRole('checkbox', { name: 'Select all effects' });
  const tableLabels = panel.locator('tbody tr td:first-child');
  await group.check();
  await expect(mode).toHaveValue('overview');
  await mode.selectOption('table');
  await expect(tableLabels).toHaveText(['effects[1]', 'effects[2]', 'effects[3]']);
  await mode.selectOption('scatter');
  await expect(panel).toContainText('Select exactly two quantities for Scatter. 3 selected.');
  await panel.getByRole('button', { name: 'Choose in Overview' }).click();
  await expect(group).toBeChecked();
  await panel.getByRole('checkbox', { name: 'Select effects[2]', exact: true }).uncheck();
  await expect(group).toHaveJSProperty('indeterminate', true);
  await mode.selectOption('table');
  await expect(tableLabels).toHaveText(['effects[1]', 'effects[3]']);
  await panel.getByRole('button', { name: 'Back to overview' }).click();
  await panel.getByRole('button', { name: 'Marginals', exact: true }).click();
  const axes = () => panel.locator('[_echarts_instance_]').evaluate(el =>
    window.echarts.getInstanceByDom(el)!.getOption().xAxis[0].data);
  await expect.poll(axes).toEqual(['effects[1]', 'effects[3]']);
  await panel.getByLabel('Marginal plot').selectOption('jitter');
  await expect.poll(axes).toEqual(['effects[1]', 'effects[3]']);
  await mode.selectOption('overview');
  await panel.getByRole('button', { name: 'Scatter', exact: true }).click();
  await expect(mode).toHaveValue('scatter');
  await expect(panel.locator('canvas').first()).toBeVisible();
  await mode.selectOption('overview');
  await panel.getByRole('button', { name: 'Clear', exact: true }).click();
  const all = ['mu', 'effects[1]', 'effects[2]', 'effects[3]', 'sigma', 'effect_scale'];
  await mode.selectOption('table');
  await expect(tableLabels).toHaveText(all);
  await mode.selectOption('marginals');
  await expect.poll(axes).toEqual(all);
});

test('numeric axes keep model units across Scatter, Single and probability drags', async ({ page }) => {
  await page.goto('index.html#/files/examples/plant-growth-group-effects.flatppl?target=Pi_prior');
  const panel = page.locator('#plot-panel');
  const axes = panel.getByRole('button', { name: 'Axes ▾' });
  const control = (name: string) => panel.getByLabel(name, { exact: true });
  async function enter(name: string, value: string) {
    await control(name).fill(value);
    await control(name).press('Enter');
  }
  await control('Select sigma').check();
  await control('Select mu').check();
  await panel.getByRole('button', { name: 'Scatter', exact: true }).click();
  await axes.click();
  await control('X scale').selectOption('log');
  await control('Y scale').selectOption('symlog');
  await enter('X minimum', '0');
  await expect(panel).toContainText('Log bounds must be positive.');
  await enter('X minimum', '0.01');
  await enter('X maximum', '10');
  await enter('Y minimum', '-10');
  await enter('Y maximum', '10');
  const ranges = await panel.locator('[_echarts_instance_]').evaluate(el => {
    const plot = window.echarts.getInstanceByDom(el)!.getOption() as unknown as {
      xAxis: { min: number; max: number }[]; yAxis: { min: number; max: number }[];
    };
    return [plot.xAxis[0].min, plot.xAxis[0].max, plot.yAxis[0].min, plot.yAxis[0].max];
  });
  expect(ranges).toEqual([-2, 1, -Math.log1p(10), Math.log1p(10)]);
  await panel.getByRole('button', { name: 'Swap X/Y' }).click();
  await expect(control('X scale')).toHaveValue('symlog');
  await expect(control('X minimum')).toHaveValue('-10');
  await expect(control('Y scale')).toHaveValue('log');
  await expect(control('Y minimum')).toHaveValue('0.01');
  await control('Plot view').selectOption('overview');
  await panel.getByRole('button', { name: 'Open distribution of sigma' }).click();
  await axes.click();
  await expect(control('X scale')).toHaveValue('log');
  await expect(control('Y scale')).toHaveValue('identity');
  await enter('X maximum', '0.001');
  await expect(panel).toContainText('Min must be less than max.');
  await enter('X maximum', '10');
  await enter('Threshold for sigma', '1');
  const probability = await panel.locator('.cp-prob').innerText();
  const marker = panel.locator('[data-cut="cut"]');
  await expect.poll(() => marker.evaluate(el => parseFloat((el as HTMLElement).style.left))).toBeCloseTo(200 / 3, 3);
  await control('Y scale').selectOption('log');
  await expect(panel.locator('.cp-prob')).toHaveText(probability);
  await axes.click();
  // Closing Axes resizes the chart and replaces the rule. Wait for the new target.
  await marker.hover();
  const rect = (await panel.locator('.plot-rules').boundingBox())!;
  await page.mouse.down();
  await page.mouse.move(rect.x + rect.width / 3, rect.y + rect.height / 2);
  await page.mouse.up();
  expect(Number(await control('Threshold for sigma').inputValue())).toBeCloseTo(0.1, 2);
  await axes.click();
  await control('Reset X axis').click();
  await expect(control('X maximum')).toHaveValue('');
  await expect(control('X scale')).toHaveValue('identity');
  await expect(control('Y scale')).toHaveValue('log');
});
