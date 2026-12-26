import { expect, test, type Page } from '@playwright/test';
import { readFile } from 'node:fs/promises';

const notebook = '[data-mode="notebook"]';
const example = 'index.html#/files/demo/regression-notebook.flatppl?target=Pi_post';
const cell = (page: Page, name: string) => page.locator('.nb-cell[data-cell="' + name + '"]');

async function open(page: Page, source?: string) {
  if (source) await page.route('**/demo/regression-notebook.flatppl', (route) => route.fulfill({ body: source }));
  await page.goto(example);
  await expect(page.locator('[data-mode="source"]')).toHaveAttribute('aria-pressed', 'true');
  await page.locator(notebook).click();
  await expect(page.locator('.nb-cell').first()).toBeVisible();
}

test('edit one equation, run and advance, then undo in the same source document', async ({ page }) => {
  await open(page, 'a = 2.0\nb = a + 1.0\n');
  await cell(page, 'a').locator('.nb-face').click();
  const editor = page.locator('.nb-inline .cm-content');
  await editor.press('ControlOrMeta+a');
  await page.keyboard.insertText('a = 4.0');
  await editor.press('Shift+Enter');
  await expect(cell(page, 'b').locator('.nb-face')).toBeFocused();
  await page.keyboard.press('Control+Enter');
  await expect(cell(page, 'b').locator('.nb-output')).toContainText('5');
  await page.locator('[data-mode="source"]').click();
  const source = page.locator('#source-editor .cm-content');
  await expect(source).toContainText('a = 4.0');
  await source.press('ControlOrMeta+z');
  await expect(source).toContainText('a = 2.0');
  await source.press('Control+Home');
  await source.press('F2');
  await page.getByLabel('New name').fill('scale');
  await page.getByLabel('New name').press('Enter');
  await expect(source).toContainText('b = scale + 1.0');
});

test('Find offers Rename for a binding and leaves matching fields and comments alone', async ({ page }) => {
  await page.goto('index.html#/files/demo/table-editor.flatppl');
  const source = page.locator('#source-editor .cm-content');
  await expect(source).toContainText('reading = reading');
  await expect(page.locator('.nb-strip [data-cmd=rename]')).toHaveCount(0);
  await source.press('ControlOrMeta+f');
  const panel = page.locator('#source-editor .cm-search');
  const query = panel.getByRole('textbox', { name: 'Find' });
  const action = panel.getByRole('button', { name: 'rename symbol' });
  await query.fill('read');
  await expect(action).toBeHidden();
  await query.fill('reading');
  await expect(action).toBeVisible();
  const regex = panel.getByRole('checkbox', { name: 'regexp' });
  await regex.check();
  await expect(action).toBeHidden();
  await regex.uncheck();
  await action.click();
  const name = page.getByLabel('New name');
  await expect(name).toHaveValue('reading');
  await name.fill('values');
  await name.press('Enter');
  await expect(source).toContainText('reading = values');
  await expect(source).toContainText('gain .* values');
  await expect(source).toContainText('each reading');
  await expect(action).toBeHidden();
  await source.press('ControlOrMeta+z');
  await expect(source).toContainText('reading = reading');
  await expect(action).toBeVisible();
  await query.press('F2');
  await expect(name).toHaveValue('reading');
  await name.press('Escape');
  await expect(name).toBeHidden();
});

test('the posterior waits for Sample and uses the Plots sampler and table', async ({ page }) => {
  await open(page);
  const post = cell(page, 'Pi_post');
  await post.locator('.nb-run').click();
  const sampler = post.locator('select[name=sampler]');
  await expect(sampler.locator('option')).toHaveCount(
    await page.locator('#plot-panel select[name=sampler] option').count()
  );
  await sampler.selectOption('nuts');
  await expect(post.locator('table')).toHaveCount(0);
  await post.locator('[data-sample]').click();
  await post.locator('[data-view=table]').click();
  await expect(post.locator('tbody tr')).toHaveCount(2);
  await expect(post.locator('tbody tr > :first-child math').first()).toBeVisible();
  await expect(post.locator('.nb-hist text').first()).toBeVisible();
  await expect(post.locator('[data-view=draw]')).toHaveCount(0);
  const rows = post.locator('tbody tr');
  const fitted = await rows.allTextContents();
  await post.locator('.nb-generated summary').click();
  await post.locator('[data-generated=mu_new]').check();
  await expect(rows).toHaveCount(3);
  await post.locator('[data-generated=y_fit]').check();
  await expect(rows).toHaveCount(11);
  expect((await rows.allTextContents()).slice(-2)).toEqual(fitted);
  const ticks = await post.locator('.nb-hist').allTextContents();
  expect(new Set(ticks.slice(1, 9)).size).toBe(1);
  expect(ticks[9]).toBe(ticks[10]);
  expect(ticks[1]).not.toBe(ticks[9]);
  const mean = async (i: number) => Number(await rows.nth(i).locator('td').nth(1).textContent());
  // x_new = 3.5 lies halfway between the endpoints of the fitted line.
  expect(await mean(0)).toBeCloseTo(((await mean(1)) + (await mean(8))) / 2, 2);
  await post.locator('[data-generated=y_fit]').uncheck();
  await expect(rows).toHaveCount(3);
  await post.locator('[data-view=summary]').click();
  await expect(rows).toHaveCount(3);
  await post.locator('[data-view=diagnostics]').click();
  await expect(post.locator('.nb-scroll-table')).toContainText('Chain');
});

test('evaluate keyword-only inputs and slice within a declared support', async ({ page }) => {
  await open(
    page,
    [
      'p = elementof(unitinterval)',
      'f = functionof(p + 5.0)',
      'K = functionof(Bernoulli(p))',
      'L = likelihoodof(K, 1)',
    ].join('\n')
  );
  const f = cell(page, 'f');
  await f.locator('.nb-run').click();
  await f.locator('[data-method=point]').click();
  await f.locator('[data-arg="0"]').fill('0.5');
  await f.locator('.nb-submit').click();
  await expect(f.locator('.nb-point')).toContainText('5.5');
  const l = cell(page, 'L');
  await l.locator('.nb-run').click();
  await expect(l.locator('[data-arg=from]')).toHaveValue('0');
  await expect(l.locator('[data-arg=to]')).toHaveValue('1');
  await l.locator('[data-arg=log]').check();
  await l.locator('.nb-submit').click();
  await expect(l.locator('.nb-trace-line')).toBeVisible();
  await expect(l.locator('.nb-trace-line')).not.toHaveAttribute('d', /NaN|Infinity/);
});

test('an all-zero sample has no empirical distribution', async ({ page }) => {
  await open(page, 'M = weighted(fn(ifelse(_>100.0,1.0,0.0)), Normal(0.0,1.0))');
  const m = cell(page, 'M');
  await m.locator('.nb-run').click();
  await expect(m.locator('.nb-output')).toContainText('No positive sample weights');
  await expect(m.locator('table')).toHaveCount(0);
});

test('export visible values locally and load the PDF compiler only on demand', async ({ page }) => {
  const assets: string[] = [];
  page.on('request', (req) => {
    if (req.url().includes('vendor/typst/') && req.url().endsWith('.zst')) assets.push(req.url());
  });
  await open(page);
  await cell(page, 'V').locator('.nb-run').click();
  await expect(cell(page, 'V').locator('.nb-matrix')).toBeVisible();
  async function download(cmd: string) {
    await page.locator('[data-cmd=export]').click();
    const saved = page.waitForEvent('download');
    await page.locator('[data-cmd=' + cmd + ']').click();
    return readFile(await (await saved).path());
  }
  expect((await download('typ')).toString()).toContain('2 × 2 matrix');
  expect((await download('tex-zip')).subarray(0, 2).toString()).toBe('PK');
  expect(assets).toHaveLength(0);
  expect((await download('pdf')).subarray(0, 5).toString()).toBe('%PDF-');
});

test('follow an observed index across a gather and keep its table and exports in sync', async ({ page }) => {
  await open(page, [
    '# @math observations.group = h',
    'observations = table(group = [1,2,3,1,2,3], x = [-1.2,0.4,1.1,-0.3,0.8,2.0])',
    'a ~ iid(Normal(0.0,1.0),3)',
    'b ~ Normal(0.0,1.0)',
    'eta = a[observations.group] .+ b .* observations.x',
    'p = invlogit.(eta)',
    'y ~ Bernoulli.(p)',
    'other ~ iid(Normal(sum(observations.x),1.0),6)',
  ].join('\n'));
  const grid = cell(page, 'observations').locator('.fp-data');
  await expect(grid.locator('tbody tr:visible')).toHaveCount(3);
  await page.mouse.move(0, 0);
  for (const name of ['eta', 'p', 'y']) {
    const range = cell(page, name).locator('.nb-range');
    await expect(range).toHaveText('i = 1, …, 6');
    await expect(range).toHaveCSS('opacity', '1');
  }
  await expect(cell(page, 'a').locator('.nb-range')).toHaveText('j = 1, …, 3');
  const rhs = cell(page, 'observations').locator('.nb-rhs math');
  await expect.poll(async () => Math.abs((await grid.boundingBox())!.x - (await rhs.boundingBox())!.x)).toBeLessThan(2);
  await expect(grid.locator('th').first()).toHaveText('h');
  await grid.locator('button').click();
  await expect(grid.locator('tbody tr:visible')).toHaveCount(6);
  const formula = cell(page, 'eta').locator('.nb-formula');
  const group = formula.locator('[data-flatppl-path="observations.group"]');
  await expect(group).toHaveAttribute('title', 'observations.group');
  await cell(page, 'y').locator('[data-cmd=menu]').click();
  await page.locator('[data-cmd=follow]').click();
  const index = page.locator('.nb-strip [data-observe]');
  await index.fill('5');
  await index.press('Tab');
  await expect(formula).toContainText('0.8');
  await expect(grid.locator('tbody tr[data-follow] td').first()).toHaveText('2');
  await expect(grid.locator('tbody tr[data-follow] td').nth(1)).toHaveText('0.8');
  await expect(cell(page, 'a').locator('.nb-range')).toHaveText('j = 2 of 3');
  await expect(cell(page, 'other').locator('.nb-range')).toHaveText('i = 1, …, 6');
  await page.locator('[data-cmd=export]').click();
  const saved = page.waitForEvent('download');
  await page.locator('[data-cmd=typ]').click();
  const typst = await readFile(await (await saved).path(), 'utf8');
  expect(typst).toContain('i = 5 of 6');
  expect(typst).toContain('observations.group');
  await page.locator('[data-cmd=export]').click();
  const pdf = page.waitForEvent('download');
  await page.locator('[data-cmd=pdf]').click();
  expect((await readFile(await (await pdf).path())).subarray(0, 5).toString()).toBe('%PDF-');
  await page.locator('.nb-strip [aria-label="Stop following"]').click();
  await expect(group).toBeVisible();
  await expect(page.locator('.nb-inline')).toHaveCount(0);
});

test('split names show the source spelling without a legend entry in the notebook and Math', async ({ page }) => {
  await open(page, 'x_data = 2.0\nrate = x_data^2');
  await page.getByRole('button', { name: 'Math', exact: true }).first().click();
  for (const row of [cell(page, 'rate'), page.locator('#math-content mtr[data-flatppl-binding="rate"]')]) {
    const name = row.locator('.nb-formula [data-flatppl-ref="x_data"]');
    await expect(name).toHaveText('xdata');
    await expect(name).toHaveAttribute('title', 'x_data');
  }
});

test('share equation detail and parameter expansion with Math without editing the model', async ({ page }) => {
  await open(page, [
    'a ~ Normal(0,1)', 'b ~ Normal(0,1)', 'c ~ Normal(0,1)',
    'y ~ Normal(a+b+c,1)', 'K = kernelof(record(y=y),a,b,c)',
    'L = likelihoodof(K,record(y=0.1))', 'prior = lawof(record(a=a,b=b,c=c))',
    'Pi_post = bayesupdate(L,prior)',
  ].join('\n'));
  await page.getByRole('button', { name: 'Math', exact: true }).first().click();
  const pane = page.locator('#math-content');
  const post = cell(page, 'Pi_post').locator('[data-flatppl-group]');
  await expect(post).toHaveCount(2);
  await expect(pane.locator('mtr[data-flatppl-binding="K"] [data-flatppl-group]').first()).toBeVisible();
  await post.first().click();
  await expect(post).toHaveCount(0);
  await expect(pane.locator('mtr[data-flatppl-binding="K"] [data-flatppl-group]')).toHaveCount(0);
  await pane.locator('.fp-math-mode').selectOption('explicit');
  await expect(page.locator('.nb-strip .fp-math-mode')).toHaveValue('explicit');
  await expect(post).toHaveCount(0);
  await page.locator('.nb-strip .fp-math-mode').selectOption('compact');
  await expect(post).toHaveCount(2);
  await page.locator('[data-mode=source]').click();
  await pane.locator('.fp-math-mode').selectOption('explicit');
  await page.locator(notebook).click();
  await expect(post).toHaveCount(0);
  await pane.locator('.fp-math-mode').selectOption('compact');
  await expect(post).toHaveCount(2);
  await pane.locator('[aria-label="Notation for Pi_post"]').selectOption('explicit');
  await expect(post).toHaveCount(0);
  await expect(cell(page, 'L').locator('[data-flatppl-group]').first()).toBeVisible();
  await expect(page.locator('.nb-inline')).toHaveCount(0);
  await expect(cell(page, 'Pi_post').locator('.nb-output')).toBeEmpty();
});

test('broken source stays editable and only blocks the affected computations and export', async ({page})=>{
  await open(page, 'a =\nb = 3.0\nc = a + b\nd = b + 1.0');
  await expect(page.locator('.nb-error')).toHaveCount(2);
  await cell(page,'d').locator('.nb-run').click();
  await expect(cell(page,'d').locator('.nb-output')).toContainText('4');
  await page.locator('.nb-error').first().click();
  const edit = page.locator('.nb-inline .cm-content');
  await edit.press('ControlOrMeta+a');
  await page.keyboard.insertText('a = missing');
  await cell(page,'b').locator('.nb-face').click();
  await expect(edit).toHaveText('b = 3.0');
  await edit.press('Escape');
  await page.locator('[data-cmd=export]').click();
  await page.locator('[data-cmd=typ]').click();
  await expect(page.locator('.nb-toast')).toContainText('Resolve');
  await page.locator('.nb-error').first().click();
  await edit.press('ControlOrMeta+a');
  await page.keyboard.insertText('a = 2.0');
  await edit.press('Escape');
  await expect(page.locator('.nb-error')).toHaveCount(0);
  await cell(page,'c').locator('.nb-run').click();
  await expect(cell(page,'c').locator('.nb-output')).toContainText('5');
});

test('pin two results, then remove just one',async({page})=>{
  await open(page,'a = 2.0');
  const a=cell(page,'a');
  await a.locator('.nb-run').click();
  await a.locator('[data-cmd=pin]').click();
  await a.locator('[data-cmd=pin]').click();
  await expect(a.locator('.nb-snapshot')).toHaveCount(2);
  await a.locator('[data-cmd=unpin]').first().click();
  await expect(a.locator('.nb-snapshot')).toHaveCount(1);
});

test('a conflicting rename is one undoable edit, and neither definition silently wins',async({page})=>{
  await open(page,'x = 2.0\ny = 3.0\nz = x + y');
  await cell(page,'x').locator('.nb-face').press('F2');
  await page.getByLabel('New name').fill('y');
  await page.getByLabel('New name').press('Enter');
  await expect(page.locator('.nb-error')).toHaveCount(3);
  await expect(page.locator('.nb-toast')).toContainText('reference');
  await page.locator('.nb-face').first().press('ControlOrMeta+z');
  await expect(cell(page,'z').locator('.nb-run')).toBeVisible();
});

test('Scratch uses the existing posterior in Plots and Notebook without editing or resampling', async ({ page }) => {
  await open(page);
  const post = cell(page, 'Pi_post'), plots = page.locator('#plot-panel');
  await post.locator('.nb-run').click();
  for (const pane of [plots, post]) {
    const toggle = pane.getByRole('button', { name: 'Scratch', exact: true });
    await expect(toggle).toHaveCount(0);
    await pane.locator('select[name=sampler]').selectOption('nuts');
    await pane.getByRole('button', { name: /^Sample(?: ●)?$/ }).click();
    await toggle.click();
    const input = pane.getByLabel('Scratch expression');
    const answer = pane.locator('.fp-scratch-answer');
    if (pane === post) {
      await expect(input).toHaveValue('theta[1] >= theta[1]');
      await expect(answer).toBeEmpty();
    }
    const evaluate = async (text: string) => {
      await input.fill(text);
      await input.press('Enter');
    };
    await evaluate('mu_new - (theta[1] + theta[2] * x_new)');
    await expect(answer.locator('.nb-hist')).toBeVisible();
    await expect(answer.locator('tbody td')).toHaveText(['0', '0', '0', '0', '0']);
    await evaluate('theta[1] + draw(Normal(0.0, 1.0))');
    await expect(answer).toContainText('only on these draws');
    await expect(pane.locator('.fp-scratch details')).toBeHidden();
    await evaluate('theta[1] >= theta[1]');
    await expect(answer).toContainText('100%');
    await input.press('Escape');
    await expect(toggle).toBeFocused();
    await toggle.click();
    await expect(answer).toContainText('100%');
    await expect(cell(page, 'predict')).toHaveCount(0);
  }
  await post.locator('.fp-scratch summary').click();
  const key = post.getByLabel('New binding name');
  await key.fill('theta');
  await key.press('Enter');
  await expect(post.locator('.fp-scratch [role=alert]')).toContainText('already exists');
  await key.fill('predict');
  await key.press('Enter');
  await expect(cell(page, 'predict')).toBeVisible();
  await page.locator('[data-mode=source]').click();
  await expect(page.locator('#source-editor .cm-content')).toContainText('predict = theta[1] >= theta[1]');
});

test('Scratch keeps a prior expression on the same draws and clears its result after resampling', async ({ page }) => {
  await open(page, 'x ~ Normal(0.0, 1.0)\np = [x, 2 * x]\nP = lawof(x)\n');
  const x = cell(page, 'P');
  await x.locator('.nb-run').click();
  await x.locator('.fp-scratch-toggle').click();
  const input = x.getByLabel('Scratch expression');
  await input.fill('p .> p');
  await input.press('Enter');
  await expect(x.locator('.fp-scratch tbody td')).toHaveText(['[1]', '0%', '[2]', '0%']);
  await x.getByRole('button', { name: 'Rerun' }).click();
  await x.locator('.fp-scratch-toggle').click();
  await expect(input).toHaveValue('p .> p');
  await expect(x.locator('.fp-scratch-answer')).toBeEmpty();
});

test('Scratch respects zero-weight draws and keeps anonymous draw names local', async ({ page }) => {
  await open(page, 'M = weighted(fn(ifelse(_ > 0.0, 1.0, 0.0)), Normal(0.0, 1.0))');
  const m = cell(page, 'M');
  await m.locator('.nb-run').click();
  await m.locator('.fp-scratch-toggle').click();
  const input = m.getByLabel('Scratch expression');
  await m.getByLabel('Insert a name').selectOption('draw_value');
  await input.press('End');
  await page.keyboard.insertText(' > 0.0');
  await input.press('Enter');
  await expect(m.locator('.fp-scratch-answer')).toHaveText('Probability 100%');
  await expect(m.locator('.fp-scratch details')).toBeHidden();
});

test('a wide accent in prose stays over its own symbols', async ({ page }) => {
  await open(page, '### $(\\Lambda,\\widetilde\\Lambda)$ and $\\widetilde{AB}$ ###\na = 1.0');
  const widths = await page.locator('.nb-prose mover').evaluateAll((all) =>
    all.map((m) => [m.lastElementChild!, m.firstElementChild!].map((e) => e.getBoundingClientRect().width))
  );
  expect(widths).toHaveLength(2);
  expect(widths[0][0]).toBeLessThan(widths[0][1] * 1.25);
  expect(widths[1][0]).toBeGreaterThan(widths[1][1] * 0.9);
});

const sectioned = (names: string[], rows = 30) =>
  '%%%\n# Model\n%%%\nflatppl_compat = "0.1"\n\n' +
  names
    .map((name, i) => '###\n## ' + name + '\n###\n' + Array.from({ length: rows }, (_, j) => `v${i}_${j} = ${j}.0`).join('\n'))
    .join('\n\n');

test('the section list opens a folded section, marks the current one and works from the keyboard', async ({ page }) => {
  await open(page, sectioned(['Data', 'Priors of $\\sigma$', '[Model](https://example.org)', 'Posterior'], 30));
  const button = page.getByRole('button', { name: 'Sections' });
  const list = page.getByRole('navigation', { name: 'Notebook sections' });
  const entry = (name: string) => list.getByRole('button', { name });
  await expect(list).toBeHidden();
  const width = await page.locator('.nb-article').evaluate((n) => n.clientWidth);
  await button.click();
  await expect(list.locator('button')).toHaveCount(4);
  await expect(list.locator('a')).toHaveCount(0);
  await expect(list.locator('math')).toHaveCount(1);
  expect(await page.locator('.nb-article').evaluate((n) => n.clientWidth)).toBe(width);
  await entry('Model').click();
  await expect(list).toBeHidden();
  const model = page.locator('.nb-doc', { hasText: 'Model' }).last();
  await expect(model).toBeInViewport();
  await expect(model.locator('.nb-face')).toBeFocused();

  await model.locator('.nb-fold').click();
  await expect(cell(page, 'v2_0')).toBeHidden();
  await button.press('Enter');
  await expect(entry('Model')).toHaveAttribute('aria-current', 'location');
  await expect(entry('Model')).toBeFocused();
  await page.keyboard.press('Home');
  await expect(entry('Data')).toBeFocused();
  await page.keyboard.press('End');
  await page.keyboard.press('ArrowUp');
  await page.keyboard.press('Enter');
  await expect(cell(page, 'v2_0')).toBeVisible();
  await button.press('Enter');
  await page.keyboard.press('Escape');
  await expect(list).toBeHidden();
  await expect(button).toBeFocused();

  // The title folds everything below it.
  await page.locator('.nb-fold').first().click();
  await expect(cell(page, 'v3_0')).toBeHidden();
  await button.click();
  await entry('Posterior').click();
  await expect(cell(page, 'v3_0')).toBeVisible();
  await page.locator('#nb-doc').evaluate((n) => (n.scrollTop = 0));
  await button.click();
  await expect(list.locator('[aria-current]')).toHaveCount(0);
  await cell(page, 'v1_20').evaluate((n) => n.scrollIntoView({ block: 'start' }));
  await expect(entry('Priors')).toHaveAttribute('aria-current', 'location');
});

test('two sections need no section list', async ({ page }) => {
  await open(page, sectioned(['Data', 'Model'], 2));
  await expect(page.getByRole('button', { name: 'Export notebook' })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Sections' })).toBeHidden();
});

const withSetup = [
  'mu ~ Normal(0.0, 1.0)',
  'sigma ~ Gamma(2.0, 2.0)',
  'y ~ Normal(mu, sigma)',
  'prior = lawof(record(mu = mu, sigma = sigma))',
  'K = kernelof(record(y = y), mu, sigma)',
  'L = likelihoodof(K, record(y = 1.0))',
  'Pi_post = bayesupdate(L, prior)',
  'Pi_post_domain = cartprod(mu = reals, sigma = posreals)',
  'Pi_post_input = record(mu = 0.25, sigma = 1.5)',
  'last = 7.0',
].join('\n');

test('setup bindings fold into one line that opens for a click, a key, an edit and Find in page', async ({ page }) => {
  await open(page, withSetup);
  const line = page.locator('.nb-setup-line');
  const [domain, input] = ['Pi_post_domain', 'Pi_post_input'].map((name) => cell(page, name));
  const shown = async (on: boolean) => {
    await expect(line).toHaveAttribute('aria-expanded', String(on));
    for (const row of [domain, input]) {
      if (on) await expect(row).not.toHaveAttribute('hidden');
      else await expect(row).toHaveAttribute('hidden');
      expect(await row.evaluate((n) => n.getBoundingClientRect().height > 10)).toBe(on);
    }
  };
  await expect(line).toHaveCount(1);
  await expect(line).toHaveText(/Setup.*Pi_post_domain.*Pi_post_input/);
  await shown(false);
  await line.click();
  await shown(true);
  await expect(line).toBeFocused();
  await line.press('Enter');
  await shown(false);

  // J and K stop at the line and skip the bindings that it hides.
  await cell(page, 'Pi_post').locator('.nb-face').focus();
  await page.keyboard.press('j');
  await expect(line).toBeFocused();
  await page.keyboard.press('j');
  await expect(cell(page, 'last').locator('.nb-face')).toBeFocused();
  await page.keyboard.press('k');
  await expect(line).toBeFocused();
  await page.keyboard.press(' ');
  await shown(true);
  await page.keyboard.press('j');
  await page.keyboard.press('Enter');
  const editor = page.locator('.nb-inline .cm-content');
  await editor.press('ControlOrMeta+a');
  await page.keyboard.insertText('Pi_post_domain = cartprod(mu = interval(-3.0, 3.0), sigma = posreals)');
  await editor.press('Escape');
  await expect(domain.locator('.nb-face')).toBeFocused();
  await shown(true);
  await line.click();
  await shown(false);

  await input.evaluate((n) => n.dispatchEvent(new Event('beforematch', { bubbles: true })));
  await shown(true);
});

test('a jump from the graph opens the setup line', async ({ page }) => {
  await page.route('**/demo/regression-notebook.flatppl', (route) => route.fulfill({ body: withSetup }));
  await page.goto('index.html#/files/demo/regression-notebook.flatppl');
  await page.locator(notebook).click();
  await expect(cell(page, 'Pi_post_input')).toHaveAttribute('hidden');
  // The graph can render again after its first nodes appear.
  await expect(async () => {
    await page.evaluate(() => {
      const cy = (document.getElementById('cy') as any)?._cyreg?.cy;
      cy?.$id('Pi_post_input').emit({ type: 'tap', originalEvent: { ctrlKey: true } });
    });
    await expect(page.locator('.nb-setup-line')).toHaveAttribute('aria-expanded', 'true', { timeout: 500 });
  }).toPass({ timeout: 20000 });
  await expect(cell(page, 'Pi_post_input')).toBeInViewport();
});

test('a folded setup line keeps its bindings in the export', async ({ page }) => {
  await open(page, withSetup);
  await expect(page.locator('.nb-setup-line')).toHaveAttribute('aria-expanded', 'false');
  await page.getByRole('button', { name: 'Export notebook' }).click();
  const download = page.waitForEvent('download');
  await page.locator('[data-cmd=typ]').click();
  const text = await readFile((await (await download).path())!, 'utf8');
  expect(text).toContain('0.25');
  expect(text.indexOf('0.25')).toBeLessThan(text.lastIndexOf('7'));
});

const comparison = (double = 'double = 2.0 * mu') =>
  [
    '%%%',
    '# Comparison',
    '',
    '| Quantity | Published | Source |',
    '| --- | ---: | --- |',
    '| Mean, `mu` | $1.5\\pm0.4$ | Table 1 of `paper` |',
    '| `double` | about 3 | |',
    '| `pair[2]` | $<9$ | |',
    '| `mu` and `double` | 1 and 2 | |',
    '| `pair` | none | |',
    '| No name | 7 | |',
    '%%%',
    'flatppl_compat = "0.1"',
    '',
    'mu ~ Normal(0.0, 1.0)',
    'y ~ Normal(mu, 0.5)',
    double,
    'pair = [mu, mu + 5.0]',
    'prior = lawof(record(mu = mu))',
    'K = kernelof(record(y = y), mu)',
    'L = likelihoodof(K, record(y = 1.5))',
    'Pi_post = bayesupdate(L, prior)',
  ].join('\n');

test('a posterior shows its values beside the published ones and marks them stale', async ({ page }) => {
  await open(page, comparison());
  const table = page.locator('.nb-doc table').first();
  const row = (i: number) => table.locator('tbody tr').nth(i);
  const mine = (i: number) => row(i).locator('.nb-sampled');
  const published = await table.locator('td:nth-child(2)').allInnerTexts();
  await expect(table.locator('.nb-sampled')).toHaveCount(0);
  const post = cell(page, 'Pi_post');
  await post.locator('.nb-run').click();
  await expect(table.locator('.nb-sampled')).toHaveCount(0);
  await post.locator('select[name=sampler]').selectOption('nuts');
  await post.locator('[data-sample]').click();
  await expect(mine(0)).toHaveText(/^\d\.\d+ ± 0\.\d+$/);
  await expect(mine(1)).toHaveText(/^\d\.\d+ ± 0\.\d+$/);
  await expect(mine(2)).toHaveText(/^\d\.\d+ ± 0\.\d+$/);
  // Two names, a whole vector and no name each leave the row alone.
  for (const i of [3, 4, 5]) await expect(mine(i)).toHaveText('');
  const value = async (i: number) => (await mine(i).innerText()).split(' ± ').map(Number);
  const [mean, sd] = await value(0);
  // Closed form: mean 1.5 / (1 + 0.5^2) = 1.2, variance 1 / (1 + 4) = 0.2.
  expect(Math.abs(mean - 1.2)).toBeLessThan(0.06);
  expect(Math.abs(sd - Math.sqrt(0.2))).toBeLessThan(0.05);
  expect(Math.abs((await value(1))[0] - 2 * mean)).toBeLessThan(0.03);
  expect(Math.abs((await value(2))[0] - (mean + 5))).toBeLessThan(0.02);
  const listed = Number(await post.locator('tbody tr').first().locator('td').nth(1).innerText());
  expect(Math.abs(listed - mean)).toBeLessThan(0.006);
  const head = table.locator('thead .nb-sampled');
  await expect(head).toContainText('Pi_post');
  await expect(head).toContainText(/NUTS.*draws/);
  await expect(head).not.toContainText('Stale');
  expect(await table.locator('td:nth-child(3)').allInnerTexts()).toEqual(published);
  await expect(table.locator('thead th').nth(1)).toHaveClass(/nb-sampled/);
  // The column scrolls with the table, so it never covers a published value.
  const [a, b] = [(await mine(0).boundingBox())!, (await row(0).locator('td').nth(2).boundingBox())!];
  expect(a.x + a.width).toBeLessThanOrEqual(b.x + 0.5);

  // A new definition of a derived value uses the retained draws.
  const change = async (name: string, text: string) => {
    await cell(page, name).locator('.nb-face').click();
    const editor = page.locator('.nb-inline .cm-content');
    await editor.press('ControlOrMeta+a');
    await page.keyboard.insertText(text);
    await editor.press('Escape');
  };
  await change('double', 'double = 100.0 + mu');
  await expect(mine(1)).toHaveText(/^101\./);
  await expect(head).not.toContainText('Stale');
  // A new prior makes the run stale. Its values stay, with a label.
  const before = await table.locator('tbody .nb-sampled').allInnerTexts();
  await change('mu', 'mu ~ Normal(0.0, 3.0)');
  await expect(head).toContainText('Stale');
  await expect(post.locator('.nb-stale').first()).toBeVisible();
  expect(await table.locator('tbody .nb-sampled').allInnerTexts()).toEqual(before);
  await post.locator('[data-do=close]').click();
  await expect(table.locator('.nb-sampled')).toHaveCount(0);
});

test('each sampled posterior has its own column, and the export keeps the table as written', async ({ page }) => {
  await open(page, comparison() + '\nL_b = likelihoodof(K, record(y = -1.5))\nPi_b = bayesupdate(L_b, prior)');
  const table = page.locator('.nb-doc table').first();
  for (const name of ['Pi_post', 'Pi_b']) {
    const post = cell(page, name);
    await post.locator('.nb-run').click();
    await post.locator('select[name=sampler]').selectOption('nuts');
    await post.locator('[data-sample]').click();
    await expect(table.locator('thead .nb-sampled', { hasText: name })).toBeVisible();
  }
  await expect(table.locator('tbody tr').nth(1).locator('.nb-sampled')).toHaveText([/^\d.* ± /, /^−\d.* ± /]);
  await expect(table.locator('thead th')).toHaveText(['Quantity', /Pi_post/, /Pi_b/, 'Published', 'Source']);
  await page.getByRole('button', { name: 'Export notebook' }).click();
  const download = page.waitForEvent('download');
  await page.locator('[data-cmd=typ]').click();
  const text = await readFile((await (await download).path())!, 'utf8');
  expect(text).toContain('about 3');
  expect(text).not.toContain('mean ± std. dev.');
});
