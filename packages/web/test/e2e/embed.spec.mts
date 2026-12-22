// The tutorial and the playground have different origins. Serve the tutorial
// from a route so the browser exercises a real iframe without a second server.
import { expect, test, type Page } from '@playwright/test';

const example = '#/files/demo/regression-notebook.flatppl?target=Pi_post';
const source = '#source-editor .cm-content';
const sigma = '.nb-cell[data-cell="sigma"]';

async function tutorial(page: Page, html: string) {
  const url = 'http://127.0.0.1/tutorial';
  // Chromium treats a synthetic response as public, even on loopback.
  if (page.context().browser()?.browserType().name() === 'chromium') {
    await page.context().grantPermissions(['local-network-access'], { origin: new URL(url).origin });
  }
  await page.route(url, route => route.fulfill({ contentType: 'text/html', body: '<!doctype html>' + html }));
  await page.goto(url);
  return page.frameLocator('iframe');
}

function embed(base: string, view: string, hash = example, width = 390) {
  return `<iframe width="${width}" height="600" src="${base}?embed=${view}${hash}"></iframe>`;
}

for (const [view, content] of Object.entries({
  notebook: sigma,
  source,
  math: '#math-content [data-flatppl-binding="Pi_post"]',
  graph: '#cy canvas',
  plots: '#plot-panel select[name=sampler]',
  split: source,
  full: '#toggle-files',
})) {
  test(`${view} opens in a narrow frame and adapts to a wide frame`, async ({ page, baseURL }) => {
    const frame = await tutorial(page, embed(baseURL!, view));
    await expect(frame.locator('#embed-name')).toContainText('regression-notebook');
    await expect(frame.locator('#embed-open')).toBeInViewport();
    await expect(frame.locator('#detach-btn')).toBeHidden();
    await expect(frame.locator(content).first()).toBeVisible();
    if (view === 'source') await expect(frame.locator(source)).toHaveAttribute('contenteditable', 'false');
    if (view === 'plots') {
      const plots = frame.locator('#plot-panel');
      await plots.locator('select[name=sampler]').selectOption('nuts');
      await expect(plots.getByRole('button', { name: /^Sample(?: ●)?$/ })).toBeEnabled();
      await expect(plots.locator('tbody tr')).toHaveCount(0);
      await frame.getByRole('combobox', { name: 'Plot quantity' }).selectOption('sigma');
      await expect(plots).toContainText('0.5');
      await frame.getByRole('combobox', { name: 'Plot quantity' }).selectOption('Pi_post');
    }
    if (view === 'split') {
      await expect(frame.locator('#plot-panel')).toBeHidden();
      await frame.locator('#show-viewer-btn').click();
      await expect(frame.locator('#plot-panel')).toBeVisible();
      await expect(frame.locator(source)).toBeHidden();
      await frame.locator('#show-source-btn').click();
    }
    await page.locator('iframe').evaluate(el => el.setAttribute('width', '1200'));
    await expect(frame.locator('#app')).toHaveAttribute('data-layout', 'wide');
    await expect(frame.locator(content).first()).toBeVisible();
    if (view === 'full') {
      await expect(frame.locator('#file-tree .file-list-link')).toHaveAttribute('data-path', 'demo/regression-notebook.flatppl');
      await expect(frame.locator('#upload-btn')).toBeHidden();
    }
    if (view === 'split') await expect(frame.locator('#plot-panel')).toBeVisible();
    if (view !== 'full' && view !== 'split') {
      const other = view === 'notebook' || view === 'source' ? '#viewer-pane' : '#source-pane';
      await expect(frame.locator(other)).toBeHidden();
    }
  });
}

test('invalid presets and missing targets explain the problem in the frame', async ({ page, baseURL }) => {
  const frames = await tutorial(page, embed(baseURL!, 'unknown')
    + embed(baseURL!, 'plots', example.replace('Pi_post', 'missing_quantity')));
  await expect(frames.first().locator('#embed-notice')).toContainText('Unknown embed preset');
  await expect(frames.last().locator('#embed-notice')).toContainText('missing_quantity');
  await expect(frames.last().locator('#embed-notice')).toBeInViewport();
});

test('a new target updates the copyable link and leaves Back with the tutorial', async ({ page, baseURL }) => {
  await page.addInitScript(() => { window.open = () => null; });
  await page.goto('data:text/html,Introduction');
  const frame = await tutorial(page, embed(baseURL!, 'split&panel=math', example, 1200));
  const row = frame.locator('#math-content [data-flatppl-binding="sigma"]');
  await row.dblclick();
  await expect(row).toHaveClass(/focused/);
  await frame.locator('#embed-open').click();
  const link = frame.getByLabel('Playground link');
  await expect(link).toHaveValue(/#\/files\/demo\/regression-notebook\.flatppl\?target=sigma$/);
  await frame.getByRole('button', { name: 'Close', exact: true }).click();
  await page.goBack();
  await expect(page.locator('body')).toHaveText('Introduction');
});

test('a link in a notebook leaves the edited frame in place', async ({ page, baseURL }) => {
  const path = 'demo/Example.FLATPPL';
  await page.route('**/models.json', route => route.fulfill({ json: { entries: [{ path }] } }));
  await page.route('**/' + path, route => route.fulfill({
    body: '%%%\n[Related example](#/files/demo/other.flatppl)\n%%%\nsigma = 0.5\n',
  }));
  const frame = await tutorial(page, embed(baseURL!, 'notebook&edit=1', '#/files/' + path));
  await frame.locator(sigma + ' .nb-face').click();
  await frame.locator('.nb-inline .cm-content').press('ControlOrMeta+a');
  await page.keyboard.insertText('sigma = 0.875');
  await page.keyboard.press('Escape');
  const opened = page.context().waitForEvent('page');
  await frame.getByRole('link', { name: 'Related example' }).click();
  const destination = await opened;
  await expect(destination).toHaveURL(baseURL! + '#/files/demo/other.flatppl');
  await expect(frame.locator(sigma + ' .nb-face')).toContainText('0.875');
  await expect(frame.locator('#embed-open')).toBeEnabled();
});

test('two notebooks run independently without storage and refresh restores the example', async ({ page, baseURL }) => {
  await page.addInitScript(() => {
    for (const key of ['localStorage', 'sessionStorage', 'indexedDB']) {
      Object.defineProperty(window, key, { get() { throw new DOMException('Blocked', 'SecurityError'); } });
    }
  });
  const frames = await tutorial(page, embed(baseURL!, 'notebook&edit=1', example, 600)
    + embed(baseURL!, 'notebook&theme=light', example, 600));
  const first = frames.first(), second = frames.last();
  await page.emulateMedia({ colorScheme: 'dark' });
  await expect(first.locator('html')).toHaveAttribute('data-theme', 'dark');
  await expect(second.locator('html')).toHaveAttribute('data-theme', 'light');

  await first.locator(sigma + ' .nb-face').press('Enter');
  const editor = first.locator('.nb-inline .cm-content');
  await editor.press('ControlOrMeta+a');
  await page.keyboard.insertText('sigma = 0.875');
  await editor.press('Shift+Enter');
  await expect(first.locator(sigma + ' .nb-output')).toContainText('0.875');

  const face = second.locator(sigma + ' .nb-face');
  await face.press('Enter');
  await face.press('F2');
  await expect(second.locator('.nb-inline, .nb-rename[open]')).toHaveCount(0);
  await second.locator(sigma + ' .nb-more').click();
  await expect(second.locator('[data-cmd=adjust], [data-cmd=rename]')).toHaveCount(0);
  await page.keyboard.press('Escape');
  await face.press('Control+Enter');
  await expect(second.locator(sigma + ' .nb-output')).toContainText('0.5');
  await page.reload();
  await first.locator(sigma + ' .nb-run').click();
  await expect(first.locator(sigma + ' .nb-output')).toContainText('0.5');
});

test('large shares ask in the frame and ZIP imports stay closed until Run', async ({ page, baseURL }) => {
  await page.goto('index.html');
  const token = await page.evaluate(async () => {
    const api = await import(new URL('share-codec.js', document.baseURI).href);
    const codec = api.createShareCodec();
    const encode = (s: string) => new TextEncoder().encode(s);
    try {
      const zip = await window.FlatPPLEngine.writeArchive({
        'main.flatppl': encode('m = load_module("prior.zip")\nx = m.y\n'),
        'prior.zip': await window.FlatPPLEngine.writeArchive({ 'main.flatppl': encode('y = 7\n') }),
        'data.bin': new Uint8Array(8 * 2 ** 20),
      });
      return (await codec.encode(zip, { model: 'prior.zip/main.flatppl', target: 'y' })).link;
    } finally { codec.dispose(); }
  });
  const frame = await tutorial(page, embed(baseURL!, 'plots', '#share=' + token));
  const open = frame.getByRole('button', { name: 'Open preview' });
  const run = frame.getByRole('button', { name: 'Run preview' });
  await expect(frame.getByRole('dialog')).toContainText('8.1 MiB');
  await frame.getByRole('button', { name: 'Cancel' }).click();
  await expect(frame.locator('#embed-notice')).toContainText(/cancelled/i);
  await expect(run).toBeHidden();
  await page.reload();
  await open.click();
  await expect(run).toBeInViewport();
  await expect(frame.locator(source)).toContainText('load_module');
  const imported = () => frame.locator('body').evaluate(() => window.FlatPPLWebBundles.list(false)
    .some((file: { path: string }) => file.path.endsWith('/prior.zip/main.flatppl')));
  expect(await imported()).toBe(false);
  await run.click();
  await expect.poll(imported).toBe(true);
  await expect(frame.locator('#plot-panel')).toBeVisible();
  await expect(frame.getByRole('combobox', { name: 'Plot quantity' })).toHaveValue('y');
  await expect(frame.locator('#embed-notice')).toBeHidden();
});

async function serveExample(page: Page) {
  const files = {
    'examples/fit.flatppl': 'm = load_module("common.flatppl")\nx = m.y\n',
    'examples/common.flatppl': 'y = load_data("data.json", reals)\n',
    'examples/data.json': '1.25',
  };
  await page.route('**/models.json', route => route.fulfill({ json: {
    collections: [{ path: 'examples', title: 'Examples' }],
    entries: Object.keys(files).map(path => ({ path })),
  } }));
  for (const [path, body] of Object.entries(files)) {
    await page.route('**/' + path, route => route.fulfill({ body }));
  }
}

test('Full keeps the selected module, its edits and the parent model together', async ({ page, baseURL }) => {
  await serveExample(page);
  const frame = await tutorial(page, embed(baseURL!, 'full&edit=1', '#/files/examples/fit.flatppl', 1200));
  const select = (name: string) => frame.locator('.file-list-link[data-path="examples/' + name + '.flatppl"]').click();
  const editor = frame.locator(source);
  await expect(editor).toContainText('m.y');
  await editor.press('ControlOrMeta+a');
  await page.keyboard.insertText('m = load_module("common.flatppl")\nx = m.y + 42');
  await select('common');
  await expect(editor).toContainText('data.json');
  await editor.press('ControlOrMeta+z');
  await expect(editor).toContainText('data.json');
  await editor.press('ControlOrMeta+a');
  await page.keyboard.insertText('y = 7');
  const opened = page.context().waitForEvent('page');
  await frame.locator('#embed-open').click();
  const playground = await opened;
  await expect(playground.getByRole('button', { name: 'Run preview' })).toBeVisible();
  await expect(playground.locator(source)).toContainText('y = 7');
  await playground.getByRole('button', { name: 'Run preview' }).click();
  await playground.locator('.file-list-link[data-path$="/main.flatppl"]').click();
  await expect(playground.locator(source)).toContainText('m.y + 42');
});

test('generated HTML carries changed data and Open in Playground includes the active cell', async ({ page }) => {
  await serveExample(page);
  await page.goto('index.html#/files/examples/data.json');
  await expect(page.locator(source)).toContainText('1.25');
  await page.locator('#edit-toggle').click();
  await page.locator(source).press('ControlOrMeta+a');
  await page.keyboard.insertText('9.5');
  await page.goto('index.html#/files/examples/fit.flatppl?target=x');
  await expect(page.locator(source)).toContainText('m.y');
  await page.locator('[data-mode=notebook]').click();
  await page.locator('#share-btn').click();
  const dialog = page.locator('.share-dialog');
  await expect(dialog.locator('details')).toContainText('data.json');
  await expect(dialog.locator('iframe')).toHaveCount(0);
  const link = await dialog.locator('.share-url').inputValue();
  expect(link).toContain('#share=');
  await dialog.getByRole('button', { name: 'Embed', exact: true }).click();
  await expect(dialog.locator('#embed-view')).toHaveValue('notebook');
  await dialog.locator('#embed-edit').check();
  const title = 'Fit "A" & <B>';
  await dialog.locator('#embed-title').fill(title);
  await expect(dialog.frameLocator('iframe').getByRole('button', { name: 'Run preview' })).toBeVisible();
  const html = await dialog.locator('#embed-html').inputValue();
  expect(html).toContain('&amp;');
  await dialog.getByRole('button', { name: 'Close', exact: true }).click();
  await expect(page.locator('.share-dialog iframe')).toHaveCount(0);

  const reader = await page.context().newPage();
  const frame = await tutorial(reader, html);
  const iframe = reader.locator('iframe');
  await expect(iframe).toHaveAttribute('title', title);
  await expect(iframe).toHaveAttribute('width', '100%');
  await expect(iframe).toHaveAttribute('height', '600');
  expect(new URL((await iframe.getAttribute('src'))!).hash).toBe(new URL(link).hash);
  await expect(frame.locator(source)).toContainText('m.y');
  await expect(frame.locator('.nb-cell')).toHaveCount(0);
  await frame.getByRole('button', { name: 'Run preview' }).click();
  await frame.locator('[data-cell=x] .nb-face').click();
  await frame.locator('.nb-inline .cm-content').press('ControlOrMeta+a');
  await reader.keyboard.insertText('x = m.y + 2.0');
  const opened = reader.context().waitForEvent('page');
  await frame.locator('#embed-open').click();
  const playground = await opened;
  await expect(playground.getByRole('button', { name: 'Run preview' })).toBeVisible();
  expect(new URL(playground.url()).search).toBe('');
  await expect(playground.locator(source)).toContainText('x = m.y + 2.0');
  await playground.getByRole('button', { name: 'Run preview' }).click();
  const inputs = await playground.evaluate(async () => {
    const { model, target } = window.FlatPPLWebRouter.parseHash();
    const graph = await window.FlatPPLWebResolver.resolveBundle(model, undefined, { strict: true });
    const read = (file: string) => new TextDecoder().decode(graph.files[Object.keys(graph.files).find(p => p.endsWith(file))!]);
    return { target, common: read('common.flatppl'), data: read('data.json') };
  });
  // Share packs the module under modules/ and adjusts the relative data path.
  expect(inputs).toEqual({ target: 'x', common: 'y = load_data("../data/data.json", reals)\n', data: '9.5' });
});
