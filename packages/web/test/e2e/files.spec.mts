import { expect, test } from '@playwright/test';
import { readFile } from 'node:fs/promises';
import { GOLDEN } from '../../../share/test/golden.mts';

const files = {
  'examples/study/fit.flatppl': 'm = load_module("../common.flatppl")\nx = m.y\n',
  'examples/study/other.flatppl': 'v = 4\n',
  'examples/common.flatppl': 'y = load_data("data.json", reals)\n',
  'examples/data.json': '1.25',
};
const fit = 'examples/study/fit.flatppl';

// Use the routed fixture on reload as well as on the first visit.
test.use({ serviceWorkers: 'block' });

test.beforeEach(async ({ page }) => {
  await page.route('**/models.json', route => route.fulfill({ json: {
    collections: [{ path: 'examples', title: 'Examples' }],
    entries: Object.keys(files).map(path => ({ path })),
  } }));
  for (const [path, body] of Object.entries(files)) {
    await page.route('**/' + path, route => route.fulfill({ body }));
  }
  await page.goto('index.html#/files/' + fit + '?target=x');
  await expect(page.locator('#source-editor .cm-content')).toContainText('m.y');
});

test('a notebook ZIP keeps linked modules and data when the original files disappear', async ({ page }) => {
  await page.locator('[data-mode=notebook]').click();
  await expect(page.locator('.nb-cell[data-cell=x]')).toBeVisible();
  async function add(type: string, value: string) {
    await page.locator('[data-cmd=add-cell]').click();
    await page.locator('[data-cmd=new-' + type + ']').click();
    const dialog = page.locator('.nb-edit-cell');
    await dialog.locator('textarea,input:not([type=checkbox])').first().fill(value);
    await dialog.getByRole('button', { name: 'Add', exact: true }).click();
  }
  await add('code', 'another = load_module("../common.flatppl")\ncombined = another.y + load_data("../data.json", reals)');
  await add('variant', 'alt');
  await add('code', 'extra = load_module("other.flatppl")\nalternate = extra.v + combined');
  const alternate = page.locator('.nb-code [data-cell=alternate]');
  await alternate.locator('.nb-run').click();
  await expect(alternate.locator('.nb-output')).toContainText('6.5');
  // Only a notebook cell imports this module. Reopening the draft must
  // pick up the editor's unsaved dependency before running or exporting.
  await page.locator('[data-mode=source]').click();
  await page.locator('.file-list-link[data-path="examples/study/other.flatppl"]').click();
  const editor = page.locator('#source-editor .cm-content');
  await expect(editor).toContainText('v = 4');
  if (await editor.getAttribute('contenteditable') !== 'true') await page.locator('#edit-toggle').click();
  await editor.focus();
  await page.keyboard.press('ControlOrMeta+a');
  await page.keyboard.insertText('v = 8');
  await expect(page.locator('#source-status')).toHaveText('Unsaved draft');
  await page.locator('.file-list-link[data-path="' + fit + '"]').click();
  await expect(editor).toContainText('m.y');
  await page.locator('[data-mode=notebook]').click();
  await alternate.locator('.nb-run').click();
  await expect(alternate.locator('.nb-output')).toContainText('10.5');
  await page.getByLabel('Model variant').selectOption('baseline');
  await page.getByRole('button', { name: 'Notebook file' }).click();
  const ready = page.waitForEvent('download');
  await page.locator('.nb-popup [data-cmd=bundle]').click();
  const bundle = await ready;
  await page.route('**/examples/**', route => route.abort());
  const upload = page.waitForEvent('filechooser');
  await page.locator('#upload-btn').click();
  await (await upload).setFiles({
    name: bundle.suggestedFilename(), mimeType: 'application/zip',
    buffer: await readFile(await bundle.path()),
  });
  await expect(page).toHaveURL(/#\/files\/new\/.+\/main\.flatppl/);
  const cell = page.locator('.nb-cell[data-cell=x]');
  await cell.locator('.nb-run').click();
  await expect(cell.locator('.nb-output')).toContainText('1.25');
  const combined = page.locator('.nb-code [data-cell=combined]');
  await combined.locator('.nb-run').click();
  await expect(combined.locator('.nb-output')).toContainText('2.5');
  await page.getByLabel('Model variant').selectOption('alt');
  await alternate.locator('.nb-run').click();
  await expect(alternate.locator('.nb-output')).toContainText('10.5');
});

test('the theme switch names Whiteboard III and keeps the choice on reload', async ({ page }) => {
  const toggle = page.locator('[data-fp-theme-toggle]');
  await expect(toggle).toHaveAccessibleName('Theme: System. Switch to Whiteboard III');
  await toggle.click();
  await page.reload();
  await expect(toggle).toContainText('Whiteboard III');
  await expect(toggle).toHaveAccessibleName('Theme: Whiteboard III. Switch to Slate');
  await toggle.click();
  await expect(toggle).toHaveAccessibleName('Theme: Slate. Switch to System');
});

test('Convert reads the pasted HS3 draft and keeps observations in the workspace', async ({ page }) => {
  const source = JSON.stringify({
    metadata: { hs3_version: '0.3' },
    distributions: [{ name: 'g', type: 'gaussian_dist', x: 'x', mean: 'mu', sigma: 1 }],
    data: [{ name: 'obs', type: 'point', value: 2.5 }],
    likelihoods: [{ name: 'L', distributions: ['g'], data: ['obs'] }],
  });
  await page.locator('#edit-toggle').click();
  const editor = page.locator('#source-editor .cm-content');
  await editor.focus();
  await page.keyboard.press('ControlOrMeta+a');
  await page.keyboard.insertText(source);
  await page.locator('#tools-btn').click();
  await page.getByText('Convert to FlatPPL', { exact: true }).click();
  await expect(page).toHaveURL(/\/main\.flatppl/);
  await expect(editor).toContainText('data/obs.json');
  await expect(editor).toContainText('likelihoodof');
});

test('Save keeps the edited example and its transitive data after reload', async ({ page }) => {
  await page.locator('#edit-toggle').click();
  const editor = page.locator('#source-editor .cm-content');
  await editor.focus();
  await page.keyboard.press('ControlOrMeta+a');
  await page.keyboard.insertText(files[fit].replace('m.y', 'm.y + 2.0'));
  page.once('dialog', dialog => dialog.accept('study'));
  await page.locator('#save-btn').click();
  await expect(page).toHaveURL(/#\/files\/user\/study\/fit\.flatppl\?target=x$/);
  await page.route('**/examples/**', route => route.abort());
  await page.reload();
  await expect(editor).toContainText('m.y + 2.0');
  await expect(page.locator('#source-status')).toHaveText('Saved in this browser');
  const data = await page.evaluate(async () => {
    const path = window.FlatPPLWebRouter.parseHash().model;
    const graph = await window.FlatPPLWebResolver.resolveBundle(path, undefined, { strict: true });
    const module = Object.values<string>(graph.resolutions[graph.primaryPath].modules)[0];
    const input = Object.values<string>(graph.resolutions[module].data)[0];
    return new TextDecoder().decode(graph.files[input]);
  });
  expect(data).toBe('1.25');
  await expect(page.locator('[data-folder="user/study"] .file-folder-count')).toHaveText('3');
});

test('Duplicate folder copies hidden siblings and keeps each copy independent', async ({ page }) => {
  await page.locator('#file-filter').fill('fit.flatppl');
  const duplicate = async (folder: string) => {
    await page.locator('[data-folder="' + folder + '"]').click({ button: 'right' });
    await page.getByRole('menuitem', { name: 'Duplicate folder' }).click();
  };
  await duplicate('examples/study');
  await expect(page.locator('#file-filter')).toHaveValue('');
  await expect(page.locator('.file-list-link[data-path="user/study-copy/other.flatppl"]')).toBeVisible();
  await duplicate('user/study-copy');
  await expect(page).toHaveURL(/#\/files\/user\/study-copy-2\/fit\.flatppl\?target=x$/);
  await expect(page.locator('[data-folder="user/study-copy"]')).toBeVisible();
  await page.locator('#collapse-files-btn').click();
  await expect(page.locator('.file-list-link')).toHaveCount(0);
  await page.locator('#reveal-file-btn').click();
  const selected = page.locator('.file-list-link[aria-current="page"]');
  await expect(selected).toBeFocused();
  await selected.press('ArrowLeft');
  const folder = page.locator('[data-folder="user/study-copy-2"]');
  await expect(folder).toBeFocused();
  await folder.press('ArrowLeft');
  await expect(folder).toHaveAttribute('aria-expanded', 'false');
  await folder.press('ArrowRight');
  await expect(selected).toBeVisible();
});

test('Duplicate file includes drafts without clearing them, and fails cleanly on a missing dependency', async ({ page }) => {
  const link = page.locator('.file-list-link[data-path="' + fit + '"]');
  const duplicate = async () => {
    await link.click({ button: 'right' });
    await page.getByRole('menuitem', { name: 'Duplicate file' }).click();
  };
  await page.locator('#edit-toggle').click();
  const editor = page.locator('#source-editor .cm-content');
  const replace = async (text: string) => {
    await editor.focus();
    await page.keyboard.press('ControlOrMeta+a');
    await page.keyboard.insertText(text);
  };
  await replace(files[fit].replace('m.y', 'm.y + 3.0'));
  await duplicate();
  await expect(page).toHaveURL(/#\/files\/user\/fit-copy\/fit\.flatppl/);
  await expect(editor).toContainText('m.y + 3.0');
  await link.click();
  await expect(page.locator('#source-status')).toHaveText('Unsaved draft');
  await page.route('**/missing.json', route => route.fulfill({ status: 404 }));
  await replace('x = load_data("missing.json", reals)');
  await duplicate();
  await expect(page.locator('#gallery-toast')).toContainText('Copy failed');
  await expect(page.locator('[data-folder="user/fit-copy-2"]')).toHaveCount(0);
  await expect(editor).toContainText('missing.json');
  await expect(page.locator('#source-status')).toHaveText('Unsaved draft');
});

test('Download folder produces a self-contained ZIP and leaves the original open', async ({ page }) => {
  await page.locator('[data-folder="examples/study"]').click({ button: 'right' });
  const ready = page.waitForEvent('download');
  await page.getByRole('menuitem', { name: 'Download folder' }).click();
  const download = await ready;
  expect(download.suggestedFilename()).toBe('study.flatppl.zip');
  const chunks = [];
  for await (const chunk of await download.createReadStream()) chunks.push(chunk);
  const model = await page.evaluate(async bytes => {
    const graph = await window.FlatPPLEngine.resolveBundleBytes('study.zip', new Uint8Array(bytes), async () => null);
    return graph.primarySource;
  }, [...Buffer.concat(chunks)]);
  expect(model).toContain('load_module("modules/common.flatppl")');
  await expect(page).toHaveURL(/#\/files\/examples\/study\/fit\.flatppl/);
});

test('folder and file actions operate on the selected item, even under a filter', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', err => errors.push(err.message));
  const folder = (path: string) => page.locator('[data-folder="' + path + '"]');
  const file = (path: string) => page.locator('.file-list-link[data-path="' + path + '"]');
  const menu = (name: string) => page.getByRole('menuitem', { name, exact: true });
  const copied = 'user/study-copy';
  await folder('examples/study').click({ button: 'right' });
  await menu('Duplicate folder').click();
  await expect(file(copied + '/fit.flatppl')).toBeVisible();
  await file(copied + '/fit.flatppl').click({ button: 'right' });
  await menu('Duplicate file').click();
  await file(copied + '/fit-copy.flatppl').press('F2');
  const input = page.locator('#file-tree .rename-input');
  await input.fill('variant.flatppl');
  await input.press('Enter');
  await expect(page.locator('#source-header')).toHaveText(copied + '/variant.flatppl');
  await file(copied + '/other.flatppl').click({ button: 'right' });
  page.once('dialog', dialog => dialog.accept());
  await menu('Delete file').click();
  await expect(file(copied + '/other.flatppl')).toHaveCount(0);
  await folder(copied + '/modules').click();
  await file(copied + '/modules/common.flatppl').click({ button: 'right' });
  await menu('Rename').click();
  await input.fill('shared.flatppl');
  await input.press('Enter');
  await expect(page.locator('#source-editor .cm-content')).toContainText('modules/shared.flatppl');
  await folder(copied).click({ button: 'right' });
  await menu('Rename folder').click();
  await input.fill('Analysis');
  await input.press('Enter');
  await expect(page).toHaveURL(/user\/Analysis\/variant\.flatppl/);
  await page.reload();
  await expect(file('user/Analysis/fit.flatppl')).toBeVisible();
  await expect(file('user/Analysis/other.flatppl')).toHaveCount(0);
  await expect(page.locator('#source-editor .cm-content')).toContainText('modules/shared.flatppl');
  await page.locator('#file-filter').fill('variant');
  await folder('user/Analysis').click({ button: 'right' });
  let message = '';
  page.once('dialog', dialog => { message = dialog.message(); void dialog.accept(); });
  await menu('Delete folder').click();
  await expect.poll(() => message).toContain('4 files');
  await expect.poll(() => page.evaluate(() => window.FlatPPLWebBundles.local.list().length)).toBe(0);
  await page.reload();
  await expect(folder('user/Analysis')).toHaveCount(0);
  await expect(file(fit)).toBeVisible();
  expect(errors).toEqual([]);
});

test('Share checks copied inputs before offering a gallery QR and links to edited data', async ({ page }) => {
  await page.locator('[data-folder="examples"]').click({ button: 'right' });
  await page.getByRole('menuitem', { name: 'Duplicate folder' }).click();
  const model = 'user/examples-copy/study/fit.flatppl';
  await expect(page.locator('#source-header')).toHaveText(model);
  const dialog = page.locator('.share-dialog');
  await page.locator('#share-btn').click();
  await expect(dialog.locator('img')).toBeVisible();
  await expect(dialog.locator('textarea')).toHaveValue(/#\/files\/examples\/study\/fit\.flatppl\?target=x$/);
  await dialog.getByText('Close', { exact: true }).click();
  await page.locator('.file-list-link[data-path="user/examples-copy/data.json"]').click();
  await page.locator('#edit-toggle').click();
  const editor = page.locator('#source-editor .cm-content');
  await expect(editor).toContainText('1.25');
  await editor.focus();
  await page.keyboard.press('ControlOrMeta+a');
  await page.keyboard.insertText('9.5');
  await page.locator('#save-btn').click();
  await expect(page.locator('#source-status')).toHaveText('Saved in this browser');
  await page.locator('.file-list-link[data-path="' + model + '"]').click();
  await expect(editor).toContainText('m.y');
  await page.locator('#share-btn').click();
  await expect(dialog.locator('textarea')).toHaveValue(/#share=/);
  await expect(dialog.locator('.share-qr')).toBeVisible();
  const link = await dialog.locator('textarea').inputValue();
  const visitor = await page.context().browser()!.newPage();
  try {
    await visitor.goto(link);
    await expect(visitor.getByRole('button', { name: 'Run preview' })).toBeVisible();
    await expect(visitor.locator('#source-editor .cm-content')).toContainText('m.y');
    await visitor.getByRole('button', { name: 'Run preview' }).click();
    const data = await visitor.evaluate(async () => {
      const graph = await window.FlatPPLWebResolver.resolveBundle(window.FlatPPLWebRouter.parseHash().model, undefined, { strict: true });
      const dep = Object.keys(graph.files).find(path => path.endsWith('data.json'))!;
      return new TextDecoder().decode(graph.files[dep]);
    });
    expect(data).toBe('9.5');
  } finally { await visitor.close(); }
});

test('a large share needs consent before preview and Run before opening a ZIP import', async ({ page }) => {
  const token = await page.evaluate(async () => {
    const api = await import(new URL('share-codec.js', document.baseURI).href);
    const codec = api.createShareCodec();
    const encode = (s: string) => new TextEncoder().encode(s);
    try {
      const prior = await window.FlatPPLEngine.writeArchive({ 'main.flatppl': encode('y = 7\n') });
      const zip = await window.FlatPPLEngine.writeArchive({
        'main.flatppl': encode('m = load_module("prior.zip")\nx = m.y\n'),
        'prior.zip': prior, 'data.bin': new Uint8Array(8 * 2 ** 20),
      });
      return (await codec.encode(zip)).link;
    } finally { codec.dispose(); }
  });
  const run = page.getByRole('button', { name: 'Run preview' });
  const visit = async (approve: boolean) => {
    const prompt = page.waitForEvent('dialog');
    const navigation = page.goto('index.html#/files/new/shared-model/prior.zip/main.flatppl?share=' + token);
    const dialog = await prompt;
    expect(dialog.message()).toMatch(/expands to 8.1 MiB/);
    if (approve) await dialog.accept();
    else await dialog.dismiss();
    await navigation;
  };
  await visit(false);
  await expect(page.locator('#source-editor .cm-content')).toContainText('Opening cancelled');
  await expect(run).toBeHidden();
  await page.goto('index.html#/files/' + fit);
  await visit(true);
  await expect(run).toBeVisible();
  await expect(page.locator('#source-editor .cm-content')).toContainText('load_module');
  const nested = () => page.evaluate(() => window.FlatPPLWebBundles.list(false)
    .some((file: { path: string }) => file.path.endsWith('/prior.zip/main.flatppl')));
  expect(await nested()).toBe(false);
  await run.click();
  await expect.poll(nested).toBe(true);
});

test('Find models opens a pasted share even if history refuses the URL', async ({ page }) => {
  const search = page.locator('#file-filter');
  await search.fill('fit');
  await search.evaluate((el, link) => {
    const push = history.pushState.bind(history);
    history.pushState = (data, title, url) => {
      if (String(url).includes('share=')) throw new DOMException('URL too long', 'SecurityError');
      push(data, title, url);
    };
    const clipboardData = new DataTransfer();
    clipboardData.setData('text/plain', link);
    const paste = new Event('paste', { bubbles: true, cancelable: true });
    Object.defineProperty(paste, 'clipboardData', { value: clipboardData });
    el.dispatchEvent(paste);
  }, 'https://live.flatppl.org/#share=' + GOLDEN[3].link);
  await expect(search).toHaveValue('');
  await expect(page.getByRole('button', { name: 'Run preview' })).toBeVisible();
  await expect(page.locator('#source-editor .cm-content')).toContainText('counts_data');
  await expect(page).toHaveURL(/#\/files\/new\/.*\.flatppl\?target=counts_data$/);
});

test('Export math opens the same format menu by hover and keyboard', async ({ page }) => {
  await page.locator('.file-list-link[data-path="' + fit + '"]').click({ button: 'right' });
  const button = page.getByRole('menuitem', { name: 'Export math', exact: true });
  const submenu = page.getByRole('menu', { name: 'Export math' });
  await expect(submenu).toBeHidden();
  await button.hover();
  await expect(submenu.getByRole('menuitem')).toHaveText([
    'Export as HTML', 'Export as Markdown', 'Export as LaTeX', 'Export as Typst',
  ]);
  await submenu.getByText('Export as Markdown').hover();
  await page.keyboard.press('Escape');
  await page.locator('#tools-btn').click();
  await button.focus();
  await button.press('ArrowRight');
  await expect(submenu.getByRole('menuitem').first()).toBeFocused();
  await page.keyboard.press('ArrowLeft');
  await expect(submenu).toBeHidden();
  await expect(button).toBeFocused();
  await page.keyboard.press('Enter');
  await submenu.getByText('Export as Markdown').click();
  await expect(page.locator('#source-header')).toHaveText('user/fit.md');
});

test('new subfolders and files survive an individual save and deletion', async ({ page }) => {
  const folder = (path: string) => page.locator('[data-folder="' + path + '"]');
  async function create(parent: string, command: string, name: string) {
    await folder(parent).click({ button: 'right' });
    page.once('dialog', dialog => dialog.accept(name));
    await page.getByRole('menuitem', { name: command, exact: true }).click();
  }
  await create('user', 'New folder', 'Notes');
  await create('user/Notes', 'New folder', 'Models');
  await create('user/Notes/Models', 'New file', 'example.flatppl');
  await expect(page.locator('#source-header')).toHaveText('user/Notes/Models/example.flatppl');
  const editor = page.locator('#source-editor .cm-content');
  await editor.focus();
  await page.keyboard.insertText('x = 42');
  await page.locator('#save-btn').click();
  await expect(page.locator('#source-status')).toHaveText('Saved in this browser');
  await page.reload();
  await expect(editor).toContainText('x = 42');
  page.once('dialog', dialog => dialog.accept());
  await page.locator('#delete-btn').click();
  await expect(page.locator('.file-list-link[data-path="user/Notes/Models/example.flatppl"]')).toHaveCount(0);
  await expect(folder('user/Notes/Models')).toBeVisible();
});

test('Command-Delete targets the focused file and respects cancellation', async ({ page }) => {
  const parent = page.locator('[data-folder="user"]');
  await parent.click({ button: 'right' });
  page.once('dialog', dialog => dialog.accept('notes.md'));
  await page.getByRole('menuitem', { name: 'New file', exact: true }).click();
  const file = page.locator('.file-list-link[data-path="user/notes.md"]');
  await expect(page.locator('#source-header')).toHaveText('user/notes.md');
  await page.locator('.file-list-link[data-path="' + fit + '"]').click();
  await expect(page.locator('#source-header')).toHaveText(fit);
  page.once('dialog', dialog => dialog.dismiss());
  await file.press('Meta+Backspace');
  await expect(file).toBeVisible();
  page.once('dialog', dialog => dialog.accept());
  await file.press('Meta+Backspace');
  await expect(file).toHaveCount(0);
  await expect(page.locator('#source-header')).toHaveText(fit);
});

const source = [
  'm = load_module("../common.flatppl")',
  'theta ~ Normal(0, 1)',
  'prior = lawof(record(theta = theta))',
  'y ~ Normal(theta, 1)',
  'K = kernelof(y, theta)',
  'L = likelihoodof(K, m.y)',
  'post = bayesupdate(L, prior)',
].join('\n');

test('Source edits apply only to the duplicate and reuse its captured imports and data', async ({ page }) => {
  await page.locator('#edit-toggle').click();
  const pane = page.locator('#cp-pane');
  async function replace(selector: string, text: string) {
    await page.locator(selector + ' .cm-content').focus();
    await page.keyboard.press('ControlOrMeta+a');
    await page.keyboard.insertText(text);
    await expect(page.locator(selector + ' .cm-content')).toContainText(text.split('\n')[0], { timeout: 2500 });
  }
  await replace('#source-editor', source);
  await page.locator('#cp-pin-model').click();
  await page.locator('#cp-tab').click();
  await pane.getByLabel('Sampler M1', { exact: true }).selectOption('is');
  await pane.getByLabel('Branch actions M1').click();
  await pane.getByRole('button', { name: 'Duplicate', exact: true }).click();
  await pane.getByLabel('Rename M2').fill('Shifted prior');
  await pane.locator('.cp-choice input[value=theta]').check();
  await pane.getByRole('button', { name: 'Sample pending' }).click();
  const results = pane.locator('.cp-pair b');
  await expect(results).toHaveCount(2);
  const original = await results.first().textContent();
  expect(Number(original)).toBeCloseTo(0.625, 0);
  await page.route('**/examples/**', route => route.abort());
  await pane.getByLabel('Source M2').click();
  const apply = pane.getByRole('button', { name: 'Apply to M2' });
  await replace('.cp-source', 'oops = missing_name');
  await apply.click();
  await expect(pane.locator('.cp-inspect').getByRole('alert')).toContainText('missing_name');
  await expect(results).toHaveCount(2);
  await expect(pane.locator('[data-sample]').last()).toBeDisabled();
  await pane.getByRole('button', { name: 'Discard', exact: true }).click();
  await expect(pane.locator('.cp-source')).toContainText('Normal(0, 1)');
  const edited = source.replace('Normal(0, 1)', 'Normal(4, 1)').replace('post =', 'new_post =');
  await replace('.cp-source', edited);
  await pane.getByLabel('Source M1').click();
  await expect(pane.locator('.cp-source')).toContainText('Normal(0, 1)');
  await pane.getByLabel('Source M2').click();
  await expect(pane.locator('.cp-source')).toContainText('Normal(4, 1)');
  await apply.click();
  await expect(pane.locator('.cp-id').last()).toContainText('new_post');
  await expect(pane.getByLabel('Rename M2')).toHaveValue('Shifted prior');
  await expect(pane.getByLabel('Sampler M2', { exact: true })).toHaveValue('is');
  await expect(results).toHaveCount(1);
  await expect(results.first()).toHaveText(original!);
  await expect(pane.locator('.cp-stat tbody tr').last()).toContainText('No draws');
  await pane.locator('[data-sample]').last().click();
  await expect(results).toHaveCount(2);
  expect(Number(await results.last().textContent())).toBeCloseTo(2.625, 0);
  await expect(page.locator('#source-editor .cm-content')).toContainText('Normal(0, 1)');
});

test('Open in editor keeps a branch’s imported data and leaves the current draft intact', async ({ page }) => {
  await page.locator('#edit-toggle').click();
  const editor = page.locator('#source-editor .cm-content');
  const pin = page.locator('#cp-pin-model');
  await editor.focus();
  await page.keyboard.press('ControlOrMeta+a');
  await page.keyboard.insertText(source);
  await pin.click();
  await editor.focus();
  await page.keyboard.press('ControlOrMeta+a');
  await page.keyboard.insertText('x = 42');
  await expect(pin).toBeDisabled();
  await page.locator('#cp-tab').click();
  await page.getByLabel('Branch actions M1').click();
  // Finishing the draft analysis must leave the branch actions open.
  await expect(page.locator('#cp-status')).toHaveText('Choose a posterior');
  await page.route('**/examples/**', route => route.abort());
  await page.getByRole('button', { name: 'Open in editor', exact: true }).click();
  await expect(page).toHaveURL(/#\/files\/new\/.+\?target=post$/);
  await expect(editor).toContainText('modules/common.flatppl');
  await expect(editor).toHaveAttribute('contenteditable', 'true');
  await pin.click();
  await page.locator('#cp-jump:visible, #cp-tab:visible').click();
  await expect(page.locator('.cp-model')).toHaveCount(2);
  await page.locator('#cp-tab').click();
  await page.goBack();
  await expect(editor).toContainText('x = 42');
});

test('Inspect edits captured data without replacing the original branch or files', async ({page})=>{
  await page.locator('#edit-toggle').click();
  await page.locator('#source-editor .cm-content').focus();
  await page.keyboard.press('ControlOrMeta+a');
  await page.keyboard.insertText(source);
  await expect(page.locator('#cp-pin-model')).toBeEnabled();
  await page.locator('#cp-pin-model').click();
  await page.locator('#cp-tab').click();
  const pane=page.locator('#cp-pane');
  await pane.getByLabel('Sampler M1',{exact:true}).selectOption('is');
  await pane.locator('.cp-choice input[value=theta]').check();
  await pane.locator('[data-sample]').first().click();
  await expect(pane.locator('.cp-pair b').first()).toBeVisible();
  await pane.getByLabel('Branch actions M1').click();
  await pane.locator('[data-do=inspect]').click();
  await page.locator('#ix-chart').waitFor();
  await page.locator('#ix-pane [data-action=change]').first().click();
  const data=await page.locator('#ix-file option').filter({hasText:'data.json'}).getAttribute('value');
  await page.locator('#ix-file').selectOption(data!);
  await page.locator('#ix-editor .cm-content').focus();
  await page.keyboard.press('ControlOrMeta+a');
  await page.keyboard.insertText('3.25');
  await expect(page.locator('#ix-diff')).toContainText('1.25');
  await expect(page.locator('#ix-diff')).toContainText('3.25');
  await page.locator('#ix-refit').click();
  await expect(pane.locator('.cp-model')).toHaveCount(2);
  await pane.locator('[data-sample]').last().click();
  const means=pane.locator('.cp-pair b');
  await expect(means).toHaveCount(2);
  expect(Number(await means.first().textContent())).toBeCloseTo(.625,0);
  expect(Number(await means.last().textContent())).toBeCloseTo(1.625,0);
});
