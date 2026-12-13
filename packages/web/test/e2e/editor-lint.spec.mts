import { expect, test } from '@playwright/test';

declare global { interface Window { bundledLintPasses: number } }

test('the editor shows file-backed model warnings from the existing analysis', async ({ page }) => {
  const path = 'editor-lint/main.flatppl';
  await page.route('**/' + path, route => route.fulfill({
    body: 'x = load_data("data.json", reals)\n% Orphan documentation',
  }));
  await page.route('**/editor-lint/data.json', route => route.fulfill({ json: 1.5 }));
  await page.goto('index.html');
  await page.waitForFunction(() => window.FlatPPLWeb?.viewer);
  await page.evaluate(path => {
    const process = window.FlatPPLEngine.processSource;
    window.bundledLintPasses = 0;
    window.FlatPPLEngine.processSource = (source: string, opts: { bundle?: unknown; path?: string } | undefined, ...rest: unknown[]) => {
      if (opts?.bundle && opts.path === path) window.bundledLintPasses++;
      return process(source, opts, ...rest);
    };
    window.location.hash = '#/files/' + path;
  }, path);

  await expect(page.locator('#source-editor .cm-lintRange-warning')).toHaveCount(1);
  expect(await page.evaluate(() => window.bundledLintPasses)).toBe(0);
});

test('the startup pulse waits for the editor and source, then leaves imports to the viewer', async ({ page }) => {
  const primary = 'startup/entry.flatppl';
  const text = 'm = load_module("other.flatppl")\nvalue = m.x\n';
  let sendSource!: () => void, sendImport!: () => void;
  const source = new Promise<void>(resolve => { sendSource = resolve; });
  const dependency = new Promise<void>(resolve => { sendImport = resolve; });
  await page.route('**/' + primary, async route => {
    await source;
    await route.fulfill({ body: text });
  });
  await page.route('**/startup/other.flatppl', async route => {
    await dependency;
    await route.fulfill({ body: 'x = 2\n' });
  });
  await page.goto('index.html#/files/' + primary);
  const pulse = page.locator('#playground-loading');
  await expect(pulse).toHaveText('Loading FlatPPL Playground');
  await expect(page.locator('#app')).toHaveAttribute('inert', '');
  const imported = page.waitForRequest('**/startup/other.flatppl');
  sendSource();
  await imported;
  await expect(pulse).toHaveCount(0);
  await expect(page.locator('#file-tree [data-path]').first()).toBeAttached();
  await expect(page.locator('#source-editor .cm-content')).toContainText('m.x');
  await expect(page.locator('#cp-tab')).toBeVisible();
  sendImport();
  await expect(page.locator('#cy canvas').first()).toBeAttached();
});
