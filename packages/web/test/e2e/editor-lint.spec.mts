import { expect, test } from '@playwright/test';

declare global { interface Window { bundledLintPasses: number } }

test('the editor shows file-backed model warnings from the existing analysis', async ({ page }) => {
  const path = 'editor-lint/main.flatppl';
  await page.route('**/' + path, route => route.fulfill({
    body: 'x = load_data("data.json", reals)\n% Orphan documentation',
  }));
  await page.route('**/editor-lint/data.json', route => route.fulfill({ json: 1.5 }));
  await page.goto('/');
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
