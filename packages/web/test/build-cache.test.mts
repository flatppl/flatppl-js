// Tests for build-cache.mts: content-hashed asset names, the reference
// rewrite in pages and configs, and the service worker manifest.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, mkdir, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import {
  contentHash, hashedName, referencePattern, rewriteReferences, pageAssets,
  hashAssets, writeServiceWorker,
} from '../build-cache.mts';

async function withDist(files: Record<string, string>, fn: (directory: string) => Promise<void>) {
  const dir = await mkdtemp(join(tmpdir(), 'flatppl-cache-'));
  try {
    for (const [path, body] of Object.entries(files)) {
      await mkdir(join(dir, path, '..'), { recursive: true });
      await writeFile(join(dir, path), body);
    }
    await fn(dir);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

test('hashedName inserts the hash before the last extension', () => {
  assert.equal(hashedName('vendor/engine.min.js', 'abc'), 'vendor/engine.min.abc.js');
  assert.equal(hashedName('style.css', 'abc'), 'style.abc.css');
  assert.match(contentHash('x'), /^[0-9a-f]{10}$/);
});

test('referencePattern matches quoted relative, ./ and rooted references only', () => {
  const hits = (s: string) => (s.match(referencePattern('app.js')) || []).length;
  assert.equal(hits('<script src="app.js">'), 1);
  assert.equal(hits("import('./app.js')"), 1);
  assert.equal(hits('<script src="/play/app.js">'), 1);
  assert.equal(hits('<script src="pane-app.js">'), 0);
  assert.equal(hits('<script src="app.json">'), 0);
  assert.equal(hits('app.js'), 0);
  assert.equal(rewriteReferences('"vendor/a.js" "/vendor/a.js"', new Map([['vendor/a.js', 'vendor/a.1.js']])),
    '"vendor/a.1.js" "/vendor/a.1.js"');
});

test('pageAssets lists local scripts and stylesheets, not icons or remote URLs', () => {
  const html = '<script src="theme/shell.js"></script><link rel="icon" href="favicon.ico">'
    + '<link rel="stylesheet" href="/style.css"><script defer src="app.js"></script>'
    + '<script src="https://example.org/x.js"></script>';
  assert.deepEqual([...pageAssets(html)], ['theme/shell.js', 'style.css', 'app.js']);
});

test('hashAssets renames page assets, rewrites configs and pages, and removes stale copies', async () => {
  await withDist({
    'index.html': '<script defer src="vendor/lib.js"></script><script defer src="config.js"></script>'
      + '<link rel="stylesheet" href="style.css">',
    '404.html': '<link rel="stylesheet" href="/style.css">',
    'config.js': 'cfg = { lazy: "vendor/lazy.js" };',
    'vendor/lib.js': 'lib',
    'vendor/lazy.js': 'lazy',
    'vendor/lazy.0123456789.js': 'stale',
    'sw.js': 'const previous = ["vendor/lib.js"];',
    'style.css': 'body{}',
  }, async (dist) => {
    const renames = await hashAssets({ distDir: dist, configs: ['config.js'], assets: ['vendor/lazy.js'] });
    const lazy = renames.get('vendor/lazy.js')!;
    assert.equal(lazy, hashedName('vendor/lazy.js', contentHash('lazy')));
    assert.deepEqual((await readdir(join(dist, 'vendor'))).sort(),
      [lazy.slice(7), renames.get('vendor/lib.js')!.slice(7)].sort());
    const config = renames.get('config.js')!;
    assert.equal(await readFile(join(dist, config), 'utf8'), `cfg = { lazy: "${lazy}" };`);
    const index = await readFile(join(dist, 'index.html'), 'utf8');
    assert.ok(index.includes(`src="${config}"`));
    assert.ok(index.includes(`href="${renames.get('style.css')}"`));
    assert.ok((await readFile(join(dist, '404.html'), 'utf8')).includes(`href="/${renames.get('style.css')}"`));
  });
});

test('hashAssets refuses a reference it cannot rewrite', async () => {
  await withDist({
    'index.html': '<script src="vendor/lib.js"></script>',
    'vendor/lib.js': 'lib',
    'vendor/other.js': 'load("vendor/lib.js")',
  }, async (dist) => {
    await assert.rejects(hashAssets({ distDir: dist, configs: [], assets: [] }), /other\.js still references vendor\/lib\.js/);
  });
});

test('writeServiceWorker precaches every file but the skipped ones and versions by content', async () => {
  await withDist({
    'index.html': 'page',
    'app.1234567890.js': 'app',
    'models.json': '{}',
    'vendor/big.wasm': 'wasm',
    '.hidden': 'x',
  }, async (dist) => {
    const opts = { distDir: dist, workerJs: '/* worker */\n', immutable: new Set(['app.1234567890.js']), skip: ['vendor/big.wasm'] };
    const first = await writeServiceWorker(opts);
    assert.deepEqual(first.precache, ['./', 'app.1234567890.js', 'index.html', 'models.json']);
    assert.deepEqual(first.immutable, ['app.1234567890.js']);
    const sw = await readFile(join(dist, 'sw.js'), 'utf8');
    assert.ok(sw.includes('const SW_MANIFEST = ' + JSON.stringify(first) + ';\n/* worker */'));
    assert.equal((await writeServiceWorker(opts)).version, first.version);
    await writeFile(join(dist, 'models.json'), '{"changed":true}');
    assert.notEqual((await writeServiceWorker(opts)).version, first.version);
  });
});
