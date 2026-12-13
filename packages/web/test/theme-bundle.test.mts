import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtemp, mkdir, readFile, rm, stat, symlink, writeFile } from 'node:fs/promises';
import { spawn } from 'node:child_process';
import { join, dirname } from 'node:path';
import { tmpdir } from 'node:os';
import { verifyThemeBundle, describeThemeBundle } from '../scripts/verify-theme.mts';
import { THEME_FILES, THEME_PIN, resolveThemeSource, syncTheme, themeReleaseUrl } from '../scripts/fetch-theme.mts';

// The theme is provisioned at build time (scripts/fetch-theme.mts): a
// sibling checkout is copied unverified, the pinned release is downloaded
// and held to its own manifest. No network here — the release path is
// exercised with a tarball built from a fixture bundle.

async function tmp(t: import('node:test').TestContext, prefix: string) {
  const dir = await mkdtemp(join(tmpdir(), prefix));
  t.after(() => rm(dir, { recursive: true, force: true }));
  return dir;
}

/** A fake theme checkout: every required file, small distinct contents. */
async function fakeCheckout(dir: string) {
  for (const f of THEME_FILES) {
    await mkdir(dirname(join(dir, f)), { recursive: true });
    await writeFile(join(dir, f), `fixture ${f}\n`);
  }
}

/** A fake release bundle: a checkout plus a manifest listing it. */
async function fakeBundle(dir: string, { release = THEME_PIN, name = 'flatppl-theme' } = {}) {
  await fakeCheckout(dir);
  const files = [];
  for (const path of THEME_FILES) {
    const buf = await readFile(join(dir, path));
    files.push({ path, sha256: createHash('sha256').update(buf).digest('hex'), size: (await stat(join(dir, path))).size });
  }
  const manifest = { schema: 1, name, version: release.replace(/^v/, ''), source: { repository: 'https://github.com/flatppl/flatppl-theme', commit: 'f'.repeat(40), release }, files };
  await writeFile(join(dir, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n');
  return manifest;
}

function tarGz(dir: string, archive: string) {
  return new Promise<void>((resolve, reject) => {
    const p = spawn('tar', ['-czf', archive, '-C', dir, '.'], { stdio: 'ignore' });
    p.on('error', reject);
    p.on('exit', (code) => (code === 0 ? resolve() : reject(new Error('tar exit ' + code))));
  });
}

/** A fetch() stand-in serving one archive for one URL. */
function fakeFetch(expectedUrl: string, archivePath: string) {
  const calls: string[] = [];
  const impl: import('../scripts/github-download.mts').Fetch = async (url) => {
    calls.push(url);
    if (url !== expectedUrl) return new Response(null, { status: 404, statusText: 'Not Found' });
    const buf = await readFile(archivePath);
    return new Response(buf);
  };
  return { impl, calls };
}

test('a bundle passes its own manifest; tampering, stray files and a missing file are reported', async (t) => {
  const dir = await tmp(t, 'theme-bundle-');
  await fakeBundle(dir);
  assert.deepEqual(await verifyThemeBundle(dir), []);
  assert.deepEqual(await describeThemeBundle(dir), { status: 'verified', version: THEME_PIN.slice(1), errors: [] });

  await writeFile(join(dir, 'tokens.css'), 'tampered\n');
  await writeFile(join(dir, 'extra.css'), 'stray\n');
  await rm(join(dir, 'shell.js'));
  const errors = await verifyThemeBundle(dir);
  assert.ok(errors.includes('tokens.css: size mismatch'));
  assert.ok(errors.includes('tokens.css: SHA-256 mismatch'));
  assert.ok(errors.includes('extra.css: not declared in manifest'));
  assert.ok(errors.includes('shell.js: missing'));
  assert.equal((await describeThemeBundle(dir)).status, 'invalid');
});

test('a checkout copy (no manifest) is unverified, an empty drop dir is missing', async (t) => {
  const dir = await tmp(t, 'theme-copy-');
  assert.equal((await describeThemeBundle(dir)).status, 'missing');
  await fakeCheckout(dir);
  assert.deepEqual(await describeThemeBundle(dir), { status: 'unverified', version: null, errors: [] });
  assert.deepEqual(await verifyThemeBundle(dir), ['manifest.json: missing']);
});

test('resolution precedence: FLATPPL_THEME_DIR, then the sibling checkout, then the pinned release', async (t) => {
  const root = await tmp(t, 'theme-root-');
  const repoRoot = join(root, 'flatppl-js');
  await mkdir(repoRoot);
  assert.deepEqual(resolveThemeSource({ repoRoot, env: {} }), { kind: 'release', tag: THEME_PIN });
  assert.deepEqual(resolveThemeSource({ repoRoot, env: { FLATPPL_THEME_REF: 'v9.9.9' } }), { kind: 'release', tag: 'v9.9.9' });

  const sibling = join(root, 'flatppl-theme');
  await mkdir(sibling);
  assert.deepEqual(resolveThemeSource({ repoRoot, env: {} }), { kind: 'dir', path: sibling, label: 'sibling' });
  assert.equal(resolveThemeSource({ repoRoot, env: { FLATPPL_THEME_NO_SIBLING: '1' } }).kind, 'release');
  const explicit = join(root, 'elsewhere');
  assert.deepEqual(resolveThemeSource({ repoRoot, env: { FLATPPL_THEME_DIR: explicit } }), { kind: 'dir', path: explicit, label: 'FLATPPL_THEME_DIR' });
});

test('themeReleaseUrl names the release asset flatppl-theme publishes', () => {
  assert.equal(themeReleaseUrl('v0.1.8'), 'https://github.com/flatppl/flatppl-theme/releases/download/v0.1.8/flatppl-theme-v0.1.8.tar.gz');
});

test('a checkout is copied file by file, unverified, and re-copied on the next sync', async (t) => {
  const root = await tmp(t, 'theme-sync-dir-');
  const checkout = join(root, 'checkout');
  await fakeCheckout(checkout);
  const themeDir = join(root, 'drop');
  const logs: string[] = [];
  const r = await syncTheme({ repoRoot: join(root, 'repo'), themeDir, env: { FLATPPL_THEME_DIR: checkout }, log: (m) => logs.push(m) });
  assert.equal(r.verified, false);
  assert.equal(r.source.kind, 'dir');
  assert.equal(await readFile(join(themeDir, 'tokens.css'), 'utf8'), 'fixture tokens.css\n');
  assert.ok(logs[0].startsWith('theme: using UNVERIFIED FLATPPL_THEME_DIR checkout at '));
  assert.equal((await describeThemeBundle(themeDir)).status, 'unverified');

  await writeFile(join(checkout, 'tokens.css'), 'edited\n');
  await syncTheme({ repoRoot: join(root, 'repo'), themeDir, env: { FLATPPL_THEME_DIR: checkout }, log: () => {} });
  assert.equal(await readFile(join(themeDir, 'tokens.css'), 'utf8'), 'edited\n');
});

test('a directory that is not a theme checkout is refused with the missing files named', async (t) => {
  const root = await tmp(t, 'theme-sync-bad-');
  await mkdir(join(root, 'notatheme'));
  await assert.rejects(
    syncTheme({ repoRoot: join(root, 'repo'), themeDir: join(root, 'drop'), env: { FLATPPL_THEME_DIR: join(root, 'notatheme') }, log: () => {} }),
    /not a flatppl-theme checkout — missing .*tokens\.css/,
  );
});

test('the release path downloads the pinned tarball, verifies it, and then reuses the cached copy', async (t) => {
  const root = await tmp(t, 'theme-sync-rel-');
  const src = join(root, 'src');
  await fakeBundle(src);
  const archive = join(root, 'bundle.tar.gz');
  await tarGz(src, archive);
  const { impl, calls } = fakeFetch(themeReleaseUrl(THEME_PIN), archive);
  const themeDir = join(root, 'drop');
  const env = { FLATPPL_THEME_NO_SIBLING: '1' };
  const logs: string[] = [];

  const first = await syncTheme({ repoRoot: join(root, 'repo'), themeDir, env, log: (m) => logs.push(m), fetchImpl: impl });
  assert.deepEqual(first, { source: { kind: 'release', tag: THEME_PIN }, verified: true, version: THEME_PIN.slice(1) });
  assert.equal(calls.length, 1);
  assert.equal(logs.at(-1), `theme: fetched flatppl-theme ${THEME_PIN} from GitHub (verified)`);
  assert.deepEqual(await verifyThemeBundle(themeDir), []);

  const second = await syncTheme({ repoRoot: join(root, 'repo'), themeDir, env, log: (m) => logs.push(m), fetchImpl: impl });
  assert.equal(second.verified, true);
  assert.equal(calls.length, 1, 'no second download');
  assert.equal(logs.at(-1), `theme: using cached flatppl-theme ${THEME_PIN} (verified)`);

  // A cache for another tag is not reused: the pinned tag is fetched
  // (and here, 404s) instead.
  await assert.rejects(
    syncTheme({ repoRoot: join(root, 'repo'), themeDir, env: { ...env, FLATPPL_THEME_REF: 'v0.0.1' }, log: () => {}, fetchImpl: impl }),
    /could not download .*v0\.0\.1/,
  );
  // Three tries at the download URL, then three at the REST API release lookup.
  assert.deepEqual(calls.slice(1), [
    ...Array(3).fill(themeReleaseUrl('v0.0.1')),
    ...Array(3).fill('https://api.github.com/repos/flatppl/flatppl-theme/releases/tags/v0.0.1'),
  ], 'the other tag was actually requested (with retries)');
});

test('a symlink inside a bundle fails verification and is never installed', async (t) => {
  const root = await tmp(t, 'theme-sync-symlink-');
  const src = join(root, 'src');
  await fakeBundle(src);
  await symlink('/etc/hostname', join(src, 'leak.txt'));
  assert.ok((await verifyThemeBundle(src)).includes('leak.txt: not a regular file'));
  const archive = join(root, 'bundle.tar.gz');
  await tarGz(src, archive);
  const { impl } = fakeFetch(themeReleaseUrl(THEME_PIN), archive);
  const themeDir = join(root, 'drop');
  await assert.rejects(
    syncTheme({ repoRoot: join(root, 'repo'), themeDir, env: { FLATPPL_THEME_NO_SIBLING: '1' }, log: () => {}, fetchImpl: impl }),
    /leak\.txt: not a regular file/,
  );
  assert.equal((await describeThemeBundle(themeDir)).status, 'missing');
});

test('a release that no longer bundles a required file is refused', async (t) => {
  const root = await tmp(t, 'theme-sync-dropped-');
  const src = join(root, 'src');
  const manifest = await fakeBundle(src);
  manifest.files = manifest.files.filter((f) => f.path !== 'shell.js');
  await rm(join(src, 'shell.js'));
  await writeFile(join(src, 'manifest.json'), JSON.stringify(manifest) + '\n');
  const archive = join(root, 'bundle.tar.gz');
  await tarGz(src, archive);
  const { impl } = fakeFetch(themeReleaseUrl(THEME_PIN), archive);
  await assert.rejects(
    syncTheme({ repoRoot: join(root, 'repo'), themeDir: join(root, 'drop'), env: { FLATPPL_THEME_NO_SIBLING: '1' }, log: () => {}, fetchImpl: impl }),
    /does not bundle shell\.js/,
  );
});

test('a sibling copy takes every file under assets/, not only the listed ones', async (t) => {
  const root = await tmp(t, 'theme-sync-assets-');
  const checkout = join(root, 'checkout');
  await fakeCheckout(checkout);
  await writeFile(join(checkout, 'assets', 'new-icon.svg'), '<svg/>\n');
  const themeDir = join(root, 'drop');
  await syncTheme({ repoRoot: join(root, 'repo'), themeDir, env: { FLATPPL_THEME_DIR: checkout }, log: () => {} });
  assert.equal(await readFile(join(themeDir, 'assets', 'new-icon.svg'), 'utf8'), '<svg/>\n');
});

test('syncTheme derives the default drop dir from the repo root it is given', async (t) => {
  const root = await tmp(t, 'theme-sync-default-');
  const checkout = join(root, 'flatppl-theme');
  await fakeCheckout(checkout);
  const repoRoot = join(root, 'flatppl-js');
  await mkdir(repoRoot);
  const r = await syncTheme({ repoRoot, env: {}, log: () => {} });
  assert.equal(r.source.kind, 'dir');
  assert.equal(r.source.label, 'sibling');
  assert.equal(await readFile(join(repoRoot, 'vendor', 'flatppl-theme', 'tokens.css'), 'utf8'), 'fixture tokens.css\n');
});

test('a tarball whose contents fail their manifest is rejected and nothing is installed', async (t) => {
  const root = await tmp(t, 'theme-sync-tamper-');
  const src = join(root, 'src');
  await fakeBundle(src);
  await writeFile(join(src, 'shell.js'), 'tampered after the manifest was written\n');
  const archive = join(root, 'bundle.tar.gz');
  await tarGz(src, archive);
  const { impl } = fakeFetch(themeReleaseUrl(THEME_PIN), archive);
  const themeDir = join(root, 'drop');
  await assert.rejects(
    syncTheme({ repoRoot: join(root, 'repo'), themeDir, env: { FLATPPL_THEME_NO_SIBLING: '1' }, log: () => {}, fetchImpl: impl }),
    /fails its own manifest[\s\S]*shell\.js: SHA-256 mismatch/,
  );
  assert.equal((await describeThemeBundle(themeDir)).status, 'missing');
});

test('a tarball for a different release than the one asked for is rejected', async (t) => {
  const root = await tmp(t, 'theme-sync-wrongtag-');
  const src = join(root, 'src');
  await fakeBundle(src, { release: 'v0.0.9' });
  const archive = join(root, 'bundle.tar.gz');
  await tarGz(src, archive);
  const { impl } = fakeFetch(themeReleaseUrl(THEME_PIN), archive);
  await assert.rejects(
    syncTheme({ repoRoot: join(root, 'repo'), themeDir: join(root, 'drop'), env: { FLATPPL_THEME_NO_SIBLING: '1' }, log: () => {}, fetchImpl: impl }),
    (error: Error) => error.message.includes(`is not flatppl-theme ${THEME_PIN} (manifest says flatppl-theme v0.0.9)`),
  );
});

test('a release asset the download URL cannot serve comes through the REST API, verified the same way', async (t) => {
  const root = await tmp(t, 'theme-sync-api-');
  const src = join(root, 'src');
  await fakeBundle(src);
  const archive = join(root, 'bundle.tar.gz');
  await tarGz(src, archive);
  const buf = await readFile(archive);
  const assetUrl = 'https://api.github.com/repos/flatppl/flatppl-theme/releases/assets/42';
  const calls: [string, string | null, string | null][] = [];
  const impl: import('../scripts/github-download.mts').Fetch = async (url, init) => {
    calls.push([url, init.headers?.Accept ?? null, init.headers?.Authorization ?? null]);
    if (url === themeReleaseUrl(THEME_PIN)) return new Response(null, { status: 504, statusText: 'Gateway Timeout' });
    if (url === `https://api.github.com/repos/flatppl/flatppl-theme/releases/tags/${THEME_PIN}`) {
      const body = Buffer.from(JSON.stringify({ assets: [{ name: 'other.zip', url: 'x' }, { name: `flatppl-theme-${THEME_PIN}.tar.gz`, url: assetUrl }] }));
      return new Response(body);
    }
    if (url === assetUrl && init.headers?.Accept === 'application/octet-stream') {
      return new Response(buf);
    }
    return new Response(null, { status: 404, statusText: 'Not Found' });
  };
  const themeDir = join(root, 'drop');
  const got = await syncTheme({ repoRoot: join(root, 'repo'), themeDir, env: { FLATPPL_THEME_NO_SIBLING: '1', GITHUB_TOKEN: 'tok' }, log: () => {}, fetchImpl: impl });
  assert.deepEqual(got, { source: { kind: 'release', tag: THEME_PIN }, verified: true, version: THEME_PIN.slice(1) });
  assert.deepEqual(await verifyThemeBundle(themeDir), []);
  assert.deepEqual(calls.slice(3), [
    [`https://api.github.com/repos/flatppl/flatppl-theme/releases/tags/${THEME_PIN}`, 'application/vnd.github+json', 'Bearer tok'],
    [assetUrl, 'application/octet-stream', 'Bearer tok'],
  ]);
  assert.equal(calls.slice(0, 3).every(([u, , auth]) => u === themeReleaseUrl(THEME_PIN) && auth === null), true,
    'the download URL is tried first, without the token');
});
