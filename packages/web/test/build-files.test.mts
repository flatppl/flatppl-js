import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { dirname, join } from 'node:path';
import { tmpdir } from 'node:os';
import { moduleDocLine, syncExampleCollections } from '../build-files.mts';

const collections = [{ path: 'examples', title: 'Examples' }, { path: 'posteriordb', title: 'PosteriorDB' }];

async function put(path: string, text: string) {
  await mkdir(dirname(path), { recursive: true });
  await writeFile(path, text);
}

async function corpus(t: import('node:test').TestContext) {
  const root = await mkdtemp(join(tmpdir(), 'flatppl-collections-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const siblingDir = join(root, 'source');
  const distDir = join(root, 'dist');
  await put(join(siblingDir, 'collections.json'), JSON.stringify(collections));
  await put(join(siblingDir, 'examples/model.flatppl'), 'x = 1');
  await put(join(siblingDir, 'posteriordb/group/model.flatppl'), 'm = load_module("shared.flatppl")\nx = m.x');
  await put(join(siblingDir, 'posteriordb/group/shared.flatppl'), 'x = 2');
  await put(join(siblingDir, 'posteriordb/group/README.md'), '# Group');
  await put(join(siblingDir, 'posteriordb/group/data.json'), '[1, 2, 3]');
  await put(join(siblingDir, 'private/model.flatppl'), 'x = 99');
  await put(join(distDir, 'vendor/engine.js'), 'web asset');
  return { root, siblingDir, distDir, archive: { owner: 'flatppl', repo: 'flatppl-examples', ref: 'main' }, env: {}, log() {} };
}

test('Learn links resolve to the original models with notices, without CLI fixtures', async t => {
  const opts = await corpus(t);
  const learnDir = join(opts.root, 'sheets');
  await put(join(learnDir, 'first.flatppl'), 'a = 1');
  await put(join(learnDir, 'NOTICE.md'), 'credits');
  await put(join(learnDir, 'LICENSE.txt'), 'license');
  await put(join(learnDir, 'ws.json'), '{}');
  const { collections, entries } = await syncExampleCollections({ ...opts, learnDir });
  assert.equal(collections.at(-1)?.path, 'learn');
  assert.deepEqual(entries.map(e => e.path).filter(p => p.startsWith('learn/')), ['learn/first.flatppl']);
  const dest = join(opts.distDir, 'learn');
  assert.equal(await readFile(join(dest, 'first.flatppl'), 'utf8'), 'a = 1');
  assert.equal(await readFile(join(dest, 'NOTICE.md'), 'utf8'), 'credits');
  assert.equal(await readFile(join(dest, 'LICENSE.txt'), 'utf8'), 'license');
  assert.equal(existsSync(join(dest, 'ws.json')), false);
  await syncExampleCollections(opts);
  assert.equal(existsSync(dest), false);
});

test('sibling and archive builds publish the same listed models and support files', async t => {
  const options = await corpus(t);
  const archive = join(options.root, 'source.tar.gz');
  execFileSync('tar', ['-czf', archive, '-C', options.root, 'source']);
  const requests: string[] = [];
  const bytes = await readFile(archive);
  t.mock.method(globalThis, 'fetch', async (url: string) => {
    requests.push(url);
    return new Response(bytes);
  });
  const local = await syncExampleCollections(options);
  assert.deepEqual(requests, []);
  assert.deepEqual(local.collections, collections);
  assert.deepEqual(local.entries.map(entry => entry.path), [
    'examples/model.flatppl', 'posteriordb/group/README.md',
    'posteriordb/group/data.json',
    'posteriordb/group/model.flatppl', 'posteriordb/group/shared.flatppl',
  ]);
  const remoteDir = join(options.root, 'remote-dist');
  const remote = await syncExampleCollections({ ...options, siblingDir: join(options.root, 'absent'), distDir: remoteDir });
  assert.deepEqual(remote, local);
  assert.deepEqual(requests, ['https://github.com/flatppl/flatppl-examples/archive/refs/heads/main.tar.gz']);
  for (const root of [options.distDir, remoteDir]) {
    assert.equal(await readFile(join(root, 'posteriordb/group/data.json'), 'utf8'), '[1, 2, 3]');
    assert.equal(await readFile(join(root, 'posteriordb/group/model.flatppl'), 'utf8'), 'm = load_module("shared.flatppl")\nx = m.x');
    assert.equal(existsSync(join(root, 'private')), false);
  }
});

test('a full rebuild removes deleted models and collections but keeps web assets', async t => {
  const options = await corpus(t);
  await put(join(options.distDir, 'models.json'), JSON.stringify(await syncExampleCollections(options)));
  await rm(join(options.siblingDir, 'posteriordb/group/shared.flatppl'));
  const edited = await syncExampleCollections(options);
  assert.equal(edited.entries.some(entry => entry.path.endsWith('shared.flatppl')), false);
  assert.equal(existsSync(join(options.distDir, 'posteriordb/group/shared.flatppl')), false);
  await put(join(options.distDir, 'models.json'), JSON.stringify(edited));
  await put(join(options.siblingDir, 'collections.json'), JSON.stringify(collections.slice(0, 1)));
  // Watch startup changes the visible manifest but retains watched directories.
  await put(join(options.distDir, 'models.json'), JSON.stringify(await syncExampleCollections({ ...options, clean: false })));
  const reduced = await syncExampleCollections(options);
  assert.deepEqual(reduced.entries.map(entry => entry.path), ['examples/model.flatppl']);
  assert.equal(existsSync(join(options.distDir, 'posteriordb')), false);
  assert.equal(await readFile(join(options.distDir, 'vendor/engine.js'), 'utf8'), 'web asset');
});

test('collection exclusions hide entries while preserving data and import paths', async t => {
  const options = await corpus(t);
  await put(join(options.siblingDir, 'collections.json'), JSON.stringify([
    collections[0], { ...collections[1], exclude: ['group/shared.flatppl'] },
  ]));
  const result = await syncExampleCollections(options);
  assert.deepEqual(result.entries.map(entry => entry.path), [
    'examples/model.flatppl', 'posteriordb/group/README.md',
    'posteriordb/group/data.json', 'posteriordb/group/model.flatppl',
  ]);
  assert.equal(await readFile(join(options.distDir, 'posteriordb/group/shared.flatppl'), 'utf8'), 'x = 2');
});

test('invalid catalogs cannot overwrite assets or partially publish a collection', async t => {
  const options = await corpus(t);
  await put(join(options.distDir, 'examples/model.flatppl'), 'previous example');
  // Each input exercises a different publication boundary, before any copy or prune.
  for (const invalid of [
    {},
    [collections[0], { path: '../escape', title: 'Escape' }],
    [collections[0], { path: 'vendor', title: 'Assets' }],
    [collections[0], { path: 'EXAMPLES', title: 'Duplicate' }],
    [collections[0], { path: 'posteriordb', title: ' ' }],
    [collections[0], { ...collections[1], exclude: 'model.flatppl' }],
    [collections[0], { ...collections[1], exclude: ['../model.flatppl'] }],
    [collections[1]],
    [collections[0], { path: 'absent', title: 'Missing directory' }],
  ]) {
    await put(join(options.siblingDir, 'collections.json'), JSON.stringify(invalid));
    await assert.rejects(syncExampleCollections(options));
    assert.equal(await readFile(join(options.distDir, 'examples/model.flatppl'), 'utf8'), 'previous example');
    assert.equal(await readFile(join(options.distDir, 'vendor/engine.js'), 'utf8'), 'web asset');
    assert.equal(existsSync(join(options.distDir, 'posteriordb')), false);
  }
});

test('an archive the github.com URL cannot serve comes from the REST API tarball', async t => {
  const options = await corpus(t);
  // The API tarball's top directory is <owner>-<repo>-<sha>, not <repo>-<ref>.
  const top = join(options.root, 'flatppl-flatppl-examples-0123abc');
  execFileSync('cp', ['-R', options.siblingDir, top]);
  const archive = join(options.root, 'api.tar.gz');
  execFileSync('tar', ['-czf', archive, '-C', options.root, 'flatppl-flatppl-examples-0123abc']);
  const bytes = await readFile(archive);
  const requests: [string, string | null][] = [];
  const fetchImpl: import('../scripts/github-download.mts').Fetch = async (url, init) => {
    requests.push([url, init.headers?.Authorization ?? null]);
    if (url.startsWith('https://github.com/')) return new Response('bad gateway', { status: 502, statusText: 'Bad Gateway' });
    return new Response(bytes);
  };
  const local = await syncExampleCollections(options);
  const remote = await syncExampleCollections({
    ...options, siblingDir: join(options.root, 'absent'), distDir: join(options.root, 'api-dist'),
    env: { GITHUB_TOKEN: 'tok' }, fetchImpl,
  });
  assert.deepEqual(remote, local);
  const web = 'https://github.com/flatppl/flatppl-examples/archive/refs/heads/main.tar.gz';
  assert.deepEqual(requests, [
    [web, null], [web, null], [web, null],
    ['https://api.github.com/repos/flatppl/flatppl-examples/tarball/main', 'Bearer tok'],
  ]);
});

test('moduleDocLine reads the doc-comment attached to flatppl_compat', () => {
  assert.equal(moduleDocLine('%%%\n# Eight schools\n\nBody.\n%%%\nflatppl_compat = "0.1"\nx = 1'), 'Eight schools');
  assert.equal(moduleDocLine('%%%md\n\n  Plain first line\n%%%\n\nflatppl_compat = "0.1"'), 'Plain first line');
  assert.equal(moduleDocLine('% One line\nflatppl_compat = "0.1"'), 'One line');
  // A doc-comment on another binding is not the module's.
  assert.equal(moduleDocLine('%%%\nAbout x\n%%%\nx = 1\nflatppl_compat = "0.1"'), null);
  assert.equal(moduleDocLine('# Plain comment\nx = 1'), null);
  assert.equal(moduleDocLine('%%%\nunclosed\nflatppl_compat = "0.1"'), null);
});

test('model entries carry their module doc line', async t => {
  const options = await corpus(t);
  await put(join(options.siblingDir, 'examples/model.flatppl'), '%%%\n# A model\n%%%\nflatppl_compat = "0.1"\nx = 1');
  const { entries } = await syncExampleCollections(options);
  assert.equal(entries.find(entry => entry.path === 'examples/model.flatppl')!.doc, 'A model');
  assert.equal('doc' in entries.find(entry => entry.path === 'posteriordb/group/shared.flatppl')!, false);
  assert.equal('doc' in entries.find(entry => entry.path === 'posteriordb/group/README.md')!, false);
});
