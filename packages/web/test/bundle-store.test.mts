/// <reference lib="es2024.promise" />
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire, stripTypeScriptTypes } from 'node:module';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const engine = require('../../engine/index.ts');
const encode = (text: string) => new TextEncoder().encode(text);
const decode = (bytes: Uint8Array) => new TextDecoder().decode(bytes);

type StoredBundle = { folder: string; bytes: Uint8Array };
type FileEntry = { path: string };
type RequestStub<T> = { result: T; onsuccess?: () => void };
type TransactionStub = { objectStore(): object; oncomplete?: () => void };

function store(records?: StoredBundle[], window: vm.Context = { FlatPPLEngine: engine }) {
  if (records) window.indexedDB = {
    open() {
      const request: RequestStub<{ transaction(): TransactionStub }> = { result: { transaction: () => {
        const tx: TransactionStub = { objectStore: () => ({
          get(folder: string) {
            const read: RequestStub<StoredBundle | undefined> = { result: records.find(item => item.folder === folder) };
            queueMicrotask(() => read.onsuccess!());
            return read;
          },
          getAll() {
            const read: RequestStub<StoredBundle[]> = { result: records };
            queueMicrotask(() => read.onsuccess!());
            return read;
          },
          add(record: StoredBundle) { records.push(record); queueMicrotask(() => tx.oncomplete!()); },
          put(record: StoredBundle) {
            const old = records.findIndex(item => item.folder === record.folder);
            if (old >= 0) records.splice(old, 1);
            records.push(record);
            queueMicrotask(() => tx.oncomplete!());
          },
          delete(folder: string) {
            const old = records.findIndex(item => item.folder === folder);
            if (old >= 0) records.splice(old, 1);
            queueMicrotask(() => tx.oncomplete!());
          },
        }) };
        return tx;
      } } };
      queueMicrotask(() => request.onsuccess!());
      return request;
    },
  };
  else Object.defineProperty(window, 'indexedDB', { get() { throw new Error('Preview touched persistent storage'); } });
  vm.runInNewContext(stripTypeScriptTypes(readFileSync(new URL('../src/bundle-store.ts', import.meta.url), 'utf8')),
    { window, console, TextEncoder, TextDecoder, Uint8Array });
  return window.FlatPPLWebBundles;
}

/** The bundle store, the resolver reading through it, and the options of each graph resolution. */
function storeWithResolver(records?: StoredBundle[], host: vm.Context = {}) {
  const resolutions: { limits?: unknown }[] = [];
  const window: vm.Context = { ...host, FlatPPLEngine: { ...engine, resolveBundleBytes(...args: [string, Uint8Array, unknown, { limits?: unknown }]) {
    resolutions.push(args[3]);
    return engine.resolveBundleBytes(...args);
  } } };
  const bundles = store(records, window);
  vm.runInNewContext(stripTypeScriptTypes(readFileSync(new URL('../src/resolver.ts', import.meta.url), 'utf8')),
    { window, console, fetch: host.fetch, document: { baseURI: 'https://gallery.invalid/' }, URL, TextEncoder, TextDecoder, Uint8Array });
  return { bundles, resolver: window.FlatPPLWebResolver, resolutions };
}

test('an embedded share can run a ZIP import without discovering or replacing saved bundles', async () => {
  const inner = await engine.writeArchive({ 'main.flatppl': encode('y=1\n') });
  const bytes = await engine.writeArchive({ 'main.flatppl': encode('m=load_module("inner.zip")\n'), 'inner.zip': inner });
  const records = [{ folder: 'user/local', bytes }];
  const { bundles, resolver } = storeWithResolver(records, { document: {}, __FLATPPL_CONFIG__: { embed: true } });
  await bundles.init();
  assert.equal(bundles.list(true).length, 0);
  await assert.rejects(bundles.save(bytes, 'copy'), /Open in Playground/);
  await assert.rejects(resolver.readBytes('user/local/main.flatppl'), /outside this embed/);
  const { path, reused } = await bundles.open(bytes, 'share', undefined, { limits: bundles.LINK_LIMITS });
  assert.equal(reused, false);
  bundles.previewFolders.add(bundles.folder(path));
  assert.equal(await bundles.select(bundles.folder(path), 'inner.zip/main.flatppl'), null);
  bundles.previewFolders.delete(bundles.folder(path));
  const graph = await resolver.resolveBundle(path, undefined, { strict: true });
  assert.equal(Object.keys(graph.sources).length, 2);
  assert.equal(resolver.embedFiles.size, 0);
});

test('an embedded example admits its published inputs but edits cannot add new file access', async () => {
  const primary = 'examples/sub/model.flatppl';
  const files = new Map([
    ['https://gallery.invalid/' + primary, 'm=load_module("../common.flatppl")\nn=load_module("https://remote.invalid/n.flatppl")'],
    ['https://gallery.invalid/examples/common.flatppl', 'd=load_data("data.json",reals)'],
    ['https://gallery.invalid/examples/data.json', '1'],
    ['https://remote.invalid/n.flatppl', 'y=1'],
  ]);
  const requests: string[] = [], approvals: string[] = [];
  const { resolver } = storeWithResolver(undefined, {
    __FLATPPL_CONFIG__: { embed: true, approveEmbed: async (message: string) => { approvals.push(message); return true; } },
    fetch(url: string) { requests.push(url); return new Response(files.get(url)); },
  });
  resolver.embedFiles.add(primary);
  await resolver.resolveBundle(primary, undefined, { strict: true });
  const drafts = { 'examples/data.json': '42' };
  const edited = await resolver.resolveBundle(primary, undefined, { drafts, strict: true });
  assert.equal(decode(edited.files['examples/data.json']), '42');
  await assert.rejects(resolver.resolveBundle(primary, 'm=load_module("other.flatppl")', { strict: true }), /outside this embed/);
  await assert.rejects(resolver.readBytes('https://remote.invalid/other.flatppl'), /outside this embed/);
  assert.equal(approvals.length, 1);
  assert.deepEqual(requests, [...files.keys()]);
});

test('a published example cannot grant access to pages or other collections through an input URL', async () => {
  const requests: string[] = [];
  const { resolver } = storeWithResolver(undefined, {
    __FLATPPL_CONFIG__: { embed: true },
    fetch(url: string) {
      requests.push(url);
      return new Response('a=load_module("page.html?file=x.flatppl")\nb=load_module("../user/local.flatppl")\nc=load_module("page.html")');
    },
  });
  resolver.embedFiles.add('examples/model.flatppl');
  await resolver.resolveBundle('examples/model.flatppl');
  assert.deepEqual(requests, ['https://gallery.invalid/examples/model.flatppl']);
  assert.equal(resolver.embedFiles.size, 1);
});

test('bundle preview mounts nested scopes without storage and saves every member with its drafts', async () => {
  const inner = await engine.writeArchive({
    'wrapped/main.flatppl': encode('x=3\n'), 'wrapped/data.bin': new Uint8Array([0, 255, 128]),
    'wrapped/empty/': new Uint8Array(),
  });
  const outer = await engine.writeArchive({
    'main.flatppl': encode('m=load_module("inner.zip")\nn=load_module("sub")\n'),
    'inner.zip': inner, 'sub/main.flatppl': encode('x=4\n'),
  });
  const bundles = store();
  const opened = await bundles.open(outer, 'model.zip');
  assert.equal(opened.path, 'new/model/main.flatppl');
  const primary = bundles.canonical(opened.path);
  const graph = await engine.resolveBundleBytes(primary, await bundles.read(primary), (path: string) => bundles.read(path));
  await bundles.registerGraph(graph);
  assert.ok(bundles.list(false).some((entry: FileEntry) => entry.path === 'new/model/inner.zip/main.flatppl'));
  assert.deepEqual(Array.from(await bundles.read('new/model/inner.zip/data.bin')), [0, 255, 128]);
  const draft = { 'new/model/inner.zip/main.flatppl': 'x=9\n', 'new/model/sub/main.flatppl': 'x=8\n' };
  const zip = await bundles.snapshot(opened.path, draft);
  const saved = await engine.readArchive(zip, { id: 'saved.zip' });
  const nested = await engine.readArchive(await saved.read('inner.zip'), { id: 'inner.zip' });
  assert.equal(nested.root, 'wrapped');
  assert.equal(decode(await nested.read('main.flatppl')), 'x=9\n');
  assert.deepEqual(Array.from(await nested.read('data.bin')), [0, 255, 128]);
  assert.equal(nested.entries.empty.directory, true);
  assert.equal(decode(await saved.read('sub/main.flatppl')), 'x=8\n');
  await nested.close(); await saved.close();
  await bundles.discard(opened.path);
  assert.deepEqual(Array.from(bundles.list(false)), []);
  assert.equal(await bundles.read(primary), null);
});

test('a draft through a symbolic link updates its target and preserves the link and empty directories', async () => {
  const bytes = await engine.writeArchive({
    'main.flatppl': encode('x=1\n'), 'alias.flatppl': encode('main.flatppl'), 'empty/': new Uint8Array(),
  }, { symlinks: ['alias.flatppl'] });
  const bundles = store();
  const opened = await bundles.open(bytes, 'links.zip');
  const drafts = { 'new/links/alias.flatppl': 'x=12\n' };
  assert.equal(bundles.draftFor(bundles.canonical(opened.path), drafts), 'x=12\n');
  const archive = await engine.readArchive(await bundles.snapshot(opened.path, drafts), { id: 'saved.zip' });
  assert.equal(decode(await archive.read('main.flatppl')), 'x=12\n');
  assert.equal(archive.entries['alias.flatppl'].symlink, true);
  assert.equal(await archive.readLink('alias.flatppl'), 'main.flatppl');
  assert.equal(archive.entries.empty.directory, true);
  await archive.close();
});

test('a shared selection restores unvisited nested and directory bundles within their roots', async () => {
  const nested = await engine.writeArchive({
    'wrapped/main.flatppl': encode('x=3\n'), 'wrapped/point name.flatppl': encode('x=4\n'),
  });
  const outer = await engine.writeArchive({
    'main.flatppl': encode('x=1\n'), 'unused.zip': nested,
    'sub/main.flatppl': encode('x=2\n'), 'sub/point.flatppl': encode('x=5\n'),
    ['deep/'.repeat(1_000) + 'point.flatppl']: encode('x=6\n'),
  });
  const bundles = store();
  const opened = await bundles.open(outer, 'selection.zip');
  const folder = bundles.folder(opened.path);
  assert.ok(!bundles.list(false).some((entry: FileEntry) => entry.path.includes('unused.zip/')));
  const selected = await bundles.select(folder, 'unused.zip/point name.flatppl');
  assert.equal(selected, folder + '/unused.zip/point name.flatppl');
  assert.equal(decode(await bundles.read(selected)), 'x=4\n');
  assert.equal(engine.parseArchiveMemberId(bundles.canonical(selected)).path, 'wrapped/point name.flatppl');
  const directory = await bundles.select(folder, 'sub/point.flatppl');
  const member = engine.parseArchiveMemberId(bundles.canonical(directory));
  assert.equal(member.path, 'point.flatppl');
  assert.equal(engine.parseArchiveMemberId(member.archiveId).path, 'sub');
  const deep = await bundles.select(folder, 'deep/'.repeat(1_000) + 'point.flatppl');
  assert.equal(decode(await bundles.read(deep)), 'x=6\n');
  assert.equal(await bundles.select(folder, 'unused.zip/missing.flatppl'), null);
  assert.equal(await bundles.select(folder, '../main.flatppl'), null);
  await bundles.discard(opened.path);
});

test('restoring a member cannot bypass the shared archive nesting limit', async () => {
  let bytes = await engine.writeArchive({ 'main.flatppl': encode('x=1\n') });
  for (let i = 0; i < engine.DEFAULT_LIMITS.maxDepth; i++) {
    bytes = await engine.writeArchive({ 'main.flatppl': encode('x=1\n'), 'nested.zip': bytes });
  }
  const bundles = store();
  const opened = await bundles.open(bytes, 'deep.zip');
  const selection = 'nested.zip/'.repeat(engine.DEFAULT_LIMITS.maxDepth) + 'main.flatppl';
  await assert.rejects(bundles.select(bundles.folder(opened.path), selection), /nesting limit/);
  await bundles.discard(opened.path);
});

test('limits given when opening a bundle also bound its nested archives', async () => {
  const inner = await engine.writeArchive({ 'main.flatppl': encode('x=1\n'), 'a.flatppl': encode('a=1\n'),
    'b.flatppl': encode('b=1\n') });
  const outer = await engine.writeArchive({ 'main.flatppl': encode('m=load_module("inner.zip")\n'), 'inner.zip': inner });
  const bundles = store();
  const limited = await bundles.open(outer, 'limited.zip', undefined, { limits: { maxEntries: 4 } });
  await assert.rejects(bundles.select(bundles.folder(limited.path), 'inner.zip/main.flatppl'), /entry count/);
  const unlimited = await bundles.open(outer, 'unlimited.zip');
  assert.equal(await bundles.select(bundles.folder(unlimited.path), 'inner.zip/main.flatppl'),
    'new/unlimited/inner.zip/main.flatppl');
  const shallow = await bundles.open(outer, 'shallow.zip', undefined, { limits: { maxDepth: 1 } });
  await assert.rejects(bundles.select(bundles.folder(shallow.path), 'inner.zip/main.flatppl'), /nesting limit/);
  for (const opened of [limited, unlimited, shallow]) await bundles.discard(opened.path);
});

test('concurrent opens under one name get separate folders', async () => {
  const bundles = store();
  const archives = await Promise.all(['x=1\n', 'x=2\n'].map(source => engine.writeArchive({ 'main.flatppl': encode(source) })));
  const [first, second] = await Promise.all(archives.map(bytes => bundles.open(bytes, 'same.zip')));
  assert.notEqual(first.path, second.path);
  assert.equal(decode(await bundles.read(first.path)), 'x=1\n');
  assert.equal(decode(await bundles.read(second.path)), 'x=2\n');
  for (const opened of [first, second]) await bundles.discard(opened.path);
});

test('a standalone archive stays a single editable file through save and reload', async () => {
  const records: StoredBundle[] = [];
  const bundles = store(records);
  const bytes = await engine.writeArchive({ 'main.flatppl': encode('x=1\n') });
  const opened = await bundles.open(bytes, 'model.flatppl.zip');
  assert.equal(opened.path, 'new/model.flatppl');
  assert.deepEqual(Array.from(bundles.list(false), (entry: FileEntry) => entry.path), [opened.path]);
  assert.equal(await bundles.select(bundles.folder(opened.path), 'main.flatppl'), opened.path);
  assert.equal(bundles.displayPath(bundles.canonical(opened.path)), opened.path);
  const edited = await bundles.snapshot(opened.path, { [opened.path]: 'x=2\n' });
  const saved = await bundles.save(edited, 'kept.flatppl');
  await bundles.discard(opened.path);
  assert.equal(saved, 'user/kept.flatppl');
  const reloaded = store(records);
  await reloaded.init();
  assert.deepEqual(Array.from(reloaded.list(true), (entry: FileEntry) => entry.path), [saved]);
  assert.equal(decode(await reloaded.read(saved)), 'x=2\n');
  const reused = await reloaded.open(edited, 'shared-model');
  assert.equal(reused.path, saved);
  assert.equal(reused.reused, true);
  await reloaded.remove(saved);
  assert.equal(records.length, 0);
  assert.equal(reloaded.has(saved), false);
});

test('a standalone archive keeps missing imports inside its root', async () => {
  const { bundles, resolver } = storeWithResolver();
  const opened = await bundles.open(await engine.writeArchive({
    'main.flatppl': encode('m=load_module("missing.flatppl")\nx=m.x\n'),
  }), 'isolated');
  // A loose source at the apparent sibling path must not satisfy an archive import.
  const drafts = { 'new/missing.flatppl': 'x=99\n' };
  await assert.rejects(resolver.resolveBundle(opened.path, undefined, { strict: true, drafts }), /missing/);
  assert.equal(decode(await bundles.read(opened.path)), 'm=load_module("missing.flatppl")\nx=m.x\n');
});

test('standalone archive names avoid loose files and later uploads avoid their aliases', async () => {
  const window: vm.Context = { FlatPPLEngine: engine,
    FlatPPLWebEphemeral: { list: () => [{ path: 'new/model.flatppl' }] } };
  const bundles = store([], window);
  const bytes = await engine.writeArchive({ 'main.flatppl': encode('x=1\n') });
  const opened = await bundles.open(bytes, 'model.zip');
  assert.equal(opened.path, 'new/model-2.flatppl');
  const saved = await bundles.save(bytes, 'model');
  vm.runInNewContext(stripTypeScriptTypes(readFileSync(new URL('../src/user-store.ts', import.meta.url), 'utf8')),
    { window, console });
  assert.equal(window.FlatPPLWebUserStore.pathForUpload('model.flatppl'), 'user/model-2.flatppl');
  assert.equal(decode(await bundles.read(saved)), 'x=1\n');
});

for (const order of ['file first', 'bundle first', 'concurrent']) {
  test('standalone file and bundle folder names stay distinct: ' + order, async () => {
    const bundles = store();
    const single = await engine.writeArchive({ 'main.flatppl': encode('x=1\n') });
    const multiple = await engine.writeArchive({ 'main.flatppl': encode('x=2\n'), 'data.json': encode('{}') });
    const openFile = () => bundles.open(single, 'model');
    const openBundle = () => bundles.open(multiple, 'model.flatppl.flatppl');
    let file, bundle;
    if (order === 'concurrent') [file, bundle] = await Promise.all([openFile(), openBundle()]);
    else if (order === 'file first') { file = await openFile(); bundle = await openBundle(); }
    else { bundle = await openBundle(); file = await openFile(); }
    assert.equal(bundle.path.startsWith(file.path + '/'), false);
    assert.equal(decode(await bundles.read(file.path)), 'x=1\n');
    assert.equal(decode(await bundles.read(bundle.path)), 'x=2\n');
    await bundles.discard(file.path);
    await bundles.discard(bundle.path);
  });
}

test('an unlisted preview stays out of the file tree and the unsaved-work warning', async () => {
  const bundles = store();
  const bytes = await engine.writeArchive({ 'main.flatppl': encode('x=1\n') });
  const hidden = await bundles.open(bytes, 'hidden.zip', undefined, { listed: false });
  assert.equal(await bundles.read(hidden.path) instanceof Uint8Array, true);
  assert.equal(bundles.list(false).length, 0);
  assert.equal(bundles.hasUnsaved(), false);
  const shown = await bundles.open(bytes, 'shown.zip');
  assert.deepEqual(Array.from(bundles.list(false), (entry: FileEntry) => entry.path), [shown.path]);
  assert.equal(bundles.hasUnsaved(), true);
  for (const opened of [hidden, shown]) await bundles.discard(opened.path);
});

test('resolving a dependency graph applies the limits of its bundle', async () => {
  const inner = await engine.writeArchive({ 'main.flatppl': encode('x=1\n') });
  const outer = await engine.writeArchive({ 'main.flatppl': encode('m=load_module("inner.zip")\n'), 'inner.zip': inner });
  const { bundles, resolver, resolutions } = storeWithResolver();
  const limits = { maxEntries: 9, maxPathBytes: 64 };
  const limited = await bundles.open(outer, 'limited.zip', undefined, { limits });
  const unlimited = await bundles.open(outer, 'unlimited.zip');
  // Graph resolution reads nested archives itself, so it needs the same bounds as the mount.
  for (const opened of [limited, unlimited]) {
    const graph = await resolver.resolveBundle(opened.path, undefined, { strict: true });
    assert.ok(Object.keys(graph.sources).some(path => path.includes('inner.zip')));
  }
  assert.deepEqual(resolutions.map(options => options.limits), [limits, undefined]);
});

function router(bundles?: ReturnType<typeof store>) {
  const window: vm.Context = { FlatPPLWebBundles: bundles, location: { hash: '' } };
  vm.runInNewContext(stripTypeScriptTypes(readFileSync(new URL('../src/router.ts', import.meta.url), 'utf8')),
    { window, console });
  return { window, ...window.FlatPPLWebRouter };
}

test('routes retain content or hosted origins only within their unsaved bundle', async () => {
  const bundles = store();
  const bytes = await engine.writeArchive({ 'main.flatppl': encode('x=1\n'), 'other.flatppl': encode('x=2\n') });
  const first = await bundles.open(bytes, 'first.zip');
  const second = await bundles.open(bytes, 'second.zip');
  const r = router({ ...bundles, isSaved: (path: string) => path.startsWith('user/') || bundles.isSaved(path),
    folder: (path: string) => path?.startsWith('user/saved/') ? 'user/saved' : bundles.folder(path) });
  for (const origin of [{ share: 'AQIDBA' }, { archive: 'https://example.org/model.zip?revision=2' }]) {
    r.window.location.hash = r.serialize({ model: first.path, ...origin });
    r.navigateTo({ model: 'new/first/other.flatppl', target: 'x' });
    const same = r.parseHash();
    assert.equal(same.model, 'new/first/other.flatppl');
    assert.equal(same.target, 'x');
    for (const [key, value] of Object.entries(origin)) assert.equal(same[key], value);
    r.navigateTo({ model: second.path });
    assert.equal(r.parseHash().share, undefined);
    assert.equal(r.parseHash().archive, undefined);
    r.navigateTo({ model: 'user/saved/main.flatppl', ...origin });
    assert.equal(r.parseHash().share, undefined);
    assert.equal(r.parseHash().archive, undefined);
  }
  await bundles.discard(first.path); await bundles.discard(second.path);
});

test('a QR share URL holds its token, marker included, right after #', () => {
  const r = router();
  r.window.location.hash = '#~1234567';
  assert.equal(r.parseHash().share, '~1234567');
  r.window.location.hash = '#~1234567&target=x';
  assert.equal(r.parseHash().share, '~1234567');
  assert.equal(r.parseHash().target, 'x');
});

test('share selection parameters decode URLSearchParams spaces and retain literal plus signs', () => {
  const r = router();
  const selection = new URLSearchParams({ share: 'AQIDBA', model: 'a folder/model+1.flatppl' });
  r.window.location.hash = '#' + selection;
  assert.equal(r.parseHash().model, 'a folder/model+1.flatppl');
});

test('URL inputs keep long share tokens and enforce a single value per routing field', () => {
  const r = router();
  const share = 'A'.repeat(128 * 1024);
  r.window.location.hash = '#share=' + share;
  assert.equal(r.parseHash().share, share);
  for (const hash of [
    '#share=first&share=second',
    '#~123&share=second',
    '#~123&archive=https%3A%2F%2Fexample.org%2Fa.zip',
    '#/files/a.flatppl?model=b.flatppl',
    '#share=first&archive=https%3A%2F%2Fexample.org%2Fa.zip',
    '#model=%XX',
  ]) {
    r.window.location.hash = hash;
    assert.ok(r.parseHash().error);
  }
  r.window.location.hash = '#/files/caf%C3%A9.flatppl?target=x';
  assert.equal(r.parseHash().model, 'café.flatppl');
  assert.equal(r.parseHash().target, 'x');
});

test('incoming link limits preserve local ZIP support', async () => {
  const bundles = store();
  const long = 'a/'.repeat(33) + 'x.txt';
  const deep = await engine.writeArchive({ 'main.flatppl': encode('x=1'), [long]: encode('data') });
  await assert.rejects(bundles.open(deep, 'deep.zip', undefined, { limits: bundles.LINK_LIMITS }));
  assert.deepEqual(Array.from(bundles.list(false)), []);
  const local = await bundles.open(deep, 'deep.zip');
  assert.equal(decode(await bundles.read(bundles.folder(local.path) + '/' + long)), 'data');
  await bundles.discard(local.path);
  const large = await engine.writeArchive({
    'main.flatppl': encode('x=1'), 'data.txt': new Uint8Array(2 * 1024 ** 2 + 1),
  }, { compression: 'deflate' });
  await assert.rejects(bundles.open(large, 'large.zip', undefined, { limits: bundles.LINK_LIMITS }));
  assert.deepEqual(Array.from(bundles.list(false)), []);
});

test('a preview route cannot open a ZIP and Run keeps the mounted budget', async () => {
  const { bundles, resolver } = storeWithResolver();
  const inner = await engine.writeArchive({ 'main.flatppl': encode('y=1\n') });
  const outer = await engine.writeArchive({
    'main.flatppl': encode('m=load_module("sub")\n'),
    'sub/main.flatppl': encode('n=load_module("inner.zip")\n'), 'sub/inner.zip': inner,
  });
  for (const maxEntries of [3, 4]) {
    const opened = await bundles.open(outer, 'preview', undefined, { limits: { maxEntries } });
    const folder = bundles.folder(opened.path);
    bundles.previewFolders.add(folder);
    assert.equal(await bundles.select(folder, 'sub/inner.zip/main.flatppl'), null);
    assert.equal(await bundles.select(folder, 'sub/main.flatppl'), folder + '/sub/main.flatppl');
    const resolve = () => resolver.resolveBundle(opened.path, undefined, { strict: true });
    await assert.rejects(resolve(), { code: 'ZIP_PREVIEW' });
    bundles.previewFolders.delete(folder);
    if (maxEntries === 3) await assert.rejects(resolve(), /entry count/);
    else assert.equal(Object.keys((await resolve()).sources).length, 3);
    await bundles.discard(opened.path);
  }
});

test('a saved preview keeps ZIP imports closed and its byte budget across reload', async () => {
  const records: StoredBundle[] = [];
  const nested = await engine.writeArchive({ 'main.flatppl': encode('y=1\n'), 'data.bin': new Uint8Array(4096) },
    { compression: 'deflate' });
  const bytes = await engine.writeArchive({ 'main.flatppl': encode('m=load_module("inner.zip")\n'), 'inner.zip': nested });
  const path = await store(records).save(bytes, 'saved', undefined, { maxTotalBytes: 2048 });
  const { bundles, resolver } = storeWithResolver(records);
  await bundles.init();
  const resolve = () => resolver.resolveBundle(path, undefined, { strict: true });
  await assert.rejects(resolve(), { code: 'ZIP_PREVIEW' });
  bundles.previewFolders.delete(bundles.folder(path));
  await assert.rejects(resolve(), /total size limit/);
});

test('nested archives retain the URL preview budgets and accept ordinary Deflate', async () => {
  const bundles = store();
  const nested = await engine.writeArchive({
    'main.flatppl': encode('x=2'), 'data.txt': new Uint8Array(2 * 1024 ** 2 + 1),
  }, { compression: 'deflate' });
  const outer = await engine.writeArchive({ 'main.flatppl': encode('x=1'), 'nested.zip': nested },
    { compression: 'deflate' });
  const opened = await bundles.open(outer, 'outer.zip', undefined, { limits: bundles.LINK_LIMITS });
  assert.equal(decode(await bundles.read(opened.path)), 'x=1');
  await assert.rejects(bundles.select(bundles.folder(opened.path), 'nested.zip/main.flatppl'));
  assert.equal(bundles.list(false).length, 2);
  await bundles.discard(opened.path);
});

test('reusing a saved bundle replaces nested readers that had local upload limits', async () => {
  const nested = await engine.writeArchive({
    'main.flatppl': encode('x=2'), 'data.bin': new Uint8Array(2 * 1024 ** 2 + 1),
  }, { compression: 'deflate' });
  const bytes = await engine.writeArchive({ 'main.flatppl': encode('x=1'), 'nested.zip': nested });
  const bundles = store([{ folder: 'user/saved', bytes }]);
  await bundles.init();
  assert.equal(await bundles.select('user/saved', 'nested.zip/main.flatppl'), 'user/saved/nested.zip/main.flatppl');
  const reopened = await bundles.open(bytes, 'shared', undefined, { limits: bundles.LINK_LIMITS });
  assert.equal(reopened.reused, true);
  assert.equal(reopened.path, 'user/saved/main.flatppl');
  await assert.rejects(bundles.select('user/saved', 'nested.zip/main.flatppl'));
});

test('saved reuse accepts a smaller ZIP representation of the same files', async () => {
  const files = { 'main.flatppl': encode('x=1'), 'data.bin': new Uint8Array(8192) };
  const stored = await engine.writeArchive(files, { compression: 'store' });
  const compressed = await engine.writeArchive(files, { compression: 'deflate' });
  assert.ok(stored.length > compressed.length);
  const bundles = store([{ folder: 'user/saved', bytes: stored }]);
  await bundles.init();
  const opened = await bundles.open(compressed, 'shared', undefined,
    { limits: { ...bundles.LINK_LIMITS, maxArchiveBytes: compressed.length } });
  assert.equal(opened.reused, true);
  assert.equal(decode(await bundles.read(opened.path)), 'x=1');
  assert.equal((await bundles.read('user/saved/data.bin')).length, files['data.bin'].length);
});

test('concurrent saved reuse keeps both previews readable and bounded', async () => {
  const bytes = await engine.writeArchive({
    'main.flatppl': encode('x=1'), 'alias.flatppl': encode('main.flatppl'),
  }, { symlinks: ['alias.flatppl'] });
  const entered = Promise.withResolvers<void>(), resume = Promise.withResolvers<void>();
  let replacements = 0;
  const bundles = store([{ folder: 'user/saved', bytes }], { FlatPPLEngine: {
    ...engine,
    async readArchive(bytes: Uint8Array, options: { id: string; limits?: unknown }) {
      const archive = await engine.readArchive(bytes, options);
      if (options.id === 'user/saved.flatppl.zip' && options.limits && ++replacements === 1) {
        const resolve = archive.resolve.bind(archive);
        archive.resolve = async (path: string) => {
          entered.resolve();
          await resume.promise;
          return resolve(path);
        };
      }
      return archive;
    },
  } });
  await bundles.init();
  const first = bundles.open(bytes, 'shared', undefined, { limits: bundles.LINK_LIMITS });
  await entered.promise;
  let second;
  try { second = await bundles.open(bytes, 'shared', undefined, { limits: bundles.LINK_LIMITS }); }
  finally { resume.resolve(); }
  const reused = await first;
  assert.equal(reused.reused, true);
  assert.equal(second.reused, false);
  for (const opened of [reused, second]) {
    assert.equal(decode(await bundles.read(opened.path)), 'x=1');
    assert.equal(bundles.limits(opened.path), bundles.LINK_LIMITS);
    assert.equal(decode(await bundles.read(bundles.folder(opened.path) + '/alias.flatppl')), 'x=1');
  }
  await bundles.discard(second.path);
  assert.equal(decode(await bundles.read(reused.path)), 'x=1');
});

test('a folder copy rewrites external edges once and preserves internal files and drafts', async () => {
  const records: StoredBundle[] = [];
  const { bundles, resolver } = storeWithResolver(records);
  const drafts = {
    'case/a.flatppl': 'm = load_module("../lib/shared.flatppl")\nx = m.y\n',
    'case/child/b.flatppl': 'ref = "../../lib/shared.flatppl"\nm = load_module(ref)\nz = m.y\n',
    'case/modules/shared.flatppl': 'stub = 99\n',
    'case/notes.md': 'work in progress',
    'lib/shared.flatppl': 'y = load_data("data.json", reals)\n',
    'lib/data.json': '3.25',
  };
  const paths = Object.keys(drafts).filter(path => path.startsWith('case/'));
  const contents = await resolver.folderFiles('case', paths, drafts);
  const saved = await bundles.local.add('case', contents) + '/a.flatppl';
  assert.equal(bundles.has(saved), false);
  const reload = storeWithResolver(records);
  await reload.bundles.init();
  assert.equal(reload.bundles.local.list().length, 6);
  assert.equal(decode(await reload.resolver.readBytes('user/case/modules/shared.flatppl')), 'stub = 99\n');
  assert.equal(decode(await reload.resolver.readBytes('user/case/notes.md')), drafts['case/notes.md']);
  const a = await reload.resolver.resolveBundle(saved, undefined, { strict: true });
  const b = await reload.resolver.resolveBundle('user/case/child/b.flatppl', undefined, { strict: true });
  const shared = a.resolutions[a.primaryPath].modules['modules/shared-2.flatppl'];
  assert.ok(shared);
  assert.equal(b.resolutions[b.primaryPath].modules['../modules/shared-2.flatppl'], shared);
  assert.equal(decode(a.files[a.resolutions[shared].data['../data/data.json']]), '3.25');
  await assert.rejects(bundles.local.add('case', contents), /already uses/);
});

test('data-only folder copies keep binary bytes and single-model folders stay folders', async () => {
  const { resolver, bundles } = storeWithResolver([]);
  const zip = await engine.writeArchive({
    'main.flatppl': encode('x=1'), 'data/raw.bin': new Uint8Array([0, 255, 33]),
  });
  await bundles.open(zip, 'source');
  const data = await resolver.folderFiles('new/source/data', ['new/source/data/raw.bin'], {});
  const root = await bundles.local.add('data', data);
  assert.deepEqual(Array.from(await resolver.readBytes(root + '/raw.bin')), [0, 255, 33]);
  const model = await resolver.folderFiles('study', ['study/main.flatppl'], { 'study/main.flatppl': 'x=2' });
  assert.equal(await bundles.local.add('study', model), 'user/study');
  assert.equal(bundles.local.list().length, 2);
});

test('older folder copies keep their files and drop the internal ZIP alias on reload', async () => {
  const bytes = await engine.writeArchive({
    'main.flatppl': encode('fit.flatppl'), 'fit.flatppl': encode('x=1'), 'data.bin': new Uint8Array([0, 255]),
  }, { symlinks: ['main.flatppl'] });
  const record = { folder: 'user/study', folderEntry: 'fit.flatppl', bytes };
  const records = [record];
  const store = storeWithResolver(records);
  await store.bundles.init();
  assert.equal(store.bundles.local.list().length, 2);
  assert.equal(store.bundles.local.read('user/study/main.flatppl'), null);
  await store.bundles.local.rename('user/study/fit.flatppl', 'new.flatppl');
  await store.bundles.local.save('user/study/new.flatppl', 'x=4');
  await store.bundles.local.remove('user/study/data.bin');
  const reload = storeWithResolver(records);
  await reload.bundles.init();
  assert.equal(reload.bundles.local.list().length, 1);
  assert.equal(decode(await reload.resolver.readBytes('user/study/new.flatppl')), 'x=4');
});

test('downloading a local folder keeps unfinished edits and binary data', async () => {
  const { bundles, resolver } = storeWithResolver([]);
  const root = await bundles.local.add('study', {
    'fit.flatppl': encode('v=4'), 'raw.bin': new Uint8Array([0, 255]),
  });
  const draft = 'x = load_module("missing.flatppl")\nmu = ';
  const files = await resolver.folderFiles(root, bundles.local.paths(root), { [root + '/fit.flatppl']: draft });
  const bytes = await resolver.folderArchive(files, 'fit.flatppl');
  const archive = await engine.readArchive(bytes, { id: 'study.zip' });
  try {
    assert.equal(decode(await archive.read('fit.flatppl')), draft);
    assert.deepEqual(Array.from(await archive.read('raw.bin')), [0, 255]);
  } finally { await archive.close(); }
  assert.equal(decode(bundles.local.read(root + '/fit.flatppl')), 'v=4');
});
