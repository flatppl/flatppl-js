// Share links in the extension host. src/shareLinks.js and lib/zstd.wasm come from build:vendor.
const test: typeof import('node:test') = require('node:test');
const assert: typeof import('node:assert/strict') = require('node:assert/strict');
const fs: typeof import('node:fs') = require('node:fs');
const path: typeof import('node:path') = require('node:path');
const { createShareService, shareQrHtml, LINK_LIMITS, NOT_A_SHARE } = require('../src/shareLinks.js');
const { createBundleHost } = require('../src/bundleHost.js');
const api = require('../../engine/bundle.ts');
const { moduleDeps } = require('../../engine/index.ts');

const wasm = async () => fs.readFileSync(path.join(__dirname, '..', 'lib', 'zstd.wasm'));
type Fields = { scheme: string; authority: string; path: string; query: string };
type Uri = Fields & { with(next: Partial<Fields>): Uri; toString(): string };
type Context = import('node:test').TestContext;
type Member = import('../../share/src/format').ShareMember;

const encode = (text: string) => new TextEncoder().encode(text);
const BASE = 'https://live.flatppl.org/';
const golden = import('../../share/test/golden.mts');

/** Archive members by name, comparable with deepEqual. */
async function listing(zip: Uint8Array) {
  const archive: import('../../engine/bundle-types').Archive = await api.readArchive(zip, { id: 'listing.zip' });
  try {
    const out: Record<string, string> = {};
    for (const [name, entry] of Object.entries(archive.entries)) {
      out[name] = entry.directory ? 'directory' : entry.symlink ? 'link to ' + await archive.readLink(name)
        : Buffer.from(await archive.read(name)).toString('hex');
    }
    return out;
  } finally { await archive.close(); }
}
const membersListing = async (_shares: unknown, members: Member[]) => listing(await api.writeArchive(Object.fromEntries(members.map(m =>
  [m.kind === 'directory' ? m.name + '/' : m.name, m.bytes])), { symlinks: members.filter(m => m.kind === 'symlink').map(m => m.name) }));

/** Fail the test on any network request. */
function noNetwork(t: Context) {
  const original = globalThis.fetch;
  globalThis.fetch = async (url) => { throw new Error('unexpected network request: ' + url); };
  t.after(() => { globalThis.fetch = original; });
}

test('golden tokens open in the extension and the extension makes them', async () => {
  const shares = createShareService(api, wasm, moduleDeps);
  for (const g of (await golden).GOLDEN) {
    for (const token of [g.link, g.qr, BASE + '#share=' + g.link, BASE + '#' + g.qr]) {
      const opened = await shares.open(token);
      assert.deepEqual(await listing(opened.archive), await membersListing(shares, g.members), g.name);
      assert.deepEqual([opened.model, opened.target, opened.link, opened.problem],
        [g.view.model || null, g.view.target || null, g.link, null]);
    }
    const links = await shares.create(g.members, g.view, BASE);
    assert.deepEqual(links, { url: BASE + '#share=' + g.link, qrUrl: BASE + '#' + g.qr });
  }
});

test('a playground route keeps its member and binding', async () => {
  const shares = createShareService(api, wasm, moduleDeps);
  const { link } = (await golden).GOLDEN[2];
  const route = await shares.open(`${BASE}#/files/new/shared-model/main.flatppl?share=${link}`);
  assert.deepEqual([route.model, route.target], ['main.flatppl', null]);
  const target = await shares.open(`${BASE}#share=${link}&target=m`);
  assert.deepEqual([target.model, target.target], ['modules/prior.flatppl', 'm']);
});

test('links that would not open get no link, and the message names the reason', async () => {
  const shares = createShareService(api, wasm, moduleDeps);
  const view = { model: '', target: '' };
  const main = (text: string) => ({ name: 'main.flatppl', kind: 'file', bytes: encode(text) });
  const files = Array.from({ length: LINK_LIMITS.maxEntries },
    (_, i) => ({ name: `file${i}`, kind: 'file', bytes: new Uint8Array() }));
  await assert.rejects(shares.create([main('x = 1\n'), ...files], view, BASE),
    /8 MiB in all, 256 entries and 4 nesting levels/);
  await assert.rejects(shares.create([main('x = 1\n')], view, 'file:///tmp/'), /HTTP or HTTPS/);
  await assert.rejects(shares.create([main('m = load_module("missing.flatppl")\n')], view, BASE), /missing\.flatppl/);
  await assert.rejects(shares.create([main('x = 1\n'), { name: 'data.bin', kind: 'file',
    bytes: new Uint8Array(48 * 2 ** 20) }], view, BASE), /48 MiB of content/);
  assert.equal(LINK_LIMITS.maxEntries, 256);
});

test('example and gallery links are refused offline', async (t) => {
  noNetwork(t);
  const shares = createShareService(api, wasm, moduleDeps);
  for (const input of [BASE, `${BASE}#/files/examples/eight-schools.flatppl?target=theta`,
    `${BASE}#model=examples/eight-schools.flatppl`, `${BASE}#archive=https%3A%2F%2Fexample.org%2Fm.zip`,
    'https://example.org/models/eight-schools.flatppl', 'examples/eight-schools.flatppl']) {
    await assert.rejects(shares.open(input), (error: Error) => error.message === NOT_A_SHARE, input);
  }
  await assert.rejects(shares.open(BASE + '#share=AB'), /Invalid share link/);
});

/** A minimal VS Code surface for the bundle host, as in bundle-host.test.ts. */
function host() {
  const calls: { approve: string[]; cache: { url: string; offline: boolean }[]; reads: string[] } =
    { approve: [], cache: [], reads: [] };
  const uri = (fields: Partial<Fields>): Uri => ({ scheme: 'file', authority: '', path: '/', query: '', ...fields,
    with(next: Partial<Fields>) { return uri({ ...this, ...next }); }, toString() { return `${this.scheme}://${this.path}?${this.query}`; } });
  const vscode = {
    EventEmitter: class { event() {} dispose() {} fire() {} },
    Uri: { from: uri, parse: (value: string) => uri({ path: value }) },
    FileType: { File: 1, Directory: 2 }, FilePermission: { Readonly: 1 }, FileChangeType: { Changed: 1 },
    FileSystemError: { FileNotFound: (value: unknown) => new Error('FileNotFound ' + value) },
    workspace: { textDocuments: [], fs: { async readFile(value: Uri) { calls.reads.push(String(value)); throw new Error('no file'); } } },
  };
  const cache = { isUrl: (value: string) => /^https?:/.test(value),
    async fetchToCache(url: string, options: { offline: boolean }) { calls.cache.push({ url, offline: !!options.offline }); throw new Error('not cached'); } };
  const bundles = createBundleHost(vscode, api, cache, async (url: string) => { calls.approve.push(url); return false; });
  return { bundles, calls, uri };
}

/** The shared codec without the pre-check, to make a token no host would hand out. */
async function rawCore() {
  const outfile = path.join(fs.mkdtempSync(path.join(require('node:os').tmpdir(), 'flatppl-share-core-')), 'core.cjs');
  await require('esbuild').build({ entryPoints: [path.join(__dirname, '../../share/src/core.ts')], bundle: true,
    platform: 'node', format: 'cjs', outfile, target: 'node16', loader: { '.zdict': 'binary' } });
  return require(outfile).createShareCore(wasm);
}

/** A bundle whose member imports a module by URL. Export vendors such modules, so only a hand-made token holds one. */
const REMOTE = 'https://example.org/r.flatppl';
const remoteMembers = () => [
  { name: 'main.flatppl', kind: 'file', bytes: encode('m = load_module("modules/remote.flatppl")\nx = m.r.y\n') },
  { name: 'modules/remote.flatppl', kind: 'file', bytes: encode(`r = load_module("${REMOTE}")\n`) },
];
const REMOTE_PROBLEM = `modules/remote.flatppl: Bundle paths must be relative: '${REMOTE}'`;

test('a remote load_module in a decoded bundle fails with the engine message, and nothing is fetched or approved', async (t) => {
  noNetwork(t);
  const shares = createShareService(api, wasm, moduleDeps);
  await assert.rejects(shares.create(remoteMembers(), { model: '', target: '' }, BASE),
    (error: Error) => error.message === `The playground would not open this link: ${REMOTE_PROBLEM}.`);
  const { link } = await (await rawCore()).encode({ model: '', target: '' }, remoteMembers());
  const opened = await shares.open(BASE + '#share=' + link);
  assert.equal(opened.problem, REMOTE_PROBLEM);
  const h = host();
  const id = '/flatppl-share/remote.flatppl.zip';
  const graph = await h.bundles.mount(id, opened.archive, h.uri({ scheme: 'flatppl-share', path: '/remote' }), LINK_LIMITS);
  // Visualize resolves the member as the panel does, which is not strict.
  const member = h.bundles.uriFor(graph.primaryPath);
  await assert.rejects(h.bundles.resolve(member, undefined, true), /Bundle paths must be relative/);
  await h.bundles.resolve(member, undefined, false);
  assert.deepEqual(h.calls, { approve: [], cache: [], reads: [] });
});

test('opening a share and background resolution defer ZIP imports until Visualize', async () => {
  const shares = createShareService(api, wasm, moduleDeps);
  const view = { model: '', target: '' };
  const files = [
    { name: 'main.flatppl', kind: 'file', bytes: encode('m = load_module("prior.zip")\n') },
    { name: 'prior.zip', kind: 'file', bytes: await api.writeArchive({ 'main.flatppl': encode('y = 2\n') }) },
  ];
  const shared = await shares.open((await shares.create(files, view, BASE)).url);
  assert.equal(shared.problem, null);
  for (const maxEntries of [2, 3]) {
    const h = host();
    const graph = await h.bundles.mount('/flatppl-share/model.zip', shared.archive,
      h.uri({ scheme: 'flatppl-share', path: '/model' }), { ...shared.limits, maxEntries });
    const uri = h.bundles.uriFor(graph.primaryPath);
    assert.equal(Object.keys(graph.archives).length, 1);
    const offline = await h.bundles.resolve(uri, undefined, false, { offline: true });
    assert.equal(Object.keys(offline.archives).length, 1);
    await assert.rejects(h.bundles.resolve(uri, undefined, true), { code: 'ZIP_PREVIEW' });
    h.bundles.enableImports(uri);
    if (maxEntries === 2) await assert.rejects(h.bundles.resolve(uri, undefined, true), /entry count/);
    else assert.equal(Object.keys((await h.bundles.resolve(uri, undefined, true)).sources).length, 2);
  }
  const broken = [files[0], { ...files[1], bytes: encode('invalid zip') }];
  const { link } = await (await rawCore()).encode(view, broken);
  assert.equal((await shares.open(link)).problem, null);
  await assert.rejects(shares.create(broken, view, BASE), /would not open/);
});

test('the QR webview shows the symbol and the escaped link', async () => {
  const shares = createShareService(api, wasm, moduleDeps);
  const g = (await golden).GOLDEN[1];
  const links = await shares.create(g.members, g.view, BASE);
  const qr = await shares.qr(links);
  assert.ok(qr.svg.startsWith('<svg') && qr.png.startsWith('data:image/png;base64,'));
  assert.equal(qr.url, 'HTTPS://LIVE.FLATPPL.ORG/#' + g.qr);
  const html = shareQrHtml(links.url + '"<x>', qr, 'n0nce');
  assert.ok(html.includes(qr.svg));
  assert.ok(html.includes('&#34;&#60;x&#62;') && !html.includes('"<x>'));
  assert.match(html, /script-src 'nonce-n0nce'/);
  assert.equal(await shares.qr({ ...links, qrUrl: null }), null);
});

/** The share commands over a stub VS Code with an in-memory workspace. */
function commandHarness(t: Context, { files = {}, target = null, baseUrl }: {
  files?: Record<string, string>; target?: string | null; baseUrl?: string;
} = {}) {
  noNetwork(t);
  const h = host();
  const { createShareCommands } = require('../src/shareCommands.js');
  type Document = { uri: Uri; languageId: string; getText(): string };
  type Position = { line: number; character: number };
  type Editor = { document: Document; selection?: { active: Position }; revealed?: number;
    revealRange?(range: { start: Position }): void };
  type Post = (message: { action: string }) => void;
  type Panel = { post?: Post; webview: { html: string; onDidReceiveMessage(listener: Post): void } };
  const shown: Editor[] = [], panels: Panel[] = [], saved: { path: string; bytes: Uint8Array }[] = [];
  const clipboard: string[] = [], opened: string[] = [], warnings: string[] = [];
  const fsFiles = new Map(Object.entries(files).map(([name, text]) => [`file:///models/${name}`, encode(text)]));
  const uri = h.uri;
  const vscode = {
    Uri: { from: uri, joinPath: (base: Uri, ...parts: string[]) => base.with({ path: path.posix.join(base.path, ...parts) }) },
    ProgressLocation: { Notification: 15 }, ViewColumn: { Beside: -2 }, TextEditorRevealType: { InCenter: 2 },
    Position: class { constructor(line: number, character: number) { Object.assign(this, { line, character }); } },
    Selection: class { constructor(anchor: Position, active: Position) { Object.assign(this, { anchor, active }); } },
    Range: class { constructor(start: Position, end: Position) { Object.assign(this, { start, end }); } },
    env: { clipboard: { async writeText(text: string) { clipboard.push(text); } } },
    workspace: {
      workspaceFolders: [{ uri: uri({ path: '/models' }) }],
      getConfiguration: () => ({ get: (key: string) => key === 'shareBaseUrl' ? baseUrl : undefined }),
      fs: { async writeFile(target: Uri, bytes: Uint8Array) { saved.push({ path: target.path, bytes }); } },
    },
    window: {
      activeTextEditor: undefined as Editor | undefined, input: undefined as string | undefined,
      async withProgress(_: unknown, task: () => Promise<unknown>) { return task(); },
      async showInputBox() { return vscode.window.input; },
      showInformationMessage() {}, showErrorMessage(message: string) { throw new Error(message); },
      async showWarningMessage(message: string) { warnings.push(message); return 'Copy Link'; },
      async showSaveDialog({ defaultUri }: { defaultUri: Uri }) { return defaultUri; },
      async showTextDocument(value: Uri) {
        const bytes = await h.bundles.provider.readFile(value);
        const editor: Editor = { document: { uri: value, languageId: 'flatppl', getText: () => Buffer.from(bytes).toString('utf8') },
          revealRange(range) { editor.revealed = range.start.line; } };
        shown.push(editor);
        vscode.window.activeTextEditor = editor;
        return editor;
      },
      createWebviewPanel() {
        const panel: Panel = { webview: { html: '', onDidReceiveMessage(listener) { panel.post = listener; } } };
        panels.push(panel);
        return panel;
      },
    },
  };
  // The bundle host reads the workspace through the same stub.
  h.bundles = createBundleHost({ ...vscode, EventEmitter: class { event() {} dispose() {} fire() {} },
    FileType: { File: 1, Directory: 2 }, FilePermission: { Readonly: 1 }, FileChangeType: { Changed: 1 },
    FileSystemError: { FileNotFound: (value: unknown) => new Error('FileNotFound ' + value) },
    workspace: { ...vscode.workspace, textDocuments: [], fs: { async readFile(value: Uri) {
      const bytes = fsFiles.get(`${value.scheme}://${value.path}`);
      if (!bytes) throw new Error('FileNotFound ' + value.path);
      return bytes;
    } } } }, api, { isUrl: (value: string) => /^https?:/.test(value), async fetchToCache() { throw new Error('no cache'); } },
  async (url: string) => { h.calls.approve.push(url); return false; });
  const lines = (document: Document, name: string) => Buffer.from(document.getText()).toString().split('\n')
    .findIndex(line => line.startsWith(name + ' '));
  const commands = createShareCommands(vscode, {
    bundleHost: h.bundles, bundleApi: api, shares: () => createShareService(api, wasm, moduleDeps),
    shownTarget: () => target, bindingLine: (document: Document, name: string) => { const i = lines(document, name); return i < 0 ? undefined : i; },
    opened: (primaryPath: string) => opened.push(primaryPath),
  });
  const edit = (name: string) => {
    const document = { uri: uri({ path: '/models/' + name }), languageId: 'flatppl',
      getText: () => Buffer.from(fsFiles.get('file:///models/' + name)!).toString('utf8') };
    vscode.window.activeTextEditor = { document };
  };
  return { vscode, commands, shown, clipboard, saved, panels, opened, warnings, edit, calls: h.calls };
}

test('Open Share Link asks before a large preview and cancellation leaves no mount', async (t) => {
  const c = commandHarness(t);
  const shares = createShareService(api, wasm, moduleDeps);
  const files = [
    { name: 'main.flatppl', kind: 'file', bytes: encode('x = 1\n') },
    { name: 'data.bin', kind: 'file', bytes: new Uint8Array(8 * 2 ** 20) },
  ];
  c.vscode.window.input = (await shares.create(files, { model: '', target: '' }, BASE)).url;
  await c.commands.openShareLink();
  assert.match(c.warnings[0], /expands to 8.1 MiB/);
  assert.deepEqual(c.opened, []);
  c.vscode.window.showWarningMessage = async () => 'Open';
  await c.commands.openShareLink();
  assert.equal(c.shown[0].document.getText(), 'x = 1\n');
  assert.equal(c.opened.length, 1);
});

test('Open Share Link mounts the bundle read-only and shows the route member at its binding', async (t) => {
  const { GOLDEN } = await golden;
  const c = commandHarness(t, { target: 'mu' });
  c.vscode.window.input = `${BASE}#/files/new/shared-model/modules/prior.flatppl?target=mu&share=${GOLDEN[2].link}`;
  await c.commands.openShareLink();
  const [editor] = c.shown;
  assert.equal(editor.document.uri.path, '/modules/prior.flatppl');
  assert.equal(editor.document.getText(), 'mu ~ Normal(0.0, 10.0)\n');
  assert.deepEqual([editor.selection?.active.line, editor.revealed, c.opened.length], [0, 0, 1]);
  assert.deepEqual(c.calls, { approve: [], cache: [], reads: [] });
  // Copying from the opened member, with the visualizer on the same binding, gives the same link back.
  await c.commands.copyShareLink();
  assert.equal(c.clipboard[0], `${BASE}#share=${GOLDEN[2].link}`);
});

test('Open Share Link shows the source of a bundle with a remote load_module and names the member', async (t) => {
  const c = commandHarness(t);
  c.vscode.window.input = BASE + '#share=' + (await (await rawCore()).encode({ model: '', target: '' }, remoteMembers())).link;
  await c.commands.openShareLink();
  assert.equal(c.shown[0].document.uri.path, '/main.flatppl');
  assert.deepEqual(c.warnings, [`FlatPPL: this shared model will not resolve. ${REMOTE_PROBLEM}`]);
  assert.deepEqual(c.calls, { approve: [], cache: [], reads: [] });
});

test('Open Share Link refuses gallery links before any network access', async (t) => {
  const c = commandHarness(t);
  c.vscode.window.input = `${BASE}#/files/examples/eight-schools.flatppl?target=theta`;
  await assert.rejects(c.commands.openShareLink(), (error: Error) => error.message === NOT_A_SHARE);
  assert.deepEqual([c.shown.length, c.opened.length], [0, 0]);
});

test('Copy Share Link packs a workspace model with the shown binding and the configured base', async (t) => {
  const c = commandHarness(t, { target: 'y', baseUrl: 'https://playground.example/sub/',
    files: { 'main.flatppl': 'h = load_module("helper.flatppl")\ny = h.n + 1\n', 'helper.flatppl': 'n = 3\n' } });
  c.edit('main.flatppl');
  await c.commands.copyShareLink();
  assert.match(c.clipboard[0], /^https:\/\/playground\.example\/sub\/#share=A[A-Za-z0-9_-]+$/);
  const opened = await createShareService(api, wasm, moduleDeps).open(c.clipboard[0]);
  assert.deepEqual([opened.model, opened.target], [null, 'y']);
  const listed = await listing(opened.archive);
  assert.deepEqual(Object.keys(listed).sort(), ['main.flatppl', 'modules/helper.flatppl']);
});

test('Copy Share Link allows a single data file to use the bundle budget', async (t) => {
  const c = commandHarness(t, { files: { 'main.flatppl': 'd = load_data("big.json", reals)\n',
    'big.json': ' '.repeat(2 * 2 ** 20) + '0' } });
  c.edit('main.flatppl');
  await c.commands.copyShareLink();
  const shares = createShareService(api, wasm, moduleDeps);
  const opened = await shares.open(c.clipboard[0]);
  assert.equal(opened.problem, null);
  const files = await shares.members(opened.archive);
  assert.equal(files.find((m: { name: string }) => m.name.endsWith('big.json'))?.bytes.length, 2 * 2 ** 20 + 1);
});

test('Show Share QR Code renders the symbol and saves SVG and PNG', async (t) => {
  const c = commandHarness(t, { files: { 'main.flatppl': 'mu ~ Normal(0.0, 1.0)\n' } });
  c.edit('main.flatppl');
  await c.commands.showShareQr();
  const [panel] = c.panels;
  assert.match(panel.webview.html, /<svg[^>]*viewBox/);
  assert.ok(panel.post);
  for (const action of ['svg', 'png', 'copy']) panel.post({ action });
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(c.saved.map(s => s.path), ['/models/flatppl-model-qr.svg', '/models/flatppl-model-qr.png']);
  assert.ok(Buffer.from(c.saved[0].bytes).toString().startsWith('<svg'));
  assert.deepEqual(Array.from(c.saved[1].bytes.subarray(0, 4)), [0x89, 0x50, 0x4e, 0x47]);
  assert.equal(c.clipboard[0], `${BASE}#share=${(await golden).GOLDEN[0].link}`);
});
