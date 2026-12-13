/// <reference lib="es2024.promise" />
const test: typeof import('node:test') = require('node:test');
const assert: typeof import('node:assert/strict') = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { stripTypeScriptTypes } = require('node:module');
const path: typeof import('node:path') = require('node:path');
const vm: typeof import('node:vm') = require('node:vm');
const engine = require('../../engine/index.ts');
const remote = require('../src/remoteModule.ts');

/** Use the real panel, HTML bootstrap, and dependency walk with inert host IO. */
function panelHost() {
  type Message = {
    source: string;
    bundleSources: Record<string, string>;
    bundleFiles: Record<string, Uint8Array>;
    bundleResolutions: import('../../engine/bundle-types').BundleResolutions;
  };
  type Receive = (message: { type: string }) => void;
  let dispose!: () => void, receive!: Receive;
  const pending = Promise.withResolvers<Uint8Array>();
  const started = Promise.withResolvers<void>();
  const messages: Message[] = [];
  const vscode = {
    Uri: { joinPath: (_base: unknown, ...parts: string[]) => ({ fsPath: path.join(...parts), toString: () => parts.join('/') }) },
    workspace: { fs: { readFile() { started.resolve(); return pending.promise; } } },
  };
  const module: { exports: import('node:vm').Context } = { exports: {} };
  const file = path.join(__dirname, '../src/visualPanel.ts');
  vm.runInNewContext(stripTypeScriptTypes(readFileSync(file, 'utf8')), {
    module, Buffer, setTimeout, clearTimeout,
    require(name: string) {
      if (name === 'vscode') return vscode;
      if (name === 'fs') return { existsSync: () => false };
      if (name === '../lib/engine.min.js') return engine;
      if (name === '../lib/url-cache.cjs') return { isUrl: () => false };
      if (name === './remoteModule') return remote;
      throw new Error('Unexpected import: ' + name);
    },
  }, { filename: file });
  const panel = new module.exports.FlatPPLPanel({
    webview: {
      cspSource: 'https://webview.invalid', asWebviewUri: (uri: unknown) => uri,
      onDidReceiveMessage(fn: Receive) { receive = fn; }, postMessage(msg: Message) { messages.push(msg); },
    },
    onDidDispose(fn: () => void) { dispose = fn; },
  // A frozen context mirrors VS Code's non-extensible ExtensionContext.
  }, Object.freeze({ extensionUri: {} }), {
    resolve(uri: { path: string }, source: string) {
      return engine.resolveBundleBytes(uri.path, Buffer.from(source), () => vscode.workspace.fs.readFile(), { strict: false });
    },
  });
  receive({ type: 'webviewReady' });
  return { panel, messages, pending, started, dispose: () => dispose() };
}

for (const [next, fails] of [['embedded', false], ['embedded', true], ['disposed', false]]) {
  test('a pending dependency ' + (fails ? 'failure' : 'success') + ' cannot post after ' + next, async () => {
    const h = panelHost();
    h.panel.updateSource('old = load_module("dep.flatppl")', 'old', {
      scheme: 'file', path: '/old.flatppl', with: (opts: unknown) => opts,
    }, false);
    await h.started.promise;
    if (next === 'embedded') h.panel.updateSource('fresh = 2', 'fresh', null, false, { readOnly: true });
    else h.dispose();
    if (fails) h.pending.reject(new Error('dependency unavailable'));
    else h.pending.resolve(Buffer.from('x = 1'));
    await new Promise(setImmediate);
    assert.deepEqual(h.messages.map((msg) => msg.source), next === 'embedded' ? ['fresh = 2'] : []);
  });
}

test('a data-only model reaches the webview with its dependency', async () => {
  const h = panelHost();
  h.panel.updateSource('d = load_data("data.json", reals)\nx = d + 1', 'x', {
    scheme: 'file', path: '/model.flatppl', with: (opts: unknown) => opts,
  }, false);
  await h.started.promise;
  h.pending.resolve(Buffer.from('7'));
  await new Promise(setImmediate);
  assert.equal(h.messages[0].bundleSources['/data.json'], undefined);
  assert.deepEqual(Array.from(h.messages[0].bundleFiles['/data.json']), [55]);
  assert.equal(h.messages[0].bundleResolutions['/model.flatppl'].data['data.json'], '/data.json');
});

test('extension.ts writes no properties onto the ExtensionContext', () => {
  const src = readFileSync(path.join(__dirname, '../extension.ts'), 'utf8');
  assert.doesNotMatch(src, /\bcontext\.(?!subscriptions\b)\w+\s*=[^=]/);
});
