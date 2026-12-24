// Drive the packaged custom editors through the messages sent by the webview.
const test: typeof import('node:test') = require('node:test');
const assert: typeof import('node:assert/strict') = require('node:assert/strict');
const fs: typeof import('node:fs') = require('node:fs');
const path: typeof import('node:path') = require('node:path');
const vm: typeof import('node:vm') = require('node:vm');
const { createNotebook, readNotebook, writeNotebook } = require('@flatppl/notebook');
const root = path.join(__dirname, '..');
const host = path.join(root, 'lib/notebook-host.cjs');
const skip = !fs.existsSync(path.join(root, 'lib/flatppl_wasm_api.js')) && 'requires the WASM build';

function uri(file: string) {
  return {
    path: file, fsPath: file,
    with(next: { path: string }) { return uri(next.path); },
    toString() { return 'vscode-remote://ssh-remote+host' + file; },
  };
}
type Uri = ReturnType<typeof uri>;

function editor(t: import('node:test').TestContext, archive = false) {
  const notebook = { uri: uri('/study/fit.flatnb'), version: 3,
    getText: () => writeNotebook(createNotebook()), positionAt: (i: number) => i };
  const model = { uri: uri('/study/fit.flatppl'), version: 7, isDirty: true, eol: 2,
    getText: () => 'a = 1\r\nb = 2\r\n', positionAt: (i: number) => i };
  const commands: Record<string, Function> = {}, providers: Record<string, any> = {};
  const opened: string[] = [], replies: any[] = [], edits: any[] = [];
  const listen = () => ({ dispose() {} });
  const workspace = {
    isTrusted: true,
    openTextDocument(file: Uri) { opened.push(file.toString()); return model; },
    applyEdit(edit: unknown) { edits.push(edit); return true; },
    fs: { readFile: () => Buffer.from([80, 75, 0, 255]) },
    onDidChangeTextDocument: listen, onDidGrantWorkspaceTrust: listen,
    createFileSystemWatcher: () => ({ ...listen(), onDidCreate: listen, onDidChange: listen, onDidDelete: listen }),
  };
  const vscode = {
    workspace, ViewColumn: { Beside: -2, Active: -1 }, EndOfLine: { CRLF: 2 },
    Uri: { joinPath: (base: Uri, ...parts: string[]) => base.with({ path: path.posix.join(base.path, ...parts) }) },
    commands: {
      registerCommand(name: string, fn: Function) { commands[name] = fn; },
      executeCommand(name: string, file: Uri, type: string) { opened.push(name, file.toString(), type); },
    },
    window: { registerCustomEditorProvider(name: string, provider: unknown) { providers[name] = provider; } },
    Range: class {
      start: number; end: number;
      constructor(start: number, end: number) { this.start = start; this.end = end; }
    },
    WorkspaceEdit: class {
      changes: any[] = [];
      get size() { return this.changes.length; }
      createFile(file: Uri, options: object) { this.changes.push({ file, ...options }); }
      replace(file: Uri, range: object, text: string) { this.changes.push({ file, range, text }); }
    },
  };
  const mod: { exports: Record<string, Function> } = { exports: {} };
  vm.compileFunction(fs.readFileSync(host, 'utf8'), ['module', 'require'], { filename: host })(
    mod, (name: string) => name === 'vscode' ? vscode : require(name));
  mod.exports.registerNotebooks({ extensionUri: uri(root), subscriptions: [] }, {
    resolve: (file: Uri, source: string) => ({ primaryPath: file.path, sources: { [file.path]: source }, files: {} }),
  });
  let receive!: (request: object) => Promise<void>;
  const panel = {
    onDidDispose(fn: () => void) { t.after(fn); },
    webview: {
      asWebviewUri: (file: Uri) => file,
      onDidReceiveMessage(fn: typeof receive) { receive = fn; return listen(); },
      postMessage(reply: object) { replies.push(reply); },
    },
  };
  if (archive) {
    const provider = providers['flatppl.notebookArchive'];
    provider.resolveCustomEditor(provider.openCustomDocument(uri('/study/fit.flatnb.zip')), panel);
  } else providers['flatppl.notebook'].resolveCustomTextEditor(notebook, panel);
  async function send(request: object) {
    await receive(request);
    return replies.shift();
  }
  return { send, model, notebook, workspace, opened, edits, commands };
}

test('Open as Notebook creates a sibling on the same SSH host without overwriting an existing notebook', async t => {
  const h = editor(t);
  await h.commands['flatppl.openNotebook'](h.model.uri);
  const [creation] = h.edits[0].changes;
  assert.equal(creation.file.toString(), h.notebook.uri.toString());
  assert.equal(creation.ignoreIfExists, true);
  assert.deepEqual(readNotebook(creation.contents.toString()), createNotebook());
  assert.deepEqual(h.opened, ['vscode.openWith', h.notebook.uri.toString(), 'flatppl.notebook']);
});

test('the editor reads unsaved source and sends a minimal CRLF edit to the linked model only', { skip }, async t => {
  const h = editor(t);
  const open = await h.send({ type: 'ready' });
  assert.deepEqual(h.opened, [h.model.uri.toString()]);
  assert.equal(open.source, 'a = 1\nb = 2\n');
  assert.equal(open.graph.sources[h.model.uri.path], open.source);
  const reply = await h.send({ type: 'edit', id: 1, version: open.version, modelVersion: open.modelVersion, source: 'a = 3\nb = 4\n' });
  assert.deepEqual(reply.result, { version: h.notebook.version, modelVersion: h.model.version });
  const [change] = h.edits[0].changes;
  assert.equal(h.edits[0].size, 1);
  assert.equal(change.file, h.model.uri);
  assert.deepEqual([change.range.start, change.range.end, change.text], [4, 12, '3\r\nb = 4']);
});

test('an embedded model and a Typst edit stay in the notebook without opening a sibling', { skip }, async t => {
  const h = editor(t);
  const doc = { ...createNotebook(), source: null, cells: {
    code: { kind: 'code', base: true, lines: ['x = 2'] },
    note: { kind: 'typst', lines: ['= Results'] },
  }, layout: ['note'] };
  h.notebook.getText = () => writeNotebook(doc);
  const open = await h.send({ type: 'ready' });
  assert.equal(open.source, 'x = 2');
  assert.deepEqual(h.opened, []);
  const json = open.json.replace('= Results', '= Fit');
  const reply = await h.send({ type: 'edit', id: 1, version: open.version, json });
  assert.equal(reply.error, undefined);
  const [change] = h.edits[0].changes;
  assert.equal(change.file, h.notebook.uri);
  assert.equal(open.json.slice(0, change.range.start) + change.text + open.json.slice(change.range.end), json);
});

test('the editor refuses changed source links and stale writes to either document', { skip }, async t => {
  const h = editor(t);
  const { version, modelVersion } = await h.send({ type: 'ready' });
  const edit = { type: 'edit', id: 1, version, modelVersion, source: 'a = 3' };
  const json = writeNotebook({ ...createNotebook(), source: 'other.flatppl' });
  assert.match((await h.send({ ...edit, json })).error, /source link/);
  assert.match((await h.send({ ...edit, version: version - 1 })).error, /changed in another editor/);
  assert.match((await h.send({ ...edit, modelVersion: modelVersion - 1 })).error, /changed in another editor/);
  assert.equal(h.edits.length, 0);
});

test('restricted mode blocks linked reads, dependency resolution and notebook jobs', { skip }, async t => {
  const h = editor(t);
  h.workspace.isTrusted = false;
  assert.match((await h.send({ type: 'ready' })).message, /Trust this workspace/);
  for (const type of ['resolve', 'run']) assert.match((await h.send({ type, id: 1 })).error, /Trust this workspace/);
  assert.deepEqual(h.opened, []);
});

test('an archive opens as binary bytes and cannot be edited in place', { skip }, async t => {
  const h = editor(t, true);
  const open = await h.send({ type: 'ready' });
  assert.equal(open.name, 'fit.flatnb.zip');
  assert.deepEqual(open.bytes, Uint8Array.of(80, 75, 0, 255));
  assert.match((await h.send({ type: 'edit', id: 1, source: 'x = 2' })).error, /Save with results/);
  assert.equal(h.edits.length, 0);
});
