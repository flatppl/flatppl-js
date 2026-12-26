import * as vscode from 'vscode';
import { randomBytes } from 'node:crypto';
import { Worker } from 'node:worker_threads';
import { basename } from 'node:path';
import { existsSync } from 'node:fs';

const { createNotebook, readNotebook, writeNotebook, linkedSource, baseSource } = require('@flatppl/notebook');
const { window, workspace, Uri } = vscode;
const notebookType = 'flatppl.notebook';
const archiveType = 'flatppl.notebookArchive';
const archive = (uri: vscode.Uri) => /\.flatnb\.zip$/i.test(uri.path);
const message = (error: unknown) => error instanceof Error ? error.message : String(error);

async function openNotebook(uri?: vscode.Uri) {
  if (!uri) {
    [uri] = await window.showOpenDialog({ canSelectMany: false, filters: { 'FlatPPL': ['flatnb', 'flatppl', 'flatnb.zip'] } }) ?? [];
    if (!uri) return;
  }
  const model = /\.flatppl$/i.test(uri.path);
  if (model) {
    uri = uri.with({ path: uri.path.replace(/\.flatppl$/i, '.flatnb') });
    const creation = new vscode.WorkspaceEdit();
    creation.createFile(uri, { ignoreIfExists: true, contents: Buffer.from(writeNotebook(createNotebook())) });
    if (!await workspace.applyEdit(creation)) throw Error('Could not create the linked notebook.');
  }
  await vscode.commands.executeCommand('vscode.openWith', uri, archive(uri) ? archiveType : notebookType,
    { preview: false, viewColumn: model ? vscode.ViewColumn.Beside : vscode.ViewColumn.Active });
}

export function registerNotebooks(context: vscode.ExtensionContext, bundles: any) {
  const options = { webviewOptions: { retainContextWhenHidden: true } };
  context.subscriptions.push(
    vscode.commands.registerCommand('flatppl.openNotebook', (uri?: vscode.Uri) =>
      openNotebook(uri || (window.activeTextEditor?.document.languageId === 'flatppl' ? window.activeTextEditor.document.uri : undefined)).catch(error => window.showErrorMessage(message(error)))),
    window.registerCustomEditorProvider(notebookType, {
      resolveCustomTextEditor(document: vscode.TextDocument, panel: vscode.WebviewPanel) {
        connect(context, bundles, panel, document.uri, document);
      },
    }, options),
    window.registerCustomEditorProvider(archiveType, {
      openCustomDocument(uri: vscode.Uri) { return { uri, dispose() {} }; },
      resolveCustomEditor(document: vscode.CustomDocument, panel: vscode.WebviewPanel) {
        connect(context, bundles, panel, document.uri);
      },
    }, options)
  );
}

function html(web: vscode.Webview, root: vscode.Uri) {
  const resource = (file: string) => web.asWebviewUri(Uri.joinPath(root, file)).toString();
  const nonce = randomBytes(18).toString('base64');
  const src = web.cspSource;
  const scripts = ['engine.min.js', 'notebook.js'];
  if (existsSync(Uri.joinPath(root, 'textmate-highlight.js').fsPath)) scripts.splice(1, 0, 'textmate-highlight.js');
  return `<!DOCTYPE html>
<html><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'nonce-${nonce}' ${src} 'wasm-unsafe-eval'; worker-src blob:; style-src ${src} 'unsafe-inline'; font-src ${src}; connect-src ${src}; img-src data: blob: ${src}; frame-src blob:">
<link rel="stylesheet" href="${resource("temml.css")}">
<link rel="stylesheet" href="${resource("notebook.css")}">
</head><body>
<div id="status" role="status">Opening notebook…</div>
<main id="source-pane" hidden><div class="pane-body"><div id="source-editor"></div></div></main>
${scripts.map(name => `<script nonce="${nonce}" src="${resource(name)}"${name === "notebook.js" ? ' type="module"' : ''}></script>`).join("\n")}
</body></html>`;
}

// A workspace extension runs here on the SSH host too. Only the requested
// run crosses the webview boundary. No notebook can supply a command or path.
function connect(context: vscode.ExtensionContext, bundles: any, panel: vscode.WebviewPanel,
    uri: vscode.Uri, book?: vscode.TextDocument) {
  const root = Uri.joinPath(context.extensionUri, 'lib');
  const web = panel.webview;
  const disposables: vscode.Disposable[] = [];
  const jobs = new Map<number, Worker>();
  let model: vscode.TextDocument | undefined;
  let dependencies = new Set<string>();
  let generation = 0;
  let timer: ReturnType<typeof setTimeout>;
  const pending = new Map<vscode.TextDocument, string>();
  const send = (payload: object) => web.postMessage(payload);
  const text = (doc: vscode.TextDocument) => doc.getText().replace(/\r\n/g, '\n');

  async function resolve(source: string) {
    const file = model?.uri ?? uri.with({ path: uri.path.replace(/\.flatnb$/i, '.flatppl') });
    if (!workspace.isTrusted) throw Error('Trust this workspace before loading model dependencies.');
    const graph = await bundles.resolve(file, source);
    const files: Record<string, Uint8Array> = {};
    for (const id of Object.keys(graph.files)) {
      dependencies.add(id);
      // A Buffer's toJSON hides it from VS Code's binary transport.
      files[id] = new Uint8Array(graph.files[id]);
    }
    return { sources: graph.sources, files, primaryPath: graph.primaryPath, resolutions: graph.resolutions };
  }

  async function refresh(reload: boolean) {
    const seq = ++generation;
    if (!existsSync(Uri.joinPath(root, 'flatppl_wasm_api.js').fsPath))
      throw Error('This build lacks the FlatPPL math renderer. Install a build with WASM support.');
    if (!book) return send({ type: 'archive', bytes: new Uint8Array(await workspace.fs.readFile(uri)), name: basename(uri.path) });
    const json = text(book);
    const doc = readNotebook(json);
    const link = linkedSource(doc, basename(uri.path));
    if (link && !workspace.isTrusted) throw Error('Trust this workspace before opening a linked model.');
    const linked = link ? await workspace.openTextDocument(Uri.joinPath(uri, '..', link)) : undefined;
    if (seq !== generation) return;
    model = linked;
    const source = baseSource(doc, linked && text(linked));
    dependencies = new Set();
    const graph = workspace.isTrusted ? await resolve(source) : { primaryPath: 'main.flatppl' };
    if (seq !== generation) return;
    await send({ type: reload ? 'open' : 'source', json, source, graph, version: book.version, modelVersion: linked?.version });
  }
  const report = (error: unknown) => send({ type: 'problem', message: message(error) });
  let reloadBook = false;
  function schedule(reload: boolean) {
    reloadBook ||= reload;
    ++generation;
    clearTimeout(timer);
    timer = setTimeout(() => {
      const full = reloadBook;
      reloadBook = false;
      void refresh(full).catch(report);
    }, 80);
  }
  if (book) {
    disposables.push(workspace.onDidChangeTextDocument(event => {
      const doc = event.document;
      if (!event.contentChanges.length || (pending.has(doc) && pending.get(doc) === text(doc))) return;
      if (doc === book) schedule(true);
      else if (doc === model || dependencies.has(doc.uri.path)) schedule(false);
    }), workspace.onDidGrantWorkspaceTrust(() => schedule(true)));
    const watcher = workspace.createFileSystemWatcher('**/*');
    const changed = (file: vscode.Uri) => {
      if (file.toString() !== model?.uri.toString() && file.toString() !== uri.toString() && dependencies.has(file.path))
        schedule(false);
    };
    disposables.push(watcher, watcher.onDidChange(changed), watcher.onDidCreate(changed), watcher.onDidDelete(changed));
  }

  async function edit(request: any) {
    if (!book) throw Error('Use Save with results to save a copy of this archive.');
    if (book.version !== request.version || model?.version !== request.modelVersion) {
      schedule(true);
      throw Error('The model or notebook changed in another editor. Reloading the latest text.');
    }
    const change = new vscode.WorkspaceEdit();
    function replace(doc: vscode.TextDocument, value: string) {
      const before = doc.getText();
      if (doc.eol === vscode.EndOfLine.CRLF) value = value.replace(/\r?\n/g, '\r\n');
      if (value === before) return;
      let start = 0, end = 0;
      while (before[start] === value[start]) start++;
      while (end < Math.min(before.length, value.length) - start && before[before.length - 1 - end] === value[value.length - 1 - end]) end++;
      pending.set(doc, value.replace(/\r\n/g, '\n'));
      change.replace(doc.uri, new vscode.Range(doc.positionAt(start), doc.positionAt(before.length - end)),
        value.slice(start, value.length - end));
    }
    if (request.json !== undefined) {
      const next = readNotebook(request.json);
      if (next.source !== readNotebook(text(book)).source) throw Error('The source link cannot change during an edit.');
      replace(book, request.json);
    }
    if (model && request.source !== undefined) replace(model, request.source);
    try {
      if (change.size && !await workspace.applyEdit(change)) throw Error('The notebook edit could not be applied.');
      return { version: book.version, modelVersion: model?.version };
    } finally { pending.clear(); }
  }

  function run(request: any) {
    if (!workspace.isTrusted) throw Error('Trust this workspace before running a notebook.');
    return new Promise((resolve, reject) => {
      const worker = new Worker(Uri.joinPath(root, 'notebook-run.cjs').fsPath, {
        workerData: { ...request.job, file: uri.fsPath },
      });
      jobs.set(request.id, worker);
      const cancel = new vscode.CancellationTokenSource();
      worker.on('message', async reply => {
        if (reply.error) return reject(Error(reply.error));
        if (!reply.labels) return resolve(reply.result);
        try {
          const choice = await window.showQuickPick([
            { label: 'Load entire run', index: -1 },
            ...reply.labels.map((label: string, index: number) => ({ label, index, description: 'Preview trace' })),
          ], { placeHolder: 'Load the run or preview one cached trace' }, cancel.token);
          if (choice) worker.postMessage(choice.index);
          else {
            resolve(undefined);
            void worker.terminate();
          }
        } catch (error) {
          reject(error);
          void worker.terminate();
        }
      });
      worker.once('error', reject);
      worker.once('exit', () => {
        cancel.cancel();
        cancel.dispose();
        jobs.delete(request.id);
        reject(Error('Notebook job stopped.'));
      });
    });
  }

  async function dispatch(req: any) {
    switch (req.type) {
      case 'ready': await refresh(true); break;
      case 'edit': return edit(req);
      case 'resolve': return resolve(req.source);
      case 'save':
        if (model?.isDirty && !await model.save()) throw Error('Could not save the linked model.');
        if (book?.isDirty && !await book.save()) throw Error('Could not save the notebook.');
        break;
      case 'showSource':
        if (model) {
          const visible = window.visibleTextEditors.find(editor => editor.document === model);
          await window.showTextDocument(model, { viewColumn: visible?.viewColumn ?? vscode.ViewColumn.Beside, preview: false });
        }
        break;
      case 'openNotebook': await openNotebook(); break;
      case 'attach': {
        const [file] = await window.showOpenDialog({ canSelectMany: false, filters: { 'FlatPPL run': ['flatpplrun', 'zip'] } }) ?? [];
        if (file) return { name: basename(file.path), bytes: new Uint8Array(await workspace.fs.readFile(file)) };
        break;
      }
      case 'export': {
        const path = await window.showSaveDialog({ defaultUri: Uri.joinPath(uri, '..', basename(req.name)) });
        if (path) await workspace.fs.writeFile(path, new Uint8Array(req.bytes));
        break;
      }
      case 'run': return run(req);
      case 'stop': await jobs.get(req.jobId)?.terminate(); break;
    }
  }
  disposables.push(web.onDidReceiveMessage(async req => {
    try {
      const result = await dispatch(req);
      if (req.id) await send({ type: 'reply', id: req.id, result });
    } catch (error) {
      if (req.id) await send({ type: 'reply', id: req.id, error: message(error) });
      else await report(error);
    }
  }));
  panel.onDidDispose(() => {
    ++generation;
    clearTimeout(timer);
    for (const worker of jobs.values()) void worker.terminate();
    for (const entry of disposables) entry.dispose();
  });
  web.options = { enableScripts: true, localResourceRoots: [root] };
  web.html = html(web, root);
}
