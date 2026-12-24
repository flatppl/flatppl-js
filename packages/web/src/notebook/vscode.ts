// Entry point for the VS Code custom editor. Keep the notebook UI and its
// execution semantics shared. VS Code owns files, undo and workspace jobs.
import '../codemirror-bundle-entry.js';
import '../editor.js';
import { readNotebook, writeNotebook, type Notebook } from '@flatppl/notebook';
import { renderDoc, renderMath } from '../../../viewer/src/markdown.js';
import { mountNotebook } from './notebook.js';
import { attachDraws, readAttachment, unpackNotebook } from './files.js';
import { previewTrace } from './results.js';
import { paper } from './notebook-paper.js';
import { latexArchive } from './notebook-latex.js';
import type { NotebookModel } from './notation.js';
import type { BundleContext } from '../../../viewer/src/bundle-context.js';

declare function acquireVsCodeApi(): { postMessage(request: any): void };
declare const NUMERICS: string, REVISION: string;
const vscode = acquireVsCodeApi();
const url = (file: string) => new URL(file, import.meta.url).href;
const status = document.getElementById('status')!;
const pane = document.getElementById('source-pane')!;
const pending = new Map<number, { resolve(value: any): void; reject(error: Error): void }>();
let sequence = 0;
function ask(type: string, data = {}, job?: any) {
  const id = ++sequence;
  if (job) job.abort = () => vscode.postMessage({ type: 'stop', jobId: id });
  return new Promise<any>((resolve, reject) => {
    pending.set(id, { resolve, reject });
    vscode.postMessage({ type, id, ...data });
  });
}
function problem(error: any) {
  status.textContent = error.message || String(error);
  status.hidden = false;
}
const loadAnalysis = () => import('../analysis.js');
let wasm: Promise<any>;
(window as any).FlatPPLTextmate?.init({
  grammarUrl: url('flatppl.tmLanguage.json'), wasmUrl: url('onig.wasm'),
});
function loadWasmApi() {
  return wasm ??= import(url('flatppl_wasm_api.js')).then(async api => {
    await api.default({ module_or_path: url('flatppl_wasm_api_bg.wasm') });
    return api;
  });
}
const compilePdf = async (source: string) =>
  new Uint8Array(await ask('run', { job: { operation: 'pdf', source } }));
const download = (bytes: Uint8Array, name: string) => ask('export', { bytes, name });
async function saveExport(snapshot: any, command: string) {
  const name = snapshot.file.replace(/\.flatppl$/i, '');
  if (command === 'tex-zip') return download(await latexArchive(snapshot, compilePdf), name + '-latex.zip');
  const template = await fetch(url('notebook-paper.typ'));
  if (!template.ok) throw Error('The Typst template is unavailable.');
  const source = paper(snapshot, await template.text());
  if (command === 'typ') return download(new TextEncoder().encode(source), name + '.typ');
  await download(await compilePdf(source), name + '.pdf');
}

async function sampleNotebook(model: NotebookModel, target: string, settings: any, job: any, cached: boolean) {
  const task = { id: notebook.runName(target), operation: cached ? 'cache' : 'sample', target,
    source: model.executable, opts: model.processOpts, settings };
  const bytes = await ask('run', { job: task }, job);
  if (!bytes) return;
  if (bytes.trace) return previewTrace(model, target, bytes.trace);
  const run = await readAttachment(new Uint8Array(bytes), 'workspace.flatpplrun', await loadAnalysis(), await loadWasmApi());
  return attachDraws(run, model.stamp(target), model.values.bindings.get(target)?.inferredType?.domain).measure;
}

window.FlatPPLViewer = { renderDoc, renderMath };
window.__FLATPPL_CONFIG__ = {
  allowEdit: true, commit: REVISION, numerics: NUMERICS, sampleNotebook,
  // VS Code webviews block the browser's built-in PDF viewer.
  renderTypst: (source: string) => ask('run', { job: { operation: 'preview', source } }),
  workerModuleImports: false, wasmApiUrl: url('flatppl_wasm_api.js'),
};
let editor: any, notebook: ReturnType<typeof mountNotebook>;
let context: BundleContext;
let version: number, modelVersion: number | undefined, baseId: string | undefined;
let lastJson: string, lastSource: string, archive: Map<string, Uint8Array> | undefined;
let opening = true, scheduled = false;
let sending: Promise<void> | undefined;
function changed() {
  if (opening || archive || scheduled) return;
  scheduled = true;
  queueMicrotask(() => { scheduled = false; void flush().catch(problem); });
}
function snapshot() {
  const doc = notebook.document();
  if (doc.source === null) {
    let name = baseId ?? 'model';
    while (Object.hasOwn(doc.cells, name)) name = '_' + name;
    doc.cells[name] = { kind: 'code', base: true, lines: editor.getSource().split('\n') };
  }
  return writeNotebook(doc);
}
// Keep only one versioned workspace edit in flight. A later keystroke uses
// the acknowledged document versions, never a guess about host ordering.
async function flush(): Promise<void> {
  if (opening || archive) return;
  if (sending) return sending.then(flush);
  const source = editor.getSource(), json = snapshot();
  const editSource = modelVersion !== undefined && lastSource !== source;
  if (!editSource && json === lastJson) return;
  const before = version;
  sending = ask('edit', { version, modelVersion,
    source: editSource ? source : undefined, json: json !== lastJson ? json : undefined,
  }).then(reply => {
    if (version !== before) return;
    version = reply.version;
    modelVersion = reply.modelVersion;
    lastJson = json;
    lastSource = source;
  }).finally(() => { sending = undefined; });
  return sending;
}
function save() {
  if (archive) return document.querySelector<HTMLButtonElement>('[data-cmd=file]')?.click();
  void flush().then(() => ask('save')).catch(problem);
}

async function resolveCells(source: string) {
  if (!archive) return ask('resolve', { source });
  return window.FlatPPLEngine.resolveBundleBytes('main.flatppl', new TextEncoder().encode(source),
    (name: string) => archive!.get(name), { strict: false });
}
const host = {
  get editor() { return editor; },
  get path() { return context.path!; },
  get context() { return context; },
  get showSource() { return modelVersion == null ? undefined : () => vscode.postMessage({ type: 'showSource' }); },
  editing: true, setEditMode() {}, loadWasmApi, loadAnalysis, save, changed, saveExport, download, resolveCells,
  draftSnapshot: () => ({ [context.path!]: editor.getSource() }),
  pickNotebook: () => vscode.postMessage({ type: 'openNotebook' }),
  async pickRun() {
    const file = await ask('attach');
    if (file) return new File([new Uint8Array(file.bytes)], file.name);
  },
  navigate() {},
};

async function receive(msg: any) {
  if (msg.type === 'reply') {
    const waiter = pending.get(msg.id);
    pending.delete(msg.id);
    if (msg.error) waiter?.reject(Error(msg.error));
    else waiter?.resolve(msg.result);
    return;
  }
  if (msg.type === 'problem') return problem(msg.message);
  if (!['open', 'source', 'archive'].includes(msg.type)) return;
  opening = true;
  let { graph, source } = msg;
  let doc: Notebook, results;
  if (msg.type === 'archive') {
    const file = new File([new Uint8Array(msg.bytes)], msg.name);
    const book = await unpackNotebook(file, await loadAnalysis());
    // Resolve loads from the snapshot only. Never fall back to workspace files.
    archive = new Map();
    const files = await window.FlatPPLEngine.readArchive(book.model, { id: 'book.zip' });
    try {
      for (const name of Object.keys(files.entries))
        if (!files.entries[name].directory) archive.set(name, await files.read(name));
    } finally { await files.close(); }
    source = new TextDecoder().decode(archive.get('main.flatppl'));
    graph = await resolveCells(source);
    doc = book.doc;
    results = book.results;
  } else {
    doc = readNotebook(msg.json);
    version = msg.version;
    modelVersion = msg.modelVersion;
  }
  context = { path: graph.primaryPath, bundleSources: graph.sources,
    bundleFiles: graph.files, bundleResolutions: graph.resolutions };
  if (!editor) {
    const worker = await fetch(url('sampler-worker.min.js'));
    if (!worker.ok) throw Error('Could not load the FlatPPL worker.');
    window.__FLATPPL_CONFIG__!.samplerWorkerUrl = URL.createObjectURL(await worker.blob());
    editor = window.FlatPPLWebEditor.mountEditor(document.getElementById('source-editor'), {
      initialSource: source, initialReadOnly: false, onChange() { changed(); notebook?.sourceChanged(); }, onSave: save,
    });
    notebook = mountNotebook(host);
  } else if (editor.getSource() !== source) editor.setSource(source);
  if (msg.type === 'source' && lastJson) notebook.replaceSource();
  else {
    baseId = Object.keys(doc.cells).find(id => {
      const cell = doc.cells[id];
      return cell.kind === 'code' && cell.base;
    });
    await notebook.loadDocument(doc, results);
  }
  lastSource = editor.getSource();
  lastJson = snapshot();
  opening = false;
  status.hidden = !archive;
  if (archive) status.textContent = 'Archive copy · Choose File → Save with results to keep changes.';
  pane.hidden = false;
}

window.addEventListener('message', event => { void receive(event.data).catch(problem); });
vscode.postMessage({ type: 'ready' });
