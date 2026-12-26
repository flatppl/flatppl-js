'use strict';
const vscode = require('vscode');
// The extension host loads the engine module via Node `require` for IDE
// features (diagnostics, hover, definition, rename). The visualizer panel
// runs its own copy of the same engine bundled into a browser-loadable
// IIFE (`lib/engine.min.js`); the host posts source text to the webview
// and the webview parses, builds bindings, and computes sub-DAGs locally.
// computeSubDAG is therefore no longer used here — kept the import out
// to make the change explicit if anyone ever adds it back.
//
// Load the engine from the vendored bundle (build-vendor.mts produces it
// from packages/engine/index.js). The installed VSIX ships `lib/` but
// NOT `node_modules/` — `.vscodeignore` excludes hoisted workspace deps
// — so `require('@flatppl/engine')` would fail there with "Cannot find
// module '@flatppl/engine'". The IIFE bundle's footer wires
// `module.exports = FlatPPLEngine`, so this require returns the same
// shape as the source module's exports. Dev workflow: `npm run
// build:vendor` once after install (and after engine changes); the
// watch task keeps it fresh.
const { processSource, findBindingAtLine, builtins,
  planRename, isValidBindingName, isValidPlaceholderText,
  findEnclosingRanges, variants } = require('./lib/engine.min.js');
// URL cache (spec §04 #sec:url-cache): the Node host primitive for fetching
// http/https load_module sources into the shared on-disk cache — the same
// vendored bundle the visualizer uses. dependencyPrefetch is the host-agnostic
// walk/counter over it that backs the Download/Update Dependencies commands.
const urlCache = require('./lib/url-cache.cjs');
const { prefetchDependencies } = require('./src/dependencyPrefetch');
// Remote (URL) module drill-down: a URL load_module opens as a read-only
// `flatppl-remote:` virtual document whose content is served from the on-disk
// cache (the content provider registered in activate).
const { REMOTE_SCHEME, BUNDLE_SCHEME, urlFromRemoteUri, enginePathOf, localSourceUri } = require('./src/remoteModule');
const bundleApi = require('./lib/bundle.cjs');
const { createBundleHost } = require('./src/bundleHost');
const { createShareCommands } = require('./src/shareCommands');
// "Export math as HTML / LaTeX / Typst": the host-agnostic core (bundle
// walk → flatppl-rust `export_math` → write beside the source). The wasm
// API runs here in the extension host from lib/flatppl_wasm_api.cjs (the
// build's CommonJS wrap of the wasm-pack glue); the commands below supply
// the VS Code pieces (workspace reads and writes, the overwrite prompt).
const { runMathExport, mathExportFileName } = require('./src/mathExport');
// The bundled wasm API as the host loads it (lib/flatppl_wasm_api.cjs + its
// .wasm bytes, instantiated once). Shared by the math exports and by
// "Convert HS3 / pyhf to FlatPPL", which calls the same artifact's
// `convert` — the entry the web gallery calls in the browser.
const { wasmApiPaths, createWasmApiHost } = require('./src/wasmApiHost');
const { runConvert, sourceFormatForPath, SOURCE_FORMATS } = require('./src/convert');
const fs = require('fs');
const path = require('path');
const { FlatPPLPanel } = require('./src/visualPanel');
const { createLspManager } = require('./src/lspClient');
const { registerInferenceLens } = require('./src/inferenceLens');
// Math fallback for the editor hover — replaces `$…$` / `$$…$$`
// regions with CommonMark code (inline backticks / fenced
// ```math``` blocks). See src/math.ts for the rationale: VS Code's
// MarkdownString hover sanitiser strips MathML, so we keep the
// LaTeX source visible rather than letting math regions silently
// vanish. The DAG-view tooltip (web + webview) renders the same
// doc-comments as actual MathML via Temml.
const { replaceMathWithCodeFallback }: {
  replaceMathWithCodeFallback: (text: string) => string;
} = require('./lib/math.cjs');

// Surface-syntax variants this extension handles. Per-document
// Activation uses the document's languageId (set by VS Code from the
// `.flatppl` extension via package.json's `languages` contribution).
// There is a single canonical FlatPPL surface syntax (flatppl-design
// cc81e4b removed FlatPPY/FlatPPJ); embedded FlatPPL inside Python/
// Julia is handled by injection grammars, not separate language IDs.
const FLATPPL_LANGS = new Set(['flatppl']);
function isFlatPPLDoc(document: any) {
  return document != null && FLATPPL_LANGS.has(document.languageId);
}
// One canonical FlatPPL surface syntax (flatppl-design cc81e4b).
function variantIdForDoc(_document: any) {
  return 'flatppl';
}

// Extract embedded FlatPPL from a host (Python/Julia) document — spec
// §05 "Host-language embedding": flatppl(r"""…""") / flatppl(r'''…''')
// in Python, flatppl"""…""" / flatppl"…" (string macro) in Julia. The
// FlatPPL inside is canonical and verbatim (host interpolation is
// disallowed, so f-string prefixes are intentionally NOT matched —
// such a block isn't a valid embedding and is skipped). Returns the
// block whose content contains `cursorOffset`; else the sole block;
// else the last block starting before the cursor; else null.
//
// Nothing here runs until the user explicitly invokes a FlatPPL
// command (onCommand activation); Python/Julia users uninterested in
// FlatPPL pay nothing.
//
// `findEmbeddedBlocks` is the single pure scan — every consumer
// (visualize at cursor, the cursor follower, embedded diagnostics)
// goes through it, so the embedding-recognition rule lives in exactly
// one place and stays in lockstep with the injection grammars.
// Returns ALL blocks: { start, end, source } with absolute offsets.
function findEmbeddedBlocks(text: any) {
  // Group 1: Python triple/triple-single after `flatppl( [raw]?`.
  // Group 2: Julia `"""` or `"` immediately after `flatppl`.
  const re = /\bflatppl\s*(?:\(\s*(?:[rRbB]{1,2})?\s*("""|''')|("""|"))/g;
  const blocks: any[] = [];
  let m;
  while ((m = re.exec(text)) !== null) {
    const delim = m[1] || m[2];
    const start = m.index + m[0].length;
    const end = text.indexOf(delim, start);
    if (end === -1) continue;                 // unterminated — skip
    blocks.push({ start, end, source: text.slice(start, end) });
    re.lastIndex = end + delim.length;
  }
  return blocks;
}

// The block at `cursorOffset`; else the sole block; else the last
// block starting before the cursor; else null. Pure cursor-pick over
// findEmbeddedBlocks (scan and pick kept orthogonal).
function extractEmbeddedFlatPPL(text: any, cursorOffset: any) {
  const blocks = findEmbeddedBlocks(text);
  if (blocks.length === 0) return null;
  const hit = blocks.find(b => cursorOffset >= b.start && cursorOffset <= b.end);
  if (hit) return hit;
  if (blocks.length === 1) return blocks[0];
  const before = blocks.filter(b => b.start <= cursorOffset);
  return before.length ? before[before.length - 1] : blocks[0];
}

// Engine diagnostics → vscode.Diagnostic[], shifting every line by
// `lineOffset` (0 for a native .flatppl document; the host line where
// an embedded block's content starts, for embedded). Single converter
// shared by the native parse path and the embedded-diagnostics path
// so severity/range mapping isn't duplicated. Column is unshifted:
// the canonical embedding opens `"""` then a newline, so content
// lines sit at their natural columns; a same-line-as-delim opening
// would be off only in column on the first line (documented edge).
function engineToVsDiagnostics(vscode: any, diagnostics: any, lineOffset: any) {
  const off = lineOffset || 0;
  return diagnostics.map((d: any) => {
    const range = new vscode.Range(
      d.loc.start.line + off, d.loc.start.col,
      d.loc.end.line + off, d.loc.end.col
    );
    const severity = d.severity === 'error'
      ? vscode.DiagnosticSeverity.Error
      : d.severity === 'warning'
      ? vscode.DiagnosticSeverity.Warning
      : vscode.DiagnosticSeverity.Information;
    return new vscode.Diagnostic(range, d.message, severity);
  });
}

// Binding the cursor is on; else the next binding at/below the cursor
// line; else the last binding; else null (only when there are none).
// One selection rule shared by the native cursor view and the
// embedded cursor follower so they can never drift apart.
function pickBindingForCursor(bindings: any, line: any, char: any) {
  const at = findBindingAtLine(bindings, line, char);
  if (at) return at;
  const all = [...bindings.values()];
  if (all.length === 0) return null;
  let next: any = null;
  for (const b of all) {
    if (b.line >= line && (!next || b.line < next.line)) next = b;
  }
  return next || all[all.length - 1];
}

// ---------------------------------------------------------------------
// Embedded LSP plumbing — make the native FlatPPL providers serve
// flatppl(…) blocks inside Python/Julia, unchanged.
//
// A native provider takes a vscode.TextDocument + Position and returns
// vscode results whose ranges are FlatPPL-source coordinates. For an
// embedded block we hand the *same* provider a minimal TextDocument
// shim backed by the extracted block text (so `parsedFor` parses just
// the block, no diagnostics/cache), translate the incoming position
// block-relative, and shift result ranges back by the block's host
// base line. One shim + one wrapper per result shape ⇒ zero provider-
// logic duplication; native and embedded can't drift.
// ---------------------------------------------------------------------

const EMBEDDING_HOST_SELECTOR = [{ language: 'python' }, { language: 'julia' }];
const _WORD_RE = /[A-Za-z_][A-Za-z0-9_]*/g;

// Minimal vscode.TextDocument over one block's source. Implements only
// what the FlatPPL providers touch: getText([range]), positionAt,
// offsetAt, lineAt, getWordRangeAtPosition, uri/version/languageId,
// plus __embeddedSource so parsedFor parses the block (not the host).
function makeBlockDoc(vscode: any, hostDoc: any, block: any) {
  const src = block.source;
  const lineStart = [0];
  for (let i = 0; i < src.length; i++) if (src[i] === '\n') lineStart.push(i + 1);
  const offsetAt = (pos: any) => {
    const ls = lineStart[Math.max(0, Math.min(pos.line, lineStart.length - 1))] || 0;
    return Math.min(ls + pos.character, src.length);
  };
  const positionAt = (off: any) => {
    off = Math.max(0, Math.min(off, src.length));
    let lo = 0, hi = lineStart.length - 1;
    while (lo < hi) { const m = (lo + hi + 1) >> 1; if (lineStart[m] <= off) lo = m; else hi = m - 1; }
    return new vscode.Position(lo, off - lineStart[lo]);
  };
  return {
    uri: hostDoc.uri,
    version: hostDoc.version,
    languageId: 'flatppl',
    __embeddedSource: src,
    lineCount: lineStart.length,
    offsetAt,
    positionAt,
    getText(range: any) {
      if (!range) return src;
      return src.slice(offsetAt(range.start), offsetAt(range.end));
    },
    lineAt(lineOrPos: any) {
      const line = typeof lineOrPos === 'number' ? lineOrPos : lineOrPos.line;
      const a = lineStart[line] || 0;
      const b = line + 1 < lineStart.length ? lineStart[line + 1] - 1 : src.length;
      const text = src.slice(a, b);
      return { lineNumber: line, text,
        range: new vscode.Range(line, 0, line, text.length) };
    },
    getWordRangeAtPosition(pos: any) {
      const lineText = this.lineAt(pos.line).text;
      _WORD_RE.lastIndex = 0;
      let m;
      while ((m = _WORD_RE.exec(lineText)) !== null) {
        if (pos.character >= m.index && pos.character <= m.index + m[0].length) {
          return new vscode.Range(pos.line, m.index, pos.line, m.index + m[0].length);
        }
      }
      return undefined;
    },
  };
}

function _shiftRange(vscode: any, r: any, dl: any) {
  return new vscode.Range(
    r.start.line + dl, r.start.character, r.end.line + dl, r.end.character);
}

// Block whose content contains `position` (host coords) + the host
// line where it starts. Null when the cursor isn't in any block.
function blockAt(hostDoc: any, position: any) {
  const blocks = findEmbeddedBlocks(hostDoc.getText());
  if (blocks.length === 0) return null;
  const off = hostDoc.offsetAt(position);
  const b = blocks.find(x => off >= x.start && off <= x.end);
  if (!b) return null;
  return { block: b, baseLine: hostDoc.positionAt(b.start).line };
}

// Embedded wrapper for a position-based provider. `remap(vscode,
// result, baseLine)` shifts result ranges to host coords (identity for
// range-less results like completion items). Returns null/[] outside a
// block so the host language's own provider is unaffected.
function embedPositional(vscode: any, impl: any, method: any, remap: any, emptyValue?: any) {
  return {
    [method](document: any, position: any, ...rest: any[]) {
      const at = blockAt(document, position);
      if (!at) return emptyValue !== undefined ? emptyValue : null;
      const vdoc = makeBlockDoc(vscode, document, at.block);
      const vpos = new vscode.Position(
        position.line - at.baseLine, position.character);
      const res = impl[method](vdoc, vpos, ...rest);
      return res == null ? res : remap(vscode, res, at.baseLine);
    },
  };
}

const remapHover = (vscode: any, h: any, dl: any) => new vscode.Hover(
  h.contents, h.range ? _shiftRange(vscode, h.range, dl) : undefined);

function _remapSymbol(vscode: any, s: any, dl: any) {
  const out = new vscode.DocumentSymbol(
    s.name, s.detail, s.kind,
    _shiftRange(vscode, s.range, dl),
    _shiftRange(vscode, s.selectionRange, dl));
  if (s.children && s.children.length) {
    out.children = s.children.map((c: any) => _remapSymbol(vscode, c, dl));
  }
  return out;
}

function _remapSelectionRange(vscode: any, sr: any, dl: any): any {
  return new vscode.SelectionRange(
    _shiftRange(vscode, sr.range, dl),
    sr.parent ? _remapSelectionRange(vscode, sr.parent, dl) : undefined);
}

// Location.uri is already the host uri (the shim's uri === hostDoc's);
// only the range needs shifting back into host coordinates.
const _remapLocation = (vscode: any, loc: any, dl: any) =>
  new vscode.Location(loc.uri, _shiftRange(vscode, loc.range, dl));

// definition → Location | Location[] (our impl: single or null).
const remapDefinition = (vscode: any, res: any, dl: any) => Array.isArray(res)
  ? res.map(l => _remapLocation(vscode, l, dl))
  : _remapLocation(vscode, res, dl);

const remapReferences = (vscode: any, res: any, dl: any) =>
  res.map((l: any) => _remapLocation(vscode, l, dl));

const remapHighlights = (vscode: any, res: any, dl: any) => res.map((h: any) =>
  new vscode.DocumentHighlight(_shiftRange(vscode, h.range, dl), h.kind));

// prepareRename → { range, placeholder }: shift the range, keep the
// placeholder text.
const remapPrepareRename = (vscode: any, res: any, dl: any) => ({
  range: _shiftRange(vscode, res.range, dl),
  placeholder: res.placeholder,
});

// Rebuild a WorkspaceEdit shifting every TextEdit's range to host
// coordinates. The uri is already the host doc's (the shim's uri ===
// hostDoc's), so only the line offset changes — the rename writes
// back into the .py/.jl at the correct lines within the block.
function remapWorkspaceEdit(vscode: any, edit: any, dl: any) {
  const out = new vscode.WorkspaceEdit();
  for (const [uri, edits] of edit.entries()) {
    for (const te of edits) {
      out.replace(uri, _shiftRange(vscode, te.range, dl), te.newText);
    }
  }
  return out;
}

let lspManager: import('./src/lspClient').LspManager | undefined;

function activate(context: any) {
  const bundleHost = createBundleHost(vscode, bundleApi, urlCache, (url: string) => approveUrl(url));
  require('./lib/notebook-host.cjs').registerNotebooks(context, bundleHost);
  context.subscriptions.push(bundleHost,
    vscode.workspace.registerFileSystemProvider(BUNDLE_SCHEME, bundleHost.provider,
      { isReadonly: true, isCaseSensitive: true }));
  bundleHost.onMount((graph: any) => {
    if (!lspManager || Object.keys(graph.archives).length === 0) return;
    const sources = { ...graph.sources, [graph.primaryPath]: graph.primarySource };
    const uris: Record<string, string> = {};
    for (const id of Object.keys(sources)) {
      if (bundleApi.parseArchiveMemberId(id)) uris[id] = bundleHost.uriFor(id).toString();
    }
    void lspManager.feedBundleSources({ sources, resolutions: graph.resolutions, uris })
      .catch((error: any) => vscode.window.showWarningMessage('FlatPPL: could not send bundle to language server: ' + error.message));
  });

  let lastBundle: string | undefined;
  /** Archive commands ask before every write. Opening mounts only virtual files. */
  function bundleCommand(name: string, action: (uri?: any) => Promise<void>) {
    context.subscriptions.push(vscode.commands.registerCommand(name, async (uri?: any) => {
      try { await action(uri); }
      catch (error: any) { vscode.window.showErrorMessage('FlatPPL: ' + error.message); }
    }));
  }
  function selectedBundle() {
    const uri = vscode.window.activeTextEditor?.document.uri;
    if (uri?.scheme === BUNDLE_SCHEME) return enginePathOf(uri);
    if (lastBundle) return lastBundle;
    throw new Error('Open a FlatPPL ZIP bundle first.');
  }
  bundleCommand('flatppl.openBundle', async (uri?: any) => {
    if (!uri) {
      const picked = await vscode.window.showOpenDialog({ canSelectMany: false,
        filters: { 'FlatPPL bundles': ['zip'] }, openLabel: 'Open Bundle' });
      if (!picked?.length) return;
      uri = picked[0];
    }
    const graph = await bundleHost.resolve(uri, undefined, true);
    lastBundle = graph.primaryPath;
    const memberUri = bundleHost.uriFor(graph.primaryPath);
    const editor = await vscode.window.showTextDocument(memberUri, { preview: false });
    FlatPPLPanel.createOrShow(context, bundleHost);
    FlatPPLPanel.currentPanel.showModule(editor.document.getText(), memberUri, false, false, null);
  });
  bundleCommand('flatppl.browseBundle', async () => {
    const files = bundleHost.members(selectedBundle()).filter((member: any) => !member.directory);
    const choice = await vscode.window.showQuickPick(files.map((member: any) => ({ label: member.path, id: member.id })),
      { title: 'Bundle files', placeHolder: 'Open a read-only source or data file' });
    if (choice) await vscode.commands.executeCommand('vscode.open', bundleHost.uriFor(choice.id));
  });
  bundleCommand('flatppl.extractBundle', async () => {
    const id = selectedBundle();
    const picked = await vscode.window.showOpenDialog({ canSelectFolders: true, canSelectFiles: false,
      canSelectMany: false, openLabel: 'Choose Parent Folder' });
    if (!picked?.length) return;
    const name = await vscode.window.showInputBox({ title: 'New working-copy folder', value: 'flatppl-model',
      validateInput: (text: string) => !text.trim() || /[\\/\0]/.test(text) || text === '.' || text === '..'
        ? 'Use one new folder name.' : null });
    if (!name) return;
    const destination = vscode.Uri.joinPath(picked[0], name);
    await bundleHost.extract(id, destination);
    await vscode.window.showTextDocument(vscode.Uri.joinPath(destination, 'main.flatppl'), { preview: false });
  });
  bundleCommand('flatppl.exportBundle', async () => {
    const doc = vscode.window.activeTextEditor?.document;
    if (!isFlatPPLDoc(doc)) throw new Error('Open a FlatPPL module to export its bundle.');
    const graph = await bundleHost.resolve(doc.uri, doc.getText(), true);
    const folder = vscode.workspace.workspaceFolders?.[0];
    const filename = path.posix.basename(doc.uri.path).replace(/\.flatppl$/i, '') + '.flatppl.zip';
    const defaultUri = doc.uri.scheme === BUNDLE_SCHEME || doc.uri.scheme === REMOTE_SCHEME || doc.isUntitled
      ? (folder && vscode.Uri.joinPath(folder.uri, filename))
      : doc.uri.with({ path: path.posix.join(path.posix.dirname(doc.uri.path), filename) });
    const target = await vscode.window.showSaveDialog({ defaultUri,
      filters: { 'FlatPPL bundles': ['zip'] }, saveLabel: 'Export Bundle' });
    if (!target) return;
    const bytes = await bundleHost.pack(graph);
    await vscode.workspace.fs.writeFile(target, bytes);
    vscode.window.showInformationMessage('FlatPPL: bundle exported.');
  });

  // Playground share links. The codec and the QR library load on the first share command.
  let shareService: any;
  const shareCommands = createShareCommands(vscode, {
    bundleHost, bundleApi,
    shares: () => shareService ||= require('./src/shareLinks').createShareService(bundleApi,
      () => fs.promises.readFile(path.join(context.extensionPath, 'lib', 'zstd.wasm')),
      require('./lib/engine.min.js').moduleDeps),
    shownTarget: (uri: any) => FlatPPLPanel.currentPanel?.shownTarget(uri) ?? null,
    bindingLine: (document: any, name: string) => getParsed(document).bindings.get(name)?.line,
    opened: (primaryPath: string) => { lastBundle = primaryPath; },
  });
  bundleCommand('flatppl.copyShareLink', shareCommands.copyShareLink);
  bundleCommand('flatppl.showShareQr', shareCommands.showShareQr);
  bundleCommand('flatppl.openShareLink', shareCommands.openShareLink);
  // Cache parsed results to avoid re-parsing on every cursor move
  let cachedUri = '';
  let cachedVersion = -1;
  let cachedResult: any = null;

  // Diagnostic collection for FlatPPL errors/warnings
  const diagCollection = vscode.languages.createDiagnosticCollection('flatppl');
  context.subscriptions.push(diagCollection);

  // Embedded-support menus/buttons gate on this; explicitly false so
  // the Activate command's `!flatppl.embeddedActive` palette gate is
  // correct before anything is armed.
  vscode.commands.executeCommand('setContext', 'flatppl.embeddedActive', false);

  // Remote (URL) module content provider (spec §04 #sec:url-cache): drilling a
  // URL load_module in the DAG opens a read-only `flatppl-remote:` virtual doc
  // (visualPanel) whose content is served here from the on-disk cache the
  // visualizer already fetched to render the parent. The extension stays the
  // sole fetcher+truster — a cache miss falls through to a one-time trust
  // prompt (rare: the dep was fetched when the loader DAG rendered).
  const remoteModuleProvider = {
    provideTextDocumentContent(uri: any) {
      const url = urlFromRemoteUri(uri);
      return urlCache.readText(url, { approve: (u: any) => approveUrl(u) })
        .catch((e: any) => '# Could not load ' + url + '\n# ' + (e && (e.message || e)));
    },
  };
  context.subscriptions.push(
    vscode.workspace.registerTextDocumentContentProvider(
      REMOTE_SCHEME, remoteModuleProvider));

  // --- LSP URL-source feed (spec §04 #sec:url-cache) ---
  // The flatppl-rust LSP resolves URL load_module deps but never fetches them
  // (it can't prompt for trust over the protocol). The extension already
  // fetches+trusts them into the on-disk cache (visualize / Download
  // Dependencies); this pushes that cached content to the server via the
  // `flatppl/urlSources` notification, so URL deps resolve in-editor with zero
  // double-download and no second trust prompt. The walk is the SAME
  // resolveBundle the visualizer + Download Dependencies use (so editor and
  // server agree on "the same file"); the read is cache-ONLY (offline) — a
  // not-yet-cached URL is skipped (the LSP reports "source not available")
  // until the user populates the cache, after which the next feed (open / save
  // / Download Dependencies / server restart) resolves it.
  async function feedUrlSourcesForDoc(doc: any) {
    if (!lspManager || !isFlatPPLDoc(doc)) return;
    try {
      const graph = await bundleHost.resolve(doc.uri, doc.getText(), false, { offline: true });
      const sources = Object.entries(graph.sources)
        .filter(([uri]) => urlCache.isUrl(uri)).map(([uri, text]) => ({ uri, text: String(text) }));
      await lspManager.feedUrlSources(sources);
    } catch (_e) { /* never throw from a listener / lifecycle hook */ }
  }
  // Re-feed every open FlatPPL doc — used after each server (re)start, whose
  // FileSet starts empty (wired as the manager's onStart hook below).
  function feedAllOpenDocs() {
    for (const d of vscode.workspace.textDocuments) {
      if (isFlatPPLDoc(d)) void feedUrlSourcesForDoc(d);
    }
  }

  lspManager = createLspManager(context.extensionPath, () => feedAllOpenDocs());
  void lspManager?.start();

  // Inference annotation: CodeLens-above display, off by default, toggled by
  // flatppl.toggleInference. Registers its own provider/command/listeners.
  // The resolver maps an inlay hint (placed at the binding's RHS end) back to
  // the line the binding STARTS on, so a multi-line assignment's lens sits
  // above its first line rather than above the RHS's last line. We pick the
  // binding whose start line is the greatest one at or before the hint line
  // (bindings are non-overlapping and ordered), using the parser already used
  // for diagnostics/visualization.
  registerInferenceLens(context, (document: any, position: any) => {
    const { bindings } = getParsed(document);
    let start: number | undefined;
    for (const b of bindings.values()) {
      if (b.line <= position.line && (start === undefined || b.line > start)) {
        start = b.line;
      }
    }
    return start;
  });

  // Restart the server when catalogue *.ron files change, or when the
  // relevant settings change — the server reads catalogues only at
  // initialize, so a restart is how new/edited catalogues take effect.
  const { makeDebounced } = require('./src/lspHelpers');
  const debouncedRestart = makeDebounced(() => void lspManager?.restart(), 400);
  let catWatcher: ReturnType<typeof vscode.workspace.createFileSystemWatcher> | undefined = undefined;
  const installCatWatcher = () => {
    if (catWatcher) catWatcher.dispose();
    catWatcher = undefined;
    const dir = vscode.workspace
      .getConfiguration('flatppl')
      .get('catalogues.path', '')
      .trim();
    if (!dir) return;
    // Watch only *.ron in the configured catalogue directory (not the whole
    // workspace — RON is a generic format used elsewhere).
    const pattern = new vscode.RelativePattern(vscode.Uri.file(dir), '*.ron');
    catWatcher = vscode.workspace.createFileSystemWatcher(pattern);
    catWatcher.onDidChange(() => debouncedRestart.call());
    catWatcher.onDidCreate(() => debouncedRestart.call());
    catWatcher.onDidDelete(() => debouncedRestart.call());
  };
  installCatWatcher();
  const cfgWatcher = vscode.workspace.onDidChangeConfiguration((e: any) => {
    if (e.affectsConfiguration('flatppl.server.path')) void lspManager?.restart();
    if (e.affectsConfiguration('flatppl.catalogues.path')) {
      installCatWatcher();
      void lspManager?.restart();
    }
    if (e.affectsConfiguration('flatppl.diagnostics.exclude')) void lspManager?.restart();
  });
  context.subscriptions.push(cfgWatcher, {
    dispose: () => debouncedRestart.cancel(),
  }, {
    dispose: () => { if (catWatcher) catWatcher.dispose(); },
  });

  function getParsed(document: any) {
    const uri = document.uri.toString();
    if (uri === cachedUri && document.version === cachedVersion) return cachedResult;

    const source = document.getText();
    const { ast, bindings, symbols, diagnostics } = processSource(source,
      { variant: variantIdForDoc(document) });
    cachedResult = { ast, bindings, symbols, diagnostics };
    cachedVersion = document.version;
    cachedUri = uri;

    // Update diagnostics in VS Code (native: no line shift).
    diagCollection.set(document.uri,
      engineToVsDiagnostics(vscode, diagnostics, 0));

    return cachedResult;
  }

  // Parse source for a language provider. A real .flatppl document
  // goes through getParsed (uri/version cache + diagnostic publish).
  // A virtual embedded-block document (carries __embeddedSource — the
  // extracted FlatPPL of one flatppl(…) block) is parsed directly with
  // no cache write and no diagnostic publish (embedded diagnostics are
  // owned by publishEmbeddedDiagnostics). This single indirection lets
  // every native provider serve embedded blocks unchanged — the only
  // edit to a provider body is getParsed → parsedFor.
  function parsedFor(document: any) {
    if (document && typeof document.__embeddedSource === 'string') {
      return processSource(document.__embeddedSource, { variant: 'flatppl' });
    }
    return getParsed(document);
  }

  // Show the visualizer for whichever binding contains the cursor (or
  // fall back to the last binding if the cursor is on a comment / blank
  // line). The host's only jobs now are:
  //   - finding the cursor's binding name (uses analyzer, host-side)
  //   - posting source + targetName to the webview, which parses + renders
  //
  // No more `computeSubDAG` here — the webview owns that.
  // pushHistory is true for navigation events (cursor moves driven by
  // editor selection, ctrl-click in the DAG that hops the cursor),
  // false for the initial open or other "fresh start" cases. The
  // webview's focusNode only pushes when the target actually changes,
  // so passing true here is safe even when the cursor lands on the
  // same binding.
  // One panel-drive used by every surface (native binding/module,
  // embedded). createOrShow + first-time config + the right panel
  // call; the readOnly/navOrigin opts flow straight through.
  // opts: { source, mode:'binding'|'module', targetName?, sourceUri?,
  //         readOnly?, navOrigin?, pushHistory? }
  function renderToPanel(opts: any) {
    const wasNew = !FlatPPLPanel.currentPanel;
    FlatPPLPanel.createOrShow(context, bundleHost);
    if (wasNew) {
      // Push initial config alongside source so the webview's sample
      // cache and SAMPLE_COUNT are correct on the first plot request.
      FlatPPLPanel.currentPanel.updateConfig(readVisualizationConfig());
    }
    if (opts.mode === 'module') {
      FlatPPLPanel.currentPanel.showModule(
        opts.source, opts.sourceUri || null, !!opts.pushHistory,
        !!opts.readOnly, opts.navOrigin || null);
    } else {
      FlatPPLPanel.currentPanel.updateSource(
        opts.source, opts.targetName || null, opts.sourceUri || null,
        !!opts.pushHistory,
        opts.readOnly ? { readOnly: true, navOrigin: opts.navOrigin || null }
                      : undefined);
    }
  }

  function showDAGForCursor(editor: any, pushHistory: any) {
    if (!editor || !isFlatPPLDoc(editor.document)) return false;
    const { bindings } = getParsed(editor.document);
    const pos = editor.selection.active;
    const binding = pickBindingForCursor(bindings, pos.line, pos.character);
    if (!binding) return false;
    renderToPanel({
      source: editor.document.getText(), mode: 'binding',
      targetName: binding.name, sourceUri: editor.document.uri,
      pushHistory: !!pushHistory,
    });
    return true;
  }


  // Read the current visualization-related settings into a plain
  // object that can be postMessage'd to the webview. Centralised here
  // so initial-load and onDidChangeConfiguration share one shape.
  function readVisualizationConfig() {
    const cfg = vscode.workspace.getConfiguration('flatppl.visualization');
    return {
      sampleCount: cfg.get('sampleCount', 100000),
      marginalizationSampleCount: cfg.get('marginalizationSampleCount', 100),
      dagNavigationHistoryCap: cfg.get('dagNavigationHistoryCap', 1000),
      truncateRejectionBudget: cfg.get('truncateRejectionBudget', 1000),
    };
  }

  // --- Embedded support: session-scoped, opt-in lifecycle ---
  //
  // Nothing here runs until the user invokes a FlatPPL command in a
  // Python/Julia file (or the explicit Activate command). Arming sets
  // the `flatppl.embeddedActive` context key (menus/buttons gate on
  // it) and registers the on-demand bundle (cursor follower now;
  // diagnostics added in a later commit). Disarm tears it all down.
  // So Python/Julia users who never opt in pay nothing.
  let embeddedArmed = false;
  let embeddedDisposables: any[] = [];
  let embeddedFollow: any;     // the single active cursor-follow listener
  let embeddedFollowTimer: any;
  const embeddedDiagTimers = new Map();   // uriString → debounce timeout

  function isEmbeddingHost(doc: any) {
    return doc && (doc.languageId === 'python' || doc.languageId === 'julia');
  }

  // Parse every flatppl(…) block in a Python/Julia host doc and
  // publish FlatPPL diagnostics into the shared collection, shifted to
  // host coordinates. Each block is its own module (spec §05), so they
  // are parsed independently and their diagnostics unioned. Same
  // diagCollection as native .flatppl — keyed by host uri, disjoint
  // from .flatppl uris, so no conflict. No blocks ⇒ clear (stale).
  function publishEmbeddedDiagnostics(doc: any) {
    if (!isEmbeddingHost(doc)) return;
    const text = doc.getText();
    const blocks = findEmbeddedBlocks(text);
    if (blocks.length === 0) { diagCollection.delete(doc.uri); return; }
    const out: any[] = [];
    for (const block of blocks) {
      const baseLine = doc.positionAt(block.start).line;
      let diags;
      try {
        diags = processSource(block.source, { variant: 'flatppl' }).diagnostics;
      } catch (_) { continue; }               // never throw from a listener
      for (const d of engineToVsDiagnostics(vscode, diags, baseLine)) {
        out.push(d);
      }
    }
    diagCollection.set(doc.uri, out);
  }

  // Debounced per-doc refresh (cheap regex scan + parse only when
  // armed; opt-in, so uninterested users never reach here).
  function scheduleEmbeddedDiagnostics(doc: any) {
    if (!isEmbeddingHost(doc)) return;
    const key = doc.uri.toString();
    clearTimeout(embeddedDiagTimers.get(key));
    embeddedDiagTimers.set(key, setTimeout(() => {
      embeddedDiagTimers.delete(key);
      publishEmbeddedDiagnostics(doc);
    }, 250));
  }

  function clearAllEmbeddedDiagnostics() {
    for (const t of embeddedDiagTimers.values()) clearTimeout(t);
    embeddedDiagTimers.clear();
    for (const d of vscode.workspace.textDocuments) {
      if (isEmbeddingHost(d)) diagCollection.delete(d.uri);
    }
  }

  function armEmbeddedSupport() {
    if (embeddedArmed) return false;
    embeddedArmed = true;
    vscode.commands.executeCommand('setContext', 'flatppl.embeddedActive', true);

    // Embedded LSP bundle — registered lazily (only now that the user
    // opted in) and torn down by disarm. Same native provider impls,
    // served over a block shim; results shifted to host coords.
    const EMB = EMBEDDING_HOST_SELECTOR;
    embeddedDisposables.push(
      // Diagnostics.
      vscode.workspace.onDidChangeTextDocument((e: any) => scheduleEmbeddedDiagnostics(e.document)),
      vscode.workspace.onDidOpenTextDocument((d: any) => publishEmbeddedDiagnostics(d)),
      vscode.workspace.onDidCloseTextDocument((d: any) => {
        if (isEmbeddingHost(d)) diagCollection.delete(d.uri);
      }),
      // Position-based, reuse impls via the shim.
      vscode.languages.registerHoverProvider(EMB,
        embedPositional(vscode, hoverImpl, 'provideHover', remapHover)),
      vscode.languages.registerCompletionItemProvider(EMB,
        embedPositional(vscode, completionImpl, 'provideCompletionItems',
          (_v: any, r: any) => r, /* emptyValue (additive, don't suppress host) */ [])),
      vscode.languages.registerDefinitionProvider(EMB,
        embedPositional(vscode, defImpl, 'provideDefinition', remapDefinition)),
      vscode.languages.registerReferenceProvider(EMB,
        embedPositional(vscode, referenceImpl, 'provideReferences', remapReferences)),
      vscode.languages.registerDocumentHighlightProvider(EMB,
        embedPositional(vscode, highlightImpl, 'provideDocumentHighlights', remapHighlights)),
      // Rename: two methods on one provider; the edit writes back into
      // the host .py/.jl at block-shifted ranges. Outside a block we
      // decline (undefined/null) so the host language's rename runs.
      vscode.languages.registerRenameProvider(EMB, {
        prepareRename(document: any, position: any) {
          const at = blockAt(document, position);
          if (!at) return undefined;
          const vdoc = makeBlockDoc(vscode, document, at.block);
          const vpos = new vscode.Position(
            position.line - at.baseLine, position.character);
          const res = renameImpl.prepareRename(vdoc, vpos);  // may throw
          return res == null ? res
            : remapPrepareRename(vscode, res, at.baseLine);
        },
        provideRenameEdits(document: any, position: any, newName: any) {
          const at = blockAt(document, position);
          if (!at) return null;
          const vdoc = makeBlockDoc(vscode, document, at.block);
          const vpos = new vscode.Position(
            position.line - at.baseLine, position.character);
          const edit = renameImpl.provideRenameEdits(vdoc, vpos, newName);
          return edit == null ? edit
            : remapWorkspaceEdit(vscode, edit, at.baseLine);
        },
      }),
      // Document symbols: no position — union every block's outline,
      // each shifted by its own host base line.
      vscode.languages.registerDocumentSymbolProvider(EMB, {
        provideDocumentSymbols(document: any) {
          const out: any[] = [];
          for (const b of findEmbeddedBlocks(document.getText())) {
            const baseLine = document.positionAt(b.start).line;
            const vdoc = makeBlockDoc(vscode, document, b);
            for (const s of symbolImpl.provideDocumentSymbols(vdoc) || []) {
              out.push(_remapSymbol(vscode, s, baseLine));
            }
          }
          return out;
        },
      }),
      // Selection range: per requested position, in its own block.
      vscode.languages.registerSelectionRangeProvider(EMB, {
        provideSelectionRanges(document: any, positions: any) {
          return positions.map((pos: any) => {
            const at = blockAt(document, pos);
            if (!at) return null;
            const vdoc = makeBlockDoc(vscode, document, at.block);
            const vpos = new vscode.Position(
              pos.line - at.baseLine, pos.character);
            const r = selectionRangeImpl.provideSelectionRanges(vdoc, [vpos]);
            if (!r || !r[0]) return null;
            return _remapSelectionRange(vscode, r[0], at.baseLine);
          }).filter(Boolean);
        },
      }),
    );
    // Catch up: lint already-open host docs.
    for (const d of vscode.workspace.textDocuments) publishEmbeddedDiagnostics(d);
    vscode.window.showInformationMessage(
      'FlatPPL: embedded support enabled for this window — Visualize '
      + 'Binding / Model now work inside flatppl(…) blocks in '
      + 'Python/Julia files.');
    return true;
  }

  function disarmEmbeddedSupport() {
    if (!embeddedArmed) return;
    embeddedArmed = false;
    vscode.commands.executeCommand('setContext', 'flatppl.embeddedActive', false);
    if (embeddedFollow) { embeddedFollow.dispose(); embeddedFollow = undefined; }
    for (const d of embeddedDisposables) { try { d.dispose(); } catch (_) {} }
    embeddedDisposables = [];
    clearAllEmbeddedDiagnostics();   // remove host-doc squiggles too
  }

  // Resolve what to render for `editor` in `mode` ('binding'|'module')
  // across native .flatppl and embedded Python/Julia — parsing only,
  // no side effects (arming/following is runViz's job). One resolver
  // ⇒ the two surfaces and the follower can't drift.
  function resolveVizTarget(editor: any, mode: any): any {
    if (!editor) return { kind: 'none', error: 'No active editor.' };
    const doc = editor.document;
    if (isFlatPPLDoc(doc)) {
      const { bindings } = getParsed(doc);
      if (bindings.size === 0) {
        return { kind: 'none', error: 'No bindings to visualize in this file.' };
      }
      const pos = editor.selection.active;
      const b = mode === 'binding'
        ? pickBindingForCursor(bindings, pos.line, pos.character) : null;
      return { kind: 'native', opts: {
        source: doc.getText(), mode, targetName: b ? b.name : null,
        sourceUri: doc.uri, readOnly: false, pushHistory: true } };
    }
    const lang = doc.languageId;
    if (lang === 'python' || lang === 'julia') {
      const block = extractEmbeddedFlatPPL(
        doc.getText(), doc.offsetAt(editor.selection.active));
      if (!block) {
        return { kind: 'none', error:
          'No embedded FlatPPL at the cursor — expected flatppl(r"""…""") '
          + '(Python) or flatppl"""…""" (Julia).' };
      }
      const baseLine = doc.positionAt(block.start).line;
      let targetName = null;
      if (mode === 'binding') {
        const { bindings } = processSource(block.source, { variant: 'flatppl' });
        const pos = editor.selection.active;
        const b = pickBindingForCursor(
          bindings, pos.line - baseLine, pos.character);
        targetName = b ? b.name : null;
      }
      return { kind: 'embedded', hostUri: doc.uri, opts: {
        source: block.source, mode, targetName,
        sourceUri: null, readOnly: true,
        navOrigin: { uri: doc.uri, baseLine }, pushHistory: true } };
    }
    return { kind: 'none', error:
      'Open a .flatppl file, or a Python/Julia file with embedded FlatPPL.' };
  }

  // (Re)arm the embedded source→DAG cursor follower for `hostUri`.
  // Lazy (user already opted in), self-disposes when the panel is
  // gone, replaced on re-arm. Reuses resolveVizTarget + renderToPanel
  // so the follow path is identical to the command path.
  function armEmbeddedFollower(hostUri: any) {
    const hostUriStr = hostUri.toString();
    if (embeddedFollow) embeddedFollow.dispose();
    let lastName = '\0';
    embeddedFollow = vscode.window.onDidChangeTextEditorSelection((ev: any) => {
      if (!FlatPPLPanel.currentPanel) {
        embeddedFollow.dispose(); embeddedFollow = undefined; return;
      }
      if (ev.textEditor.document.uri.toString() !== hostUriStr) return;
      const k = ev.kind;
      const KIND = vscode.TextEditorSelectionChangeKind;
      if (k !== KIND.Keyboard && k !== KIND.Mouse) return;
      clearTimeout(embeddedFollowTimer);
      embeddedFollowTimer = setTimeout(() => {
        if (!FlatPPLPanel.currentPanel) return;
        const r = resolveVizTarget(ev.textEditor, 'binding');
        if (r.kind !== 'embedded') return;     // cursor left every block
        if (r.opts.targetName === lastName) return;
        lastName = r.opts.targetName;
        renderToPanel(r.opts);
      }, 150);
    });
    embeddedDisposables.push(embeddedFollow);
  }

  // Shared body of the two visualize commands. Native and embedded
  // differ only in resolveVizTarget; embedded additionally auto-arms
  // and follows.
  function runViz(mode: any) {
    const r = resolveVizTarget(vscode.window.activeTextEditor, mode);
    if (r.kind === 'none') {
      vscode.window.showInformationMessage(r.error);
      return;
    }
    if (r.kind === 'native') bundleHost.enableImports(r.opts.sourceUri);
    if (r.kind === 'embedded') {
      armEmbeddedSupport();                    // first embedded use arms
      armEmbeddedFollower(r.hostUri);
    }
    renderToPanel(r.opts);
  }

  // Trust prompt for a not-yet-cached remote module URL (spec §04
  // #sec:url-cache), shared by the dependency commands; mirrors the
  // visualizer panel's prompt. Returns true to fetch + persist the marker.
  function approveUrl(url: any) {
    return Promise.resolve(vscode.window.showWarningMessage(
      'FlatPPL: fetch and trust the remote module?\n' + url,
      { modal: false }, 'Trust', 'Cancel')).then((pick: any) => pick === 'Trust');
  }

  // "Download Dependencies" / "Update Dependencies": prefetch the active
  // file's transitive load_module URL sources into the on-disk cache
  // (force=true is the spec's explicit update — re-fetch + atomic replace).
  // The walk + counting live in the host-agnostic prefetchDependencies; here
  // we supply only the host pieces (engine walk, cache primitive, trust
  // prompt, workspace reader) and report a summary. New URLs prompt for trust
  // once; already-cached/trusted ones are silent. ZIPs and data keep their bytes.
  async function runDependencyFetch(force: any) {
    const editor = vscode.window.activeTextEditor;
    if (!editor || !isFlatPPLDoc(editor.document)) {
      vscode.window.showInformationMessage(
        'FlatPPL: open a .flatppl file to '
        + (force ? 'update' : 'download') + ' its dependencies.');
      return;
    }
    const doc = editor.document;
    const readSnapshot = bundleHost.reader(doc.uri, { force: !!force });
    const { fetched, cached, failed } = await vscode.window.withProgress(
      { location: vscode.ProgressLocation.Notification,
        title: force ? 'FlatPPL: updating dependencies…'
                     : 'FlatPPL: downloading dependencies…' },
      () => prefetchDependencies({
        primaryPath: enginePathOf(doc.uri),
        primarySource: doc.getText(),
        binary: true,
        resolveBundle: (primaryPath: string, source: string, readBytes: any) =>
          bundleApi.resolveBundleBytes(primaryPath, Buffer.from(source, 'utf8'), readBytes,
            { strict: false, ...bundleHost.shareOptions(doc.uri) }),
        isUrl: urlCache.isUrl,
        fetchToCache: urlCache.fetchToCache,
        approve: (u: any) => approveUrl(u),
        // A resolved path is a URI path component, so it rides
        // `doc.uri.with({ path })` to keep scheme + authority (remote / WSL
        // too) — the same read the visualizer's readSource uses.
        readLocal: readSnapshot,
        force: !!force,
      }));

    const parts: any[] = [];
    if (fetched) parts.push(fetched + (force ? ' updated' : ' downloaded'));
    if (cached && !force) parts.push(cached + ' already cached');
    const summary = 'FlatPPL: '
      + (parts.length ? parts.join(', ') : 'no remote dependencies') + '.';
    if (failed.length) {
      vscode.window.showWarningMessage(
        summary + ' Failed: ' + failed.map((f: any) => f.url).join(', '));
    } else {
      vscode.window.showInformationMessage(summary);
    }
    // The cache was just (re)populated — feed the server so the freshly-cached
    // URL deps resolve in-editor without waiting for the next open/save.
    void feedUrlSourcesForDoc(doc);
  }

  // --- Commands ---

  const showDagCmd = vscode.commands.registerCommand(
    'flatppl.visualize', () => runViz('binding'));

  const showModuleCmd = vscode.commands.registerCommand(
    'flatppl.visualizeModule', () => runViz('module'));

  const activateEmbeddedCmd = vscode.commands.registerCommand(
    'flatppl.activateEmbedded', () => {
      if (!armEmbeddedSupport()) {
        vscode.window.showInformationMessage(
          'FlatPPL embedded support is already enabled for this window.');
      }
    });

  const deactivateEmbeddedCmd = vscode.commands.registerCommand(
    'flatppl.deactivateEmbedded', () => {
      disarmEmbeddedSupport();
      vscode.window.showInformationMessage(
        'FlatPPL embedded support disabled for this window.');
    });

  const downloadDepsCmd = vscode.commands.registerCommand(
    'flatppl.downloadDependencies', () => runDependencyFetch(false));

  const updateDepsCmd = vscode.commands.registerCommand(
    'flatppl.updateDependencies', () => runDependencyFetch(true));

  // --- The bundled wasm API (flatppl-wasm-api) in the extension host ---
  //
  // Availability is decided by the build: lib/flatppl_wasm_api.cjs exists
  // iff build-vendor.mts provisioned the wasm artifact (FLATPPL_CONVERT=off
  // drops it). The palette gates the three math-export commands on this
  // context key, so a build without the artifact never shows a command it
  // cannot run. Convert is NOT gated — it reports the absent converter, so
  // a user who looks for it learns why the build has none.
  const wasmHost = createWasmApiHost({
    paths: wasmApiPaths(context.extensionPath),
    exists: (p: string) => fs.existsSync(p),
    loadGlue: (p: string) => require(p),
    readBinary: (p: string) => fs.readFileSync(p),
  });
  vscode.commands.executeCommand('setContext', 'flatppl.mathExportAvailable',
    wasmHost.available());

  // One command per format. The document is rendered from the editor buffer
  // (unsaved edits included — the same text the math pane shows) with its
  // load_module dependencies read the way the visualizer reads them, and
  // written as `<stem>.<ext>` next to the source, asking before replacing an
  // existing file; an untitled or remote (URL) buffer has no "next to", so it
  // asks where. The result opens in the editor: the outputs are sources
  // (only the HTML is viewable as is, in a browser).
  async function runMathExportCommand(format: 'html' | 'tex' | 'typ') {
    const editor = vscode.window.activeTextEditor;
    if (!editor || !isFlatPPLDoc(editor.document)) {
      vscode.window.showInformationMessage('FlatPPL: open a .flatppl file to export its math.');
      return;
    }
    const doc = editor.document;
    const enginePath = enginePathOf(doc.uri) || 'model.flatppl';

    // Where the file goes: beside a workspace file; a save dialog otherwise.
    // A dialog already confirms a replacement itself, so a picked target
    // skips the command's own overwrite prompt.
    let baseUri = doc.uri;       // scheme + authority for the target (remote / WSL too)
    let target: string | null = null;
    if (doc.isUntitled || doc.uri.scheme === REMOTE_SCHEME || doc.uri.scheme === BUNDLE_SCHEME) {
      const folder = vscode.workspace.workspaceFolders && vscode.workspace.workspaceFolders[0];
      const picked = await vscode.window.showSaveDialog({
        defaultUri: folder ? vscode.Uri.joinPath(folder.uri, mathExportFileName(enginePath, format)) : undefined,
        saveLabel: 'Export',
      });
      if (!picked) return;
      baseUri = picked;
      target = picked.path;
    }
    const uriFor = (p: string) => baseUri.with({ path: p });

    try {
      const result = await vscode.window.withProgress(
        { location: vscode.ProgressLocation.Notification, title: 'FlatPPL: exporting math…' },
        async () => {
          const exportMath = await wasmHost.entry('export_math');
          return runMathExport({
            document: format,
            source: doc.getText(),
            path: enginePath,
            resolveBundle: () => bundleHost.resolve(doc.uri, doc.getText()),
            exportMath,
            target,
            exists: async (p: string) => {
              try { await vscode.workspace.fs.stat(uriFor(p)); return true; }
              catch (_e) { return false; }
            },
            confirmOverwrite: async (p: string) => {
              const pick = await vscode.window.showWarningMessage(
                'FlatPPL: ' + path.posix.basename(p) + ' already exists. Replace it?',
                { modal: true }, 'Replace');
              return pick === 'Replace';
            },
            write: async (p: string, text: string) => {
              await vscode.workspace.fs.writeFile(uriFor(p), Buffer.from(text, 'utf8'));
            },
          });
        });
      if (result.status === 'written') {
        await vscode.window.showTextDocument(uriFor(result.target), { preview: false });
      }
    } catch (e: any) {
      vscode.window.showErrorMessage('FlatPPL: math export failed — ' + ((e && e.message) || e));
    }
  }

  const exportMathHtmlCmd = vscode.commands.registerCommand(
    'flatppl.exportMathHtml', () => runMathExportCommand('html'));
  const exportMathLatexCmd = vscode.commands.registerCommand(
    'flatppl.exportMathLatex', () => runMathExportCommand('tex'));
  const exportMathTypstCmd = vscode.commands.registerCommand(
    'flatppl.exportMathTypst', () => runMathExportCommand('typ'));

  // --- Convert HS3 / pyhf to FlatPPL (flatppl-wasm-api `convert`) ---
  //
  // The source is the active editor when it holds JSON (unsaved edits
  // included), a file picker otherwise — so the command works with no
  // editor open. The importer comes from the file name (.hs3.json /
  // .pyhf.json, the gallery's rule) and is asked for when the name says
  // nothing. The result opens as an UNTITLED flatppl document beside the
  // source: converting is a suggestion the user reviews and names, not a
  // file the command writes for them.

  /** Whether a document can be a conversion input. A named importer wins;
   *  otherwise any JSON buffer, since the command can still ask. */
  function isConvertibleDoc(document: any): boolean {
    if (!document) return false;
    if (sourceFormatForPath(document.uri ? document.uri.path : '')) return true;
    const id = document.languageId;
    return id === 'json' || id === 'jsonc';
  }

  async function runConvertCommand() {
    if (!wasmHost.available()) {
      vscode.window.showErrorMessage('FlatPPL: converter not shipped in this build.');
      return;
    }

    // Where the JSON comes from: the active editor's buffer, or a file.
    const editor = vscode.window.activeTextEditor;
    let srcPath: string;
    let srcText: string;
    if (editor && isConvertibleDoc(editor.document)) {
      srcPath = enginePathOf(editor.document.uri) || editor.document.uri.path;
      srcText = editor.document.getText();
    } else {
      const picked = await vscode.window.showOpenDialog({
        canSelectMany: false,
        openLabel: 'Convert',
        filters: { 'HS3 / pyhf workspace': ['json', 'hs3', 'pyhf'] },
      });
      if (!picked || picked.length === 0) return;
      const uri = picked[0];
      srcPath = uri.path;
      try {
        srcText = Buffer.from(await vscode.workspace.fs.readFile(uri)).toString('utf8');
      } catch (e: any) {
        vscode.window.showErrorMessage(
          'FlatPPL: could not read ' + uri.path + ' — ' + ((e && e.message) || e));
        return;
      }
    }

    // The importer: the name decides, else the user does.
    let from = sourceFormatForPath(srcPath);
    if (!from) {
      const pick = await vscode.window.showQuickPick(
        SOURCE_FORMATS.map((f: string) => ({
          label: f,
          description: f === 'hs3'
            ? 'HS3 (HEP Statistics Serialization Standard) document'
            : 'pyhf JSON workspace',
        })),
        { title: 'FlatPPL: which format is ' + path.posix.basename(srcPath) + '?' });
      if (!pick) return;
      from = pick.label;
    }

    try {
      const convert = await wasmHost.entry('convert');
      const result = runConvert({ path: srcPath, source: srcText, from, convert });
      // Untitled: `language` sets the mode, so the buffer highlights and
      // gets diagnostics before it has ever been saved.
      const doc = await vscode.workspace.openTextDocument({
        language: 'flatppl', content: result.source,
      });
      await vscode.window.showTextDocument(doc, {
        viewColumn: vscode.ViewColumn.Beside, preview: false,
      });
      vscode.window.setStatusBarMessage(
        'FlatPPL: converted ' + path.posix.basename(srcPath) + ' → ' + result.name, 5000);
    } catch (e: any) {
      // The importer's own diagnostic, verbatim — it names the offending
      // modifier or spec construct, which a generic message would lose.
      vscode.window.showErrorMessage('FlatPPL: convert failed — ' + ((e && e.message) || e));
    }
  }

  const convertCmd = vscode.commands.registerCommand('flatppl.convert', runConvertCommand);

  // --- Live DAG update on cursor move ---

  let updateTimeout: any;
  let lastShownName = '';

  const selectionListener = vscode.window.onDidChangeTextEditorSelection((e: any) => {
    if (!FlatPPLPanel.currentPanel) return;
    if (!isFlatPPLDoc(e.textEditor.document)) return;

    // Only react to user-driven cursor moves (Keyboard / Mouse).
    // Programmatic edits — including the WorkspaceEdit applied by
    // the panel's persistPreset handler — emit selection-change
    // events with kind=Command or kind=undefined. Treating those
    // as cursor navigation here would push the cursor's current
    // binding back to the webview, overriding whatever node the
    // user was focused on in the visualizer (e.g. they clicked
    // Persist while viewing forward_kernel; without this gate,
    // focus jumps to wherever the editor cursor happened to be).
    const k = e.kind;
    const KIND = vscode.TextEditorSelectionChangeKind;
    if (k !== KIND.Keyboard && k !== KIND.Mouse) return;

    clearTimeout(updateTimeout);
    updateTimeout = setTimeout(() => {
      const { bindings } = getParsed(e.textEditor.document);
      const pos = e.selections[0].active;
      const binding = findBindingAtLine(bindings, pos.line, pos.character);
      if (binding && binding.name !== lastShownName) {
        lastShownName = binding.name;
        // Cursor-driven navigation: push onto the visualizer's
        // history so the user can step back through their path.
        showDAGForCursor(e.textEditor, /* pushHistory */ true);
      }
    }, 150);
  });

  // --- Re-parse on document change (for diagnostics + visualizer) ---

  let changePushTimeout: any;

  const changeListener = vscode.workspace.onDidChangeTextDocument((e: any) => {
    if (!isFlatPPLDoc(e.document)) return;
    getParsed(e.document);

    // Also push the updated source to the visualizer if it's open.
    // Without this, editing a binding's RHS doesn't refresh the
    // panel — the selection listener only fires on cursor moves and
    // gates on binding-name change, so RHS-only edits get missed.
    // Pass targetName=null so the webview keeps its current focus
    // (the user is editing the binding they're looking at; they
    // don't want their place reset).
    if (!FlatPPLPanel.currentPanel) return;
    const editor = vscode.window.activeTextEditor;
    if (!editor || editor.document !== e.document) return;
    clearTimeout(changePushTimeout);
    changePushTimeout = setTimeout(() => {
      FlatPPLPanel.currentPanel.updateSource(
        editor.document.getText(), null, editor.document.uri, /* pushHistory */ false);
    }, 200);
  });

  // --- Parse on open ---

  const openListener = vscode.workspace.onDidOpenTextDocument((doc: any) => {
    if (isFlatPPLDoc(doc)) {
      getParsed(doc);
      void feedUrlSourcesForDoc(doc);
    }
  });

  // Re-feed URL sources on save — a natural re-sync point (the user may have
  // edited a load_module URL, or populated the cache meanwhile), at a far lower
  // frequency than keystrokes, so no debounce is needed.
  const saveListener = vscode.workspace.onDidSaveTextDocument((doc: any) => {
    if (isFlatPPLDoc(doc)) void feedUrlSourcesForDoc(doc);
  });

  // --- Go-to-definition ---

  const defImpl = {
    provideDefinition(document: any, position: any) {
      const { bindings } = parsedFor(document);
      const wordRange = document.getWordRangeAtPosition(position);
      if (!wordRange) return null;
      const word = document.getText(wordRange);
      const binding = bindings.get(word);
      if (!binding) return null;
      return new vscode.Location(document.uri,
        new vscode.Position(binding.nameLoc.start.line, binding.nameLoc.start.col));
    }
  };
  const defProvider = vscode.languages.registerDefinitionProvider(
    [...FLATPPL_LANGS], defImpl);

  // --- Hover ---

  const hoverImpl = {
    provideHover(document: any, position: any) {
      const { bindings } = parsedFor(document);
      const wordRange = document.getWordRangeAtPosition(position);
      if (!wordRange) return null;
      const word = document.getText(wordRange);
      const binding = bindings.get(word);
      if (!binding) return null;

      const phaseStr = binding.phase ? `, phase: *${binding.phase}*` : '';
      const lines = [
        `**${binding.name}** \u2014 *${binding.type}*${phaseStr}`,
        '```flatppl',
        `${binding.name} = ${binding.rhs}`,
        '```',
      ];
      if (binding.deps.length > 0) {
        lines.push(`Dependencies: ${binding.deps.join(', ')}`);
      }
      // Doc-comment (spec \u00a704 \u00a7sec:documentation; surface form per
      // \u00a705). Surfaced below the existing type/phase/RHS/deps block.
      // Markdown (`md`) renders natively in the hover popup. Typst
      // (`typ`) and any future non-Markdown markup fall back to a
      // fenced code block tagged with the canonical language id
      // (`typst` for Typst), so installed extensions like Tinymist
      // can syntax-highlight via the standard fenced-code path. VS
      // Code has no built-in Typst renderer; without a Typst
      // extension the code block falls back to plain monospace,
      // which still reads cleanly.
      if (binding.node && binding.node.doc
          && binding.node.doc.lines && binding.node.doc.lines.length > 0) {
        const doc = binding.node.doc;
        lines.push('');
        lines.push('---');
        if (doc.markup === 'md') {
          // Math fallback: VS Code's hover MarkdownString renderer
          // strips MathML, and rendering math as SVG images would
          // need a heavyweight MathJax pipeline. Instead we keep
          // the LaTeX source visible by replacing math regions
          // with CommonMark inline-code / fenced ```math``` blocks
          // — see src/math.ts. Users still see what the math is;
          // the DAG-view tooltip renders the real thing.
          lines.push(replaceMathWithCodeFallback(doc.lines.join('\n')));
        } else {
          const langId = doc.markup === 'typ' ? 'typst' : doc.markup;
          lines.push('```' + langId);
          lines.push(doc.lines.join('\n'));
          lines.push('```');
        }
      }
      const md = new vscode.MarkdownString(lines.join('\n'));
      // Intentionally NOT trusted: the doc-comment text is attacker-controlled
      // (.flatppl / embedded blocks), and a trusted MarkdownString would let a
      // crafted `[x](command:…)` / `javascript:` link execute in the extension
      // host on hover+click. The hover content (bold, fenced code, math
      // fallback) renders fine untrusted. See test/hover-untrusted.test.js.
      return new vscode.Hover(md, wordRange);
    }
  };
  const hoverProvider = vscode.languages.registerHoverProvider(
    [...FLATPPL_LANGS], hoverImpl);

  // --- Document symbols (outline) ---

  const symbolImpl = {
    provideDocumentSymbols(document: any) {
      const { symbols } = parsedFor(document);
      const kindMap: Record<string, any> = {
        Variable: vscode.SymbolKind.Variable,
        Function: vscode.SymbolKind.Function,
        Constant: vscode.SymbolKind.Constant,
        Module: vscode.SymbolKind.Module,
      };
      return symbols.map((s: any) => new vscode.DocumentSymbol(
        s.name,
        s.type,
        kindMap[s.kind] || vscode.SymbolKind.Variable,
        new vscode.Range(s.loc.start.line, s.loc.start.col, s.loc.end.line, s.loc.end.col),
        new vscode.Range(s.nameLoc.start.line, s.nameLoc.start.col, s.nameLoc.end.line, s.nameLoc.end.col),
      ));
    }
  };
  const symbolProvider = vscode.languages.registerDocumentSymbolProvider(
    [...FLATPPL_LANGS], symbolImpl);

  // --- Completion provider ---

  // Snippets for built-in distributions: typing the name and accepting the
  // suggestion drops in a placeholder list of standard parameters.
  const DIST_SNIPPETS: Record<string, string> = {
    Normal: 'Normal(mu = ${1:0.0}, sigma = ${2:1.0})',
    Exponential: 'Exponential(rate = ${1:1.0})',
    Uniform: 'Uniform(support = ${1:reals})',
    LogNormal: 'LogNormal(mu = ${1:0.0}, sigma = ${2:1.0})',
    Cauchy: 'Cauchy(location = ${1:0.0}, scale = ${2:1.0})',
    StudentT: 'StudentT(nu = ${1:1.0})',
    Logistic: 'Logistic(mu = ${1:0.0}, s = ${2:1.0})',
    Gamma: 'Gamma(shape = ${1:1.0}, rate = ${2:1.0})',
    InverseGamma: 'InverseGamma(shape = ${1:1.0}, scale = ${2:1.0})',
    Beta: 'Beta(alpha = ${1:1.0}, beta = ${2:1.0})',
    Weibull: 'Weibull(shape = ${1:1.0}, scale = ${2:1.0})',
    Rayleigh: 'Rayleigh(scale = ${1:1.0})',
    Bernoulli: 'Bernoulli(p = ${1:0.5})',
    Categorical: 'Categorical(p = ${1:[0.5, 0.5]})',
    Binomial: 'Binomial(n = ${1:1}, p = ${2:0.5})',
    Poisson: 'Poisson(rate = ${1:1.0})',
    GeneralizedNormal: 'GeneralizedNormal(mean = ${1:0.0}, alpha = ${2:1.0}, beta = ${3:2.0})',
    MvNormal: 'MvNormal(mu = ${1}, cov = ${2})',
    Dirichlet: 'Dirichlet(alpha = ${1})',
    Multinomial: 'Multinomial(n = ${1}, p = ${2})',
    Wishart: 'Wishart(nu = ${1}, scale = ${2})',
    InverseWishart: 'InverseWishart(nu = ${1}, scale = ${2})',
    LKJ: 'LKJ(n = ${1}, eta = ${2:1.0})',
    LKJCholesky: 'LKJCholesky(n = ${1}, eta = ${2:1.0})',
    PoissonProcess: 'PoissonProcess(${1:intensity})',
    BinnedPoissonProcess: 'BinnedPoissonProcess(${1:bins}, ${2:intensity})',
    Lebesgue: 'Lebesgue(support = ${1:reals})',
    Counting: 'Counting(support = ${1:integers})',
    Dirac: 'Dirac(value = ${1})',
  };

  // Snippets for special operations — drop in a body placeholder.
  const SPECIAL_SNIPPETS: Record<string, string> = {
    elementof: 'elementof(${1:reals})',
    external: 'external(${1:reals})',
    draw: 'draw(${1})',
    lawof: 'lawof(${1})',
    functionof: 'functionof(${1})',
    kernelof: 'kernelof(${1})',
    fn: 'fn(${1})',
    record: 'record(${1})',
    likelihoodof: 'likelihoodof(${1:kernel}, ${2:data})',
    bayesupdate: 'bayesupdate(${1:L}, ${2:prior})',
    disintegrate: 'disintegrate(${1:["field"]}, ${2:joint_model})',
    load_module: 'load_module("${1:path.flatppl}")',
    standard_module: 'standard_module("${1:name}", "${2:0.1}")',
  };

  // Snippets for ordinary built-in functions whose keyword form is the one worth
  // offering. `load_data` moved here from SPECIAL_SNIPPETS with spec PR
  // flatppl/flatppl-design#110, which reclassified it as an ordinary builtin;
  // the completion is now a function rather than a keyword, and the snippet has
  // to be applied in the BUILTIN_FUNCTIONS loop to survive that move.
  const FUNCTION_SNIPPETS: Record<string, string> = {
    load_data: 'load_data(source = "${1:path}", valueset = ${2:reals})',
  };

  function makeBuiltinCompletions() {
    const items: any[] = [];

    // Special forms
    for (const name of builtins.SPECIAL_OPERATIONS) {
      const item = new vscode.CompletionItem(name, vscode.CompletionItemKind.Keyword);
      const snippet = SPECIAL_SNIPPETS[name];
      if (snippet) {
        item.insertText = new vscode.SnippetString(snippet);
      }
      item.detail = 'special operation';
      items.push(item);
    }

    // Distributions
    for (const name of builtins.DISTRIBUTIONS) {
      const item = new vscode.CompletionItem(name, vscode.CompletionItemKind.Class);
      const snippet = DIST_SNIPPETS[name];
      if (snippet) item.insertText = new vscode.SnippetString(snippet);
      item.detail = 'distribution';
      items.push(item);
    }

    // Measure operations
    for (const name of builtins.MEASURE_OPS) {
      const item = new vscode.CompletionItem(name, vscode.CompletionItemKind.Function);
      item.detail = 'measure operation';
      items.push(item);
    }

    // Built-in functions
    for (const name of builtins.BUILTIN_FUNCTIONS) {
      const item = new vscode.CompletionItem(name, vscode.CompletionItemKind.Function);
      const snippet = FUNCTION_SNIPPETS[name];
      if (snippet) item.insertText = new vscode.SnippetString(snippet);
      item.detail = 'built-in function';
      items.push(item);
    }

    // Set constructors
    for (const name of builtins.SET_CONSTRUCTORS) {
      const item = new vscode.CompletionItem(name, vscode.CompletionItemKind.Function);
      item.detail = 'set constructor';
      items.push(item);
    }

    // Predefined sets
    for (const name of builtins.SETS) {
      const item = new vscode.CompletionItem(name, vscode.CompletionItemKind.Constant);
      item.detail = 'set';
      items.push(item);
    }

    // Constants
    for (const name of builtins.CONSTANTS) {
      const item = new vscode.CompletionItem(name, vscode.CompletionItemKind.Constant);
      item.detail = 'constant';
      items.push(item);
    }

    // Reserved names
    for (const name of builtins.RESERVED_NAMES) {
      const item = new vscode.CompletionItem(name, vscode.CompletionItemKind.Module);
      item.detail = 'reserved module';
      items.push(item);
    }

    return items;
  }

  const builtinCompletions = makeBuiltinCompletions();

  const completionImpl = {
    provideCompletionItems(document: any, position: any) {
      const { bindings } = parsedFor(document);
      const items = [...builtinCompletions];

      // Add user-defined names from this document
      for (const b of bindings.values()) {
        const item = new vscode.CompletionItem(b.name, vscode.CompletionItemKind.Variable);
        item.detail = b.type;
        if (b.rhs) {
          item.documentation = new vscode.MarkdownString('```flatppl\n' + b.name + ' = ' + b.rhs + '\n```');
        }
        items.push(item);
      }

      return items;
    }
  };
  const completionProvider = vscode.languages.registerCompletionItemProvider(
    [...FLATPPL_LANGS], completionImpl);

  // --- Rename provider (F2) ---

  function locToRange(loc: any) {
    return new vscode.Range(
      loc.start.line, loc.start.col,
      loc.end.line, loc.end.col
    );
  }

  const renameImpl = {
    prepareRename(document: any, position: any) {
      const { ast, bindings } = parsedFor(document);
      const plan = planRename(ast, bindings, position.line, position.character);
      if (!plan) {
        // Throw to give VS Code a clear "not renameable" signal.
        throw new Error("This element cannot be renamed");
      }
      return {
        range: locToRange(plan.targetLoc),
        placeholder: plan.kind === 'placeholder'
          ? '_' + plan.oldName + '_'
          : plan.oldName,
      };
    },

    provideRenameEdits(document: any, position: any, newName: any) {
      const { ast, bindings } = parsedFor(document);
      const plan = planRename(ast, bindings, position.line, position.character);
      if (!plan) return null;

      // Validate new name based on rename kind.
      if (plan.kind === 'binding') {
        if (!isValidBindingName(newName)) {
          throw new Error(`'${newName}' is not a valid binding name`);
        }
        // Reject conflicts with existing bindings (except the one being renamed).
        if (newName !== plan.oldName && bindings.has(newName)) {
          throw new Error(`Name '${newName}' is already defined`);
        }
        // Reject built-in shadowing? Spec allows it ("built-ins are shadowable"),
        // so we don't block it here — the user is intentionally shadowing.
      } else if (plan.kind === 'placeholder') {
        if (!isValidPlaceholderText(newName)) {
          throw new Error(`'${newName}' is not a valid placeholder (must look like _name_)`);
        }
      }

      const edit = new vscode.WorkspaceEdit();
      const replaceText = newName; // already includes underscores for placeholder case
      for (const loc of plan.locs) {
        edit.replace(document.uri, locToRange(loc), replaceText);
      }
      return edit;
    }
  };
  const renameProvider = vscode.languages.registerRenameProvider(
    [...FLATPPL_LANGS], renameImpl);

  // --- Find All References (Shift+F12) ---

  const referenceImpl = {
    provideReferences(document: any, position: any, refContext: any) {
      const { ast, bindings } = parsedFor(document);
      const plan = planRename(ast, bindings, position.line, position.character);
      if (!plan) return null;
      // For binding renames, locs[0] is the LHS definition and the rest are
      // references. Honour includeDeclaration accordingly.
      let locs = plan.locs;
      if (plan.kind === 'binding' && refContext && refContext.includeDeclaration === false) {
        locs = locs.slice(1);
      }
      return locs.map((loc: any) => new vscode.Location(document.uri, locToRange(loc)));
    }
  };
  const referenceProvider = vscode.languages.registerReferenceProvider(
    [...FLATPPL_LANGS], referenceImpl);

  // --- Document Highlight (auto, when cursor is on an identifier) ---

  const highlightImpl = {
    provideDocumentHighlights(document: any, position: any) {
      const { ast, bindings } = parsedFor(document);
      const plan = planRename(ast, bindings, position.line, position.character);
      if (!plan) return null;
      return plan.locs.map((loc: any, i: any) => {
        // For bindings: first loc is the LHS definition (Write); rest are refs (Read).
        // For placeholders: all are textually equivalent (Text).
        let kind = vscode.DocumentHighlightKind.Text;
        if (plan.kind === 'binding') {
          kind = (i === 0)
            ? vscode.DocumentHighlightKind.Write
            : vscode.DocumentHighlightKind.Read;
        }
        return new vscode.DocumentHighlight(locToRange(loc), kind);
      });
    }
  };
  const highlightProvider = vscode.languages.registerDocumentHighlightProvider(
    [...FLATPPL_LANGS], highlightImpl);

  // --- Selection Range (Shift+Alt+→ to expand selection) ---

  const selectionRangeImpl = {
    provideSelectionRanges(document: any, positions: any) {
      const { ast } = parsedFor(document);
      return positions.map((pos: any) => {
        const ranges = findEnclosingRanges(ast, pos.line, pos.character);
        if (ranges.length === 0) {
          // Fall back to the word range so VS Code's default still works.
          const wordRange = document.getWordRangeAtPosition(pos);
          return wordRange ? new vscode.SelectionRange(wordRange) : null;
        }
        // Build a parent chain from outermost down to innermost.
        let current = null;
        for (let i = ranges.length - 1; i >= 0; i--) {
          current = new vscode.SelectionRange(locToRange(ranges[i]), current);
        }
        return current;
      }).filter(Boolean);
    }
  };
  const selectionRangeProvider = vscode.languages.registerSelectionRangeProvider(
    [...FLATPPL_LANGS], selectionRangeImpl);

  // --- Clean up diagnostics on close ---

  const closeListener = vscode.workspace.onDidCloseTextDocument((doc: any) => {
    diagCollection.delete(doc.uri);
  });

  // Parse any already-open FlatPPL documents
  for (const doc of vscode.workspace.textDocuments) {
    if (isFlatPPLDoc(doc)) getParsed(doc);
  }

  // Push configuration changes to a live panel. Filter to our own
  // namespace so unrelated settings don't trigger a webview round-trip.
  const configListener = vscode.workspace.onDidChangeConfiguration((e: any) => {
    if (!e.affectsConfiguration('flatppl.visualization')) return;
    if (FlatPPLPanel.currentPanel) {
      FlatPPLPanel.currentPanel.updateConfig(readVisualizationConfig());
    }
  });

  context.subscriptions.push(
    showDagCmd, showModuleCmd, activateEmbeddedCmd, deactivateEmbeddedCmd,
    downloadDepsCmd, updateDepsCmd,
    exportMathHtmlCmd, exportMathLatexCmd, exportMathTypstCmd, convertCmd,
    selectionListener, changeListener, openListener, saveListener, closeListener,
    defProvider, hoverProvider, symbolProvider, completionProvider,
    renameProvider, referenceProvider, highlightProvider, selectionRangeProvider,
    configListener,
  );
}

function deactivate(): Thenable<void> | undefined {
  return lspManager?.stop();
}

module.exports = { activate, deactivate };
