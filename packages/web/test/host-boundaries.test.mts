import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire, stripTypeScriptTypes } from 'node:module';
import vm from 'node:vm';
import { build } from 'esbuild';
import * as fileTypes from '../src/file-types.mts';

const require = createRequire(import.meta.url);
const engine = require('../../engine/index.ts');

function runSource(name: string, globals: vm.Context) {
  const file = new URL('../src/' + name + '.ts', import.meta.url);
  vm.runInNewContext(stripTypeScriptTypes(readFileSync(file, 'utf8')), globals, { filename: file.pathname });
}

let shareHostSource: Promise<string> | undefined;
/** Stub only the codec boundary; exercise the bundled app's actual import flow. */
async function appWithShareCodec() {
  shareHostSource ||= build({
    entryPoints: [new URL('../src/app.ts', import.meta.url).pathname],
    bundle: true, platform: 'browser', format: 'iife', write: false,
    plugins: [{ name: 'share-codec-boundary', setup(builder) {
      builder.onResolve({ filter: /^\.\/share-codec\.js$/ }, () => ({ path: 'share-codec', namespace: 'host-test' }));
      builder.onLoad({ filter: /.*/, namespace: 'host-test' }, () => ({ contents:
        'export function createShareCodec() { return { decode: globalThis.decodeShared, encode: globalThis.encodeShared, dispose() {} }; }'
        + 'export function makeShareLinks() { return { url: "https://playground.example/#share=snapshot" }; }'
        + 'export async function createShareQr() { return null; }',
      }));
    } }],
  }).then(result => result.outputFiles[0].text);
  return shareHostSource;
}

/** Run asynchronous edits without wall-clock sleeps or changing their ordering. */
function manualTimers() {
  let next = 0;
  const pending = new Map<number, { fn(): void; delay: number }>();
  return {
    setTimeout(fn: () => void, delay: number) { const id = ++next; pending.set(id, { fn, delay }); return id; },
    clearTimeout(id: number) { pending.delete(id); },
    debounce() {
      const job = [...pending].find(([, task]) => task.delay === 250);
      assert.ok(job, 'an editor debounce is pending');
      pending.delete(job[0]);
      return job[1].fn();
    },
  };
}

type Route = { model?: string | null; target?: string | null; share?: string };
type Drafts = Record<string, string>;
type Load = { drafts?: Drafts; strict?: boolean };
type Bundle = { primarySource: string; sources: Drafts };
type Diagnostics = { severity: string; message: string }[];
type Revision = { epoch: string; textRev: number };
type SourceState = Revision & { text: string; path: string; readOnly?: boolean; view?: unknown };
interface SourceWindow {
  state(): SourceState;
  receiveEdit(text: string, path: Route['model'], rev: Revision | null): void;
  save(): void;
  detach(send: (type: string, body: SourceState) => void): SourceState;
  redock(state: SourceState): void;
}
type RenderOptions = { path: string; preview?: boolean; run(): void; bundleSources: Drafts };
interface GalleryOptions {
  editable?: boolean;
  store?: { has(path: string): boolean; getSource(path: string): string | undefined };
  bundles?: object;
  ephemeral?: object;
  initial?: Route;
  sidebar?: boolean;
  manifest?: { entries: { path: string; doc?: string }[] };
  localStorage?: ReturnType<typeof storage>;
  loadManifest?(): Promise<unknown>;
  loadBundle?(path: string, override: string | undefined, options: Load): Promise<Bundle>;
  readBytes?(path: string, drafts: Drafts): Promise<Uint8Array>;
  decodeShare?(token: string): Promise<{ archive: Uint8Array; model: string | null; target: string | null; link: string }>;
  encodeShare?(bytes: Uint8Array): Promise<{ link: string; qr: string | null }>;
  timers?: ReturnType<typeof manualTimers>;
  remoteSource?: boolean;
  sourceDiagnosticsFor?(text: string, context: RenderOptions): unknown;
}

type Listener = (event?: { currentTarget: ElementStub; preventDefault(): void }) => void;
interface ElementStub {
  tagName: string;
  children: ElementStub[];
  dataset: Record<string, string>;
  attributes: Record<string, string>;
  handlers: Record<string, Listener>;
  parentElement?: ElementStub;
  className: string;
  classList?: { add(name: string): void; remove(name: string): void; contains(name: string): boolean };
  style: { setProperty(): void };
  scrollTop: number;
  value: string;
  textContent?: string;
  download?: string;
  open?: boolean;
  onclick?: Listener;
  click(): void;
  focus(): void;
  showModal(): void;
  close(): void;
  setAttribute(name: string, value: string): void;
  getAttribute(name: string): string;
  addEventListener(name: string, fn: Listener): void;
  appendChild(child: ElementStub): ElementStub;
  append(...children: ElementStub[]): void;
  insertBefore(child: ElementStub, reference: ElementStub): void;
  contains(node: ElementStub): boolean;
  matches(selector: string): boolean;
  closest(selector: string): ElementStub | undefined;
  querySelectorAll(selector: string): ElementStub[];
  querySelector(selector: string): ElementStub;
  remove(): void;
  scrollIntoView(): void;
}

/** Boot the real gallery over an inert editor and pane, then drive its router. */
async function gallery({ editable = false, store, bundles, ephemeral, initial = { model: null }, sidebar = false,
  manifest = { entries: [] }, localStorage = storage(), loadManifest, loadBundle, readBytes, decodeShare, encodeShare, timers,
  remoteSource = false, sourceDiagnosticsFor }: GalleryOptions = {}) {
  // remoteSource: the pane-breakout seam. A stand-in pane owner captures the
  // app's source-window side, and detachSource() swaps the editor for the
  // real remote-editor proxy; edits, Save and source() then go through it.
  let sourceWindow!: SourceWindow, detached = false;
  const sourceMessages: [string, SourceState][] = [];
  type Editor = { onChange(text: string): void; onSave(): void; lintBundle(text: string): Promise<Bundle | Diagnostics | null> };
  let boot!: () => Promise<void>, onChange!: (state: Route) => Promise<void>;
  let editorOptions!: Editor, beforeUnload!: (event: { preventDefault(): void }) => void;
  let source = '', download!: Blob, readOnly = true, language: string, downloadName: string;
  let route = initial;
  const requests: (PromiseWithResolvers<Bundle> & { path: string; options: Load })[] = [];
  const renders: { text: string; target: string | null; path: string; opts: RenderOptions }[] = [];
  const elements = new Map<string, vm.Context>();
  for (const id of ['edit-toggle', 'save-btn', 'retry-save-btn', 'download-btn', 'delete-btn', 'share-btn', 'source-status', 'save-error', 'save-error-message']) {
    elements.set(id, { hidden: false, textContent: '', handlers: {} as Record<string, Listener>, attributes: {} as Record<string, string>,
      setAttribute(key: string, value: string) { this.attributes[key] = value; }, addEventListener(name: string, fn: Listener) { this.handlers[name] = fn; },
    });
  }
  const document: vm.Context = {
    readyState: 'loading', title: '', baseURI: 'https://playground.example/',
    addEventListener(name: string, fn: typeof boot) { if (name === 'DOMContentLoaded') boot = fn; },
    getElementById(id: string) { return id === 'source-editor' ? {} : elements.get(id) || null; },
    createElement() { return { click() {}, setAttribute() {}, style: {} }; },
    body: { appendChild() {}, removeChild() {} },
  };
  if (sidebar || encodeShare) mountSidebar(document, elements);
  const create = document.createElement;
  document.createElement = (tag: string) => {
    const node = create(tag);
    if (tag === 'a') {
      const click = node.click;
      node.click = () => node.download ? downloadName = node.download : click.call(node);
    }
    return node;
  };
  const window: vm.Context = {
    localStorage,
    prompt: (_message: string, value: string) => value,
    confirm: () => true,
    FlatPPLEngine: engine,
    FlatPPLFileTypes: fileTypes,
    __FLATPPL_CONFIG__: { allowEdit: editable },
    FlatPPLWebUserStore: store,
    FlatPPLWebBundles: bundles,
    FlatPPLWebEphemeral: ephemeral,
    addEventListener(name: string, fn: typeof beforeUnload) { if (name === 'beforeunload') beforeUnload = fn; },
    FlatPPLViewer: { mount() {} },
    FlatPPLWebManifest: { load: loadManifest || (async () => manifest) },
    FlatPPLWebResolver: { readBytes: readBytes || (async (path: string, drafts: Drafts = {}) => {
      const text = drafts[path] ?? store?.getSource(path);
      if (text === undefined) throw new Error('No test source for ' + path);
      return new TextEncoder().encode(text);
    }), resolveBundle(path: string, override?: string, options: Load = {}) {
      if (loadBundle) return loadBundle(path, override, options);
      if (store?.has(path)) return Promise.resolve({ primarySource: override ?? store.getSource(path), sources: {} });
      const pending = Promise.withResolvers<Bundle>();
      requests.push({ path, options, ...pending });
      return pending.promise.then(bundle => ({ ...bundle, primaryPath: path,
        primarySource: override ?? options.drafts?.[path] ?? bundle.primarySource }));
    } },
    FlatPPLWebRouter: {
      parseHash: () => route,
      serialize: (state: Route) => JSON.stringify(state),
      onChange(fn: typeof onChange) { onChange = fn; },
      emitInitial() {},
      navigateTo(state: Route) { route = state; return onChange(state); },
    },
    FlatPPLWebEditor: { mountEditor: (_container: unknown, opts: Editor) => {
      editorOptions = opts;
      return { setSource(text: string) { source = text; }, getSource: () => source, setReadOnly(value: boolean) { readOnly = value; },
        setLanguage(value: string) { language = value; } };
    } },
    FlatPPLWebSurfaces: { typeForPath: fileTypes.typeForPath, createPaneController: () => ({
      mountCurrent() {},
      viewerHandle: () => ({ sourceDiagnosticsFor }),
      update(text: string, target: string | null, opts: RenderOptions) { renders.push({ text, target, path: opts?.path, opts }); },
    }) },
    queueMicrotask,
  };
  if (remoteSource) {
    runSource('remote-editor', { window });
    window.FlatPPLPaneOwner = { install(opts: { source: SourceWindow }) {
      sourceWindow = opts.source;
      return { detach() {}, redock() {}, selected() {}, detached: () => [] };
    } };
  }
  const globals = { window, document, location: { hash: '' }, console: { error() {}, warn() {} },
    setTimeout: timers?.setTimeout || setTimeout, clearTimeout: timers?.clearTimeout || clearTimeout, Blob, TextDecoder, TextEncoder,
    URL: { createObjectURL(blob: Blob) { download = blob; return 'blob:test'; }, revokeObjectURL() {} },
    decodeShared: decodeShare,
    encodeShared: encodeShare,
  };
  if (decodeShare || encodeShare) vm.runInNewContext(await appWithShareCodec(), globals);
  else runSource('app', globals);
  await boot();
  /** The revision a window in step with the stand-in gives its next edit. */
  function nextRevision() { const { epoch, textRev } = sourceWindow.state(); return { epoch, textRev: textRev + 1 }; }
  return {
    requests, renders, document, elements,
    source: () => (detached ? sourceWindow.state().text : source),
    lint: (text: string) => editorOptions.lintBundle(text),
    route: () => ({ ...route }),
    flush: () => new Promise(resolve => setImmediate(resolve)),
    readOnly: () => readOnly,
    language: () => language,
    edit(text: string, path = route.model, at = detached ? nextRevision() : null) {
      if (detached) { sourceWindow.receiveEdit(text, path, at); return; }
      source = text; editorOptions.onChange(text);
    },
    toggleEdit() { elements.get('edit-toggle')!.handlers.click(); },
    save() { if (detached) sourceWindow.save(); else editorOptions.onSave(); },
    /** Move the source editor to its own window; returns the handover. */
    detachSource() {
      assert.ok(sourceWindow, 'the app passed its source-window side to the pane owner');
      detached = true;
      return sourceWindow.detach((type, body) => sourceMessages.push([type, structuredClone(body)]));
    },
    nextRevision,
    /** Bring the source editor back with the window's last text and view. */
    redockSource(state: SourceState) { detached = false; sourceWindow.redock(state); },
    localSource: () => source,
    status: () => elements.get('source-status')!.textContent,
    sourceMessages,
    async download() { await elements.get('download-btn')!.handlers.click(); return download.text(); },
    async downloadBytes() { await elements.get('download-btn')!.handlers.click(); return new Uint8Array(await download.arrayBuffer()); },
    downloaded: async () => ({ name: downloadName, bytes: new Uint8Array(await download.arrayBuffer()) }),
    delete: () => elements.get('delete-btn')!.handlers.click(),
    share: () => elements.get('share-btn')!.handlers.click(),
    warnsOnUnload() { let warned = false; beforeUnload({ preventDefault() { warned = true; } }); return warned; },
    navigate(state: Route) { route = state; return onChange(state); },
  };
}

/** Model the native DOM used by the real sidebar. Browser QA covers layout,
 * keyboard defaults, and touch behavior rather than mocking those here. */
function mountSidebar(document: vm.Context, elements: Map<string, vm.Context>) {
  function element(tag: string) {
    const el: ElementStub = { tagName: tag, children: [], dataset: {}, className: '', attributes: {}, handlers: {},
      style: { setProperty() {} }, scrollTop: 0, value: '',
      setAttribute(key, value) { this.attributes[key] = value; },
      getAttribute(key) { return key === 'data-key' ? this.dataset.key : this.attributes[key]; },
      addEventListener(key, fn) { this.handlers[key] = fn; },
      appendChild(child) { child.parentElement = this; this.children.push(child); return child; },
      append(...children) { children.forEach(child => this.appendChild(child)); },
      insertBefore(child, reference) {
        child.parentElement = this;
        this.children.splice(this.children.indexOf(reference), 0, child);
      },
      remove() { this.parentElement!.children = this.parentElement!.children.filter(child => child !== this); },
      showModal() { this.open = true; },
      close() { this.open = false; this.handlers.close?.(); },
      contains(node) { return node === this || this.children.some(child => child.contains(node)); },
      matches(selector) {
        return selector.split(',').some(part => {
          const s = part.trim();
          return s.startsWith('.') ? this.className.split(' ').includes(s.slice(1)) : this.tagName === s;
        });
      },
      closest(selector) { return this.matches(selector) ? this : this.parentElement?.closest(selector); },
      querySelectorAll(selector) {
        return this.children.flatMap(child => [...(child.matches(selector) ? [child] : []), ...child.querySelectorAll(selector)]);
      },
      querySelector(selector) { return this.querySelectorAll(selector)[0] || null; },
      focus() { document.activeElement = this; },
      click() { this.focus(); return this.onclick?.() ?? this.handlers.click?.({ currentTarget: this, preventDefault() {} }); },
      scrollIntoView() {},
    };
    el.classList = {
      add(name) { el.className += ' ' + name; },
      remove(name) { el.className = el.className.split(' ').filter(x => x !== name).join(' '); },
      contains(name) { return el.className.split(' ').includes(name); },
    };
    Object.defineProperty(el, 'innerHTML', { set() { this.children = []; } });
    return el;
  }
  document.createElement = element;
  document.body = element('body');
  elements.set('file-tree', element('div'));
  elements.set('file-filter', element('input'));
}

const collectionManifest = {
  collections: [{ path: 'examples', title: 'Examples' }, { path: 'posteriordb', title: 'PosteriorDB' }],
  entries: ['examples/model.flatppl', 'posteriordb/group/nested/model.flatppl', 'posteriordb/group/notes.md']
    .map(path => ({ path, title: path.split('/').at(-1) })),
};

function sidebar(g: Awaited<ReturnType<typeof gallery>>) {
  const tree = g.elements.get('file-tree') as ElementStub;
  return {
    folder: (key: string) => tree.querySelectorAll('button').find(button => button.dataset.folder === key)!,
    paths: () => tree.querySelectorAll('a').map(link => link.dataset.path),
    filter(query: string) { const input = g.elements.get('file-filter')!; input.value = query; input.handlers.input(); },
  };
}

test('the homepage restores edit mode and loads examples with the bundle store enabled', async () => {
  const window: vm.Context = { FlatPPLEngine: engine };
  runSource('bundle-store', { window, console: { warn() {} } });
  const ls = storage();
  ls.setItem('flatppl-web-edit-on', '1');
  const g = await gallery({ editable: true, sidebar: true, manifest: collectionManifest,
    localStorage: ls, bundles: window.FlatPPLWebBundles });
  await g.navigate({ model: null });
  assert.deepEqual(sidebar(g).paths(), ['examples/model.flatppl']);
  const selected = g.navigate({ model: 'examples/model.flatppl' });
  g.requests[0].resolve({ primarySource: 'x = 1', sources: {} });
  await selected;
  assert.equal(g.source(), 'x = 1');
});

test('nested sidebar search keeps folder counts, focus, and normal expansion choices', async () => {
  const ls = storage();
  const g = await gallery({ sidebar: true, manifest: collectionManifest, localStorage: ls });
  await g.navigate({ model: null });
  const tree = sidebar(g);
  assert.deepEqual(tree.paths(), ['examples/model.flatppl']);
  tree.folder('posteriordb').click();
  assert.equal(tree.folder('posteriordb/group').getAttribute('aria-expanded'), 'false');
  assert.equal(g.document.activeElement.dataset.folder, 'posteriordb');
  const normal = ls.getItem('flatppl-web:folder-open');
  tree.filter('model');
  assert.deepEqual(tree.paths(), ['examples/model.flatppl', 'posteriordb/group/nested/model.flatppl']);
  assert.equal(tree.folder('posteriordb').children.at(-1)!.textContent, '1');
  tree.folder('posteriordb/group').click();
  tree.filter('PosteriorDB');
  assert.deepEqual(tree.paths(), ['posteriordb/group/nested/model.flatppl', 'posteriordb/group/notes.md']);
  const selected = g.navigate({ model: 'posteriordb/group/nested/model.flatppl' });
  g.requests[0].resolve({ primarySource: 'x = 2', sources: {} });
  await selected;
  tree.filter('');
  assert.equal(ls.getItem('flatppl-web:folder-open'), normal);
  assert.equal(tree.folder('posteriordb/group').getAttribute('aria-expanded'), 'false');
  const reloaded = await gallery({ sidebar: true, manifest: collectionManifest, localStorage: ls });
  await reloaded.navigate({ model: null });
  assert.equal(sidebar(reloaded).folder('posteriordb').getAttribute('aria-expanded'), 'true');
  ls.fail = () => true;
  sidebar(reloaded).folder('posteriordb').click();
  assert.equal(sidebar(reloaded).folder('posteriordb').getAttribute('aria-expanded'), 'false');
});

test('nested navigation reveals ancestors and keeps equal-basename drafts distinct', async () => {
  const g = await gallery({ sidebar: true, manifest: collectionManifest, editable: true });
  const tree = sidebar(g);
  const firstPath = collectionManifest.entries[0].path;
  const secondPath = collectionManifest.entries[1].path;
  const first = g.navigate({ model: firstPath });
  g.requests[0].resolve({ primarySource: 'x = 1', sources: {} });
  await first;
  g.toggleEdit();
  g.edit('x = 42');
  tree.filter('examples');
  const second = g.navigate({ model: secondPath });
  g.requests[1].resolve({ primarySource: 'x = 2', sources: {} });
  await second;
  assert.equal(g.source(), 'x = 2');
  assert.equal(g.elements.get('file-filter')!.value, '');
  for (const key of ['posteriordb', 'posteriordb/group', 'posteriordb/group/nested']) {
    assert.equal(tree.folder(key).getAttribute('aria-expanded'), 'true');
  }
  tree.folder('posteriordb').click();
  g.edit('x = 7');
  assert.equal(tree.folder('posteriordb').getAttribute('aria-expanded'), 'false');
  const back = g.navigate({ model: firstPath });
  g.requests[2].resolve({ primarySource: 'x = 1', sources: {} });
  await back;
  assert.equal(g.source(), 'x = 42');
  const forward = g.navigate({ model: secondPath });
  g.requests[3].resolve({ primarySource: 'x = 2', sources: {} });
  await forward;
  assert.equal(g.source(), 'x = 7');
  assert.equal(tree.folder('posteriordb/group/nested').getAttribute('aria-expanded'), 'true');
});

test('unsaved bundle dependency edits survive member navigation', async () => {
  const bundles = { init() {}, subscribe() {}, list: () => [], registerGraph() {},
    has: (path: string) => !!path?.startsWith('new/model/'), folder: () => 'new/model',
    isSaved: () => false, hasUnsaved: () => true, displayPath: (path: string) => path };
  const ephemeral = { has: () => false, list: () => [], update() {}, size: () => 0 };
  const g = await gallery({ editable: true, bundles, ephemeral, initial: { model: 'new/model/main.flatppl' } });
  const select = async (path: string, primarySource: string) => {
    const pending = g.navigate({ model: path });
    g.requests.at(-1)!.resolve({ primarySource, sources: {} });
    await pending;
  };
  await select('new/model/data.json', '[1, 2]');
  g.toggleEdit();
  g.edit('[3, 4]');
  await select('new/model/main.flatppl', 'x = 1');
  await select('new/model/data.json', '[1, 2]');
  assert.equal(g.source(), '[3, 4]');
});

/** Controllable bundle I/O boundary; archive bytes and IndexedDB have own suites. */
function bundleBoundary(standalone = false) {
  const members = new Map<string, { source: string; saved: boolean }>();
  const opens: string[] = [];
  let serial = 0;
  const folder = (path: string) => members.has(path) ? standalone ? path.replace(/\.flatppl$/, '')
    : path.split('/').slice(0, 2).join('/') : undefined;
  const api = {
    init() {}, subscribe() {}, list: () => [], registerGraph() {}, displayPath: (path: string) => path,
    has: (path: string) => members.has(path), folder,
    isStandalone: (path: string) => standalone && members.has(path),
    isSaved: (path: string) => members.get(path)?.saved || false,
    hasUnsaved: () => [...members.values()].some(member => !member.saved),
    async select(directory: string, path: string) { const selected = directory + '/' + path; return members.has(selected) ? selected : null; },
    async open(bytes: Uint8Array) {
      const path = 'new/model-' + ++serial + (standalone ? '.flatppl' : '/main.flatppl');
      members.set(path, { source: new TextDecoder().decode(bytes), saved: false });
      opens.push(path);
      return { path, reused: false };
    },
    async discard(path: string) { if (!api.isSaved(path)) members.delete(path); },
    async remove(path: string) { members.delete(path); },
    async snapshot(path: string, drafts: Drafts) { return new TextEncoder().encode(drafts[path] ?? members.get(path)!.source); },
  };
  return {
    api: api as typeof api & { save?(bytes: Uint8Array): Promise<string> }, opens,
    set(path: string, source: string, saved = true) { members.set(path, { source, saved }); },
    source: (path: string) => members.get(path)?.source,
    async loadBundle(path: string, override: string | undefined, options: Load) {
      return { primaryPath: path, primarySource: override ?? options.drafts?.[path] ?? members.get(path)?.source ?? 'away = 9',
        sources: {}, files: {}, resolutions: {} };
    },
  };
}

// These regressions protect editor state across public asynchronous I/O seams.
// The existing navigation/draft tests are nearest, but do not overlap saves or loads.
for (const { navigateAway, standalone } of [
  { navigateAway: false, standalone: false },
  { navigateAway: true, standalone: false },
  { navigateAway: false, standalone: true },
]) {
  test('undoing an edit during ' + (standalone ? 'standalone' : 'bundle') + ' Save remains dirty'
    + (navigateAway ? ' after navigating away' : ''), async () => {
    const path = standalone ? 'user/model.flatppl' : 'user/model/main.flatppl';
    const bundles = bundleBoundary(standalone);
    bundles.set(path, 'x = 1');
    const saving = Promise.withResolvers<Uint8Array>(), finish = Promise.withResolvers<void>();
    bundles.api.save = async bytes => {
      saving.resolve(bytes);
      await finish.promise;
      bundles.set(path, new TextDecoder().decode(bytes));
      return path;
    };
    const g = await gallery({ editable: true, bundles: bundles.api, loadBundle: bundles.loadBundle,
      initial: { model: path }, timers: manualTimers() });
    await g.navigate({ model: path });
    g.toggleEdit();
    g.edit('x = 2');
    g.save();
    assert.equal(new TextDecoder().decode(await saving.promise), 'x = 2');
    g.edit('x = 1');
    if (navigateAway) await g.navigate({ model: 'away.flatppl' });
    finish.resolve();
    await g.flush();
    assert.equal(bundles.source(path), 'x = 2');
    if (navigateAway) {
      assert.equal(g.route().model, 'away.flatppl');
      await g.navigate({ model: path });
    }
    assert.equal(g.source(), 'x = 1');
    assert.equal(g.warnsOnUnload(), true);
  });
}

test('whole-bundle Save restores the selected nested member instead of its root', async () => {
  const root = 'user/model/main.flatppl', selected = 'user/model/nested.zip/main.flatppl';
  const bundles = bundleBoundary();
  bundles.set(root, 'outer = 1');
  bundles.set(selected, 'inner = 1');
  bundles.api.save = async bytes => {
    bundles.set(selected, new TextDecoder().decode(bytes));
    return root;
  };
  const g = await gallery({ editable: true, bundles: bundles.api, loadBundle: bundles.loadBundle,
    initial: { model: selected }, timers: manualTimers() });
  await g.navigate({ model: selected });
  g.toggleEdit();
  g.edit('inner = 2');
  g.save();
  await g.flush();
  assert.equal(g.route().model, selected);
  assert.equal(g.source(), 'inner = 2');
  assert.equal(g.warnsOnUnload(), false);
});

test('editor lint reuses viewer diagnostics and resolves changed imports for fallback', async () => {
  const primary = 'm = load_module("dep.flatppl")\nx = m.y';
  let dependency = 'y = 1';
  let pending: PromiseWithResolvers<Diagnostics> | undefined;
  const warning = [{ severity: 'warning', message: 'source warning' }];
  const g = await gallery({
    editable: true, timers: manualTimers(),
    loadBundle: async (path, text) => ({ primaryPath: path, primarySource: text ?? primary,
      sources: { 'dep.flatppl': dependency } }),
    sourceDiagnosticsFor: (text, context) =>
      text === primary && context.path === 'model.flatppl' && context.bundleSources['dep.flatppl'] === 'y = 1'
        ? pending?.promise ?? warning : null,
  });
  await g.navigate({ model: 'model.flatppl' });
  assert.equal(await g.lint(primary), warning);
  dependency = 'z = 1';
  const changed = await g.lint(primary);
  assert.ok(changed && !Array.isArray(changed));
  assert.equal(changed.sources['dep.flatppl'], 'z = 1');
  const edited = await g.lint('x = 2');
  assert.ok(edited && !Array.isArray(edited));
  assert.equal(edited.primarySource, 'x = 2');
  dependency = 'y = 1';
  pending = Promise.withResolvers();
  g.toggleEdit();
  const obsolete = g.lint(primary);
  await g.flush();
  g.edit('x = 2');
  pending.resolve(warning);
  const stale = await obsolete;
  assert.ok(Array.isArray(stale));
  assert.deepEqual(Array.from(stale), []);
});

test('a binary download preserves bytes instead of the inspection text', async () => {
  const expected = new Uint8Array([0, 255, 128, 1]);
  const reads: { path: string; drafts: Drafts }[] = [];
  const g = await gallery({ timers: manualTimers(),
    loadBundle: async path => ({ primaryPath: path, primarySource: 'Binary file: 00 ff 80 01', binary: true, sources: {} }),
    readBytes: async (path, drafts) => { reads.push({ path, drafts }); return expected; },
  });
  await g.navigate({ model: 'data/opaque.bin' });
  assert.deepEqual(await g.downloadBytes(), expected);
  assert.equal(reads[0].path, 'data/opaque.bin');
  assert.equal(Object.hasOwn(reads[0].drafts, 'data/opaque.bin'), false);
});

test('an older same-path edit load cannot replace newer source or its dependency graph', async () => {
  const timers = manualTimers();
  const g = await gallery({ editable: true, timers });
  const first = g.navigate({ model: 'model.flatppl' });
  g.requests[0].resolve({ primarySource: 'x = 0', sources: {} });
  await first;
  g.toggleEdit();
  g.edit('x = 1');
  timers.debounce();
  g.edit('x = 2');
  timers.debounce();
  assert.equal(g.requests[1].options.drafts?.['model.flatppl'], 'x = 1');
  assert.equal(g.requests[2].options.drafts?.['model.flatppl'], 'x = 2');
  g.requests[2].resolve({ primarySource: 'x = 2', sources: { 'dep.flatppl': 'value = 2' } });
  await g.flush();
  g.requests[1].resolve({ primarySource: 'x = 1', sources: { 'dep.flatppl': 'value = 1' } });
  await g.flush();
  assert.equal(g.source(), 'x = 2');
  assert.equal(g.renders.at(-1)!.text, 'x = 2');
  assert.equal(g.renders.at(-1)!.opts.bundleSources['dep.flatppl'], 'value = 2');
  // Target-only navigation reuses currentBundle, exposing a stale graph even
  // when an implementation happens not to redraw the stale response immediately.
  await g.navigate({ model: 'model.flatppl', target: 'x' });
  assert.equal(g.renders.at(-1)!.opts.bundleSources['dep.flatppl'], 'value = 2');
});

for (const transport of ['share', 'hosted']) {
  test('Back reuses an edited ' + transport + ' preview after another bundle opens', async () => {
    const bundles = bundleBoundary();
    const bytes = (value: string) => new TextEncoder().encode(value === 'A' ? 'x = 1' : 'x = 2');
    const g = await gallery({ editable: true, bundles: bundles.api, loadBundle: bundles.loadBundle,
      timers: manualTimers(),
      decodeShare: transport === 'share'
        ? async token => ({ archive: bytes(token), model: null, target: null, link: token }) : undefined,
      readBytes: async (url: string, drafts: Drafts = {}) => new TextEncoder().encode(
        drafts[url] ?? bundles.source(url) ?? new TextDecoder().decode(bytes(url.includes('/A.zip') ? 'A' : 'B'))),
    });
    const incoming = (value: string) => transport === 'share'
      ? { model: 'main.flatppl', share: value }
      : { model: 'https://example.org/' + value + '.zip' };
    await g.navigate(incoming('A'));
    await g.flush();
    assert.equal(g.source(), 'x = 1');
    assert.equal(g.language(), 'unknown');
    assert.equal(g.renders.at(-1)!.opts.preview, true);
    const first = g.route();
    g.toggleEdit();
    g.edit('x = 41');
    await g.navigate(incoming('B'));
    await g.flush();
    assert.equal(g.source(), 'x = 2');
    await g.navigate(first);
    await g.flush();
    assert.equal(g.route().model, first.model);
    assert.equal(g.source(), 'x = 41');
    assert.equal(bundles.opens.length, 2);
  });
}

test('a link remains inert through edits and target changes until Run', async () => {
  const bundles = bundleBoundary();
  const timers = manualTimers();
  let resolutions = 0;
  const g = await gallery({ editable: true, bundles: bundles.api, timers,
    decodeShare: async () => ({ archive: new TextEncoder().encode('x = ones(1000000000)'),
      model: 'main.flatppl', target: 'x', link: 'snapshot' }),
    readBytes: async (path: string, drafts: Drafts = {}) => new TextEncoder().encode(drafts[path] ?? bundles.source(path)),
    loadBundle: (...args) => { resolutions++; return bundles.loadBundle(...args); },
  });
  await g.navigate({ share: '~123' });
  await g.flush();
  assert.equal(g.source(), 'x = ones(1000000000)');
  assert.equal(g.language(), 'unknown');
  assert.equal(g.route().target, 'x');
  assert.equal(g.route().share, 'snapshot');
  assert.equal(resolutions, 0);
  const staleRun = g.renders.at(-1)!.opts.run;
  g.toggleEdit();
  g.edit('x = 3');
  await timers.debounce();
  await g.navigate({ ...g.route(), target: 'x' });
  assert.equal(resolutions, 0);
  staleRun();
  assert.equal(resolutions, 0);
  g.renders.at(-1)!.opts.run();
  await g.flush();
  assert.equal(resolutions, 1);
  assert.equal(g.renders.at(-1)!.text, 'x = 3');
  assert.equal(g.renders.at(-1)!.opts.preview, undefined);
});

// The source pane in its own window: the playground drives a stand-in editor
// and the window's edits come back through receiveEdit. Every single-editor
// contract (drafts, dirty marker, Save, the Run gate) must hold unchanged.
test('a popped-out source keeps drafts and the dirty marker across navigation', async () => {
  const g = await gallery({ editable: true, remoteSource: true, timers: manualTimers() });
  const first = g.navigate({ model: 'example.flatppl' });
  g.requests[0].resolve({ primarySource: 'x = 1', sources: {} });
  await first;
  g.toggleEdit();
  const handover = g.detachSource();
  assert.deepEqual([handover.text, handover.readOnly, handover.path], ['x = 1', false, 'example.flatppl']);
  assert.equal(g.readOnly(), true, 'the hidden local editor takes no typing while the window owns the text');
  g.edit('x = 42');
  assert.equal(g.status(), 'Unsaved draft');
  assert.equal(g.warnsOnUnload(), true);
  const typedBeforeReload = g.nextRevision();
  const away = g.navigate({ model: 'away.flatppl' });
  g.requests[1].resolve({ primarySource: 'y = 2', sources: {} });
  await away;
  // An edit the window typed for the file it showed before is dropped.
  g.edit('y = stale', 'example.flatppl');
  assert.equal(g.source(), 'y = 2');
  const back = g.navigate({ model: 'example.flatppl' });
  g.requests[2].resolve({ primarySource: 'x = 1', sources: {} });
  await back;
  await g.flush();
  assert.equal(g.source(), 'x = 42');
  // An edit typed against the text the playground has since loaded again is dropped.
  g.edit('x = stale', 'example.flatppl', typedBeforeReload);
  assert.equal(g.source(), 'x = 42');
  const sent = g.sourceMessages.filter(([type]) => type === 'state.source').at(-1)![1];
  assert.deepEqual([sent.text, sent.path, sent.readOnly], ['x = 42', 'example.flatppl', false]);
  g.edit('x = 1');
  assert.equal(g.warnsOnUnload(), false);
});

test('Save from a popped-out source writes its text and clears the dirty marker', async () => {
  const path = 'user/model.flatppl';
  const bundles = bundleBoundary(true);
  bundles.set(path, 'x = 1');
  bundles.api.save = async bytes => { bundles.set(path, new TextDecoder().decode(bytes)); return path; };
  const g = await gallery({ editable: true, remoteSource: true, bundles: bundles.api,
    loadBundle: bundles.loadBundle, initial: { model: path }, timers: manualTimers() });
  await g.navigate({ model: path });
  g.toggleEdit();
  g.detachSource();
  g.edit('x = 2');
  assert.equal(g.warnsOnUnload(), true);
  g.save();
  await g.flush();
  assert.equal(bundles.source(path), 'x = 2');
  assert.equal(g.warnsOnUnload(), false);
  assert.equal(g.status(), 'Saved in this browser');
});

test('docking the source returns the window text to the local editor', async () => {
  const g = await gallery({ editable: true, remoteSource: true, timers: manualTimers() });
  const first = g.navigate({ model: 'example.flatppl' });
  g.requests[0].resolve({ primarySource: 'x = 1', sources: {} });
  await first;
  g.toggleEdit();
  g.detachSource();
  g.edit('x = 5');
  // The window's last text arrives with the dock, after its final keystroke.
  g.redockSource({ text: 'x = 7', path: 'example.flatppl', view: null, ...g.nextRevision() });
  assert.equal(g.localSource(), 'x = 7');
  assert.equal(g.readOnly(), false);
  assert.equal(g.warnsOnUnload(), true);
});

test('a popped-out source keeps a shared link inert until Run', async () => {
  const bundles = bundleBoundary();
  const timers = manualTimers();
  let resolutions = 0;
  const g = await gallery({ editable: true, remoteSource: true, bundles: bundles.api, timers,
    decodeShare: async () => ({ archive: new TextEncoder().encode('x = ones(1000000000)'),
      model: 'main.flatppl', target: 'x', link: 'snapshot' }),
    readBytes: async (path: string, drafts: Drafts = {}) => new TextEncoder().encode(drafts[path] ?? bundles.source(path)),
    loadBundle: (...args) => { resolutions++; return bundles.loadBundle(...args); },
  });
  await g.navigate({ share: '~123' });
  await g.flush();
  g.toggleEdit();
  g.detachSource();
  g.edit('x = 3');
  await timers.debounce();
  assert.equal(resolutions, 0);
  g.renders.at(-1)!.opts.run();
  await g.flush();
  assert.equal(resolutions, 1);
  assert.equal(g.renders.at(-1)!.text, 'x = 3');
});

test('saving a shared preview preserves the Run gate', async () => {
  const bundles = bundleBoundary();
  let resolutions = 0;
  bundles.api.save = async bytes => {
    bundles.set('user/saved/main.flatppl', new TextDecoder().decode(bytes));
    return 'user/saved/main.flatppl';
  };
  const g = await gallery({ editable: true, bundles: bundles.api,
    decodeShare: async () => ({ archive: new TextEncoder().encode('x=1'),
      model: null, target: null, link: 'snapshot' }),
    readBytes: async path => new TextEncoder().encode(bundles.source(path)),
    loadBundle: (...args) => { resolutions++; return bundles.loadBundle(...args); },
  });
  await g.navigate({ share: 'snapshot', model: 'main.flatppl' });
  await g.flush();
  g.save();
  await g.flush();
  assert.equal(g.route().model, 'user/saved/main.flatppl');
  assert.equal(g.renders.at(-1)!.opts.preview, true);
  assert.equal(resolutions, 0);
});

test('a standalone share stays one file and Save preserves its Run gate', async () => {
  const bundles = bundleBoundary(true);
  const timers = manualTimers();
  let resolutions = 0;
  bundles.api.save = async bytes => {
    bundles.set('user/saved.flatppl', new TextDecoder().decode(bytes));
    return 'user/saved.flatppl';
  };
  const g = await gallery({ editable: true, bundles: bundles.api, timers,
    decodeShare: async () => ({ archive: new TextEncoder().encode('x=1'),
      model: null, target: 'x', link: 'snapshot' }),
    readBytes: async (path: string, drafts: Drafts = {}) => new TextEncoder().encode(drafts[path] ?? bundles.source(path)),
    loadBundle: (...args) => { resolutions++; return bundles.loadBundle(...args); },
  });
  await g.navigate({ share: '~123' });
  await g.flush();
  assert.equal(g.route().model, 'new/model-1.flatppl');
  g.toggleEdit();
  g.edit('x=2');
  await timers.debounce();
  g.save();
  await g.flush();
  assert.equal(g.route().model, 'user/saved.flatppl');
  assert.equal(g.source(), 'x=2');
  assert.equal(resolutions, 0);
  assert.equal(g.renders.at(-1)!.opts.preview, true);
  g.renders.at(-1)!.opts.run();
  await g.flush();
  assert.equal(resolutions, 1);
  assert.equal(g.renders.at(-1)!.text, 'x=2');
  assert.equal(g.warnsOnUnload(), false);
});

for (const saved of [false, true]) {
  test('the header ' + (saved ? 'deletes a saved' : 'discards an unsaved') + ' bundle and its drafts', async () => {
    const bundles = bundleBoundary();
    const path = (saved ? 'user' : 'new') + '/model/main.flatppl';
    bundles.set(path, 'x=1', saved);
    const g = await gallery({ editable: true, bundles: bundles.api,
      loadBundle: bundles.loadBundle, timers: manualTimers() });
    await g.navigate({ model: path });
    g.toggleEdit();
    g.edit('x=2');
    assert.equal(g.elements.get('delete-btn')!.hidden, false);
    assert.equal(g.elements.get('delete-btn')!.attributes['aria-label'], saved ? 'Delete bundle' : 'Discard bundle');
    await g.delete();
    await g.flush();
    assert.equal(bundles.api.has(path), false);
    assert.equal(g.route().model, undefined);
    assert.equal(g.warnsOnUnload(), false);
  });
}

test('Share downloads a frozen standalone file and keeps dependencies in a ZIP', { timeout: 10000 }, async () => {
  for (const withData of [false, true]) {
    const path = 'user/model.flatppl';
    const source = (withData ? 'data=load_data("data/data.json", cartpow(reals,2))\n' : '') + 'x=1\n';
    const files: Record<string, Uint8Array> = { [path]: new TextEncoder().encode(source) };
    if (withData) files['user/data/data.json'] = new TextEncoder().encode('[1,2]\n');
    const encoded = Promise.withResolvers();
    const g = await gallery({ editable: true, timers: manualTimers(),
      loadBundle: async (_path, _override, options) => ({
        primaryPath: path, primarySource: options.drafts?.[path] ?? source,
        files, sources: { [path]: source },
        resolutions: { [path]: { data: { 'data/data.json': 'user/data/data.json' } } },
      }),
      encodeShare: async bytes => { encoded.resolve(bytes); return { link: 'snapshot', qr: null }; },
    });
    await g.navigate({ model: path });
    g.share();
    // Wait for compression and the lazy codec import, independent of host speed.
    await encoded.promise;
    g.toggleEdit();
    g.edit('x=2\n');
    const dialog = g.document.body.querySelector('dialog');
    const button = dialog.querySelectorAll('button').find((node: ElementStub) => node.textContent === (withData ? 'Download ZIP' : 'Download file'));
    button.click();
    const download = await g.downloaded();
    assert.equal(download.name, withData ? 'model.flatppl.zip' : 'model.flatppl');
    if (withData) {
      const archive = await engine.readArchive(download.bytes, { id: download.name });
      assert.equal(new TextDecoder().decode(await archive.read('main.flatppl')), source);
      assert.equal(Object.keys(archive.entries).length, 2);
      await archive.close();
    } else assert.equal(new TextDecoder().decode(download.bytes), source);
    dialog.close();
  }
});

test('file labels expose bidirectional controls without changing file identity', async () => {
  const path = 'examples/a\u202etxt.flatppl';
  const g = await gallery({ sidebar: true, manifest: { entries: [{ path }] } });
  await g.navigate({ model: null });
  const link = g.elements.get('file-tree')!.querySelector('a');
  assert.equal(link.dataset.path, path);
  assert.equal(link.children[0].textContent, 'a\\u202etxt');
  assert.equal(link.title, 'examples/a\\u202etxt.flatppl');
});

test('file rows drop the .flatppl suffix only and show the module doc line', async () => {
  const g = await gallery({ sidebar: true, manifest: { entries: [
    { path: 'examples/model.flatppl', doc: 'A model' }, { path: 'examples/notes.md' },
  ] } });
  await g.navigate({ model: null });
  const [model, notes] = g.elements.get('file-tree')!.querySelectorAll('a');
  assert.equal(model.children[0].textContent, 'model');
  assert.equal(model.title, 'A model\nexamples/model.flatppl');
  assert.match(model.getAttribute('aria-label'), /examples\/model\.flatppl/);
  assert.equal(notes.children[0].textContent, 'notes.md');
  assert.equal(notes.title, 'examples/notes.md');
});

test('the blank first draft gets no Unsaved group until it has text', async () => {
  const window: vm.Context = {};
  runSource('ephemeral', { window, console });
  const ephemeral = window.FlatPPLWebEphemeral;
  // A bare visit opens new/untitled-1.flatppl.
  const g = await gallery({ sidebar: true, ephemeral, manifest: { entries: [{ path: 'examples/model.flatppl' }] } });
  assert.equal(JSON.stringify(ephemeral.list()), '[{"path":"new/untitled-1.flatppl","text":""}]');
  const unsaved = () => !!sidebar(g).folder('new');
  assert.equal(unsaved(), false);
  ephemeral.update('new/untitled-1.flatppl', 'x = 1');
  assert.equal(unsaved(), true);
  ephemeral.update('new/untitled-1.flatppl', '');
  assert.equal(unsaved(), false);
  ephemeral.add('new/untitled-2.flatppl', '');
  assert.equal(unsaved(), true);
});

test('URL approval, fetch and cache share one canonical identity', async () => {
  const r = resolver(storage(), true);
  const raw = 'https://REMOTE.invalid:443/a/../model.flatppl\n?x=1#fragment';
  const canonical = 'https://remote.invalid/model.flatppl?x=1';
  await r.api.readBytes(raw);
  await r.api.readBytes(canonical);
  assert.deepEqual(r.requests, [canonical]);
  assert.equal(r.prompts.length, 1);
  assert.equal(r.prompts[0].split('\n').at(-1), canonical);
  r.api.invalidate(raw);
  await r.api.readBytes(canonical);
  assert.deepEqual(r.requests, [canonical, canonical]);
  assert.equal(r.prompts.length, 1);
});

test('image consent is separate from module trust and cached only for the session', async () => {
  const r = resolver(storage(), false);
  assert.equal(r.api.approveImage('https://remote.invalid/image.png'), false);
  assert.equal(r.api.approveImage('https://REMOTE.invalid:443/image.png'), false);
  assert.equal(r.prompts.length, 1);
  assert.deepEqual(r.requests, []);
  const approved = resolver(storage(), true);
  assert.equal(approved.api.approveImage('https://remote.invalid/image.png'), true);
  assert.match(approved.prompts[0], /redirect/);
});

function manifestLoader(raw: unknown) {
  const window: vm.Context = { FlatPPLFileTypes: fileTypes };
  runSource('manifest', { window, fetch: async () => ({ ok: true, text: async () => JSON.stringify(raw) }) });
  return window.FlatPPLWebManifest;
}

test('manifest loading preserves declared metadata and the minimal manifest contract', async () => {
  const declared = await manifestLoader(collectionManifest).load();
  assert.deepEqual(JSON.parse(JSON.stringify(declared.collections)), collectionManifest.collections);
  const g = await gallery({ sidebar: true, manifest: declared });
  await g.navigate({ model: null });
  assert.equal(sidebar(g).folder('posteriordb').getAttribute('aria-expanded'), 'false');
  const minimal = await manifestLoader({ entries: [{ path: 'nested/model.flatppl' }, { path: 'demo/test.flatppl' }] }).load();
  const legacy = await gallery({ sidebar: true, manifest: minimal });
  await legacy.navigate({ model: null });
  assert.deepEqual(sidebar(legacy).paths(), ['nested/model.flatppl']);
  sidebar(legacy).folder('test-cases').click();
  assert.deepEqual(sidebar(legacy).paths(), ['nested/model.flatppl', 'demo/test.flatppl']);
});

test('invalid collection metadata leaves saved files usable', async () => {
  const store = userStore(storage());
  store.save('user/model.flatppl', 'x = 9');
  const invalid = manifestLoader({ ...collectionManifest, entries: [{ path: 'posteriordb-extra/model.flatppl' }] });
  const g = await gallery({ sidebar: true, store, loadManifest: () => invalid.load() });
  await g.navigate({ model: 'user/model.flatppl' });
  assert.equal(g.source(), 'x = 9');
  assert.deepEqual(sidebar(g).paths(), ['user/model.flatppl']);
});

for (const result of ['success', 'failure']) {
  test('a stale gallery load ' + result + ' cannot replace the selected model', async () => {
    const g = await gallery();
    const old = g.navigate({ model: 'old.flatppl' });
    const fresh = g.navigate({ model: 'fresh.flatppl' });
    g.requests[1].resolve({ primarySource: 'fresh = 2', sources: {} });
    await fresh;
    if (result === 'success') g.requests[0].resolve({ primarySource: 'old = 1', sources: {} });
    else g.requests[0].reject(new Error('old request failed'));
    await old;
    assert.equal(g.source(), 'fresh = 2');
    assert.equal(g.renders.at(-1)!.path, 'fresh.flatppl');
    assert.equal(g.document.title, 'FlatPPL: fresh.flatppl');
  });
}

test('the fallback route supersedes a pending gallery load', async () => {
  const g = await gallery();
  const old = g.navigate({ model: 'old.flatppl' });
  await g.navigate({ model: null });
  const fallback = g.source();
  assert.match(fallback, /elementof/);
  g.requests[0].resolve({ primarySource: 'old = 1', sources: {} });
  await old;
  assert.equal(g.source(), fallback);
  assert.equal(g.document.title, 'FlatPPL');
});

test('edited files survive navigation and still warn in view mode', async () => {
  const g = await gallery({ editable: true });
  const first = g.navigate({ model: 'example.flatppl' });
  g.requests[0].resolve({ primarySource: 'x = 1', sources: {} });
  await first;
  g.toggleEdit();
  g.edit('x = 42');
  const away = g.navigate({ model: 'away.flatppl' });
  g.requests[1].resolve({ primarySource: 'y = 2', sources: {} });
  await away;
  assert.equal(g.warnsOnUnload(), true);
  const back = g.navigate({ model: 'example.flatppl' });
  g.requests[2].resolve({ primarySource: 'x = 1', sources: {} });
  await back;
  g.toggleEdit();
  assert.equal(g.source(), 'x = 42');
  assert.equal(g.warnsOnUnload(), true);
  assert.equal(await g.download(), 'x = 42');
  g.toggleEdit();
  g.edit('x = 1');
  assert.equal(g.warnsOnUnload(), false);
});

test('an edit awaiting debounce cannot render over a different file', async () => {
  const g = await gallery({ editable: true });
  const first = g.navigate({ model: 'old.flatppl' });
  g.requests[0].resolve({ primarySource: 'x = 1', sources: {} });
  await first;
  g.toggleEdit();
  g.edit('x = 42');
  const next = g.navigate({ model: 'new.flatppl' });
  g.requests[1].resolve({ primarySource: 'y = 2', sources: {} });
  await next;
  await new Promise(resolve => setTimeout(resolve, 300));
  assert.equal(g.renders.at(-1)!.text, 'y = 2');
});

test('Edit cannot unlock a loading or failed source buffer', async () => {
  const g = await gallery({ editable: true });
  const pending = g.navigate({ model: 'slow.flatppl' });
  g.toggleEdit();
  assert.equal(g.readOnly(), true);
  g.requests[0].resolve({ primarySource: 'x = 1', sources: {} });
  await pending;
  assert.equal(g.readOnly(), false);
  const failed = g.navigate({ model: 'missing.flatppl' });
  g.requests[1].reject(new Error('missing'));
  await failed;
  g.toggleEdit();
  g.toggleEdit();
  assert.equal(g.readOnly(), true);
});

test('a failed save stays recoverable across navigation and Retry clears the warning', async () => {
  const ls = storage();
  const store = userStore(ls);
  store.save('user/model.flatppl', 'x = 1');
  const g = await gallery({ editable: true, store });
  await g.navigate({ model: 'user/model.flatppl' });
  g.toggleEdit();
  g.edit('x = 42');
  ls.fail = () => true;
  g.save();
  assert.equal(g.elements.get('save-error')!.hidden, false);
  assert.equal(g.warnsOnUnload(), true);
  const away = g.navigate({ model: 'away.flatppl' });
  g.requests[0].resolve({ primarySource: 'y = 2', sources: {} });
  await away;
  assert.equal(g.warnsOnUnload(), true);
  await g.navigate({ model: 'user/model.flatppl' });
  assert.equal(g.source(), 'x = 42');
  assert.equal(await g.download(), 'x = 42');
  ls.fail = () => false;
  g.elements.get('retry-save-btn')!.handlers.click();
  assert.equal(g.elements.get('save-error')!.hidden, true);
  assert.equal(g.warnsOnUnload(), false);
  assert.equal(userStore(ls).getSource('user/model.flatppl'), 'x = 42');
});

test('returning to a loaded model replaces the intervening loading placeholder', async () => {
  const g = await gallery();
  const initial = g.navigate({ model: 'home.flatppl' });
  g.requests[0].resolve({ primarySource: 'home = 1', sources: {} });
  await initial;
  const away = g.navigate({ model: 'away.flatppl' });
  const back = g.navigate({ model: 'home.flatppl', target: 'home' });
  // A fresh load or retained source both satisfy the public navigation contract.
  g.requests[2]?.resolve({ primarySource: 'home = 1', sources: {} });
  await back;
  g.requests[1].resolve({ primarySource: 'away = 2', sources: {} });
  await away;
  assert.equal(g.source(), 'home = 1');
  assert.equal(g.renders.at(-1)!.target, 'home');
  const requestCount = g.requests.length;
  await g.navigate({ model: 'home.flatppl', target: null });
  assert.equal(g.requests.length, requestCount);
  assert.equal(g.source(), 'home = 1');
});

/** Model storage failure at one write boundary without touching browser state. */
function storage() {
  const values = new Map<string, string>();
  return {
    fail: (_key: string) => false,
    getItem: (key: string) => values.get(key) ?? null,
    setItem(key: string, value: string) {
      if (this.fail(key)) throw new Error('QuotaExceededError');
      values.set(key, value);
    },
    removeItem: (key: string) => values.delete(key),
  };
}

function userStore(localStorage: ReturnType<typeof storage>) {
  const window: vm.Context = { localStorage };
  runSource('user-store', { window, console });
  return window.FlatPPLWebUserStore;
}

for (const write of ['entry', 'index']) {
  test('rename preserves the saved file when the ' + write + ' write fails', () => {
    const ls = storage();
    const store = userStore(ls);
    store.save('user/old.flatppl', 'saved = 42');
    ls.fail = (key) => write === 'entry'
      ? key === 'flatppl-web:user-file:user/new.flatppl'
      : key === 'flatppl-web:user-files';
    assert.equal(store.rename('user/old.flatppl', 'user/new.flatppl'), false);
    assert.equal(store.getSource('user/old.flatppl'), 'saved = 42');
    assert.equal(userStore(ls).getSource('user/old.flatppl'), 'saved = 42');
  });
}

test('successful rename preserves source and the saved sidebar position', () => {
  const ls = storage();
  const store = userStore(ls);
  store.save('user/old.flatppl', 'saved = 42');
  store.save('user/other.flatppl', 'other = 1');
  assert.equal(store.rename('user/old.flatppl', 'user/new.flatppl'), true);
  const reloaded = userStore(ls);
  assert.equal(reloaded.getSource('user/new.flatppl'), 'saved = 42');
  assert.equal(reloaded.getSource('user/old.flatppl'), null);
  assert.deepEqual(Array.from(reloaded.list(), (entry: { path: string }) => entry.path), ['user/new.flatppl', 'user/other.flatppl']);
});

test('session-only files still rename when storage is unavailable', () => {
  const ls = storage();
  ls.fail = () => true;
  const store = userStore(ls);
  store.save('user/old.flatppl', 'saved = 42');
  assert.equal(store.rename('user/old.flatppl', 'user/new.flatppl'), true);
  assert.equal(store.getSource('user/new.flatppl'), 'saved = 42');
  assert.equal(store.getSource('user/old.flatppl'), null);
});

function resolver(localStorage: ReturnType<typeof storage>, approve?: boolean) {
  const requests: string[] = [];
  const prompts: string[] = [];
  const window: vm.Context = {
    localStorage, FlatPPLEngine: engine, FlatPPLFileTypes: fileTypes,
    confirm: approve == null ? undefined : (message: string) => { prompts.push(message); return approve; },
    FlatPPLWebEphemeral: {
      has: (path: string) => path === 'new/main.flatppl',
      get: () => 'remote = load_module("https://remote.invalid/model.flatppl")',
    },
  };
  runSource('resolver', {
    window, document: { baseURI: 'https://gallery.invalid/' }, URL, TextEncoder, TextDecoder, Uint8Array,
    fetch: async (url: string) => { requests.push(url); return new Response('x = 1'); },
  });
  return { api: window.FlatPPLWebResolver, requests, prompts };
}

test('network byte limits cancel an oversized stream without caching it', async () => {
  let cancelled = false, requests = 0;
  const window: vm.Context = { FlatPPLEngine: { DEFAULT_LIMITS: { maxMemberBytes: 3 } } };
  runSource('resolver', { window, document: { baseURI: 'https://gallery.invalid/' },
    URL, TextEncoder, TextDecoder, Uint8Array,
    fetch: async () => {
      requests++;
      return new Response(new ReadableStream({
        start(controller) { controller.enqueue(new Uint8Array(requests === 1 ? 4 : 2)); },
        pull(controller) { if (requests > 1) controller.close(); },
        cancel() { cancelled = true; },
      }));
    },
  });
  await assert.rejects(window.FlatPPLWebResolver.readBytes('data.bin'));
  assert.equal(cancelled, true);
  assert.deepEqual(Array.from(await window.FlatPPLWebResolver.readBytes('data.bin')), [0, 0]);
  assert.equal(requests, 2);
});

test('opening data does not interpret text as a module dependency', async () => {
  const r = resolver(storage(), false);
  const source = 'model = load_module("https://remote.invalid/model.flatppl")';
  const bundle = await r.api.resolveBundle('data/observations.csv', source);
  assert.equal(bundle.primarySource, source);
  assert.deepEqual(Object.keys(bundle.sources), []);
  assert.deepEqual(r.requests, []);
  assert.deepEqual(r.prompts, []);
});

test('a refused remote dependency does not fetch, while same-origin sources load', async () => {
  const r = resolver(storage(), false);
  const bundle = await r.api.resolveBundle('new/main.flatppl');
  assert.deepEqual(r.requests, []);
  assert.deepEqual(Object.keys(bundle.sources), ['new/main.flatppl']);
  assert.equal(r.prompts.length, 1);
  assert.equal((await r.api.resolveBundle('demo/local.flatppl')).primarySource, 'x = 1');
  assert.equal((await r.api.resolveBundle('https://gallery.invalid/other.flatppl')).primarySource, 'x = 1');
  assert.equal(r.requests.length, 2);
  assert.equal(r.prompts.length, 1);
});

test('external sources cannot fetch when the host has no approval UI', async () => {
  const r = resolver(storage());
  const bundle = await r.api.resolveBundle('new/main.flatppl');
  assert.deepEqual(Object.keys(bundle.sources), ['new/main.flatppl']);
  await assert.rejects(r.api.resolveBundle('//remote.invalid/primary.flatppl'));
  assert.deepEqual(r.requests, []);
});

test('approved URLs retain trust across cache invalidation and page reload', async () => {
  const ls = storage();
  const r = resolver(ls, true);
  const url = 'https://remote.invalid/model.flatppl';
  const bundle = await r.api.resolveBundle('new/main.flatppl');
  assert.equal(bundle.sources[url], 'x = 1');
  r.api.invalidate(url);
  assert.equal((await r.api.resolveBundle(url)).primarySource, 'x = 1');
  assert.equal(r.prompts.length, 1);
  const reloaded = resolver(ls, false);
  assert.equal((await reloaded.api.resolveBundle(url + '#binding')).primarySource, 'x = 1');
  assert.equal(reloaded.prompts.length, 0);
});

test('approved URLs retain session trust when storage writes fail', async () => {
  const ls = storage();
  ls.fail = () => true;
  const r = resolver(ls, true);
  const url = 'https://remote.invalid/model.flatppl';
  await r.api.resolveBundle(url);
  r.api.invalidate(url);
  assert.equal((await r.api.resolveBundle(url)).primarySource, 'x = 1');
  assert.equal(r.prompts.length, 1);
  const reloaded = resolver(ls, false);
  await reloaded.api.resolveBundle('new/main.flatppl');
  assert.equal(reloaded.prompts.length, 1);
  assert.deepEqual(reloaded.requests, []);
});
