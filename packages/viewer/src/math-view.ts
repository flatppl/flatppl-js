// @ts-check
// @flatppl/viewer — math pane data layer (pure) —
//
// The viewer side of flatppl-rust's `render_math` contract
// (flatppl-dev/math-view-design.md §4, as implemented on the Rust
// `mathdoc` crate): what the request looks like, what the response
// carries, and the small rules the pane needs (which binding is focused,
// what identifies a model, where the renderer lives). No DOM, no wasm
// here — the wasm call and the DOM live in render-math.ts, so this
// contract logic is testable on its own.
//
// Contract essentials:
//   - request  { source, path, bundle: { resolvedPath: text }, formats,
//     document: true } where `path` is the primary's resolved path and
//     every bundle key is a `load_module` directive resolved against ITS
//     importer's directory per spec §04 — exactly the map the host already
//     hands the JS engine as `bundleSources`.
//   - response { document, order, bindings, diagnostics, doc, notation }.
//     `document` is the whole article Rust lays out (rows, module
//     documentation, diagnostics, notation key) plus its scoped CSS; the
//     pane inserts it verbatim and only moves the focus highlight and
//     wires navigation. The per-binding fields describe the same content
//     (a decomposition `a, b ~ M` is ONE row named after its first target
//     with every name in `names`; `refs` lists the OTHER bindings a row
//     refers to) and are what the focus rule reads.
//   - Inside the article, `<mtr data-flatppl-binding="NAME">` is a row and
//     identifier leaves carry `data-flatppl-ref="NAME"` on their OUTERMOST
//     element (an `<mi>`, or `<msub>` for a subscripted symbol); that is
//     what the pane's click handling walks up to.
//   - Doc-comments are rendered by the SAME crate (Markdown + `$…$` as
//     MathML, raw HTML escaped, unsafe link targets dropped), so doc math
//     and row math share one generator and one sanitiser. The viewer's own
//     marked + Temml pipeline stays for tooltips and hovers.

import { mathBundleFields } from './bundle-context.js';
import type { BundleContext, BundleResolutions } from './bundle-context.js';

export const MATH_FORMATS: string[] = ['mathml'];

/** The path the Rust side assumes when the host supplies none. */
export const DEFAULT_MODULE_PATH = 'model.flatppl';

export interface MathRequest {
  source: string;
  path: string;
  bundle: Record<string, string>;
  files?: Record<string, number[]>;
  resolutions?: BundleResolutions;
  formats: string[];
  document: boolean;
}

/** A rendered doc-comment: a trusted HTML fragment of our own Rust
 *  renderer. `block` marks a `%%%` multi-line comment (prose) as opposed
 *  to a one-line `%` caption. */
export interface MathDoc { html: string; block: boolean }

/** The module documentation (the `flatppl_compat` doc-comment) with its
 *  first Markdown heading split off as the title. */
export interface MathModuleDoc { title: string | null; html: string }

export interface MathBinding {
  name: string;
  names: string[];
  kind: 'draw' | 'value' | 'measure' | 'callable' | 'likelihood' | 'module' | string;
  mathml?: string;
  refs: string[];
  loc?: { start: number; end: number };
  annotation?: string;
  range?: { count: number; symbol: string | null; selected: number | null };
  doc?: MathDoc;
}

export interface MathDiagnostic { binding: string; message: string }

/** A notation key entry: the builtin's name (a key, not for display),
 *  the symbol as MathML content without a <math> root, and the
 *  explanation as an HTML fragment (inline MathML for parameter names),
 *  the latter two produced by the same trusted renderer as the binding
 *  fragments. The math view shows no code spelling beside its notation. */
export interface MathNotation { name: string; mathml: string; note: string }

export interface MathResponse {
  /** The complete article and its scoped styles from Rust's HTML document
   *  renderer — what the pane shows. Required: the pane has no rendering of
   *  its own (flatppl-rust has returned it since 5f5ea8f, 2026-09-09). */
  document: { html: string; css: string };
  order: string[];
  bindings: MathBinding[];
  diagnostics: MathDiagnostic[];
  doc?: MathModuleDoc;
  notation?: MathNotation[];
}

/** One rendered row of the pane. */
export function buildMathRequest(m: BundleContext & {
  source: string;
  path?: string | null;
  bundleSources?: Record<string, string> | null;
}): MathRequest {
  return {
    source: m.source,
    path: m.path || DEFAULT_MODULE_PATH,
    bundle: m.bundleSources ? Object.assign({}, m.bundleSources) : {},
    ...mathBundleFields(m),
    formats: MATH_FORMATS.slice(),
    document: true,
  };
}

/** The binding the pane highlights: what the plot pane shows, else the
 *  sub-DAG root; none in module view. */
export function focusedBindingName(ctx: {
  currentPlotBindingName: string | null;
  currentState: { targetName: string } | null;
  MODULE_TARGET: string;
}): string | null {
  if (ctx.currentPlotBindingName) return ctx.currentPlotBindingName;
  const t = ctx.currentState && ctx.currentState.targetName;
  return t && t !== ctx.MODULE_TARGET ? t : null;
}

/** Identity of a model as the Rust side sees it: the analysed source,
 *  its path and the dependency bundle — the pane's memo key. */
export function mathModelKey(
  source: string | null | undefined,
  path: string | null | undefined,
  bundle: Record<string, string> | null | undefined,
  bundleVersion?: number,
): string {
  return JSON.stringify([source || '', path || null, bundle || null, bundleVersion || 0]);
}

/** Resolve the host-configured glue URL against the page (relative URLs
 *  are relative to the document, as the gallery's `vendor/…` is), or null
 *  when the host configured none. */
export function mathWasmUrl(config: { wasmApiUrl?: string | null } | null | undefined, baseURI: string | undefined): string | null {
  const raw = config && typeof config.wasmApiUrl === 'string' ? config.wasmApiUrl.trim() : '';
  if (!raw) return null;
  try {
    return new URL(raw, baseURI).href;
  } catch (_) {
    return raw;
  }
}

// ---- whole documents (`export_math`) ------------------------------------
//
// The second entry point of the same wasm API (design §4, "Whole
// documents"): `export_math({ source, path, bundle, document })` returns
// one document — what `flatppl convert model.flatppl model.<ext>` writes,
// without the CLI's generated-file banner. The hosts own the save (the
// gallery's user area, a workspace file beside the source in VS Code);
// this layer fixes the format catalogue, the request and the file name so
// both hosts derive them the same way.

/** A document format `export_math` writes. `document` is the request
 *  value — the CLI's target extension, and so the saved file's — `label`
 *  the menu / command wording. The outputs are sources: only the HTML is
 *  viewable as is, LaTeX needs LuaLaTeX or XeLaTeX with unicode-math,
 *  Typst the `typst` compiler. */
export interface MathDocumentFormat {
  document: 'html' | 'md' | 'tex' | 'typ';
  label: string;
}

export const MATH_DOCUMENT_FORMATS: readonly MathDocumentFormat[] = [
  { document: 'html', label: 'HTML' },
  { document: 'md',   label: 'Markdown' },
  { document: 'tex',  label: 'LaTeX' },
  { document: 'typ',  label: 'Typst' },
];

/** The catalogue entry for a `document` value, or null for one the
 *  contract does not name. */
export function mathDocumentFormat(document: string): MathDocumentFormat | null {
  return MATH_DOCUMENT_FORMATS.find(function (f) { return f.document === document; }) || null;
}

export interface MathExportRequest {
  source: string;
  path: string;
  bundle: Record<string, string>;
  files?: Record<string, number[]>;
  resolutions?: BundleResolutions;
  document: MathDocumentFormat['document'];
}

/** The `export_math` request: the same source, path and bundle the pane
 *  renders (buildMathRequest) plus the target format. Rust reads the
 *  document title from the path's stem, so the host passes the real path
 *  rather than the default. */
export function buildMathExportRequest(m: BundleContext & {
  source: string;
  path?: string | null;
  bundleSources?: Record<string, string> | null;
  document: MathDocumentFormat['document'];
}): MathExportRequest {
  return {
    source: m.source,
    path: m.path || DEFAULT_MODULE_PATH,
    bundle: m.bundleSources ? Object.assign({}, m.bundleSources) : {},
    ...mathBundleFields(m),
    document: m.document,
  };
}

/** The saved file's name: the model's stem with the format's extension
 *  (`examples/model.flatppl` + `html` → `model.html`). Only a `.flatppl`
 *  suffix is a model extension; any other trailing part of the name is
 *  kept (`a.b.flatppl` → `a.b.html`). A path without a name exports as
 *  `model.<ext>`, matching the default module path. */
export function mathExportFileName(path: string | null | undefined, document: MathDocumentFormat['document']): string {
  const fmt = mathDocumentFormat(document);
  if (!fmt) throw new Error('unknown math document format: ' + document);
  const p = path || DEFAULT_MODULE_PATH;
  const base = p.slice(Math.max(p.lastIndexOf('/'), p.lastIndexOf('\\')) + 1);
  const stem = base.replace(/\.flatppl$/i, '');
  return (stem || 'model') + '.' + fmt.document;
}
