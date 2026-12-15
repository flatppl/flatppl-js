// @flatppl/web — file-type + tree-bucket decisions (single source of truth).
//
// The mapping from a path to its surface type, the gallery's left-pane
// folder bucketing, and the per-folder default-open state all used to be
// duplicated: once in build.mts (manifest generation) and again in the
// runtime scripts (surfaces.ts, app.ts). That drift is exactly what
// ../CLAUDE.md warns about ("KEEP THIS IN STEP with surfaces.ts"). This
// module is the one home for those pure decisions.
//
// Consumed two ways from one source:
//   - build.mts imports it directly (Node ESM) for manifest filtering /
//     typing and the build-flag parse.
//   - The runtime gets it as a global: build.mts bundles this file to
//     dist/vendor/file-types.js (esbuild IIFE, globalName FlatPPLFileTypes),
//     loaded as a <script> before the web sub-modules. surfaces.ts /
//     app.ts call window.FlatPPLFileTypes.* — no second copy of the logic.
//   - test/file-types.test.mts imports it directly to lock the behaviour.
//
// Pure: no DOM, no window, no Node APIs — safe in all three contexts.

// Model/representation file types the gallery surfaces. Adding a new format
// (a `.stan`, …) is a one-line change HERE — both the build's manifest filter
// and the runtime's surface routing pick it up. HS3 / pyhf models are JSON and
// carry the explicit `.hs3.json` / `.pyhf.json` extensions.
export const MODEL_EXTENSIONS = [
  '.flatppl', '.md', '.markdown', '.hs3.json', '.pyhf.json',
];

// Data remain separate files and open as text without invoking an engine.
export const DATA_EXTENSIONS = ['.json', '.csv', '.wsv'];

// Document types the gallery holds but does not treat as models: what the
// "Export math as …" tools write into the user area (an HTML page with
// MathML, a LaTeX or a Typst source; Markdown is a model extension above).
// NOT part of the manifest filter — a stray .html in the corpus is not a
// gallery entry — but uploads and user files of these types get a surface:
// the HTML renders as is, the two sources show a compile hint.
export const DOCUMENT_EXTENSIONS = ['.html', '.htm', '.tex', '.typ'];

const RESERVED_COLLECTION_ROOTS = new Set(['demo', 'test-cases', 'new', 'user', 'vendor', 'theme']);

/** Collection outputs must stay separate from web assets and local stores. */
export function isCollectionPath(path: unknown): path is string {
  return typeof path === 'string' && /^[A-Za-z0-9][A-Za-z0-9_-]*$/.test(path)
    && !RESERVED_COLLECTION_ROOTS.has(path.toLowerCase());
}

/** Validate the publication list in both the build and manifest loader.
 * Roots share the deploy namespace with web assets and local file stores. */
export function normalizeCollections(raw: unknown, source = 'collections.json'): { path: string; title: string; exclude?: string[] }[] {
  if (!Array.isArray(raw)) throw new Error(`${source}: expected a collection list`);
  const seen = new Set();
  const collections = raw.map((entry, index) => {
    const label = `${source}: collection #${index + 1} (${String(entry?.path)})`;
    if (!isCollectionPath(entry?.path)) {
      throw new Error(`${label}: expected an unreserved directory name using letters, digits, underscores, or hyphens`);
    }
    const key = entry.path.toLowerCase();
    if (seen.has(key)) throw new Error(`${label}: duplicate path`);
    if (typeof entry.title !== 'string' || !entry.title.trim()) throw new Error(`${label}: missing display title`);
    if (entry.exclude !== undefined && (!Array.isArray(entry.exclude)
        || !entry.exclude.every((path: unknown) => typeof path === 'string' && !path.includes('\\')
          && path.split('/').every(part => part && part !== '.' && part !== '..')))) {
      throw new Error(`${label}: exclude must list relative file paths`);
    }
    seen.add(key);
    return { path: entry.path, title: entry.title,
      ...(entry.exclude !== undefined ? { exclude: entry.exclude } : {}) };
  });
  if (!collections.some(entry => entry.path === 'examples')) throw new Error(`${source}: missing examples collection`);
  return collections;
}

/** Map a path to its surface type. Empty/missing defaults to 'flatppl'
 *  (the gallery is FlatPPL-first); an unrecognised extension is 'unknown'
 *  (routes to the placeholder surface). hs3/pyhf are named distinctly so
 *  they stay uploadable + reserve the slot for a future native surface. */
export function typeForPath(path?: string | null) {
  if (!path) return 'flatppl';
  const p = String(path).toLowerCase();
  if (p.endsWith('.flatppl')) return 'flatppl';
  if (p.endsWith('.md') || p.endsWith('.markdown')) return 'markdown';
  if (p.endsWith('.hs3.json') || p.endsWith('.hs3')) return 'hs3';
  if (p.endsWith('.pyhf.json') || p.endsWith('.pyhf')) return 'pyhf';
  if (p.endsWith('.json')) return 'json';
  if (p.endsWith('.csv') || p.endsWith('.wsv')) return 'data';
  if (p.endsWith('.html') || p.endsWith('.htm')) return 'html';
  if (p.endsWith('.tex')) return 'latex';
  if (p.endsWith('.typ')) return 'typst';
  return 'unknown';
}

/** A JSON object pasted into an untitled model still has a .flatppl path.
 *  Check only the prefix here. The converter validates the full document. */
export function isJsonDraft(path: string | null, source: string | null): boolean {
  return typeForPath(path) === 'flatppl' && typeof source === 'string' && /^\s*\{/.test(source.slice(0, 256));
}

/** Map a manifest entry path to its left-pane folder bucket. demo/ + test-cases/
 *  land in the feature-test "Test cases" folder (demo/ is the legacy prefix);
 *  everything else is a plain example. */
export function bucketKeyForPath(path?: string | null) {
  const p = String(path || '');
  if (p.indexOf('test-cases/') === 0) return 'test-cases';
  if (p.indexOf('demo/') === 0) return 'test-cases';
  return 'examples';
}

/** Default open/closed state for a folder when the user has no persisted
 *  preference. Examples open by default; User opens when it has content;
 *  everything else (Test cases) starts collapsed. */
export function defaultFolderOpen(key: string, itemCount: number) {
  if (key === 'examples') return true;
  if (key === 'user') return itemCount > 0;
  return false;
}

/** Parse the FLATPPL_HIDE_TEST_EXAMPLES build env into a boolean. On for
 *  any truthy value other than the explicit off-ish ones, so CI can set
 *  '1' / 'true' and a stray '0' / 'off' / 'false' / '' reads as off. */
export function hideTestExamplesEnv(value?: string | null) {
  return !!value && value !== '0' && value !== 'off' && value !== 'false';
}
