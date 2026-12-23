import { bindInputs, graphIdentity, stable } from '@flatppl/notebook';
import { dataGrids, presentation } from '../../../viewer/src/math-presentation.js';
import { fit as fitEquations, notation } from '../../../viewer/src/math-layout.js';
export { math, setRange } from '../../../viewer/src/math-layout.js';
import { engineBundle, mathBundleFields } from '../../../viewer/src/bundle-context.js';
import { analyseDraft } from './draft.js';
import { settings } from './setup.js';
export interface Cell {
  error?: string;
  id: string;
  type: 'doc' | 'eq' | 'plain';
  from: number;
  to: number;
  first: number;
  last: number;
  raw: string;
  names?: string[];
  refs?: string[];
  kind?: string;
  html?: string;
  math?: any;
  formula?: string | null;
  comment?: string;
}
export type NotebookModel = ReturnType<typeof build>;
const FE = window.FlatPPLEngine;
const esc = (s: any) =>
  String(s ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
function prose(text: string) {
  return window.FlatPPLViewer?.renderDoc?.({ markup: 'md', lines: text.split('\n') }) || esc(text);
}

function build(api: any, source: string, context: any, inputs: Record<string, unknown> = {}) {
  const { path } = context;
  const supplied = source.includes('external') ? bindInputs(FE, source, inputs, context.bundleFiles ?? {}) : undefined;
  const effective = supplied?.source ?? source;
  if (supplied && effective !== source) {
    const edges = context.bundleResolutions?.[path] ?? { modules: {}, data: {} };
    const data = Object.fromEntries(Object.keys(supplied.files).map(id => [id, id]));
    context = {
      ...context,
      bundleFiles: { ...context.bundleFiles, ...supplied.files },
      bundleResolutions: {
        ...context.bundleResolutions,
        [path]: { ...edges, data: { ...edges.data, ...data } },
      },
    };
  }
  const processOpts = { path, bundle: engineBundle(context) };
  const { full, analysis: a, executable, errors } = analyseDraft(FE, effective, processOpts);
  const rust = JSON.parse(
    api.render_math(
      JSON.stringify({
        source: effective !== source && !errors.size ? source : executable,
        presentation: presentation(path),
        path,
        bundle: context.bundleSources || {},
        ...mathBundleFields(context),
        formats: ['mathml', 'tex', 'typst'],
        document: true,
      })
    )
  );
  if (!rust.bindings) {
    rust.bindings = [];
    errors.clear();
    errors.set(0, {
      last: source.split('\n').length - 1,
      message: rust.diagnostics?.[0]?.message || 'Cannot render these equations.',
    });
  }
  const template = document.createElement('template');
  template.innerHTML = rust.document?.html || '';
  const grids = dataGrids(template.content, rust);
  const lines = source.split('\n'),
    starts = [0];
  lines.forEach((l: any) => starts.push(starts.at(-1) + l.length + 1));
  const bindings = new Map(),
    cells: Cell[] = [];
  for (const b of rust.bindings) {
    const info = a.bindings.get(b.name) || a.bindings.get(b.names?.[0]);
    const first = info?.node.loc?.start?.line ?? info?.line;
    if (first == null || bindings.has(first)) continue;
    bindings.set(first, { b, last: info.node.loc?.end?.line ?? first });
  }
  function add(first: any, last: any, data: any) {
    const from = starts[first],
      to = starts[last] + lines[last].length;
    cells.push({ from, to, first, last, raw: source.slice(from, to), ...data });
  }
  for (let i = 0; i < lines.length; i++) {
    const issue = errors.get(i);
    if (issue) {
      add(i, issue.last, { id: 'source-' + i, type: 'plain', error: issue.message });
      i = issue.last;
      continue;
    }
    const s = lines[i].trim();
    if (!s || /^#\s*@math\s+/.test(s) || /^flatppl_compat\s*=/.test(s)) continue;
    if (s.startsWith('###')) {
      const start = i;
      if (!s.slice(3).includes('###')) while (i + 1 < lines.length && !lines[++i].trim().startsWith('###')) {}
      const text = lines
        .slice(start, i + 1)
        .join('\n')
        .replace(/^\s*###/, '')
        .replace(/###\s*$/, '')
        .trim();
      const html = '<div class="nb-note">' + prose(text) + '</div>';
      add(start, i, { id: 'doc-' + start, type: 'doc', html });
    } else if (s.startsWith('%%%')) {
      const start = i;
      if (!s.slice(3).includes('%%%')) while (i + 1 < lines.length && !lines[++i].trim().startsWith('%%%')) {}
      let k = i + 1;
      while (k < lines.length && !lines[k].trim()) k++;
      const body = lines
        .slice(start, i + 1)
        .join('\n')
        .replace(/^\s*%%%/, '')
        .replace(/%%%\s*$/, '')
        .trim();
      const doc = !cells.length && rust.doc ? rust.doc : bindings.get(k)?.b.doc;
      let html = doc ? (doc.title ? '<h1>' + esc(doc.title) + '</h1>' : '') + doc.html : '';
      if (!html) html = '<p>' + esc(body).replaceAll('\n', '<br>') + '</p>';
      add(start, i, { id: 'doc-' + start, type: 'doc', html });
    } else if (bindings.has(i)) {
      const { b, last } = bindings.get(i);
      const short = lines[last]
        .slice(a.bindings.get(b.name)?.node.loc?.end?.col ?? lines[last].length)
        .trim();
      const comment = short.startsWith('#')
        ? prose(short.slice(1).trim())
        : short.startsWith('%')
          ? b.doc?.html || esc(short.slice(1).trim())
          : '';
      const formula = notation(b);
      add(i, last, {
        id: b.name,
        names: b.names || [b.name],
        type: 'eq',
        formula,
        comment,
        kind: b.kind,
        math: b,
        refs: [...new Set([...(a.bindings.get(b.name)?.deps || []), ...(b.refs || [])])],
      });
      i = last;
    } else if (/^[#%]/.test(s)) {
      add(i, i, {
        id: 'note-' + i,
        type: 'doc',
        html: '<div class="nb-note">' + prose(s.slice(1).trim()) + '</div>',
      });
    } else {
      add(i, i, { id: 'source-' + i, type: 'plain' });
    }
  }
  let built, setup: Set<string> | undefined;
  const byName = new Map<string, Cell>(cells.flatMap((c) => (c.names || [c.id]).map((n) => [n, c] as const)));
  function upstream(id: string, seen = new Set<string>()) {
    const c = byName.get(id);
    if (!c || seen.has(c.id)) return seen;
    seen.add(c.id);
    for (const ref of c.refs || []) upstream(ref, seen);
    return seen;
  }
  const stamps = new Map<string, string>();
  let dependencyStamp: string | undefined;
  function fallbackDependencies() {
    if (dependencyStamp !== undefined) return dependencyStamp;
    const bundle = processOpts.bundle;
    if (!bundle) return '';
    const modules = Object.entries(bundle.sources).filter(([id]) => id !== path);
    const files = Object.entries(bundle.files);
    if (!modules.length && !files.length) return '';
    // The source alone cannot prove that a dependency stayed the same.
    // Without a digest, reuse is limited to this in-memory model.
    if (!api.input_digest)
      return dependencyStamp = crypto.getRandomValues(new Uint32Array(4)).join('-');
    const data = files.map(([id, bytes]) => [id, api.input_digest(bytes)]);
    return dependencyStamp = api.input_digest(new TextEncoder().encode(stable([modules, data, bundle.resolutions])));
  }
  // A projection must identify which of the posterior's draws it uses.
  // Distinct draws may have identical upstream graphs when hashed alone.
  function stamp(id: string, projection?: string): string {
    const roots = projection ? [id, projection] : [id];
    const key = JSON.stringify(roots);
    const cached = stamps.get(key);
    if (cached) return cached;
    if (api.graph_hash && roots.every(name => a.bindings.has(name))) {
      try {
        const value = JSON.stringify(graphIdentity(api, FE, executable, processOpts, roots));
        stamps.set(key, value);
        return value;
      } catch {
        // Drafts can still use exact source comparisons in this editor.
      }
    }
    const seen = new Set<string>();
    for (const root of roots) upstream(root, seen);
    const value = stable([roots, [...seen].sort().map(name => byName.get(name)!.raw), inputs, fallbackDependencies()]);
    stamps.set(key, value);
    return value;
  }
  return {
    source,
    path,
    context,
    inputs,
    externalNames: supplied?.names ?? [],
    processOpts,
    rust,
    grids,
    cells,
    byName,
    upstream,
    stamp,
    starts,
    analysis: a,
    full,
    errors,
    executable,
    get values() {
      return (built ||= FE.orchestrator.buildDerivations(a.linkedBindings, {
        moduleRegistry: a.linkedModuleRegistry,
      }));
    },
    get settings() {
      return (setup ||= settings(cells, this.values.bindings, FE.orchestrator));
    },
  };
}

function body(c: Cell) {
  if (c.type === 'doc') return '<div class="nb-prose">' + c.html + '</div>';
  if (!c.formula)
    return (
      '<code class="nb-raw">' +
      esc(c.raw) +
      '</code>' +
      (c.error ? '<div class="nb-error">' + esc(c.error) + '</div>' : '')
    );
  return (
    '<div class="nb-line" data-flatppl-ref="' +
    esc(c.id) +
    '"><div class="nb-formula">' +
    c.formula +
    '</div>' +
    (c.comment ? '<div class="nb-comment">' + c.comment + '</div>' : '') +
    '</div>'
  );
}

// The preview is a sibling of the edit target so its controls stay independent.
export function fit(root: HTMLElement, limit = Infinity, force = false) {
  fitEquations(root, limit, force);
  for (const grid of root.querySelectorAll<HTMLElement>('.nb-cell > .fp-data')) {
    const rhs = grid.previousElementSibling?.querySelector('.nb-rhs math');
    if (!rhs) continue;
    const inset = rhs.getBoundingClientRect().left - grid.previousElementSibling!.getBoundingClientRect().left;
    grid.style.marginInlineStart = Math.max(0, inset) + 'px';
  }
}
const n = (x: any) => {
  if (!Number.isFinite(x)) return String(x);
  return String(+x.toPrecision(5)).replace(/^-/, '−');
};
export { esc, build, body, n };
