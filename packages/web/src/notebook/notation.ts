// Rust supplies the same equations in MathML, TeX and Typst. Keep the
// left side, relation and right side separate for layout and line breaks.
import { dataGrids, presentation } from '../../../viewer/src/math-presentation.js';
import type { MathResponse } from '../../../viewer/src/math-view.js';
import { engineBundle, mathBundleFields } from '../../../viewer/src/bundle-context.js';
import { analyseDraft } from './draft.js';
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
const math = (s: any) => '<math display="inline" displaystyle="true">' + s + '</math>';
function prose(text: string) {
  return window.FlatPPLViewer?.renderDoc?.({ markup: 'md', lines: text.split('\n') }) || esc(text);
}
function notation(binding: any) {
  const tpl = document.createElement('template');
  tpl.innerHTML = binding.mathml || '';
  const eq = tpl.content.querySelector('math > mrow');
  if (!eq) return null;
  for (const mo of eq.querySelectorAll('mo')) {
    if (mo.textContent === '\u2062') {
      mo.setAttribute('lspace', '0.06em');
      mo.setAttribute('rspace', '0.06em');
    }
  }
  const parts = [...eq.children];
  if (parts.length !== 3 || !['mo', 'mover'].includes(parts[1].localName)) {
    return '<span class="nb-wide">' + math(eq.outerHTML) + '</span>';
  }
  return ['lhs', 'op', 'rhs']
    .map((cls, i) => '<span class="nb-' + cls + '">' + math(parts[i].outerHTML) + '</span>')
    .join('');
}

// Keep the viewer's MathML rows for keyboard navigation, focus and links.
// Change only the equation cells. Documentation and diagnostics stay intact.
export function formatMath(el: HTMLElement, bindings: MathResponse['bindings'], response: MathResponse) {
  const article = el.querySelector<HTMLElement>('.flatppl-doc');
  if (!article) return;
  const byName = new Map(bindings.map((b) => [b.name, b]));
  const grids = dataGrids(article, response);
  article.classList.add('nb-scroll', 'nb-article');
  for (const row of article.querySelectorAll('mtr[data-flatppl-binding]')) {
    const id = row.getAttribute('data-flatppl-binding')!;
    const binding = byName.get(id);
    if (!binding?.mathml || row.children.length < 3 || row.querySelector('.flatppl-row-diag')) continue;
    const formula = notation(binding);
    if (!formula) continue;
    // mtext is a MathML integration point. Put the same wrapping HTML
    // layout inside it while retaining the original mtr and its identity.
    const td = document.createElementNS(row.namespaceURI, 'mtd');
    const text = document.createElementNS(row.namespaceURI, 'mtext');
    const line = document.createElement('div');
    line.className = 'nb-line';
    line.innerHTML = '<div class="nb-formula">' + formula + '</div>';
    const caption = row.querySelector('.flatppl-caption');
    if (caption) {
      caption.classList.add('nb-comment');
      line.append(caption);
    }
    text.append(line);
    const grid = grids.get(id);
    if (grid) text.append(grid);
    setRange(line, binding.range);
    td.append(text);
    row.replaceChildren(td);
    row.classList.add('nb-sheet-row');
  }
  alignRanges(article);
  // Add accessible names and hover targets before caching the unwrapped markup.
  const observer = new ResizeObserver(() => (article.isConnected ? fit(article) : observer.disconnect()));
  observer.observe(article);
  document.fonts.ready.then(() => fit(article, Infinity, true));
}

function build(api: any, source: string, context: any) {
  const { path } = context;
  const processOpts = { path, bundle: engineBundle(context) };
  const { full, analysis: a, executable, errors } = analyseDraft(FE, source, processOpts);
  const rust = JSON.parse(
    api.render_math(
      JSON.stringify({
        source: executable,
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
  let built;
  const byName = new Map<string, Cell>(cells.flatMap((c) => (c.names || [c.id]).map((n) => [n, c] as const)));
  function upstream(id: string, seen = new Set<string>()) {
    const c = byName.get(id);
    if (!c || seen.has(c.id)) return seen;
    seen.add(c.id);
    for (const ref of c.refs || []) upstream(ref, seen);
    return seen;
  }
  const stamps = new Map();
  function stamp(id: string) {
    if (!stamps.has(id))
      stamps.set(
        id,
        JSON.stringify(
          [...upstream(id)].sort().map((k) => {
            const c = byName.get(k)!,
              loc = a.bindings.get(k)?.node?.loc;
            return loc
              ? source.slice(starts[loc.start.line] + loc.start.col, starts[loc.end.line] + loc.end.col)
              : c.raw;
          })
        )
      );
    return stamps.get(id);
  }
  return {
    source,
    path,
    context,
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
// A MathML expression is one unbreakable box in browsers. Keep fractions,
// powers and subscripts atomic, and wrap the lists or sums around them.
function breakMath(span: any, room: any) {
  const original = span.querySelector(':scope > math');
  if (!original) return;
  const tokens: any[] = [];
  function visit(node: any) {
    if (node.localName === 'mrow' && !node.hasAttribute('data-flatppl-ref')) {
      for (const child of node.children) visit(child);
    } else tokens.push(node);
  }
  for (const n of original.children) visit(n);
  const groups = [];
  let group = '',
    condition = false;
  for (const tok of tokens) {
    const op = tok.localName === 'mo' ? tok.textContent : '';
    const differential =
      tok.localName === 'mi' && tok.getAttribute('mathvariant') === 'normal' && tok.textContent === 'd';
    if (group && (differential || ['|', '+', '−', '∼', '⋅', '×'].includes(op))) {
      groups.push(group);
      group = '';
    }
    if (op === '|' || differential) condition = true;
    group += tok.outerHTML;
    if (!condition && [',', ';'].includes(op)) {
      groups.push(group);
      group = '';
    }
  }
  if (group) groups.push(group);
  if (groups.length < 2) return;
  span.classList.add('nb-parts');
  span.innerHTML = groups.map((s) => math('<mrow>' + s + '</mrow>')).join('');
  for (const m of span.querySelectorAll('math')) {
    if (m.getBoundingClientRect().width > room) {
      const bits = [];
      let bit = '';
      for (const t of m.firstElementChild.children) {
        bit += t.outerHTML;
        if (t.localName === 'mo' && [',', '='].includes(t.textContent)) {
          bits.push(bit);
          bit = '';
        }
      }
      if (bit) bits.push(bit);
      if (bits.length > 1) m.outerHTML = bits.map((s) => math('<mrow>' + s + '</mrow>')).join('');
    }
  }
}
export function setRange(line: HTMLElement | null, bounds?: MathResponse['bindings'][number]['range']) {
  if (!line || !bounds?.symbol) return;
  line.dataset.range =
    bounds.symbol + ' = ' + (bounds.selected ? bounds.selected + ' of ' : '1, …, ') + bounds.count;
  const range = document.createElement('button');
  range.type = 'button';
  range.className = 'nb-range nb-ui';
  range.textContent = line.dataset.range;
  line.append(range);
}
export function alignRanges(root: HTMLElement) {
  for (const line of root.querySelectorAll<HTMLElement>('.nb-line[data-range]')) {
    const row = line.closest('mtr[data-flatppl-binding],.nb-cell');
    const next = row?.nextElementSibling?.querySelector<HTMLElement>('.nb-line');
    line.classList.toggle('nb-range-continues', line.dataset.range === next?.dataset.range);
  }
}
function fit(root: any, limit = Infinity, force = false) {
  const blocks = [...root.querySelectorAll('.nb-face .nb-formula,.nb-sheet-row .nb-formula')];
  let widest = 0;
  for (const block of blocks) {
    const w = block.querySelector('.nb-lhs math')?.getBoundingClientRect().width || 0;
    if (w <= Math.min(115, block.closest('.nb-line').clientWidth * 0.28)) widest = Math.max(widest, w);
  }
  for (const block of blocks) {
    const line = block.closest('.nb-line');
    if (!line || !line.offsetWidth) continue;
    const room = Math.min(limit, line.clientWidth - 14);
    if (!force && block._fitWidth === room && block._aligned === widest) continue;
    block._aligned = widest;
    block.style.setProperty('--lhs', Math.ceil(widest) + 'px');
    if (block._original) block.innerHTML = block._original;
    else block._original = block.innerHTML;
    block._fitWidth = room;
    block.classList.remove('nb-continued');
    line.classList.remove('nb-full');
    block.style.fontSize = '';
    const size = parseFloat(getComputedStyle(block).fontSize);
    const width = (n: any) => n?.getBoundingClientRect().width || 0;
    const lhs = width(block.querySelector('.nb-lhs math')),
      rhs = width(block.querySelector('.nb-rhs math'));
    const total = lhs ? Math.max(widest, lhs) + size * 1.65 + rhs : width(block.querySelector('math'));
    const caption = line.querySelector('.nb-comment');
    if (
      total + 6 > room ||
      block.scrollWidth > block.clientWidth + 1 ||
      (caption && room - total < Math.min(155, caption.textContent.length * 6 + 18))
    )
      line.classList.add('nb-full');
    if (total + 6 <= room) continue;
    block.classList.add('nb-continued');
    for (const span of block.children) {
      if (!span.querySelector('math')) continue;
      const available = room - (span.classList.contains('nb-lhs') ? size * 1.65 : size * 0.65) - 8;
      if (width(span.querySelector('math')) > available) breakMath(span, available);
    }
  }
}
export { esc, math, build, body, fit };
