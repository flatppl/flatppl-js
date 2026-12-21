// The playground's Rust renderer supplies the math and sanitised markup.
// Keep symbol references when compacting a few common matrix idioms.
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
function notation(binding: any, bindings: any) {
  const tpl = document.createElement('template');
  tpl.innerHTML = binding.mathml || '';
  const eq = tpl.content.querySelector('math > mrow');
  if (!eq) return null;
  for (const row of [...eq.querySelectorAll('mrow')].reverse()) {
    const [fn, op, args] = row.children;
    if (fn?.localName !== 'mi' || op?.textContent !== '\u2061' || !args || fn.hasAttribute('data-flatppl-ref'))
      continue;
    const name = fn.textContent;
    const seq = args.children[1];
    if (name === 'lengthof') fn.textContent = 'len';
    if (name === 'ones' && args.children.length === 3 && seq?.firstElementChild?.textContent === 'len') {
      row.innerHTML = '<msub><mn>𝟏</mn>' + seq.outerHTML + '</msub>';
    }
    if (seq?.localName !== 'mrow' || !['diag', 'colstack', 'rowstack'].includes(name)) continue;
    if (seq.firstElementChild?.textContent !== '(' || seq.lastElementChild?.textContent !== ')') continue;
    const items = [...seq.children].slice(1, -1);
    if (items.length < 3 || !items.every((c, i) => i % 2 === 0 || c.textContent === ',')) continue;
    if (name === 'diag') {
      args.innerHTML = '<mo>(</mo>' + items.map((t) => t.outerHTML).join('') + '<mo>)</mo>';
    } else {
      const cells = items.filter((_, i) => !(i % 2)).map((c) => '<mtd>' + c.outerHTML + '</mtd>');
      const grid = cells.join(name === 'rowstack' ? '</mtr><mtr>' : '');
      row.innerHTML = '<mo>[</mo><mtable><mtr>' + grid + '</mtr></mtable><mo>]</mo>';
    }
  }
  // Reuse the likelihood's argument list in the integral shown by mathdoc.
  const integrand = [...eq.querySelectorAll('msub')].find(
    (op) => op.firstElementChild?.textContent === '∫'
  )?.nextElementSibling;
  if (integrand && integrand.children.length === 4 && integrand.children[2].textContent === 'd') {
    const term = integrand.firstElementChild!;
    const likelihood = bindings.find((b: any) => b.name === term.getAttribute('data-flatppl-ref'));
    if (likelihood) {
      const lhs = document.createElement('template');
      lhs.innerHTML = likelihood.mathml;
      const expression = lhs.content.querySelector('math > mrow > mrow:first-child');
      if (expression?.children[1]?.textContent === '\u2061' && expression.children.length === 3) {
        integrand.append(expression.lastElementChild!.cloneNode(true));
        term.replaceWith(expression);
      }
    }
  }
  for (const mo of eq.querySelectorAll('mo')) {
    if (mo.textContent === '\u2062') {
      mo.setAttribute('lspace', '0.06em');
      mo.setAttribute('rspace', '0.06em');
    }
  }
  const parts = [...eq.children];
  if (parts.length !== 3 || parts[1].localName !== 'mo') {
    return '<span class="nb-wide">' + math(eq.outerHTML) + '</span>';
  }
  return ['lhs', 'op', 'rhs']
    .map((cls, i) => '<span class="nb-' + cls + '">' + math(parts[i].outerHTML) + '</span>')
    .join('');
}

// Keep the viewer's MathML rows for keyboard navigation, focus and links.
// Change only the equation cells. Documentation and diagnostics stay intact.
export function formatMath(el: HTMLElement, bindings: import('../../../viewer/src/math-view.js').MathBinding[]) {
  const article = el.querySelector<HTMLElement>('.flatppl-doc');
  if (!article) return;
  const byName = new Map(bindings.map((b) => [b.name, b]));
  article.classList.add('nb-scroll', 'nb-article');
  for (const row of article.querySelectorAll('mtr[data-flatppl-binding]')) {
    const id = row.getAttribute('data-flatppl-binding')!;
    const binding = byName.get(id);
    if (!binding?.mathml || row.children.length < 3 || row.querySelector('.flatppl-row-diag')) continue;
    const formula = notation(binding, bindings);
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
    td.append(text);
    row.replaceChildren(td);
    row.classList.add('nb-sheet-row');
  }
  fit(article);
  new ResizeObserver(() => fit(article)).observe(article);
}

function build(api: any, source: string, context: any) {
  const { path } = context;
  const processOpts = { path, bundle: engineBundle(context) };
  const { full, analysis: a, executable, errors } = analyseDraft(FE, source, processOpts);
  const rust = JSON.parse(
    api.render_math(
      JSON.stringify({
        source: executable,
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
    if (!s || /^flatppl_compat\s*=/.test(s)) continue;
    if (s.startsWith('###')) {
      const start = i;
      if (!s.slice(3).includes('###')) while (i + 1 < lines.length && !lines[++i].trim().startsWith('###')) {}
      const text = lines
        .slice(start, i + 1)
        .join('\n')
        .replace(/^\s*###/, '')
        .replace(/###\s*$/, '')
        .trim();
      const html = text
        .split(/\n\s*\n/)
        .map(
          (p: any) =>
            '<p class="nb-note">' +
            p
              .split('$')
              .map((part: any, k: any) =>
                k % 2 && window.FlatPPLViewer?.renderMath ? window.FlatPPLViewer.renderMath(part, false) : esc(part)
              )
              .join('') +
            '</p>'
        )
        .join('');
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
      const short = lines[last].slice(a.bindings.get(b.name)?.node.loc?.end?.col ?? lines[last].length).trim();
      const comment = short.startsWith('#')
        ? esc(short.slice(1).trim())
        : short.startsWith('%')
          ? b.doc?.html || esc(short.slice(1).trim())
          : '';
      const formula = notation(b, rust.bindings);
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
      add(i, i, { id: 'note-' + i, type: 'doc', html: '<p class="nb-note">' + esc(s.slice(1).trim()) + '</p>' });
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
    if (group && ['|', '+', '−', '∼', '⋅', '×'].includes(op)) {
      groups.push(group);
      group = '';
    }
    if (op === '|') condition = true;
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
function fit(root: any, limit = Infinity) {
  const blocks = [...root.querySelectorAll('.nb-face .nb-formula,.nb-sheet-row .nb-formula')];
  for (const block of blocks) {
    const line = block.closest('.nb-line');
    if (!line || !line.offsetWidth) continue;
    const room = Math.min(limit, line.clientWidth - 14);
    if (block._fitWidth === room) continue;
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
    const total = lhs ? Math.max(size * 2.4, lhs) + size * 1.65 + rhs : width(block.querySelector('math'));
    if (total + 6 > room || block.scrollWidth > block.clientWidth + 1) line.classList.add('nb-full');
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
