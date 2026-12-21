// The reading pane and the editor both wrap long MathML expressions.
// Each host places captions, range controls and tables in its own layout.
import type { MathBinding } from './math-view.js';

export const math = (s: string) => '<math display="inline" displaystyle="true">' + s + '</math>';
export function notation(binding: MathBinding) {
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

// A MathML expression is one unbreakable box in browsers. Keep fractions,
// powers and subscripts atomic, and wrap the lists or sums around them.
function breakMath(span: Element, room: number) {
  const original = span.querySelector(':scope > math');
  if (!original) return;
  const tokens: Element[] = [];
  function visit(node: Element) {
    if (node.localName === 'mrow' && !node.hasAttribute('data-flatppl-ref')) {
      for (const child of node.children) visit(child);
    } else tokens.push(node);
  }
  for (const n of original.children) visit(n);
  const groups = [];
  let group = '',
    condition = false;
  for (const tok of tokens) {
    const op = tok.localName === 'mo' ? tok.textContent || '' : '';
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
      for (const t of m.firstElementChild!.children) {
        bit += t.outerHTML;
        if (t.localName === 'mo' && [',', '='].includes(t.textContent || '')) {
          bits.push(bit);
          bit = '';
        }
      }
      if (bit) bits.push(bit);
      if (bits.length > 1) m.outerHTML = bits.map((s) => math('<mrow>' + s + '</mrow>')).join('');
    }
  }
}
export function setRange(line: HTMLElement | null, bounds?: MathBinding['range']) {
  if (!line || !bounds?.symbol) return;
  line.dataset.range =
    bounds.symbol + ' = ' + (bounds.selected ? bounds.selected + ' of ' : '1, …, ') + bounds.count;
  const range = document.createElement('button');
  range.type = 'button';
  range.className = 'nb-range nb-ui';
  range.textContent = line.dataset.range;
  line.append(range);
}

type Formula = HTMLElement & { _original?: string; _aligned?: number; _fitWidth?: number };

export function fit(root: HTMLElement, limit = Infinity, force = false) {
  const blocks = [...root.querySelectorAll<Formula>('.nb-face .nb-formula, .fp-equation > .nb-formula')];
  const reading = root.classList.contains('flatppl-doc');
  let widest = 0;
  for (const block of blocks) {
    const w = block.querySelector('.nb-lhs math')?.getBoundingClientRect().width || 0;
    const room = block.parentElement!.clientWidth;
    if (w <= (reading ? room * 0.35 : Math.min(115, room * 0.28))) widest = Math.max(widest, w);
  }
  for (const block of blocks) {
    const line = block.parentElement;
    if (!line || !line.offsetWidth) continue;
    const room = Math.min(limit, line.clientWidth - parseFloat(getComputedStyle(line).paddingRight));
    if (!force && block._fitWidth === room && block._aligned === widest) continue;
    block._fitWidth = room;
    block._aligned = widest;
    block.style.setProperty('--lhs', Math.ceil(widest) + 'px');
    // Keep the live disclosure intact on resize. When even the first few
    // columns would be squeezed out, give the table a line of its own.
    if (block.classList.contains('fp-table')) {
      const left = block.querySelector('.nb-lhs math')!.getBoundingClientRect().width;
      const columns = block.querySelector('table')!.scrollWidth;
      const size = parseFloat(getComputedStyle(block).fontSize);
      block.classList.toggle('nb-continued', Math.max(widest, left) + 1.65 * size + Math.min(columns, 8 * size) + 3 > room);
      continue;
    }
    if (block._original) block.innerHTML = block._original;
    else block._original = block.innerHTML;
    block.classList.remove('nb-continued');
    line.classList.remove('nb-full');
    block.style.fontSize = '';
    const size = parseFloat(getComputedStyle(block).fontSize);
    const width = (n: Element | null) => n?.getBoundingClientRect().width || 0;
    const lhs = width(block.querySelector('.nb-lhs math')),
      rhs = width(block.querySelector('.nb-rhs math'));
    const total = lhs ? Math.max(widest, lhs) + size * 1.65 + rhs : width(block.querySelector('math'));
    const caption = line.querySelector('.nb-comment');
    if (
      total + 6 > room ||
      block.scrollWidth > block.clientWidth + 1 ||
      (caption && room - total < Math.min(155, (caption.textContent || '').length * 6 + 18))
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
