// Per-model reading settings shared by the Math pane and the web notebook.
import { fit, notation, setRange } from './math-layout.js';
import type { MathResponse } from './math-view.js';

const modes = ['Compact', 'Explicit', 'Expanded'];
type Settings = {
  mode: string;
  rows: Record<string, string>;
  aliases: Record<string, string>;
  unpack: string[];
  follow?: { name: string; index: number };
};
const readers = new Map<string, Settings>();
export const readingChanges = new EventTarget();

function settings(path: string): Settings {
  if (!readers.has(path))
    readers.set(path, {
      mode: 'compact',
      rows: Object.create(null),
      aliases: Object.create(null),
      unpack: [],
    });
  return readers.get(path)!;
}

export function presentation(path: string) {
  return settings(path);
}

export function follow(path: string, name: string, index = 1) {
  const state = settings(path);
  if (name) state.follow = { name, index };
  else delete state.follow;
  changed(path);
}

function changed(path: string) {
  readingChanges.dispatchEvent(new CustomEvent('change', { detail: path }));
}

export function setRowMode(path: string, name: string, mode: string) {
  const state = settings(path);
  if (!mode) delete state.rows[name];
  else state.rows[name] = mode;
  changed(path);
}

function toggleVector(path: string, key: string) {
  const state = settings(path);
  state.unpack = state.unpack.includes(key) ? state.unpack.filter((k) => k !== key) : [...state.unpack, key];
  changed(path);
}

function selector(path: string, name?: string) {
  const state = settings(path);
  const picker = document.createElement('select');
  picker.className = name ? 'fp-row-mode' : 'fp-math-mode';
  picker.setAttribute('aria-label', name ? 'Notation for ' + name : 'Equation detail');
  if (name) picker.add(new Option('Default', ''));
  for (const label of modes) picker.add(new Option(label, label.toLowerCase()));
  picker.value = name ? state.rows[name] || '' : state.mode;
  picker.onclick = (e) => e.stopPropagation();
  picker.onchange = () => {
    if (name) return setRowMode(path, name, picker.value);
    state.mode = picker.value;
    state.rows = Object.create(null);
    state.unpack = [];
    changed(path);
  };
  return picker;
}

export function controls(path: string, response: MathResponse, article: HTMLElement) {
  const state = settings(path);
  const bar = document.createElement('div');
  bar.className = 'fp-reading';
  const key = document.createElement('details');
  key.className = 'fp-symbols';
  const title = document.createElement('summary');
  title.textContent = 'Notation';
  key.append(title);
  const groups = new Map<string, string>();
  const entries = response.notation ?? [];
  const labels = new Map<string, string>();
  for (const n of entries) {
    if (!n.name.startsWith('alias:') && !n.name.startsWith('@')) continue;
    const line = document.createElement('div');
    line.className = 'fp-definition';
    const formula = document.createElement('span');
    formula.innerHTML = '<math>' + n.mathml + '</math>';
    if (n.name.startsWith('@')) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.textContent = state.unpack.includes(n.name) ? 'Group' : 'Expand';
      btn.onclick = () => toggleVector(path, n.name);
      groups.set(n.name, n.name.slice(1).split(',').join(', '));
      line.append(formula, btn);
    } else {
      const original = n.name.slice(6);
      labels.set(original, formula.textContent || original);
      const code = document.createElement('code');
      code.textContent = original;
      line.append(formula, code);
    }
    key.append(line);
  }
  const form = document.createElement('form');
  const target = document.createElement('select');
  target.setAttribute('aria-label', 'Source name');
  const names = new Set(response.bindings.flatMap((b) => b.names));
  for (const path of labels.keys()) names.add(path);
  for (const name of names) target.add(new Option(name, name));
  const symbol = document.createElement('input');
  symbol.placeholder = 'e.g. sigma_y';
  symbol.setAttribute('aria-label', 'Display name');
  symbol.pattern = '[A-Za-z][A-Za-z0-9_]*';
  symbol.maxLength = 64;
  const sync = () => {
    symbol.value = state.aliases[target.value] ?? '';
  };
  target.onchange = sync;
  sync();
  const apply = document.createElement('button');
  apply.textContent = 'Set';
  form.append(target, symbol, apply);
  form.onsubmit = (e) => {
    e.preventDefault();
    if (!target.value) return;
    if (symbol.value) state.aliases[target.value] = symbol.value;
    else delete state.aliases[target.value];
    state.mode = 'compact';
    changed(path);
  };
  const hint = document.createElement('small');
  hint.textContent =
    'Compact names apply to this view. To save one in the model, write # @math name = symbol on its own line.';
  key.append(form, hint);
  const toggle = document.createElement('button');
  toggle.type = 'button';
  toggle.textContent = 'Notation';
  toggle.setAttribute('aria-expanded', 'false');
  toggle.onclick = () => {
    key.open = !key.open;
    toggle.setAttribute('aria-expanded', String(key.open));
    if (key.open) key.scrollIntoView({ block: 'nearest' });
  };
  bar.append(selector(path), toggle);
  const current = state.follow;
  if (current) {
    const row = response.bindings.find((b) => b.name === current.name);
    const count = row?.range?.count;
    const label = document.createElement('label');
    label.textContent = current.name + ' ';
    const input = document.createElement('input');
    input.type = 'number';
    input.min = '1';
    if (count) input.max = String(count);
    input.dataset.observe = '';
    input.value = String(current.index);
    input.setAttribute('aria-label', 'Observation');
    input.onchange = () => {
      if (input.value && input.validity.valid) follow(path, current.name, Number(input.value));
    };
    const stop = document.createElement('button');
    stop.type = 'button';
    stop.textContent = '×';
    stop.setAttribute('aria-label', 'Stop following');
    stop.onclick = () => follow(path, '');
    label.append(input, stop);
    bar.append(label);
  }
  for (const btn of article.querySelectorAll<HTMLButtonElement>('button.nb-range')) {
    const id =
      btn.closest('[data-cell]')?.getAttribute('data-cell') ||
      btn.closest('mtr[data-flatppl-binding]')?.getAttribute('data-flatppl-binding');
    if (!id) continue;
    btn.title = 'Follow an observation through ' + id;
    btn.onclick = (e) => {
      e.stopPropagation();
      follow(path, id);
    };
  }
  key.ontoggle = () => toggle.setAttribute('aria-expanded', String(key.open));
  article.prepend(key);
  for (const ref of article.querySelectorAll<Element>(
    '[data-flatppl-group],[data-flatppl-path],math [data-flatppl-ref]'
  )) {
    const group = ref.getAttribute('data-flatppl-group');
    const original = ref.getAttribute('data-flatppl-path') || ref.getAttribute('data-flatppl-ref');
    if (group && groups.has(group) && !ref.closest('.fp-definition,.flatppl-notation')) {
      ref.setAttribute('title', 'Expand ' + groups.get(group));
      ref.setAttribute('role', 'button');
      ref.setAttribute('tabindex', '0');
    } else if (original && labels.has(original)) ref.setAttribute('title', original);
  }
  const expand = (e: Event) => {
    const group = (e.target as Element)
      .closest('[data-flatppl-group][role=button]')
      ?.getAttribute('data-flatppl-group');
    if (!group || !groups.has(group)) return;
    e.preventDefault();
    e.stopPropagation();
    toggleVector(path, group);
  };
  article.onclick = expand;
  article.onkeydown = (e) => {
    if (e.key === 'Enter' || e.key === ' ') expand(e);
  };
  return bar;
}

export function mountReading(el: HTMLElement, path: string, response: MathResponse) {
  const article = el.querySelector<HTMLElement>('.flatppl-doc');
  if (!article) return;
  // A display in the author's prose can contain several equations separated
  // by a comma and a quad. Let those equations wrap as independent units.
  for (const row of article.querySelectorAll('math[display=block] > mrow:only-child')) {
    const gaps = [...row.querySelectorAll(':scope > mo + mspace[width="1em"], :scope > mo + mspace[width="2em"]')]
      .filter((gap) => gap.previousElementSibling?.textContent === ',');
    if (!gaps.length) continue;
    const display = document.createElement('div');
    display.className = 'fp-display';
    const original = row.parentElement!;
    for (const gap of gaps) {
      const group = row.cloneNode(false);
      while (row.firstChild && row.firstChild !== gap) group.appendChild(row.firstChild);
      const part = original.cloneNode(false);
      part.appendChild(group);
      display.append(part);
      gap.remove();
    }
    original.replaceWith(display);
    display.append(original);
  }
  const bindings = new Map(response.bindings.map((b) => [b.name, b]));
  const grids = dataGrids(article, response);
  for (const row of article.querySelectorAll('mtr[data-flatppl-binding]')) {
    const name = row.getAttribute('data-flatppl-binding')!;
    const binding = bindings.get(name);
    if (!binding?.mathml || row.querySelector('.flatppl-row-diag')) continue;
    const formula = notation(binding);
    if (!formula) continue;
    // Keep the original mtr for focus and links. mtext is the MathML
    // integration point for wrapping equations and HTML tables.
    const td = document.createElementNS(row.namespaceURI, 'mtd');
    const text = document.createElementNS(row.namespaceURI, 'mtext');
    const line = document.createElement('div');
    line.className = 'fp-equation';
    line.innerHTML = '<div class="nb-formula">' + formula + '</div>';
    const rhs = line.querySelector<HTMLElement>('.nb-rhs');
    const grid = grids.get(name);
    if (rhs && grid) {
      // Remove only the heading of the table we move out of the appendix.
      grid.previousElementSibling?.remove();
      rhs.parentElement!.classList.add('fp-table');
      rhs.replaceChildren(grid);
    }
    setRange(line, binding.range);
    const caption = row.querySelector('.flatppl-caption');
    const note = document.createElement('div');
    note.className = 'fp-caption';
    if (caption) note.append(caption);
    // The renderer also emits the range as plain text in the annotation.
    const label = binding.annotation
      ?.split('; ')
      .filter((s) => s !== line.dataset.range && !(rhs && grid && s.endsWith('see the data appendix')))
      .join('; ');
    if (label) {
      const detail = document.createElement('span');
      detail.className = 'fp-detail';
      detail.textContent = label;
      note.append(detail);
    }
    if (note.childNodes.length) line.append(note);
    line.append(selector(path, name));
    text.append(line);
    td.append(text);
    row.replaceChildren(td);
    row.classList.add('fp-row');
  }
  const appendix = article.querySelector('.flatppl-data');
  if (appendix && !appendix.querySelector('.flatppl-data-grid, .flatppl-data-value')) appendix.remove();
  const bar = controls(path, response, article);
  bar.classList.add('fp-math-controls');
  article.before(bar);
  const observer = new ResizeObserver(() => (article.isConnected ? fit(article) : observer.disconnect()));
  observer.observe(article);
  document.fonts.ready.then(() => fit(article, Infinity, true));
}

export function dataGrids(root: ParentNode, response: MathResponse) {
  const aliases = new Map((response.notation ?? []).map((n) => [n.name, n.mathml]));
  const grids = new Map<string, HTMLElement>();
  for (const table of root.querySelectorAll<HTMLTableElement>('.flatppl-data-grid')) {
    const name = table.previousElementSibling
      ?.querySelector('[data-flatppl-ref]')
      ?.getAttribute('data-flatppl-ref');
    if (!name || !table.tHead) continue;
    const headings = [...table.tHead.rows[0].cells];
    if (
      headings.length === 2 &&
      !headings[0].dataset.flatpplColumn &&
      headings[0].textContent === 'index' &&
      headings[1].textContent === 'value'
    )
      continue;
    const selected = response.bindings.find((b) => b.name === name)?.range?.selected;
    const box = document.createElement('div');
    box.className = 'fp-data';
    const body = table.tBodies[0];
    table.setAttribute('aria-label', name);
    const count = body.rows.length;
    for (const th of headings) {
      const field = th.dataset.flatpplColumn || th.textContent || '';
      const alias = aliases.get('alias:' + name + '.' + field);
      th.title = name + '.' + field;
      if (alias) th.innerHTML = '<math>' + alias + '</math>';
    }
    const scroll = document.createElement('div');
    scroll.className = 'fp-data-scroll';
    table.replaceWith(box);
    if (selected) {
      const row = body.rows[selected - 1];
      if (row) {
        row.dataset.follow = '';
        requestAnimationFrame(() => {
          scroll.scrollTop = row.offsetTop - scroll.clientHeight / 2;
        });
      }
    }
    scroll.append(table);
    box.append(scroll);
    if (count > 3) {
      const button = document.createElement('button');
      button.type = 'button';
      box.append(button);
      const change = (full: boolean) => {
        button.setAttribute('aria-expanded', String(full));
        button.textContent = full ? 'Show fewer rows' : 'Show all ' + count + ' rows';
        box.classList.toggle('fp-data-all', full);
      };
      change(!!selected);
      button.onclick = () => change(button.getAttribute('aria-expanded') !== 'true');
    }
    box.onclick = (e) => e.stopPropagation();
    grids.set(name, box);
  }
  return grids;
}
