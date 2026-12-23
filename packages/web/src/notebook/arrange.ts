// Bind the independent reading order to source cells. A missing binding
// remains in the document so it can resolve after the next source edit.
import type { Cell as Reference, Notebook } from '@flatppl/notebook';
import type { Cell } from './notation.js';

export type Layout = Pick<Notebook, 'cells' | 'layout' | 'variants' | 'activeVariant'>;

export function arrangement(source: Cell[], previous?: Layout) {
  const cells: Layout['cells'] = Object.create(null);
  const ids = new Map<string, string[]>();
  const row = new Map<string, Cell>();
  const key = (ref: Reference) => ref.kind === 'binding' ? ref.binding : ':' + ref.line;
  if (previous) for (const [id, ref] of Object.entries(previous.cells)) {
    if (ref.kind === 'code' && ref.base) continue;
    cells[id] = ref;
    if (ref.kind !== 'source' && ref.kind !== 'binding') continue;
    const name = key(ref);
    if (!ids.has(name)) ids.set(name, []);
    ids.get(name)!.push(id);
  }
  let n = 0;
  for (const c of source) {
    const ref: Reference = c.type === 'eq' ? { kind: 'binding', binding: c.id } : { kind: 'source', line: c.first + 1 };
    const views = ids.get(key(ref));
    if (views) {
      for (const id of views) row.set(id, c);
      continue;
    }
    let id: string;
    do { id = 'c' + ++n; } while (Object.hasOwn(cells, id));
    cells[id] = ref;
    row.set(id, c);
  }
  const views = previous?.layout.filter(id => Object.hasOwn(cells, id)) ?? [];
  const layout = !previous || (previous.layout.length && !views.length) ? [...row.keys()] : views;
  const shown = new Set(layout);
  const rest = Object.keys(cells).filter(id => !shown.has(id));
  return { cells, layout, rest, row, ordered: layout.flatMap(id => row.get(id) ?? []) };
}

export function arrangeCells(source: Cell[], previous: Layout | undefined, apply: (next?: Layout) => void) {
  const { cells, layout, rest, row } = arrangement(source, previous);
  const dialog = document.createElement('dialog');
  dialog.className = 'nb-ui nb-arrange';
  dialog.setAttribute('aria-label', 'Arrange cells');
  dialog.innerHTML = '<h2>Arrange cells</h2><p>Choose which cells to show. The source stays in its original order.</p>' +
    '<ol></ol><footer><button>Source order</button><button>Cancel</button><button>Apply</button></footer>';
  const list = dialog.querySelector('ol')!;
  const selected = new Set(layout);
  for (const id of [...layout, ...rest]) {
    const ref = cells[id];
    const c = row.get(id);
    const linked = ref.kind === 'source' || ref.kind === 'binding';
    const label = ref.kind === 'binding' ? ref.binding : ref.kind === 'source'
      ? c?.raw.trim().replace(/^\s*[#%\s]+/, '').split('\n')[0] || id
      : ref.kind + ' · ' + ('lines' in ref ? ref.lines[0] || id : ref.run);
    const item = document.createElement('li');
    item.dataset.id = id;
    item.innerHTML = '<label><input type="checkbox"><span></span></label><button>↑</button><button>↓</button>';
    item.querySelector('span')!.textContent = c || !linked ? label : label + ' (missing)';
    item.querySelector('input')!.checked = selected.has(id);
    const [up, down] = item.querySelectorAll('button');
    up.setAttribute('aria-label', 'Move ' + label + ' up');
    down.setAttribute('aria-label', 'Move ' + label + ' down');
    up.onclick = () => {
      item.previousElementSibling?.before(item);
      up.focus();
    };
    down.onclick = () => {
      item.nextElementSibling?.after(item);
      down.focus();
    };
    list.append(item);
  }
  const [reset, cancel, save] = dialog.querySelectorAll('footer button');
  reset.addEventListener('click', () => { dialog.close();
    if (Object.values(cells).every(c => c.kind === 'binding' || c.kind === 'source')) apply();
    else apply({ cells, layout: [...row.keys(), ...Object.keys(cells).filter(id => !row.has(id))] }); });
  cancel.addEventListener('click', () => dialog.close());
  save.addEventListener('click', () => {
    const order = [...list.querySelectorAll('li')].filter(li => li.querySelector('input')!.checked);
    dialog.close();
    apply({ cells, layout: order.map(li => li.dataset.id!) });
  });
  document.body.append(dialog);
  dialog.addEventListener('close', () => dialog.remove(), { once: true });
  dialog.showModal();
}
