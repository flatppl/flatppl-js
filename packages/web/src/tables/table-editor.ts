import { readModel, changeSource, type Change, type Cell, type Column, type Slice } from './source.js';
import { readFile, formats, binary, problem, type FileTable } from './files.js';

type Host = {
  path: string | null;
  source: string;
  context: any;
  read(key: string): Promise<Uint8Array | null>;
  change(key: string, changes: Change[]): void;
  history(redo: boolean): void;
  save(): void;
  saveFile(name: string, bytes: Uint8Array): Promise<string>;
  notify(msg: string): void;
};
type Address = { r: number; c: number };
type Conflict = { name: string; index: number; draft: string; current: string };
interface Settings {
  members: string[];
  sheet: string;
  order?: Record<string, string[]>;
  axes: Slice;
  widths: Record<string, number>;
  filter: string;
  sort?: { key: string; asc: boolean };
  pending?: { at: number; values: Record<string, string> };
  repairs: Change[];
  refs: Column[];
  conflicts: Conflict[];
}
const blank = (): Settings => ({
  members: [],
  sheet: '',
  axes: { row: 0, column: 1, fixed: [] },
  widths: {},
  filter: '',
  repairs: [],
  refs: [],
  conflicts: [],
});
const esc = (x: unknown) =>
  String(x ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('"', '&quot;')
    .replaceAll('>', '&gt;');
const base = (s: string) => s.split('/').at(-1)!;
const seq = (n: number) => Array.from({ length: n }, (_, i) => i);
const opt = (v: any, title: string, selected = false) =>
  '<option value="' + esc(v) + '"' + (selected ? ' selected' : '') + '>' + esc(title) + '</option>';
const paths: Record<string, string> = {
  grid: 'M2 3h16v14H2zM2 8h16M2 12.5h16M8 3v14',
  pop: 'M11 3h6v6M17 3l-8 8M8 4H3v13h13v-5',
  close: 'M5 5l10 10M5 15L15 5',
  add: 'M4 10h12M10 4v12',
  undo: 'M7 4L2 9l5 5M3 9h9a5 5 0 0 1 5 5',
  redo: 'M13 4l5 5-5 5M17 9H8a5 5 0 0 0-5 5',
  filter: 'M3 5h14M5.5 10h9M8 15h4',
  save: 'M3 3h12l2 2v12H3zM6 3v5h7V3M6 17v-6h8v6',
  down: 'M10 2v11M6 9l4 4 4-4M3 13v4h14v-4',
  trash: 'M3 5h14M8 5V3h4v2M5 5l1 12h8l1-12M8 8v6M12 8v6',
  check: 'M3 10l5 5 9-10',
  folder: 'M2 5h6l2 2h8v10H2zM2 9h16',
};
const icon = (key: string) => '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="' + paths[key] + '"/></svg>';
const btn = (key: string, title: string, glyph = '', label = '', disabled = false) =>
  '<button type="button" data-action="' +
  key +
  '" title="' +
  esc(title) +
  '" aria-label="' +
  esc(title) +
  '"' +
  (disabled ? ' disabled' : '') +
  '>' +
  (glyph ? icon(glyph) : '') +
  esc(label) +
  '</button>';
const textBytes = (text: string) => new TextEncoder().encode(text);
const fileText = (bytes: Uint8Array) => new TextDecoder().decode(bytes);
const keyFor = (path: string) => 'flatppl.table.' + path;
const engine = window.FlatPPLEngine;
function letter(i: number): string {
  return (i >= 26 ? letter(Math.floor(i / 26) - 1) : '') + String.fromCharCode(65 + (i % 26));
}
function load(path: string) {
  try {
    return JSON.parse(localStorage.getItem(keyFor(path)) || '{}');
  } catch {
    return {};
  }
}
export function mount(host: Host) {
  const app = document.getElementById('app')!;
  const root = document.createElement('section');
  root.id = 'table-drawer';
  root.setAttribute('aria-label', 'Table editor');
  const get = (sel: string) => root.querySelector<HTMLElement>(sel)!;
  let workspace = '',
    path = '',
    source = '',
    baseline = '',
    settings = blank(),
    model: ReturnType<typeof readModel> | null = null;
  let file: FileTable | null = null,
    fileBytes: Uint8Array | null = null,
    columns: Column[] = [],
    rows: number[] = [];
  let cursor = { r: 0, c: 0 },
    anchor = cursor,
    pop: Window | null = null,
    timer = 0,
    revision = 0;
  let editing = false,
    drawing = false,
    dragging = false,
    scrollX = 0,
    scrollY = 0,
    message = '',
    transient = false;
  const past: Column[][] = [],
    future: Column[][] = [];
  let original: Column[] = [];
  let fileInvalid = '';
  function adopt(incoming: FileTable, draft?: Column[], originalCells?: string[][]) {
    file = incoming;
    fileInvalid = '';
    original = structuredClone(file.columns);
    if (!draft || !originalCells) return;
    const same =
      originalCells.length === original.length &&
      original.every(
        (c, j) =>
          c.cells.length === originalCells[j]?.length && c.cells.every((v, i) => v.raw === originalCells[j][i])
      );
    if (same) {
      file.columns = draft;
      return;
    }
    // Keep edits from both views. Ask about only cells that changed twice.
    for (const c of draft) {
      const current = file.columns.find((t) => t.name === c.name);
      if (!current || c.field == null) continue;
      c.cells.forEach(({ raw }, i) => {
        const cell = current.cells[i],
          old = originalCells[c.field!]?.[i];
        if (!cell || raw === old || raw === cell.raw) return;
        if (cell.raw === old) cell.raw = cell.display = raw;
        else settings.conflicts.push({ name: c.name, index: i, draft: raw, current: cell.raw });
      });
    }
  }
  const table = () => model?.tables.get(settings.sheet);
  const data = () =>
    columns.filter(
      (c, i) =>
        !c.path &&
        c.formula == null &&
        (!c.rhs || !columns.slice(0, i).some((other) => other.rhs?.from === c.rhs!.from))
    );
  const structural = () => (!settings.sheet || !!table()) && !columns.some((c) => c.path) && data().length > 0;
  function failed(e: any) {
    message = e.message || String(e);
    const status = get('.te-message');
    if (status) {
      status.textContent = message;
      status.classList.add('bad');
    } else host.notify(message);
  }
  function persist() {
    if (!path) return;
    const state: any = { settings };
    if (model && source !== baseline) Object.assign(state, { baseline, source });
    if (file) {
      state.columns = file.columns;
      state.original = original.map((c) => c.cells.map((v) => v.raw));
      if (transient && fileBytes) state.bytes = Array.from(fileBytes);
    }
    try {
      localStorage.setItem(keyFor(path), JSON.stringify(state));
    } catch {
      failed(Error('Storage full. This draft only lives in this window.'));
    }
  }
  const parse = (s: string) => readModel(engine, s, host.context, settings.members, settings.repairs);
  const index = (r: number) => (settings.pending && r >= settings.pending.at ? r - 1 : r);
  function at(c: Column | undefined, r: number): Cell | undefined {
    if (!c || r == null) return;
    if (settings.pending?.at === r) {
      const raw = settings.pending.values[c.name] ?? '';
      return { raw, display: raw };
    }
    return c.cells[index(r)];
  }
  function write(changes: Change[], cells = false) {
    if (path !== host.path || host.source !== source) throw Error('The source changed. Review the current cells.');
    if (cells) for (const ch of changes) if (ch.insert === '') ch.insert = ' ';
    const next = changeSource(source, changes);
    if (next === source) return;
    editing = true;
    try {
      host.change(path, changes);
      source = next;
    } finally {
      editing = false;
    }
    const mapped: Change[] = [];
    for (const old of settings.repairs) {
      if (changes.some((ch) => ch.from < old.to && ch.to > old.from)) continue;
      const delta = changes.reduce((n, ch) => n + (ch.to <= old.from ? ch.insert.length - ch.to + ch.from : 0), 0);
      mapped.push({ ...old, from: old.from + delta, to: old.to + delta });
    }
    let shift = 0;
    for (const { from, to, insert } of changes) {
      if (cells) {
        const tokens = engine.tokenize('value = ' + insert);
        if (tokens.diagnostics.length || engine.parse(tokens.tokens).diagnostics.length)
          mapped.push({ from: from + shift, to: from + shift + insert.length, insert });
      }
      shift += insert.length - to + from;
    }
    settings.repairs = mapped;
    model = parse(source);
    persist();
  }
  function dock() {
    if (!path) return;
    pop = null;
    app.append(root);
    app.classList.add('has-table');
    root.classList.remove('te-pop');
    root.style.height = localStorage.getItem('flatppl.tableHeight') || '42vh';
  }
  function detach() {
    if (pop) {
      const w = pop;
      dock();
      w.close();
      draw();
      return;
    }
    const w = window.open('', '_blank', 'popup,width=1050,height=560');
    if (!w) throw Error('Allow pop-ups to detach the table.');
    w.document.title = base(path) + ' · FlatPPL';
    const html = w.document.documentElement;
    for (const a of document.documentElement.attributes) html.setAttribute(a.name, a.value);
    for (const style of document.querySelectorAll('link[rel=stylesheet],style')) {
      const copy = style.cloneNode(true) as HTMLLinkElement;
      if (style instanceof HTMLLinkElement) copy.href = style.href;
      w.document.head.append(copy);
    }
    w.document.body.style.margin = '0';
    pop = w;
    app.classList.remove('has-table');
    root.style.height = '100vh';
    root.classList.add('te-pop');
    w.document.body.append(root);
    w.addEventListener('pagehide', () => {
      if (pop === w) {
        dock();
        draw();
      }
    });
    window.addEventListener('pagehide', () => w.close(), { once: true });
    draw();
  }
  function close() {
    clearTimeout(timer);
    ++revision;
    persist();
    if (workspace) sessionStorage.removeItem('flatppl.table.open.' + workspace);
    path = '';
    app.classList.remove('has-table');
    root.remove();
    const w = pop;
    pop = null;
    w?.close();
  }
  function refreshColumns() {
    if (model) {
      const { arrays } = model;
      const vectors = [...arrays].filter(([, v]) => v.shape.length === 1).map(([k]) => k);
      settings.members = settings.members.filter((k) => vectors.includes(k));
      if (!settings.members.length) settings.members = vectors;
      if (settings.sheet && !arrays.has(settings.sheet) && !table()) settings.sheet = '';
      if (!settings.sheet && !vectors.length)
        settings.sheet = model.tables.keys().next().value || arrays.keys().next().value || '';
      const a = arrays.get(settings.sheet);
      const current = table();
      if (current) {
        const order = settings.order?.[settings.sheet] || [];
        columns = [...current.columns].sort((a, b) => {
          const rank = (c: Column) => (order.includes(c.name) ? order.indexOf(c.name) : order.length);
          return rank(a) - rank(b);
        });
      } else if (a) {
        if (!a.shape[settings.axes.row] || !a.shape[settings.axes.column]) settings.axes = blank().axes;
        columns = a.slice(settings.axes);
      } else columns = [...settings.members.map((k) => arrays.get(k)!.slice(blank().axes)[0]), ...settings.refs];
    } else if (file) columns = [...file.columns, ...settings.refs];
    const count = Math.max(0, ...columns.map((c) => c.cells.length)) + (settings.pending ? 1 : 0);
    rows = seq(count);
    const sort = settings.sort,
      order = columns.find((c) => c.name === sort?.key);
    if (sort && order)
      rows.sort((i, j) => {
        const a = at(order, i)?.display ?? '',
          b = at(order, j)?.display ?? '';
        const delta =
          a !== '' && b !== '' && Number.isFinite(+a) && Number.isFinite(+b) ? +a - +b : a.localeCompare(b);
        return sort.asc ? delta : -delta;
      });
    if (settings.filter)
      rows = rows.filter((i) =>
        columns.some((c) => at(c, i)?.display.toLowerCase().includes(settings.filter.toLowerCase()))
      );
    if (!rows.length && columns.length && !settings.filter) rows = [0];
    cursor = clamp(cursor);
    anchor = clamp(anchor);
  }
  function clamp(a: Address) {
    return { r: Math.max(0, Math.min(rows.length - 1, a.r)), c: Math.max(0, Math.min(columns.length - 1, a.c)) };
  }
  function select(a: Address, extend = false) {
    cursor = clamp(a);
    if (!extend) anchor = cursor;
    selection();
  }
  function range() {
    return [
      Math.min(cursor.r, anchor.r),
      Math.max(cursor.r, anchor.r),
      Math.min(cursor.c, anchor.c),
      Math.max(cursor.c, anchor.c),
    ];
  }
  function diagnostics() {
    const issues: string[] = [];
    if (fileInvalid) issues.push(fileInvalid);
    if (table() && model?.errors.size) issues.push([...model.errors.values()][0].message);
    for (const c of columns) {
      if (c.issue) issues.push(c.name + ' · ' + c.issue);
      if (file && !c.path)
        c.cells.forEach((v, i) => {
          v.issue = problem(v.raw, c.type);
          if (v.issue) issues.push(c.name + '[' + (i + 1) + '] · ' + v.issue);
        });
    }
    if (settings.pending) issues.push('Finish the new row or discard it.');
    if (settings.conflicts.length) issues.push('Resolve the conflicting cells.');
    if (model?.errors.size && !issues.length) issues.push([...model.errors.values()][0].message);
    return issues;
  }
  function axes() {
    const shape = model?.arrays.get(settings.sheet)?.shape;
    if (!shape || shape.length < 2) return '';
    const a = settings.axes;
    return (
      '<div class="te-axes">' +
      (['row', 'column'] as const)
        .map(
          (k) =>
            '<label>' +
            (k === 'row' ? 'Rows' : 'Columns') +
            '<select data-axis="' +
            k +
            '">' +
            shape.map((n, i) => opt(i, 'Axis ' + (i + 1) + ' · ' + n, i === a[k])).join('') +
            '</select></label>'
        )
        .join('') +
      shape
        .map((n, i) =>
          i === a.row || i === a.column
            ? ''
            : '<label>Axis ' +
              (i + 1) +
              '<input type="number" min="1" max="' +
              n +
              '" value="' +
              ((a.fixed[i] || 0) + 1) +
              '" data-fixed="' +
              i +
              '"></label>'
        )
        .join('') +
      '</div>'
    );
  }
  function toolbar() {
    const s = settings,
      p = s.pending,
      editingRows = structural() && !s.filter && !s.sort;
    const choices = model
      ? [...model.tables.keys()].map((name) => opt(name, name, s.sheet === name)).join('') +
        ([...model.arrays.values()].some((a) => a.shape.length === 1) ? opt('', 'Vectors', !s.sheet) : '') +
        [...model.arrays]
          .filter(([, a]) => a.shape.length > 1)
          .map(([name, a]) => opt(name, name + '   ' + a.shape.join(' × '), s.sheet === name))
          .join('')
      : opt('', base(path), true);
    return (
      '<div class="te-grip" title="Resize table"></div><div class="te-tools">' +
      '<div class="te-brand">' +
      icon('grid') +
      '<strong>Table</strong></div>' +
      '<select aria-label="Table" id="te-sheet"' +
      (p ? ' disabled' : '') +
      '>' +
      choices +
      '</select>' +
      btn('new', 'New table', 'add', 'New') +
      btn('open', 'Open data file', 'folder') +
      '<i></i>' +
      btn('columns', 'Choose columns or add a new column', 'add', 'Column', (!!s.sheet && !table()?.add) || !!p) +
      (p
        ? btn('discard', 'Discard new row', 'close', 'Discard row')
        : btn('insert', 'Insert row below', 'add', 'Row', !editingRows) +
          btn('delete', 'Delete selected rows', 'trash', '', !editingRows || !rows.length)) +
      '<i></i>' +
      btn('undo', 'Undo', 'undo') +
      btn('redo', 'Redo', 'redo') +
      '<label class="te-filter">' +
      icon('filter') +
      '<input id="te-filter" type="search" aria-label="Filter rows" placeholder="Filter rows" value="' +
      esc(s.filter) +
      '"></label>' +
      '<div class="te-space"></div><div class="te-end">' +
      btn(
        'save',
        file ? (path.startsWith('user/') ? 'Save data file' : 'Save a workspace copy') : 'Save source',
        'save',
        'Save'
      ) +
      (file ? btn('download', 'Download table', 'down') : '') +
      btn('pop', pop ? 'Dock table' : 'Pop out table', 'pop') +
      btn('close', 'Close table', 'close') +
      '</div></div>' +
      axes() +
      '<div class="te-panel" hidden></div>' +
      '<div class="te-formula"><span class="te-address"></span><span class="te-fx">ƒ<span>x</span></span>' +
      '<input id="te-code" autocomplete="off" spellcheck="false" aria-label="FlatPPL expression"><span class="te-mode"></span>' +
      btn('apply', 'Apply edit', 'check') +
      '</div>'
    );
  }
  function draw(focus = false) {
    if (!path) return;
    drawing = true;
    const prev = get('.te-scroll');
    if (prev) {
      scrollX = prev.scrollLeft;
      scrollY = prev.scrollTop;
    }
    refreshColumns();
    const issues = diagnostics();
    const head = columns
      .map((c, i) => {
        const sort = settings.sort?.key === c.name ? (settings.sort.asc ? ' ↑' : ' ↓') : '';
        const w = Number(settings.widths[c.name]) || 148;
        return (
          '<th style="width:' +
          w +
          'px" data-col="' +
          i +
          '"><button data-sort="' +
          i +
          '" title="Sort by ' +
          esc(c.name) +
          '"><span>' +
          esc(c.name) +
          sort +
          '</span><small>' +
          (c.path ? 'Read only' : c.formula != null ? 'ƒx · ' : '') +
          (c.path ? '' : esc(c.type)) +
          '</small></button>' +
          '<button class="te-more" aria-label="Options for ' +
          esc(c.name) +
          '" data-options="' +
          i +
          '">⋯</button><b data-width="' +
          i +
          '"></b></th>'
        );
      })
      .join('');
    const issue = issues[0] || '';
    const conflict = settings.conflicts[0];
    root.innerHTML =
      toolbar() +
      (conflict
        ? '<div class="te-conflict">' +
          esc(conflict.name) +
          '[' +
          (conflict.index + 1) +
          '] changed in both places. ' +
          btn('keep-source', 'Use source', '', 'Use source · ' + conflict.current) +
          btn('keep-draft', 'Use draft', '', 'Use draft · ' + conflict.draft) +
          '</div>'
        : '') +
      '<div class="te-scroll" role="region" aria-label="Table cells" tabindex="0">' +
      (columns.length
        ? '<table role="grid" aria-label="Data"><thead><tr><th class="te-corner">#</th>' +
          head +
          '</tr></thead><tbody></tbody></table>'
        : '<div class="te-empty">Choose an array or create a column. ' +
          btn('new', 'Create a table', 'add', 'New table') +
          '</div>') +
      '</div>' +
      '<div class="te-footer"><span>' +
      rows.length +
      ' rows · ' +
      columns.length +
      ' columns</span>' +
      (settings.sort
        ? btn('clear', 'Clear sort', 'close', 'View sort') +
          btn(
            'sort',
            'Apply sort to data',
            '',
            'Apply sort to data',
            !structural() || !!settings.filter || !!settings.pending
          )
        : '') +
      '<span class="te-message' +
      (issue || message ? ' bad' : '') +
      '" role="status">' +
      esc(
        message ||
          issue ||
          (settings.refs.length ? 'Rows locked across files' : file ? 'Draft in this browser' : 'Linked to source')
      ) +
      '</span>' +
      '<span class="te-path">' +
      esc(base(path)) +
      '</span></div>';
    if (file)
      for (const button of root.querySelectorAll<HTMLButtonElement>('[data-action=save],[data-action=download]'))
        button.disabled = !!issues.length;
    const scroll = get('.te-scroll');
    paint(scrollY);
    scroll.scrollLeft = scrollX;
    scroll.scrollTop = scrollY;
    scroll.onscroll = () => {
      if (rows.length > 150) paint(scroll.scrollTop);
    };
    selection();
    drawing = false;
    if (focus) scroll.focus({ preventScroll: true });
  }
  function paint(top: number) {
    const body = get('tbody');
    if (!body) return;
    const first = rows.length > 150 ? Math.max(0, Math.floor(top / 31) - 12) : 0;
    const last =
      rows.length > 150 ? Math.min(rows.length, first + Math.ceil(root.clientHeight / 31) + 30) : rows.length;
    if (body.dataset.top === String(first)) return;
    body.dataset.top = String(first);
    const spacer = (n: number) => (n > 0 ? '<tr aria-hidden="true" style="height:' + n * 31 + 'px"></tr>' : '');
    body.innerHTML =
      spacer(first) +
      rows
        .slice(first, last)
        .map((r, k) => {
          const cells = columns
            .map((c, i) => {
              const v = at(c, r),
                expr = v?.expression;
              const val = v?.display ?? '';
              return (
                '<td data-r="' +
                (first + k) +
                '" data-c="' +
                i +
                '" class="' +
                (!v ? 'outside ' : expr ? 'computed ' : '') +
                (v?.issue ? 'issue ' : '') +
                (c.path ? 'locked ' : '') +
                '" title="' +
                esc(v?.issue || c.path || c.formula || v?.raw) +
                '">' +
                (expr && c.formula == null ? '<em>ƒx</em>' : '') +
                (file && val === 'NA' ? '<span class="te-na">NA</span>' : esc(val)) +
                '</td>'
              );
            })
            .join('');
          return '<tr><th scope="row">' + (r === settings.pending?.at ? '＋' : r + 1) + '</th>' + cells + '</tr>';
        })
        .join('') +
      spacer(rows.length - last);
    mark();
  }
  function mark() {
    const [r1, r2, c1, c2] = range();
    for (const cell of root.querySelectorAll<HTMLElement>('td[data-c]')) {
      const r = Number(cell.dataset.r),
        c = Number(cell.dataset.c);
      cell.classList.toggle('picked', c >= c1 && c <= c2 && r >= r1 && r <= r2);
      cell.classList.toggle('current', c === cursor.c && r === cursor.r);
    }
  }
  function selection() {
    mark();
    const c = columns[cursor.c],
      r = rows[cursor.r],
      v = at(c, r);
    const input = get('#te-code') as HTMLInputElement;
    input.disabled = !c || !!c.path || r == null;
    input.value = c?.formula ?? v?.raw ?? '';
    input.placeholder = file ? 'Enter a value' : 'Type a FlatPPL expression';
    input.dataset.initial = input.value;
    get('.te-address').textContent = c && r != null ? letter(cursor.c) + (r + 1) : '—';
    get('.te-mode').textContent = c?.path
      ? 'Read only'
      : c?.formula != null
        ? c.matrix
          ? 'Whole array'
          : 'Whole column'
        : v?.expression
          ? 'Expression'
          : file
            ? 'Value'
            : 'FlatPPL';
    get('[data-action=apply]').toggleAttribute('disabled', input.disabled);
  }

  function changed() {
    message = '';
    if (file && path === host.path && !binary.test(path) && !diagnostics().length) {
      const current = host.source;
      const next = fileText(file.write(file.columns));
      if (current !== next) {
        editing = true;
        try {
          host.change(path, [{ from: 0, to: current.length, insert: next }]);
          source = next;
        } finally {
          editing = false;
        }
      }
    }
    persist();
    draw(true);
  }
  function fileEdit(fn: (cols: Column[]) => void) {
    const copy = structuredClone(file!.columns);
    fn(copy);
    past.push(file!.columns);
    future.length = 0;
    file!.columns = copy;
    refreshColumns();
  }
  function applyEdit() {
    const input = get('#te-code') as HTMLInputElement;
    if (input.disabled || input.value === input.dataset.initial) return;
    const c = columns[cursor.c];
    if (c.formula != null && c.rhs) {
      write([{ ...c.rhs, insert: input.value }], true);
      changed();
    } else paste([[input.value]], true);
  }
  function structure(map: (a: string[], c: Column) => string[]) {
    if (!structural()) throw Error('Edit rows in a single file with vector columns.');
    if (file)
      fileEdit((cols) =>
        cols.forEach((c) => {
          c.cells = map(
            c.cells.map((v) => v.raw),
            c
          ).map((raw) => ({ raw, display: raw }));
        })
      );
    else {
      const edits = data().map((c) => {
        const values = map(
          c.cells.map((v) => v.raw),
          c
        );
        if (values.some((s) => !s)) throw Error('Fill the missing cells first.');
        return { ...c.rhs!, insert: '[' + values.join(', ') + ']' };
      });
      write(edits);
    }
    changed();
  }
  function paste(block: string[][], bar = false) {
    if (!block.length) return;
    const p = settings.pending;
    if (p) {
      if (block.length !== 1 || rows[cursor.r] !== p.at) throw Error('Finish the new row first.');
      const slice = columns.slice(cursor.c, cursor.c + block[0].length);
      if (slice.length !== block[0].length || slice.some((c) => c.formula != null || c.path))
        throw Error('Paste crosses a computed or read-only cell.');
      slice.forEach((c, j) => (p.values[c.name] = block[0][j]));
      if (data().every((c) => p.values[c.name])) {
        settings.pending = undefined;
        structure((values, c) => {
          values.splice(p.at, 0, p.values[c.name]);
          return values;
        });
      } else changed();
      return;
    }
    const edits = new Map<number, Map<number, string>>();
    const [r1, r2, c1, c2] = range();
    const fill = !bar && block.length === 1 && block[0].length === 1;
    const startR = bar ? cursor.r : r1,
      startC = bar ? cursor.c : c1;
    const height = fill ? r2 - r1 + 1 : block.length;
    for (let i = 0; i < height; ++i) {
      const row = block[fill ? 0 : i],
        rl = startR + i,
        r = rows[rl] ?? rl;
      for (let j = 0; j < (fill ? c2 - c1 + 1 : row.length); ++j) {
        const ci = startC + j,
          c = columns[ci];
        if (!c || c.path || c.formula != null || (!bar && c.cells[r]?.expression))
          throw Error('Paste crosses a computed or read-only cell. No cells changed.');
        if (r >= c.cells.length && (c.matrix || settings.sort || settings.filter || settings.refs.length))
          throw Error('Clear the view or select an existing row.');
        if (!edits.has(ci)) edits.set(ci, new Map());
        edits.get(ci)!.set(r, row[fill ? 0 : j]);
      }
    }
    if (file)
      fileEdit((cols) => {
        let n = cols[0].cells.length;
        for (const [ci, rows] of edits)
          for (const [r, raw] of rows) {
            cols[ci].cells[r] = { raw, display: raw };
            n = Math.max(n, r + 1);
          }
        for (const c of cols) for (let i = 0; i < n; ++i) c.cells[i] ??= { raw: '', display: '' };
      });
    else {
      const changes: Change[] = [];
      for (const [ci, entries] of edits) {
        const c = columns[ci];
        const appended: string[] = [];
        for (const [r, raw] of entries) {
          const value = c.cells[r];
          if (value?.span) changes.push({ ...value.span, insert: raw });
          else if (r === c.cells.length + appended.length) appended.push(raw);
          else throw Error('Fill the shorter column from its first empty cell.');
        }
        if (appended.length) {
          const end = c.cells.at(-1)?.span?.to ?? c.rhs!.from + 1;
          changes.push({ from: end, to: end, insert: (c.cells.length ? ', ' : '') + appended.join(', ') });
        }
      }
      write(changes, true);
    }
    changed();
  }
  function history(redo: boolean) {
    if (!file) {
      host.history(redo);
      return;
    }
    const next = (redo ? future : past).pop();
    if (next) {
      (redo ? past : future).push(file.columns);
      file.columns = next;
      refreshColumns();
      changed();
    }
  }
  function panel(html: string) {
    const box = get('.te-panel');
    box.innerHTML = html + '<div class="te-space"></div>' + btn('dismiss', 'Close options', 'close');
    box.hidden = false;
  }
  function columnPanel() {
    if (table()) {
      const vectors = [...model!.arrays].filter(
        ([name, a]) => a.shape.length === 1 && !columns.some((c) => c.name === name)
      );
      panel(
        btn('add', 'New data column', 'add', 'Data') +
          btn('computed', 'New computed column', 'add', 'Computed') +
          (vectors.length
            ? '<label>Existing vector <select id="te-vector">' +
              vectors.map(([name]) => opt(name, name)).join('') +
              '</select></label>' +
              btn('link', 'Add existing vector', 'add', 'Add')
            : '')
      );
      return;
    }
    const existing = model
      ? [...model.arrays]
          .filter(([, v]) => v.shape.length === 1)
          .map(
            ([name]) =>
              '<label><input type="checkbox" data-member="' +
              esc(name) +
              '"' +
              (settings.members.includes(name) ? ' checked' : '') +
              '>' +
              esc(name) +
              '</label>'
          )
          .join('')
      : '';
    panel(
      existing +
        btn('add', 'New data column', 'add', 'Data') +
        (model ? btn('computed', 'New computed column', 'add', 'Computed') : '') +
        btn('reference', 'Add columns from another file', 'folder', 'Other file')
    );
  }
  function columnForm(mode: string) {
    const create = mode === 'new',
      computed = mode === 'computed';
    const inline = create ? host.path?.endsWith('.flatppl') : model;
    panel(
      (create
        ? '<select id="te-kind" aria-label="Storage">' +
          (inline ? opt('table', 'FlatPPL table') + opt('inline', 'Inline array') : '') +
          opt('file', 'Separate data file') +
          '</select>' +
          (inline
            ? '<input id="te-table-name" aria-label="Table name" placeholder="Table name" autocomplete="off">'
            : '') +
          '<input id="te-filename" value="data.csv" aria-label="File name" ' +
          (inline ? 'hidden' : '') +
          '>'
        : '') +
        '<input id="te-name" aria-label="Column name" placeholder="Column name">' +
        '<input id="te-values" aria-label="Expression" placeholder="' +
        (computed ? '2.0 .* x' : inline ? '[1.0, 2.0, 3.0]' : 'Values, separated by commas') +
        '">' +
        btn('create-' + mode, create ? 'Create table' : 'Create column', 'check', 'Create')
    );
    (get('#te-table-name') || get('#te-name')).focus();
  }
  function addColumn(name: string, rhs: string) {
    const current = table();
    if (!current?.add) throw Error('Select a table definition.');
    if (columns.some((c) => c.name === name || c.name.startsWith(name + '.')))
      throw Error('This column already exists.');
    write([current.add(name + ' = ' + rhs)]);
    anchor = cursor = { r: 0, c: columns.length };
    changed();
    focusCell();
  }
  async function create(mode: string) {
    const name = (get('#te-name') as HTMLInputElement).value.trim();
    const values = (get('#te-values') as HTMLInputElement).value.trim();
    const kind = (get('#te-kind') as HTMLSelectElement)?.value;
    const tableName = (get('#te-table-name') as HTMLInputElement)?.value.trim();
    const separate = kind === 'file';
    if (!name || !values) throw Error('Enter a column name and values.');
    const list = values
      .replace(/^\[|\]$/g, '')
      .split(',')
      .map((s) => s.trim());
    if (separate) {
      const filename = (get('#te-filename') as HTMLInputElement).value.trim();
      if (!/\.(csv|tsv|wsv|json|jsonl)$/i.test(filename))
        throw Error('Use CSV, TSV, WSV, JSON or JSONL for a new file.');
      const records = list.map((s) => ({ [name]: Number.isFinite(+s) ? Number(s) : s }));
      const text = /\.json$/i.test(filename)
        ? JSON.stringify(records)
        : /\.jsonl$/i.test(filename)
          ? records.map((r) => JSON.stringify(r)).join('\n')
          : [name, ...list].join('\n') + '\n';
      return open('draft/' + filename, '', textBytes(text));
    }
    if (mode === 'new' && !model) await open(host.path!);
    if (model) {
      if (!engine.isValidBindingName(name)) throw Error('Enter a FlatPPL binding name.');
      const rhs = mode === 'computed' || values.startsWith('[') ? values : '[' + values + ']';
      if (mode !== 'new' && table()) return addColumn(name, rhs);
      const binding = kind === 'table' ? tableName : name;
      if (!binding || !engine.isValidBindingName(binding)) throw Error('Enter a FlatPPL table name.');
      if (model.bindings.has(binding)) throw Error('This binding already exists.');
      const definition = kind === 'table' ? 'table(\n    ' + name + ' = ' + rhs + ',\n)' : rhs;
      if (kind !== 'table') settings.members = mode === 'new' ? [name] : [...settings.members, name];
      settings.sheet = kind === 'table' ? binding : '';
      settings.pending = undefined;
      settings.filter = '';
      settings.sort = undefined;
      cursor = anchor = { r: 0, c: 0 };
      write([
        {
          from: source.length,
          to: source.length,
          insert: (source.endsWith('\n') ? '' : '\n') + binding + ' = ' + definition + '\n',
        },
      ]);
    } else {
      if (columns.some((c) => c.name === name)) throw Error('This column already exists.');
      fileEdit((cols) => {
        const n = Math.max(list.length, cols[0].cells.length);
        cols.push({ name, type: 'text', cells: list.map((raw) => ({ raw, display: raw })) });
        for (const c of cols) while (c.cells.length < n) c.cells.push({ raw: '', display: '' });
      });
    }
    changed();
  }
  function options(i: number) {
    const c = columns[i];
    select({ r: cursor.r, c: i });
    const choices = ['integer', 'real', 'boolean', 'text'].map((t) => opt(t, t, t === c.type)).join('');
    panel(
      '<strong>' +
        esc(c.name) +
        '</strong>' +
        (file && !c.path ? '<label>Type <select id="te-type">' + choices + '</select></label>' : '') +
        (!c.matrix
          ? btn('left', 'Move left', '', '←', i === 0 || !!columns[i - 1]?.path !== !!c.path) +
            btn('right', 'Move right', '', '→', i === columns.length - 1 || !!columns[i + 1]?.path !== !!c.path)
          : '') +
        (c.path || (model && !c.matrix && !table())
          ? btn('remove', 'Remove from this view', 'close', 'Remove from view')
          : '') +
        (!c.path && file
          ? btn('missing', 'Set to missing', '', 'NA') + btn('empty', 'Set empty string', '', '""')
          : '')
    );
  }
  async function choose(reference: boolean) {
    const input = document.createElement('input');
    input.type = 'file';
    input.accept = formats + (reference ? ',.flatppl' : '');
    input.onchange = async () => {
      try {
        const f = input.files?.[0];
        if (!f) return;
        const bytes = new Uint8Array(await f.arrayBuffer());
        if (!reference) return await open('draft/' + f.name, '', bytes);
        const cols = f.name.endsWith('.flatppl')
          ? [...readModel(engine, fileText(bytes), {}).arrays]
              .filter(([, a]) => a.shape.length === 1)
              .map(([, a]) => a.slice(blank().axes)[0])
          : (await readFile(f.name, bytes)).columns;
        if (!cols.length) throw Error('No vector columns found.');
        const added = cols.map((c) => ({ ...c, name: f.name + ' · ' + c.name, path: f.name }));
        panel(added.map((c, i) => btn('ref-' + i, c.name, 'add', c.name)).join(''));
        added.forEach(
          (c, i) =>
            (get('[data-action=ref-' + i + ']').onclick = (e) => {
              e.stopPropagation();
              settings.refs.push(c);
              changed();
            })
        );
      } catch (e) {
        failed(e);
      }
    };
    input.click();
  }
  function move(delta: number) {
    const i = cursor.c,
      c = columns[i],
      j = i + delta;
    const swap = (items: any[], i: number) => {
      [items[i], items[i + delta]] = [items[i + delta], items[i]];
    };
    if (c.path) swap(settings.refs, settings.refs.indexOf(c));
    else if (table()) {
      const order = columns.map((c) => c.name);
      swap(order, i);
      settings.order = { ...settings.order, [settings.sheet]: order };
    } else if (model) swap(settings.members, i);
    else fileEdit((cols) => swap(cols, i));
    anchor = cursor = { r: cursor.r, c: j };
    changed();
  }
  async function action(key: string) {
    const c = columns[cursor.c];
    if (key.startsWith('create-')) return create(key.slice(7));
    switch (key) {
      case 'close':
        return close();
      case 'pop':
        return detach();
      case 'apply':
        return applyEdit();
      case 'dismiss':
        get('.te-panel').hidden = true;
        return;
      case 'undo':
      case 'redo':
        return history(key === 'redo');
      case 'columns':
        return columnPanel();
      case 'link': {
        const name = (get('#te-vector') as HTMLSelectElement).value;
        return addColumn(name, name);
      }
      case 'new':
      case 'add':
      case 'computed':
        return columnForm(key);
      case 'reference':
      case 'open':
        return choose(key === 'reference');
      case 'left':
      case 'right':
        return move(key === 'left' ? -1 : 1);
      case 'remove':
        if (c.path) settings.refs.splice(settings.refs.indexOf(c), 1);
        else settings.members = settings.members.filter((n) => n !== c.name);
        return changed();
      case 'missing':
      case 'empty':
        return paste([[key === 'missing' ? 'NA' : '""']], true);
      case 'discard':
        settings.pending = undefined;
        return changed();
      case 'insert': {
        const at = Math.min(data()[0]?.cells.length ?? 0, cursor.r + 1);
        settings.pending = { at, values: {} };
        anchor = cursor = { r: at, c: columns.indexOf(data()[0]) };
        changed();
        return focusCell();
      }
      case 'delete': {
        const [from, to] = range();
        return structure((a) => {
          a.splice(from, to - from + 1);
          return a;
        });
      }
      case 'clear':
        settings.sort = undefined;
        return changed();
      case 'sort': {
        if (data().some((c) => c.cells.length !== rows.length))
          throw Error('Fill shorter columns before applying this sort.');
        const order = rows.slice();
        settings.sort = undefined;
        return structure((a) => order.map((i) => a[i]));
      }
      case 'save':
      case 'download': {
        if (!file) return host.save();
        if (diagnostics().length) throw Error('Fix the table before saving.');
        const bytes = file.write(file.columns);
        if (key === 'save') {
          const saved = await host.saveFile(path, bytes);
          if (saved === path) {
            adopt(await readFile(path, bytes));
            refreshColumns();
            persist();
          }
          get('.te-message').textContent = 'Saved ' + saved;
        } else {
          const a = document.createElement('a');
          a.href = URL.createObjectURL(new Blob([bytes as BlobPart]));
          a.download = base(path);
          a.click();
          setTimeout(() => URL.revokeObjectURL(a.href), 1000);
        }
        return;
      }
      case 'keep-source':
      case 'keep-draft': {
        const f = settings.conflicts[0];
        if (key === 'keep-draft') {
          if (file)
            fileEdit((cols) => {
              const cell = cols.find((c) => c.name === f.name)!.cells[f.index];
              cell.display = cell.raw = f.draft;
            });
          else {
            const c = draftColumns(model!).get(f.name);
            const span = c?.cells[f.index]?.span || c?.rhs;
            if (!span) throw Error('Reconcile this change in the source.');
            write([{ ...span, insert: f.draft }]);
          }
        }
        settings.conflicts.shift();
        return changed();
      }
    }
  }

  function focusCell() {
    const scroll = get('.te-scroll');
    scroll.focus({ preventScroll: true });
    const top = cursor.r * 31;
    if (top < scroll.scrollTop || top + 72 > scroll.scrollTop + scroll.clientHeight)
      scroll.scrollTop = Math.max(0, top - scroll.clientHeight / 2);
    paint(scroll.scrollTop);
    get('.current')?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }
  function editCell(seed?: string) {
    const c = columns[cursor.c],
      v = at(c, rows[cursor.r]);
    if (!c || c.path) return;
    const field = get('#te-code') as HTMLInputElement;
    if (v?.expression || c.formula != null) {
      field.focus();
      field.select();
      if (seed) field.value = seed;
      return;
    }
    const td = get('td.current');
    if (!td || td.firstElementChild?.matches('input')) return;
    const input = document.createElement('input');
    input.className = 'te-inline';
    input.setAttribute('aria-label', 'Edit cell');
    input.value = seed ?? v?.raw ?? '';
    td.replaceChildren(input);
    input.focus();
    if (seed == null) input.select();
    let done = false;
    const commit = (save: boolean) => {
      if (done || drawing) return;
      done = true;
      try {
        if (save && input.value !== (v?.raw ?? '')) paste([[input.value]], true);
        else draw(true);
      } catch (e) {
        draw(true);
        failed(e);
      }
    };
    input.onkeydown = (e) => {
      if (!['Escape', 'Enter', 'Tab'].includes(e.key)) return;
      e.stopPropagation();
      e.preventDefault();
      commit(e.key !== 'Escape');
      if (e.key === 'Tab' || e.key === 'Enter') {
        const step = e.shiftKey ? -1 : 1;
        const next = e.key === 'Tab' ? { r: cursor.r, c: cursor.c + step } : { r: cursor.r + step, c: cursor.c };
        if (settings.pending) {
          next.r = cursor.r;
          next.c = columns.findIndex((c) => c.formula == null && !settings.pending!.values[c.name]);
        }
        select(next);
        focusCell();
      }
    };
    input.onblur = () => commit(true);
  }
  root.addEventListener('keydown', (e) => {
    if (e.defaultPrevented) return;
    const t = e.target as HTMLElement;
    try {
      if (t.id === 'te-code' && ['Enter', 'Escape'].includes(e.key)) {
        e.preventDefault();
        if (e.key === 'Enter') applyEdit();
        else selection();
        return focusCell();
      }
      if (t.closest('input,button,select,summary')) return;
      if ((e.metaKey || e.ctrlKey) && ['z', 'y'].includes(e.key.toLowerCase())) {
        e.preventDefault();
        return history(e.shiftKey || e.key === 'y');
      }
      if ((e.metaKey || e.ctrlKey) && e.key === 'a') {
        e.preventDefault();
        anchor = { r: 0, c: 0 };
        select({ r: rows.length - 1, c: columns.length - 1 }, true);
        return;
      }
      if (e.key === 'Enter' || e.key === 'F2') {
        e.preventDefault();
        return editCell();
      }
      if (!e.altKey && !e.ctrlKey && !e.metaKey && e.key.length === 1) {
        e.preventDefault();
        return editCell(e.key);
      }
      const move: Record<string, [number, number]> = {
        ArrowLeft: [0, -1],
        ArrowRight: [0, 1],
        ArrowUp: [-1, 0],
        ArrowDown: [1, 0],
        Tab: [0, e.shiftKey ? -1 : 1],
      };
      if (move[e.key]) {
        const [r, c] = move[e.key];
        e.preventDefault();
        select({ r: cursor.r + r, c: cursor.c + c }, e.shiftKey && e.key !== 'Tab');
        focusCell();
      }
    } catch (err) {
      failed(err);
    }
  });
  root.addEventListener('copy', (e) => {
    if ((e.target as HTMLElement).closest('input,textarea')) return;
    const [a, b, l, h] = range();
    const text = rows
      .slice(a, b + 1)
      .map((r) =>
        columns
          .slice(l, h + 1)
          .map((c) => at(c, r)?.display || '')
          .join('\t')
      )
      .join('\n');
    e.clipboardData?.setData('text/plain', text);
    e.preventDefault();
  });
  root.addEventListener('paste', (e) => {
    if ((e.target as HTMLElement).closest('input,textarea')) return;
    const text = e.clipboardData?.getData('text/plain');
    if (!text) return;
    e.preventDefault();
    try {
      paste(
        text
          .replace(/\r?\n$/, '')
          .split(/\r?\n/)
          .map((s) => s.split('\t'))
      );
    } catch (err) {
      failed(err);
    }
  });
  function address(td: HTMLElement) {
    return { r: Number(td.dataset.r), c: Number(td.dataset.c) };
  }
  root.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    const t = e.target as HTMLElement;
    if (t.closest('button,input,select')) return;
    const td = t.closest<HTMLElement>('td[data-c]');
    if (td) {
      if (get('.te-inline')) (get('.te-inline') as HTMLInputElement).blur();
      e.preventDefault();
      select(address(td), e.shiftKey);
      get('.te-scroll').focus({ preventScroll: true });
      dragging = true;
      root.ownerDocument.addEventListener('pointerup', () => (dragging = false), { once: true });
      return;
    }
    const width = t.dataset.width;
    if (width == null && !t.matches('.te-grip')) return;
    e.preventDefault();
    t.setPointerCapture(e.pointerId);
    const startX = e.clientX,
      startY = e.clientY,
      h = root.clientHeight,
      w = t.parentElement!.clientWidth;
    t.onpointermove = (ev) => {
      if (width != null) {
        const px = Math.max(95, w + ev.clientX - startX);
        settings.widths[columns[+width].name] = px;
        t.parentElement!.style.width = px + 'px';
      } else root.style.height = Math.max(210, Math.min(innerHeight * 0.75, h + startY - ev.clientY)) + 'px';
    };
    t.onlostpointercapture = () => {
      t.onpointermove = null;
      if (width == null) localStorage.setItem('flatppl.tableHeight', root.style.height);
      persist();
    };
  });
  root.addEventListener('pointerover', (e) => {
    const td = (e.target as Element).closest<HTMLElement>('td[data-c]');
    if (td && dragging && e.buttons === 1) select(address(td), true);
  });
  root.addEventListener('dblclick', (e) => {
    if ((e.target as HTMLElement).closest('td') && !(e.target as HTMLElement).matches('input')) editCell();
  });
  root.addEventListener('click', (e) => {
    const b = (e.target as Element).closest('button');
    if (!b) return;
    if (b.dataset.action) void action(b.dataset.action).catch(failed);
    if (b.dataset.options != null) options(+b.dataset.options);
    if (b.dataset.sort != null) {
      const c = columns[+b.dataset.sort];
      if (settings.pending) return;
      const key = c.name;
      settings.sort = { key, asc: settings.sort?.key !== key || !settings.sort.asc };
      changed();
    }
  });
  root.addEventListener('input', (e) => {
    const t = e.target as HTMLInputElement;
    if (t.id === 'te-filter') {
      settings.filter = t.value;
      cursor = anchor = { r: 0, c: 0 };
      persist();
      draw();
      const f = get('#te-filter') as HTMLInputElement;
      f.focus();
      f.setSelectionRange(f.value.length, f.value.length);
    }
  });
  root.addEventListener('change', (e) => {
    const t = e.target as HTMLInputElement;
    try {
      if (t.id === 'te-kind') {
        get('#te-filename').hidden = t.value !== 'file';
        if (get('#te-table-name')) get('#te-table-name').hidden = t.value !== 'table';
        return;
      } else if (t.id === 'te-sheet') {
        settings.sheet = t.value;
        settings.axes = blank().axes;
        settings.filter = '';
        settings.sort = undefined;
        cursor = anchor = { r: 0, c: 0 };
      } else if (t.dataset.axis) {
        const k = t.dataset.axis as 'row' | 'column',
          other = k === 'row' ? 'column' : 'row';
        if (+t.value === settings.axes[other]) settings.axes[other] = settings.axes[k];
        settings.axes[k] = +t.value;
      } else if (t.dataset.fixed != null) {
        if (!t.reportValidity()) return;
        settings.axes.fixed[+t.dataset.fixed] = +t.value - 1;
      } else if (t.dataset.member) {
        const k = t.dataset.member;
        if (t.checked) settings.members.push(k);
        else settings.members = settings.members.filter((n) => n !== k);
        changed();
        return columnPanel();
      } else if (t.id === 'te-type') fileEdit((cols) => (cols[cursor.c].type = t.value));
      else return;
      changed();
    } catch (err) {
      failed(err);
    }
  });
  // A local vector can back several columns. Reconcile its source once.
  function draftColumns(m: NonNullable<typeof model>) {
    const cols = new Map<string, Column>(),
      seen = new Set<number>();
    function add(name: string, col: Column) {
      if (!col.rhs || col.path || seen.has(col.rhs.from)) return;
      seen.add(col.rhs.from);
      cols.set(name, col);
    }
    for (const [name, arr] of m.arrays) if (arr.shape.length === 1) add(name, arr.slice(blank().axes)[0]);
    for (const [name, t] of m.tables) for (const col of t.columns) add(name + '.' + col.name, col);
    return cols;
  }
  function mergeDraft(saved: any) {
    if (!model || !saved.source || source === saved.source) return;
    if (source === saved.baseline) {
      write([{ from: 0, to: source.length, insert: saved.source }]);
      return;
    }
    const before = draftColumns(parse(saved.baseline)),
      live = draftColumns(model);
    const changes: Change[] = [];
    for (const [name, next] of draftColumns(parse(saved.source))) {
      const old = before.get(name),
        current = live.get(name);
      if (!old || !current) continue;
      next.cells.forEach((v, index) => {
        const cur = current.cells[index];
        const draft = next.formula ?? v.raw,
          orig = old.formula ?? old.cells[index]?.raw,
          now = current.formula ?? cur?.raw;
        if ((next.formula != null && index > 0) || draft === orig || draft === now) return;
        const span = current.formula != null ? current.rhs : cur?.span;
        if (span && now === orig) changes.push({ ...span, insert: draft });
        else settings.conflicts.push({ name, index, draft, current: now ?? '—' });
      });
    }
    if (changes.length) write(changes);
  }
  async function open(key: string, name = '', bytes?: Uint8Array) {
    if (!key) return;
    const seq = ++revision;
    clearTimeout(timer);
    const initialGroup = new URLSearchParams(location.search).has('table') && !path;
    const inline = key.endsWith('.flatppl') && key === host.path;
    if (!inline && key.endsWith('.flatppl')) throw Error('Open the model in the source pane first.');
    if (path === key && model && source === host.source && !bytes) {
      if (name) {
        const arr = model.arrays.get(name);
        settings.sheet = model.tables.has(name) || (arr && arr.shape.length > 1) ? name : '';
        if (!settings.sheet && !settings.members.includes(name)) settings.members.push(name);
      }
      draw();
      const i = columns.findIndex((c) => c.name === name);
      if (i >= 0) select({ r: 0, c: i });
      persist();
      return;
    }
    const saved = load(key);
    const payload = inline ? null : bytes || (saved.bytes ? new Uint8Array(saved.bytes) : await host.read(key));
    if (!inline && !payload) throw Error('Could not read ' + base(key) + '.');
    const next = payload ? await readFile(key, payload) : null;
    if (seq !== revision) return;
    if (path) persist();
    settings = bytes ? blank() : { ...blank(), ...saved.settings };
    path = key;
    file = next;
    fileBytes = payload;
    transient = !!bytes || !!saved.bytes;
    source = baseline = inline ? host.source : '';
    model = inline ? parse(source) : null;
    if (model) {
      const repairs = settings.repairs;
      mergeDraft(saved);
      if (source === saved.source && repairs.length) {
        settings.repairs = repairs;
        model = parse(source);
      }
      if (!settings.members.length && !initialGroup && !model.tables.has(name))
        settings.members = [name || [...model.arrays].find(([, v]) => v.shape.length === 1)?.[0] || ''];
      const entry = model.arrays.get(name);
      if (model.tables.has(name)) settings.sheet = name;
      else if (!entry && !saved.settings && model.tables.size) settings.sheet = model.tables.keys().next().value!;
      else if (entry) {
        settings.sheet = entry.shape.length > 1 ? name : '';
        settings.axes = blank().axes;
        if (!settings.sheet && settings.members.length && !settings.members.includes(name))
          settings.members.push(name);
      }
    }
    if (file) adopt(file, bytes ? undefined : saved.columns, saved.original);
    workspace = host.path || '';
    if (workspace) sessionStorage.setItem('flatppl.table.open.' + workspace, path);
    past.length = future.length = 0;
    message = '';
    cursor = anchor = { r: 0, c: 0 };
    if (!pop) dock();
    draw();
    const i = columns.findIndex((c) => c.name === name);
    if (i >= 0) select({ r: 0, c: i });
    persist();
    if (!columns.length) columnForm('new');
  }
  function sourceChanged() {
    if (!path || editing || path !== host.path) return;
    clearTimeout(timer);
    timer = window.setTimeout(async () => {
      if (path !== host.path || editing) return;
      try {
        if (model) {
          source = host.source;
          model = parse(source);
        } else if (file && !binary.test(path)) {
          const next = await readFile(path, textBytes(host.source));
          if (path !== host.path) return;
          adopt(
            next,
            file.columns,
            original.map((c) => c.cells.map((v) => v.raw))
          );
          source = host.source;
        }
        persist();
        draw();
      } catch (err: any) {
        if (file) {
          fileInvalid = err.message;
          draw();
        }
        failed(err);
      }
    }, 100);
  }
  function fileChanged() {
    if (path && model && path !== host.path) close();
  }
  window.addEventListener('pagehide', persist);
  return { open, sourceChanged, fileChanged };
}
