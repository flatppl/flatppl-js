import { setRowMode, follow } from '../../../viewer/src/math-presentation.js';
import * as nbNotation from './notation.js';
import * as nbResults from './results.js';
import * as nbInputs from './inputs.js';
import * as nbExport from './notebook-export.js';
import { outline } from './outline.js';
import { published } from './published.js';
export function nbWorkspace(env: any) {
  const { article, bar, doc, host, canEdit, refresh, finish, evaluate, updateResults } = env;
  const { esc, math } = nbNotation,
    { visible } = nbResults,
    FE = FlatPPLEngine;
  const get = (id: string) => env.model?.byName.get(id);
  const binding = (id: string) => env.model?.analysis.bindings.get(id);
  const rowFor = (id: string) => article.querySelector('[data-cell="' + CSS.escape(get(id)?.id || id) + '"]');
  const create = (parent: any, css: string, html = '', tag = 'div') => {
    const el = document.createElement(tag);
    el.className = css;
    el.innerHTML = html;
    parent.appendChild(el);
    return el;
  };
  const button = (cmd: string, label: string, text = label) =>
    '<button type="button" class="nb-command" data-cmd="' +
    cmd +
    '" title="' +
    esc(label) +
    '" aria-label="' +
    esc(label) +
    '">' +
    text +
    '</button>';
  const items = (pairs: any) =>
    pairs
      .filter(Boolean)
      .map((a: any) => button(a[0], a[1], a[2]))
      .join('');
  const actions = create(
    bar,
    'nb-ui nb-bar-actions',
    items([
      !window.__FLATPPL_CONFIG__?.embed && ['file', 'Notebook file', 'File ▾'],
      !window.__FLATPPL_CONFIG__?.embed && ['add-cell', 'Add cell', '+ Cell ▾'],
      ['refresh', 'Refresh affected results', 'Refresh'],
      ['export', 'Export notebook', 'Export ▾'],
    ])
  );
  const strip = create(bar.parentNode, 'nb-ui nb-context');
  bar.after(strip);
  strip.hidden = true;
  const menu = create(document.body, 'nb-ui nb-popup');
  menu.hidden = true;
  const peek = create(document.body, 'nb-ui nb-peek');
  peek.hidden = true;
  const toast = create(document.body, 'nb-ui nb-toast');
  toast.hidden = true;
  toast.role = 'status';
  let trace = '',
    scope = '',
    inspected = '',
    slider: any,
    selected = '',
    timer: number,
    peekTimer: number,
    scrollBefore = 0;
  const pins = new Map(),
    folds = new Set(),
    // Names of the setup bindings that the reader opened.
    unpacked = new Set<string>(),
    expanded = new Map();
  function say(message: any) {
    clearTimeout(timer);
    toast.textContent = message;
    toast.hidden = false;
    timer = window.setTimeout(() => (toast.hidden = true), 3200);
  }
  function place(el: any, rect: any) {
    el.hidden = false;
    const w = el.offsetWidth,
      h = el.offsetHeight;
    el.style.left = Math.max(7, Math.min(innerWidth - w - 10, rect.left)) + 'px';
    el.style.top =
      Math.max(
        7,
        Math.min(innerHeight - h - 10, rect.bottom + h + 10 > innerHeight ? rect.top - h - 5 : rect.bottom + 5)
      ) + 'px';
  }
  function reset() {
    pins.clear();
    folds.clear();
    unpacked.clear();
    expanded.clear();
    trace = scope = inspected = '';
    slider = null;
    strip.hidden = true;
    adjust.hidden = true;
    peek.hidden = true;
    menu.hidden = true;
    sections.update([]);
    comparison.reset();
  }
  function shape(id: string) {
    const value = env.model.values.fixedValues.get(id);
    return value?.shape || binding(id)?.inferredType?.shape || [];
  }
  function literal(id: string) {
    const node = binding(id)?.node.value;
    return node?.type === 'NumberLiteral' ||
      (node?.type === 'UnaryExpr' && node.op === '-' && node.operand.type === 'NumberLiteral')
      ? node
      : null;
  }
  function openMenu(id: string, rect: any, file = false, add = false) {
    selected = id;
    const c = get(id);
    const pairs = add ? [
      ['new-code', 'FlatPPL code…'], ['new-plot', 'Plot…'], ['new-table', 'Table…'],
      ['new-typst', 'Typst…'], ['new-markdown', 'Markdown…'], ['new-variant', 'Variant…'],
      ['arrange', 'Add from model…'],
    ] : file
      ? [
          ['open-book', 'Open notebook…'],
          ['attach-run', 'Attach run…'],
          ['arrange', 'Arrange cells…'],
          ['standalone', host.saveExport ? 'Export standalone notebook…' : 'Save notebook (.flatnb)'],
          !host.saveExport && ['linked', 'Save linked notebook'],
          ['bundle', 'Save with results (.zip)'],
        ]
      : !id
      ? [
          ['pdf', host.saveExport ? 'Save PDF…' : 'Download PDF'],
          !host.saveExport && ['preview-pdf', 'View PDF'],
          ['typ', host.saveExport ? 'Save Typst…' : 'Download Typst (.typ)'],
          ['tex-zip', host.saveExport ? 'Save LaTeX archive…' : 'Download LaTeX (.zip)'],
        ]
      : [
          ['mode-compact', 'Compact equation'],
          ['mode-explicit', 'Explicit equation'],
          ['mode-expanded', 'Expanded equation'],
          ['mode-default', 'Use document notation'],
          [trace === id ? 'untrace' : 'trace', trace === id ? 'Stop tracing' : 'Trace symbol'],
          [scope === id ? 'all' : 'read', scope === id ? 'Show full notebook' : 'Read from here'],
          c.refs?.length && ['expand', expanded.has(id) ? 'Collapse expression' : 'Expand expression'],
          canEdit && env.canRewrite(id) && literal(id) && ['adjust', 'Adjust constant'],
          c.math?.range && ['follow', 'Follow observation'],
          c.math?.tex && ['tex', 'Copy as TeX'],
          canEdit && env.sourceOnly() && ['rename', 'Rename throughout', 'Rename throughout <kbd>F2</kbd>'],
        ];
    menu.innerHTML = '<div class="nb-menu-name">' + esc(id || (add ? 'Add to notebook' : file ? 'Notebook' : 'Visible notebook')) + '</div>' + items(pairs);
    if (file) create(menu, 'nb-pdf-size', 'Linked notebooks need the matching .flatppl file. The ZIP includes the model, data and sampled results.');
    else if (!id && !add && !host.saveExport && !nbExport.pdfReady()) create(menu, 'nb-pdf-size', 'First PDF loads ~9 MB.');
    peek.hidden = true;
    place(menu, rect);
    menu.querySelector('button')!.focus({ preventScroll: true });
  }
  function showPeek(node: any, name: string) {
    const c = get(name);
    if (!c || !c.math || !menu.hidden) return;
    const t = binding(name)?.inferredType,
      dim = shape(name);
    const fixed = env.model.values.fixedValues.get(name);
    const size = dim.length ? ' · ' + Array.from(dim, (i) => (typeof i === 'number' ? i : '?')).join(' × ') : '';
    const value = typeof fixed === 'number' ? ' · ' + Number(fixed.toPrecision(6)) : '';
    peek.innerHTML =
      '<div class="nb-label">' +
      esc(name + ' · ' + (t?.prim || t?.kind || c.kind) + size + value + ' · line ' + (c.first + 1)) +
      '</div><div class="nb-formula">' +
      c.formula +
      '</div>' +
      (c.comment ? '<div class="nb-label">' + c.comment + '</div>' : '');
    place(peek, node.getBoundingClientRect());
  }
  function refOf(target: any) {
    return target.closest('math [data-flatppl-ref]');
  }
  article.addEventListener('pointerover', (e: any) => {
    const node = refOf(e.target);
    if (!node || node.contains(e.relatedTarget) || !node.closest('.nb-face')) return;
    clearTimeout(peekTimer);
    peekTimer = window.setTimeout(() => {
      if (node.isConnected) showPeek(node, node.dataset.flatpplRef);
    }, 350);
  });
  const hidePeek = () => {
    clearTimeout(peekTimer);
    peek.hidden = true;
  };
  article.addEventListener('pointerout', (e: any) => {
    if (!refOf(e.target)?.contains(e.relatedTarget)) hidePeek();
  });
  doc.addEventListener('scroll', hidePeek);
  document.addEventListener(
    'pointerdown',
    (e) => {
      hidePeek();
      if (!menu.contains(e.target as Node)) menu.hidden = true;
    },
    true
  );
  article.addEventListener('contextmenu', (e: any) => {
    if (e.ctrlKey || !e.target.closest('.nb-eq .nb-face')) return;
    const id = refOf(e.target)?.dataset.flatpplRef || e.target.closest('.nb-cell').dataset.cell;
    if (get(id)) {
      e.preventDefault();
      openMenu(id, { left: e.clientX, top: e.clientY, bottom: e.clientY });
    }
  });
  function section(c: any) {
    if (c?.type !== 'doc') return 0;
    const h = c.html.match(/<h([1-6])\b/i);
    return h ? Number(h[1]) : 0;
  }
  function filter() {
    const keep = scope && get(scope) ? env.model.upstream(scope) : null;
    let level = 0;
    for (const row of article.querySelectorAll('.nb-cell')) {
      const id = row.dataset.cell,
        c = get(id),
        heading = section(c);
      if (heading && heading <= level) level = 0;
      row.hidden = keep ? !keep.has(id) : level > 0;

      if (heading && !level && folds.has(id)) level = heading;
      const btn = row.querySelector('.nb-fold');
      if (btn) {
        btn.setAttribute('aria-expanded', !folds.has(id));
        btn.textContent = folds.has(id) ? '▸' : '▾';
      }
    }
    foldSetup(!!keep);
  }
  // One line stands for each run of neighbouring setup bindings. "Read from
  // here" already names the cells to show, so it drops the line.
  function foldSetup(scoped: boolean) {
    const lines = new Map<string, HTMLElement>();
    for (const el of article.querySelectorAll('.nb-setup')) lines.set(el.dataset.setup, el);
    const names: Set<string> = scoped ? new Set() : env.model.settings;
    let group: string[] = [];
    const flush = () => {
      if (!group.length) return;
      const first = rowFor(group[0]),
        editing = group.some((id) => rowFor(id).classList.contains('is-editing')),
        open = editing || group.some((id) => unpacked.has(id)),
        key = group.join(' ');
      let line = lines.get(key);
      lines.delete(key);
      if (!line) {
        line = document.createElement('div');
        line.className = 'nb-setup';
        line.dataset.setup = key;
        line.innerHTML =
          '<button type="button" class="nb-setup-line" data-cmd="setup"><span aria-hidden="true"></span>Setup' +
          group.map((id) => ' <code>' + esc(id) + '</code>').join('') +
          '</button>';
      }
      if (first.previousElementSibling !== line) first.before(line);
      line.hidden = first.hidden;
      const toggle = line.querySelector<HTMLButtonElement>('button')!;
      toggle.setAttribute('aria-expanded', String(open));
      toggle.title = (open ? 'Hide' : 'Show') + ' the ranges and starting points for plots and sampling';
      toggle.firstElementChild!.textContent = open ? '▾' : '▸';
      if (!open && !first.hidden)
        for (const id of group) {
          const row = rowFor(id);
          // Find in page can still reach the text of an "until-found" row.
          row.hidden = 'onbeforematch' in row ? 'until-found' : true;
          row.dataset.setup = 'closed';
        }
      group = [];
    };
    for (const row of article.querySelectorAll('.nb-cell')) {
      delete row.dataset.setup;
      if (names.has(row.dataset.cell)) group.push(row.dataset.cell);
      else flush();
    }
    flush();
    for (const line of lines.values()) line.remove();
  }
  function setupGroup(id: string): string[] {
    return rowFor(id)?.dataset.setup === 'closed'
      ? [...article.querySelectorAll('.nb-setup')].map((el) => el.dataset.setup.split(' ')).find((g) => g.includes(id))
      : [];
  }
  /** Open the setup line that hides a cell, before a move to that cell. */
  function reveal(id: string) {
    const group = setupGroup(id);
    if (!group.length) return;
    for (const name of group) unpacked.add(name);
    render();
  }
  article.addEventListener('beforematch', (e: any) => {
    const row = e.target.closest('.nb-cell');
    if (row) reveal(row.dataset.cell);
  });
  // Show a section that a fold or "Read from here" hides.
  function openSection(id: string) {
    if (!finish()) return false;
    scope = '';
    const cells = env.model.cells;
    let level = Infinity;
    for (let i = cells.findIndex((c: any) => c.id === id); i >= 0; i--) {
      const heading = section(cells[i]);
      if (!heading || heading >= level) continue;
      level = heading;
      folds.delete(cells[i].id);
    }
    render();
    return true;
  }
  const sections = outline({ doc, actions, row: rowFor, level: section, place, open: openSection });
  const comparison = published(article, { ...nbResults.sampledRuns, esc, refresh: updateResults });
  function context() {
    const out = [];
    if (scope)
      out.push('<span>Reading <b>' + esc(scope) + '</b>' + button('all', 'Show full notebook', '×') + '</span>');
    if (trace)
      out.push(
        '<span>Tracing <b>' + esc(trace) + '</b>' + button('untrace', 'Stop tracing', '×') + '</span>'
      );
    if (inspected && visible.get(inspected)?.sample)
      out.push(
        '<span>' +
          esc(inspected) +
          ' · draw ' +
          visible.get(inspected).p.draw +
          button('uninspect', 'Stop inspecting', '×') +
          '</span>'
      );
    if (strip.innerHTML !== out.join('')) strip.innerHTML = out.join('');
    strip.hidden = !out.length || !env.notebook;
  }
  function format(x: any) {
    return typeof x === 'number' ? String(+x.toPrecision(5)).replace(/^-/, '−') : String(x);
  }
  function links() {
    const sample = visible.get(inspected);
    if (!sample?.sample || sample.p.view !== 'draw' || !get(inspected) || env.model.stamp(inspected) !== sample.stamp)
      inspected = '';
    const values = new Map();
    if (inspected) {
      const { sample: s, p } = sample;
      for (const a of s.axes) {
        const name = !a.label ? s.id : a.label.startsWith('[') ? s.id + a.label : a.label;
        values.set(name, format(a.samples[p.draw - 1]));
      }
    }
    for (const row of article.querySelectorAll('.nb-eq')) {
      const c = get(row.dataset.cell);
      if (!c) continue;
      row.classList.toggle('nb-traced', !!trace && c.names?.includes(trace));
      row.classList.toggle('nb-uses', !!trace && c.refs?.includes(trace));
      const face = row.querySelector('.nb-face');
      face.querySelectorAll('.nb-annotation').forEach((n: any) => n.remove());
      const shown = new Set();
      for (const node of face.querySelectorAll('math [data-flatppl-ref]')) {
        const name = node.getAttribute('data-flatppl-ref');
        node.classList.toggle('nb-mark', trace === name);
        const sub = node.localName === 'msub' ? node.children[1]?.textContent : '';
        const key = /^\d+$/.test(sub) && shape(name).length ? name + '[' + sub + ']' : name;
        if (values.has(key)) shown.add(key + ' = ' + values.get(key));
        else if (name === c.id && inspected)
          for (const [k, v] of values) if (k.startsWith(name + '[')) shown.add(k + ' = ' + v);
      }
      if (shown.size) create(face, 'nb-annotation', esc([...shown].join('   ·   ')));
    }
    context();
  }
  article.addEventListener('nb-inspect', (e: any) => {
    inspected = e.detail;
    links();
  });
  function expandedFormula(c: any, depth: any) {
    const box = document.createElement('div');
    box.className = 'nb-expanded nb-ui';
    const deps = new Set<{ formula: string }>();
    function substitute(cell: any, n: any) {
      const tpl = document.createElement('template');
      tpl.innerHTML = cell.formula;
      const rhs = tpl.content.querySelector('.nb-rhs math');
      if (!rhs || !n) return rhs?.innerHTML;
      for (const node of [...rhs.querySelectorAll('[data-flatppl-ref]')]) {
        const child = get(node.getAttribute('data-flatppl-ref')!);
        if (!child?.formula || child === cell) continue;
        if (
          !['value', 'measure'].includes(child.kind) ||
          child.names.length !== 1 ||
          (node.localName === 'msub' &&
            shape(child.id).length &&
            /^\d+$|^i$/.test(node.lastElementChild?.textContent || ''))
        ) {
          deps.add(child);
          continue;
        }
        const body = substitute(child, n - 1);
        if (!body) continue;
        const group = document.createElementNS('http://www.w3.org/1998/Math/MathML', 'mrow');
        group.innerHTML = '<mo>(</mo>' + body + '<mo>)</mo>';
        node.replaceWith(group);
      }
      return rhs.innerHTML;
    }
    const body = substitute(c, depth);
    if (body) create(box, 'nb-substitution', math(body));
    for (const child of deps) create(box, 'nb-formula', child.formula);
    const tools = create(
      box,
      'nb-exp-buttons',
      items([
        depth < env.model.upstream(c.id).size - 1 && ['deeper', 'Expand another level', 'Expand further'],
        depth > 1 && ['less', 'Expand one level less', 'Less'],
        ['collapse', 'Collapse expression', 'Collapse'],
      ])
    );
    return box;
  }
  function snap(id: string) {
    const row = rowFor(id),
      entry = visible.get(id);
    const clean = nbExport.copyResult(row.querySelector('.nb-output'), entry);
    if (!clean) return;
    const c = get(id);
    const saved = pins.get(id) || [];
    saved.push({
      html: clean.innerHTML,
      formula: c.formula,
      stamp: env.model.stamp(id),
      tex: c.math?.typst,
      raw: c.raw,
    });
    pins.set(id, saved);
    render();
  }
  function refreshAffected() {
    if (!finish() || !refresh()) return;
    let count = 0,
      samples = 0;
    for (const [id, entry] of [...visible]) {
      const cell = get(id);
      if (!cell || entry.pending || entry.job) continue;
      if (entry.stamp === env.model.stamp(id) && !entry.inputChanged) continue;
      const plan = nbInputs.plan(cell, env.model);
      if (!plan) continue;
      if (plan.kind === 'fixed') {
        entry.stamp = env.model.stamp(id);
        count++;
        continue;
      }
      if (
        ['function', 'likelihood'].includes(plan.kind) &&
        entry.form &&
        (entry.point !== undefined || entry.curve || entry.error)
      ) {
        const fields = [...rowFor(id).querySelectorAll('.nb-param input[required]')];
        if (fields.every((f) => f.validity.valid)) {
          evaluate(id);
          count++;
        }
      } else if (entry.sample) samples++;
    }
    say(
      (count ? 'Refreshing ' + count + ' result' + (count === 1 ? '' : 's') : 'Deterministic results are current') +
        (samples ? ' · ' + samples + ' sample set' + (samples === 1 ? '' : 's') + ' still stale' : '')
    );
    render();
  }
  const adjust = create(bar.parentNode, 'nb-ui nb-adjust-bar');
  strip.after(adjust);
  adjust.hidden = true;
  function adjustConstant(id: string) {
    if (!finish()) return;
    if (!host.editing) host.setEditMode(true);
    const val = env.model.values.fixedValues.get(id);
    if (!Number.isFinite(val)) return;
    const integral = binding(id).inferredType?.prim === 'integer',
      span = integral ? Math.max(10, Math.abs(val) * 2) : Math.abs(val) * 2 || 1;
    const step = integral ? 1 : span / 200;
    slider = { id, val, step, integral };
    adjust.innerHTML =
      '<b>' +
      esc(id) +
      '</b><input type="range" min="' +
      (val - span) +
      '" max="' +
      (val + span) +
      '" step="' +
      step +
      '" value="' +
      val +
      '" aria-label="Adjust ' +
      esc(id) +
      '"><input type="number" step="' +
      (integral ? 1 : 'any') +
      '" value="' +
      val +
      '" aria-label="Value of ' +
      esc(id) +
      '">' +
      items([
        ['revert', 'Restore original', 'Reset'],
        ['done', 'Finish adjusting', 'Done'],
      ]);
    adjust.hidden = false;
  }
  function adjustValue(next: any) {
    const { id, integral } = slider,
      model = env.model,
      node = literal(id);
    if (
      host.editor.view.state.readOnly ||
      !node ||
      !Number.isFinite(next) ||
      (integral && !Number.isSafeInteger(next))
    )
      return;
    const from = model.starts[node.loc.start.line] + node.loc.start.col,
      to = model.starts[node.loc.end.line] + node.loc.end.col;
    const insert = !integral && Number.isInteger(next) && Math.abs(next) < 1e21 ? next.toFixed(1) : String(next);
    if (insert === model.source.slice(from, to)) return;
    host.editor.view.dispatch({ changes: { from, to, insert }, userEvent: 'input' });
    refresh();
    for (const el of adjust.querySelectorAll('input')) {
      if (el.type === 'range') {
        el.min = String(Math.min(+el.min, next));
        el.max = String(Math.max(+el.max, next));
      }
      el.value = next;
    }
  }
  adjust.addEventListener('input', (e) => {
    if (e.target instanceof HTMLInputElement && e.target.type === 'range')
      adjustValue(+Number(e.target.value).toPrecision(12));
  });
  adjust.addEventListener('change', (e) => {
    if (e.target instanceof HTMLInputElement && e.target.type === 'number' && e.target.value)
      adjustValue(e.target.valueAsNumber);
  });
  function render() {
    const model = env.model;
    if (!model) return;
    if (slider && (!literal(slider.id) || !env.notebook || env.active)) {
      slider = null;
      adjust.hidden = true;
    }
    let dirty = 0;
    for (const row of article.querySelectorAll('.nb-cell')) {
      const id = row.dataset.cell,
        c = get(id);
      if (!c) continue;
      if (section(c) && !row.querySelector('.nb-fold')) {
        const btn = create(row, 'nb-fold nb-ui', '▾', 'button');
        btn.dataset.cmd = 'fold';
        btn.setAttribute('aria-label', 'Toggle ' + row.querySelector('h1,h2,h3,h4,h5,h6').textContent);
      }
      if (c.type !== 'eq') continue;
      let menuButton = row.querySelector('.nb-more');
      if (!menuButton) {
        menuButton = create(row, 'nb-more nb-ui', '⋯', 'button');
        menuButton.dataset.cmd = 'menu';
      }
      menuButton.title = 'Actions for ' + id;
      menuButton.setAttribute('aria-label', menuButton.title);
      row.querySelectorAll(':scope > .nb-expanded,:scope > .nb-snapshot').forEach((el: any) => el.remove());
      const saved = pins.get(id) || [],
        output = row.querySelector('.nb-output'),
        entry = visible.get(id);
      if (!output) continue;
      if (expanded.has(id) && c.formula) output.before(expandedFormula(c, expanded.get(id)));
      for (const [index, pin] of saved.entries()) {
        const snap = create(
          row,
          'nb-snapshot',
          '<div class="nb-pin-head"><b>Pinned result</b>' +
            button('unpin', 'Remove pinned result', 'Unpin') +
            '</div>' +
            (pin.raw !== c.raw ? '<div class="nb-formula">' + pin.formula + '</div>' : '') +
            pin.html
        );
        snap.dataset.pin = String(index);
        output.before(snap);
      }
      const result = output.querySelector('.nb-res');
      if (
        entry &&
        result &&
        !entry.pending &&
        !entry.job &&
        !entry.error &&
        (entry.sample || entry.point !== undefined || entry.curve || entry.spec.kind === 'fixed')
      ) {
        if (!result.querySelector('[data-cmd=pin]')) {
          const tag = create(result, 'nb-ui nb-pin', button('pin', 'Pin result', 'Pin'));
          result.querySelector('.nb-actions')?.prepend(tag);
        }
        if (
          !['posterior', 'sample', 'kernel'].includes(entry.spec.kind) &&
          (entry.inputChanged || entry.stamp !== model.stamp(id))
        )
          dirty++;
      }
    }
    actions.querySelector('[data-cmd=refresh]')!.textContent = 'Refresh' + (dirty ? ' (' + dirty + ')' : '');
    filter();
    comparison.render(model);
    nbNotation.fit(article);
    links();
    sections.update(model.cells);
  }
  // Keep CodeMirror's Find and Replace commands intact. Offer a separate
  // symbol edit only when the literal query names a binding in this file.
  const sourceDOM: HTMLElement = host.editor.view.dom;
  const findRename = document.createElement('button');
  findRename.type = 'button';
  findRename.className = 'cm-button';
  findRename.textContent = 'rename symbol…';
  findRename.onclick = () => rename(findRename.value, findRename.parentElement!.getBoundingClientRect());
  function updateFind() {
    if (!canEdit) return;
    const panel = sourceDOM.querySelector('.cm-search');
    if (!panel) return;
    const name = panel.querySelector<HTMLInputElement>('input[name=search]')?.value;
    if (!name || !env.sourceOnly() || !host.path?.toLowerCase().endsWith('.flatppl') || panel.querySelector('input[name=re]:checked') ||
        !window.FlatPPLWebEditor.hasBinding(host.editor.getSource(), name)) {
      findRename.remove();
      return;
    }
    findRename.value = name;
    findRename.title = 'Rename ' + name + ' throughout this model (F2)';
    if (!panel.contains(findRename)) panel.querySelector('button[name=close]')?.before(findRename);
  }
  for (const event of ['focusin', 'input', 'change']) {
    sourceDOM.addEventListener(event, (e) => {
      if (e.target instanceof Element && e.target.closest('.cm-search')) updateFind();
    });
  }

  const dialog = create(document.body, 'nb-ui nb-rename', '', 'dialog') as HTMLDialogElement;
  dialog.setAttribute('closedby', 'any');
  async function rename(id?: string, anchor?: DOMRect) {
    if (!env.sourceOnly()) return say('Rename throughout cannot update notebook references. Edit the model and notebook cells separately.');
    const active = env.active;
    const view = active ? active.editor.view : host.editor.view;
    const head = view.state.selection.main.head;
    const pos = (active ? active.from : 0) + head;
    const rect = anchor ?? (id ? rowFor(id)?.querySelector('.nb-face')?.getBoundingClientRect() : view.coordsAtPos(head));
    if (!(await env.prepare())) return;
    if (!finish() || !refresh()) return;
    const model = env.model,
      { ast, bindings } = model.full;
    const point = id
      ? bindings.get(id)?.nameLoc?.start
      : host.editor.view.state.doc.lineAt(Math.min(model.source.length, pos));
    if (!point) return say('Choose a binding to rename.');
    const plan = FE.planRename(ast, bindings, id ? point.line : point.number - 1, id ? point.col : pos - point.from);
    if (!plan) return say('Place the cursor on a binding or a reference.');
    const old = plan.oldName,
      placeholder = plan.kind === 'placeholder';
    const edits = plan.locs
      .map((loc: any) => ({
        from: model.starts[loc.start.line] + loc.start.col,
        to: model.starts[loc.end.line] + loc.end.col,
      }))
      .sort((a: any, b: any) => a.from - b.from);
    const ranges = edits.filter((e: any, i: number) => !i || edits[i - 1].from !== e.from);
    const oldText = placeholder ? '_' + old + '_' : old;
    if (ranges.some((r: any) => model.source.slice(r.from, r.to) !== oldText))
      return say('Could not locate all references safely.');
    dialog.innerHTML =
      '<form><label>Rename <code>' +
      esc(oldText) +
      '</code><input aria-label="New name" autocomplete="off" spellcheck="false" required value="' +
      esc(oldText) +
      '"></label>' +
      '<div class="nb-label">' +
      ranges.length +
      ' occurrence' +
      (ranges.length !== 1 ? 's' : '') +
      ' in this model</div><div role="alert"></div><footer><button type="button">Cancel</button><button type="submit">Rename</button></footer></form>';
    const input = dialog.querySelector('input')!,
      error = dialog.querySelector('[role=alert]')!;
    dialog.querySelector('button')!.onclick = () => dialog.close();
    dialog.querySelector('form')!.onsubmit = (e) => {
      e.preventDefault();
      const name = input.value.trim();
      if (name === oldText) return dialog.close();
      if (!(placeholder ? FE.isValidPlaceholderText(name) : FE.isValidBindingName(name)))
        return (error.textContent = 'That name is not valid here.');

      if (host.editor.getSource() !== model.source)
        return (error.textContent = 'The source changed. Close this dialog and try again.');
      const changes = ranges.map((r: any) => ({ ...r, insert: name }));
      const cm = host.editor.view;
      const next = cm.state.changes(changes).apply(cm.state.doc).toString();
      const check = FE.processSource(next, model.processOpts);
      const loc = ranges[0],
        line = cm.state.doc.lineAt(loc.from);
      const again = FE.planRename(check.ast, check.bindings, line.number - 1, loc.from - line.from);
      const conflict =
        bindings.has(name) ||
        !again ||
        new Set(again.locs.map((r: any) => r.start.line + ',' + r.start.col)).size !== ranges.length;
      if (!host.editing) host.setEditMode(true);
      if (cm.state.readOnly) return;
      cm.dispatch({
        changes,
        userEvent: 'input.rename',
        annotations: window.FlatPPLEditorBundle.isolateHistory.of('full'),
      });
      if (!placeholder) {
        if (pins.has(old)) {
          pins.set(name, [...(pins.get(name) || []), ...pins.get(old)]);
          pins.delete(old);
        }
        if (visible.has(old)) {
          nbResults.stop(visible.get(old));
          visible.delete(old);
        }
        if (unpacked.delete(old)) unpacked.add(name);
        if (trace === old) trace = name;
        if (scope === old) scope = name;
      }
      dialog.close();
      refresh();
      if (env.notebook) reveal(name);
      if (env.notebook) rowFor(name)?.querySelector('.nb-face')?.focus();
      else cm.focus();
      say(conflict ? 'Rename may change which binding a reference uses. Undo to revert.' : 'Renamed ' + ranges.length + ' occurrence' + (ranges.length === 1 ? '' : 's') + '.');
    };
    dialog.setAttribute('aria-label', 'Rename ' + oldText);
    dialog.showModal();
    place(dialog, rect ?? env.sourcePane.getBoundingClientRect());
    input.select();
  }
  document.addEventListener(
    'keydown',
    (e) => {
      if (dialog.open || !host.path?.toLowerCase().endsWith('.flatppl')) return;
      if (e.target instanceof Element && e.target.closest('.fp-symbols,.fp-data,.fp-reading')) return;
      if (canEdit && e.target instanceof HTMLElement && e.key === 'F2' && sourcePaneContains(e.target)) {
        e.preventDefault();
        e.stopPropagation();
        if (env.sourceOnly() && sourceDOM.contains(e.target) && e.target.closest('.cm-search')) {
          if (findRename.isConnected) findRename.click();
          else say('Find a binding by its exact name to rename it.');
        } else rename(e.target.closest('.nb-face')?.closest<HTMLElement>('.nb-cell')?.dataset.cell);
        return;
      }
      if (e.key === 'Escape') {
        if (sections.close(true)) {
          e.preventDefault();
          e.stopPropagation();
          return;
        }
        if (!menu.hidden) {
          e.preventDefault();
          e.stopPropagation();
          menu.hidden = true;
          return;
        }
        if (!env.active && env.notebook && scope) {
          scope = '';
          render();
          doc.scrollTop = scrollBefore;
        }
      }
    },
    true
  );
  function sourcePaneContains(el: any) {
    return env.sourcePane.contains(el);
  }
  async function command(e: any) {
    const t = e.target.closest('[data-cmd]');
    if (!t) return;
    const id = t.closest('.nb-cell')?.dataset.cell || (menu.contains(t) ? selected : null);
    const cmd = t.dataset.cmd;
    menu.hidden = true;
    if (cmd === 'menu') return openMenu(id, t.getBoundingClientRect());
    if (cmd === 'add-cell') return openMenu('', t.getBoundingClientRect(), false, true);
    if (cmd.startsWith('new-')) return env.extra(cmd.slice(4));
    if (cmd === 'file') return openMenu('', t.getBoundingClientRect(), true);
    if (cmd === 'open-book') return host.pickNotebook();
    if (cmd === 'attach-run') {
      if (host.pickRun) {
        try {
          const file = await host.pickRun();
          if (file) say('Attached draws to ' + await env.attachRun(file) + '.');
        } catch (error: any) { say(error.message); }
        return;
      }
      const input = document.createElement('input');
      input.type = 'file';
      input.accept = '.flatpplrun,.zip';
      input.onchange = async () => {
        const file = input.files?.[0];
        if (!file) return;
        try { say('Attached draws to ' + await env.attachRun(file) + '.'); }
        catch (error: any) { say(error.message); }
      };
      return input.click();
    }
    if (cmd === 'arrange') return env.arrange();
    if (cmd === 'standalone' || cmd === 'linked' || cmd === 'bundle') {
      try { await env.saveBook(cmd); }
      catch (error: any) { say(error.message); }
      return;
    }
    if (cmd === 'export') return openMenu('', t.getBoundingClientRect());
    if (cmd === 'tex') {
      try {
        await navigator.clipboard.writeText(get(id).math.tex);
        say('Copied TeX for ' + id + '.');
      } catch {
        window.prompt('Copy this TeX', get(id).math.tex);
      }
      return;
    }
    if (cmd === 'rename') return rename(id);
    if (cmd === 'refresh') return refreshAffected();
    if (cmd === 'pdf' || cmd === 'preview-pdf' || cmd === 'typ' || cmd === 'tex-zip') {
      if (!finish() || !refresh() || env.invalid) return say('Resolve the source errors before exporting.');
      const control = actions.querySelector<HTMLButtonElement>('[data-cmd=export]')!;
      control.disabled = true;
      control.textContent = cmd === 'typ' || cmd === 'tex-zip' ? 'Exporting…' : 'Typesetting…';
      try {
        await nbExport.exportVisible(cmd, env, strip);
      } catch (ex: any) {
        say(ex.message);
      } finally {
        control.disabled = false;
        control.textContent = 'Export ▾';
      }
      return;
    }
    if (cmd === 'adjust') return adjustConstant(id);
    if (cmd === 'revert') return adjustValue(slider.val);
    if (cmd === 'done') {
      slider = null;
      adjust.hidden = true;
      return;
    }
    if (cmd === 'pin') return snap(id);
    if (cmd === 'unpin') {
      pins.get(id)?.splice(Number(t.closest('.nb-snapshot').dataset.pin), 1);
      updateResults();
      return;
    }
    if (cmd.startsWith('mode-'))
      return setRowMode(env.model.path, id, cmd === 'mode-default' ? '' : cmd.slice(5));
    if (cmd === 'trace') trace = id;
    if (cmd === 'untrace') trace = '';
    if (cmd === 'read') {
      if (!finish()) return;
      scrollBefore = doc.scrollTop;
      scope = id;
    }
    if (cmd === 'all') scope = '';
    if (cmd === 'follow') return follow(env.model.path, id);
    if (cmd === 'uninspect') inspected = '';
    if (cmd === 'setup') {
      const group = t.parentElement.dataset.setup.split(' ');
      const open = t.getAttribute('aria-expanded') === 'true';
      if (!finish()) return;
      for (const name of group) open ? unpacked.delete(name) : unpacked.add(name);
      render();
      // The edit that just ended can replace the line.
      article.querySelector('.nb-setup[data-setup="' + CSS.escape(group.join(' ')) + '"] button')?.focus();
      return;
    }
    if (cmd === 'fold') {
      if (!finish()) return;
      folds.has(id) ? folds.delete(id) : folds.add(id);
    }
    if (cmd === 'expand') expanded.has(id) ? expanded.delete(id) : expanded.set(id, 1);
    if (cmd === 'deeper') expanded.set(id, expanded.get(id) + 1);
    if (cmd === 'less') expanded.set(id, expanded.get(id) - 1);
    if (cmd === 'collapse') expanded.delete(id);
    render();
    if (cmd === 'all') doc.scrollTop = scrollBefore;
    if (cmd === 'read' || cmd === 'expand' || cmd === 'deeper') rowFor(id)?.scrollIntoView({ block: 'nearest' });
  }
  for (const el of [article, actions, menu, adjust, strip]) el.addEventListener('click', command);
  let width = 0;
  new ResizeObserver(([e]) => {
    if (width === e.contentRect.width) return;
    width = e.contentRect.width;
    if (width) {
      nbNotation.fit(article);
      links();
    }
  }).observe(article);
  return { render, reset, updateFind, reveal, say };
}
