import { controls, readingChanges } from '../../../viewer/src/math-presentation.js';
import * as nbNotation from './notation.js';
import * as nbInputs from './inputs.js';
import * as nbResults from './results.js';
import { nbWorkspace } from './notebook-tools.js';
import { createNotebook, writeNotebook, type Notebook } from '@flatppl/notebook';
import { openNotebook, packNotebook, portableModel, isNotebook, type OpenNotebook } from './files.js';
import { arrangement, arrangeCells } from './arrange.js';

export function mountNotebook(host: Parameters<NonNullable<Window['FlatPPLWebNotebook']>['mount']>[0]) {
  const embed = window.__FLATPPL_CONFIG__?.embed;
  const canEdit = !embed || (embed.edit && window.__FLATPPL_CONFIG__?.allowEdit);
  const chooseMode = !embed || embed.view === 'full';
  const scratchEditor = canEdit ? host : undefined;
  const { esc, build, body } = nbNotation,
    { visible, run, show } = nbResults;
  const $ = (sel: string) => document.querySelector<HTMLElement>(sel)!;
  const el = (tag: any, cls: any, parent: any, html = '') => {
    const e = document.createElement(tag);
    e.className = cls;
    e.innerHTML = html;
    parent.append(e);
    return e;
  };
  let api: any,
    model: nbNotation.NotebookModel | null = null,
    path: string | null,
    active: any,
    tick: number,
    invalid = '',
    notebook = false;
  async function prepare() {
    if (!path) return false;
    try {
      api ??= await host.loadWasmApi();
      return !!path;
    } catch (e: any) {
      setError('Could not load the math renderer. ' + e.message);
      return false;
    }
  }
  const sourcePane = $('#source-pane'),
    pane = sourcePane.querySelector<HTMLElement>('.pane-body')!;
  const bar = el(
    'div',
    'nb-strip',
    sourcePane,
    '<div class="nb-modes" role="group" aria-label="Editor mode"><button data-mode="source">Source</button><button data-mode="notebook">Notebook</button></div>' +
      '<span class="nb-hint">Click an equation to edit</span><span class="nb-shortcut" title="Ctrl/⌘ + Enter to run · Shift + Enter to run and advance · Esc to leave the editor · J/K to move"><kbd>⇧</kbd><kbd>↵</kbd> Run &amp; advance</span>'
  );
  pane.before(bar);
  bar.querySelector('.nb-modes').hidden = !chooseMode;
  if (!canEdit) bar.querySelector('.nb-hint')?.remove();
  const notice = el('div', 'nb-notice', sourcePane);
  pane.before(notice);
  notice.hidden = true;
  notice.setAttribute('role', 'status');
  const doc = el('div', 'nb-scroll', pane);
  doc.id = 'nb-doc';
  doc.setAttribute('aria-label', 'Notebook');
  const article = el('article', 'nb-article', doc);
  let tools: ReturnType<typeof nbWorkspace>;
  let order: Pick<Notebook, 'layout' | 'cells'> | undefined;
  let opening: { path: string; name: string; book: OpenNotebook } | undefined;
  let stem = '';

  async function open(files: File[]) {
    if (embed) throw Error('Open the notebook in the playground.');
    const book = await openNotebook(files, host.loadAnalysis);
    const name = files.find(f => isNotebook(f.name))!.name.replace(/\.flatnb(?: \(\d+\))?(?:\.zip)?$/i, '');
    const copy = await window.FlatPPLWebBundles.open(book.model, name, () => false);
    opening = { path: copy.path, name, book };
    host.navigate(copy.path);
  }
  function arrange() {
    if (!finish() || !model) return;
    arrangeCells(model.cells, order, next => {
      order = next;
      draw();
    });
  }
  async function saveBook(kind: 'standalone' | 'linked' | 'bundle') {
    if (!finish() || !refresh() || !model || !path) throw Error('Open a model first.');
    const snapshot = model;
    const { cells, layout } = arrangement(model.cells, order);
    const bundle = kind === 'bundle';
    const { runs, results } = nbResults.captureRuns(model, bundle);
    const book = { ...createNotebook(), cells, layout, runs };
    const name = stem + '.flatnb';
    if (bundle) {
      if (invalid) throw Error('Resolve the source errors before exporting a bundle.');
      const files = portableModel(model);
      host.download(await packNotebook(book, files, results, await host.loadAnalysis()), name + '.zip');
    } else {
      if (kind === 'standalone') {
        if (window.FlatPPLEngine.sourceDependencies(model.source).length)
          throw Error('This model has dependencies. Save a notebook bundle to include them.');
        book.source = null;
        let id = 'model';
        while (Object.hasOwn(cells, id)) id = '_' + id;
        cells[id] = { kind: 'code', lines: model.source.split('\n') };
      }
      host.download(new TextEncoder().encode(writeNotebook(book)), name, 'application/json');
    }
    if (model === snapshot) order = { cells, layout };
  }
  const selected = (button: any, on: boolean) => button.setAttribute('aria-pressed', String(on));
  function mode(now: boolean) {
    notebook = chooseMode ? now : embed.view === 'notebook';
    const available = !!path?.toLowerCase().endsWith('.flatppl');
    const open = available && notebook;
    bar.hidden = !available || (!chooseMode && !open);
    pane.classList.toggle('nb-open', open);
    bar.classList.toggle('nb-source-mode', !open);
    selected(bar.querySelector('[data-mode=notebook]'), open);
    selected(bar.querySelector('[data-mode=source]'), !open);
    doc.hidden = !open;
    notice.hidden = !open || !invalid;
    if (!open) host?.editor?.view?.requestMeasure();
    if (open)
      prepare().then((ok) => {
        if (ok && notebook) refresh();
      });
  }
  bar.addEventListener('click', (e: any) => {
    if (!e.target.dataset.mode) return;
    const first = active?.cell.first;
    if (!finish() && e.target.dataset.mode === 'source') {
      active.editor.destroy();
      active = null;
      draw();
    }
    mode(e.target.dataset.mode === 'notebook');
    if (!notebook && first !== undefined) host.editor.revealLine(first, { silent: true });
  });
  const button =
    '<svg width="13" height="13" viewBox="0 0 16 16" aria-hidden="true"><path d="M4.25 2.8 13 8l-8.75 5.2Z" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round" fill="none"/></svg>';
  const sliders =
    '<svg width="15" height="15" viewBox="0 0 16 16" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.25" stroke-linecap="round"><path d="M2 5h2m4 0h6M2 11h6m4 0h2"/><circle cx="6" cy="5" r="1.9"/><circle cx="10" cy="11" r="1.9"/></svg>';
  function showAction(row: any, c: nbNotation.Cell) {
    if (!model) return;
    const plan = nbInputs.plan(c, model);
    let play = row.querySelector('.nb-run');
    if (!plan) {
      play?.remove();
      return;
    }
    if (!play) {
      play = el('button', 'nb-run', row);
      row.prepend(play);
    }
    const label = (plan.fields ? 'Set inputs for ' : 'Evaluate ') + c.id;
    play.innerHTML = plan.fields ? sliders : button;
    play.classList.toggle('nb-adjust', !!plan.fields);
    play.title = label + ' (Shift+Enter)';
    play.dataset.do = 'run';
    play.setAttribute('aria-label', label);
  }
  function draw() {
    if (!model) return;
    const old = doc.scrollTop;
    article.replaceChildren();
    const rows = order ? arrangement(model.cells, order).ordered : model.cells;
    for (const c of rows) {
      const row = el('section', 'nb-cell nb-' + c.type, article);
      row.dataset.from = String(c.from);
      row.dataset.cell = c.id;
      showAction(row, c);
      const content = el('div', 'nb-face', row, body(c));
      nbNotation.setRange(content.querySelector('.nb-line'), c.math?.range);
      const grid = model.grids.get(c.id);
      if (grid) row.append(grid);
      content.tabIndex = 0;
      if (canEdit) {
        content.setAttribute('role', 'button');
        content.title = 'Edit source' + (c.type === 'eq' ? ' · ⌘/Ctrl-click a symbol to visit its definition' : '');
        content.setAttribute('aria-label', 'Edit ' + (c.type === 'eq' ? c.id : 'source at line ' + (c.first + 1)));
      }
      el('div', 'nb-output', row, show(c, model, !!c.error));
      nbResults.attach(row, c, model, !!c.error, scratchEditor);
    }

    bar.querySelector('.fp-reading')?.remove();
    const reading = controls(model.path, model.rust, article);
    bar.querySelector('.nb-modes')!.after(reading);
    tools?.render();
    document.fonts.ready.then(() => nbNotation.fit(article, Infinity, true));
    doc.scrollTop = old;
  }
  function updateResults() {
    if (!model) return;
    for (const row of article.querySelectorAll('.nb-cell')) {
      const c = model?.cells.find((c: any) => c.id === row.dataset.cell);
      const slot = row.querySelector('.nb-output');
      if (!c && slot) {
        row.querySelector('.nb-run')?.remove();
        slot.replaceChildren();
      }
      if (c && slot) {
        showAction(row, c);
        slot.innerHTML = show(c, model, !!c.error);
        nbResults.attach(row, c, model, !!c.error, scratchEditor);
      }
    }
    tools?.render();
  }
  function setError(msg: string) {
    invalid = msg;
    notice.hidden = !msg || !notebook;
    notice.textContent = msg;
  }
  function refresh() {
    clearTimeout(tick);
    if (!api || !host?.editor?.view || !path?.toLowerCase().endsWith('.flatppl')) return false;
    const source = host.editor.getSource();
    try {
      if (source !== model?.source) model = build(api, source, host.context);
    } catch (e: any) {
      setError(e.message);
      return false;
    }
    const count = model?.errors.size || 0;
    setError(count ? count + ' ' + (count === 1 ? 'cell needs' : 'cells need') + ' attention.' : '');
    if (opening?.path === path && model) {
      const { doc, results } = opening.book;
      stem = opening.name;
      opening = undefined;
      order = doc;
      for (const recipe of Object.values(doc.runs)) {
        try { nbResults.restoreRun(model, recipe, results.get(recipe.target), updateResults); }
        catch (error: any) { setError(error.message); }
      }
    }
    for (const [id, entry] of visible) {
      if (!model?.byName.has(id)) {
        nbResults.stop(entry);
        visible.delete(id);
      }
    }
    if (!active) draw();
    else {
      const area = active.row.querySelector('.nb-face');
      const live = model!.cells.filter((c: any) => c.from >= active.from && c.from <= active.to && c.to <= active.to);
      area.innerHTML = live.length ? live.map(body).join('') : '<span class="nb-placeholder">New expression</span>';
      if (live.length === 1) active.row.dataset.cell = live[0].id;
      updateResults();
    }
    return true;
  }
  function finish() {
    if (!active) return true;
    const ok = refresh();
    if (!ok) return false;
    const { editor } = active;
    active = null;
    editor.destroy();
    draw();
    return true;
  }
  function patch(text: string) {
    if (!active) return;
    const a = active,
      src = host.editor.getSource();
    const fragment = src.slice(a.start, a.end);
    const insert = text;
    let left = 0,
      right = 0;
    while (left < fragment.length && left < insert.length && fragment[left] === insert[left]) left++;
    while (
      right < fragment.length - left &&
      right < insert.length - left &&
      fragment.at(-1 - right) === insert.at(-1 - right)
    )
      right++;
    if (fragment !== insert) {
      host.editor.view.dispatch({
        changes: { from: a.start + left, to: a.end - right, insert: insert.slice(left, insert.length - right) },
        userEvent: 'input.type',
        annotations: a.firstEdit ? [window.FlatPPLEditorBundle.isolateHistory.of('before')] : [],
      });
      a.firstEdit = false;
    }
    a.end = a.start + insert.length;
    a.to = a.end;
    clearTimeout(tick);
    tick = window.setTimeout(refresh, 200);
  }
  function edit(id: string) {
    if (!canEdit) return;
    if (active && active.row.dataset.cell === id) {
      active.editor.view.focus();
      return;
    }
    const target = article.querySelector('[data-cell="' + CSS.escape(id) + '"]');
    let position = Number(target?.dataset.from);
    if (active && position > active.cell.to) position += active.to - active.cell.to;
    if (!finish() || !model) return;
    id = model.cells.find(c => c.from === position)?.id || id;
    if (!host.editing) host.setEditMode(true);
    if (host.editor.view.state.readOnly) return;
    tools.reveal(id);
    const c = model.cells.find((c: any) => c.id === id);
    const row = article.querySelector('[data-cell="' + CSS.escape(id) + '"]');
    if (!c || !row) return;
    host.editor.setViewState({ anchor: c.from, head: c.from });
    row.classList.add('is-editing');
    const box = el('div', 'nb-inline', row);
    row.querySelector('.nb-output').before(box);
    const gut = el('span', 'nb-lineno', box);
    gut.textContent = c.first + 1;
    const mount = el('div', 'nb-mount', box);
    const editor = window.FlatPPLWebEditor.mountEditor(mount, {
      initialSource: c.raw,
      initialReadOnly: false,
      notebook: () => model,
      onChange: patch,
      onSave: host.save,
    });
    active = {
      row,
      editor,
      cell: c,
      tail: model.source.length - c.to,
      start: c.from,
      end: c.to,
      from: c.from,
      to: c.to,
      firstEdit: true,
    };
    editor.view.contentDOM.setAttribute('aria-label', 'Edit source');
    const end = c.raw.search(/\s+[%#]/);
    editor.view.dispatch({ selection: { anchor: end < 0 ? c.raw.length : end } });
    editor.view.focus();
    box.scrollIntoView({ block: 'nearest' });
  }
  function evaluate(id: string) {
    const input = article.querySelector('[data-cell="' + CSS.escape(id) + '"] [data-draws]');
    if (input && !input.reportValidity()) return;
    const area = article.querySelector('[data-cell="' + CSS.escape(id) + '"] .nb-param');
    if (area) {
      for (const [a, b] of [
        ['from', 'to'],
        ['bottom', 'top'],
      ]) {
        const lower = area.querySelector('[data-arg=' + a + ']'),
          upper = area.querySelector('[data-arg=' + b + ']');
        if (upper)
          upper.setCustomValidity(
            upper.value && lower.value && Number(upper.value) <= Number(lower.value)
              ? 'Enter an upper limit greater than the lower limit.'
              : ''
          );
      }
      for (const field of area.querySelectorAll('input[required]')) if (!field.reportValidity()) return;
    }
    if (!refresh() || !model) return;
    const cell = model.cells.find((c: any) => c.id === id);
    if (!cell || cell.type !== 'eq') {
      finish();
      return;
    }
    const request = nbInputs.plan(cell, model);
    if (!request) return;
    const locate = () => article.querySelector('[data-cell="' + CSS.escape(id) + '"]');
    run(cell, model, updateResults, () => {
      const row = locate();
      if (row && (!active || active.row === row)) row.scrollIntoView({ block: 'nearest' });
    });
    locate()?.scrollIntoView({ block: 'nearest' });
  }
  function visit(name: string) {
    if (!finish() || !model) return;
    const c = model.cells.find((c: any) => c.names?.includes(name));
    if (!c) return;
    const row = article.querySelector('[data-cell="' + CSS.escape(c.id) + '"]');
    row?.scrollIntoView({ block: 'nearest' });
    edit(c.id);
  }
  nbResults.controls(article, evaluate, updateResults);
  nbInputs.controls(article, visible, evaluate, () => model);
  article.addEventListener('click', (e: any) => {
    if (e.target.closest('.nb-inline,.nb-ui,.nb-snapshot,[data-flatppl-group],.fp-symbols,.fp-data')) return;
    const row = e.target.closest('.nb-cell');
    if (!row) return;
    const id = row.dataset.cell,
      action = e.target.closest('[data-do]')?.dataset.do;
    const view = e.target.closest('[data-view]')?.dataset.view;
    if (view) {
      const entry = visible.get(id);
      entry.p.view = view;
      updateResults();
      row.querySelector('.nb-stat')?.scrollIntoView({ block: 'nearest' });
      article.dispatchEvent(new CustomEvent('nb-inspect', { detail: id }));
      return;
    }
    if (action === 'show') return nbResults.toggle(row);
    if (action === 'run') return evaluate(id);
    if (action === 'stop') {
      nbResults.stop(visible.get(id));
      updateResults();
      return;
    }
    if (action === 'close') {
      nbResults.stop(visible.get(id));
      visible.delete(id);
      updateResults();
      return;
    }
    if (action === 'expand') {
      const entry = visible.get(id);
      entry.full = !entry.full;
      updateResults();
      return;
    }
    if (e.target.closest('.nb-output')) return;
    if (e.target.closest('a')) return;
    const ref = e.target.closest('[data-flatppl-ref]')?.getAttribute('data-flatppl-ref');
    if ((e.ctrlKey || e.metaKey) && ref) return visit(ref);
    if (e.target.closest('.nb-face')) edit(id);
  });
  article.addEventListener('contextmenu', (e: any) => {
    if (!e.ctrlKey || e.target.closest('.nb-inline')) return;
    const name = e.target.closest('[data-flatppl-ref]')?.getAttribute('data-flatppl-ref');
    if (name) {
      e.preventDefault();
      visit(name);
    }
  });
  document.addEventListener(
    'pointerdown',
    (e) => {
      if (
        !(e.target instanceof Element) ||
        !active ||
        e.target.closest('.nb-cell, .cm-tooltip, .nb-modes, .nb-ui, .nb-strip')
      )
        return;
      finish();
    },
    true
  );
  function historyStep(redo: boolean) {
    const before = host.editor.getSource(),
      pos = active?.editor.view.state.selection.main.head;
    if (!(redo ? window.FlatPPLEditorBundle.redo : window.FlatPPLEditorBundle.undo)(host.editor.view)) return;
    if (active) {
      const a = active,
        src = host.editor.getSource();
      const tail = a.tail;
      if (
        src.startsWith(before.slice(0, a.start)) &&
        src.endsWith(before.slice(a.end)) &&
        src.length - tail >= a.start
      ) {
        const text = src.slice(a.start, src.length - tail);
        a.end = a.to = a.start + text.length;
        a.editor.setSource(text);
        a.editor.view.dispatch({ selection: { anchor: Math.min(text.length, pos) } });
        a.editor.view.focus();
        refresh();
        return;
      }
      a.editor.destroy();
      active = null;
    }
    refresh();
  }
  document.addEventListener(
    'keydown',
    (e) => {
      if (!(e.target instanceof Element) || !notebook || !path?.toLowerCase().endsWith('.flatppl') || !doc.contains(e.target))
        return;
      if (e.target.closest('.nb-stat,.nb-param,.nb-param-message,.nb-picker,.nb-ui,.fp-symbols,.fp-data')) return;
      const key = e.key.toLowerCase(),
        mod = e.metaKey || e.ctrlKey;
      const act = (f: any) => {
        e.stopPropagation();
        e.preventDefault();
        f();
      };
      if (canEdit && mod && (key === 'z' || key === 'y')) return act(() => historyStep(e.shiftKey || key === 'y'));
      if (mod && key === 's') return act(() => host.save());
      if (key === 'escape' && document.querySelector('.cm-tooltip-autocomplete')) return;
      if (key === 'escape' && active) {
        return act(() => {
          const id = active.row.dataset.cell;
          if (finish()) article.querySelector('[data-cell="' + CSS.escape(id) + '"] .nb-face')?.focus();
        });
      }
      const row = e.target.closest('.nb-cell, .nb-setup');
      if (!row) return;
      const move = (id: string, by: any) => {
        const rows = [...article.querySelectorAll(':is(.nb-cell, .nb-setup):not([hidden])')];
        const i = rows.findIndex((r) => (r.dataset.cell ?? r.dataset.setup) === id);
        const next = rows[i + by] || rows[i];
        next?.querySelector('.nb-face, .nb-setup-line')?.focus({ preventScroll: true });
        next?.scrollIntoView({ block: 'nearest' });
      };
      const setup = row.matches('.nb-setup');
      if (!setup && key === 'enter' && !e.altKey && (e.shiftKey || mod)) {
        return act(() => {
          if (!refresh() || !model) return;
          const id = row.getAttribute('data-cell')!;
          if (active && !finish()) return;
          const c = model.byName.get(id);
          if (c?.type === 'eq' && nbInputs.plan(c, model)) {
            const entry = visible.get(id);
            if (
              !entry?.form ||
              !entry.form.params ||
              Array.from(row.querySelectorAll<HTMLInputElement>('.nb-param input[required]')).every(
                (f) => f.value !== ''
              )
            )
              evaluate(id);
          }
          move(id, e.shiftKey ? 1 : 0);
        });
      }
      if (
        !mod &&
        !e.altKey &&
        !e.shiftKey &&
        e.target.matches('.nb-face, .nb-setup-line') &&
        ['j', 'k', 'arrowup', 'arrowdown'].includes(key)
      ) {
        return act(() => move(row.getAttribute(setup ? 'data-setup' : 'data-cell')!, ['j', 'arrowdown'].includes(key) ? 1 : -1));
      }
      if (canEdit && (key === 'enter' || key === ' ') && e.target.matches('.nb-face'))
        act(() => edit(row.getAttribute('data-cell')!));
    },
    true
  );

  function changeFile() {
    clearTimeout(tick);
    active?.editor.destroy();
    active = model = null;
    invalid = '';
    tools.reset();
    for (const entry of visible.values()) nbResults.stop(entry);
    visible.clear();
    article.replaceChildren();
    path = host.path;
    order = undefined;
    stem = (path?.split('/').pop() || 'model').replace(/\.flatppl$/i, '');
    tools.updateFind();
    mode(opening?.path === path || notebook);
  }
  readingChanges.addEventListener('change', (e) => {
    if ((e as CustomEvent).detail !== path || !api) return;
    if (active && !finish()) return;
    model = null;
    if (notebook) refresh();
  });
  tools = nbWorkspace({
    host,
    arrange,
    saveBook,
    canEdit,
    article,
    bar,
    doc,
    sourcePane,
    prepare,
    refresh,
    finish,
    edit,
    evaluate,
    updateResults,
    visit,
    get model() {
      return model;
    },
    get active() {
      return active;
    },
    get notebook() {
      return notebook;
    },
    get invalid() {
      return invalid;
    },
  });
  changeFile();
  return {
    open,
    finish,
    changeFile,
    sourceChanged() {
      tools.updateFind();
      for (const entry of visible.values()) {
        entry.invalid = true;
        if (entry.control) entry.control.inert = true;
      }
      if (active || !path || !notebook) return;
      clearTimeout(tick);
      tick = window.setTimeout(refresh, 250);
    },
    reveal(line: number, silent: boolean) {
      if (!notebook || !path || !model) return false;
      const c = model.cells.find((cell) => cell.first <= line && line <= cell.last);
      if (!c) return false;
      tools.reveal(c.id);
      if (silent || !canEdit)
        article.querySelector('[data-cell="' + CSS.escape(c.id) + '"]')?.scrollIntoView({ block: 'nearest' });
      else edit(c.id);
      return true;
    },
    readOnly(on: boolean) {
      active?.editor.setReadOnly(on);
    },
  };
}
