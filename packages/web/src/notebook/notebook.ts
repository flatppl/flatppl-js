import { controls, readingChanges } from '../../../viewer/src/math-presentation.js';
import * as nbNotation from './notation.js';
import * as nbInputs from './inputs.js';
import * as nbResults from './results.js';
import { nbWorkspace } from './notebook-tools.js';
import { stable, writeNotebook, type Extra, type Notebook } from '@flatppl/notebook';
import { attachDraws, cellDependencies, readAttachment, withCells, openNotebook, packNotebook, isNotebook, type OpenNotebook } from './files.js';
import { arrangement, arrangeCells, type Layout } from './arrange.js';
import { editCell, paintCell } from './cells.js';
import { Session } from './session.js';
import { editInputs } from './external.js';

export function mountNotebook(host: Parameters<NonNullable<Window['FlatPPLWebNotebook']>['mount']>[0]) {
  const embed = window.__FLATPPL_CONFIG__?.embed;
  const canEdit = !embed || (embed.edit && window.__FLATPPL_CONFIG__?.allowEdit);
  const chooseMode = !embed || embed.view === 'full';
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
  let session = new Session();
  const drafts = new Map<string, { session: Session; stem: string }>();
  article.addEventListener('change', (event: Event) => {
    if ((event.target as Element).closest('.nb-posterior')) session.dirty = true;
    host.changed?.();
  });
  const models = new Map<string, nbNotation.NotebookModel>();
  const variant = document.createElement('select');
  variant.className = 'nb-variant';
  variant.setAttribute('aria-label', 'Model variant');
  variant.hidden = true;
  variant.onchange = () => selectVariant(variant.value);
  bar.querySelector('.nb-modes')!.after(variant);
  const inputs = document.createElement('button');
  inputs.className = 'nb-ui nb-command nb-inputs';
  inputs.type = 'button';
  inputs.hidden = true;
  inputs.textContent = 'Inputs';
  inputs.onclick = () => {
    if (!finish() || !model) return;
    editInputs(model.externalNames, session.inputs, (next, save) => {
      session.applyInputs(next, save);
      refresh();
    });
  };
  variant.after(inputs);
  function selectVariant(name: string) {
    if (!finish()) return;
    try {
      session.switchTo(name);
      model = models.get(name) ?? null;
      tools.reset();
      refresh();
    } catch (error: any) {
      variant.value = session.variant;
      setError(error.message);
    }
  }
  function modelFor(name: string) {
    if (model && name === session.variant) return model;
    const source = session.source(host.editor.getSource(), name).source;
    const old = models.get(name);
    if (old?.source === source && old.inputs === session.inputs) return old;
    const next = build(api, source, withCells(host.context, session.dependencies), session.inputs);
    models.set(name, next);
    return next;
  }
  const lookup = (id: string) => session.lookup(id, modelFor);
  // The source editor's rename and undo transactions cover only the model file.
  function sourceOnly() {
    return !session.arranged && !session.doc.variants && !session.doc.inputPresets &&
      !Object.keys(session.inputs).length && !Object.keys(session.doc.runs).length;
  }
  function appendCell(state: Layout) {
    let i = 1;
    while (Object.hasOwn(state.cells, 'n' + i)) i++;
    const key = 'n' + i;
    state.layout.push(key);
    return key;
  }
  function scratchEditor() {
    if (!canEdit) return;
    if (sourceOnly()) return host;
    return { addCell(source: string, line: string) {
      if (!finish() || !model || model.executable !== source ||
          session.source(host.editor.getSource()).source !== model.source) return false;
      const state = session.layout(model);
      const { variant } = session;
      state.cells[appendCell(state)] = { kind: 'code', lines: [line], ...(variant !== 'baseline' && { variant }) };
      session.setLayout(state);
      refresh();
      return true;
    } };
  }
  function extra(kind: Parameters<typeof editCell>[0], id?: string, override?: nbNotation.Cell) {
    if (!finish() || !model || embed) return;
    const { doc } = session;
    const state = session.layout(model);
    const current = id ? state.cells[id] as Extra : undefined;
    const branch = current?.kind === 'code' ? current.variant ?? 'baseline' : session.variant;
    const overrides = doc.variants?.[branch]?.overrides;
    const replaces = overrides && Object.keys(overrides).filter(key => overrides[key] === id);
    editCell(kind, {
      current, variant: branch, variants: ['baseline', ...Object.keys(doc.variants ?? {})],
      targets: session.ids(), initial: override?.raw, lookup,
      replace: override?.names?.join(', ') || replaces?.join(', '),
      apply(cell, name, binding) {
        if (name) {
          doc.variants = { ...doc.variants, [name]: { overrides: Object.create(null) } };
          selectVariant(name);
          return;
        }
        const key = id ?? appendCell(state);
        if (overrides) {
          for (const old of replaces ?? []) delete overrides[old];
          if (binding) for (const field of binding.split(',').map(s => s.trim()))
            Object.defineProperty(overrides, field, { value: key, configurable: true, enumerable: true, writable: true });
        }
        if (cell) state.cells[key] = cell;
        else {
          delete state.cells[key];
          state.layout = state.layout.filter(k => k !== key);
        }
        session.setLayout(state);
        if (kind === 'code') dependenciesDirty = true;
        refresh();
        article.querySelector('[data-id="' + CSS.escape(key) + '"]')?.scrollIntoView({ block: 'nearest' });
      },
    });
  }
  let opening: { path: string; name: string; book: OpenNotebook; dependencies: Session['dependencies'] } | undefined;
  let stem = '';
  let dependenciesDirty = false;

  function resolveCells() {
    if (!dependenciesDirty || !path) return;
    dependenciesDirty = false;
    const current = session;
    current.dependencies = undefined;
    current.resolving = undefined;
    if (!host.resolveCells && !Object.values(current.doc.cells).some(c => c.kind === 'code')) return;
    const loading = cellDependencies(path, current.doc, host.draftSnapshot(), host.resolveCells);
    current.resolving = loading;
    loading.then(dependencies => {
      if (current.resolving !== loading) return;
      current.dependencies = dependencies;
      if (current !== session) return;
      models.clear();
      model = null;
      refresh();
    }).catch(error => { if (current === session && current.resolving === loading) setError(error.message); });
  }

  async function open(files: File[]) {
    if (embed) throw Error('Open the notebook in the playground.');
    const book = await openNotebook(files, host.loadAnalysis);
    const name = files.find(f => isNotebook(f.name))!.name.replace(/\.flatnb(?: \(\d+\))?(?:\.zip)?$/i, '');
    const copy = await window.FlatPPLWebBundles.open(book.model, name, () => false);
    const dependencies = await cellDependencies(copy.path, book.doc, host.draftSnapshot());
    opening = { path: copy.path, name, book, dependencies };
    host.navigate(copy.path);
  }
  function arrange() {
    if (!finish() || !model) return;
    arrangeCells(session.main(model), session.order, next => {
      if (next) session.setLayout(next);
      else {
        session.arranged = false;
        session.dirty = true;
      }
      draw();
    });
  }
  async function attachRun(file: File) {
    if (file.size > window.FlatPPLEngine.DEFAULT_LIMITS.maxArchiveBytes) throw Error('Run exceeds the archive size limit.');
    const book = session, name = session.variant;
    const run = await readAttachment(new Uint8Array(await file.arrayBuffer()), file.name, await host.loadAnalysis(), api);
    await book.resolving;
    if (book !== session || name !== session.variant) throw Error('The active notebook or variant changed.');
    if (!finish() || !refresh() || !model || invalid) throw Error('Resolve the source errors before attaching a run.');
    const current = model;
    const targets = current.cells.filter(c => nbInputs.plan(c, current)?.kind === 'posterior');
    let target = run.name;
    if (!targets.some(c => c.id === target)) {
      const matches = targets.filter(c => current.stamp(c.id) === run.stamp);
      if (matches.length !== 1) throw Error('No unique matching posterior in the active variant.');
      target = matches[0].id;
    }
    const domain = current.values.bindings.get(target)?.inferredType?.domain;
    nbResults.attachRun(current, target, attachDraws(run, current.stamp(target), domain), updateResults);
    session.dirty = true;
    refresh();
    return session.runId(target);
  }
  async function saveBook(kind: 'standalone' | 'linked' | 'bundle') {
    resolveCells();
    if (kind === 'bundle' && session.resolving) await session.resolving;
    if (!finish() || !refresh() || !model || !path) throw Error('Open a model first.');
    const saving = session;
    const { cells, layout } = session.layout(model);
    const base = host.editor.getSource();
    const bundle = kind === 'bundle';
    const { runs, results } = session.snapshot(modelFor, bundle);
    const book = { ...session.doc, cells, layout, runs };
    delete book.source;
    const name = stem + '.flatnb';
    if (bundle) {
      if (invalid) throw Error('Resolve the source errors before exporting a bundle.');
      if (results.size && stable(session.inputs) !== stable(session.defaults))
        throw Error('Save the current inputs as defaults before including results in a bundle.');
      const original = { ...model, context: withCells(host.context, session.dependencies), source: base };
      await host.download(await packNotebook(book, original, results, await host.loadAnalysis()), name + '.zip');
    } else {
      if (kind === 'standalone') {
        if (['baseline', ...Object.keys(book.variants ?? {})].some(name =>
            window.FlatPPLEngine.sourceDependencies(session.source(base, name).source).length))
          throw Error('This model has dependencies. Save a notebook bundle to include them.');
        book.source = null;
        let id = 'model';
        while (Object.hasOwn(cells, id)) id = '_' + id;
        cells[id] = { kind: 'code', base: true, lines: base.split('\n') };
      }
      await host.download(new TextEncoder().encode(writeNotebook(book)), name, 'application/json');
    }
    saving.dirty = false;
  }
  const selected = (button: any, on: boolean) => button.setAttribute('aria-pressed', String(on));
  function mode(now: boolean, render = true) {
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
    if (open && render)
      prepare().then((ok) => {
        if (ok && notebook) refresh();
      });
  }
  bar.addEventListener('click', (e: any) => {
    if (!e.target.dataset.mode) return;
    if (e.target.dataset.mode === 'source' && host.showSource) return host.showSource();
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
    host.changed?.();
    const old = doc.scrollTop;
    article.replaceChildren();
    const state = arrangement(session.main(model), session.order);
    inputs.hidden = !!embed || !model.externalNames.length;
    variant.hidden = !Object.keys(session.doc.variants ?? {}).length;
    variant.replaceChildren(...['baseline', ...Object.keys(session.doc.variants ?? {})].map(name => new Option(name, name)));
    variant.value = session.variant;
    function equation(c: nbNotation.Cell, parent: HTMLElement) {
      if (!model) return;
      const row = el('section', 'nb-cell nb-' + c.type, parent);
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
      nbResults.attach(row, c, model, !!c.error, scratchEditor());
    }

    const groups = new Map<string, nbNotation.Cell[]>();
    for (const c of model.cells) {
      const owner = session.owners.get(c.first);
      if (!owner) continue;
      if (!groups.has(owner)) groups.set(owner, []);
      groups.get(owner)!.push(c);
    }
    const replaced = new Set(Object.keys(session.doc.variants?.[session.variant]?.overrides ?? {}));
    for (const id of state.layout) {
      const cell = state.cells[id];
      if (cell.kind === 'binding' || cell.kind === 'source') {
        const c = state.row.get(id);
        if (c) equation(c, article);
        else if (cell.kind === 'binding' && !replaced.has(cell.binding))
          el('p', 'nb-warning', article, 'Missing binding ' + esc(cell.binding));
        continue;
      }
      if (cell.kind === 'code' && cell.variant && cell.variant !== session.variant) continue;
      const code = cell.kind === 'code';
      const box = el('section', code ? 'nb-code' : 'nb-cell nb-extra', article);
      box.dataset.id = id;
      const header = el('div', 'nb-extra-head nb-ui', box);
      const label = code ? cell.variant ? cell.variant + ' · FlatPPL' : 'FlatPPL' : cell.kind;
      el('span', '', header, esc(label));
      const button = el('button', 'nb-command', header, 'Edit');
      button.setAttribute('aria-label', 'Edit ' + cell.kind + ' cell');
      button.onclick = () => extra(cell.kind, id);
      if (code) {
        const issue = session.issues.get(id);
        if (issue) el('p', 'nb-warning', box, esc(issue));
        const rows = groups.get(id) ?? [];
        if (!rows.length) el('p', 'nb-placeholder', box, 'Empty code cell');
        for (const c of rows) equation(c, box);
      } else {
        box.dataset.extra = cell.kind;
        box.dataset.cell = ':' + id;
        if ('beside' in cell && cell.beside) {
          const prev = box.previousElementSibling;
          if (prev?.matches('[data-extra=plot],[data-extra=table]')) {
            const pair = el('div', 'nb-pair', article);
            pair.append(prev, box);
          }
        }
        paintCell(el('div', 'nb-extra-body', box), cell, model, lookup);
      }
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
    host.changed?.();
    for (const row of article.querySelectorAll('.nb-cell')) {
      if (row.dataset.extra) {
        const cell = session.doc.cells[row.dataset.id!];
        if (cell && cell.kind !== 'code' && cell.kind !== 'binding' && cell.kind !== 'source')
          paintCell(row.querySelector('.nb-extra-body')!, cell, model, lookup);
        continue;
      }
      const c = model?.cells.find((c: any) => c.id === row.dataset.cell);
      const slot = row.querySelector('.nb-output');
      if (!c && slot) {
        row.querySelector('.nb-run')?.remove();
        slot.replaceChildren();
      }
      if (c && slot) {
        showAction(row, c);
        slot.innerHTML = show(c, model, !!c.error);
        nbResults.attach(row, c, model, !!c.error, scratchEditor());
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
    if (opening?.path === path) {
      stem = opening.name;
      session.open(opening.book);
      session.dependencies = opening.dependencies;
      dependenciesDirty = false;
      opening = undefined;
    }
    try {
      resolveCells();
      const { source, owners, issues } = session.source(host.editor.getSource());
      session.owners = owners;
      session.issues = issues;
      if (source !== model?.source || model.inputs !== session.inputs)
        model = build(api, source, withCells(host.context, session.dependencies), session.inputs);
      models.set(session.variant, model!);
    } catch (e: any) {
      setError(e.message);
      return false;
    }
    const count = (model?.errors.size || 0) + session.issues.size;
    setError(count ? count + ' ' + (count === 1 ? 'cell needs' : 'cells need') + ' attention.' : '');
    if (model) try { session.restore(modelFor, updateResults); }
    catch (error: any) { setError(error.message); }
    for (const [id, entry] of visible) {
      if (invalid || !model) continue;
      if (model.byName.has(id)) nbResults.refreshProjections(entry, model, id);
      else {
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
    const selected = model.byName.get(id);
    if (selected) {
      const owner = session.owners.get(selected.first);
      const cell = owner && session.doc.cells[owner];
      if (session.variant !== 'baseline' && selected.type === 'eq' && !(cell && cell.kind === 'code' && cell.variant))
        return extra('code', undefined, selected);
      if (owner) return extra('code', owner);
    }
    // Masking an override preserves line numbers, but can change character offsets.
    if (session.variant !== 'baseline') return tools.say('Switch to baseline to edit shared source notes.');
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
      tail: host.editor.getSource().length - c.to,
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
      const key = e.key.toLowerCase(),
        mod = e.metaKey || e.ctrlKey;
      const act = (f: any) => {
        e.stopPropagation();
        e.preventDefault();
        f();
      };
      if (mod && key === 's') return act(() => host.save());
      if (e.target.closest('.nb-stat,.nb-param,.nb-param-message,.nb-picker,.nb-ui,.fp-symbols,.fp-data')) return;
      if (canEdit && mod && (key === 'z' || key === 'y')) return act(() => historyStep(e.shiftKey || key === 'y'));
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
    if (session.suspend() && path) drafts.set(path, { session, stem });
    models.clear();
    article.replaceChildren();
    path = host.path;
    const draft = path && opening?.path !== path ? drafts.get(path) : undefined;
    if (path) drafts.delete(path);
    session = draft?.session ?? new Session();
    dependenciesDirty = !!draft;
    session.resume();
    inputs.hidden = variant.hidden = true;
    stem = draft?.stem ?? (path?.split('/').pop() || 'model').replace(/\.flatppl$/i, '');
    tools.updateFind();
    mode(opening?.path === path || notebook);
  }
  readingChanges.addEventListener('change', (e) => {
    if ((e as CustomEvent).detail !== path || !api) return;
    if (active && !finish()) return;
    model = null;
    models.clear();
    if (notebook) refresh();
  });
  tools = nbWorkspace({
    host,
    arrange,
    extra,
    sourceOnly,
    canRewrite: (id: string) => session.variant === 'baseline' && !session.owners.has(model?.byName.get(id)?.first ?? -1),
    saveBook,
    attachRun,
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
    // The workspace owns the text buffers. Reopen on external notebook edits.
    // Source changes keep the current run so the notebook can show staleness.
    async loadDocument(doc: Notebook, results: OpenNotebook['results'] = new Map()) {
      path = host.path;
      stem = (path?.split('/').pop() || 'model').replace(/\.flatppl$/i, '');
      if (!await prepare()) throw Error(invalid || 'Could not load the model.');
      session.suspend();
      session = new Session();
      session.open({ doc, results, model: new Uint8Array() });
      if (!Object.keys(doc.cells).length && !doc.layout.length) session.arranged = false;
      active?.editor.destroy();
      active = model = null;
      models.clear();
      dependenciesDirty = true;
      mode(true, false);
      refresh();
    },
    replaceSource() {
      active?.editor.destroy();
      active = model = null;
      models.clear();
      dependenciesDirty = true;
      if (notebook) refresh();
    },
    runName: (target: string) => session.runId(target),
    document() {
      const { runs } = session.snapshot(modelFor, false);
      const state = model && !session.arranged ? session.layout(model) : session.doc;
      return { ...session.doc, runs, cells: { ...state.cells }, layout: state.layout };
    },
    finish,
    changeFile,
    showSaveMenu() {
      if (doc.hidden || (sourceOnly() && !session.dirty && !session.ids().length)) return false;
      bar.querySelector('[data-cmd=file]').click();
      return true;
    },
    // Saving a source copy or renaming a folder changes the path used by
    // changeFile to park the active notebook and resume its siblings.
    moveDraft(from: string, to: string) {
      if (from === to) return;
      const move = (key: string) => key === from || key.startsWith(from + '/') ? to + key.slice(from.length) : key;
      const name = to.split('/').pop()!.replace(/\.flatppl$/i, '');
      if (path === from) stem = name;
      if (path) path = move(path);
      for (const [key, draft] of [...drafts]) {
        const next = move(key);
        if (next === key) continue;
        if (key === from) draft.stem = name;
        drafts.delete(key);
        drafts.set(next, draft);
      }
    },
    hasUnsavedWork: () => session.dirty || [...drafts.values()].some(draft => draft.session.dirty),
    sourceChanged() {
      dependenciesDirty = true;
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
