// @ts-check
// @flatppl/viewer — plot-pane frame + per-binding errors —
//
// setPlotEnabled toggles the plot pane; renderPlotFrame builds the
// stable toolbar + chart-host scaffold every renderer fills.
// renderTextValue shows a constant scalar (literal / Dirac /
// deterministic-arithmetic result). errorsForBinding surfaces
// type-error rows the info panel echoes. makeActionButton is the
// codicon-based icon button used by preset/domain controls.

import { renderPlotForCurrent } from './render-plot.js';
import { renderMathForCurrent } from './render-math.js';
import { renderSampleStats } from './render-record.js';
import { computePanelLayout, dividerPartner, clampSplit, PANEL_DOM } from './panels.js';
import type { PanelId } from './panels.js';
import { fitGraph } from './dag.js';
import { resizeAllEchartsInPlot } from './orchestration.js';
import { $, displayBindingName, esc, listScalarAxes, renderDocTitle } from './util.js';
import { downloadMeasure } from './export-samples.js';
import { formatDiagnosticMessage } from './diagnostics.js';
import type { SourceDiagnostic } from './diagnostics.js';
/**
 * Return the analyzer-level error diagnostics that landed on a
 * binding (typeinfer mismatches, undefined refs, etc.), or null
 * if there are none. Source for both the plot pane's
 * "semantically invalid" message and the DAG's red error border.
 */
import { cancelAllSampling } from './worker.js';
import type { Ctx } from './types';

/**
 * Persist the viewer's cross-reload view state through the host
 * adapter (VS Code's setState/getState, or a web host's own
 * store). `host.saveState` replaces the whole saved object rather
 * than merging, so every field the viewer wants to survive a
 * reload/panel-close must be written together here — a call site
 * that saved only its own field would silently drop the others.
 */
export function saveViewState(ctx: Ctx): void {
  if (!ctx.host || typeof ctx.host.saveState !== 'function') return;
  // A panel this mount may not show, or one shown in another window, has a
  // flag that says nothing about the user's choice. Keep its stored flag, so
  // a host that shares saved state between windows reopens the full view.
  const foreign = (id: PanelId) =>
    (!!ctx.panelAllowed && !ctx.panelAllowed.has(id)) || ctx.panelPlacement?.[id] === 'detached';
  try {
    const anyForeign = foreign('plot') || foreign('graph') || foreign('math');
    const stored = anyForeign && typeof ctx.host.loadState === 'function' ? ctx.host.loadState() : null;
    const flag = (id: PanelId, key: 'plotEnabled' | 'graphEnabled' | 'mathEnabled') =>
      foreign(id) ? stored?.[key] : ctx[key];
    ctx.host.saveState({
      plotEnabled: flag('plot', 'plotEnabled'),
      graphEnabled: flag('graph', 'graphEnabled'),
      mathEnabled: flag('math', 'mathEnabled'),
      inferenceOpts: ctx.inferenceOpts,
      collapsedReifications: Array.from(ctx.collapsedReifications || []),
    });
  } catch (_) {}
}

export function errorsForBinding(ctx: Ctx, bindingName: any, includeDependencies = false) {
  if (ctx.sourceErrors?.length) return ctx.sourceErrors;
  if (!bindingName || !ctx.currentState || !ctx.currentState.data
      || !ctx.currentState.data.nodes) return null;
  const { nodes, edges } = ctx.currentState.data;
  let hasErrors = false;
  for (let i = 0; i < nodes.length; i++) {
    if (!nodes[i].errors?.length) continue;
    if (nodes[i].id === bindingName) return nodes[i].errors;
    hasErrors = true;
  }
  if (!includeDependencies || !hasErrors) return null;
  // The graph marks the offending binding. A standalone plot must also
  // show the error when the user selects a result that depends on it.
  const inputs = new Map<string, string[]>();
  for (const { source, target } of edges ?? []) {
    if (!inputs.has(target)) inputs.set(target, []);
    inputs.get(target)!.push(source);
  }
  const needed = new Set([bindingName]);
  for (const name of needed) for (const input of inputs.get(name) ?? []) needed.add(input);
  return nodes.find((node: any) => needed.has(node.id) && node.errors?.length)?.errors ?? null;
}

/** Clear an invalid plot and make its source errors reachable by keyboard. */
export function showPlotDiagnostics(ctx: Ctx, diagnostics: SourceDiagnostic[]): void {
  showPlotMessage(ctx, '<strong>Source needs attention</strong>');
  const message = $('plot-empty');
  message.setAttribute('role', 'status');
  for (const diagnostic of diagnostics) {
    const point = diagnostic.loc?.start;
    const row = document.createElement('p');
    row.textContent = formatDiagnosticMessage(diagnostic.message);
    message.appendChild(row);
    if (point) {
      const importedPath = diagnostic.path && diagnostic.path !== '<entry>'
        && diagnostic.path !== ctx.currentPath ? diagnostic.path : null;
      const location = document.createElement('p');
      location.textContent = (importedPath ? importedPath + ': ' : '')
        + 'Line ' + (point.line + 1) + ', column ' + (point.col + 1) + ' ';
      if (importedPath ? ctx.host.openModule : ctx.host.revealSourceLine) {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'viewer-action';
        button.textContent = importedPath ? 'Open module' : 'Jump to error';
        button.addEventListener('click', () => importedPath
          ? ctx.host.openModule?.(importedPath) : ctx.host.revealSourceLine?.(point.line));
        location.appendChild(button);
      }
      message.appendChild(location);
    }
  }
}

/**
 * Reset plot-content's inline style. The marginals view sets
 * display:grid with several layout properties; subsequent
 * single-chart views need a clean slate so their content fills
 * the pane without inheriting a stale grid.
 */
export function resetPlotContentStyle(ctx: Ctx) {
  const el = $('plot-content');
  el.style.display = '';
  el.style.gridTemplateColumns = '';
  el.style.gridTemplateRows = '';
  el.style.gap = '';
  el.style.padding = '';
  el.style.boxSizing = '';
  el.style.flexDirection = '';
}

/** Dispose every chart before replacing its DOM, including corner-grid cells. */
export function disposePlotCharts(ctx: Ctx, root: HTMLElement = $('plot-content')): void {
  ctx.stopPlotPanning?.();
  ctx.stopPlotPanning = undefined;
  if (root.id === 'plot-content') {
    const body = root.querySelector('.plot-body');
    if (body) ctx._plotResizeObserver?.unobserve(body);
  }
  const charts = new Set<any>();
  if (ctx.plotEchart) charts.add(ctx.plotEchart);
  // No chart exists before the chart library loads.
  const elements = typeof echarts === 'undefined' ? [] : [root, ...Array.from(root.querySelectorAll('div'))];
  for (const element of elements) {
    const chart = echarts.getInstanceByDom(element);
    if (chart) charts.add(chart);
  }
  for (const chart of charts) {
    try { chart.dispose(); } catch (_) {}
  }
  ctx.plotEchart = null;
}

/**
 * Render a message into the plot pane in place of a chart.
 *
 * SECURITY CONTRACT: `html` is TRUSTED MARKUP rendered via innerHTML so callers
 * can emphasise text (`<strong>…</strong>`, `<ul>`, error colouring). Callers
 * MUST `esc()` any model-derived interpolation (binding names, error messages)
 * before passing it in. FlatPPL identifiers cannot contain `<`, but error
 * strings and future inputs can — every current call site escapes; keep it so.
 */
export function showPlotMessage(ctx: Ctx, html: string, options?: { cancellable?: boolean; hint?: boolean; progress?: boolean }) {
  disposePlotCharts(ctx);
  resetPlotContentStyle(ctx);
  const el = $('plot-content');
  const cancellable = options && options.cancellable;
  const hint       = options && options.hint;
  const progress   = options && options.progress;
  // A determinate progress bar for off-thread samplers (MH / emcee / AMIS),
  // updated via updatePlotProgress as the worker streams mcmcProgress. Starts
  // empty; if no progress arrives the bar simply stays at 0 (the Stop button
  // still works), so it degrades to the old indeterminate behaviour.
  const progHtml = progress
    ? '<div class="plot-progress" role="progressbar" aria-label="Sampling" aria-valuenow="0"><div class="plot-progress-fill" id="plot-progress-fill"></div></div>'
      + '<div class="plot-progress-label" id="plot-progress-label"></div>'
    : '';
  const stopHtml = cancellable
    ? '<div><button class="plot-stop-btn" id="plot-stop-btn">Stop</button></div>'
    : '';
  const cls = hint ? ' class="hint"' : '';
  el.innerHTML = '<div id="plot-empty"' + cls + '>' + html + progHtml + stopHtml + '</div>';
  if (cancellable) {
    const btn = document.getElementById('plot-stop-btn');
    // Wrap to bind ctx — the
    // click handler invokes its callback with the MouseEvent.
    if (btn) btn.addEventListener('click', function () { cancelAllSampling(ctx); });
  }
}

// Update the determinate progress bar drawn by showPlotMessage({progress:true}).
// `frac` in [0,1]; `phase` labels the stage ('warmup' / 'sample' / 'amis').
export function updatePlotProgress(_ctx: Ctx, frac: number, phase: string, detail?: string) {
  const fill = document.getElementById('plot-progress-fill');
  const label = document.getElementById('plot-progress-label');
  if (!fill) return;
  const pct = Math.max(0, Math.min(1, frac)) * 100;
  fill.style.width = pct.toFixed(1) + '%';
  fill.parentElement?.setAttribute('aria-valuenow', pct.toFixed(1));
  if (label) {
    const nice = phase === 'amis' ? 'AMIS' : phase === 'warmup' ? 'warmup'
      : phase === 'optimize' || phase === 'approximation' ? 'fitting'
        : phase === 'prepare' ? 'preparing target' : 'sampling';
    label.textContent = (detail ? detail + ' · ' : nice + ' ') + pct.toFixed(0) + '%';
  }
}

export function makeActionButton(ctx: Ctx, iconKey: any, title: any) {
  const b = document.createElement('button');
  b.type = 'button';
  b.title = title;
  b.setAttribute('aria-label', title);
  b.style.background = 'transparent';
  b.style.color = 'var(--vscode-foreground, #cccccc)';
  b.style.border = '1px solid var(--vscode-button-border, rgba(255,255,255,0.15))';
  b.style.borderRadius = '3px';
  b.style.padding = '2px 4px';
  b.style.display = 'inline-flex';
  b.style.alignItems = 'center';
  b.style.justifyContent = 'center';
  b.style.cursor = 'pointer';
  b.style.opacity = '0.75';
  b.innerHTML = '<svg width="14" height="14" viewBox="0 0 16 16" '
    + 'xmlns="http://www.w3.org/2000/svg" fill="currentColor" '
    + 'aria-hidden="true"><path d="' + ctx.CODICON_PATHS[iconKey] + '"/></svg>';
  b.addEventListener('mouseenter', function() { b.style.opacity = '1'; });
  b.addEventListener('mouseleave', function() { b.style.opacity = '0.75'; });
  return b;
}

/**
 * Action button whose face is a Unicode glyph rather than a codicon SVG.
 * Same subtle styling as `makeActionButton` so the two read as one button
 * family in the toolbar. Used for the profile-plot "find maximum" (⛰) and
 * "auto-fit domain" (✨) actions, which sit next to the input / domain
 * selectors. Disabling drops opacity and blocks pointer events; re-enable
 * with `setGlyphButtonEnabled`.
 */
export function makeGlyphButton(glyph: string, title: string) {
  const b = document.createElement('button');
  b.type = 'button';
  b.title = title;
  b.setAttribute('aria-label', title);
  b.style.background = 'transparent';
  b.style.color = 'var(--vscode-foreground, #cccccc)';
  b.style.border = '1px solid var(--vscode-button-border, rgba(255,255,255,0.15))';
  b.style.borderRadius = '3px';
  b.style.padding = '1px 5px';
  b.style.display = 'inline-flex';
  b.style.alignItems = 'center';
  b.style.justifyContent = 'center';
  b.style.cursor = 'pointer';
  b.style.opacity = '0.75';
  b.style.fontSize = '1.05em';
  b.style.lineHeight = '1';
  b.textContent = glyph;
  b.addEventListener('mouseenter', function() { if (!b.disabled) b.style.opacity = '1'; });
  b.addEventListener('mouseleave', function() { if (!b.disabled) b.style.opacity = '0.75'; });
  return b;
}

/** Toggle a glyph action button's enabled state (used while its async
    action runs so it can't be double-fired). */
export function setGlyphButtonEnabled(b: HTMLButtonElement, enabled: boolean) {
  b.disabled = !enabled;
  b.style.opacity = enabled ? '0.75' : '0.4';
  b.style.pointerEvents = enabled ? '' : 'none';
}

/** Small popup anchored under `anchor` to pick the sample-export format.
 *  Both formats are gzip-compressed. Toggles on repeat click; click-outside
 *  closes; single reused element keyed by id. */
function openExportMenu(anchor: HTMLElement, measure: any, bindingName: any) {
  const existing = document.getElementById('flatppl-export-menu');
  if (existing) { existing.remove(); return; }   // second click on the button toggles it shut

  const menu = document.createElement('div');
  menu.id = 'flatppl-export-menu';
  menu.style.position = 'fixed';
  menu.style.zIndex = '1000';
  menu.style.minWidth = '150px';
  menu.style.background = 'var(--vscode-menu-background, #252526)';
  menu.style.color = 'var(--vscode-menu-foreground, #cccccc)';
  menu.style.border = '1px solid var(--vscode-menu-border, rgba(255,255,255,0.15))';
  menu.style.borderRadius = '3px';
  menu.style.boxShadow = '0 2px 8px rgba(0,0,0,0.4)';
  menu.style.padding = '0.25em 0';
  menu.style.fontSize = '0.92em';
  menu.style.fontFamily = 'var(--vscode-font-family, sans-serif)';

  function closeMenu() {
    document.removeEventListener('mousedown', onDown, true);
    menu.remove();
  }
  function onDown(ev: any) {
    if (menu.contains(ev.target) || anchor.contains(ev.target)) return;
    closeMenu();
  }

  const items: Array<{ label: string; fmt: 'csv' | 'json' }> = [
    { label: 'CSV (.csv.gz)', fmt: 'csv' },
    { label: 'JSON (.json.gz)', fmt: 'json' },
  ];
  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    const row = document.createElement('div');
    row.textContent = it.label;
    row.style.padding = '0.35em 1em';
    row.style.cursor = 'pointer';
    row.addEventListener('mouseenter', function () { row.style.background = 'var(--vscode-menu-selectionBackground, #094771)'; });
    row.addEventListener('mouseleave', function () { row.style.background = ''; });
    row.addEventListener('click', function () { closeMenu(); void downloadMeasure(measure, bindingName, it.fmt); });
    menu.appendChild(row);
  }

  document.body.appendChild(menu);
  const r = anchor.getBoundingClientRect();
  const mr = menu.getBoundingClientRect();
  let x = r.left;
  let y = r.bottom + 2;
  if (x + mr.width > window.innerWidth) x = window.innerWidth - mr.width - 4;
  if (y + mr.height > window.innerHeight) y = r.top - mr.height - 2;
  menu.style.left = x + 'px';
  menu.style.top = y + 'px';

  // Defer so the click that opened the menu doesn't immediately close it.
  setTimeout(function () { document.addEventListener('mousedown', onDown, true); }, 0);
}

function panelEnabled(ctx: Ctx): Record<PanelId, boolean> {
  return { graph: !!ctx.graphEnabled, plot: !!ctx.plotEnabled, math: !!ctx.mathEnabled };
}

function panelLayout(ctx: Ctx) {
  const count = ctx.currentState?.data.nodes?.length;
  return computePanelLayout(panelEnabled(ctx), {
    compactGraph: count > 0 && count <= 3,
  });
}

/**
 * Apply the three toggle flags to the DOM through the one layout rule
 * (panels.ts computePanelLayout, element ids from PANEL_DOM): panel
 * visibility + flex share, the `full` (lone panel) and `first` (topmost,
 * no top border) states, which dividers are live, the toggle buttons'
 * on/off face, and the "everything hidden" note.
 */
export function applyPanelLayout(ctx: Ctx) {
  const enabled = panelEnabled(ctx);
  const layout = panelLayout(ctx);
  for (const p of layout.panels) {
    const dom = PANEL_DOM[p.id];
    const el = $(dom.panel);
    el.classList.toggle('hidden', !p.visible);
    el.classList.toggle('full', p.full);
    el.classList.toggle('first', p.first);
    // A lone panel fills the area without overwriting stored divider sizes.
    el.style.flex = !p.visible || p.full ? p.flex : ctx.panelSizes?.[p.id] || p.flex;
    const btn = $(dom.toggle);
    // A detached panel is still shown, in another window.
    const detached = ctx.panelPlacement?.[p.id] === 'detached';
    const pressed = enabled[p.id] || detached;
    btn.classList.toggle('on', pressed);
    // The face is just the label; the on/off state is the button's
    // filled/outlined rendering (templates.ts `.on`) plus aria-pressed —
    // a ": on"/": off" suffix crowded the header's binding line.
    btn.setAttribute('aria-pressed', String(pressed));
    btn.textContent = dom.label;
    // Hosts without the pane breakout (VS Code) never set either field, so
    // their toggles keep exactly the markup above.
    if (ctx.panelAllowed) btn.hidden = !ctx.panelAllowed.has(p.id);
    if (ctx.panelPlacement) applyPlacementFace(btn, p.id, detached);
  }
  for (const d of layout.dividers) {
    const id = PANEL_DOM[d.after].dividerAfter;
    if (id) {
      $(id).classList.toggle('hidden', !d.visible);
      if (d.visible) updateDividerLabel(ctx, d.after);
    }
  }
  $('panels-hidden').hidden = layout.visibleCount > 0;
  ($('collapse-all-btn') as HTMLButtonElement).disabled = !ctx.graphEnabled || !ctx.currentState?.data.reifications?.length;
}

const dockedTitles = new WeakMap<HTMLElement, string | null>();

/** Mark a toggle whose panel lives in another window. The arrow is
 *  decoration; screen readers hear "Plots (in a separate window)". */
function applyPlacementFace(btn: HTMLElement, id: PanelId, detached: boolean): void {
  if (!dockedTitles.has(btn)) dockedTitles.set(btn, btn.getAttribute('title'));
  btn.classList.toggle('detached', detached);
  if (!detached) {
    const title = dockedTitles.get(btn);
    if (title != null) btn.setAttribute('title', title);
    return;
  }
  const arrow = document.createElement('span');
  arrow.setAttribute('aria-hidden', 'true');
  arrow.textContent = ' ↗';
  const note = document.createElement('span');
  note.className = 'viewer-sr-only';
  note.textContent = ' (in a separate window)';
  btn.appendChild(arrow);
  btn.appendChild(note);
  btn.setAttribute('title', PANEL_DOM[id].label + ' is in a separate window. Select to return it here.');
}

function updateDividerLabel(ctx: Ctx, after: PanelId): void {
  const partner = dividerPartner(panelLayout(ctx), after);
  const id = PANEL_DOM[after].dividerAfter;
  if (!partner || !id) return;
  const a = $(PANEL_DOM[after].panel).getBoundingClientRect().height;
  const b = $(PANEL_DOM[partner].panel).getBoundingClientRect().height;
  const pct = a + b > 0 ? Math.round(100 * a / (a + b)) : 50;
  const divider = $(id);
  divider.setAttribute('aria-label', 'Resize ' + PANEL_DOM[after].label.toLowerCase() + ' and ' + PANEL_DOM[partner].label.toLowerCase());
  divider.setAttribute('aria-controls', PANEL_DOM[after].panel + ' ' + PANEL_DOM[partner].panel);
  divider.setAttribute('aria-valuenow', String(pct));
  divider.setAttribute('aria-valuetext', PANEL_DOM[after].label + ' ' + pct + '%');
}

const activePanelDrags = new WeakSet<Ctx>();

/**
 * Wire the drag handle that follows panel `after` to resize that panel
 * against the next visible one (panels.ts dividerPartner). Both sides
 * keep a minimum height; the split is written as px flex-basis on both
 * so it is exactly what the user dragged to, while flex-grow stays 1 so
 * later host resizes redistribute proportionally.
 */
export function installPanelDivider(ctx: Ctx, after: PanelId): () => void {
  const dividerId = PANEL_DOM[after].dividerAfter;
  if (!dividerId) return () => {};
  const divider = $(dividerId);
  const main = $('main');
  let drag: { pointer: number; y: number; a: number; b: number; partner: PanelId } | null = null;
  let priorCursor = '', priorSelect = '';
  function resize(partner: PanelId, a: number, b: number, dy: number) {
    const split = clampSplit(a, b, dy, 80);
    // Snapshot all visible sizes so resizing a pair does not change
    // the third panel's share when a default percentage becomes pixels.
    ctx.panelSizes ||= {};
    for (const panel of panelLayout(ctx).panels) {
      if (panel.visible) {
        const el = $(PANEL_DOM[panel.id].panel);
        ctx.panelSizes[panel.id] = '1 1 ' + el.getBoundingClientRect().height + 'px';
      }
    }
    ctx.panelSizes[after] = '1 1 ' + split.a + 'px';
    ctx.panelSizes[partner] = '1 1 ' + split.b + 'px';
    applyPanelLayout(ctx);
  }
  function onDown(ev: PointerEvent) {
    const partner = dividerPartner(panelLayout(ctx), after);
    if (activePanelDrags.has(ctx) || ev.button !== 0 || !partner || !panelEnabled(ctx)[after]) return;
    ev.preventDefault();
    divider.focus();
    divider.setPointerCapture(ev.pointerId);
    activePanelDrags.add(ctx);
    drag = { pointer: ev.pointerId, y: ev.clientY, partner,
      a: $(PANEL_DOM[after].panel).getBoundingClientRect().height,
      b: $(PANEL_DOM[partner].panel).getBoundingClientRect().height };
    priorCursor = main.style.cursor;
    priorSelect = main.style.userSelect;
    main.style.cursor = 'row-resize';
    main.style.userSelect = 'none';
  }
  function onMove(ev: PointerEvent) {
    if (drag && ev.pointerId === drag.pointer) resize(drag.partner, drag.a, drag.b, ev.clientY - drag.y);
  }
  function onUp(ev?: PointerEvent) {
    if (!drag || (ev && ev.pointerId !== drag.pointer)) return;
    const pointer = drag.pointer;
    drag = null;
    activePanelDrags.delete(ctx);
    if (divider.hasPointerCapture(pointer)) divider.releasePointerCapture(pointer);
    main.style.cursor = priorCursor;
    main.style.userSelect = priorSelect;
  }
  function onKey(ev: KeyboardEvent) {
    const partner = dividerPartner(panelLayout(ctx), after);
    if (!partner || !['ArrowUp', 'ArrowDown', 'Home', 'End'].includes(ev.key)) return;
    ev.preventDefault();
    const a = $(PANEL_DOM[after].panel).getBoundingClientRect().height;
    const b = $(PANEL_DOM[partner].panel).getBoundingClientRect().height;
    const step = ev.shiftKey ? 48 : 16;
    const dy = ev.key === 'Home' ? -a : ev.key === 'End' ? b : ev.key === 'ArrowUp' ? -step : step;
    resize(partner, a, b, dy);
  }
  divider.addEventListener('pointerdown', onDown);
  divider.addEventListener('pointermove', onMove);
  divider.addEventListener('pointerup', onUp);
  divider.addEventListener('pointercancel', onUp);
  divider.addEventListener('lostpointercapture', onUp);
  divider.addEventListener('keydown', onKey);
  return () => {
    onUp();
    divider.removeEventListener('pointerdown', onDown);
    divider.removeEventListener('pointermove', onMove);
    divider.removeEventListener('pointerup', onUp);
    divider.removeEventListener('pointercancel', onUp);
    divider.removeEventListener('lostpointercapture', onUp);
    divider.removeEventListener('keydown', onKey);
  };
}

export function setGraphEnabled(ctx: Ctx, enabled: boolean) {
  ctx.graphEnabled = enabled;
  applyPanelLayout(ctx);
  saveViewState(ctx);
  requestAnimationFrame(function () {
    if (ctx.graphEnabled && ctx.cy) ctx.cy.resize();
    resizeAllEchartsInPlot(ctx);
  });
}

/**
 * Show or hide the math pane. Its content is owned by render-math.ts
 * (renderMathForCurrent), which is called on enable; while hidden the
 * pane keeps whatever it last rendered — the rows are cheap DOM and
 * re-render on the next source change anyway.
 */
export function setMathEnabled(ctx: Ctx, enabled: any) {
  ctx.mathEnabled = !!enabled;
  applyPanelLayout(ctx);
  saveViewState(ctx);
  if (ctx.mathEnabled) renderMathForCurrent(ctx);
  // The graph pane changed height: resize AND refit cytoscape (as the
  // plot toggle does), else the DAG stays clipped at its old layout.
  requestAnimationFrame(function () {
    if (ctx.graphEnabled && ctx.cy) { ctx.cy.resize(); if (ctx.graphAutoFit) fitGraph(ctx); }
    resizeAllEchartsInPlot(ctx);
  });
}

export function setPlotEnabled(ctx: Ctx, enabled: any) {
  ctx.plotEnabled = !!enabled;
  applyPanelLayout(ctx);
  saveViewState(ctx);
  if (ctx.plotEnabled) {
    // Render whatever the current plan says — including the
    // "not plottable" message if the focused binding isn't
    // chainable. Echarts also needs resize after becoming visible
    // (it measures 0×0 while collapsed).
    renderPlotForCurrent(ctx);
    resizeAllEchartsInPlot(ctx);
  } else {
    // Tear down the echart instance to avoid keeping its canvas /
    // event listeners alive while the panel is collapsed. It'll
    // be reconstructed on the next renderDensity call.
    disposePlotCharts(ctx);
  }
  // Cytoscape skipped resize while the graph pane was at a
  // different height — kick it now so the layout fills correctly.
  if (ctx.cy) {
    // requestAnimationFrame so the flex re-layout has settled
    // before we ask cytoscape for the new size.
    requestAnimationFrame(function() { if (ctx.cy) { ctx.cy.resize(); if (ctx.graphAutoFit) fitGraph(ctx); } });
  }
}

/**
 * Single entry-point for laying out a plot. Owns:
 *   - the flex-column structure of #plot-content
 *   - an optional toolbar row (controls on the left, sample-stats
 *     readout pinned right when `measure` is supplied)
 *   - the chart ctx.host that fills the remaining vertical space
 *   - disposal of any prior `ctx.plotEchart` and reset of inline styles
 *
 * Every measure-backed renderer (samples / corner / strips / kernel-
 * sample / profile / array-step) goes through here so the visual
 * framing is consistent across binding kinds. Plain text views
 * (constant scalars / records) use `renderTextValue` instead.
 *
 * opts:
 *   measure          — optional EmpiricalMeasure; drives N+ESS
 *                      readout (always shown when given, including
 *                      for unweighted measures where ESS = N).
 *   toolbarControls  — optional Element (or DocumentFragment)
 *                      appended to the LEFT of the toolbar. The
 *                      sample-stats readout (if `measure`) sits to
 *                      the RIGHT via `margin-left: auto`.
 *   chartCallback    — function(chartHost) called once the layout
 *                      is in place. The ctx.host is a div that fills
 *                      the remaining vertical space; the callback
 *                      writes its chart DOM (echarts.init,
 *                      grid layout, etc.) directly into it.
 */
export function renderPlotFrame(ctx: Ctx, opts: any) {
  resetPlotContentStyle(ctx);
  disposePlotCharts(ctx);
  const el = $('plot-content');
  el.innerHTML = '';
  el.style.display = 'flex';
  el.style.flexDirection = 'column';
  el.style.padding = '10px';
  el.style.boxSizing = 'border-box';
  el.style.gap = '8px';

  // Doc-comment math title: only occupies a slot when the currently
  // plotted binding actually carries `$...$` content (rare in the
  // corpus today) — a binding with no math gets no extra row and the
  // pane looks exactly as before.
  const titleEl = document.createElement('div');
  titleEl.className = 'plot-frame-title';
  titleEl.style.textAlign = 'center';
  titleEl.style.flexShrink = '0';
  titleEl.style.fontSize = '1.05em';
  if (renderDocTitle(ctx, titleEl, ctx.currentPlotBindingName)) {
    el.appendChild(titleEl);
  }

  const hasToolbarLeft = opts.toolbarControls != null;
  const hasMeasureStats = opts.measure != null;
  if (hasToolbarLeft || hasMeasureStats) {
    const bar = document.createElement('div');
    bar.className = 'plot-frame-toolbar';
    bar.style.display = 'flex';
    bar.style.flexWrap = 'wrap';
    bar.style.gap = opts.compactToolbar ? '0.25em 0.75em' : '0.75em';
    bar.style.alignItems = 'center';
    bar.style.padding = '0.4em 0.6em';
    bar.style.background = 'rgba(255,255,255,0.02)';
    bar.style.border = '1px solid var(--vscode-panel-border, rgba(255,255,255,0.08))';
    bar.style.borderRadius = '3px';
    bar.style.fontSize = '0.92em';
    bar.style.fontFamily = 'var(--vscode-font-family, sans-serif)';
    bar.style.flexShrink = '0';
    if (hasToolbarLeft) bar.appendChild(opts.toolbarControls);
    el.appendChild(bar);
    if (hasMeasureStats) {
      // margin-left:auto on the spacer pushes the stats readout
      // to the right edge regardless of how many controls are
      // on the left.
      const stats = renderSampleStats(ctx, opts.measure, true);
      stats.className = 'plot-stats';
      bar.appendChild(stats);
      // Download-samples button: shown for any sample-backed measure with at
      // least one scalar variate. Absent on profile/constant views (no measure).
      // Click opens a small menu to pick the (always gzip-compressed) format.
      if (listScalarAxes(opts.measure).length > 0) {
        const dlBtn = makeActionButton(ctx, 'save-as', 'Download draws (gzipped CSV or JSON)');
        dlBtn.addEventListener('click', function () {
          openExportMenu(dlBtn, opts.measure, ctx.currentPlotBindingName);
        });
        ctx.host?.mountScratch?.(ctx, opts.measure, stats, bar);
        stats.appendChild(dlBtn);
      }
    }
  }

  const chartHost = document.createElement('div');
  chartHost.className = 'plot-body';
  chartHost.style.flex = '1 1 auto';
  chartHost.style.minHeight = '0';
  chartHost.style.minWidth = '0';
  chartHost.style.position = 'relative';
  el.appendChild(chartHost);

  // Optional row beneath the chart. Used by the profile-plot path
  // to surface the lo/hi x-axis limit inputs alongside the axis
  // name, vertically aligned with where echarts' axis-name would
  // otherwise sit. Other plot types pass nothing and get the
  // previous layout (chart fills remaining height).
  if (opts.bottomRow) {
    const bottom = document.createElement('div');
    bottom.style.flexShrink = '0';
    bottom.appendChild(opts.bottomRow);
    el.appendChild(bottom);
  }

  opts.chartCallback(chartHost);
  // Opening plot settings or diagnostics changes chart height without resizing the pane.
  if (typeof ResizeObserver === 'function') {
    ctx._plotResizeObserver?.observe(chartHost);
  }
}

/**
 * Render a constant value (literal, deterministic arithmetic of
 * literals, or a degenerate distribution) as plain text in the
 * scalar-display block. Used by:
 *   - constant scalar bindings (samplesAreConstant short-circuit)
 *   - phase=fixed records / tuples (renderConstantRecord)
 *   - kernel-sample bindings whose substituted body collapses to
 *     a single value
 * The font-size auto-shrinks for long renderings (record(...) with
 * many fields) so the value still fits within the pane.
 */
// Render a constant value as text, but KEEP an input-selection toolbar mounted
// when one is supplied (a kernel / function plot whose current input yields a
// degenerate / constant output). A callable is a mapping inputs→output, so its
// input controls must always be reachable — never trap the user at a degenerate
// input with no way to pick another. With no toolbar (a genuinely fixed-phase
// binding) this is exactly renderTextValue. One place so the record and scalar
// constant paths stay unified.
export function renderConstantValue(ctx: Ctx, bindingName: any, text: any, toolbarControls?: any) {
  if (!toolbarControls) { renderTextValue(ctx, bindingName, text); return; }
  const resolved = typeof toolbarControls === 'function' ? toolbarControls() : toolbarControls;
  const composite = ('' + text).length > 16 && /[(\[]/.test(text);
  const name = bindingName ? esc(displayBindingName(bindingName)) : '';
  renderPlotFrame(ctx, {
    measure: null,
    toolbarControls: resolved,
    chartCallback: function(chartHost: any) {
      const d = document.createElement('div');
      d.className = 'scalar-display';
      d.style.display = 'flex';
      d.style.flexDirection = 'column';
      d.style.justifyContent = 'center';
      d.style.height = '100%';
      d.innerHTML = (name ? '<div class="name">' + name + '</div>' : '')
        + '<div class="' + (composite ? 'value composite' : 'value') + '">' + esc(text) + '</div>';
      chartHost.appendChild(d);
    },
  });
}

export function renderTextValue(ctx: Ctx, bindingName: any, text: any) {
  resetPlotContentStyle(ctx);
  disposePlotCharts(ctx);
  const el = $('plot-content');
  const name = bindingName ? esc(displayBindingName(bindingName)) : '';
  // Atomic values (e.g. "5", "Dirac(5)", "true") get the hero
  // 36px treatment so the value pops as the answer. Composite
  // values (records, multi-element arrays, Dirac wrappers around
  // structured bodies) fall back to a comfortable monospace
  // size — the .composite class flip is enough; the threshold
  // is "contains structural punctuation AND non-trivial length",
  // which catches both "record(a = 1.5, …)" (long) and
  // "[1.2, 3.4, 5.1, …, 3.9]" (medium). Short Dirac wraps like
  // "Dirac(5)" stay big.
  const composite = text.length > 16 && /[(\[]/.test(text);
  const valueClass = composite ? 'value composite' : 'value';
  el.innerHTML =
    '<div class="scalar-display">'
    + (name ? '<div class="name">' + name + '</div>' : '')
    + '<div class="' + valueClass + '">' + esc(text) + '</div>'
    + '</div>';
}
