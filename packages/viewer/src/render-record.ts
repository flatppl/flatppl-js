// @flatppl/viewer — record/sample-stats renderers —
//
// renderRecordMarginals + renderRecordToolbar drive the correlations/
// marginals view modes for record-shaped measures; renderAxisDropdown
// / renderGroupDropdown build the axis/group multi-select popovers;
// renderSampleStats shows the N/ESS readout; renderConstantRecord
// short-circuits the constant case; measureIsConstant /
// formatConstantMeasure detect + format constant measures.

import type { Ctx } from './types';
import { renderCornerGrid, renderDensityStrips, renderJointField } from './render-density.js';
import { defaultTableDisplay, renderRecordTable, tableControls } from './render-table.js';
import { defaultVectorDisplay, renderVectorIntervals, vectorFields, vectorSummaries } from './render-intervals.js';
import type { IntervalCurve } from './render-intervals.js';
import { curveControls, vectorControls } from './vector-controls.js';
import { generatedColumns } from './generated-quantities.js';
import { buildInferenceControl, GRADIENT_BACKENDS } from './render-controls.js';
import { renderRecordPpc } from './render-ppc.js';
import { sendWorker } from './worker.js';

import { showPlotMessage } from './render-frame.js';
import { esc, formatCount, formatLogTotalmass, formatSampleCount, formatScalar, formatValue } from './util.js';
import { renderPlotFrame, renderConstantValue, disposePlotCharts } from './render-frame.js';
import { posteriorDerivation, listScalarAxes, qualityTooltip, samplesAreConstant } from './util.js';
export function measureIsConstant(ctx: Ctx, m: any): boolean {
  if (!m) return false;
  // Short or repeated posterior draws still need their sampler controls and
  // diagnostics. Retained draws need not match the global plot atom count.
  if (m.diagnostics) return false;
  // A dataset's rows are draws, whatever their count against SAMPLE_COUNT.
  if (m.dataset) return false;
  if (m.fields) {
    for (const k in m.fields) {
      if (!measureIsConstant(ctx, m.fields[k])) return false;
    }
    return true;
  }
  if (Array.isArray(m.elems)) {
    for (let i = 0; i < m.elems.length; i++) {
      if (!measureIsConstant(ctx, m.elems[i])) return false;
    }
    return true;
  }
  if (m.shape === 'array' && m.samples instanceof Float64Array && m.dims) {
    // Atom-major SoA: stride k = prod(dims) per atom. The whole
    // array is constant iff slot s has the same value at every
    // atom, for every s in [0, k).
    const stride = m.dims.reduce(function(p: any, n: any) { return p * n; }, 1);
    if (stride === 0) return true;
    const N = m.samples.length / stride;
    for (let s = 0; s < stride; s++) {
      const v = m.samples[s];
      for (let ai = 1; ai < N; ai++) {
        if (m.samples[ai * stride + s] !== v) return false;
      }
    }
    return true;
  }
  if (m.samples instanceof Float64Array) {
    // Length-mismatch with SAMPLE_COUNT identifies a literal-array
    // measure (kind: 'array' derivation): per-atom these are
    // deterministic, even though the array's own elements differ.
    if (m.samples.length !== ctx.SAMPLE_COUNT) return true;
    return samplesAreConstant(m.samples);
  }
  return false;
}

export function formatConstantMeasure(ctx: Ctx, m: any): string {
  if (!m) return '?';
  if (m.fields) {
    const ks = Object.keys(m.fields);
    const fparts = new Array(ks.length);
    for (let i = 0; i < ks.length; i++) {
      fparts[i] = ks[i] + ' = ' + formatConstantMeasure(ctx, m.fields[ks[i]]);
    }
    return 'record(' + fparts.join(', ') + ')';
  }
  if (Array.isArray(m.elems)) {
    const eparts = new Array(m.elems.length);
    for (let ei = 0; ei < m.elems.length; ei++) {
      // Tuple element may be null when fixedValueToMeasure
      // couldn't represent it (an rngstate, typically). Surface
      // a placeholder so the rest of the tuple's structure stays
      // visible — e.g. `(record(obs = […]), <rngstate>)` for a
      // single-LHS `rand(m, rs)` result.
      eparts[ei] = m.elems[ei] ? formatConstantMeasure(ctx, m.elems[ei]) : '<rngstate>';
    }
    return '(' + eparts.join(', ') + ')';
  }
  if (m.shape === 'array' && m.samples instanceof Float64Array && m.dims) {
    const stride = m.dims.reduce(function(p: any, n: any) { return p * n; }, 1);
    return formatValue(m.samples.subarray(0, stride), undefined);
  }
  if (m.samples instanceof Float64Array && m.samples.length > 0) {
    // Two cases distinguished by sample length:
    //   - length === SAMPLE_COUNT: a per-atom scalar measure
    //     (caller verified samples are constant across atoms);
    //     surface a single number.
    //   - length !== SAMPLE_COUNT: a literal-data array
    //     (kind:'array' derivation surfaced as a record field);
    //     surface every element with array ellipsis.
    if (m.samples.length === ctx.SAMPLE_COUNT) return formatScalar(m.samples[0]);
    return formatValue(m.samples, undefined);
  }
  return '?';
}

export function renderConstantRecord(ctx: Ctx, measure: any, bindingName: string, toolbarControls?: any) {
  // A callable (kernel / function) is a MAPPING inputs→output: keep the
  // input-selection toolbar mounted even when THIS input yields a degenerate
  // (constant) output — never trap the user at the degenerate point (e.g. a
  // kernel at its 0-valued type-default inputs collapsing to record(obs=[0,…])).
  // renderConstantValue falls back to plain hero text when no toolbar is given
  // (a genuinely fixed-phase record binding).
  renderConstantValue(ctx, bindingName, formatConstantMeasure(ctx, measure), toolbarControls);
}

export function renderRecordMarginals(ctx: Ctx, measure: any, bindingName: string, extraToolbarControls: any, axisLabelOverride?: string[], staleGuard?: () => boolean) {
  const state = ctx.derivationsState, cache = ctx.measureCache;
  const isCurrent = () => ctx.derivationsState === state && ctx.measureCache === cache
    && (!staleGuard || staleGuard());
  // Detect whether this binding is a bayesupdate posterior. If so,
  // generated-quantity detection is available and the toolbar
  // will offer a "Generated" toggle group.
  const isBayesupdate = !!(
    ctx.derivationsState &&
    ctx.derivationsState.derivations &&
    ctx.derivationsState.derivations[bindingName] &&
    ctx.derivationsState.derivations[bindingName].kind === 'bayesupdate'
  );

  // Compute generated-quantity candidates once (stable across rerenders
  // of the same focused binding). Empty when not a posterior.
  const posterior = posteriorDerivation(ctx, bindingName);
  const generated = new Map<string, () => Promise<any>>();
  const vectors = vectorFields(measure, bindingName);
  for (const [name, evaluate] of generatedColumns(ctx, measure, posterior, isCurrent)) {
    if (state?.bindings.get(name)?.inferredType?.kind === 'array') {
      if (!vectors.has(name)) vectors.set(name, evaluate);
    } else generated.set(name, evaluate);
  }
  // Compute a selected column once per posterior. Its one-point interval
  // plot and the table use the same draws and weights.
  const columns = new Map<string, Promise<any>>();
  function column(name: string) {
    if (!columns.has(name)) columns.set(name, generated.get(name)!());
    return columns.get(name)!;
  }
  const genCandidates = Array.from(generated.keys(), name => ({ name }));
  for (const { name } of genCandidates) {
    if (!vectors.has(name)) vectors.set(name, async () => ({ ...await column(name), dims: [1] }));
  }
  const curves = new Map<string, () => Promise<IntervalCurve>>();
  for (const [name, evaluate] of vectors) {
    curves.set(name, async () => ({ name, summaries: vectorSummaries(await evaluate()) }));
  }
  if (state && ctx.currentBindings) {
    for (const name of ctx.currentBindings.keys()) {
      const binding = state.bindings.get(name);
      const type = binding?.inferredType;
      if (curves.has(name) || binding?.phase !== 'fixed' || type?.kind !== 'array'
          || type.rank !== 1 || !['real', 'integer'].includes(type.elem?.prim)) continue;
      curves.set(name, async () => {
        const values = FlatPPLEngine.orchestrator.valueToPlain(state.fixedValues.get(name));
        if (!Array.isArray(values)) throw new Error('No fixed vector value.');
        return { name, values };
      });
    }
  }
  const intervalCache = new Map<string, Promise<IntervalCurve>>();

  // Provenance override (tuple-plan axisLabels): swap the display label
  // only — `.key` stays the positional `[k]` form, since selection state
  // and the toolbar's checkbox/option `value`s are keyed off it. Wraps
  // listScalarAxes so every call site in this function (the outer `axes`
  // below AND the marginals view's re-list of the derived measure at
  // draw time) sees the override consistently.
  function scalarAxesWithOverride(m: any) {
    const list = listScalarAxes(m);
    if (axisLabelOverride && axisLabelOverride.length === list.length) {
      for (let ai = 0; ai < list.length; ai++) list[ai].label = axisLabelOverride[ai];
    }
    return list;
  }

  const axes = scalarAxesWithOverride(measure);
  if (axes.length === 0) {
    showPlotMessage(ctx, 'No scalar fields to plot for <strong>' + esc(bindingName) + '</strong>.', { hint: true });
    return;
  }

  // Group prefix per axis (drop any trailing "[k]"). Used by
  // marginals view's group-level selector and (separately) by
  // its boundary insets between groups. Same definition both
  // places — kept here so selection state and rendering stay in
  // sync via a single source of truth.
  function axisGroupKey(label: any) {
    const i = label.lastIndexOf('[');
    return i >= 0 ? label.slice(0, i) : label;
  }
  const allGroups: string[] = [];
  const seenGroup: Record<string, boolean> = {};
  for (let gi = 0; gi < axes.length; gi++) {
    const g = axisGroupKey(axes[gi].label);
    if (!seenGroup[g]) { seenGroup[g] = true; allGroups.push(g); }
  }

  // Reset selection when the focused binding changes. Defaults:
  //   mode='correlations'; selected = first four axes (uncapped after selection)
  //   marginalGroups = all groups (group-level selection used in
  //                                marginals mode)
  if (!ctx.recordSelection || ctx.recordSelection!.bindingName !== bindingName) {
    ctx.recordSelection = {
      bindingName: bindingName,
      mode: 'correlations',
      selected: axes.slice(0, 4).map(function(a: any) { return a.key; }),
      marginalGroups: allGroups.slice(),
      genQuantities: [],
    };
  } else {
    // Drop any selections that no longer exist (rare — defensive).
    // If the present-filter empties a previously non-empty selection,
    // every selected key vanished from this measure's axes — a transient
    // shape mismatch across re-renders of the "same" binding (e.g. a
    // single-axis posterior whose one key (`lambda`) didn't survive an
    // earlier render's seeding). Re-seed the default rather than strand
    // the user on "Select at least one axis to plot" with no way back
    // except a manual re-pick. This mirrors the marginalGroups empty-
    // guard just below; the two selection states now self-heal alike.
    // (A deliberate in-panel deselect-all routes through rerenderChart,
    // not this reconciliation, so it is never undone here.)
    const present: Record<string, boolean> = {}; axes.forEach(function(a: any) { present[a.key] = true; });
    const selected = (ctx.recordSelection.genQuantities || []).filter(name => generated.has(name));
    ctx.recordSelection.genQuantities = selected;
    for (const name of selected) present[name] = true;
    const prevSelected = ctx.recordSelection!.selected;
    const keptSelected = prevSelected.filter(function(k: any) { return present[k]; });
    ctx.recordSelection!.selected = (prevSelected.length > 0 && keptSelected.length === 0)
      ? axes.slice(0, 4).map(function(a: any) { return a.key; })
      : keptSelected;
    if (!ctx.recordSelection!.marginalGroups) ctx.recordSelection!.marginalGroups = allGroups.slice();
    else {
      const presentGroups: Record<string, boolean> = {}; allGroups.forEach(function(g: any) { presentGroups[g] = true; });
      for (const name of selected) presentGroups[name] = true;
      ctx.recordSelection!.marginalGroups = ctx.recordSelection!.marginalGroups.filter(
        function(g: any) { return presentGroups[g]; });
      if (ctx.recordSelection!.marginalGroups.length === 0) ctx.recordSelection!.marginalGroups = allGroups.slice();
    }
  }

  const previousCurves = ctx.recordSelection!.intervalQuantities;
  const selectedCurves = previousCurves?.filter(name => curves.has(name));
  ctx.recordSelection!.intervalQuantities = !selectedCurves || (previousCurves?.length && !selectedCurves.length)
    ? Array.from(curves.keys()).slice(0, 1)
    : selectedCurves;
  if (!curves.size && ctx.recordSelection!.mode === 'intervals') ctx.recordSelection!.mode = 'correlations';

  // The predictive check runs in the background once per posterior.
  let ppc: any = null;
  let ppcBuilt = false;
  let ppcError: string | null = null;
  let modeSelect: HTMLSelectElement;

  async function ensurePpc() {
    if (ppcBuilt || !isCurrent()) return;
    ppcBuilt = true;
    if (!isBayesupdate || !ctx.derivationsState) return;
    const deriv = ctx.derivationsState.derivations[bindingName];
    if (!deriv || deriv.kind !== 'bayesupdate') return;
    const matCtx: any = {
      derivations: ctx.derivationsState.derivations,
      bindings:    ctx.derivationsState.bindings,
      fixedValues: ctx.derivationsState.fixedValues,
      rootKey:     ctx.rootSeed,
      sendWorker:  function(m: any) {
        return isCurrent() ? sendWorker(ctx, m) : Promise.reject(new Error('model changed'));
      },
    };
    try {
      const result = await FlatPPLEngine.posteriorPredictive.buildPosteriorPredictive(
        deriv, matCtx, measure,
      );
      if (!result || !isCurrent()) return;
      ppc = result;
    } catch (err: any) {
      // The option stays offered, so the user can read why the check failed.
      if (!isCurrent()) return;
      ppcError = err && err.message ? err.message : String(err);
    }
    // Keep the user's current controls and chart mounted when the option arrives.
    appendPredictiveOption(modeSelect);
    if (ctx.recordSelection!.mode === 'ppc') {
      modeSelect.value = 'ppc';
      rerenderChart();
    }
  }

  // chartHostRef captures the chart-area div from the frame, so
  // rerenderChart can clear and repopulate it without rebuilding
  // the toolbar (which would close any open dropdown).
  let chartHostRef: HTMLElement | null = null;

  // Two-tier re-render. rerenderAll rebuilds the entire frame
  // (including the toolbar) — used when mode-button styling
  // changes. rerenderChart only repaints the chart host —
  // used by axis-selection toggles so the open dropdown survives.
  async function rerenderChart() {
    if (!chartHostRef) return;
    disposePlotCharts(ctx, chartHostRef);
    chartHostRef.innerHTML = '';
    // Reset inline styles the strip / grid renderer may have set
    // on a previous pass (display:grid for cornerGrid; flex for
    // strips). We re-establish from scratch each draw.
    chartHostRef.style.display = '';
    chartHostRef.style.flexDirection = '';
    chartHostRef.style.gridTemplateColumns = '';
    chartHostRef.style.gridTemplateRows = '';
    chartHostRef.style.gap = '';
    chartHostRef.style.overflow = '';
    let dm = measure;
    const names = ctx.recordSelection!.genQuantities || [];
    if (names.length && ctx.recordSelection!.mode !== 'intervals') {
      const note = document.createElement('div');
      note.textContent = 'Computing generated quantities…';
      chartHostRef.appendChild(note);
      try {
        const fields = await Promise.all(names.map(async name => [name, await column(name)]));
        if (!isCurrent() || note.parentNode !== chartHostRef) return;
        note.remove();
        // Keep selected results in view above long lists of fitted parameters.
        const selected = Object.fromEntries(fields);
        dm = { ...measure, fields: ctx.recordSelection!.mode === 'table'
          ? { ...selected, ...measure.fields } : { ...measure.fields, ...selected } };
      } catch (error: any) {
        note.textContent = 'Could not compute generated quantities. ' + (error?.message ?? error);
        return;
      }
    }
    if (ctx.recordSelection!.mode === 'ppc') {
      if (ppc) {
        renderRecordPpc(ctx, chartHostRef, ppc);
      } else if (ppcError !== null) {
        const note = document.createElement('div');
        note.id = 'plot-empty';
        note.textContent = 'Posterior predictive failed: ' + ppcError;
        chartHostRef.appendChild(note);
      } else {
        // Show correlations until the predictive check finishes.
        if (!ppcBuilt) ensurePpc();
        renderCornerGrid(ctx, chartHostRef, dm, bindingName, scalarAxesWithOverride(dm));
      }
    } else if (ctx.recordSelection!.mode === 'intervals') {
      const names = ctx.recordSelection!.intervalQuantities!.slice();
      const slot = document.createElement('div');
      slot.className = 'vector-summary-chart';
      slot.style.width = slot.style.height = '100%';
      slot.textContent = 'Computing curves…';
      chartHostRef.appendChild(slot);
      Promise.allSettled(names.map(name => {
        if (!intervalCache.has(name)) intervalCache.set(name, curves.get(name)!());
        return intervalCache.get(name)!;
      })).then(results => {
        if (!isCurrent() || slot.parentNode !== chartHostRef) return;
        const available: IntervalCurve[] = [], errors: string[] = [];
        results.forEach((result, i) => {
          if (result.status === 'fulfilled') available.push(result.value);
          else errors.push(names[i] + ': ' + (result.reason?.message ?? result.reason));
        });
        if (errors.length) {
          const note = document.createElement('div');
          note.setAttribute('role', 'status');
          note.textContent = 'Could not plot ' + errors.join('. ');
          if (!available.length) {
            slot.replaceChildren(note);
            return;
          }
          chartHostRef!.style.display = 'flex';
          chartHostRef!.style.flexDirection = 'column';
          slot.style.flex = '1';
          slot.style.minHeight = '0';
          chartHostRef!.prepend(note);
        }
        renderVectorIntervals(ctx, slot, available, ctx.recordSelection!.vectorDisplay!);
      });
    } else if (ctx.recordSelection!.mode === 'joint2d') {
      renderJointField(ctx, chartHostRef, dm, rerenderChart);
    } else if (ctx.recordSelection!.mode === 'table') {
      renderRecordTable(chartHostRef, dm, bindingName, ctx.recordSelection!.tableDisplay ??= defaultTableDisplay());
    } else if (ctx.recordSelection!.mode === 'marginals') {
      // Marginals mode: filter axes by selected groups (group =
      // axis label's prefix before any "[k]"). Default is all
      // groups → full axis list; users uncheck to narrow.
      // Re-enumerate axes from the DERIVED measure each draw (not the
      // outer `axes`): the gen-quantity toggle uses the chart-only
      // rerender, which does NOT recompute the outer `axes`, so a
      // freshly-toggled quantity is only visible by re-listing `dm` here.
      const dmAxes = scalarAxesWithOverride(dm);
      const selSet: Record<string, boolean> = {};
      (ctx.recordSelection!.marginalGroups || allGroups).forEach(function(g: any) {
        selSet[g] = true;
      });
      const picked = dmAxes.filter(function(a: any) { return selSet[axisGroupKey(a.label)]; });
      renderDensityStrips(ctx, chartHostRef, dm, bindingName, picked);
    } else {
      renderCornerGrid(ctx, chartHostRef, dm, bindingName, scalarAxesWithOverride(dm));
    }
  }
  function rerenderAll() {
    // extraToolbarControls is a builder thunk (or null) — resolve
    // to a fresh Element/Fragment each rebuild. A static Element
    // captured once gets emptied on the first appendChild (for
    // DocumentFragments) or destroyed by renderPlotFrame's
    // innerHTML='' before the next rebuild can re-use it.
    const extra = typeof extraToolbarControls === 'function'
      ? extraToolbarControls()
      : extraToolbarControls;
    const toolbar = renderRecordToolbar(ctx,
      axes, allGroups, rerenderAll, rerenderChart, extra,
      !!posterior, genCandidates, !!ppc || ppcError !== null, Array.from(curves.keys()));
    modeSelect = toolbar.modeSelect;
    renderPlotFrame(ctx, {
      measure: measure,
      toolbarControls: toolbar.controls,
      compactToolbar: ctx.recordSelection!.mode === 'intervals',
      chartCallback: function(chartHost: any) {
        chartHostRef = chartHost;
        rerenderChart();
      },
    });
  }

  rerenderAll();
  // Eagerly kick off the PPC build for bayesupdate posteriors so the
  // "Posterior predictive" dropdown option appears automatically once
  // it completes — the user does not need to switch to 'ppc' mode first.
  if (isBayesupdate) ensurePpc();
}

function appendPredictiveOption(select: HTMLSelectElement) {
  const opt = document.createElement('option');
  opt.value = 'ppc';
  opt.textContent = 'Posterior predictive';
  opt.title = 'Replicated observations forward-sampled at each posterior draw, overlaid on the observed data';
  select.appendChild(opt);
}

/**
 * Build the inner controls of the corner-plot toolbar: view-mode
 * toggle on the left, axis (or group) selector to its right, and
 * the kernel-sample preset dropdown (when supplied) further right.
 *
 * Returns the controls fragment and the mode select, which gains an
 * option when the background predictive check finishes. The frame owns the
 * outer toolbar styling and pins the N+ESS readout to the right
 * — this builder no longer touches sample-stats.
 *
 * Rebuilt on every full rerender (cheap; <100 elements) so the
 * mode buttons reflect active state and the selector visibility
 * tracks the mode.
 */
export function renderRecordToolbar(ctx: Ctx, axes: any[], groups: string[], onModeChange: () => void, onSelectionChange: () => void, extraToolbarControls: any, isBayesupdatePosterior: boolean, genCandidates?: Array<{ name: string }>, ppcAvailable?: boolean, vectors: string[] = []) {
  const bar = document.createDocumentFragment();

  // ---- Mode dropdown ----
  // Single <select> replaces the former Correlations/Marginals/Table button
  // group to reclaim toolbar width. Option list is data-driven so Spec 2's
  // "Posterior predictive" (bayesupdate-only) can be appended later.
  const MODE_OPTIONS: Array<{ key: string; label: string; title: string }> = [
    { key: 'correlations', label: 'Correlations', title: 'Pairwise corner plot: marginals on the diagonal, joint scatters below' },
    { key: 'marginals',    label: 'Marginals',    title: 'One column per axis with vertical density shading; plots every axis' },
    { key: 'table',        label: 'Table',        title: 'Per-variate summary statistics, quantiles, diagnostics, and histograms' },
  ];
  // Needs two axes to have a plane to bin over. A third selected axis takes
  // over the colour (its per-bin weighted mean) — see renderJointField.
  if (axes.length >= 2) {
    MODE_OPTIONS.push({ key: 'joint2d', label: 'Joint 2D', title: 'Binned joint density of the first two selected variates as a colour surface, with 68% / 95% credible contours; a third selected variate takes over the colour as its per-bin weighted mean' });
  }
  if (vectors.length) {
    MODE_OPTIONS.push({ key: 'intervals', label: 'Intervals by index', title: 'Pointwise summaries and fixed curves' });
  }
  const modeSel = document.createElement('select');
  modeSel.style.cursor = 'pointer';
  modeSel.style.fontSize = '1em';
  modeSel.style.padding = '0.2em 0.4em';
  modeSel.style.background = 'var(--vscode-dropdown-background, #3c3c3c)';
  modeSel.style.color = 'var(--vscode-dropdown-foreground, #ccc)';
  modeSel.style.border = '1px solid var(--vscode-dropdown-border, #555)';
  modeSel.style.borderRadius = '3px';
  for (const o of MODE_OPTIONS) {
    const opt = document.createElement('option');
    opt.value = o.key; opt.textContent = o.label; opt.title = o.title;
    modeSel.appendChild(opt);
  }
  if (ppcAvailable) appendPredictiveOption(modeSel);
  modeSel.value = ctx.recordSelection!.mode;
  modeSel.title = 'View mode for this record measure';
  modeSel.addEventListener('change', function () {
    const modeKey = modeSel.value;
    if (ctx.recordSelection!.mode === modeKey) return;
    ctx.recordSelection!.mode = modeKey as any;
    onModeChange();
  });
  bar.appendChild(modeSel);
  if (ctx.recordSelection!.mode === 'intervals') {
    bar.appendChild(curveControls(vectors, ctx.recordSelection!.intervalQuantities!, onSelectionChange));
    bar.appendChild(vectorControls(ctx.recordSelection!.vectorDisplay ??= { ...defaultVectorDisplay }, onSelectionChange));
  } else if (ctx.recordSelection!.mode === 'table') {
    bar.appendChild(tableControls(ctx.recordSelection!.tableDisplay ??= defaultTableDisplay(), onSelectionChange));
  }

  // Unified sampler / draw control. On a bayesupdate posterior the sampler
  // selector is live; on any other sampled record measure it is blanked and
  // disabled, with the cog exposing the forward draw count + seed.
  if (ctx.onInferenceChange) {
    const sep0 = document.createElement('div');
    sep0.style.width = '1px';
    sep0.style.alignSelf = 'stretch';
    sep0.style.background = 'rgba(255,255,255,0.1)';
    bar.appendChild(sep0);
    bar.appendChild(buildInferenceControl(ctx, ctx.onInferenceChange, isBayesupdatePosterior));
  }

  // Axis-level selector in correlations mode (per-leaf
  // checkboxes); group-level
  // selector in marginals mode (one entry per name-prefix —
  // obs[1]…obs[10] collapse into a single "obs" toggle).
  // Joint 2D reads the same per-axis selection, positionally: the first three
  // checked axes are x, y and colour.
  if (ctx.recordSelection!.mode === 'correlations' || ctx.recordSelection!.mode === 'joint2d') {
    const sep = document.createElement('div');
    sep.style.width = '1px';
    sep.style.alignSelf = 'stretch';
    sep.style.background = 'rgba(255,255,255,0.1)';
    bar.appendChild(sep);
    // Axis-checkbox toggles only need to redraw the chart (the
    // toolbar's button styling is unaffected) — pass the
    // chart-only callback so the dropdown doesn't get rebuilt
    // out from under its open popup.
    bar.appendChild(renderAxisDropdown(ctx, axes, onSelectionChange));
  } else if (ctx.recordSelection!.mode === 'marginals' && groups && groups.length > 1) {
    const sep2 = document.createElement('div');
    sep2.style.width = '1px';
    sep2.style.alignSelf = 'stretch';
    sep2.style.background = 'rgba(255,255,255,0.1)';
    bar.appendChild(sep2);
    bar.appendChild(renderGroupDropdown(ctx, groups, onSelectionChange));
  }

  // Generated-quantities toggle group — only for bayesupdate posteriors
  // when there is at least one qualifying deterministic binding. Toggles
  // default off; toggling on appends derived fields (sharing posterior
  // logWeights) before chart rendering so they appear as extra variates.
  if (ctx.recordSelection!.mode !== 'intervals' && genCandidates && genCandidates.length > 0) {
    const sep3 = document.createElement('div');
    sep3.style.width = '1px';
    sep3.style.alignSelf = 'stretch';
    sep3.style.background = 'rgba(255,255,255,0.1)';
    bar.appendChild(sep3);
    // Chart-only rerender (onSelectionChange), same as the Variates /
    // group dropdowns — keeps THIS popup open across clicks.
    bar.appendChild(renderGenQuantitiesDropdown(ctx, genCandidates, onSelectionChange));
  }

  // Caller-supplied controls (currently: the kernel-sample
  // preset dropdown) sit after the axis selector so the
  // toolbar reads left-to-right as
  //   [plot style] [axes] [generated] [preset] [...N + ESS pinned right by frame]
  if (extraToolbarControls) bar.appendChild(extraToolbarControls);
  return { controls: bar, modeSelect: modeSel };
}

export function renderSampleStats(ctx: Ctx, measure: any) {
  const wrap = document.createElement('span');
  wrap.style.display = 'inline-flex';
  wrap.style.alignItems = 'center';
  wrap.style.gap = '0.4em';
  wrap.style.opacity = '0.85';
  wrap.style.fontFamily = 'var(--vscode-editor-font-family, monospace)';
  wrap.style.fontSize = '0.92em';

  // Totalmass badge — shows when the measure is non-normalized
  // (weighted, superpose, bayesupdate's posterior carrying the
  // marginal likelihood Z, etc.). Normalized measures (every leaf
  // distribution, normalize(...), lawof(...)) show no badge so the
  // readout stays uncluttered.
  if (measure && typeof measure.logTotalmass === 'number') {
    const massText = formatLogTotalmass(measure.logTotalmass);
    if (massText != null) {
      const massSpan = document.createElement('span');
      massSpan.textContent = 'total mass: ' + massText;
      massSpan.title = 'log total mass: ' + measure.logTotalmass.toFixed(4)
        + '\nThe measure is unnormalized — its total mass differs from 1. '
        + 'Wrap in normalize(...) to rescale.';
      massSpan.style.opacity = '0.9';
      wrap.appendChild(massSpan);
      // Visual separator between badges. A middle dot collides
      // with the math context here — `exp(-20.564) · 10⁵` reads as
      // a product. A pipe stays neutral and is the conventional
      // "and now a different stat" separator in technical UIs.
      // We also bump the surrounding gap so the boundary is
      // visually distinct without needing a heavy glyph.
      const sep = document.createElement('span');
      sep.textContent = '│';   // U+2502 BOX DRAWINGS LIGHT VERTICAL
      sep.style.opacity = '0.35';
      sep.style.margin = '0 0.25em';
      wrap.appendChild(sep);
    }
  }

  // Defensive try/catch: a thrown error here would propagate up
  // through renderPlotFrame → renderRecordMarginals' rerenderAll,
  // poisoning the entire plot render. Diagnostic-readout failure
  // is non-fatal — fall back to a count-only display so the chart
  // still draws. console.error surfaces real bugs in the quality
  // classifier without breaking user-facing rendering.
  // One dataset (an iid over a record law): its rows, and for rows drawn by
  // importance resampling the pool's effective sample size.
  if (measure && measure.dataset) {
    const ds = measure.dataset;
    const rowsSpan = document.createElement('span');
    rowsSpan.className = 'dataset-rows';
    rowsSpan.textContent = formatSampleCount(ds.rows) + ' rows (one dataset)';
    rowsSpan.title = 'One draw of an iid over a record law: a table of ' + ds.rows + ' rows.';
    wrap.appendChild(rowsSpan);
    if (ds.sir) {
      const essSpan = document.createElement('span');
      essSpan.className = 'dataset-ess';
      essSpan.textContent = 'pool ESS ' + formatSampleCount(Math.round(ds.sir.ess));
      essSpan.title = 'The rows were resampled from ' + ds.sir.poolRows + ' importance-weighted draws '
        + '(K = ' + ds.sir.K + '), whose effective sample size is ' + ds.sir.ess.toFixed(1) + '.';
      wrap.appendChild(essSpan);
    }
    return wrap;
  }
  try {
    const dof = FlatPPLEngine.empirical.estimateDof(measure);
    const q = FlatPPLEngine.empirical.importanceSamplingQuality(measure, dof);

    // Sampler backends (mh/emcee/amis/smc/ess) RESAMPLE their output to
    // SAMPLE_COUNT atoms for plotting, so q.N is an unconditional ~10^5 that
    // misrepresents the run. Their record carries diagnostics.nSamples = the TRUE
    // draw count — show that, labelled "draws", with the resample noted in the
    // title. Plain measures keep the atom-count "draws".
    const nLabel = document.createElement('span');
    const dg: any = measure && measure.diagnostics;
    const trueN = (dg && Number.isFinite(dg.nSamples) && dg.nSamples > 0) ? dg.nSamples : null;
    if (trueN != null) {
      nLabel.textContent = formatSampleCount(trueN) + ' draws';
      nLabel.title = dg.importanceEss != null ? trueN + ' resampled draws from a Gaussian importance proposal.'
        : dg.linearFit || dg.linearDraws ? trueN + ' draws from a hybrid of geoVI and MGVI.'
        : dg.method === 'geovi' ? trueN + ' draws from the nonlinear geoVI approximation.'
        : dg.method === 'laplace' ? trueN + ' draws from the Laplace approximation in free coordinates.'
        : dg.method === 'inla' || dg.method === 'nested-laplace' ? trueN + ' joint draws from the conditional Gaussian mixture.'
        : dg.method === 'pathfinder' ? trueN + ' draws from Pathfinder.'
        : dg.method === 'mgvi' ? trueN + ' draws from the MGVI Gaussian in '
          + (dg.solver === 'lbfgs' ? 'free coordinates.' : 'prior coordinates.')
        : dg.method === 'svgd' ? trueN + ' particles from two independent clouds.'
        : GRADIENT_BACKENDS.includes(dg.method) ? trueN + ' retained draws; warmup is excluded.'
          : trueN + ' sampler draws (resampled to ' + formatCount(q.N) + ' atoms for plotting)';
    } else {
      nLabel.textContent = formatSampleCount(q.N) + ' draws';
      nLabel.title = 'Total draw count in the empirical measure'
                   + (q.N >= 100 && Math.log10(q.N) === Math.floor(Math.log10(q.N))
                      ? ' (' + formatCount(q.N) + ')'
                      : '');
    }
    wrap.appendChild(nLabel);

    // Effectively-uniform measures (no logWeights, or logWeights
    // all-equal-within-epsilon) carry no IS-quality information:
    // every atom has equal weight by construction, so PSIS k̂
    // doesn't apply and the ESS readout would just say "100%".
    // The engine signals this via kHat NaN — we skip the
    // diagnostic span and show the bare count. The diagnostic
    // only appears when it actually carries information
    // (importance-reweighted measures: bayesupdate / weighted /
    // logweighted / posterior outputs).
    //
    // MCMC posterior (backend mh / emcee): equal-weight draws (so kHat is NaN,
    // the IS readout below is skipped) carrying a `diagnostics` object instead.
    // Surface acceptance + the worst-across-parameters split-R̂ / bulk-ESS,
    // colour-coded with the same is-quality classes as the IS readout.
    if (measure && measure.diagnostics) {
      const d = measure.diagnostics;

      const correction = d.importanceEss == null ? '' : ' · importance ESS ' + d.importanceEss.toFixed(1)
        + ' · largest weight ' + (100 * d.maxWeight).toPrecision(3) + '%';
      if (d.method === 'mgvi' || d.method === 'geovi') {
        const geometric = d.method === 'geovi';
        const status = d.stopReason === 'stable' ? 'shift below tolerance'
          : d.stopReason === 'stalled' ? 'search stalled' : 'update limit';
        const fit = document.createElement('span');
        const method = d.solver === 'lbfgs' ? 'L-BFGS (approximate)'
          : d.solver === 'cg' ? 'CG residual ' + d.maxCgResidual.toPrecision(2) : 'Cholesky';
        const label = d.linearFit || d.linearDraws ? 'geoVI hybrid' : geometric ? 'geoVI' : 'MGVI';
        const linear = d.linearFit == null ? '' : ' · MGVI steps ' + d.linearFit + '/' + d.fitInversions + ' in fit'
          + (d.importanceEss == null ? ', ' + d.linearDraws + '/' + trueN + ' in draws' : '');
        fit.textContent = label + (d.localGeometry ? ' (local metric)' : '')
          + ' · ' + method + ' · ' + d.iterations + ' updates · ' + status + ' · shift ' + d.meanShift.toPrecision(3)
          + (d.stalledSearches ? ' · stalled searches ' + d.stalledSearches : '')
          + (d.maxResidual != null ? ' · inverse residual ' + d.maxResidual.toPrecision(2) : '') + linear + correction;
        fit.title = 'Shift measures the last proposed RMS change in posterior standard deviations. '
          + d.gradientEvaluations + ' gradient evaluations.'
          + (d.localGeometry ? ' Some terms use the observed data or weights fixed at each expansion point.' : '')
          + (linear ? ' MGVI steps count failed inverses replaced by the linear step for the same noise. The residual covers successful inverses.' : '')
          + (d.importanceEss != null ? ' Resampled from the Gaussian at the fitted center. ESS measures the weights before resampling.' : '');
        wrap.style.flexWrap = 'wrap';
        wrap.appendChild(fit);
        return wrap;
      }

      if (d.method === 'inla' || d.method === 'nested-laplace') {
        const label = document.createElement('span');
        const method = d.method === 'inla' ? 'INLA' : 'Nested Laplace · axis ' + d.laplaceAxis;
        label.textContent = method + (d.fixedFisher ? ' · fixed Poisson Fisher' : '')
          + ' · ' + d.knots + ' grid points · ' + d.fieldSize + ' Gaussian coordinates';
        label.title = 'Each draw samples the integrated coordinates and then the remaining coordinates from their joint Gaussian approximation.';
        wrap.appendChild(label);
        return wrap;
      }
      if (d.method === 'laplace') {
        const label = document.createElement('span');
        label.textContent = 'Laplace · ' + d.iterations + ' iterations · ' + d.evaluations + ' mode evaluations';
        label.title = 'Local Gaussian from the observed curvature in free coordinates, mapped to model coordinates.';
        wrap.appendChild(label);
        return wrap;
      }
      if (d.method === 'pathfinder') {
        const approximation = document.createElement('span');
        approximation.textContent = 'Pathfinder: ELBO estimate '
          + (Number.isFinite(d.elbo) ? d.elbo.toFixed(2) : '—') + ', '
          + (Number.isFinite(d.iterations) ? d.iterations : '—') + ' iterations' + correction;
        approximation.title = d.importanceEss == null ? 'Draws from the fitted Gaussian, shown in model coordinates.'
          : 'Resampled from the fitted Gaussian. ESS measures the weights before resampling.';
        wrap.style.flexWrap = 'wrap';
        wrap.appendChild(approximation);
        return wrap;
      }

      if (d.method === 'nuts' || d.method === 'mala' || d.method === 'mclmc' || d.method === 'balls') {
        wrap.style.flexWrap = 'wrap';
        wrap.appendChild(renderGradientDiagnostics(d));
        return wrap;
      }

      if (d.method === 'svgd') {
        wrap.style.flexWrap = 'wrap';
        wrap.appendChild(renderSvgdDiagnostics(d));
        return wrap;
      }

      // Elliptical slice: equal-weight MCMC draws, but no accept rate (it's
      // near-rejection-free) — report split-R̂ + bulk ESS (disambiguated from the
      // sampler's "ESS" name), mean shrink steps, and the reference mode.
      if (d.method === 'ess-slice') {
        const pp = d.perParam || {};
        let maxRhat = 0, minEss = Infinity;
        for (const k of Object.keys(pp)) { if (Number.isFinite(pp[k].rHat)) maxRhat = Math.max(maxRhat, pp[k].rHat); if (Number.isFinite(pp[k].essBulk)) minEss = Math.min(minEss, pp[k].essBulk); }
        const label = (maxRhat <= 1.01 && minEss >= 400) ? 'good' : (maxRhat <= 1.05 && minEss >= 100) ? 'ok' : (maxRhat <= 1.10) ? 'bad' : 'unusable';
        const es = document.createElement('span');
        es.className = 'is-quality is-' + label;
        es.textContent = 'ESS-slice: logZ n/a, R̂ ' + (maxRhat > 0 ? maxRhat.toFixed(3) : '—') + ', ESS(eff) ' + (Number.isFinite(minEss) ? formatSampleCount(Math.round(minEss)) : '—') + ', ~' + (Number.isFinite(d.meanShrinks) ? d.meanShrinks.toFixed(1) : '—') + ' shrinks, ' + (d.mode || '');
        es.title = 'Elliptical slice sampling (gradient- and tuning-free):'
          + '\nlog marginal likelihood (evidence): not available — MCMC samples the '
          + 'unnormalized posterior. Use IS / AMIS / SMC for evidence.'
          + '\nmax split-R̂ ' + (maxRhat > 0 ? maxRhat.toFixed(3) : '—') + ' (want < 1.01)'
          + '\nmin bulk effective sample size ' + (Number.isFinite(minEss) ? Math.round(minEss) : '—')
          + '\nmean shrink steps/iteration ' + (Number.isFinite(d.meanShrinks) ? d.meanShrinks.toFixed(2) : '—')
          + '\nGaussian reference: ' + (d.mode === 'exact' ? 'exact (Normal prior)' : 'fitted to the population');
        wrap.appendChild(es);
        return wrap;
      }

      // SMC: equal-weight particles (no IS weights / R̂). Headline the log
      // marginal likelihood (evidence) plus ladder length and move acceptance.
      if (d.method === 'smc') {
        const acc = Number.isFinite(d.acceptRate) ? (d.acceptRate * 100).toFixed(0) + '%' : '—';
        const label = (d.acceptRate >= 0.15 && d.acceptRate <= 0.6) ? 'good' : (d.acceptRate >= 0.08) ? 'ok' : 'bad';
        const sm = document.createElement('span');
        sm.className = 'is-quality is-' + label;
        sm.textContent = 'SMC: logZ ' + (Number.isFinite(d.logZ) ? d.logZ.toFixed(2) : '—') + ', ' + (d.rungs != null ? d.rungs : '—') + ' rungs, accept ' + acc;
        sm.title = 'Sequential Monte Carlo (adaptive-tempered, waste-free):'
          + '\nlog marginal likelihood (evidence) ' + (Number.isFinite(d.logZ) ? d.logZ.toFixed(3) : '—')
          + '\ntemperature rungs ' + (d.rungs != null ? d.rungs : '—')
          + '\nmove acceptance ' + acc + ' (healthy ~0.2–0.4)';
        wrap.appendChild(sm);
        return wrap;
      }

      // AMIS (adaptive importance sampling) is not MCMC — report the combined
      // effective-sample-size fraction (its IS quality) and the auto-detected
      // mixture-freeze iteration K, not acceptance / R̂.
      if (d.method === 'amis') {
        const frac = Number.isFinite(d.essFrac) ? d.essFrac : 0;
        const label = frac >= 0.5 ? 'good' : frac >= 0.1 ? 'ok' : frac >= 0.01 ? 'bad' : 'unusable';
        const pct = frac >= 0.1 ? (frac * 100).toFixed(0) : (frac * 100).toFixed(1);
        const am = document.createElement('span');
        am.className = 'is-quality is-' + label;
        am.textContent = 'AMIS: logZ ' + (Number.isFinite(d.logZ) ? d.logZ.toFixed(2) : '—') + ', ESS ' + pct + '%, K ' + (d.K != null ? d.K : '—');
        am.title = 'Adaptive multiple importance sampling (EAMIS):'
          + '\nlog marginal likelihood (evidence) ' + (Number.isFinite(d.logZ) ? d.logZ.toFixed(3) : '—')
          + '\neffective sample size ' + (Number.isFinite(d.ess) ? formatSampleCount(Math.round(d.ess)) : '—')
          + ' of ' + (d.nSamples != null ? formatSampleCount(d.nSamples) : '—') + ' (' + pct + '%)'
          + '\nlow ESS ⇒ the single-Gaussian proposal fits the posterior poorly; try emcee'
          + '\nK = iteration where the proposal adaptation froze (auto-detected)';
        wrap.appendChild(am);
        return wrap;
      }

      const pp = d.perParam || {};
      let maxRhat = 0, minEss = Infinity;
      for (const k of Object.keys(pp)) {
        if (Number.isFinite(pp[k].rHat)) maxRhat = Math.max(maxRhat, pp[k].rHat);
        if (Number.isFinite(pp[k].essBulk)) minEss = Math.min(minEss, pp[k].essBulk);
      }
      const label = (maxRhat <= 1.01 && minEss >= 400) ? 'good'
                  : (maxRhat <= 1.05 && minEss >= 100) ? 'ok'
                  : (maxRhat <= 1.10)                  ? 'bad'
                  :                                      'unusable';
      const acc = Number.isFinite(d.acceptRate) ? (d.acceptRate * 100).toFixed(0) + '%' : '—';
      const rh  = maxRhat > 0 ? maxRhat.toFixed(3) : '—';
      const es  = Number.isFinite(minEss) ? formatSampleCount(Math.round(minEss)) : '—';
      const mc = document.createElement('span');
      mc.className = 'is-quality is-' + label;
      mc.textContent = 'logZ n/a, accept ' + acc + ', R̂ ' + rh + ', ESS ' + es;
      mc.title = 'MCMC diagnostics (worst across parameters):'
        + '\nlog marginal likelihood (evidence): not available — MCMC samples the '
        + 'unnormalized posterior, so Z is not a byproduct. Use IS / AMIS / SMC for evidence.'
        + '\nacceptance rate ' + acc
        + '\nmax split-R̂ ' + rh + ' (want < 1.01)'
        + '\nmin bulk ESS ' + es;
      wrap.appendChild(mc);
      return wrap;
    }

    if (!Number.isFinite(q.kHat)) return wrap;

    const diag = document.createElement('span');
    diag.className = 'is-quality is-' + q.label;
    const ratioPct = (q.ratio * 100);
    const ratioStr = ratioPct >= 10 ? ratioPct.toFixed(0)
                                  : ratioPct.toFixed(1);
    diag.textContent = '(' + q.label + ': ESS ' + ratioStr + '%, PSIS k̂ ' + q.kHat.toFixed(2) + ')';
    diag.title = qualityTooltip(q);
    wrap.appendChild(diag);
  } catch (err) {
    try { console.error('IS-quality classifier failed:', err); } catch (_) {}
    wrap.textContent = '— draws';
  }
  return wrap;
}

/** Gradient MCMC diagnostics use retained logical chains, not the resampled
 * plotting atoms. Keep every chain's adaptation result visible on expansion. */
function renderGradientDiagnostics(d: any): HTMLElement {
  const chains = d.chainStats || [];
  let rhat = NaN, ess = NaN;
  for (const p of Object.values(d.perParam || {}) as any[]) {
    if (typeof p.rHat === 'number' && !Number.isNaN(p.rHat)) rhat = Number.isNaN(rhat) ? p.rHat : Math.max(rhat, p.rHat);
    if (Number.isFinite(p.essBulk)) ess = Number.isFinite(ess) ? Math.min(ess, p.essBulk) : p.essBulk;
  }
  const divergences = chains.reduce((n: number, chain: any) => n + (chain.divergences || 0), 0);
  const depthHits = chains.reduce((n: number, chain: any) => n + (chain.depthLimitHits || 0), 0);
  const known = Number.isFinite(rhat) && Number.isFinite(ess);
  const nonFinite = d.nonFiniteSteps || 0;
  let quality = rhat === Infinity ? 'unusable' : divergences || depthHits || nonFinite ? 'bad' : !known ? 'unknown'
    : rhat <= 1.01 && ess >= 400 ? 'good' : rhat <= 1.05 && ess >= 100 ? 'ok'
      : rhat <= 1.10 ? 'bad' : 'unusable';
  // An energy error well above its target means the step-size bias is larger than requested.
  if (quality === 'good' && d.method === 'mclmc' && !(d.energyErrorVariance <= 1.5 * d.energyErrorTarget)) quality = 'ok';
  const pct = (x: number) => Number.isFinite(x) ? (100 * x).toFixed(0) + '%' : '—';
  const numeric = (x: number) => Number.isFinite(x) ? x.toPrecision(3) : '—';
  const details = document.createElement('details');
  details.style.maxWidth = '100%';
  const summary = document.createElement('summary');
  summary.className = 'is-quality is-' + quality;
  summary.style.cursor = 'pointer';
  const mclmc = d.method === 'mclmc';
  const balls = d.method === 'balls';
  const energy = mclmc ? ', energy error mean ' + numeric(d.energyErrorVariance) + ', tuned ' + numeric(d.energyErrorTuned)
    + ' (target ' + numeric(d.energyErrorTarget) + ')'
    + ', non-finite steps ' + nonFinite : '';
  const heading = balls ? 'BaLLS: moved ' + pct(d.moveRate) + ','
    : d.method.toUpperCase() + (mclmc ? ' (approximate):' : ': accept ' + pct(d.acceptRate) + ',');
  summary.textContent = heading
    + ' R̂ ' + (rhat === Infinity ? '∞' : Number.isFinite(rhat) ? rhat.toFixed(3) : '—')
    + ', bulk ESS ' + (Number.isFinite(ess) ? formatSampleCount(Math.round(ess)) : '—')
    + (d.method === 'nuts' ? ', divergences ' + divergences + ', depth-limit hits ' + depthHits : '') + energy;
  summary.title = balls
    ? 'Moved is the fraction of retained steps that changed position. Candidate ESS measures the weights of the new points and the current point within one step. Bulk ESS measures the retained chain.'
    : mclmc
    ? 'MCLMC has no accept step, so the draws carry a step-size bias. The energy error variance per dimension, '
      + 'measured over the retained draws, controls that bias; lower the target for less bias. '
      + 'Mean: the plain mean over the retained draws. Tuned: the outlier-weighted average that the step-size tuning '
      + 'drives to the target. A mean well above the target means heavy-tailed energy errors, and the rating drops to ok. '
      + 'A non-finite step stays in place with a fresh direction, and any such step marks the run bad. '
      + 'Expand for the step size, decoherence length and energy error per chain.'
    : 'Diagnostics across the original retained chains, before resampling for plots. '
      + 'Expand for final step size, acceptance, warmup and retained draw counts per chain.';
  details.appendChild(summary);
  const table = document.createElement('table');
  table.style.font = 'inherit';
  table.style.textAlign = 'right';
  const header = document.createElement('tr');
  const columns = balls ? ['chain', 'moved', 'RMS radius', 'candidate ESS', 'warmup', 'retained draws']
    : mclmc ? ['chain', 'step size', 'decoherence length', 'warmup', 'retained draws', 'energy error mean', 'energy error tuned', 'non-finite steps']
    : ['chain', 'acceptance', 'step size', 'warmup', 'retained draws'];
  if (d.method === 'nuts') columns.push('divergences', 'depth-limit hits', 'energy range', 'max depth',
    chains[0]?.integrator && chains[0].integrator !== 'leapfrog' ? 'steps / draw' : 'leapfrogs / draw');
  for (const column of columns) {
    const cell = document.createElement('th');
    cell.setAttribute('scope', 'col');
    cell.style.padding = '0.2em 0.4em';
    cell.textContent = column;
    header.appendChild(cell);
  }
  table.appendChild(header);
  for (let i = 0; i < chains.length; i++) {
    const chain = chains[i];
    const values = balls ? [String(chain.chainId + 1), pct(chain.moveRate), numeric(chain.radius),
      numeric(chain.candidateEss) + ' / ' + (chain.candidates + 1), String(chain.warmup), String(chain.draws)]
      : mclmc ? [String(chain.chainId + 1), numeric(chain.stepSize), numeric(chain.momentumDecay),
      String(chain.warmup), String(chain.draws), numeric(chain.energyErrorVariance), numeric(chain.energyErrorTuned),
      String(chain.nonFiniteSteps ?? 0)]
      : [String(chain.chainId + 1), pct(chain.acceptRate), numeric(chain.stepSize),
        String(chain.warmup), String(chain.draws)];
    if (d.method === 'nuts') {
      const stats = d.samplingStats?.[i] || [];
      let energyMin = Infinity, energyMax = -Infinity, depthMax = -Infinity, leapSum = 0, leapCount = 0;
      for (const stat of stats) {
        if (Number.isFinite(stat.energy)) {
          energyMin = Math.min(energyMin, stat.energy);
          energyMax = Math.max(energyMax, stat.energy);
        }
        if (Number.isFinite(stat.treeDepth)) depthMax = Math.max(depthMax, stat.treeDepth);
        if (Number.isFinite(stat.leapfrogCount)) { leapSum += stat.leapfrogCount; leapCount++; }
      }
      values.push(String(chain.divergences), String(chain.depthLimitHits),
        Number.isFinite(energyMin) ? numeric(energyMin) + '…' + numeric(energyMax) : '—',
        Number.isFinite(depthMax) ? String(depthMax) : '—',
        leapCount ? numeric(leapSum / leapCount) : '—');
    }
    const row = document.createElement('tr');
    for (const value of values) {
      const cell = document.createElement('td');
      cell.style.padding = '0.2em 0.4em';
      cell.textContent = value;
      row.appendChild(cell);
    }
    table.appendChild(row);
  }
  // A wide diagnostic table scrolls within the toolbar instead of shrinking
  // the chart or clipping the per-chain adaptation results on small screens.
  const scroller = document.createElement('div');
  scroller.style.overflowX = 'auto';
  scroller.appendChild(table);
  details.appendChild(scroller);
  return details;
}

/** SVGD has no chains. Two independent clouds stand in for R̂: their gap
 * is scored against the spread two iid samples of that size would show. */
function renderSvgdDiagnostics(d: any): HTMLElement {
  const clouds = d.cloudStats || [];
  const numeric = (x: number) => Number.isFinite(x) ? x.toPrecision(3) : '—';
  // Per cloud, the iid standard error of a mean gap is sqrt(2/n) pooled sd, and of a log sd ratio sqrt(1/n).
  const n = clouds[0]?.particles;
  let gap = NaN, ratio = NaN;
  for (const p of Object.values(d.perParam || {}) as any[]) {
    if (Number.isFinite(p.cloudShift)) gap = Number.isFinite(gap) ? Math.max(gap, p.cloudShift) : p.cloudShift;
    if (Number.isFinite(p.cloudSdRatio)) ratio = Number.isFinite(ratio) ? Math.max(ratio, p.cloudSdRatio) : p.cloudSdRatio;
  }
  const z = Math.max(gap / Math.sqrt(2 / n), Math.log(ratio) / Math.sqrt(1 / n));
  const nonFinite = d.nonFiniteMoves || 0;
  const quality = nonFinite ? 'bad' : !Number.isFinite(z) ? 'unknown' : z <= 3 ? 'good' : z <= 5 ? 'ok' : 'bad';
  const details = document.createElement('details');
  details.style.maxWidth = '100%';
  const summary = document.createElement('summary');
  summary.className = 'is-quality is-' + quality;
  summary.style.cursor = 'pointer';
  summary.textContent = 'SVGD (approximate): KSD ' + numeric(d.kernelSteinDiscrepancy) + ', last move ' + numeric(d.meanMove)
    + ', cloud gap ' + numeric(gap) + ' sd, sd ratio ' + numeric(ratio) + ', non-finite moves ' + nonFinite;
  summary.title = 'Kernel Stein discrepancy of the final particles in whitened coordinates (lower is closer to the target), '
    + 'and the mean particle move over the last tenth of the iterations. '
    + 'Cloud gap: the largest mean difference between the two independent clouds, in pooled standard deviations. '
    + 'Sd ratio: the largest ratio of their standard deviations. Both clouds share the method\'s bias, so agreement does not prove accuracy. '
    + 'Each cloud starts from several Pathfinder paths. SVGD does not move mass between modes, so mode shares follow the start. '
    + 'A move to a non-finite log density is undone and counted, and any such move marks the run bad.';
  details.appendChild(summary);
  const table = document.createElement('table');
  table.style.font = 'inherit';
  table.style.textAlign = 'right';
  const columns = ['cloud', 'particles', 'iterations', 'step size', 'noise', 'KSD', 'last move', 'non-finite moves', 'gradients'];
  const header = document.createElement('tr');
  for (const column of columns) {
    const cell = document.createElement('th');
    cell.setAttribute('scope', 'col');
    cell.style.padding = '0.2em 0.4em';
    cell.textContent = column;
    header.appendChild(cell);
  }
  table.appendChild(header);
  for (const c of clouds) {
    const values = [String(c.chainId + 1), String(c.particles), String(c.iterations), numeric(c.stepSize), c.noise ? 'on' : 'off',
      numeric(c.kernelSteinDiscrepancy), numeric(c.meanMove), String(c.nonFiniteMoves ?? 0), String(c.gradientEvaluations)];
    const row = document.createElement('tr');
    for (const value of values) {
      const cell = document.createElement('td');
      cell.style.padding = '0.2em 0.4em';
      cell.textContent = value;
      row.appendChild(cell);
    }
    table.appendChild(row);
  }
  const scroller = document.createElement('div');
  scroller.style.overflowX = 'auto';
  scroller.appendChild(table);
  details.appendChild(scroller);
  return details;
}

/**
 * Compact dropdown axis selector for correlations mode. Button
 * shows the count ("Plot axes (3 / 12) ▾"); click opens a
 * popup-anchored panel with a scrollable checkbox list. Outside
 * clicks close it. Every scalar axis can be selected.
 */
export function renderAxisDropdown(ctx: Ctx, axes: any[], onChange: () => void) {
  const wrap = document.createElement('div');
  wrap.style.position = 'relative';
  wrap.style.display = 'inline-flex';
  wrap.style.alignItems = 'center';
  wrap.style.gap = '0.4em';

  const hint = document.createElement('span');
  hint.textContent = 'Variates:';
  hint.style.opacity = '0.6';
  wrap.appendChild(hint);

  const btn = document.createElement('button');
  btn.style.cursor = 'pointer';
  btn.style.fontSize = '1em';
  btn.style.padding = '0.2em 0.6em';
  btn.style.border = '1px solid var(--vscode-button-border, rgba(255,255,255,0.15))';
  btn.style.borderRadius = '3px';
  btn.style.background = 'var(--vscode-button-secondaryBackground, #3a3d41)';
  btn.style.color = 'var(--vscode-button-secondaryForeground, #ccc)';
  btn.style.fontFamily = 'var(--vscode-font-family, sans-serif)';
  btn.textContent = ctx.recordSelection!.selected.length
    + ' / ' + axes.length + '  ▾';
  wrap.appendChild(btn);

  // Popup panel — absolutely positioned beneath the button.
  const panel = document.createElement('div');
  panel.style.position = 'absolute';
  panel.style.top = 'calc(100% + 4px)';
  panel.style.left = '0';
  panel.style.zIndex = '50';
  panel.style.minWidth = '14em';
  panel.style.maxHeight = '20em';
  panel.style.overflowY = 'auto';
  panel.style.padding = '0.4em';
  panel.style.background = 'var(--vscode-editorWidget-background, #252526)';
  panel.style.border = '1px solid var(--vscode-panel-border, rgba(255,255,255,0.15))';
  panel.style.borderRadius = '3px';
  panel.style.boxShadow = '0 2px 8px rgba(0,0,0,0.4)';
  panel.style.display = 'none';
  wrap.appendChild(panel);

  axes.forEach(function(axis) {
    const label = document.createElement('label');
    label.style.display = 'flex';
    label.style.alignItems = 'center';
    label.style.gap = '0.4em';
    label.style.padding = '0.2em 0.4em';
    label.style.cursor = 'pointer';
    label.style.userSelect = 'none';
    label.style.borderRadius = '2px';
    label.addEventListener('mouseenter', function() { label.style.background = 'rgba(255,255,255,0.05)'; });
    label.addEventListener('mouseleave', function() { label.style.background = ''; });

    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.checked = ctx.recordSelection!.selected.indexOf(axis.key) >= 0;
    cb.addEventListener('change', function(ev) {
      // Don't bubble up to the wrap's outside-click closer.
      ev.stopPropagation();
      const idx = ctx.recordSelection!.selected.indexOf(axis.key);
      if (cb.checked) {
        if (idx >= 0) return;
        ctx.recordSelection!.selected.push(axis.key);
      } else {
        if (idx >= 0) ctx.recordSelection!.selected.splice(idx, 1);
      }
      // Update the count on the button without rebuilding the
      // toolbar (which would tear down this dropdown's open
      // panel). The axis-dropdown stays open until the user
      // clicks outside.
      btn.textContent = ctx.recordSelection!.selected.length
        + ' / ' + axes.length + '  ▾';
      onChange();
    });
    label.appendChild(cb);

    const name = document.createElement('span');
    name.textContent = axis.label;
    name.style.fontFamily = 'var(--vscode-editor-font-family, monospace)';
    label.appendChild(name);
    panel.appendChild(label);
  });

  // Toggle on button click; close on outside click.
  btn.addEventListener('click', function(ev) {
    ev.stopPropagation();
    const open = panel.style.display !== 'none';
    panel.style.display = open ? 'none' : 'block';
    if (!open) {
      // One-shot outside-click handler — registers on this open,
      // tears itself down on close so we don't accumulate handlers.
      const off = function(ev2: any) {
        if (panel.contains(ev2.target) || btn.contains(ev2.target)) return;
        panel.style.display = 'none';
        document.removeEventListener('click', off, true);
      };
      // capture phase so we close before any inner click is processed
      setTimeout(function() {
        document.addEventListener('click', off, true);
      }, 0);
    }
  });

  return wrap;
}

/**
 * Group-level checkbox dropdown for marginals view. Same shape
 * as renderAxisDropdown but operates on group prefixes (obs[1]
 * …obs[10] collapse to a single "obs" entry) and has no
 * selection cap. State lives in ctx.recordSelection!.marginalGroups.
 */
export function renderGroupDropdown(ctx: Ctx, groups: string[], onChange: () => void) {
  const wrap = document.createElement('div');
  wrap.style.position = 'relative';
  wrap.style.display = 'inline-flex';
  wrap.style.alignItems = 'center';
  wrap.style.gap = '0.4em';

  const hint = document.createElement('span');
  hint.textContent = 'Variates:';
  hint.style.opacity = '0.6';
  wrap.appendChild(hint);

  const btn = document.createElement('button');
  btn.style.cursor = 'pointer';
  btn.style.fontSize = '1em';
  btn.style.padding = '0.2em 0.6em';
  btn.style.border = '1px solid var(--vscode-button-border, rgba(255,255,255,0.15))';
  btn.style.borderRadius = '3px';
  btn.style.background = 'var(--vscode-button-secondaryBackground, #3a3d41)';
  btn.style.color = 'var(--vscode-button-secondaryForeground, #ccc)';
  btn.style.fontFamily = 'var(--vscode-font-family, sans-serif)';
  function updateBtn() {
    btn.textContent = ctx.recordSelection!.marginalGroups.length
      + ' / ' + groups.length + '  ▾';
  }
  updateBtn();
  wrap.appendChild(btn);

  const panel = document.createElement('div');
  panel.style.position = 'absolute';
  panel.style.top = 'calc(100% + 4px)';
  panel.style.left = '0';
  panel.style.zIndex = '50';
  panel.style.minWidth = '12em';
  panel.style.maxHeight = '20em';
  panel.style.overflowY = 'auto';
  panel.style.padding = '0.4em';
  panel.style.background = 'var(--vscode-editorWidget-background, #252526)';
  panel.style.border = '1px solid var(--vscode-panel-border, rgba(255,255,255,0.15))';
  panel.style.borderRadius = '3px';
  panel.style.boxShadow = '0 2px 8px rgba(0,0,0,0.4)';
  panel.style.display = 'none';
  wrap.appendChild(panel);

  groups.forEach(function(g) {
    const label = document.createElement('label');
    label.style.display = 'flex';
    label.style.alignItems = 'center';
    label.style.gap = '0.4em';
    label.style.padding = '0.2em 0.4em';
    label.style.cursor = 'pointer';
    label.style.userSelect = 'none';
    label.style.borderRadius = '2px';
    label.addEventListener('mouseenter', function() { label.style.background = 'rgba(255,255,255,0.05)'; });
    label.addEventListener('mouseleave', function() { label.style.background = ''; });

    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.checked = ctx.recordSelection!.marginalGroups.indexOf(g) >= 0;
    cb.addEventListener('change', function(ev) {
      ev.stopPropagation();
      const idx = ctx.recordSelection!.marginalGroups.indexOf(g);
      if (cb.checked) {
        if (idx < 0) ctx.recordSelection!.marginalGroups.push(g);
      } else {
        if (idx >= 0) ctx.recordSelection!.marginalGroups.splice(idx, 1);
      }
      updateBtn();
      onChange();
    });
    label.appendChild(cb);

    const name = document.createElement('span');
    name.textContent = g;
    name.style.fontFamily = 'var(--vscode-editor-font-family, monospace)';
    label.appendChild(name);
    panel.appendChild(label);
  });

  btn.addEventListener('click', function(ev) {
    ev.stopPropagation();
    const open = panel.style.display !== 'none';
    panel.style.display = open ? 'none' : 'block';
    if (!open) {
      const off = function(ev2: any) {
        if (panel.contains(ev2.target) || btn.contains(ev2.target)) return;
        panel.style.display = 'none';
        document.removeEventListener('click', off, true);
      };
      setTimeout(function() {
        document.addEventListener('click', off, true);
      }, 0);
    }
  });

  return wrap;
}

/**
 * Generated-quantities checkbox dropdown for bayesupdate posterior views.
 * Lists deterministic scalar bindings computed from the fitted draws.
 * Toggling on appends the binding as a derived field
 * (inheriting posterior logWeights) before chart rendering.
 * Default: all OFF. State lives in ctx.recordSelection!.genQuantities.
 */
export function renderGenQuantitiesDropdown(ctx: Ctx, candidates: Array<{ name: string }>, onChange: () => void) {
  const wrap = document.createElement('div');
  wrap.style.position = 'relative';
  wrap.style.display = 'inline-flex';
  wrap.style.alignItems = 'center';
  wrap.style.gap = '0.4em';

  const hint = document.createElement('span');
  hint.textContent = 'Generated:';
  hint.style.opacity = '0.6';
  wrap.appendChild(hint);

  const btn = document.createElement('button');
  btn.style.cursor = 'pointer';
  btn.style.fontSize = '1em';
  btn.style.padding = '0.2em 0.6em';
  btn.style.border = '1px solid var(--vscode-button-border, rgba(255,255,255,0.15))';
  btn.style.borderRadius = '3px';
  btn.style.background = 'var(--vscode-button-secondaryBackground, #3a3d41)';
  btn.style.color = 'var(--vscode-button-secondaryForeground, #ccc)';
  btn.style.fontFamily = 'var(--vscode-font-family, sans-serif)';
  function updateBtn() {
    const on = ctx.recordSelection!.genQuantities || [];
    btn.textContent = on.length + ' / ' + candidates.length + '  ▾';
  }
  updateBtn();
  wrap.appendChild(btn);

  const panel = document.createElement('div');
  panel.style.position = 'absolute';
  panel.style.top = 'calc(100% + 4px)';
  panel.style.left = '0';
  panel.style.zIndex = '50';
  panel.style.minWidth = '12em';
  panel.style.maxHeight = '20em';
  panel.style.overflowY = 'auto';
  panel.style.padding = '0.4em';
  panel.style.background = 'var(--vscode-editorWidget-background, #252526)';
  panel.style.border = '1px solid var(--vscode-panel-border, rgba(255,255,255,0.15))';
  panel.style.borderRadius = '3px';
  panel.style.boxShadow = '0 2px 8px rgba(0,0,0,0.4)';
  panel.style.display = 'none';
  wrap.appendChild(panel);

  candidates.forEach(function(c) {
    const label = document.createElement('label');
    label.style.display = 'flex';
    label.style.alignItems = 'center';
    label.style.gap = '0.4em';
    label.style.padding = '0.2em 0.4em';
    label.style.cursor = 'pointer';
    label.style.userSelect = 'none';
    label.style.borderRadius = '2px';
    label.addEventListener('mouseenter', function() { label.style.background = 'rgba(255,255,255,0.05)'; });
    label.addEventListener('mouseleave', function() { label.style.background = ''; });

    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.checked = (ctx.recordSelection!.genQuantities || []).indexOf(c.name) >= 0;
    cb.addEventListener('change', function(ev) {
      ev.stopPropagation();
      const sel = ctx.recordSelection!;
      if (!sel.genQuantities) sel.genQuantities = [];
      if (!sel.selected) sel.selected = [];
      if (!sel.marginalGroups) sel.marginalGroups = [];
      const idx = sel.genQuantities.indexOf(c.name);
      // A scalar generated quantity surfaces as a single axis whose key
      // and group prefix are both the bare binding name (no "[k]" suffix).
      // Seed it on-by-default in BOTH the correlations selection
      // (recordSelection.selected) and the marginals group selection
      // (recordSelection.marginalGroups) so the new field shows up in
      // every view, not just the Table. Toggling off removes it from all
      // three. The selection-reset else-branch in renderRecordMarginals
      // re-filters these by present axis keys, so stale entries self-heal.
      if (cb.checked) {
        if (idx < 0) sel.genQuantities.push(c.name);
        if (sel.selected.indexOf(c.name) < 0) {
          sel.selected.push(c.name);
        }
        if (sel.marginalGroups.indexOf(c.name) < 0) sel.marginalGroups.push(c.name);
      } else {
        if (idx >= 0) sel.genQuantities.splice(idx, 1);
        const si = sel.selected.indexOf(c.name);
        if (si >= 0) sel.selected.splice(si, 1);
        const mi = sel.marginalGroups.indexOf(c.name);
        if (mi >= 0) sel.marginalGroups.splice(mi, 1);
      }
      updateBtn();
      // Chart-only rerender (onChange === onSelectionChange) so this dropdown
      // stays open across clicks, matching the Variates/group dropdowns.
      // rerenderChart re-derives the measure + re-enumerates axes from it, so
      // the toggled field shows in Table/Marginals/Correlations without a full
      // toolbar rebuild. (Trade-off: the outer Variates/group dropdowns, built
      // once at rerenderAll, don't list the derived field — deselect it here.)
      onChange();
    });
    label.appendChild(cb);

    const name = document.createElement('span');
    name.textContent = c.name;
    name.style.fontFamily = 'var(--vscode-editor-font-family, monospace)';
    label.appendChild(name);
    panel.appendChild(label);
  });

  btn.addEventListener('click', function(ev) {
    ev.stopPropagation();
    const open = panel.style.display !== 'none';
    panel.style.display = open ? 'none' : 'block';
    if (!open) {
      const off = function(ev2: any) {
        if (panel.contains(ev2.target) || btn.contains(ev2.target)) return;
        panel.style.display = 'none';
        document.removeEventListener('click', off, true);
      };
      setTimeout(function() {
        document.addEventListener('click', off, true);
      }, 0);
    }
  });

  return wrap;
}
