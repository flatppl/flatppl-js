// @flatppl/viewer — samples / empirical / array renderers —
//
// renderArrayStepPlot draws a fixed-length numeric array as a step
// plot; renderEmpiricalMeasure renders the sample histogram + density
// for a scalar measure; renderSamplesAndDensity is the combined
// "histogram + smoothed density" pane.

import { axisMenu, axisOptions, axisLabel, axisLimits, axisRange, valueScales } from './plot-axes.js';
import { renderDistribution } from './render-distribution.js';
import { levelControls } from './plot-levels.js';
import type { Ctx } from './types';
import { measureIsConstant, renderConstantRecord, renderRecordMarginals } from './render-record.js';

import { plotInk, divergingRamp, sequentialRampOf } from './palette.js';
import { complexReBadge, displayBindingName, esc, formatComplexScalar, formatScalar } from './util.js';
import { sendWorker } from './worker.js';
import { disposePlotCharts, renderPlotFrame, renderTextValue, renderConstantValue } from './render-frame.js';
import { buildInferenceControl } from './render-controls.js';
import { isGradientPosterior, plotZoomOptions, samplesAreConstant } from './util.js';

// renderSamplesAndDensity's `plan` parameter is NOT a full Plan union
// member — internal callers (renderEmpiricalMeasure) pass a small
// dispatch hint with just `mode` (read to detect 'array') and the
// pre-resolved toolbarControls. Kept structural so the shape matches
// what's actually passed at call sites.
type SamplesPlanHint = { mode?: string; toolbarControls?: any } | null;

export function renderArrayStepPlot(ctx: Ctx, arr: Float64Array, byIndex?: boolean) {
  const discrete = arr.length > 0 && arr.every(Number.isSafeInteger);
  const index = byIndex ?? !discrete;
  const controls = document.createDocumentFragment();
  const mode = document.createElement('select');
  mode.setAttribute('aria-label', 'Array plot');
  for (const text of ['By index', 'Distribution']) {
    const option = document.createElement('option');
    option.value = option.textContent = text;
    mode.appendChild(option);
  }
  mode.value = index ? 'By index' : 'Distribution';
  mode.addEventListener('change', () => renderArrayStepPlot(ctx, arr, mode.value === 'By index'));
  controls.appendChild(mode);
  if (!index) {
    renderSamplesAndDensity(ctx, { samples: arr, discrete },
      { toolbarControls: controls });
    return;
  }
  const fg = getComputedStyle(document.body).color || '#ccc';
  const n = arr.length;
  // Build piecewise-constant step data: each value v at index i
  // contributes two points (i, v) and (i+1, v). echarts then
  // draws segments connecting consecutive entries.
  const xAxis = axisOptions(ctx, 'index'), yAxis = axisOptions(ctx, 'array');
  const editor = axisMenu(paint);
  controls.appendChild(editor.element);
  editor.set([['X', xAxis], ['Y', yAxis]]);
  const color = plotInk(ctx).distribution;
  const distLabel = ctx.currentPlotBindingName ? esc(displayBindingName(ctx.currentPlotBindingName)) : 'array';
  const arrayLegendLabel = n + ' values';
  // No measure passed — fixed array data isn't a sampled empirical
  // measure, so the frame skips the N+ESS readout. (A future
  // refinement could surface "length: n" in the toolbar instead.)
  let chartHost: HTMLElement;
  renderPlotFrame(ctx, {
    toolbarControls: controls,
    chartCallback(host: HTMLElement) {
      chartHost = host;
      paint();
    },
  });
  function paint() {
    disposePlotCharts(ctx, chartHost);
    chartHost.replaceChildren();
    if (yAxis.scale === 'log' && !arr.some(v => v > 0)) {
      chartHost.textContent = 'No positive values for log scale. Choose Linear or Symmetric log under Axes.';
      return;
    }
    const x = axisRange(xAxis, xAxis.scale === 'log' ? 0.5 : 0, n, []);
    const y = valueScales[yAxis.scale];
    const stepData = new Array(n * 2);
    for (let i = 0; i < n; i++) {
      const v = y.forward(arr[i]);
      stepData[2 * i] = [x.edge(i), Number.isFinite(v) ? v : null];
      stepData[2 * i + 1] = [x.edge(i + 1), Number.isFinite(v) ? v : null];
    }
    ctx.plotEchart = echarts.init(chartHost);
    const zoomOpts = plotZoomOptions(fg);
    ctx.plotEchart.setOption({
      animation: false,
      dataZoom: zoomOpts.dataZoom,
      toolbox: zoomOpts.toolbox,
      grid: { left: 60, right: 25, top: 41, bottom: 50, containLabel: false },
      title: {
        text: distLabel,
        left: 'center', top: 4,
        textStyle: { color: fg, fontSize: 13, fontWeight: 'normal' },
      },
      legend: {
        data: [arrayLegendLabel],
        top: 4, right: 12,
        textStyle: { color: fg, fontSize: 11 },
        itemWidth: 14, itemHeight: 8,
      },
      tooltip: { show: false },
      xAxis: {
        type: 'value',
        name: 'index', nameLocation: 'center', nameGap: 28,
        min: x.min, max: x.max,
        minInterval: xAxis.scale === 'identity' ? 1 : null,
        axisLine:  { lineStyle: { color: fg, opacity: 0.4 } },
        axisTick:  { lineStyle: { color: fg, opacity: 0.4 } },
        axisLabel: { color: fg, opacity: 0.6, formatter: axisLabel(xAxis) },
        splitLine: { show: false },
      },
      yAxis: {
        type: 'value', ...axisLimits(yAxis), scale: yAxis.scale === 'log',
        axisLine:  { lineStyle: { color: fg, opacity: 0.4 } },
        axisTick:  { lineStyle: { color: fg, opacity: 0.4 } },
        axisLabel: { color: fg, opacity: 0.6, formatter: axisLabel(yAxis) },
        splitLine: { lineStyle: { color: fg, opacity: 0.15 } },
      },
      series: [{
        name: arrayLegendLabel,
        type: 'line', data: stepData, symbol: 'none',
        lineStyle: { color: color, width: 2 },
      }],
    });
  }
}

// renderMatrixHeatmap draws a rank-2 fixed-phase array as an
// echarts heatmap. The `samples` is the flattened (row-major)
// length-(rows*cols) values; `shape` carries [rows, cols] from the
// plan (derived from the binding's inferredType, which carries
// the original 2D shape even though the engine measure flattens to
// 1D for portability).
export function renderMatrixHeatmap(ctx: Ctx, samples: any, shape: [number, number]) {
  const [rows, cols] = shape;
  const fg = getComputedStyle(document.body).color || '#ccc';
  if (samples.length !== rows * cols) {
    // Shouldn't happen — plot-plan gates on a statically known shape
    // that the engine builds the binding from. Render as a fallback
    // step plot if the contract is violated rather than crash.
    return;
  }
  // Build (col, row, value) tuples for echarts heatmap. echarts
  // expects x→col, y→row; the canonical convention for displaying a
  // matrix is row 0 at the top, so we invert the y-axis below.
  const data = new Array(rows * cols);
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      const v = samples[i * cols + j];
      data[i * cols + j] = [j, i, v];
      if (Number.isFinite(v)) {
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    }
  }
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) { lo = 0; hi = 1; }
  if (lo === hi) { lo -= 0.5; hi += 0.5; }
  const distLabel = ctx.currentPlotBindingName ? esc(displayBindingName(ctx.currentPlotBindingName)) : 'matrix';
  const dimLabel = rows + '×' + cols;
  renderPlotFrame(ctx, {
    chartCallback: function(chartHost: any) {
      ctx.plotEchart = echarts.init(chartHost);
      // Diverging colormap centered at 0 when the range crosses
      // zero (so signed matrices like a Cholesky factor's
      // off-diagonal entries read well); otherwise a single-hue
      // sequential ramp.
      const crossesZero = lo < 0 && hi > 0;
      const inRange = crossesZero
        ? { color: divergingRamp(ctx) }
        : { color: sequentialRampOf(ctx.PALETTE) };
      const visualMap = crossesZero
        ? {
            min: -Math.max(Math.abs(lo), Math.abs(hi)),
            max:  Math.max(Math.abs(lo), Math.abs(hi)),
            calculable: true,
            orient: 'vertical',
            right: 6, top: 'center',
            inRange,
            textStyle: { color: fg, fontSize: 10 },
          }
        : {
            min: lo, max: hi, calculable: true, orient: 'vertical',
            right: 6, top: 'center',
            inRange,
            textStyle: { color: fg, fontSize: 10 },
          };
      ctx.plotEchart.setOption({
        animation: false,
        grid: { left: 50, right: 80, top: 30, bottom: 50, containLabel: false },
        title: {
          text: distLabel + '  (' + dimLabel + ')',
          left: 'center', top: 4,
          textStyle: { color: fg, fontSize: 13, fontWeight: 'normal' },
        },
        tooltip: {
          formatter: function(p: any) {
            const [j, i, v] = p.value;
            return '[' + (i + 1) + ', ' + (j + 1) + ']: ' + formatScalar(v);
          },
        },
        xAxis: {
          type: 'category',
          // Columns labelled 1..cols, FlatPPL 1-indexed convention.
          data: Array.from({ length: cols }, (_, j) => String(j + 1)),
          name: 'col', nameLocation: 'middle', nameGap: 24,
          splitArea: { show: false },
          axisLine: { lineStyle: { color: fg, opacity: 0.4 } },
          axisTick: { show: false },
          axisLabel: { color: fg, opacity: 0.7, fontSize: 10 },
        },
        yAxis: {
          type: 'category',
          data: Array.from({ length: rows }, (_, i) => String(i + 1)),
          inverse: true,    // row 0 at the top, matrix-display order
          name: 'row', nameLocation: 'middle', nameGap: 24,
          splitArea: { show: false },
          axisLine: { lineStyle: { color: fg, opacity: 0.4 } },
          axisTick: { show: false },
          axisLabel: { color: fg, opacity: 0.7, fontSize: 10 },
        },
        visualMap,
        series: [{
          name: distLabel,
          type: 'heatmap',
          data,
          label: { show: rows * cols <= 36, fontSize: 9,
                   color: fg, formatter: function(p: any) {
                     return formatScalar(p.value[2]);
                   } },
          itemStyle: { borderWidth: 0.5, borderColor: 'rgba(255,255,255,0.06)' },
        }],
      });
    },
  });
}

/**
 * Single dispatch entry point for all empirical-measure plots.
 * A measure is just a nullary kernel — so kernel-sample bindings
 * (with substituted inputs) and ordinary measure bindings render
 * through exactly the same path; the only difference is whether
 * the toolbar carries a preset selector. Higher up, this is
 * called by:
 *
 *   - renderPlotForCurrent's measure path → opts.toolbarControls
 *     is null; opts.analyticalIR drives the optional density
 *     overlay.
 *   - renderKernelSampleMeasure → opts.toolbarControls is the
 *     preset dropdown; opts.analyticalIR is null (kernel bodies
 *     aren't closed-form).
 *
 * Dispatch:
 *   - record / tuple / array shape  → corner / marginals view
 *     (constant short-circuit → renderConstantRecord)
 *   - mode === 'array' (fixed array) → step plot
 *   - constant scalar samples         → renderTextValue
 *   - otherwise scalar              → bar histogram (+ optional
 *                                       analytical density curve)
 *
 * opts:
 *   name             — binding name (display + cache key seed)
 *   mode             — plan.mode (only 'array' is read here)
 *   discrete         — drives integerHistogram vs FD
 *   analyticalIR     — optional IR to send to the density worker
 *   toolbarControls  — optional builder THUNK () → Element|Fragment
 *                      that produces fresh toolbar DOM each call.
 *                      Must be a thunk (not a static Element /
 *                      Fragment) because the corner-plot rerender
 *                      path rebuilds the toolbar repeatedly, and
 *                      appendChild on a DocumentFragment empties
 *                      it after the first append. Static Elements
 *                      get destroyed by renderPlotFrame's
 *                      innerHTML='' on the next frame rebuild.
 *                      Pass null when no extra controls are needed.
 *   staleGuard       — optional () → bool; when supplied and false,
 *                      the async density round-trip's reply is
 *                      ignored. Lets the caller cancel via plan
 *                      identity comparison without leaking a
 *                      stale plot across binding navigation.
 */
export function renderEmpiricalMeasure(ctx: Ctx, measure: any, opts: any) {
  const name = opts.name;
  // Multivariate measure (record / tuple / array shapes): route
  // to the corner / 2D-strip renderer.
  if (measure.shape === 'record' || measure.shape === 'tuple' || measure.shape === 'array') {
    // Constant short-circuit: a record / tuple measure whose
    // every scalar leaf is the same across atoms is a literal
    // value masquerading as a measure. N copies of the same
    // point histogram-mash into N tall bars per axis —
    // uninformative — so render the surface form as text instead.
    // Top-level array measures stay on the corner-plot path:
    // even when "constant" they're more useful as per-slot
    // histograms.
    if ((measure.shape === 'record' || measure.shape === 'tuple')
        && measureIsConstant(ctx, measure)) {
      // Pass the toolbar so a kernel/function plot keeps its input selector
      // even when the current input yields a degenerate (constant) output —
      // the user must always be able to pick another input.
      renderConstantRecord(ctx, measure, name, opts.toolbarControls);
      return;
    }
    renderRecordMarginals(ctx, measure, name, opts.toolbarControls, undefined, opts.staleGuard);
    return;
  }
  // Ragged point-process measure (PoissonProcess, engine-concepts §2.3): N
  // atoms, each a VARIABLE-length point set. The pooled points (`.samples`
  // aliases `ragged.data`) ARE the marginal point/shape distribution — render
  // that as a histogram via the scalar path below (never array / matrix mode).
  // Per-atom count distribution + per-atom scatter are tracked follow-ups.
  if (measure.shape === 'ragged') {
    const pooled = measure.samples;
    if (!pooled || pooled.length === 0) {
      renderConstantValue(ctx, name,
        'point process — no points drawn (every draw is empty)',
        opts.toolbarControls);
      return;
    }
    opts = Object.assign({}, opts, { mode: 'dist' });
  }
  // No sample buffer. Every renderer below reads `.samples`, so reaching them
  // without one turned an unmodelled measure shape into a raw
  // "Cannot read properties of undefined (reading 'length')" in the plot pane.
  // A measure carrying `.fields` is a record whose `shape` tag is absent —
  // render its marginals; anything else gets a message that names the binding.
  if (measure.samples == null) {
    if (measure.fields) {
      renderRecordMarginals(ctx, measure, name, opts.toolbarControls, undefined, opts.staleGuard);
      return;
    }
    renderConstantValue(ctx, name,
      'no samples to plot (the measure carries '
      + (Object.keys(measure).join(', ') || 'nothing') + ')',
      opts.toolbarControls);
    return;
  }
  const samples = measure.samples;
  // Complex-valued binding (engine sets dtype:'complex' + .imag,
  // planar with .samples = Re). v1 renders the real part — honest
  // about it via a toolbar badge — rather than silently showing
  // Re with no indication it's one projection of a complex value.
  // |z| / Im / Argand modes + a mode toggle are a tracked
  // follow-up (TODO-flatppl-js.md §03); the badge is the seam
  // they'll grow from. Array/record-shaped complex (per-atom
  // vectors) keep their existing corner rendering of Re for now.
  const isComplex = measure.dtype === 'complex'
    && measure.imag instanceof Float64Array;
  // A complex array or matrix has no plot here: the step plot and the heatmap
  // draw one real number per entry, which would show Re alone as if it were the
  // value. Show the entries with both parts instead, or say why not.
  if (isComplex && (opts.mode === 'array' || opts.mode === 'matrix')) {
    renderConstantValue(ctx, name, complexEntriesText(samples, measure.imag,
      (measure as any).intrinsicShape), opts.toolbarControls);
    return;
  }
  // Array-mode: skip histogram + density entirely; the data
  // is a fixed-length sequence to plot as index→value, not
  // a sample of a distribution.
  if (opts.mode === 'array') {
    renderArrayStepPlot(ctx, samples);
    return;
  }
  // Matrix-mode: rank-2 fixed-phase array → heatmap. Shape source
  // priority: measure's `intrinsicShape` (preserved by the
  // materialiser; always present for rank-≥2 fixed Values) wins over
  // the plan's `opts.shape` hint (set only when typeinfer happened to
  // have a static literal shape). This lets `iid(M, length(data))`
  // and other computed-shape rank-2 bindings hit the heatmap path
  // without depending on type-level shape literalness.
  if (opts.mode === 'matrix') {
    const meas = measure as any;
    let shp: [number, number] | null = null;
    if (Array.isArray(meas.intrinsicShape) && meas.intrinsicShape.length === 2) {
      shp = [meas.intrinsicShape[0], meas.intrinsicShape[1]];
    } else if (Array.isArray(opts.shape) && opts.shape.length === 2) {
      shp = opts.shape as [number, number];
    }
    if (shp) {
      renderMatrixHeatmap(ctx, samples, shp);
      return;
    }
  }
  // Constant scalar samples: render as text (same path as
  // phase=fixed scalars and degenerate distributions). A constant
  // complex value shows both parts ("a + b i") — showing only Re
  // would be actively misleading for a fixed complex constant.
  if (samplesAreConstant(samples) && !measure.diagnostics) {
    // Keep the input toolbar mounted for a kernel/function plot whose current
    // input collapses to a constant scalar (same principle as the record case
    // above) — renderConstantValue falls back to plain text without a toolbar.
    const constText = isComplex
      ? formatComplexScalar(samples[0], measure.imag[0])
      : formatScalar(samples[0]);
    renderConstantValue(ctx, name, constText, opts.toolbarControls);
    return;
  }
  const discrete = !!opts.discrete;
  // A ragged measure pools its points across draws. It has no weights per point.
  if (measure.logWeights && measure.logWeights.length !== samples.length) {
    console.warn('[viewer] ' + name + ': no per-point weights for the pooled samples.');
  }
  const staleGuard = opts.staleGuard || function() { return true; };
  // The scalar toolbar stays in place when the chart changes, so
  // we resolve the toolbar thunk to a static Element here. The
  // record-marginals path above keeps the thunk so each rebuild
  // produces fresh DOM.
  let resolvedToolbar = typeof opts.toolbarControls === 'function'
    ? opts.toolbarControls()
    : opts.toolbarControls;
  // Complex scalar bindings carry no toolbar of their own — surface
  // the "showing Re(z)" badge so the histogram isn't mistaken for
  // the whole value.
  if (isComplex && resolvedToolbar == null) {
    resolvedToolbar = complexReBadge();
  }
  // This branch is only reached for a scalar HISTOGRAM (past the constant /
  // array / matrix returns above) — i.e. a plot that actually draws samples —
  // so the unified sampler/draw control belongs here. On a bayesupdate
  // posterior the sampler selector is live; otherwise it is blanked and the
  // cog exposes the forward draw count + seed. Prepend it to any caller
  // toolbar (kernel preset / complex badge).
  if (ctx.onInferenceChange) {
    const isPosterior = isGradientPosterior(ctx, name);
    const combined = document.createElement('span');
    combined.style.display = 'inline-flex';
    combined.style.alignItems = 'center';
    combined.style.gap = '0.5em';
    combined.appendChild(buildInferenceControl(ctx, ctx.onInferenceChange, isPosterior));
    if (resolvedToolbar) {
      const sep = document.createElement('div');
      sep.style.width = '1px';
      sep.style.alignSelf = 'stretch';
      sep.style.background = 'rgba(255,255,255,0.1)';
      combined.appendChild(sep);
      combined.appendChild(resolvedToolbar);
    }
    resolvedToolbar = combined;
  }
  // Only fetch analytical density when applicable. This is the
  // only worker round-trip per plot for measure bindings, and
  // it's skipped entirely for variates and chain-mode (stochastic-
  // parent) measures.
  if (opts.analyticalIR) {
    // Request an analytic overlay on the sampled support only. Never allocate
    // one bin per missing integer when a count distribution has a long tail.
    let lo = Infinity, hi = -Infinity;
    for (const value of samples) { lo = Math.min(lo, value); hi = Math.max(hi, value); }
    const densOpts = { gridPoints: 256, range: [lo, hi] };
    return sendWorker(ctx, { type: 'density', ir: opts.analyticalIR, opts: densOpts })
      .then(function(densReply: any) {
        if (!staleGuard()) return;
        renderSamplesAndDensity(ctx, 
          { samples: samples, discrete, density: densReply, measure: measure },
          { mode: opts.mode, toolbarControls: resolvedToolbar });
      });
  }
  renderSamplesAndDensity(ctx, 
    { samples: samples, discrete, density: null, measure: measure },
    { mode: opts.mode, toolbarControls: resolvedToolbar });
}

const COMPLEX_ENTRIES_SHOWN = 64;

// The entries of a complex array or matrix as text, both parts each, or a
// statement that there are too many to list.
export function complexEntriesText(re: ArrayLike<number>, im: ArrayLike<number>, shape?: number[]): string {
  const n = re.length;
  if (n > COMPLEX_ENTRIES_SHOWN) {
    return 'complex-valued, ' + n + ' entries: no plot shows both parts yet, so none is drawn';
  }
  const entry = (k: number) => formatComplexScalar(re[k], im[k]);
  if (Array.isArray(shape) && shape.length === 2 && shape[0] * shape[1] === n) {
    const rows: string[] = [];
    for (let i = 0; i < shape[0]; i++) {
      const cells: string[] = [];
      for (let j = 0; j < shape[1]; j++) cells.push(entry(i * shape[1] + j));
      rows.push('[' + cells.join(', ') + ']');
    }
    return '[' + rows.join(', ') + ']';
  }
  return '[' + Array.from({ length: n }, (_, k) => entry(k)).join(', ') + ']';
}

export function renderSamplesAndDensity(ctx: Ctx, reply: any, plan: SamplesPlanHint) {
  // Array-data short-circuit: render an index→value step plot.
  // Skips the constant check below — a five-element array of all
  // 1s is a legitimate data sequence, not a scalar to be displayed
  // as text. (Reachable only when callers bypass
  // renderEmpiricalMeasure, which already handles the array
  // short-circuit.)
  if (plan && plan.mode === 'array') {
    renderArrayStepPlot(ctx, reply.samples);
    return;
  }

  // Constant-value short-circuit: render the value as text.
  // (Same defensive duplicate of the renderEmpiricalMeasure
  // short-circuit — keeps direct callers safe.)
  if (reply.measure && samplesAreConstant(reply.samples) && !reply.measure.diagnostics) {
    renderTextValue(ctx, ctx.currentPlotBindingName, formatScalar(reply.samples[0]));
    return;
  }

  const label = displayBindingName(ctx.currentPlotBindingName || 'distribution');
  const controls = document.createDocumentFragment();
  let host: HTMLElement;
  const editor = axisMenu(paint);
  function paint() {
    disposePlotCharts(ctx, host);
    host.replaceChildren();
    try {
      renderDistribution(ctx, host, { key: label, label, samples: reply.samples }, reply.measure,
        reply.discrete, editor, reply.density);
    } catch (error) {
      host.textContent = error instanceof Error ? error.message : String(error);
    }
  }
  controls.append(levelControls(ctx, 'density', paint), editor.element);
  if (plan?.toolbarControls) controls.appendChild(plan.toolbarControls);
  renderPlotFrame(ctx, {
    measure: reply.measure, toolbarControls: controls, compactToolbar: true,
    chartCallback(chartHost: HTMLElement) { host = chartHost; paint(); },
  });
}
