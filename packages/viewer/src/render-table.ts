// @flatppl/viewer — BAT-like summary-statistics table view.
//
// A third record-measure view mode alongside corner (Correlations) and
// strips (Marginals): one row per scalar variate with weighted summary
// stats and an inline HTML histogram. Stats reuse engine primitives;
// the histogram cell is translated from LazyReports.jl (bars tinted where
// the mean/median fall), rendered as HTML <div> bars rather than SVG so the
// cell inherits surrounding text colour + theming.

import { listScalarAxes, esc } from './util.js';
import { showPopover } from './show-popover.js';
import type { TableColumn, TableDisplay } from './types';

declare const FlatPPLEngine: any;

// Bin cap for the inline ~120px histogram cell — coarse enough that bars
// stay legible (FD's natural count can reach 100+).
const TABLE_HIST_BINS = 32;

/** Index of the histogram bin containing value v, or -1 if outside support. */
function binIndexOf(hist: any, v: number): number {
  const edges = hist.binEdges;
  if (!edges || edges.length < 2 || !Number.isFinite(v)) return -1;
  if (v < edges[0] || v > edges[edges.length - 1]) return -1;
  let bin = Math.floor((v - edges[0]) / hist.binWidth);
  if (bin < 0) bin = 0;
  if (bin >= hist.ys.length) bin = hist.ys.length - 1;
  return bin;
}

/** Weighted per-variate summary stats. logWeights null/undefined → uniform. */
export function variateSummary(samples: Float64Array, logWeights: ArrayLike<number> | null | undefined) {
  const H = FlatPPLEngine.histogram;
  const n = samples.length;
  // Coarse bin cap: the inline cell is ~120px, so FD's natural bin count
  // (can be 40–100+) renders as unreadable hairlines. Cap at TABLE_HIST_BINS
  // for legible bars.
  const hist = H.freedmanDiaconisHistogram(samples,
    logWeights ? { logWeights, maxBins: TABLE_HIST_BINS } : { maxBins: TABLE_HIST_BINS });

  // Normalised weights (uniform 1/n when no logWeights).
  let w: Float64Array;
  if (logWeights) {
    w = H.normaliseWeights(logWeights);
  } else {
    w = new Float64Array(n);
    w.fill(n > 0 ? 1 / n : 0);
  }

  const { mean, sd: std } = H.weightedMeanSd(samples, w);

  // Weighted quantiles need samples sorted ascending with weights re-paired.
  const idx = Array.from({ length: n }, (_, i) => i);
  idx.sort((a, b) => samples[a] - samples[b]);
  const sortedSamples = new Float64Array(n);
  const sortedW = new Float64Array(n);
  for (let i = 0; i < n; i++) { sortedSamples[i] = samples[idx[i]]; sortedW[i] = w[idx[i]]; }
  const quantile = (probability: number) => H.weightedQuantileSorted(sortedSamples, sortedW, probability);
  return { mean, std, quantile, hist };
}

/** Inline HTML histogram: a flex row of <div> bars, each height = ys[i]/max(ys),
 *  tinted by where the mean/median fall (teal both, green mean, steelblue median).
 *  HTML (not SVG) so the cell inherits the surrounding text colour + theming and
 *  has no separate render namespace. */
export function inlineHistogramHtml(hist: any, marks: { meanValue: number; medianValue: number }): HTMLElement {
  const ys = hist.ys || new Float64Array(0);
  const nb = ys.length;
  const box = document.createElement('div');
  box.style.display = 'inline-flex';
  box.style.alignItems = 'flex-end';
  box.style.gap = '0';
  box.style.width = '120px';
  box.style.height = '18px';
  box.style.verticalAlign = 'middle';
  if (nb === 0) return box;

  let maxY = 0;
  for (let i = 0; i < nb; i++) if (ys[i] > maxY) maxY = ys[i];
  if (!(maxY > 0)) maxY = 1;

  const meanBin = binIndexOf(hist, marks.meanValue);
  const medianBin = binIndexOf(hist, marks.medianValue);

  for (let i = 0; i < nb; i++) {
    const h = ys[i] / maxY;
    const bar = document.createElement('div');
    bar.style.flex = '1 1 0';
    // Min 1px so a non-empty bin is always visible; 0-count bins stay flat.
    bar.style.height = (ys[i] > 0 ? Math.max(h * 100, 4) : 0) + '%';
    let color = 'currentColor';
    if (i === meanBin && i === medianBin) color = 'teal';
    else if (i === meanBin) color = 'green';
    else if (i === medianBin) color = 'steelblue';
    bar.style.background = color;
    box.appendChild(bar);
  }
  return box;
}

/** Format a number for a stat cell: em-dash for non-finite, else ~4 sig figs. */
function fmt(x: number): string {
  if (!Number.isFinite(x)) return '—';
  const a = Math.abs(x);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return x.toExponential(2);
  return x.toFixed(a >= 100 ? 1 : a >= 1 ? 3 : 4);
}

/** Measure-level effective sample size (Kish ESS = 1/Σpᵢ² over normalized
 *  weights; = N for uniform/unweighted). Computed from the shared logWeights
 *  directly — engine `effectiveSampleSize` assumes a flat `.samples` field a
 *  record measure doesn't have, so it can't be used here. */
function measureEss(measure: any, n: number): number {
  const w = measure && measure.logWeights;
  if (!w) return n;
  try {
    const nw = FlatPPLEngine.histogram.normaliseWeights(w);
    let s2 = 0;
    for (let i = 0; i < nw.length; i++) s2 += nw[i] * nw[i];
    return s2 > 0 ? 1 / s2 : n;
  } catch (_) { return n; }
}

// Table labels index array slots from 1 (FlatPPL convention, util.ts
// listScalarAxes). The samplers key perParam by the model view's 0-based
// coordinate names (`p[0]`). Translate the trailing slot index.
function perParamKey(label: string): string {
  return label.replace(/\[(\d+)\]$/, (_m, k) => '[' + (Number(k) - 1) + ']');
}

/** Per-variate ESS + R̂ for the Table. MCMC backends carry per-parameter
 *  diagnostics (diagnostics.perParam[name] = { rHat, essBulk }); IS / AMIS /
 *  SMC / IID priors do not. ESS falls back to the measure-level Kish ESS
 *  (fallbackEss) for samples without chains. Chain diagnostics stay blank
 *  when unavailable, including for generated quantities. */
export function tableDiagnostics(measure: any, label: string, fallbackEss: number): { ess: number; rhat: number } {
  // A dataset's rows are one draw, not Monte Carlo draws: ESS, R̂ and MCSE say
  // nothing about them (the readout's pool ESS is its sampling figure).
  if (measure && measure.dataset) return { ess: NaN, rhat: NaN };
  // Pathfinder and SVGD give no chain, so the plotting atoms carry no ESS.
  if (['pathfinder', 'svgd', 'mgvi', 'geovi', 'laplace', 'nested-laplace', 'inla'].includes(measure?.diagnostics?.method)) return { ess: NaN, rhat: NaN };
  const diagnostics = measure?.diagnostics;
  const e = diagnostics?.perParam?.[perParamKey(label)];
  const chain = ['nuts', 'mala', 'balls', 'mclmc', 'ram', 'ess-slice'].includes(diagnostics?.method)
    || (diagnostics?.method == null && typeof diagnostics?.acceptRate === 'number');
  const ess = e && Number.isFinite(e.essBulk) ? e.essBulk : chain ? NaN : fallbackEss;
  const rhat = e && Number.isFinite(e.rHat) ? e.rHat : NaN;
  return { ess, rhat };
}

const TABLE_COLUMNS: Record<TableColumn, { title: string; heading: string; description?: string }> = {
  mean: { title: 'Mean', heading: 'mean' },
  std: { title: 'Standard deviation', heading: 'std' },
  ess: {
    title: 'Effective sample size', heading: 'ess',
    description: 'Per-variate bulk ESS for MCMC. Kish ESS for weighted or independent draws.',
  },
  rhat: {
    title: 'R̂', heading: 'R̂',
    description: 'Split R̂ for multi-chain MCMC. Values near 1 indicate agreement between chains.',
  },
  mcse: {
    title: 'Monte Carlo standard error', heading: 'mcse',
    description: 'Monte Carlo standard error of the mean, estimated as standard deviation divided by √ESS.',
  },
  histogram: { title: 'Histogram', heading: 'histogram' },
};

export function defaultTableDisplay(): TableDisplay {
  return {
    columns: { mean: true, std: true, ess: true, rhat: true, mcse: true, histogram: true },
    showQuantiles: true,
    quantiles: [0.5, 0.05, 0.95],
  };
}

export function parseTableQuantiles(value: string): number[] | null {
  const quantiles = value.split(',').map(Number);
  return quantiles.every(q => q > 0 && q < 1) ? quantiles : null;
}

export function tableControls(options: TableDisplay, onChange: () => void): HTMLElement {
  const { control, panel } = showPopover('Summary table settings', 'Choose summary table columns and quantiles');
  const rows = document.createElement('div');
  Object.assign(rows.style, { display: 'grid', gap: '0.35em' });
  panel.appendChild(rows);

  function checkbox(title: string, checked: boolean, update: (show: boolean) => void) {
    const label = document.createElement('label');
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.checked = checked;
    input.addEventListener('change', () => {
      update(input.checked);
      onChange();
    });
    const text = document.createElement('span');
    text.textContent = ' ' + title;
    label.append(input, text);
    rows.appendChild(label);
  }

  const quantiles = document.createElement('input');
  quantiles.type = 'text';
  quantiles.style.width = '13em';
  quantiles.value = options.quantiles.join(', ');
  quantiles.disabled = !options.showQuantiles;
  quantiles.setAttribute('aria-label', 'Quantile probabilities');
  quantiles.title = 'Comma-separated probabilities between 0 and 1, for example 0.1, 0.5, 0.9';
  quantiles.addEventListener('input', () => quantiles.setCustomValidity(''));
  quantiles.addEventListener('change', () => {
    const values = parseTableQuantiles(quantiles.value);
    if (!values) {
      quantiles.setCustomValidity('Enter comma-separated probabilities strictly between 0 and 1.');
      quantiles.reportValidity();
      return;
    }
    quantiles.setCustomValidity('');
    options.quantiles = values;
    onChange();
  });
  quantiles.addEventListener('keydown', event => {
    if (event.key === 'Enter') {
      event.preventDefault();
      quantiles.blur();
    }
  });

  checkbox('Quantiles', options.showQuantiles, show => {
    options.showQuantiles = show;
    quantiles.disabled = !show;
  });
  rows.appendChild(quantiles);
  for (const key of Object.keys(TABLE_COLUMNS) as TableColumn[]) {
    checkbox(TABLE_COLUMNS[key].title, options.columns[key], show => { options.columns[key] = show; });
  }
  return control;
}

const quantilePercent = new Intl.NumberFormat('en', { style: 'percent', maximumSignificantDigits: 17 });
function quantileHeading(q: number): string {
  if (q === 0.5) return 'median';
  return q < 0.001 ? 'q=' + q : quantilePercent.format(q);
}

/** Third record-measure view mode: a per-variate summary-statistics table. */
export function renderRecordTable(hostEl: HTMLElement, measure: any, bindingName: string, options: TableDisplay): void {
  const axes = listScalarAxes(measure);
  if (axes.length === 0) {
    // Mirror the marginals/corner empty message (built as trusted markup; name escaped).
    const empty = document.createElement('div');
    empty.style.opacity = '0.5';
    empty.style.padding = '24px';
    empty.style.textAlign = 'center';
    empty.innerHTML = 'No scalar fields to plot for <strong>' + esc(bindingName) + '</strong>.';
    hostEl.appendChild(empty);
    return;
  }

  const logWeights = measure.logWeights;
  const ess = measureEss(measure, axes[0].samples.length);

  const table = document.createElement('table');
  table.style.width = '100%';
  table.style.borderCollapse = 'collapse';
  table.style.fontFamily = 'var(--vscode-editor-font-family, monospace)';
  table.style.fontSize = '0.9em';

  const thead = document.createElement('thead');
  const hrow = document.createElement('tr');
  const columns: ('variate' | TableColumn | number)[] = [
    'variate', 'mean', 'std', ...(options.showQuantiles ? options.quantiles : []), 'ess', 'rhat', 'mcse', 'histogram',
  ];
  const visibleColumns = columns.filter(c => typeof c === 'number' || c === 'variate' || options.columns[c]);
  for (const column of visibleColumns) {
    const th = document.createElement('th');
    if (typeof column === 'number') {
      th.textContent = quantileHeading(column);
      th.title = 'Quantile at probability ' + column;
    } else if (column === 'variate') {
      th.textContent = 'variate';
    } else {
      const { heading, description } = TABLE_COLUMNS[column];
      th.textContent = heading;
      if (description) th.title = description;
    }
    th.style.textAlign = column === 'variate' ? 'left' : column === 'histogram' ? 'center' : 'right';
    th.style.padding = '2px 8px';
    th.style.borderBottom = '1px solid var(--vscode-panel-border, rgba(255,255,255,0.2))';
    th.style.opacity = '0.7';
    hrow.appendChild(th);
  }
  thead.appendChild(hrow);
  table.appendChild(thead);

  const tbody = document.createElement('tbody');
  for (let i = 0; i < axes.length; i++) {
    const a = axes[i];
    const s = variateSummary(a.samples, logWeights);
    const tr = document.createElement('tr');

    // MCSE of the mean ≈ sd / √ESS (ArviZ mcse_mean). Per-variate via sd_i,
    // using the per-variate ESS from tableDiagnostics (falls back to measure-
    // level Kish ESS for IS/weighted/IID measures).
    const diag = tableDiagnostics(measure, a.label, ess);
    const mcse = (diag.ess != null && diag.ess > 0) ? s.std / Math.sqrt(diag.ess) : NaN;
    const stats = { mean: s.mean, std: s.std, ess: diag.ess, rhat: diag.rhat, mcse };
    for (const column of visibleColumns) {
      const td = document.createElement('td');
      td.style.textAlign = column === 'variate' ? 'left' : column === 'histogram' ? 'center' : 'right';
      td.style.padding = '2px 8px';
      if (column === 'histogram') {
        td.appendChild(inlineHistogramHtml(s.hist, { meanValue: s.mean, medianValue: s.quantile(0.5) }));
      } else {
        td.textContent = column === 'variate' ? a.label
          : fmt(typeof column === 'number' ? s.quantile(column) : stats[column]);
      }
      tr.appendChild(td);
    }

    tbody.appendChild(tr);
  }
  table.appendChild(tbody);

  // hostEl may have been styled as a grid/flex by a previous mode; the
  // caller (rerenderChart) already resets display/grid before calling us,
  // but set overflow so a tall table scrolls inside the pane.
  hostEl.style.overflow = 'auto';
  hostEl.appendChild(table);
}
