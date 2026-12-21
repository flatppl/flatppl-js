// Click a plot for Single. The checkboxes choose marginals and the x/y pair in click order.
import type { Ctx } from './types';
import { hasRows, listScalarAxes } from './util.js';
import { axisOptions, axisRange, type AxisMenu, type AxisOptions } from './plot-axes.js';
import { fmt, inlinePlots, quickBounds } from './distribution-plots.js';
import { sampleSeries, type Series } from './comparison-stats.js';
import { plotLevels } from './plot-levels.js';

export type Axis = ReturnType<typeof listScalarAxes>[number];

export function axisGroup(axis: Axis) {
  const name = axis.label.replace(/\[\d+\]$/, '');
  return name === axis.label ? axis.key : name;
}

// A linear shared axis can collapse count rows with very different spreads.
export function vectorScale(live: Series[], counts: boolean): AxisOptions['scale'] {
  const spans = counts ? live.map(a => a.q(0.95) - a.q(0.05)).filter(d => d > 0) : [];
  return spans.length > 1 && Math.max(...spans) > 100 * Math.min(...spans) ? 'symlog' : 'identity';
}

export function plotWeights(logs?: Float64Array | null): Float64Array | null {
  if (!logs?.length) return null;
  if (!logs.some(Number.isFinite)) throw Error('No positive sample weights.');
  return logs.every(w => w === logs[0]) ? null : FlatPPLEngine.histogram.normaliseWeights(logs);
}

// Use actual atoms for discrete plots. A large gap between counts needs no empty bins.
export function atomBars(series: Series) {
  const values = new Map<number, number>();
  series.x.forEach((v, i) => values.set(v, (values.get(v) ?? 0) + series.weight(i)));
  return [...values].filter(([, p]) => p > 0);
}

export function isDiscrete(ctx: Ctx, axis: Axis) {
  const name = axis.key.split('[')[0] || ctx.currentPlotBindingName || '';
  const type = ctx.derivationsState?.bindings?.get(name)?.inferredType;
  return !!ctx.derivationsState?.discrete?.[name] || (type?.elem ?? type)?.prim === 'integer'
    || axis.samples.length > 0 && axis.samples.every(Number.isSafeInteger);
}

// Label ticks in the same data coordinates as the marks, including any padding.
export function overviewScale(lo: number, hi: number, discrete = false, inverse?: (x: number) => number, logCounts = false) {
  const span = hi - lo;
  const unit = 10 ** Math.floor(Math.log10(span / 5));
  const nice = [1, 2, 2.5, 5, 10].map(k => k * unit);
  const step = nice.find(k => k >= span / 5 && (!discrete || Number.isInteger(k))) ?? (discrete ? 1 : unit * 10);
  const inset = discrete ? 0 : 0.035 * span;
  const first = Math.ceil((lo + inset) / step);
  const ticks: number[] = [];
  for (let i = 0; i < 5; i++) {
    const v = (first + i) * step;
    if (v > hi - inset) break;
    ticks.push(v);
  }
  const label = (v: number) => {
    if (inverse) return fmt(inverse(v));
    const digits = Math.max(3, Math.min(16, 3 + Math.floor(Math.log10(Math.abs(v) / step))));
    const n = +v.toPrecision(digits);
    return String(n).length > 8 ? n.toExponential() : String(n);
  };
  if (logCounts && lo <= 0 && hi > Math.log1p(100)) {
    // Label whole counts in data units at powers of ten, including zero.
    const last = Math.floor(Math.log10(Math.expm1(hi)));
    ticks.length = 0;
    ticks.push(0);
    for (let power = 1; power <= last; power += Math.ceil(last / 4)) {
      ticks.push(Math.log1p(10 ** power));
    }
  }
  const maxTicks = logCounts ? 5 : Math.max(2, Math.floor(21 / Math.max(...ticks.map(v => label(v).length))));
  if (ticks.length > maxTicks) ticks.splice(1, ticks.length - 2);
  return '<span class="plot-scale">' + ticks.map(v => {
    const x = 100 * (v - lo) / span;
    const text = label(v);
    return `<span style="left:${x}%"><span style="left:clamp(${-x}cqi, -50%, ${100 - x}cqi - 100%)">${text}</span></span>`;
  }).join('') + '</span>';
}

function atomPlot(a: Series, qs: number[], range: ReturnType<typeof axisRange>) {
  // Counts closer than a display bin share a bar. Sum their probabilities
  // before scaling the heights so overprinting cannot hide a mode.
  const pos = (x: number) => 100 * (range.edge(x) - range.min) / (range.max - range.min);
  const bins = new Map<number, { lo: number; hi: number; mass: number }>();
  a.x.forEach((v, i) => {
    const x = pos(v);
    if (x < 0 || x > 100) return;
    const index = Math.min(99, Math.floor(x));
    const bin = bins.get(index) ?? { lo: v, hi: v, mass: 0 };
    bin.hi = v;
    bin.mass += a.weight(i);
    bins.set(index, bin);
  });
  const peak = Math.max(...Array.from(bins.values(), b => b.mass));
  const shape = Array.from(bins, ([i, { lo, hi, mass }]) => {
    const single = lo === hi;
    const x = single ? pos(lo) : i + 0.5;
    const width = single ? Math.max(1, pos(lo + 0.375) - pos(lo - 0.375)) : 1;
    const label = single ? lo : lo + '–' + hi;
    return `<span style="left:${x}%;width:${width}%;height:${100 * mass / peak}%" title="${label} · ${fmt(mass)}"></span>`;
  }).join('');
  const marks = qs.map(p => `<i class="${p === 0.5 ? 'median' : 'tick'}" style="left:${pos(a.q(p))}%"></i>`).join('');
  return `<div class="cp-forest plot-atoms">${shape}${marks}</div>`;
}

export function renderOverview(ctx: Ctx, host: HTMLElement, axes: Axis[], measure: any,
  open: (mode: 'density' | 'scatter' | 'marginals', key?: string) => void, editor?: AxisMenu) {
  const { quantiles, quick, full } = plotLevels(ctx);
  const table = document.createElement('table');
  table.className = 'cp-stat plot-overview';
  const head = document.createElement('thead');
  const top = document.createElement('tr');
  const stats = ['Mean', 'SD', ...quantiles.map(p => 'Q' + p)];
  for (const title of ['Quantity', 'Plot', ...stats]) {
    const th = document.createElement('th');
    th.textContent = title;
    top.appendChild(th);
  }
  head.appendChild(top);
  table.appendChild(head);
  const body = document.createElement('tbody');
  const chosen = new Set(ctx.recordSelection?.checked);
  const checks: { input: HTMLInputElement; keys: string[] }[] = [];
  const hint = document.createElement('div');
  hint.className = 'plot-hint';
  const status = document.createElement('span');
  status.setAttribute('role', 'status');
  hint.appendChild(status);
  function action(label: string, run: () => void) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = label;
    button.addEventListener('click', run);
    hint.appendChild(button);
    return button;
  }
  const marginals = action('Marginals', () => open('marginals'));
  const scatter = action('Scatter', () => open('scatter'));
  const all = action('Select all', () => {
    axes.forEach(a => chosen.add(a.key));
    update();
  });
  const clear = action('Clear', () => { chosen.clear(); update(); });
  function update() {
    if (ctx.recordSelection) ctx.recordSelection.checked = [...chosen];
    for (const { input, keys } of checks) {
      const n = keys.reduce((count, key) => count + Number(chosen.has(key)), 0);
      input.checked = n === keys.length;
      input.indeterminate = n > 0 && n < keys.length;
    }
    status.textContent = axes.length === 1 ? 'Open the plot to see the full distribution.'
      : chosen.size ? chosen.size + ' selected' : 'Tick rows for Marginals or Table. Select two for Scatter.';
    clear.hidden = marginals.hidden = !chosen.size;
    all.hidden = chosen.size === axes.length || axes.length === 1;
    scatter.hidden = chosen.size !== 2;
  }
  function checkbox(label: string, keys: string[]) {
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.setAttribute('aria-label', label);
    input.addEventListener('change', () => {
      for (const key of keys) {
        if (input.checked) chosen.add(key);
        else chosen.delete(key);
      }
      update();
    });
    checks.push({ input, keys });
    return input;
  }
  // Keep the selection actions within reach while scrolling long vectors.
  const scroller = document.createElement('div');
  scroller.style.overflow = 'auto';
  scroller.appendChild(table);
  host.style.display = 'flex';
  host.style.flexDirection = 'column';
  host.append(hint, scroller);
  const weights = plotWeights(measure.logWeights);
  const groups = new Map<string, Axis[]>();
  for (const axis of axes) {
    const key = axisGroup(axis);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key)!.push(axis);
  }
  const entries: [string, AxisOptions][] = [];
  for (const [prefix, group] of groups) {
    const vector = group.length > 1;
    const caption = prefix || ctx.currentPlotBindingName || 'Vector';
    const discrete = group.map(axis => isDiscrete(ctx, axis));
    const data = group.map((axis, i) => axis.samples.length && axis.samples.every((x,j) => weights?.[j] === 0 || Number.isFinite(x))
      ? sampleSeries(axis.samples, weights, axis.label, discrete[i] ? 'discrete' : 'linear') : null);
    const live = data.filter((a): a is Series => a !== null);
    const counts = discrete.every(Boolean);
    let plotAt: (i: number) => string = () => 'No positive values';
    let crowded = false;
    const charts: HTMLButtonElement[] = [];
    const axis = vector ? axisOptions(ctx, 'vector', prefix, vectorScale(live, counts))
      : axisOptions(ctx, 'value', group[0].key);
    entries.push([caption, axis]);
    if (live.length && (axis.scale !== 'log' || live.some(a => a.q(1) > 0))) {
      const atoms = counts && quick === 'violin';
      const entire = full || hasRows(ctx, measure);
      const [lo, hi] = atoms ? [Math.min(...live.map(a => a.q(0))) - 0.5, Math.max(...live.map(a => a.q(1))) + 0.5]
        : quickBounds(live, quick, quantiles, entire);
      const range = axisRange(axis, lo, hi, live.map(a => a.x));
      const ticks = (r: typeof range) => overviewScale(r.min, r.max, counts && axis.scale === 'identity',
        axis.scale === 'identity' ? undefined : r.inverse,
        counts && axis.scale === 'symlog' && r.lo >= -0.5);
      const sharedTicks = ticks(range);
      if (vector && quick === 'violin' && !counts) {
        // Below a tenth of the minimum plot width, the median and its halo
        // can hide almost the entire violin. Explicit bounds take priority.
        crowded = axis.min == null && axis.max == null && live.some(a => {
          const span = range.edge(a.q(0.9975)) - range.edge(a.q(0.0025));
          return span > 0 && span < (range.max - range.min) / 10;
        });
        plotAt = i => {
          const a = data[i]!;
          if (axis.scale === 'log' && a.q(1) <= 0) return 'No positive values';
          let row = range;
          if (crowded && !axis.shared) {
            const [low, high] = quickBounds([a], quick, quantiles, entire);
            row = axisRange(axis, low, high, [a.x]);
          }
          // Normalise height per component even when the value axis is
          // shared. Compare still uses one density scale across models.
          const plot = inlinePlots({ data: [a], live: [a], cfg: {} }, quick, quantiles, undefined, entire, row).plots[0];
          return plot + (row === range ? sharedTicks : ticks(row));
        };
      } else {
        const plots = atoms ? data.map(a => a ? atomPlot(a, quantiles, range) : '')
          : inlinePlots({ data, live, cfg: {} }, quick, quantiles, undefined, entire, range).plots;
        plotAt = i => plots[i] + sharedTicks;
      }
    }
    if (vector) {
      const groupHead = document.createElement('tr');
      groupHead.className = 'plot-group';
      const heading = document.createElement('th');
      const groupName = document.createElement('span');
      groupName.textContent = groupName.title = caption;
      heading.append(checkbox('Select all ' + caption, group.map(a => a.key)), groupName);
      const scaleLabel = document.createElement('th');
      const sharedLabel = axis.scale === 'symlog' ? 'Shared symmetric log' : 'Shared scale';
      if (crowded) {
        const toggle = document.createElement('button');
        toggle.type = 'button';
        function syncLabel() {
          toggle.textContent = (axis.shared ? sharedLabel : 'Per-row scales') + ' ⇄';
          toggle.title = (axis.shared ? 'Use separate scales for ' : 'Use a shared scale for ') + caption;
          toggle.setAttribute('aria-label', toggle.title);
        }
        toggle.addEventListener('click', () => {
          axis.shared = !axis.shared;
          syncLabel();
          charts.forEach((chart, i) => { chart.innerHTML = plotAt(i); });
        });
        syncLabel();
        scaleLabel.appendChild(toggle);
      } else scaleLabel.textContent = sharedLabel;
      const note = document.createElement('th');
      note.colSpan = stats.length;
      note.textContent = group.length + ' entries';
      groupHead.append(heading, scaleLabel, note);
      body.appendChild(groupHead);
    }
    group.forEach((axis, i) => {
      const row = document.createElement('tr');
      if (vector && i === group.length - 1) row.className = 'plot-group-end';
      const label = document.createElement('td');
      const name = document.createElement('button');
      if (vector && prefix) {
        const base = document.createElement('span');
        base.textContent = prefix;
        const index = document.createElement('span');
        index.textContent = axis.label.slice(prefix.length);
        name.className = 'plot-element';
        name.append(base, index);
      } else name.textContent = axis.label;
      name.title = 'Open ' + axis.label;
      name.addEventListener('click', () => open('density', axis.key));
      if (axes.length > 1) label.appendChild(checkbox('Select ' + axis.label, [axis.key]));
      label.appendChild(name);
      row.appendChild(label);
      const chart = document.createElement('td');
      const a = data[i];
      if (a) {
        const button = document.createElement('button');
        button.setAttribute('aria-label', 'Open distribution of ' + axis.label);
        charts[i] = button;
        button.innerHTML = plotAt(i);
        button.addEventListener('click', () => open('density', axis.key));
        chart.appendChild(button);
      } else chart.textContent = 'No finite series';
      row.appendChild(chart);
      const values = a && [a.mean, a.sd, ...quantiles.map(p => a.q(p))];
      for (const [j, title] of stats.entries()) {
        const value = document.createElement('td');
        value.setAttribute('data-stat', title);
        value.textContent = values ? fmt(values[j]) : '—';
        if (title === 'Q0.5') value.className = 'plot-median';
        row.appendChild(value);
      }
      body.appendChild(row);
    });
  }
  editor?.set(entries, 'quantity');
  table.appendChild(body);
  update();
}
