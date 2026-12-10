// Pointwise intervals across the index of a vector-valued variate.
import { esc, formatScalar } from './util.js';
import { colorForBinding, LIGHT_PALETTE } from './palette.js';
import type { Ctx, VectorDisplay } from './types';

type Summary = { median: number; mean: number; sd: number; quantile: (p: number) => number };
type VectorSource = () => Promise<any>;
export type IntervalCurve = { name: string } & (
  { summaries: (Summary | null)[] } | { values: number[] }
);
export const defaultVectorDisplay: VectorDisplay = {
  median: true, mean: false, interval: true, deviation: false, percent: 90, multiplier: 1, yScale: 'identity',
};

// Coordinates use the selected scale. Ticks and summaries use the model's units.
export const valueScales = {
  identity: { label: 'Identity', forward: (x: number) => x, inverse: (v: number) => v },
  log: { label: 'Log (base 10)', forward: Math.log10, inverse: (v: number) => 10 ** v },
  sqrt: { label: 'Square root', forward: Math.sqrt, inverse: (v: number) => v >= 0 ? v * v : NaN },
  symlog: { label: 'Symmetric log', forward: (x: number) => Math.sign(x) * Math.log1p(Math.abs(x)),
    inverse: (v: number) => Math.sign(v) * Math.expm1(Math.abs(v)) },
  logit: { label: 'Logit', forward: (x: number) => Math.log(x) - Math.log1p(-x),
    inverse: (v: number) => 1 / (1 + Math.exp(-v)) },
};

/** Find vector cells in the sampled value without treating matrix or tuple
 *  components as an ordered vector. Keep the enclosing measure's weights. */
export function vectorFields(measure: any, bindingName: string): Map<string, VectorSource> {
  const sources = new Map<string, VectorSource>();
  function visit(m: any, name: string) {
    if (m?.fields) {
      for (const [field, child] of Object.entries(m.fields)) visit(child, name ? name + '.' + field : field);
    } else if (m?.elems) {
      m.elems.forEach((child: any, i: number) => visit(child, name + '[' + (i + 1) + ']'));
    } else if (m?.dims?.length === 1 && m.samples instanceof Float64Array && !m.imag && !m.value?.im) {
      sources.set(name || bindingName, async () => ({ ...m, logWeights: measure.logWeights ?? m.logWeights }));
    }
  }
  visit(measure, '');
  return sources;
}

/** Summarize each vector entry across the same retained atoms (§06).
 *  A non-finite value with positive mass leaves a gap at that index. */
export function vectorSummaries(m: any): (Summary | null)[] {
  const width = m.dims?.[0];
  if (m.dims?.length !== 1 || !width || !m.samples?.length) return [];
  const count = m.samples.length / width;
  const h = FlatPPLEngine.histogram;
  const lw = m.logWeights;
  if (lw && !lw.some(Number.isFinite)) return [];
  const weights = lw && !lw.every((x: number) => x === lw[0]) ? h.normaliseWeights(lw) : null;
  // Keep the pairing between an atom and its weight when sorting each column.
  const order = weights ? Array.from({ length: count }, (_, i) => i).filter(i => weights[i] > 0) : [];
  const summaries: (Summary | null)[] = [];
  for (let j = 0; j < width; j++) {
    const column = new Float64Array(weights ? order.length : count);
    const sortedWeights = weights ? new Float64Array(order.length) : null;
    if (sortedWeights) {
      order.sort((a, b) => m.samples[a * width + j] - m.samples[b * width + j]);
      for (let k = 0; k < order.length; k++) {
        column[k] = m.samples[order[k] * width + j];
        sortedWeights[k] = weights[order[k]];
      }
    } else {
      for (let i = 0; i < count; i++) column[i] = m.samples[i * width + j];
      column.sort();
    }
    if (!column.every(Number.isFinite)) {
      summaries.push(null);
      continue;
    }
    const quantile = (p: number) => sortedWeights ? h.weightedQuantileSorted(column, sortedWeights, p) : h.quantileSorted(column, p);
    const moments = sortedWeights ? h.weightedMeanSd(column, sortedWeights) : h.meanSd(column);
    summaries.push({ ...moments, median: quantile(0.5), quantile });
  }
  return summaries;
}

type Line = { name: string; color: string; values: (number | null)[]; dashed: boolean };
type Band = { name: string; color: string; values: ([number, number] | null)[]; dashed: boolean };

export function vectorPlotData(summaries: (Summary | null)[], opts: VectorDisplay, color: string, fg: string) {
  const lines: Line[] = [], bands: Band[] = [];
  if (opts.median) lines.push({ name: 'Median', color, dashed: false, values: summaries.map(s => s && s.median) });
  if (opts.mean) lines.push({ name: 'Mean', color: fg, dashed: true, values: summaries.map(s => s && s.mean) });
  if (opts.interval) {
    const tail = (100 - opts.percent) / 200;
    bands.push({ name: opts.percent + '% pointwise interval', color, dashed: false,
      values: summaries.map(s => s && [s.quantile(tail), s.quantile(1 - tail)]) });
  }
  if (opts.deviation) {
    bands.push({ name: 'Mean ± ' + opts.multiplier + ' SD', color: fg, dashed: true,
      values: summaries.map(s => s && [s.mean - opts.multiplier * s.sd, s.mean + opts.multiplier * s.sd]) });
  }
  return { lines, bands };
}

/** The lower edge and interval width stack across zero as well as within a sign. */
export function renderVectorIntervals(ctx: Ctx, host: HTMLElement, curves: IntervalCurve[], opts: VectorDisplay): void {
  host.replaceChildren();
  if (!curves.length) {
    host.textContent = 'Select one or more curves.';
    return;
  }
  const fg = getComputedStyle(document.body).color;
  const lines: Line[] = [], bands: Band[] = [];
  let length = 0;
  for (const [i, curve] of curves.entries()) {
    const color = i === 0 ? colorForBinding(ctx, curve.name)
      : `hsl(${(205 + i * 137) % 360}, 65%, ${ctx.PALETTE === LIGHT_PALETTE ? 38 : 65}%)`;
    if ('values' in curve) {
      length = Math.max(length, curve.values.length);
      lines.push({ name: curve.name, color, dashed: true, values: curve.values });
      continue;
    }
    length = Math.max(length, curve.summaries.length);
    const single = curves.length === 1;
    const plot = vectorPlotData(curve.summaries, opts, color, single ? fg : color);
    for (const trace of [...plot.lines, ...plot.bands]) {
      if (!single) trace.name = curve.name + ' · ' + trace.name;
    }
    lines.push(...plot.lines);
    bands.push(...plot.bands);
  }
  if (!lines.length && !bands.length) {
    host.textContent = 'Select a line or band under Show.';
    return;
  }
  const series: any[] = [];
  const scale = valueScales[opts.yScale];
  const project = (v: number | null) => {
    if (v === null) return null;
    const coord = scale.forward(v);
    return Number.isFinite(coord) ? coord : null;
  };
  let visible = false;
  for (const band of bands) {
    const bounds = band.values.map(v => {
      if (!v) return null;
      const lo = project(v[0]), hi = project(v[1]);
      return lo !== null && hi !== null ? [lo, hi] : null;
    });
    visible ||= bounds.some(Boolean);
    if (band.values.length === 1) {
      // An area has no width at a single index. Plot both endpoints at
      // the same x coordinate so the interval remains visible and sets the y extent.
      const boundsAtIndex = bounds[0];
      series.push({ type: 'line', name: band.name, symbol: 'none',
        lineStyle: { color: band.color, type: band.dashed ? 'dashed' : 'solid', width: 2 },
        itemStyle: { color: band.color },
        data: boundsAtIndex ? boundsAtIndex.map(value => [0, value]) : [] });
      continue;
    }
    const edge = band.dashed ? { color: band.color, type: 'dashed', width: 1, opacity: 0.6 } : { opacity: 0 };
    series.push({ type: 'line', stack: band.name, stackStrategy: 'all', symbol: 'none', silent: true,
      lineStyle: edge, data: bounds.map(v => v && v[0]) });
    series.push({ type: 'line', name: band.name, stack: band.name, stackStrategy: 'all', symbol: 'none',
      lineStyle: edge, itemStyle: { color: band.color }, areaStyle: { color: band.color, opacity: band.dashed ? 0.12 : 0.28 },
      data: bounds.map(v => v && v[1] - v[0]) });
  }
  for (const line of lines) {
    const data = line.values.map(project);
    visible ||= data.some(v => v !== null);
    series.push({ type: 'line', name: line.name, symbol: line.values.length === 1 ? 'circle' : 'none',
      itemStyle: { color: line.color }, lineStyle: { color: line.color, type: line.dashed ? 'dashed' : 'solid', width: 2 }, data });
  }
  if (!visible) {
    host.textContent = 'No finite values on the ' + scale.label + ' scale.';
    return;
  }
  const axis = { axisLine: { lineStyle: { color: fg, opacity: 0.45 } }, axisLabel: { color: fg, hideOverlap: true } };
  const full = { grid: { top: 32, left: 8, right: 12, bottom: 28 }, legend: { show: true, orient: 'horizontal', left: 'center', top: 0 },
    xAxis: { name: 'Index' }, yAxis: { splitNumber: 5 } };
  const compact = { grid: { top: 6, left: 4, right: 168, bottom: 2 },
    legend: { show: true, orient: 'vertical', left: 'right', top: 'middle', textStyle: { width: 130, overflow: 'truncate' } },
    xAxis: { name: '' }, yAxis: { splitNumber: 2 } };
  echarts.init(host).setOption({
    animation: false, textStyle: { color: fg },
    grid: { containLabel: true },
    legend: { type: 'scroll', data: [...lines.map(l => l.name), ...bands.map(b => ({ name: b.name, icon: 'rect' }))],
      itemWidth: 14, itemHeight: 8, textStyle: { color: fg, fontSize: 11 }, selectedMode: false },
    xAxis: { ...axis, type: 'category', name: 'Index', nameLocation: 'middle', nameGap: 28, boundaryGap: false,
      data: Array.from({ length }, (_, i) => i + 1) },
    yAxis: { ...axis, type: 'value', scale: true,
      axisLabel: { ...axis.axisLabel, formatter: (v: number) => {
        const x = scale.inverse(v);
        return Number.isFinite(x) ? formatScalar(x) : '';
      } }, splitLine: { lineStyle: { color: fg, opacity: 0.12 } } },
    tooltip: { trigger: 'axis', appendTo: document.body, formatter: (items: any[]) => {
      const i = Number(items[0]?.axisValue) - 1;
      const rows = [];
      for (const line of lines) {
        const value = line.values[i] ?? null;
        if (project(value) !== null) rows.push(line.name + '  ' + formatScalar(value));
      }
      for (const band of bands) {
        const pair = band.values[i];
        if (pair?.every(value => project(value) !== null)) rows.push(band.name + '  ' + pair.map(formatScalar).join(' to '));
      }
      const label = curves.length === 1 ? `${curves[0].name}[${i + 1}]` : 'Index ' + (i + 1);
      return rows.length ? [label, ...rows].map(esc).join('<br>') : '';
    } },
    series,
    media: [
      { query: { maxHeight: 135 }, option: compact },
      { query: { maxHeight: 135, maxWidth: 365 }, option: { grid: { right: 8 }, legend: { show: false } } },
      { option: full },
    ],
  });
}
