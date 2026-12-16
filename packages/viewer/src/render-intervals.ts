// Pointwise intervals across the index of a vector-valued variate.
import { valueScales, axisLimits, axisLabel, axisRange } from './plot-axes.js';
import { esc, formatScalar } from './util.js';
import { sampleSeries } from './comparison-stats.js';
import { plotWeights } from './render-overview.js';
import { LIGHT_PALETTE, plotInk } from './palette.js';
import type { Ctx, VectorDisplay } from './types';

type Summary = { median: number; mean: number; sd: number; quantile: (p: number) => number };
type VectorSource = () => Promise<any>;
export type IntervalCurve = { name: string } & (
  { summaries: (Summary | null)[] } | { values: number[] }
);
export const defaultVectorDisplay: VectorDisplay = {
  style: 'auto', median: true, mean: false, interval: true, deviation: false, percent: 90, multiplier: 1,
};

/** Both fitted and sampled curves can use the original measurements.
 * Discover numeric vectors and scalar table columns without loading the data. */
export function fixedVectors(ctx: Ctx, includeScalars = false) {
  const vectors = new Map<string, () => number[]>();
  const state = ctx.derivationsState;
  if (!state || !ctx.currentBindings) return vectors;
  function add(name: string, resolve: () => any) {
    vectors.set(name, () => {
      const values = FlatPPLEngine.orchestrator.valueToPlain(resolve());
      if (!Array.isArray(values)) throw new Error('No fixed vector value for ' + name + '.');
      return values;
    });
  }
  for (const name of ctx.currentBindings.keys()) {
    const binding = state.bindings.get(name);
    if (binding?.phase !== 'fixed') continue;
    const type = binding.inferredType;
    if (type?.kind === 'array' && type.rank === 1 && ['real', 'integer'].includes(type.elem?.prim)) {
      add(name, () => state.fixedValues.get(name));
    } else if (includeScalars && type?.kind === 'scalar' && ['real', 'integer'].includes(type.prim)) {
      vectors.set(name, () => [state.fixedValues.get(name)]);
    } else if (type?.kind === 'table') {
      for (const [key, column] of Object.entries<any>(type.columns)) {
        if (column.kind === 'scalar' && ['real', 'integer'].includes(column.prim)) {
          add(name + '.' + key, () => state.fixedValues.get(name).columns[key]);
        }
      }
    }
  }
  return vectors;
}

/** Find vector cells in the sampled value without treating matrix or tuple
 *  components as an ordered vector. Keep the enclosing measure's weights. */
export function vectorFields(measure: any, bindingName: string, includeScalars = false): Map<string, VectorSource> {
  const sources = new Map<string, VectorSource>();
  function visit(m: any, name: string) {
    if (m?.fields) {
      for (const [field, child] of Object.entries(m.fields)) visit(child, name ? name + '.' + field : field);
    } else if (m?.elems) {
      m.elems.forEach((child: any, i: number) => visit(child, name + '[' + (i + 1) + ']'));
    } else if ((m?.dims?.length === 1 || (includeScalars && !m?.dims?.length))
        && m?.samples instanceof Float64Array && !m.imag && !m.value?.im) {
      sources.set(name || bindingName, async () => ({ ...m, logWeights: measure.logWeights ?? m.logWeights }));
    }
  }
  visit(measure, '');
  return sources;
}

/** Summarize each vector entry across the same retained atoms (§06).
 *  A non-finite value with positive mass leaves a gap at that index. */
export function vectorSummaries(m: any, discrete = false): (Summary | null)[] {
  const width = m.dims?.[0];
  if (m.dims?.length !== 1 || !width || !m.samples?.length) return [];
  const count = m.samples.length / width;
  const lw = m.logWeights;
  if (lw && !lw.some(Number.isFinite)) return [];
  const weights = plotWeights(lw);
  const summaries: (Summary | null)[] = [];
  for (let j = 0; j < width; j++) {
    const column = new Float64Array(count);
    for (let i = 0; i < count; i++) {
      if (weights?.[i] !== 0) column[i] = m.samples[i * width + j];
    }
    if (!column.every(Number.isFinite)) {
      summaries.push(null);
      continue;
    }
    const { mean, sd, q } = sampleSeries(column, weights, String(j + 1), discrete ? 'discrete' : 'linear');
    summaries.push({ mean, sd, median: q(0.5), quantile: q });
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
    const levels = opts.quantiles;
    if (levels) {
      // Pair the outer quantiles first, then draw nested bands. An odd level is a line.
      for (let i = 0, j = levels.length - 1; i <= j; i++, j--) {
        const lo = levels[i], hi = levels[j];
        if (lo === hi) {
          if (lo !== 0.5 || !opts.median) lines.push({ name: 'Q' + lo, color, dashed: true,
            values: summaries.map(s => s && s.quantile(lo)) });
        } else bands.push({ name: 'Q' + lo + '–Q' + hi, color, dashed: false,
          values: summaries.map(s => s && [s.quantile(lo), s.quantile(hi)]) });
      }
    } else {
      const tail = (100 - opts.percent) / 200;
      bands.push({ name: opts.percent + '% pointwise interval', color, dashed: false,
        values: summaries.map(s => s && [s.quantile(tail), s.quantile(1 - tail)]) });
    }
  }
  if (opts.deviation) {
    bands.push({ name: 'Mean ± ' + opts.multiplier + ' SD', color: fg, dashed: true,
      values: summaries.map(s => s && [s.mean - opts.multiplier * s.sd, s.mean + opts.multiplier * s.sd]) });
  }
  return { lines, bands };
}

/** The lower edge and interval width stack across zero as well as within a sign. */
export function renderVectorIntervals(ctx: Ctx, host: HTMLElement, curves: IntervalCurve[], opts: VectorDisplay,
  observed?: number[]): void {
  host.replaceChildren();
  if (!curves.length) {
    host.textContent = 'Select one or more curves.';
    return;
  }
  const fg = getComputedStyle(document.body).color;
  const lines: Line[] = [], bands: Band[] = [];
  let length = 0;
  for (const [i, curve] of curves.entries()) {
    const color = i === 0 ? plotInk(ctx).distribution : i === 1 ? plotInk(ctx).quantile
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
  const yAxis = opts.yAxis ?? { scale: 'identity' };
  const scale = valueScales[yAxis.scale];
  const project = (v: number | null) => {
    if (v === null) return null;
    const coord = scale.forward(v);
    return Number.isFinite(coord) ? coord : null;
  };
  // Consecutive indices need not be neighbours in the model. Separate short
  // vectors into points. Keep dense curves readable with a continuous ribbon.
  const points = opts.style === 'points' || (opts.style === 'auto' && length <= 20);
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
    if (points) {
      // A gap separates each pair of endpoints, including across zero.
      const data = bounds.flatMap((pair, i) => pair ? [[i, pair[0]], [i, pair[1]], null] : []);
      series.push({ type: 'line', name: band.name, symbol: 'rect', symbolSize: [10, 2],
        itemStyle: { color: band.color }, data,
        lineStyle: { color: band.color, type: band.dashed ? 'dashed' : 'solid', width: 2, opacity: 0.75 } });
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
    const isolated = points || data.length === 1;
    series.push({ type: 'line', name: line.name, symbol: isolated ? (line.dashed ? 'diamond' : 'circle') : 'none',
      symbolSize: 8, itemStyle: { color: line.color },
      lineStyle: { color: line.color, type: line.dashed ? 'dashed' : 'solid', width: isolated ? 0 : 2 }, data });
  }
  if (observed) {
    const color = plotInk(ctx).quantile;
    series.push({ type: 'scatter', name: 'Observed', symbol: 'diamond', symbolSize: length > 80 ? 6 : 14, z: 5,
      itemStyle: { color: 'transparent', borderColor: color, borderWidth: 2, opacity: 1 }, data: observed.map((x, i) => [i, project(x)]) });
  }
  if (!visible) {
    host.textContent = 'No finite values on the ' + scale.label + ' scale.';
    return;
  }
  const axis = { axisLine: { lineStyle: { color: fg, opacity: 0.45 } }, axisLabel: { color: fg, hideOverlap: true } };
  const x = opts.xAxis;
  const indexed = x && (x.scale !== 'identity' || x.min != null || x.max != null);
  const pad = points || length === 1 ? 0.5 : 0;
  const range = indexed ? axisRange(x, 1 - pad, length + pad, []) : null;
  const ticks: number[] = [];
  if (range) {
    // A logarithmic tick like 1.995 would imply a fractional component.
    const lo = range.forward(Math.max(1, Math.ceil(range.lo)));
    const hi = range.forward(Math.min(length, Math.floor(range.hi)));
    if (hi >= lo) for (let i = 0; i <= 12; i++) {
      const tick = range.forward(Math.round(range.inverse(lo + (hi - lo) * i / 12)));
      if (tick !== ticks[ticks.length - 1]) ticks.push(tick);
    }
    // Default category coordinates are zero-based. Numeric axes and typed
    // limits use the one-based indices shown to the user.
    for (const trace of series) trace.data = trace.data.map((v: number | number[] | null, i: number) => {
      if (v == null) return null;
      const [index, y] = Array.isArray(v) ? v : [i, v];
      return [range.forward(index + 1), y];
    });
  }
  const name = curves.length === 1 && !observed ? curves[0].name : '';
  const legend = [...lines.map(l => ({ name: l.name, icon: points ? (l.dashed ? 'diamond' : 'circle') : 'roundRect' })),
    ...bands.map(b => ({ name: b.name, icon: 'rect' }))];
  if (observed) legend.unshift({ name: 'Observed', icon: 'diamond' });
  ctx.plotEchart = echarts.init(host);
  ctx.plotEchart.setOption({
    animation: false, textStyle: { color: fg },
    grid: { containLabel: true, top: 31, left: 8, right: 12, bottom: 5 },
    legend: { type: 'scroll', data: legend, top: 0, left: 'center', itemWidth: 13, itemHeight: 8,
      formatter: (label: string) => name && label === legend[0]?.name ? name + ' · ' + label : label,
      textStyle: { color: fg, fontSize: 11 }, selectedMode: false },
    xAxis: range ? { ...axis, type: 'value', min: range.min, max: range.max, scale: true,
      axisTick: { customValues: ticks }, axisLine: { ...axis.axisLine, onZero: false },
      axisLabel: { ...axis.axisLabel, customValues: ticks, formatter: (v: number) => String(Math.round(range.inverse(v))) },
      splitLine: { show: false } }
      : { ...axis, type: 'category', boundaryGap: points || length === 1, axisTick: { alignWithLabel: true },
      data: Array.from({ length }, (_, i) => i + 1) },
    yAxis: { ...axis, type: 'value', scale: true, ...axisLimits(yAxis),
      axisLabel: { ...axis.axisLabel, formatter: axisLabel(yAxis) }, splitLine: { lineStyle: { color: fg, opacity: 0.12 } } },
    tooltip: { trigger: 'axis', appendTo: document.body, axisPointer: { snap: true }, formatter: (items: any[]) => {
      const pos = Number(items[0]?.axisValue);
      const i = (range ? Math.round(range.inverse(pos)) : pos) - 1;
      const rows = [];
      if (observed && Number.isFinite(observed[i])) rows.push('Observed  ' + formatScalar(observed[i]));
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
  });
}
