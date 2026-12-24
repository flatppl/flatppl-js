import { axisRange } from '../../../viewer/src/plot-axes.js';
import { axisGroup, vectorScale, isDiscrete, plotWeights } from '../../../viewer/src/render-overview.js';
import { plotBounds } from '../../../viewer/src/distribution-plots.js';
import { sampleSeries, type Series } from '../../../viewer/src/comparison-stats.js';
import { listScalarAxes } from '../../../viewer/src/util.js';
import type { Ctx } from '../../../viewer/src/types.js';
import { esc, n } from './notation.js';

// A prose reference or filtered plot should only touch the selected traces.
export function summaries(measure: any, id: string, state: any, heading: (s: string) => string = s => s) {
  const axes = listScalarAxes(measure);
  const count = measure.origin?.draw?.length ?? axes[0]?.samples.length;
  if (!count || !axes.length) throw Error('No numeric draws for this binding.');
  const weights = plotWeights(measure.logWeights);
  const context = { currentPlotBindingName: id, derivationsState: state } as Ctx;
  const stats = axes.map(axis => {
    const title = !axis.label ? id : axis.label.startsWith('[') ? id + axis.label : axis.label;
    let discrete: boolean | undefined, series: Series | undefined;
    return {
      title, count, heading: heading(title), group: axisGroup(axis), histogram: '',
      get discrete() { return discrete ??= isDiscrete(context, axis); },
      get series() {
        if (series) return series;
        if (axis.samples.length !== count) throw Error('The sample columns have different lengths.');
        return series = sampleSeries(axis.samples, weights, title, this.discrete ? 'discrete' : 'linear');
      },
    };
  });
  return { axes, count, stats, weighted: !!weights };
}

// Give the displayed components of each quantity a common horizontal scale.
type Row = { title: string; group: string; series: Series; discrete: boolean; histogram: string };
export function histograms(stats: Row[]) {
  const groups = new Map<string, typeof stats>();
  stats.forEach((row, i) => {
    const key = row.group;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key)!.push(stats[i]);
  });
  for (const rows of groups.values()) {
    const live = rows.map(r => r.series);
    const scale = vectorScale(live, rows.every(r => r.discrete));
    const [lo, hi] = plotBounds(live, [], 0, 1);
    const range = axisRange({ scale }, lo, hi, live.map(r => r.x));
    for (const row of rows) row.histogram = plot(row.series, row.title, range, scale === 'symlog');
  }
}

// Put ticks and bins on the same numeric scale. Include the extreme draws.
function plot(series: Series, title: string, range: ReturnType<typeof axisRange>, symlog: boolean) {
  const xs = series.x, { min, max, inverse, forward, lo: a, hi: b } = range;
  const span = max - min;
  const power = 10 ** Math.floor(Math.log10(span / 3));
  const step = [1, 2, 2.5, 5, 10].map((v) => v * power).find((v) => v >= span / 4.5) || power * 10;
  const w = 184,
    x0 = 22,
    y0 = 46,
    scale = (x: any) => x0 + ((x - min) * w) / span;
  const ticks = [];
  for (let i = 0; i < 6; i++) {
    const t = (Math.ceil(min / step) + i) * step;
    if (t > max) break;
    const at = scale(t).toFixed(2);
    ticks.push('<path d="M' + at + ' ' + y0 + 'v4"/><text x="' + at + '" y="63">' + n(inverse(t)) + '</text>');
  }
  const bins = Array(40).fill(0);
  for (let i = 0; i < xs.length; i++)
    bins[Math.min(39, Math.max(0, Math.floor(((forward(xs[i]) - min) * 40) / span)))] += series.weight(i);
  const peak = Math.max(...bins);
  const bars = bins
    .map((f, i) => {
      const h = (f / peak) * 42;
      return (
        '<rect x="' +
        (x0 + (i * w) / 40).toFixed(2) +
        '" y="' +
        (y0 - h).toFixed(2) +
        '" width="4.15" height="' +
        h.toFixed(2) +
        '"/>'
      );
    })
    .join('');
  return (
    '<svg class="nb-hist" viewBox="0 0 228 68" role="img" aria-label="' +
    esc(title) +
    (symlog ? ' histogram on a symmetric log axis from ' : ' histogram from ') +
    n(a) +
    ' to ' +
    n(b) +
    '">' +
    bars +
    '<path d="M' +
    x0 +
    ' ' +
    y0 +
    'h' +
    w +
    '"/>' +
    ticks.join('') +
    '</svg>'
  );
}
