import { axisRange } from '../../../viewer/src/plot-axes.js';
import { axisGroup, vectorScale } from '../../../viewer/src/render-overview.js';
import { plotBounds } from '../../../viewer/src/distribution-plots.js';
import type { Series } from '../../../viewer/src/comparison-stats';
import { esc, n } from './notation.js';

// Give all components of the same quantity a common horizontal scale.
type Row = { title: string; series: Series; discrete: boolean; histogram: string };
export function histograms(axes: Parameters<typeof axisGroup>[0][], stats: Row[]) {
  const groups = new Map<string, typeof stats>();
  axes.forEach((axis, i) => {
    const key = axisGroup(axis);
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
