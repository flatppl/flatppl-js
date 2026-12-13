// Shared distribution plots for an individual run and model comparisons.
import type { axisRange } from './plot-axes.js';
import { kde, type Series } from './comparison-stats.js';

export const fmt = (x: number) => (!Number.isFinite(x) ? '–' : String(+x.toPrecision(4)));
export const quantileSets = {
  '': 'Presets',
  '0.25, 0.5, 0.75': 'Quartiles',
  '0.16, 0.5, 0.84': 'Central 68%',
  '0.05, 0.5, 0.95': 'Central 90%',
  '0.025, 0.5, 0.975': 'Central 95%',
  '0.005, 0.5, 0.995': 'Central 99%',
};

export const quickPlots = { violin: 'Violin', box: 'Box and whiskers', whiskers: 'Whiskers' };

export function parseQuantiles(s: string) {
  const a = s.trim().split(/[\s,]+/);
  if (a.some((t) => !/^(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(t) || Number(t) > 1)) return null;
  return Array.from(new Set(a.map(Number))).sort((a, b) => a - b);
}

export function plotBounds(
  series: Series[], quantiles: number[],
  p0 = Math.min(0.0025, quantiles[0]),
  p1 = Math.max(0.9975, quantiles[quantiles.length - 1]),
) {
  const lo = Math.min(...series.map((a) => a.q(p0))),
    hi = Math.max(...series.map((a) => a.q(p1)));
  const pad = hi > lo ? (hi - lo) * 0.055 : Math.max(0.5, Math.abs(hi) * 0.05);
  return [lo - pad, hi + pad];
}

export function curves(q: PlotSeries, lo: number, hi: number) {
  const factor = (20 + (q.cfg.bandSteps || 0)) / 20;
  const lines = q.data.map((a) => a && kde(a, lo, hi, q.cfg.bandwidth, factor));
  const peak = Math.max(0, ...lines.map((line) => (line ? Math.max(...line.map((p) => p[1])) : 0)));
  return { lines, peak, factor };
}

interface PlotSeries {
  data: (Series | null | undefined)[];
  live: Series[];
  cfg: { bandwidth?: number; bandSteps?: number };
}

export function quickBounds(live: Series[], quickPlot: keyof typeof quickPlots | 'jitter', quantiles: number[], full: boolean) {
  return (full || quickPlot === 'box')
      ? plotBounds(live, quantiles, 0, 1)
      : quickPlot === 'whiskers'
        ? plotBounds(live, quantiles, quantiles[0], quantiles[quantiles.length - 1])
        : plotBounds(live, quantiles);
}

export function inlinePlots(q: PlotSeries, quickPlot: keyof typeof quickPlots, quantiles: number[],
  rule?: (lo: number, hi: number) => string, full = false, range?: ReturnType<typeof axisRange>) {
  const [lo, hi] = quickBounds(q.live, quickPlot, quantiles, full);
  const x = range ? (v: number) => 100 * (range.edge(v) - range.min) / (range.max - range.min)
    : (v: number) => (100 * (v - lo)) / (hi - lo);
  const smooth = quickPlot === 'violin' ? curves(q, Math.min(lo, range?.lo ?? lo), Math.max(hi, range?.hi ?? hi)) : null;
  const plots = q.data.map((a, i) => {
    if (!a) return '';
    const pos = (p: number) => x(a.q(p));
    const span = (p: number, r: number) => `left:${pos(p)}%;right:${100 - pos(r)}%`;
    let shape = '',
      description = '';
    if (smooth) {
      const line = smooth.lines[i];
      if (line) {
        const side = (sign: number) =>
          line.map(([v, y]) => x(v).toFixed(3) + ',' + ((sign * 16 * y) / smooth.peak).toFixed(2));
        const d = 'M' + side(-1).join(' L') + ' L' + side(1).reverse().join(' L') + ' Z';
        shape = `<svg viewBox="0 -18 100 36" preserveAspectRatio="none" aria-hidden="true"><path d="${d}" vector-effect="non-scaling-stroke"/></svg>`;
        description = 'Estimated density' + (rule ? ' on a shared scale' : '');
      } else {
        shape = `<i class="cp-point" style="left:${pos(0.5)}%"></i>`;
        description = 'Point mass at ' + fmt(a.q(0.5));
      }
    } else if (quickPlot === 'box') {
      shape = `<b style="${span(0, 1)}"></b><span class="cp-box" style="${span(0.25, 0.75)}"></span><i class="cp-middle" style="left:${pos(0.5)}%"></i>`;
      description = `Box Q0.25–Q0.75 with median ${fmt(a.q(0.5))}. Whiskers from minimum ${fmt(a.q(0))} to maximum ${fmt(a.q(1))}`;
    } else {
      shape = `<b style="${span(quantiles[0], quantiles[quantiles.length - 1])}"></b>`;
      description = 'Selected quantiles';
    }
    const marks = quantiles
      .map(
        (p) =>
          `<i class="${p === 0.5 ? 'median' : 'tick'}" title="Q${p} · ${fmt(a.q(p))}" style="left:${pos(p)}%"></i>`,
      )
      .join('');
    return `<div class="cp-forest cp-${quickPlot}" role="img" aria-label="${description}" title="${description}${rule ? '. Drag the threshold. Hold Shift for finer control.' : ''}">${shape}${rule?.(lo, hi) ?? ''}${marks}</div>`;
  });
  return { plots, lo, hi };
}
