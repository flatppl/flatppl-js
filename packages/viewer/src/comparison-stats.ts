// Ordered posterior samples. Quantiles, probabilities and plots use the same weights.
import { listScalarAxes } from './util.js';

export interface Series {
  x: Float64Array;
  mean: number;
  sd: number;
  weight(i: number): number;
  effective: number;
  q(p: number): number;
  below(t: number, inclusive?: boolean): number;
}

export interface Threshold {
  op: '>' | '<' | 'between';
  cut: number;
  high: number;
}

export interface ComparisonCuts extends Threshold {
  manual?: { single?: number; between?: [number, number] };
}

export function isAuto(cfg: ComparisonCuts) {
  const limits = cfg.manual;
  return cfg.op === 'between' ? !limits?.between : limits?.single == null;
}

export function setManual(cfg: ComparisonCuts) {
  const limits = cfg.manual ??= {};
  if (cfg.op === 'between') limits.between = [cfg.cut, cfg.high];
  else limits.single = cfg.cut;
}

export function useAuto(cfg: ComparisonCuts) {
  const limits = cfg.manual;
  if (!limits) return;
  if (cfg.op === 'between') delete limits.between;
  else delete limits.single;
}

// Each fit contributes one quantile, regardless of its draw count or when it finished.
export function resolveCuts(cfg: ComparisonCuts, live: Series[]) {
  // Older saves recorded the displayed threshold without its provenance.
  if (!cfg.manual && Number.isFinite(cfg.cut)) setManual(cfg);
  cfg.manual ??= {};
  if (!live.length) return;
  const median = (p: number) => {
    const values = live.map(a => a.q(p)).sort((a, b) => a - b);
    const mid = Math.floor(values.length / 2);
    return values.length % 2 ? values[mid] : values[mid - 1] / 2 + values[mid] / 2;
  };
  const limits = cfg.manual;
  if (cfg.op === 'between') {
    [cfg.cut, cfg.high] = limits?.between ?? [median(0.25), median(0.75)];
  } else {
    cfg.cut = limits?.single ?? median(0.5);
    cfg.high = cfg.cut;
  }
}

// Compare uses linear quantiles for plain draws and inverts the CDF for weighted draws.
// Regular plots interpolate continuous values and keep discrete quantiles on the support.
export function sampleSeries(v: Float64Array, weights: Float64Array | null, key: string,
  method: 'auto' | 'linear' | 'discrete' = 'auto'): Series {
  if (!v.length || v.some((x,i) => weights?.[i] !== 0 && !Number.isFinite(x))) {
    throw Error(key.startsWith('@') ? 'The expression returns a non-finite value.' : 'No finite sample series for ' + key + '.');
  }

  if (weights && weights.length !== v.length) throw Error('Sample and weight lengths differ.');
  const idx = weights ? Array.from(v.keys()).filter(i => weights[i] > 0) : null;
  const x = idx ? new Float64Array(idx.length) : Float64Array.from(v),
    n = x.length;
  if (!n) throw Error('No positive sample weights.');
  let cdf: Float64Array | null = null,
    mean = 0,
    variance = 0;
  if (weights && idx) {
    idx.sort((a, b) => v[a] - v[b]);
    cdf = new Float64Array(n);
    for (const [i, j] of idx.entries()) {
      x[i] = v[j];
      cdf[i] = (cdf[i - 1] || 0) + weights[j];
    }
    if (!Number.isFinite(cdf[n - 1]) || cdf[n - 1] <= 0) throw Error('Invalid sample weights.');
    for (let i = 0; i < n; i++) cdf[i] /= cdf[n - 1];
  } else x.sort();
  const weight = (i: number) => (cdf ? cdf[i] - (cdf[i - 1] || 0) : 1 / n);
  for (let i = 0; i < n; i++) mean += x[i] * weight(i);
  let sumW2 = 0;
  for (let i = 0; i < n; i++) {
    const w = weight(i);
    variance += (x[i] - mean) ** 2 * w;
    sumW2 += w * w;
  }
  function q(p: number) {
    if (p === 0) return x[0];
    if (!cdf) {
      if (method === 'discrete') return x[Math.max(0, Math.ceil(p * n) - 1)];
      const pos = p * (n - 1),
        i = Math.floor(pos);
      return x[i] + (x[Math.min(n - 1, i + 1)] - x[i]) * (pos - i);
    }
    let l = 0,
      h = n - 1;
    while (l < h) {
      const mid = (l + h) >> 1;
      if (cdf[mid] < p) l = mid + 1;
      else h = mid;
    }
    // The viewer's table and vector summaries interpolate between weighted atoms.
    if (method === 'linear' && l > 0 && p < 1 && cdf[l] > cdf[l - 1]) {
      const t = (p - cdf[l - 1]) / (cdf[l] - cdf[l - 1]);
      return x[l - 1] * (1 - t) + x[l] * t;
    }
    return x[l];
  }
  function below(t: number, inclusive = false) {
    let l = 0,
      h = n;
    while (l < h) {
      const i = (l + h) >> 1;
      if (x[i] < t || (inclusive && x[i] === t)) l = i + 1;
      else h = i;
    }
    return cdf ? cdf[l - 1] || 0 : l / n;
  }
  return { x, mean, sd: Math.sqrt(variance), q, below, weight, effective: 1 / sumW2 };
}

export function summarize(m: any, name: string) {
  const axes = listScalarAxes(m);
  if (!axes.length) throw Error('This result has no numeric sample fields.');
  const cols = new Map<string, Series>(),
    d = m.diagnostics;
  const logs: Float64Array | number[] | undefined = m.logWeights;
  const weights =
    logs?.length && !logs.every((x) => x === logs[0]) ? FlatPPLEngine.histogram.normaliseWeights(logs) : null;
  for (const a of axes) {
    const key = a.key || name,
      v = a.samples;
    if (logs?.length && logs.length !== v.length) throw Error('Sample and weight lengths differ.');
    cols.set(key, sampleSeries(v, weights, key));
  }
  const stats: { rHat: number; essBulk: number }[] = Object.values(d?.perParam || {});
  return {
    cols,
    retained: m.origin?.draw.length ?? (Number.isSafeInteger(d?.nSamples) && d.nSamples > 0 ? d.nSamples : axes[0].samples.length),
    n: axes[0].samples.length,
    weighted: !!m.logWeights?.length,
    rhat: stats.length ? Math.max(...stats.map((s) => s.rHat)) : NaN,
    ess: stats.length ? Math.min(...stats.map((s) => s.essBulk)) : NaN,
    div:
      d?.chainStats?.length && d.chainStats.every((x: any) => Number.isFinite(x.divergences))
        ? d.chainStats.reduce((s: number, x: any) => s + x.divergences, 0)
        : null,
  };
}
export function prob(a: Series, cfg: Threshold) {
  const { op, cut, high } = cfg;
  return op === '>'
    ? 1 - a.below(cut, true)
    : op === '<'
      ? a.below(cut)
      : a.below(Math.max(high, cut), true) - a.below(Math.min(high, cut));
}
// Use the same weighted empirical CDF as the probability column.
function histogram(a: Series, lo: number, hi: number, n: number) {
  const dx = (hi - lo) / n;
  let left = a.below(lo);
  return Array.from({ length: n }, (_, i) => {
    const right = i === n - 1 ? a.below(hi, true) : a.below(lo + (i + 1) * dx);
    const height = (right - left) / dx;
    left = right;
    return height;
  });
}
export function autoBandwidth(a: Series, lo: number, hi: number) {
  const span = Math.min(hi, a.q(1)) - Math.max(lo, a.q(0));
  const spread = Math.min(a.sd, (a.q(0.75) - a.q(0.25)) / 1.34 || a.sd);
  return Math.max(span / 128, 0.9 * spread * a.effective ** -0.2);
}
// Smooth binned draws on the observed range only. Keep the visible mass.
export function kde(a: Series, lo: number, hi: number, requested?: number, scaleFactor = 1) {
  const start = Math.max(lo, a.q(0)),
    end = Math.min(hi, a.q(1));
  if (!(start < end)) return null;
  const h = requested ?? autoBandwidth(a, lo, hi) * scaleFactor;
  // Resolve narrow kernels without rounding the requested width to a histogram bin.
  const n = Math.min(4096, Math.max(128, Math.ceil(((requested ? 2 : 1) * (end - start)) / h)));
  const dx = (end - start) / n,
    hist = histogram(a, start, end, n);
  const kernel = Array.from({ length: Math.min(n, Math.ceil((4 * h) / dx) + 1) }, (_, i) =>
    Math.exp(-0.5 * ((i * dx) / h) ** 2),
  );
  const smooth = hist.map((_, i) => {
    let sum = 0,
      norm = 0;
    for (let j = Math.max(0, i - kernel.length + 1); j <= Math.min(n - 1, i + kernel.length - 1); j++) {
      const w = kernel[Math.abs(j - i)];
      sum += w * hist[j];
      norm += w;
    }
    return sum / norm;
  });
  const total = (v: number[]) => v.reduce((sum, y) => sum + y, 0);
  const scale = total(hist) / total(smooth);
  const points = smooth.map((y, i) => [start + (i + 0.5) * dx, y * scale]);
  return [[start, points[0][1]], ...points, [end, points[points.length - 1][1]]];
}
// Draw only occupied bins. The draws are sorted, so the bins stay in order.
export function densityBins(a: Series, lo: number, hi: number, n: number) {
  const bins = new Map<number, number>(),
    dx = (hi - lo) / n;
  a.x.forEach((value, i) => {
    if (value < lo || value > hi) return;
    const j = Math.min(n - 1, Math.floor((value - lo) / dx));
    bins.set(j, (bins.get(j) || 0) + a.weight(i) / dx);
  });
  return bins;
}
