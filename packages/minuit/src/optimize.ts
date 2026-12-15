// SPDX-License-Identifier: LGPL-2.1-or-later
// Minuit SIMPLEX uses an extra parabolic extrapolation beyond reflection
// and expansion. SCAN samples a coordinate with the others held fixed.
import { callLimit, clamp, prepare, report, unbounded, type Limits, type Minimum, type Point,
  type Problem, type Result, type Run, type Vector } from './problem.ts';
import { refine, variableMetric } from './migrad.ts';
import { initialSlope, numericalSlope } from './differences.ts';

export type Method = 'migrad' | 'simplex' | 'minimize';

function simplex(r: Run, seed: Point): Result {
  const { n } = r, vertices: Point[] = [{ x: seed.x, value: seed.value }];
  function point(x: Vector) { return { x, value: r.evaluate(x) }; }
  for (let i = 0; i < n; i++) {
    const x = seed.x.slice();
    x[i] += r.bounded[i] ? Math.min(5, r.scales[i]) : r.scales[i];
    vertices.push(point(x));
  }
  const center = new Float64Array(n);
  function order() {
    vertices.sort((a, b) => a.value - b.value);
    center.fill(0);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) center[j] += vertices[i].x[j] / n;
    }
    return vertices[n].value - vertices[0].value;
  }
  let spread = order();
  const goal = Math.max(r.tolerance * r.up, r.eps2);
  do {
    if (r.exhausted()) break;
    r.count.iterations++;
    const worst = vertices[n], best = vertices[0], previous = spread;
    const trial = (rho: number) => point(center.map((c, i) => c + (rho - 1) * (c - worst.x[i])));
    const reflected = trial(2);
    if (reflected.value > best.value) {
      if (reflected.value < worst.value) vertices[n] = reflected;
      if (vertices[n].value >= vertices[n - 1].value) {
        const contracted = point(center.map((c, i) => (c + vertices[n].x[i]) / 2));
        if (contracted.value > vertices[n].value) break;
        vertices[n] = contracted;
      }
    } else {
      const expanded = trial(3);
      const a = 3 * (reflected.value - worst.value);
      const b = 2 * (expanded.value - worst.value);
      const rho = 0.5 * (3 * a - 2 * b) / (a - b);
      let next = expanded.value < best.value ? expanded : reflected;
      if (rho >= 4) {
        const extra = trial(Math.min(rho, 8));
        if (extra.value < next.value) next = extra;
      }
      vertices[n] = next;
    }
    spread = order();
    // A small starting simplex can have tiny spread even on a steep slope.
    // Finish after a contraction, never while a successful step expands it.
    if (spread <= goal && previous <= goal && reflected.value >= best.value) break;
  } while (!r.exhausted());
  // order() reuses the centroid buffer. A retained vertex owns its position.
  const mean = point(center.slice());
  if (mean.value < vertices[0].value) {
    vertices[n] = mean;
    spread = order();
  }
  if (r.exhausted()) return { ...r.best, valid: false, edm: spread, status: callLimit };
  const errors = center.map((_, i) => {
    let lo = Infinity, hi = -Infinity;
    for (const { x } of vertices) { lo = Math.min(lo, x[i]); hi = Math.max(hi, x[i]); }
    return spread > 0 ? (hi - lo) * Math.sqrt(r.up / spread) : NaN;
  });
  const valid = spread <= goal;
  return { ...vertices[0], edm: spread, valid, spread: errors, status: valid ? 'Converged' : 'Simplex stalled' };
}

export function optimize(p: Problem, method: Method): Minimum {
  const r = prepare(p);
  const seed = { x: r.initial, value: r.evaluate(r.initial) };
  if (!Number.isFinite(seed.value)) {
    return report(r, { ...seed, valid: false, edm: Infinity, status: 'Nonfinite starting value' });
  }
  if (r.n === 0) return report(r, { ...seed, valid: true, edm: 0, status: 'All parameters fixed' });
  let result = method === 'simplex' ? simplex(r, seed) : variableMetric(r, seed);
  if (method === 'minimize' && !result.valid && !r.exhausted()) {
    // MnMinimize restarts the variable metric search from a simplex minimum.
    const retry = simplex(r, result);
    result = retry;
    if (retry.valid && !r.exhausted()) {
      r.strategy = 2;
      const polished = variableMetric(r, retry);
      if (polished.valid || r.exhausted()) result = polished;
      else result.status = 'SIMPLEX converged. MIGRAD stopped: ' + polished.status;
    }
  }
  const output = report(r, result);
  if (method === 'simplex' || result.spread) {
    output.criterion = 'spread';
    output.goal = Math.max(r.tolerance * r.up, r.eps2);
  }
  return output;
}

/** Re-evaluate the independent error matrix at a fitted or supplied point. */
export function hesse(p: Problem): Minimum {
  const r = prepare(p, false);
  const point = { x: r.initial, value: r.evaluate(r.initial) };
  if (!Number.isFinite(point.value)) {
    return report(r, { ...point, valid: false, edm: Infinity, status: 'Nonfinite objective', quality: 'failed' });
  }
  const s = numericalSlope(r, point, initialSlope(r));
  return report(r, refine(r, point, s));
}

export function scan(p: Problem, index: number, range?: Limits, count = 41) {
  const r = prepare(p);
  if (!r.free.includes(index)) throw new RangeError('Select a free parameter.');
  if (!Number.isInteger(count) || count < 2) throw new RangeError('Scan needs at least two points.');
  const x = Float64Array.from(p.initial), center = x[index];
  const [lo, hi] = p.limits?.[index] ?? unbounded;
  const step = p.steps?.[index] ?? (center === 0 ? 0.1 : 0.01 * Math.abs(center));
  const low = Math.max(lo, range?.[0] ?? center - 2 * step);
  const high = Math.min(hi, range?.[1] ?? center + 2 * step);
  if (!(high > low && Number.isFinite(high - low))) throw new RangeError('Empty or unbounded scan range.');
  const points: [number, number][] = [[center, p.objective(x)]];
  for (let i = 0; i < count; i++) {
    x[index] = clamp(low + i * (high - low) / (count - 1), low, high);
    points.push([x[index], p.objective(x)]);
  }
  return points;
}
