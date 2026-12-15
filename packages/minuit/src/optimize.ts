// SPDX-License-Identifier: LGPL-2.1-or-later
// Minuit SIMPLEX uses an extra parabolic extrapolation beyond reflection
// and expansion. SCAN samples a coordinate with the others held fixed.
import { callLimit, clamp, prepare, report, unbounded, type Limits, type State, type Point,
  type Problem, type Result, type Run, type Vector } from './problem.ts';
import { refine, start, variableMetric } from './migrad.ts';
import { initialSlope, numericalSlope } from './differences.ts';

export type Method = 'migrad' | 'simplex' | 'minimize';

function simplex(r: Run, seed: Point, steps: Vector): Result {
  const { n } = r;
  const vertices = [seed];
  let low = 0, high = 0;
  function point(x: Vector) { return { x, value: r.evaluate(x) }; }
  for (let i = 0; i < n; i++) {
    const x = seed.x.slice();
    x[i] += Math.max(10 * steps[i], 8 * r.eps2 * (Math.abs(x[i]) + r.eps2));
    vertices.push(point(x));
    if (vertices[i + 1].value < vertices[low].value) low = i + 1;
    if (vertices[i + 1].value > vertices[high].value) high = i + 1;
  }
  // Keep the vertex order. The first maximum decides which point to
  // replace when two vertices have the same FCN value.
  function update(p: Point) {
    vertices[high] = p;
    if (p.value < vertices[low].value) low = high;
    high = 0;
    for (let i = 1; i <= n; i++) if (vertices[i].value > vertices[high].value) high = i;
  }
  function centroid() {
    const center = new Float64Array(n);
    for (let i = 0; i <= n; i++) {
      if (i === high) continue;
      for (let j = 0; j < n; j++) center[j] += (1 / n) * vertices[i].x[j];
    }
    return center;
  }
  const spread = () => vertices[high].value - vertices[low].value;
  const goal = Math.max(r.tolerance * r.up, r.eps2);
  let previous;
  do {
    if (r.exhausted()) break;
    r.count.iterations++;
    previous = spread();
    const h = high, worst = vertices[h], best = vertices[low], center = centroid();
    const reflected = point(center.map((c, i) => 2 * c - worst.x[i]));
    if (reflected.value > best.value) {
      if (reflected.value < worst.value) {
        update(reflected);
        if (high !== h) continue;
      }
      const contracted = point(center.map((c, i) => (c + vertices[h].x[i]) / 2));
      if (contracted.value > vertices[h].value) break;
      update(contracted);
      continue;
    }
    const expanded = point(center.map((c, i) => 2 * reflected.x[i] - c));
    const a = 3 * (reflected.value - worst.value);
    const b = 2 * (expanded.value - worst.value);
    const rho = Math.min(8, 0.5 * (3 * a - 2 * b) / (a - b));
    if (rho >= 4) {
      const extra = point(center.map((c, i) => rho * c + (1 - rho) * worst.x[i]));
      if (extra.value < best.value && extra.value < expanded.value) {
        update(extra);
        continue;
      }
    }
    update(expanded.value < best.value ? expanded : reflected);
  } while (spread() > goal || previous > goal);

  const mean = point(centroid());
  if (mean.value < vertices[low].value) update(mean);
  const distance = spread();
  if (r.exhausted()) return { ...r.best, valid: false, edm: distance, status: callLimit };
  const errors = mean.x.map((_, i) => {
    let lo = Infinity, hi = -Infinity;
    for (const { x } of vertices) { lo = Math.min(lo, x[i]); hi = Math.max(hi, x[i]); }
    return distance > 0 ? (hi - lo) * Math.sqrt(r.up / distance) : NaN;
  });
  const valid = distance <= goal;
  return { ...vertices[low], edm: distance, valid, spread: errors, status: valid ? 'Converged' : 'Simplex stalled' };
}

export function optimize(p: Problem, method: Method, inverse?: Vector): State {
  const r = prepare(p);
  const seed = { x: r.initial, value: r.evaluate(r.initial) };
  if (!Number.isFinite(seed.value)) {
    return report(r, { ...seed, valid: false, edm: Infinity, status: 'Nonfinite starting value' });
  }
  if (r.n === 0) return report(r, { ...seed, valid: true, edm: 0, status: 'All parameters fixed' });
  const init = method === 'simplex' ? { p: seed, s: initialSlope(r) } : start(r, seed);
  let result = method === 'simplex' ? simplex(r, seed, init.s.step)
    : variableMetric(r, init, init.p === seed ? inverse : undefined);
  if (method === 'minimize' && !result.valid && !r.exhausted()) {
    // MnMinimize restarts the variable metric search from a simplex minimum.
    const retry = simplex(r, init.p, init.s.step);
    result = retry;
    if (retry.valid && !r.exhausted()) {
      r.strategy = 2;
      const polished = variableMetric(r, start(r, retry));
      if (polished.valid || r.exhausted()) result = polished;
      else result.status = 'SIMPLEX converged. MIGRAD stopped: ' + polished.status;
    }
  }
  const output = report(r, result);
  if (method === 'simplex' || result.spread) {
    output.minimum.criterion = 'spread';
    output.minimum.goal = Math.max(r.tolerance * r.up, r.eps2);
  }
  return output;
}

/** Re-evaluate the independent error matrix at a fitted or supplied point. */
export function hesse(p: Problem): State {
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
