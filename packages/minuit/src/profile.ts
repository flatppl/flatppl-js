// SPDX-License-Identifier: LGPL-2.1-or-later
// MnMinos and MnContours. Every ordinate is a conditional minimum. Keep
// objective rises in FCN units so callers can choose the confidence level.
import { callLimit, clamp, unbounded, type Minimum, type Problem, type Vector } from './problem.ts';
import { optimize } from './optimize.ts';

export interface ProfilePoint { position: Vector; value: number }
export interface Crossing extends ProfilePoint {
  status: 'crossing' | 'limit' | 'new minimum' | 'call limit' | 'fit failed' | 'no crossing';
  valid: boolean;
}
export interface Side extends Crossing { error: number }
export interface Interval { lower: Side; upper: Side }
export interface Contour { points: [number, number][]; valid: boolean; status: string }

function check(p: Problem, m: Minimum, index: number) {
  const [lo, hi] = p.limits?.[index] ?? unbounded;
  if (!m.valid || !Number.isInteger(index) || index < 0 || index >= m.position.length || p.fixed?.[index] || lo === hi) {
    throw new RangeError('Select a free parameter of a valid minimum.');
  }
}

/** Refit the nuisance parameters, retaining the supplied fixed values.
 * Lower the strategy for these repeated fits: we only need the minimum. */
function conditional(p: Problem, m: Minimum, held: number[]) {
  const fixed = Array.from(m.position, (_, i) => held.includes(i) || !!p.fixed?.[i]);
  const strategy = p.strategy === 2 ? 1 : 0;
  return (start: Vector, calls?: number) => optimize({ ...p, initial: start, fixed, strategy,
    tolerance: Math.min(p.tolerance ?? 0.1, 0.01), maxCalls: calls ?? p.maxCalls }, 'migrad');
}

/** Locate a specified profile level along a line. The first step follows
 * the quadratic prediction. Bracket before interpolation so a bad trial
 * or a bounded parameter cannot silently turn into a reported crossing. */
function cross(p: Problem, m: Minimum, axes: number[], origin: Vector, direction: number[], rise: number) {
  const fit = conditional(p, m, axes);
  const n = m.position.length;
  let left = p.maxCalls ?? 2 * (n + 1) * (200 + 100 * n + 5 * n * n);
  let stop = Infinity;
  for (const [j, i] of axes.entries()) {
    const [lo, hi] = p.limits?.[i] ?? unbounded;
    const d = direction[j];
    if (d !== 0) stop = Math.min(stop, ((d > 0 ? hi : lo) - origin[i]) / d);
  }
  function result(point: ProfilePoint, status: Crossing['status']): Crossing {
    return { position: point.position, value: point.value, status, valid: status === 'crossing' || status === 'limit' };
  }
  const threshold = m.value + rise;
  const tol = Math.max(1e-6 * rise, Math.min(1e-3 * rise, m.goal * 0.1));
  let inner: ProfilePoint = m, outer: ProfilePoint | undefined;
  let low = 0, high = Infinity, below = m.value, above = Infinity;
  let t = axes.length === 1 ? Math.min(stop, 1) : 0;
  for (let trial = 0; trial < 64; trial++) {
    if (left <= 0) return result(inner, 'call limit');
    // Interpolate the nuisance start inside the bracket. Continuing from
    // the outer fit alone can switch valleys on a curved likelihood.
    const start = inner.position.slice();
    if (outer) {
      const weight = (t - low) / (high - low);
      for (let k = 0; k < n; k++) start[k] += weight * (outer.position[k] - start[k]);
    }
    for (const [j, i] of axes.entries()) {
      const [lo, hi] = p.limits?.[i] ?? unbounded;
      start[i] = clamp(origin[i] + t * direction[j], lo, hi);
    }
    if (trial === 0 && axes.length === 1 && m.covariance) {
      // The covariance predicts the conditional displacement of every
      // nuisance parameter at the first one-dimensional trial.
      const k = axes[0], variance = m.covariance[k * n + k];
      if (variance > 0) for (let i = 0; i < n; i++) {
        if (i === k || p.fixed?.[i]) continue;
        const [lo, hi] = p.limits?.[i] ?? unbounded;
        start[i] = clamp(start[i] + (start[k] - origin[k]) * m.covariance[i * n + k] / variance, lo, hi);
      }
    }
    const point = fit(start, left);
    left -= point.calls;
    if (point.status === callLimit) return result(point, 'call limit');
    if (!point.valid && Number.isFinite(point.value)) return result(point, 'fit failed');
    if (point.value < m.value - Math.max(tol, 10 * m.goal)) return result(point, 'new minimum');
    if (Math.abs(point.value - threshold) <= tol) return result(point, 'crossing');
    if (point.value < threshold) {
      if (t >= stop) return result(point, 'limit');
      low = t;
      below = point.value;
      inner = point;
    } else {
      if (t === 0) return result(point, 'no crossing');
      high = t;
      above = point.value;
      outer = point.valid ? point : undefined;
    }
    if (!Number.isFinite(high)) t = Math.min(stop, t === 0 ? 1 : 2 * t);
    else {
      // In sqrt(delta FCN) space the interpolation is exact on a parabola
      // through the fitted point, and well behaved near a shallow minimum.
      const a = Math.sqrt(Math.max(0, below - m.value));
      const b = Math.sqrt(above - m.value);
      const u = Number.isFinite(b) ? clamp((Math.sqrt(rise) - a) / (b - a), 0.1, 0.9) : 0.5;
      t = low + u * (high - low);
      if (t === low || t === high) break;
    }
  }
  return result(inner, 'no crossing');
}

export function minos(p: Problem, m: Minimum, index: number, rise = p.errordef ?? 1): Interval {
  check(p, m, index);
  if (!(rise > 0 && Number.isFinite(rise))) throw new RangeError('Specify a positive objective rise.');
  const scale = m.errors[index] > 0 ? m.errors[index] : p.steps?.[index] ?? 0.1;
  function side(sign: number): Side {
    const distance = sign * scale * Math.sqrt(rise / (p.errordef ?? 1));
    const point = cross(p, m, [index], m.position, [distance], rise);
    return { ...point, error: point.valid ? point.position[index] - m.position[index] : NaN };
  }
  return { lower: side(-1), upper: side(1) };
}

export function profile(p: Problem, m: Minimum, index: number, values: readonly number[]) {
  check(p, m, index);
  const fit = conditional(p, m, [index]);
  let warm = m.position;
  return values.map(value => {
    const start = warm.slice();
    start[index] = value;
    const point = fit(start);
    if (!point.valid) throw new Error('Profile fit failed: ' + point.status);
    warm = point.position;
    return point.value;
  });
}

/** MnContours starts at four profiled extrema, then splits the widest
 * chord in normalized coordinates. This follows tilted curved contours
 * without requiring a radial parameterization about the fitted point. */
export function contour(p: Problem, m: Minimum, i: number, j: number, rise = p.errordef ?? 1, count = 20): Contour {
  if (i === j || !Number.isInteger(count) || count < 4) throw new RangeError('Select two distinct parameters and at least four points.');
  const x = minos(p, m, i, rise), y = minos(p, m, j, rise);
  const vertices: ProfilePoint[] = [x.lower, y.lower, x.upper, y.upper];
  function finish(status: string): Contour {
    return { points: vertices.map(v => [v.position[i], v.position[j]]), valid: status === 'complete', status };
  }
  const failed = [x.lower, y.lower, x.upper, y.upper].find(side => side.status !== 'crossing');
  if (failed) return { points: [], valid: false, status: failed.status };
  const sx = x.upper.error - x.lower.error, sy = y.upper.error - y.lower.error;
  while (vertices.length < count) {
    let edge = 0, largest = -1;
    for (let k = 0; k < vertices.length; k++) {
      const a = vertices[k].position, b = vertices[(k + 1) % vertices.length].position;
      const length = Math.hypot((a[i] - b[i]) / sx, (a[j] - b[j]) / sy);
      if (length > largest) { largest = length; edge = k; }
    }
    const a = vertices[edge].position, b = vertices[(edge + 1) % vertices.length].position;
    const mid = a.map((v, k) => (v + b[k]) / 2);
    const dx = (b[j] - a[j]) / sy, dy = (a[i] - b[i]) / sx;
    const direction = [sx * dx / largest, sy * dy / largest];
    const next = cross(p, m, [i, j], mid, direction, rise);
    if (next.status !== 'crossing') return finish(next.status);
    vertices.splice(edge + 1, 0, next);
  }
  return finish('complete');
}
