// SPDX-License-Identifier: LGPL-2.1-or-later
// MnMinos and MnContours. Every ordinate is a conditional minimum. Keep
// objective rises in FCN units so callers can choose the confidence level.
import { callLimit, clamp, external, unbounded, type State, type Minimum, type Problem, type Vector } from './problem.ts';
import { crossing } from './cross.ts';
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

/** Fixing coordinates removes their contribution to the uncertainty of
 * the others. This is MnCovarianceSqueeze via a Schur complement, in the
 * same internal coordinates as MIGRAD's inverse Hessian. */
function squeeze(state: State, held: number[]) {
  if (!state.inverse) return;
  const n = state.free.length, v = state.inverse.slice();
  for (const index of held) {
    const k = state.free.indexOf(index);
    const pivot = v[k * n + k];
    if (!(pivot > 0)) return;
    for (let i = 0; i < n; i++) {
      if (i === k) continue;
      for (let j = 0; j < n; j++) {
        if (j !== k) v[i * n + j] -= v[i * n + k] * v[k * n + j] / pivot;
      }
    }
  }
  const keep = state.free.map((_, i) => i).filter(i => !held.includes(state.free[i]));
  const reduced = new Float64Array(keep.length ** 2);
  let k = 0;
  for (const i of keep) for (const j of keep) reduced[k++] = v[i * n + j];
  return reduced;
}

/** MnFunctionCross refits the FCN at one lower strategy and reuses the
 * nuisance covariance from one trial to the next. */
function conditional(p: Problem, state: State, held: number[], rise = p.errordef ?? 1) {
  const fixed = Array.from(state.minimum.position, (_, i) => held.includes(i) || !!p.fixed?.[i]);
  const strategy = p.strategy === 2 ? 1 : 0;
  let inverse: Vector | undefined = squeeze(state, held);
  let errors = state.minimum.errors;
  return (initial: Vector, maxCalls = p.maxCalls) => {
    const steps = errors.map((e, i) => e > 0 && Number.isFinite(e) ? e : p.steps?.[i] ?? 0.1);
    const fit = optimize({ ...p, initial, fixed, strategy, steps, errordef: rise, gradient: undefined,
      tolerance: 0.05, maxCalls }, 'migrad', inverse);
    inverse = fit.inverse;
    errors = fit.minimum.errors;
    return fit.minimum;
  };
}

function cross(p: Problem, state: State, axes: number[], origin: Vector, direction: number[], rise: number): Crossing {
  const fit = conditional(p, state, axes, rise);
  const m = state.minimum, n = state.free.length;
  let left = p.maxCalls ?? 2 * (n + 1) * (200 + 100 * n + 5 * n * n);
  let limit = 100;
  for (const [j, i] of axes.entries()) {
    const [lo, hi] = p.limits?.[i] ?? unbounded;
    const d = direction[j];
    if (d !== 0) limit = Math.min(limit, ((d > 0 ? hi : lo) - origin[i]) / d);
  }

  let last: ProfilePoint = { position: origin, value: m.value };
  let stopped: Crossing['status'] | undefined, previous: number | undefined;
  function evaluate(t: number) {
    if (stopped) return NaN;
    if (left <= 0) {
      stopped = 'call limit';
      return NaN;
    }
    const start = last.position.slice();
    for (const [j, i] of axes.entries()) {
      const [lo, hi] = p.limits?.[i] ?? unbounded;
      start[i] = clamp(origin[i] + t * direction[j], lo, hi);
    }
    const point = fit(start, left);
    left -= point.calls;
    previous = t;
    last = point;
    if (point.value < m.value - 0.01 * rise) stopped = 'new minimum';
    else if (point.status === callLimit) stopped = 'call limit';
    else if (!point.valid) stopped = 'fit failed';
    else if (t >= limit && point.value < m.value + rise) stopped = 'limit';
    return stopped ? NaN : point.value;
  }
  const t = crossing(evaluate, m.value, rise, limit, p.precision);
  // Expose an actual FCN and the nuisance solution at the interpolated
  // coordinate. MinosError itself exposes only the interpolated error.
  if (!stopped && t !== undefined && t !== previous) evaluate(Math.min(t, limit));
  const status = stopped ?? (t === undefined ? 'no crossing' : 'crossing');
  return { position: last.position, value: last.value, status, valid: status === 'crossing' || status === 'limit' };
}

export function minos(p: Problem, state: State, index: number, rise = p.errordef ?? 1): Interval {
  const m = state.minimum;
  check(p, m, index);
  if (!(rise > 0 && Number.isFinite(rise))) throw new RangeError('Specify a positive objective rise.');
  const scale = m.errors[index] > 0 ? m.errors[index] : p.steps?.[index] ?? 0.1;
  function side(sign: number): Side {
    const origin = m.position.slice();
    const [lo, hi] = p.limits?.[index] ?? unbounded;
    // Changing Up changes the target, not the fitted error used for the
    // initial displacement. Rescaling that step can hit a singular limit.
    origin[index] = clamp(m.position[index] + sign * scale, lo, hi);
    const distance = origin[index] - m.position[index];
    if (distance === 0) return { position: m.position, value: m.value, status: 'limit', valid: true, error: 0 };
    // Estimate the conditional shift of the other parameters in internal
    // coordinates before transforming the starting point back to the FCN.
    if (state.inverse) {
      const v = state.inverse, n = state.free.length, k = state.free.indexOf(index);
      const unit = sign * Math.sqrt(2 * rise / v[k * n + k]);
      for (let j = 0; j < n; j++) {
        if (j === k) continue;
        const i = state.free[j];
        origin[i] = external(state.x[j] + unit * v[k * n + j], p.limits?.[i] ?? unbounded);
      }
    }
    const point = cross(p, state, [index], origin, [distance], rise);
    return { ...point, error: point.valid ? point.position[index] - m.position[index] : NaN };
  }
  return { lower: side(-1), upper: side(1) };
}

export function profile(p: Problem, state: State, index: number, values: readonly number[]) {
  const m = state.minimum;
  check(p, m, index);
  const fit = conditional(p, state, [index]);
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
export function contour(p: Problem, state: State, i: number, j: number, rise = p.errordef ?? 1, count = 20): Contour {
  if (i === j || !Number.isInteger(count) || count < 4) throw new RangeError('Select two distinct parameters and at least four points.');
  const x = minos(p, state, i, rise), y = minos(p, state, j, rise);
  const vertices: ProfilePoint[] = [x.lower, y.lower, x.upper, y.upper];
  function finish(status: string): Contour {
    return { points: vertices.map(v => [v.position[i], v.position[j]]), valid: status === 'complete', status };
  }
  const failed = [x.lower, y.lower, x.upper, y.upper].find(side => side.status !== 'crossing');
  if (failed) return { points: [], valid: false, status: failed.status };
  const sx = x.upper.error - x.lower.error, sy = y.upper.error - y.lower.error;
  while (vertices.length < count) {
    function gap(k: number) {
      const a = vertices[k].position, b = vertices[(k + 1) % vertices.length].position;
      const dx = a[i] - b[i], dy = a[j] - b[j];
      return (1 / sx) ** 2 * dx * dx + (1 / sy) ** 2 * dy * dy;
    }
    let edge = vertices.length - 1, largest = gap(edge);
    for (let k = 0; k < vertices.length - 1; k++) {
      const length = gap(k);
      if (length > largest) { largest = length; edge = k; }
    }
    const a = vertices[edge].position, b = vertices[(edge + 1) % vertices.length].position;
    const mid = state.minimum.position.slice();
    mid[i] = (a[i] + b[i]) / 2;
    mid[j] = (a[j] + b[j]) / 2;
    const dx = b[j] - a[j], dy = a[i] - b[i];
    const scale = Math.max(Math.abs(dx / sx), Math.abs(dy / sy));
    const direction = [dx / scale, dy / scale];
    let next = cross(p, state, [i, j], mid, direction, rise);
    if (next.status === 'no crossing' || next.status === 'fit failed') {
      next = cross(p, state, [i, j], mid, direction.map(d => -d), rise);
    }
    if (next.status !== 'crossing') return finish(next.status);
    vertices.splice(edge + 1, 0, next);
  }
  return finish('complete');
}
