// SPDX-License-Identifier: LGPL-2.1-or-later
// Minuit2 parameter transformations and FCN conventions. Optimizers see only
// free internal coordinates. The objective always receives the full point.

export type Vector = Float64Array;
export type Limits = readonly [number, number];
export interface Problem {
  objective: (x: Vector) => number;
  gradient?: (x: Vector) => ArrayLike<number>;
  initial: ArrayLike<number>;
  steps?: ArrayLike<number>;
  limits?: readonly Limits[];
  fixed?: readonly boolean[];
  errordef?: number;
  strategy?: 0 | 1 | 2;
  tolerance?: number;
  maxCalls?: number;
  precision?: number;
}

export type Quality = 'none' | 'approximate' | 'accurate' | 'forced' | 'failed';
export interface Minimum {
  position: Vector;
  value: number;
  valid: boolean;
  status: string;
  /** SIMPLEX uses the score spread. MIGRAD and HESSE use EDM. */
  criterion: 'spread' | 'edm';
  edm: number;
  goal: number;
  calls: number;
  gradients: number;
  iterations: number;
  errors: Vector;
  /** Row-major external covariance. Fixed parameters have zero rows and columns. */
  covariance?: Vector;
  quality: Quality;
  atLimit: number[];
}

export interface Point { x: Vector; value: number }
export interface Result extends Point {
  edm: number;
  status: string;
  valid: boolean;
  inverse?: Vector;
  quality?: Quality;
  spread?: Vector;
}

export const epsilon = 4 * Number.EPSILON;
export const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(x, hi));

/** MnUserTransformation uses a sine for an interval and a square root for a
 * single bound. Keep the arithmetic order of the C++ endpoint maps. */
export function external(x: number, [lo, hi]: Limits) {
  if (lo === -Infinity && hi === Infinity) return x;
  if (lo !== -Infinity && hi !== Infinity) return lo + 0.5 * (hi - lo) * (1 + Math.sin(x));
  const d = Math.sqrt(x * x + 1);
  return lo === -Infinity ? hi + 1 - d : lo - 1 + d;
}

function internal(y: number, [lo, hi]: Limits, eps2: number) {
  if (lo === -Infinity && hi === Infinity) return y;
  if (lo !== -Infinity && hi !== Infinity) {
    const s = clamp(2 * (y - lo) / (hi - lo) - 1, -1, 1);
    return s * s > 1 - eps2 ? Math.sign(s) * (Math.PI / 2 - 8 * Math.sqrt(eps2)) : Math.asin(s);
  }
  const d = lo === -Infinity ? hi - y : y - lo;
  return Math.sqrt(Math.max(0, (d + 1) * (d + 1) - 1));
}

export function derivative(x: number, [lo, hi]: Limits) {
  if (lo === -Infinity && hi === Infinity) return 1;
  if (lo !== -Infinity && hi !== Infinity) return 0.5 * (hi - lo) * Math.cos(x);
  return (lo === -Infinity ? -x : x) / Math.sqrt(1 + x * x);
}

export const callLimit = 'Function call limit reached';
export const unbounded: Limits = [-Infinity, Infinity];

/** Use a fresh counter per minimization. A stopped line search must not
 * overwrite the best point with a worse or nonfinite trial. */
export function prepare(p: Problem, fitting = true) {
  const size = p.initial.length;
  const { strategy = 1, errordef: up = 1, precision = epsilon, tolerance = 0.1 } = p;
  const eps2 = 2 * Math.sqrt(precision);
  const free: number[] = [], bounds: Limits[] = [];
  if (!(up > 0 && tolerance > 0 && precision > 0 && precision < 1)
      || !Number.isFinite(up + tolerance) || ![0, 1, 2].includes(strategy)) {
    throw new RangeError('Invalid error definition, tolerance, precision or strategy.');
  }
  for (const list of [p.limits, p.fixed, p.steps]) {
    if (list && list.length !== size) throw new RangeError('Parameter counts differ.');
  }
  for (let i = 0; i < size; i++) {
    const limits = p.limits?.[i] ?? unbounded;
    const [lo, hi] = limits, y = p.initial[i];
    if (!Number.isFinite(y) || !(lo <= y && y <= hi)) throw new RangeError('Invalid starting value at index ' + i);
    if (p.fixed?.[i] || lo === hi) continue;
    free.push(i);
    bounds.push(limits);
  }
  const n = free.length, maxCalls = p.maxCalls ?? 200 + 100 * n + 5 * n * n;
  if (!(Number.isSafeInteger(maxCalls) && maxCalls > 0)) throw new RangeError('Invalid function call limit.');
  const initial = Float64Array.from(free, (i, j) => internal(p.initial[i], bounds[j], fitting ? eps2 : 0));
  const bounded = bounds.map(([lo, hi]) => lo !== -Infinity || hi !== Infinity);
  const scales = Float64Array.from(free, (i, j) => {
    const y = external(initial[j], bounds[j]), [lo, hi] = bounds[j];
    const w = p.steps?.[i] ?? (y === 0 ? 0.1 : 0.01 * Math.abs(y));
    if (!(w > 0 && Number.isFinite(w))) throw new RangeError('Invalid step size at index ' + i);
    const plus = internal(Math.min(y + w, hi), bounds[j], eps2);
    const minus = internal(Math.max(y - w, lo), bounds[j], eps2);
    return Math.max((Math.abs(plus - initial[j]) + Math.abs(minus - initial[j])) / 2,
      8 * eps2 * (Math.abs(initial[j]) + eps2));
  });
  const point = Float64Array.from(p.initial);
  function expand(x: Vector) {
    for (let j = 0; j < n; j++) point[free[j]] = external(x[j], bounds[j]);
    return point;
  }
  const count = { calls: 0, gradients: 0, iterations: 0 };
  const best = { x: initial.slice(), value: Infinity };
  function evaluate(x: Vector) {
    if (count.calls >= maxCalls) return Infinity;
    count.calls++;
    const value = p.objective(expand(x));
    if (!Number.isFinite(value)) return Infinity;
    if (value < best.value) {
      best.x.set(x);
      best.value = value;
    }
    return value;
  }
  function gradient(x: Vector) {
    count.gradients++;
    const g = p.gradient!(expand(x));
    if (g.length !== size) throw new RangeError('Gradient size does not match the initial point.');
    return Float64Array.from(free, (i, j) => g[i] * derivative(x[j], bounds[j]));
  }
  return {
    free, n, size, bounds, bounded, scales, initial, up, strategy, eps2, precision, maxCalls, count,
    goal: 0.002 * Math.max(tolerance * up, eps2), tolerance, best, evaluate, expand,
    gradient: p.gradient ? gradient : undefined,
    exhausted: () => count.calls >= maxCalls,
  };
}
export type Run = ReturnType<typeof prepare>;

// Profile fits use the unscaled inverse Hessian in free coordinates.
export interface State {
  minimum: Minimum;
  free: number[];
  x: Vector;
  inverse?: Vector;
}

/** Minuit reports the average of both transformed displacements for bounded
 * errors. Its covariance instead uses the local derivatives of the map. */
export function report(run: Run, r: Result): State {
  const { free, n, size, up, bounds, eps2 } = run;
  const position = run.expand(r.x).slice();
  const covariance = r.inverse && new Float64Array(size * size);
  const errors = new Float64Array(size);
  const atLimit: number[] = [];
  for (let i = 0; i < n; i++) {
    const a = free[i], x = r.x[i], [lo, hi] = bounds[i];
    const dx = r.inverse ? Math.sqrt(2 * up * r.inverse[i * n + i]) : r.spread?.[i] ?? NaN;
    if (run.bounded[i]) {
      const plus = dx > 1 && Number.isFinite(hi - lo) ? hi - lo : external(x + dx, bounds[i]) - position[a];
      errors[a] = (Math.abs(plus) + Math.abs(external(x - dx, bounds[i]) - position[a])) / 2;
      // Test in units of the parameter error. A small physical unit alone
      // does not imply proximity to a limit.
      const distance = Math.min(position[a] - lo, hi - position[a]);
      // Convert the SIMPLEX spread or MIGRAD stopping tolerance to an
      // uncertainty in the external coordinate before testing the bound.
      const resolution = Math.max(eps2, Math.sqrt((r.spread ? r.edm : run.goal) / up));
      if (distance === 0 || distance <= resolution * errors[a]) atLimit.push(a);
    } else errors[a] = dx;
    if (covariance && r.inverse) {
      const scale = 2 * up * derivative(x, bounds[i]);
      for (let j = 0; j < n; j++) {
        covariance[a * size + free[j]] = scale * r.inverse[i * n + j] * derivative(r.x[j], bounds[j]);
      }
    }
  }
  const minimum: Minimum = { position, errors, covariance, atLimit, quality: r.quality ?? 'none', ...run.count,
    value: r.value, valid: r.valid, status: r.status, edm: r.edm,
    criterion: r.spread ? 'spread' : 'edm', goal: run.goal };
  return { minimum, free, x: r.x, inverse: r.inverse };
}
