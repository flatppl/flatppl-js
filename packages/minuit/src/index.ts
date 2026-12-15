// SPDX-License-Identifier: LGPL-2.1-or-later
/*! Minuit • LGPL-2.1-or-later • See minuit/NOTICE, minuit/LICENSE and minuit/src alongside this bundle. */
// Portable TypeScript port of the numerical core of Minuit2. See NOTICE
// for the reference revisions. A fit owns its point and parameter settings.
import { type Limits, type State, type Problem } from './problem.ts';
import { hesse, optimize, scan, type Method } from './optimize.ts';
import { contour, minos, profile } from './profile.ts';

export type { Problem, Limits, Minimum, Quality, Vector } from './problem.ts';
export type { Method } from './optimize.ts';
export type { Side, Interval, Contour } from './profile.ts';

/** Minimization and error analysis for a scalar FCN. Parameter indices are
 * zero-based. Each search starts from the last point, including after SCAN. */
export class Minuit {
  private problem: Problem;
  private fitted?: State;

  constructor(options: Problem) {
    this.problem = { ...options, initial: Float64Array.from(options.initial),
      steps: options.steps && Float64Array.from(options.steps), fixed: options.fixed?.slice(),
      limits: options.limits?.map(([lo, hi]) => [lo, hi]) };
  }

  get minimum() { return this.fitted?.minimum; }

  private fit(method: Method) {
    this.fitted = optimize(this.problem, method, this.fitted?.inverse);
    const m = this.fitted.minimum;
    this.problem.initial = m.position.slice();
    return m;
  }

  migrad() { return this.fit('migrad'); }
  simplex() { return this.fit('simplex'); }
  minimize() { return this.fit('minimize'); }

  /** Estimate curvature at the current point. A failed error calculation
   * leaves the last fitted location and its convergence status intact. */
  hesse() {
    const state = hesse(this.problem);
    const h = state.minimum;
    if (this.fitted && h.valid) {
      this.fitted = { ...state, minimum: { ...this.fitted.minimum,
        covariance: h.covariance, errors: h.errors, quality: h.quality } };
    }
    return h;
  }

  /** Normalize the fitted external covariance. Fixed rows stay zero. */
  correlation() {
    const { covariance: v, position } = this.mode().minimum;
    if (!v) throw new Error('Run HESSE to obtain a covariance matrix.');
    const n = position.length;
    return v.map((value, k) => {
      const i = Math.floor(k / n), j = k % n;
      return value === 0 ? 0 : value / Math.sqrt(v[i * (n + 1)] * v[j * (n + 1)]);
    });
  }

  scan(index: number, range?: Limits, count?: number) {
    const points = scan(this.problem, index, range, count);
    const best = points.reduce((a, b) => b[1] < a[1] ? b : a);
    if (best !== points[0]) {
      const initial = Float64Array.from(this.problem.initial);
      initial[index] = best[0];
      this.problem.initial = initial;
      this.fitted = undefined;
    }
    return points;
  }

  private mode() {
    if (!this.fitted?.minimum.valid) throw new Error('Find a valid minimum before profiling.');
    return this.fitted;
  }

  minos(index: number, rise?: number) { return minos(this.problem, this.mode(), index, rise); }
  profile(index: number, values: readonly number[]) { return profile(this.problem, this.mode(), index, values); }
  contour(i: number, j: number, rise?: number, count?: number) {
    return contour(this.problem, this.mode(), i, j, rise, count);
  }
}
