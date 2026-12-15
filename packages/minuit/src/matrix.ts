// SPDX-License-Identifier: LGPL-2.1-or-later
// Dense, row-major symmetric matrices. Minuit stores *inverse curvature*
// internally. Multiplication by 2 Up belongs only at the user boundary.
import type { Vector } from './problem.ts';

export function dot(a: Vector, b: Vector) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export function multiply(v: Vector, x: Vector) {
  const n = x.length, y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let sum = 0;
    for (let j = 0; j < n; j++) sum += v[i * n + j] * x[j];
    y[i] = sum;
  }
  return y;
}

export function edm(v: Vector, g: Vector) {
  return 0.5 * dot(g, multiply(v, g));
}

/** Davidon's switch between the DFP and BFGS updates. Accumulate absolute
 * changes in one triangle, as in Minuit's packed error matrix. */
export function davidon(v: Vector, dx: Vector, dg: Vector, change: number) {
  const n = dx.length, vg = multiply(v, dg);
  const a = dot(dx, dg), b = dot(dg, vg);
  if (!(a > 0 && b > 0)) return change;
  let delta = 0, total = 0;
  for (let i = 0; i < n; i++) {
    const s = dx[i] / a, t = vg[i] / b;
    for (let j = 0; j <= i; j++) {
      let d = s * dx[j] - t * vg[j];
      if (a > b) d += b * (s - t) * (dx[j] / a - vg[j] / b);
      const value = v[i * n + j] + d;
      v[i * n + j] = v[j * n + i] = value;
      delta += Math.abs(d);
      total += Math.abs(value);
    }
  }
  return 0.5 * (change + delta / total);
}

/** Cholesky in scaled coordinates. Invert the triangular factor in place,
 * then form L^-T L^-1 after the MnPosDef eigenvalue check. */
function invert(a: Vector, n: number): Vector | undefined {
  const l = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = a[i * n + j];
      for (let k = 0; k < j; k++) sum -= l[i * n + k] * l[j * n + k];
      if (j === i && !(sum > 0)) return;
      l[i * n + j] = j === i ? Math.sqrt(sum) : sum / l[j * n + j];
    }
  }
  for (let i = 0; i < n; i++) {
    l[i * n + i] = 1 / l[i * n + i];
    for (let j = 0; j < i; j++) {
      let s = 0;
      for (let k = j; k < i; k++) s += l[i * n + k] * l[k * n + j];
      l[i * n + j] = -s * l[i * n + i];
    }
  }
  const v = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = 0;
      for (let k = i; k < n; k++) s += l[k * n + i] * l[k * n + j];
      v[i * n + j] = v[j * n + i] = s;
    }
  }
  return v;
}

/** Jacobi rotations on the normalized matrix give the extreme eigenvalues
 * used by MnPosDef to lift a nearly singular or indefinite Hessian. */
function padding(a: Vector, n: number, eps: number) {
  const b = a.slice();
  for (let pass = 0; pass < 50; pass++) {
    let changed = false;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < i; j++) {
        const d = b[i * n + j];
        if (Math.abs(d) <= Number.EPSILON * n) continue;
        changed = true;
        const tau = (b[j * n + j] - b[i * n + i]) / (2 * d);
        const t = (tau < 0 ? -1 : 1) / (Math.abs(tau) + Math.hypot(1, tau));
        const c = 1 / Math.sqrt(1 + t * t), s = c * t;
        b[i * n + i] -= t * d;
        b[j * n + j] += t * d;
        b[i * n + j] = b[j * n + i] = 0;
        for (let k = 0; k < n; k++) {
          if (k === i || k === j) continue;
          const x = b[i * n + k], y = b[j * n + k];
          b[i * n + k] = b[k * n + i] = c * x - s * y;
          b[j * n + k] = b[k * n + j] = s * x + c * y;
        }
      }
    }
    if (!changed) break;
  }
  let low = Infinity, high = 1;
  for (let i = 0; i < n; i++) {
    low = Math.min(low, b[i * n + i]);
    high = Math.max(high, b[i * n + i]);
  }
  return low > eps * high ? 0 : 0.001 * high - low;
}

export function inverseHessian(h: Vector, n: number, eps2: number) {
  if (!h.every(Number.isFinite)) return;
  if (n === 1 && h[0] < eps2 * eps2 / 4) return { inverse: Float64Array.of(1), forced: true };
  const eps = Math.max(1e-6, eps2);
  let min = Infinity;
  for (let i = 0; i < n; i++) min = Math.min(min, h[i * n + i]);
  const shift = min <= 0 ? 0.5 + eps - min : 0;
  const scale = new Float64Array(n);
  for (let i = 0; i < n; i++) scale[i] = 1 / Math.sqrt(h[i * n + i] + shift);
  const a = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    a[i * n + i] = 1;
    for (let j = 0; j < i; j++) a[i * n + j] = a[j * n + i] = h[i * n + j] * scale[i] * scale[j];
  }
  // MnPosDef compares the extreme eigenvalues of the scaled matrix.
  // A positive Cholesky pivot alone does not establish a usable covariance.
  const pad = padding(a, n, eps);
  for (let i = 0; i < n; i++) a[i * n + i] += pad;
  const inverse = invert(a, n);
  if (!inverse) return;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) inverse[i * n + j] *= scale[i] * scale[j];
  }
  return { inverse, forced: shift > 0 || pad > 0 };
}
