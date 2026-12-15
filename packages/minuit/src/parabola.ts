// SPDX-License-Identifier: LGPL-2.1-or-later
export type Sample = { t: number; f: number };

/** MnParabolaFactory centers the abscissae before interpolating. */
export function parabola(p: Sample, q: Sample, r: Sample) {
  const d12 = p.t - q.t, d13 = p.t - r.t, d23 = q.t - r.t;
  const mid = (p.t + q.t + r.t) / 3;
  const x = p.t - mid, y = q.t - mid, z = r.t - mid;
  const a = p.f / (d12 * d13) - q.f / (d12 * d23) + r.f / (d13 * d23);
  const b = -p.f * (y + z) / (d12 * d13) + q.f * (x + z) / (d12 * d23) - r.f * (x + y) / (d13 * d23);
  return { a, b: b - 2 * mid * a, c: p.f - a * x * x - b * x + mid * (mid * a - b) };
}
