// SPDX-License-Identifier: LGPL-2.1-or-later
import { clamp, epsilon } from './problem.ts';
import { parabola, type Sample } from './parabola.ts';

/** MnFunctionCross locates an upward crossing of minimum + Up.
 * The origin is one estimated error from the minimum for MINOS, or the
 * midpoint of a chord for MnContours. Each trial profiles the other axes. */
export function crossing(evaluate: (t: number) => number, minimum: number, up: number,
                         limit: number, precision = epsilon) {
  const aim = minimum + up, tolerance = 0.01 * up;
  const near = (t: number) => 0.01 * Math.max(1, Math.abs(t));
  let calls = 0;
  function sample(t: number): Sample {
    t = Math.min(t, limit);
    calls++;
    return { t, f: evaluate(t) };
  }
  let p = sample(0);
  p.f = Math.max(p.f, minimum + 0.1 * up);
  const prediction = Math.sqrt(up / (p.f - minimum)) - 1;
  if (Math.abs(p.f - aim) < tolerance) return prediction;
  let q = sample(clamp(prediction, -0.5, 1));
  let slope = (q.f - p.f) / (q.t - p.t);

  // Extrapolate with a secant until three points straddle the level.
  while (calls < 15 && Number.isFinite(slope)) {
    for (let i = 1; slope < 0 && calls < 15; i++) {
      p = q;
      q = sample(p.t + 0.2 * i);
      slope = (q.f - p.f) / (q.t - p.t);
    }
    let t = q.t + (aim - q.f) / slope;
    const distance = Math.min(Math.abs(aim - p.f), Math.abs(aim - q.f));
    if (Math.min(Math.abs(t - p.t), Math.abs(t - q.t)) < near(t) && distance < tolerance) return t;
    t = clamp(t, Math.min(p.t, q.t) - 1, Math.max(p.t, q.t) + 1);
    if (!Number.isFinite(t)) return;
    const r = sample(t);
    const points = [p, q, r];
    const error = (point: Sample) => Math.abs(point.f - aim);
    let best = r, worst = p;
    for (const point of points) {
      if (error(point) < error(best)) best = point;
      if (error(point) > error(worst)) worst = point;
    }
    const below = points.filter(v => v.f < aim).length;
    if (below === 0 || below === 3) {
      if (best !== r) {
        if (below === 0) return;
        q = r;
      } else {
        if (worst === p) p = r;
        else q = r;
        slope = (q.f - p.f) / (q.t - p.t);
      }
      continue;
    }

    // Choose the root with a positive derivative, then keep the closest
    // points on each side and replace the third point.
    do {
      const { a, b, c } = parabola(points[0], points[1], points[2]);
      const disc = b * b - 4 * a * (c - aim);
      if (!(disc >= precision)) return;
      const derivative = Math.sqrt(disc);
      t = a === 0 ? (aim - c) / b : (derivative - b) / (2 * a);
      const width = near(t);
      if (Math.abs(t - best.t) < width && error(best) < tolerance) return t;
      points.sort((x, y) => x.f - y.f);
      const k = points[1].f > aim ? 0 : 1;
      const left = points[k], right = points[k + 1], out = k === 0 ? 2 : 0;
      if (Math.max(error(points[0]), error(points[2])) > 10 * error(points[out])) {
        t = 0.5 * (t + 0.5 * (left.t + right.t));
      }
      const gap = Math.min(0.1 * width, tolerance / derivative);
      t = left.t + gap > right.t - gap ? (left.t + right.t) / 2 : clamp(t, left.t + gap, right.t - gap);
      best = points[out] = sample(t);
    } while (calls < 15);
  }
}
