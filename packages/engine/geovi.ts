'use strict';

// Frank, Leike & Enßlin (2021), Algorithms 1–2. https://arxiv.org/abs/2105.10470
import type { Response } from './gradient-types';
const { dot, addScaled } = require('./lbfgs.ts');
type Vector = Float64Array;

/** Invert r + Aᵀ(x(m+r) − x(m)) = z, with A = Dx(m) and z ~ N(0,M).
 * M = I + AᵀA stays fixed during each solve, including the whitening of x. */
function geometricInverse(center: Vector, a: Response, solve: (v: Vector) => Vector, check: () => void, linearFallback = false) {
  const x = a.geometry;
  if (!x) throw new Error('Prepare the geoVI target with fisher: true and geometric: true.');
  const { at, forward, reject } = x;
  const origin = at(center);
  const d = center.length;
  const tolerance = d * 1e-8; // RMS residual at most 1e-4 in the inverse metric.
  return (z: Vector, start: Vector) => {
    function evaluate(r: Vector) {
      check();
      const q = center.map((v, i) => v + r[i]);
      let change: Vector;
      try {
        change = at(q);
      } catch (error) {
        if (!reject) throw error;
        reject(error, q);
        return null;
      }
      if (!change.every(Number.isFinite)) return null;
      addScaled(change, origin, -1);
      const residual = z.map((v, i) => v - r[i]);
      addScaled(residual, a.transpose(change), -1);
      if (!residual.every(Number.isFinite)) return null;
      const u = solve(residual);
      return { q, r, residual, u, norm: dot(residual, u) };
    }

    function step(point: NonNullable<ReturnType<typeof evaluate>>) {
      const { q, residual, u, norm } = point;
      const basis: { v: Vector; image: Vector; dual: Vector; scale: number }[] = [];
      const direction = new Float64Array(d);
      let v = u.slice(), remaining = norm;
      // Minimize the linearized residual directly. Orthogonalize the images
      // of the preconditioned Krylov vectors in the M⁻¹ inner product.
      for (let i = 0; i < Math.min(d, 24); i++) {
        check();
        const image = a.transpose(forward(q, v)).slice();
        addScaled(image, v, 1);
        for (const old of basis) {
          const projection = dot(image, old.dual) / old.scale;
          addScaled(image, old.image, -projection);
          addScaled(v, old.v, -projection);
        }
        const dual = solve(image);
        const scale = dot(image, dual);
        if (!(scale > 0) || !Number.isFinite(scale)) break;
        const alpha = dot(residual, dual) / scale;
        addScaled(direction, v, alpha);
        remaining -= alpha * alpha * scale;
        if (remaining <= norm * 0.01) break;
        basis.push({ v, image, dual, scale });
        v = dual.slice();
      }
      return direction;
    }

    // Preserve the exact linear draw. For a curved map, start near the
    // center to stay on its branch, without scaling the target noise.
    const distance = Math.sqrt(dot(start, z) / d);
    let point = evaluate(start);
    if (distance > 1 && (!point || point.norm > tolerance)) {
      point = evaluate(start.map(v => v / distance));
    }
    point ??= evaluate(new Float64Array(d));
    let steps = 0;
    while (point && point.norm > tolerance && steps < 40) {
      check();
      const direction = step(point);
      // Near a fold a Newton step can jump to a remote root. Allow one
      // RMS unit, or the length of the linear correction if larger.
      const projected = a.forward(direction);
      const length = Math.sqrt((dot(direction, direction) + dot(projected, projected)) / d);
      const radius = Math.max(1, Math.sqrt(point.norm / d));
      let next = null;
      for (let scale = Math.min(1, radius / length); scale > 1e-6; scale *= 0.5) {
        const trial = evaluate(point.r.map((v, i) => v + scale * direction[i]));
        if (trial && trial.norm < point.norm) {
          next = trial;
          break;
        }
      }
      if (!next) break;
      point = next;
      steps++;
    }
    if (point && point.norm <= tolerance) {
      return { delta: point.r, rms: Math.sqrt(point.norm / d), steps };
    }
    // A folded map can miss z. Reuse its linear solution M⁻¹z only on
    // request. Redrawing until a root exists would condition the noise.
    if (linearFallback) return { delta: start, rms: null, steps };
    const rms = Math.sqrt((point?.norm ?? Infinity) / d);
    throw new Error('The geoVI inverse did not converge (RMS residual ' + rms.toPrecision(3)
      + '). Choose “Use MGVI (hybrid)” under “if inverse fails”, or use MGVI.');
  };
}

module.exports = { geometricInverse };
