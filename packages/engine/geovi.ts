'use strict';

// Frank, Leike & Enßlin (2021), Algorithms 1–2. https://arxiv.org/abs/2105.10470
import type { Pair, Response } from './gradient-types';
const { dot, addScaled, searchDirection, lineSearch, updateHistory } = require('./lbfgs.ts');
type Vector = Float64Array;

/** Invert r + Aᵀ(x(m+r) − x(m)) = z, with A = Dx(m) and z ~ N(0,M).
 * M = I + AᵀA stays fixed during each solve, including the whitening of x. */
function geometricInverse(center: Vector, a: Response, solve: (v: Vector) => Vector, check: () => void) {
  const x = a.geometry;
  if (!x) throw new Error('Prepare the geoVI target with fisher: true and geometric: true.');
  const { at, forward, transpose, reject } = x;
  const origin = at(center);
  return (z: Vector, start: Vector) => {
    function objective(r: Vector) {
      check();
      const q = center.map((v, i) => v + r[i]);
      const invalid = { value: -Infinity, grad: new Float64Array(r.length) };
      try {
        const change = at(q);
        if (!change.every(Number.isFinite)) return invalid;
        addScaled(change, origin, -1);
        const residual = z.map((v, i) => v - r[i]);
        addScaled(residual, a.transpose(change), -1);
        if (!residual.every(Number.isFinite)) return invalid;
        const u = solve(residual);
        const value = -0.5 * dot(residual, u);
        const grad = transpose(q, a.forward(u)).slice();
        addScaled(grad, u, 1);
        return { value, grad };
      } catch (error) {
        if (!reject) throw error;
        reject(error, q);
        return invalid;
      }
    }
    const history: Pair[] = [];
    // Start near the expansion point even for a large excitation. This bounds
    // only the starting guess. The solve still targets the full Gaussian noise.
    const distance = Math.sqrt(dot(start, z) / center.length);
    let point = { position: start, ...objective(start) };
    for (let steps = 0; steps <= 50; steps++) {
      const rms = Math.sqrt(-2 * point.value / center.length);
      if (rms <= 1e-4) return { delta: point.position, rms, steps };
      if (!steps && distance > 1) {
        const position = start.map(v => v / distance);
        point = { position, ...objective(position) };
      }
      if (!Number.isFinite(point.value) || steps === 50) break;
      const direction = searchDirection(point.grad, history, solve);
      // Size the first trial using the directional Gauss–Newton curvature.
      // A unit step can cross a fold and converge on a different branch.
      const q = center.map((v, i) => v + point.position[i]);
      const tangent = a.transpose(forward(q, direction)).slice();
      addScaled(tangent, direction, 1);
      const scale = dot(point.grad, direction) / dot(tangent, solve(tangent));
      if (scale > 0 && scale < 1) {
        for (let i = 0; i < direction.length; i++) direction[i] *= scale;
      }
      const next = lineSearch(objective, point, direction);
      if (!next) break;
      updateHistory(point, next, history, 16);
      point = next;
    }
    const residual = Math.sqrt(-2 * point.value / center.length);
    throw new Error('The geoVI inverse did not converge (RMS residual ' + residual.toPrecision(3)
      + '). Try MGVI for a linear approximation.');
  };
}

module.exports = { geometricInverse };
