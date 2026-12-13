'use strict';

const { cholesky } = require('./smc-sample.ts');

type GradientTarget = (q: Float64Array) => { value: number; grad: ArrayLike<number> };

/** Covariances in sampler settings use unconstrained coordinate order. */
function matrixData(rows: number[][], d: number, label: string) {
  if (rows.length !== d || !rows.every((row, i) => Array.isArray(row) && row.length === d &&
      row.every((x, j) => Number.isFinite(x) && x === rows[j]?.[i]))) {
    throw new Error(`${label} must be finite, symmetric and match the free coordinates`);
  }
  return Float64Array.from(rows.flat());
}

function covarianceFactor(values: number[] | number[][], d: number): Float64Array {
  const factor = new Float64Array(d * d);
  if (Array.isArray(values[0])) {
    const data = matrixData(values as number[][], d, 'Covariance');
    if (!cholesky(data, factor, d) || !factor.every(Number.isFinite)) {
      throw new Error('Covariance must be positive definite');
    }
  } else {
    const variances = values as number[];
    if (variances.length !== d || !variances.every(x => Number.isFinite(x) && x > 0)) {
      throw new Error('Supply one positive variance per free coordinate');
    }
    for (let i = 0; i < d; i++) factor[i * d + i] = Math.sqrt(variances[i]);
  }
  return factor;
}

/**
 * The affine map x = m + L z, with L L' the pooled covariance (dense) or its
 * diagonal. In z the target is near N(0, I), so the steps and the isotropic
 * kernel are dimensionless there. Scores map as grad_z = L' grad_x.
 */
function whitening(center: Float64Array, covariance: Float64Array, dense: boolean) {
  const d = center.length;
  let factor: Float64Array | null = null;
  if (dense) {
    factor = new Float64Array(d * d);
    if (!cholesky(covariance, factor, d) || !factor.every(Number.isFinite)) factor = null;
  }
  const sd = Float64Array.from({ length: d }, (_, i) => Math.sqrt(dense ? covariance[i * d + i] : covariance[i]));
  if (!sd.every(v => v > 0 && Number.isFinite(v))) throw new Error('Whitening requires finite positive variances.');
  const toXInto = (z: ArrayLike<number>, x: Float64Array) => {
    x.set(center);
    for (let i = 0; i < d; i++) {
      if (!factor) { x[i] += sd[i] * z[i]; continue; }
      for (let j = 0; j <= i; j++) x[i] += factor[i * d + j] * z[j];
    }
    return x;
  };
  const toX = (z: ArrayLike<number>) => toXInto(z, new Float64Array(d));
  const toZ = (x: ArrayLike<number>) => {
    const z = new Float64Array(d);
    for (let i = 0; i < d; i++) {
      let r = x[i] - center[i];
      if (!factor) { z[i] = r / sd[i]; continue; }
      for (let j = 0; j < i; j++) r -= factor[i * d + j] * z[j];
      z[i] = r / factor[i * d + i];
    }
    return z;
  };
  const pullback = (grad: ArrayLike<number>, out = new Float64Array(d)) => {
    for (let j = 0; j < d; j++) {
      if (!factor) { out[j] = sd[j] * grad[j]; continue; }
      let sum = 0;
      for (let i = j; i < d; i++) sum += factor[i * d + j] * grad[i];
      out[j] = sum;
    }
    return out;
  };
  const wrap = (valueGrad: GradientTarget): GradientTarget => (z: Float64Array) => {
    const { value, grad } = valueGrad(toX(z));
    return { value, grad: pullback(grad) };
  };
  return { dense: !!factor, toX, toXInto, toZ, pullback, wrap };
}

module.exports = { whitening, matrixData, covarianceFactor };
