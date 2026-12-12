'use strict';

import type { Curvature, Curve, Problem } from '../fit-types';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { maximize } = require('../fit-mode.ts');
const { profile, marginal } = require('../fit-marginal.ts');
const { inla } = require('../fit-inla.ts');
const { integral } = require('../scalar-quadrature.ts');

function near(actual: number, expected: number, tolerance: number) {
  assert.ok(Math.abs(actual - expected) < tolerance, `${actual} ≠ ${expected}`);
}

// x ~ N(c, 4), z | x ~ N(2x, 1), with c fixed at 3. Holding z fixed
// would give x variance 4/17, and freeing c would make the profile flat.
const gaussian: Problem = {
  initial: Float64Array.of(6, 3, 3), lower: Float64Array.of(-Infinity, -Infinity, 3),
  upper: Float64Array.of(Infinity, Infinity, 3),
  valueGrad([z, x, c]) {
    const r = z - 2 * x;
    return { value: 1200 - ((x - c) ** 2 / 4 + r * r) / 2, grad: [-r, 2 * r - (x - c) / 4, (x - c) / 4] };
  },
};

test('a Gaussian profile refits the nuisance and solves the likelihood-ratio cutoff', () => {
  const curve: Curve = profile(gaussian, maximize(gaussian), 1, 0.95);
  near(curve.lower, 3 - 2 * 1.95996398454, 1e-6);
  near(curve.upper, 3 + 2 * 1.95996398454, 1e-6);
  curve.x.forEach((x, i) => near(curve.y[i], (x - 3) ** 2 / 4, 1e-8));
});

test('a boundary maximum has a physical endpoint and a one-sided profile', () => {
  const rate: Problem = {
    initial: Float64Array.of(0), lower: Float64Array.of(0), upper: Float64Array.of(Infinity),
    valueGrad: ([x]) => ({ value: -2 * x, grad: [-2] }),
  };
  const curve = profile(rate, maximize(rate), 0, 0.6826894921370859);
  assert.equal(curve.lower, 0);
  assert.match(curve.note, /lower bound/i);
  near(curve.upper, 0.25, 1e-7);
});

test('a large offset can limit the attainable profile cutoff', () => {
  const mean = 1e10;
  const peak: Problem = {
    initial: Float64Array.of(mean), lower: Float64Array.of(-Infinity), upper: Float64Array.of(Infinity),
    valueGrad: ([x]) => ({ value: -0.5 * (x - mean) ** 2, grad: [mean - x] }),
  };
  const curve = profile(peak, maximize(peak), 0, 0.95);
  assert.match(curve.note, /precision/);
  near(curve.upper - mean, 1.95996398454, Number.EPSILON * mean);
});

test('the Gaussian marginal recovers the full variance and supplies conditional Gaussians', () => {
  const means = new Map<number, number>();
  const curve: Curve = marginal(gaussian, maximize(gaussian), 1, 0.95,
    (x: number, position: Float64Array, info: Curvature) => {
      near(info.covariance[0], 1, 1e-8);
      means.set(x, position[0]);
    });
  near(curve.lower, 3 - 2 * 1.95996398454, 2e-4);
  near(curve.upper, 3 + 2 * 1.95996398454, 2e-4);
  curve.x.forEach((x, i) => {
    near(means.get(x)!, 2 * x, 1e-6);
    near(curve.y[i], Math.exp(-((x - 3) ** 2) / 8) / Math.sqrt(8 * Math.PI), 2e-6);
  });
});

test('a varying nuisance scale gives the equal-tailed interval from direct integration', () => {
  const skew: Problem = {
    initial: Float64Array.of(0, 0), lower: Float64Array.of(0, -Infinity),
    upper: Float64Array.of(Infinity, Infinity),
    valueGrad([x, z]) {
      const s = 1 + x;
      return { value: -x - (z / s) ** 2 / 2, grad: [(z / s) ** 2 / s - 1, -z / (s * s)] };
    },
  };
  const curve = marginal(skew, maximize(skew), 0, 0.9);
  // Integrate the joint density over ±9 conditional standard deviations.
  const density = (x: number) => integral((z: number) => Math.exp(-x - (z / (1 + x)) ** 2 / 2),
    -9 * (1 + x), 9 * (1 + x));
  const total = integral(density, 0, 40);
  near(curve.y[0], density(0) / total, 1e-5);
  near(integral(density, 0, curve.lower) / total, 0.05, 2e-5);
  near(integral(density, 0, curve.upper) / total, 0.95, 2e-5);
});

test('a narrow Gamma posterior resolves both tails including the zero-density endpoint', () => {
  const scale = 1e-8;
  const gamma: Problem = {
    initial: Float64Array.of(scale), lower: Float64Array.of(0), upper: Float64Array.of(Infinity),
    valueGrad: ([x]) => ({ value: Math.log(x) - x / scale, grad: [1 / x - 1 / scale] }),
  };
  const curve = marginal(gamma, maximize(gamma), 0, 0.9999);
  const survival = (x: number) => (1 + x / scale) * Math.exp(-x / scale);
  near(survival(curve.lower), 0.99995, 1e-8);
  near(survival(curve.upper), 0.00005, 1e-8);
});

test('INLA resolves narrow conditional Gaussians even for a flat hyperparameter density', () => {
  // The field is a uniform [0,1] variable plus N(0, 0.01²) noise.
  const field: Problem = {
    initial: Float64Array.of(0.5, 0.5), lower: Float64Array.of(0, -Infinity),
    upper: Float64Array.of(1, Infinity),
    valueGrad: ([x, z]) => ({
      value: -5000 * (x - z) ** 2, grad: [10000 * (z - x), 10000 * (x - z)],
    }),
  };
  const curve: Curve = inla(field, maximize(field), 1, 0.9, [1]);
  near(curve.lower, 0.05, 1e-6);
  near(curve.upper, 0.95, 1e-6);
  curve.x.forEach((x, i) => { if (x > 0.1 && x < 0.9) near(curve.y[i], 1, 1e-5); });
});

test('a failed nuisance fit and an improper marginal cannot yield intervals', () => {
  const mode = maximize(gaussian);
  assert.throws(() => profile({ ...gaussian, maxIterations: 0 }, mode, 1, 0.95), /refit/i);
  const flat = { ...gaussian, valueGrad: ([z]: Float64Array) => ({ value: -z * z, grad: [-2 * z, 0, 0] }) };
  assert.throws(() => marginal(flat, maximize(flat), 1, 0.95), /tail/i);
});

test('the connected profile ends at the first crossing between two modes', () => {
  const x: Problem = {
    initial: Float64Array.of(1 / 16), lower: Float64Array.of(-Infinity), upper: Float64Array.of(Infinity),
    valueGrad: ([t]) => ({ value: -5e5 * (t*t - 1/256) ** 2, grad: [-2e6 * t * (t*t - 1/256)] }),
  };
  const curve = profile(x, maximize(x), 0, 0.95);
  near(curve.lower, Math.sqrt(1/256 - 0.001 * 1.95996398454), 1e-7);
});

test('INLA resolves changes in conditional variance under a uniform hyperparameter marginal', () => {
  // Integrate P(z > q | x) = erfc(q x) / 2 over x in [0.01, 1].
  const model: Problem = {
    initial: Float64Array.of(1, 0), lower: Float64Array.of(0.01, -Infinity), upper: Float64Array.of(1, Infinity),
    valueGrad: ([x, z]) => ({ value: Math.log(x) - x*x*z*z, grad: [1/x - 2*x*z*z, -2*x*x*z] }),
  };
  const interval = inla(model, maximize(model), 1, 0.99, [1]);
  const erfc = require('@stdlib/math-base-special-erfc');
  const upperTail = (x: number) => erfc(interval.upper * x) / 2;
  near(integral(upperTail, 0.01, 1) / 0.99, 0.005, 1e-6);
  near(interval.lower, -interval.upper, 1e-6);
});
