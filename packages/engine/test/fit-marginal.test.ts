'use strict';

import type { Curvature, Curve, Problem } from '../fit-types';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { maximize } = require('../fit-mode.ts');
const { profile, marginal, contour } = require('../fit-marginal.ts');
const { inla, sampleInla, sampleNestedLaplace } = require('../fit-inla.ts');
const { stateFromKey } = require('../rng.ts');
const { makePhiloxPrngAdapter } = require('../sampler.ts');
const { integral } = require('../scalar-quadrature.ts');

function seeded() { return makePhiloxPrngAdapter(stateFromKey(73, 121)); }
function mean(points: Float64Array[], f: (p: Float64Array) => number) {
  return points.reduce((sum, p) => sum + f(p), 0) / points.length;
}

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

test('joint INLA draws preserve correlations and fixed coordinates with or without a hyperparameter', () => {
  const mode = maximize(gaussian);
  for (const field of [[0, 1], [0]]) {
    const { draws } = sampleInla(gaussian, mode, field, 4000, seeded());
    near(mean(draws, ([z, x]) => (z - 6) * (x - 3)), 8, 0.6);
    near(mean(draws, ([z, x]) => (z - 2*x)**2), 1, 0.07);
    assert.ok(draws.every((p: Float64Array) => p[2] === 3));
  }
});

test('nested Laplace treats a zero Poisson rate as zero mass for a positive count', () => {
  const model: Problem = {
    initial: Float64Array.of(1), lower: Float64Array.of(-Infinity), upper: Float64Array.of(Infinity),
    valueGrad: ([x]) => ({ value: Math.log(Math.max(0, x)) - x - x*x/2, grad: [1/x - 1 - x] }),
  };
  const { draws } = sampleNestedLaplace(model, maximize(model), 1, 1000, seeded());
  assert.ok(draws.every(([x]: Float64Array) => x > 0));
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
  const { draws } = sampleInla(model, maximize(model), [1], 4000, seeded());
  assert.ok(new Set(draws.map(([x]: Float64Array) => x)).size > 3900);
  near(mean(draws, ([x]) => x), 0.505, 0.02);
  near(mean(draws, ([x, z]) => 2*(x*z)**2), 1, 0.07);
});

test('INLA integrates correlated hyperparameters and holds fixed inputs constant', () => {
  // a ~ N(0,1), b = 3a + N(0,1), z = a+b+c + N(0,4).
  const model: Problem = {
    initial: Float64Array.of(0, 3, 0, 3), lower: Float64Array.of(-Infinity, -Infinity, -Infinity, 3),
    upper: Float64Array.of(Infinity, Infinity, Infinity, 3),
    valueGrad([a, z, b, c]) {
      const r = b - 3*a, e = z - a - b - c;
      return { value: 1200 - (a*a + r*r + e*e/4)/2, grad: [-a + 3*r + e/4, -e/4, -r + e/4, e/4] };
    },
  };
  const mode = maximize(model);
  const field = inla(model, mode, 1, 0.95, [1]);
  const hyper = inla(model, mode, 2, 0.95, [1]);
  for (const sign of [-1, 1]) {
    const end = sign < 0 ? 'lower' : 'upper';
    near(field[end], 3 + sign * 1.959964 * Math.sqrt(21), 0.01);
    near(hyper[end], sign * 1.959964 * Math.sqrt(10), 0.002);
  }
  const fixed = { ...model, lower: model.lower.slice(), upper: model.upper.slice() };
  fixed.lower[0] = fixed.upper[0] = fixed.lower[2] = fixed.upper[2] = 0;
  near(inla(fixed, mode, 1, 0.95, [1]).upper, 3 + 2 * 1.959964, 1e-6);
});

test('INLA retains the Gaussian volume and bound transforms when the joint mode fails', () => {
  // The field scale s = b / (1 + a) tends to zero as b → 0. Integrating out
  // z leaves independent Exp(1) and Uniform(0,1) hyperparameters.
  const model: Problem = {
    initial: Float64Array.of(1, 0.5, 0), lower: Float64Array.of(0, 0, -Infinity),
    upper: Float64Array.of(Infinity, 1, Infinity),
    valueGrad([a, b, z]) {
      const t = (1 + a) / b, r = z*t;
      return { value: -a + Math.log(t) - r*r/2, grad: [(1 - r*r)/(1 + a) - 1, (r*r - 1)/b, -r*t] };
    },
  };
  const mode = maximize(model);
  const xp = inla(model, mode, 0, 0.9, [2]);
  const uniform = inla(model, mode, 1, 0.9, [2]);
  near(xp.lower, -Math.log(0.95), 0.001);
  near(xp.upper, -Math.log(0.05), 0.002);
  near(uniform.lower, 0.05, 0.001);
  near(uniform.upper, 0.95, 0.001);
  const { draws } = sampleInla(model, mode, [2], 5000, seeded());
  near(mean(draws, ([a]) => a), 1, 0.05);
  near(mean(draws, ([, b]) => b), 0.5, 0.02);
  near(mean(draws, ([a, b, z]) => (z * (1 + a) / b)**2), 1, 0.07);
});

test('joint INLA draws retain broad tails on real hyperparameter axes', () => {
  // Two independent standard Cauchy hyperparameters and one standard Normal effect.
  const model: Problem = {
    initial: new Float64Array(3), lower: new Float64Array(3).fill(-Infinity),
    upper: new Float64Array(3).fill(Infinity),
    valueGrad: ([a, b, z]) => ({
      value: -Math.log1p(a*a) - Math.log1p(b*b) - z*z/2,
      grad: [-2*a/(1+a*a), -2*b/(1+b*b), -z],
    }),
  };
  const { draws } = sampleInla(model, maximize(model), [2], 10000, seeded());
  const threshold = Math.tan(0.495 * Math.PI);
  for (const i of [0, 1]) near(mean(draws, p => Number(Math.abs(p[i]) > threshold)), 0.01, 0.005);
});

test('INLA covers a field whose conditional spread grows in the tail', () => {
  // a ~ Exp(1), log(b) | a ~ N(0,a² + 0.04), z | b ~ N(log(b),1).
  const model: Problem = {
    initial: Float64Array.of(1, 1, 0), lower: Float64Array.of(0, 0, -Infinity),
    upper: Float64Array.of(Infinity, Infinity, Infinity),
    valueGrad([a, b, z]) {
      const t = Math.log(b), v = a*a + 0.04, r = z - t;
      return { value: -t - a - (Math.log(v) + t*t/v + r*r)/2,
        grad: [-1 + a*(t*t/v - 1)/v, (r - t/v - 1)/b, -r] };
    },
  };
  const curve = inla(model, maximize(model), 2, 0.95, [2]);
  const erfc = require('@stdlib/math-base-special-erfc');
  const survival = (z: number) => integral((a: number) =>
    Math.exp(-a) * erfc(z / Math.sqrt(2 * (1.04 + a*a))) / 2, 0, 45);
  near(survival(curve.lower), 0.975, 1e-4);
  near(survival(curve.upper), 0.025, 1e-4);
});

test('three free hyperparameters give increasing physical axes and the full field variance', () => {
  // a = −Exp(1), z = b + c + independent noise, all three Normals standard.
  const model: Problem = {
    initial: Float64Array.of(-1, 0, 0, 0), lower: new Float64Array(4).fill(-Infinity),
    upper: Float64Array.of(0, Infinity, Infinity, Infinity),
    valueGrad([a, b, c, z]) {
      const r = z - b - c;
      return { value: a - (r*r + b*b + c*c)/2, grad: [1, r-b, r-c, -r] };
    },
  };
  const mode = maximize(model);
  const a: Curve = inla(model, mode, 0, 0.95, [3]);
  assert.ok(a.x.every((x, i) => x < 0 && (!i || x > a.x[i - 1])));
  near(Math.exp(a.lower), 0.025, 2e-4);
  near(Math.exp(a.upper), 0.975, 2e-4);
  const z = inla(model, mode, 3, 0.95, [3]);
  near(z.upper, 1.959964 * Math.sqrt(3), 0.01);
  near(z.lower, -1.959964 * Math.sqrt(3), 0.01);
});

test('a joint contour uses two degrees of freedom and refits the third coordinate', () => {
  // x ~ N(0,1), y|x ~ N(4x, 0.25²), z|x,y ~ N(x + y, 0.5²).
  const model: Problem = {
    initial: new Float64Array(3), lower: new Float64Array(3).fill(-Infinity),
    upper: new Float64Array(3).fill(Infinity),
    valueGrad([x, y, z]) {
      const r = y - 4*x, e = z - x - y;
      return { value: -(x*x + 16*r*r + 4*e*e)/2, grad: [-x + 64*r + 4*e, -16*r + 4*e, -4*e] };
    },
  };
  const mass = 0.873, cutoff = -2 * Math.log(1 - mass);
  const { points } = contour(model, maximize(model), 0, 1, mass);
  assert.deepEqual(points[0], points.at(-1));
  assert.ok(points.length > 10);
  for (const [x, y] of points) near(x*x + 16*(y - 4*x)**2, cutoff, 2e-6);
  near(Math.max(...points.map(([x]: number[]) => x)), Math.sqrt(cutoff), 1e-6);
});

test('a joint profile meets both physical bounds when the maximum is in a corner', () => {
  const model: Problem = {
    initial: new Float64Array(2), lower: new Float64Array(2), upper: Float64Array.of(Infinity, Infinity),
    valueGrad: ([x, y]) => ({ value: -x - 2*y, grad: [-1, -2] }),
  };
  const { points, note } = contour(model, maximize(model), 0, 1, 0.95);
  assert.match(note, /bound/);
  assert.ok(points.some(([x, y]: number[]) => x === 0 && y === 0));
  for (const [x, y] of points) {
    assert.ok(x >= 0 && y >= 0);
    if (y > 0) near(x + 2*y, -Math.log(0.05), 1e-6);
  }
});

test('the Poisson profile reaches zero signal after refitting the background off its bound', () => {
  // At x = 0 the MLE b = 0 gives zero likelihood, but the refit gives b = 1/2.
  const model: Problem = {
    initial: Float64Array.of(1, 0), lower: new Float64Array(2), upper: Float64Array.of(Infinity, Infinity),
    valueGrad([x, b]) {
      const t = x + b;
      return { value: Math.log(t) - x - 2*b, grad: [1/t - 1, 1/t - 2] };
    },
  };
  const curve = profile(model, maximize(model), 0, 0.95);
  assert.equal(curve.lower, 0);
  near(curve.y[0], 2 * Math.log(2), 1e-8);
});

test('a joint contour can move a nuisance coordinate onto its active bound', () => {
  const model: Problem = {
    initial: new Float64Array(3), lower: Float64Array.of(-Infinity, 0, 0),
    upper: new Float64Array(3).fill(Infinity),
    valueGrad([x, y, z]) {
      const r = y + 2*x, s = z - x - y;
      return { value: -(x*x + r*r + s*s)/2, grad: [-x - 2*r + s, -r + s, -s] };
    },
  };
  const { points, limit } = contour(model, maximize(model), 0, 1, 0.95);
  for (const [x, y] of points) {
    const score = x*x + (y + 2*x)**2 + Math.min(0, x+y)**2;
    if (y === 0) assert.ok(score < limit + 1e-6);
    else near(score, limit, 1e-6);
  }
});

test('a zero-rate trial inside an unbounded domain brackets the Poisson crossing', () => {
  const model: Problem = {
    initial: new Float64Array(2), lower: new Float64Array(2).fill(-Infinity),
    upper: new Float64Array(2).fill(Infinity),
    valueGrad([x, y]) {
      const rate = Math.max(0, 1 + x);
      return { value: Math.log(rate) - rate - y*y/2, grad: [1/rate - 1, -y] };
    },
  };
  const mode = maximize(model);
  const x = profile(model, mode, 0, 0.95).lower;
  near(2 * (x - Math.log1p(x)), 1.959964**2, 1e-6);
  const [u] = contour(model, mode, 0, 1, 0.95).points[0];
  near(u - Math.log1p(u), -Math.log(0.05), 1e-6);
});
