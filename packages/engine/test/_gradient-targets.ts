'use strict';

// Closed-form targets and estimators shared by the gradient-sampler tests.

const philox = require('../rng.ts');

function random(seed: number) {
  let state = philox.stateFromKey(seed, 29);
  return () => {
    const [value, next] = philox.nextUniform(state);
    state = next;
    return value;
  };
}

/**
 * N(m, S) with m_i = shift, S_ij = sd_i sd_j rho^|i-j| and sd from 1 to maxSd.
 * The AR(1) correlation matrix has a tridiagonal inverse, so the score is
 * exact without a matrix solve.
 */
function gaussian(d: number, rho: number, shift = 1, maxSd = 2) {
  const sd = Array.from({ length: d }, (_, i) => 1 + (maxSd - 1) * i / Math.max(1, d - 1));
  const mean = new Array(d).fill(shift);
  const c = 1 / (1 - rho * rho);
  const valueGrad = (q: Float64Array) => {
    const z = Array.from(q, (x, i) => (x - shift) / sd[i]);
    const grad = new Float64Array(d);
    let value = 0;
    for (let i = 0; i < d; i++) {
      const diagonal = i === 0 || i === d - 1 ? 1 : 1 + rho * rho;
      const pz = c * (diagonal * z[i] - rho * ((z[i - 1] ?? 0) + (z[i + 1] ?? 0)));
      value -= 0.5 * z[i] * pz;
      grad[i] = -pz / sd[i];
    }
    return { value, grad };
  };
  return { valueGrad, sd, mean, cov: (i: number, j: number) => sd[i] * sd[j] * rho ** Math.abs(i - j) };
}

/** Mean, variance and the iid standard error of the mean. */
function moments(values: ArrayLike<number>) {
  const n = values.length;
  let m = 0;
  for (let i = 0; i < n; i++) m += values[i] / n;
  let v = 0;
  for (let i = 0; i < n; i++) v += (values[i] - m) ** 2 / (n - 1);
  return { mean: m, variance: v, se: Math.sqrt(v / n) };
}

/** Run SVGD from the Pathfinder start in whitened coordinates, as the dispatch does. */
async function whitenedSvgd(valueGrad: any, d: number, rng: () => number, n: number, options: any) {
  const { sampleSvgd, svgdStart } = require('../svgd.ts');
  const start = svgdStart(valueGrad, (q: Float64Array) => valueGrad(q).value, n, d, rng);
  const { wrap, toZ, toX } = start.whitening;
  const r = await sampleSvgd(wrap(valueGrad), start.initial.map(toZ), rng, options);
  return { ...r, draws: r.draws.map(toX), start };
}

/** n points uniform in (-2, 2)^d. */
function uniformStart(n: number, d: number, rng: () => number) {
  return Array.from({ length: n }, () => Float64Array.from({ length: d }, () => 4 * rng() - 2));
}

module.exports = { random, gaussian, moments, whitenedSvgd, uniformStart };
