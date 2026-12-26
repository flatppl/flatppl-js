'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { cdf, intervalProbability, logIntervalProbability, truncatedQuantile } = require('../forward-cdf.ts');
const { quantile } = require('../inverse-cdf.ts');

// distOp, params, [x...], scipy .cdf reference [F...] — fill from scipy.stats.
const CASES: [string, any, number[], number[]][] = [
  ['Normal',      { mu: 0, sigma: 1 },   [-2, -0.5, 0, 1, 3],   [0.022750, 0.308538, 0.5, 0.841345, 0.998650]],
  ['Exponential', { rate: 2 },           [0.05, 0.35, 1.0],     [0.095163, 0.503415, 0.864665]],
  ['Cauchy',      { location: 0, scale: 5 },  [-5, 0, 5],            [0.25, 0.5, 0.75]],
  ['Beta',        { alpha: 2, beta: 2 }, [0.1, 0.5, 0.9],       [0.028000, 0.5, 0.972000]],
  ['Gamma',       { shape: 2, rate: 1 }, [0.5, 1.678347, 4.0],  [0.090204, 0.5, 0.908422]],
  // Distributions.jl cdf(Rayleigh(2), x) — full precision.
  ['Rayleigh',    { scale: 2 },          [0.5, 1.5, 4.0],       [0.03076676552365592, 0.24516039801099265, 0.8646647167633873]],
  // scipy.stats.invgamma(a=5, scale=5).cdf(x) at x = that dist's own ppf([0.01,0.1,0.5,0.9,0.99])
  // (independently computed via scipy — see inverse-cdf.test.ts for the matching ppf values).
  ['InverseGamma', { shape: 5, scale: 5 },
    [0.4308626733155887, 0.6255012152142634, 1.070455477822771, 2.055421542970347, 3.908979933575256],
    [0.01, 0.1, 0.5, 0.9, 0.99]],
  // scipy.stats.t(df=3).cdf(x) — full precision.
  ['StudentT', { nu: 3 }, [-5, -2, -0.5, 0, 1, 3, 5],
    [0.007696219036651147, 0.06966298427942152, 0.3257239824240755, 0.5, 0.8044988905221148, 0.9711655571887814, 0.9923037809633488]],
  // scipy.stats.t(df=10).cdf(x) — full precision.
  ['StudentT', { nu: 10 }, [-5, -2, -0.5, 0, 1, 3, 5],
    [0.0002686668013782264, 0.03669401738537018, 0.3139468028714865, 0.5, 0.8295534338489701, 0.9933281724887152, 0.9997313331986217]],
  // scipy.stats.chi2(df=2).cdf(x) — full precision.
  ['ChiSquared', { k: 2 }, [0.5, 1.386294361119891, 3, 5, 10],
    [0.22119921692859512, 0.5, 0.7768698398515702, 0.9179150013761012, 0.9932620530009145]],
  // scipy.stats.chi2(df=5).cdf(x) — full precision.
  ['ChiSquared', { k: 5 }, [0.5, 1.386294361119891, 3, 5, 10],
    [0.007876706767370404, 0.0741933688528055, 0.3000141641213724, 0.5841198130044919, 0.9247647538534879]],
];
for (const [distOp, params, xs, refs] of CASES) {
  test(`forward-cdf ${distOp} matches scipy cdf`, () => {
    for (let i = 0; i < xs.length; i++) {
      const got = cdf(distOp, xs[i], params);
      assert.ok(Math.abs(got - refs[i]) < 1e-5, `${distOp} F(${xs[i]}) = ${got} vs ${refs[i]}`);
    }
  });
}
test('cdf∘quantile round-trips to identity', () => {
  for (const p of [0.05, 0.3, 0.7, 0.95]) {
    const x = quantile('Gamma', p, { shape: 2, rate: 1 });
    assert.ok(Math.abs(cdf('Gamma', x, { shape: 2, rate: 1 }) - p) < 1e-6);
  }
});

test('StudentT(inf) uses the Normal CDF and inverse in the transport tables', () => {
  const normalCdfAtOne = 0.8413447460685429;
  assert.ok(Math.abs(cdf('StudentT', 1, { nu: Infinity }) - normalCdfAtOne) < 1e-14);
  assert.ok(Math.abs(quantile('StudentT', normalCdfAtOne, { nu: Infinity }) - 1) < 1e-14);
});

test('exponential-law interval log masses survive raw underflow', () => {
  for (const dist of ['Exponential', 'Gamma']) {
    const params = { shape: 1, rate: 2 };
    // Integrating 2*exp(-2*x) gives exp(-2*lo)*(1-exp(-2*(hi-lo))).
    assert.ok(Math.abs(logIntervalProbability(dist, params, 1000, 1001)
      - (-2000 + Math.log1p(-Math.exp(-2)))) < 1e-12);
    assert.equal(logIntervalProbability(dist, params, 1001, Infinity), -2002);
    assert.equal(logIntervalProbability(dist, params, 1001, 1001), -Infinity);
    assert.equal(logIntervalProbability(dist, params, -2, -1), -Infinity);
    assert.ok(Math.abs(logIntervalProbability(dist, params, -1, 1)
      - Math.log1p(-Math.exp(-2))) < 1e-12);
    for (const rate of [0, -1, Infinity, NaN]) {
      assert.ok(Number.isNaN(logIntervalProbability(dist, { shape: 1, rate }, 1000, 1001)));
    }
  }
});
test('InverseGamma cdf∘quantile round-trips to identity', () => {
  for (const p of [0.01, 0.1, 0.5, 0.9, 0.99]) {
    const x = quantile('InverseGamma', p, { shape: 5, scale: 5 });
    assert.ok(Math.abs(cdf('InverseGamma', x, { shape: 5, scale: 5 }) - p) < 1e-9, `p=${p} x=${x}`);
  }
});
test('StudentT cdf∘quantile round-trips to identity', () => {
  for (const nu of [3, 10]) {
    for (const p of [0.01, 0.1, 0.5, 0.9, 0.99]) {
      const x = quantile('StudentT', p, { nu });
      assert.ok(Math.abs(cdf('StudentT', x, { nu }) - p) < 1e-9, `nu=${nu} p=${p} x=${x}`);
    }
  }
});
test('ChiSquared cdf∘quantile round-trips to identity', () => {
  for (const k of [2, 5]) {
    for (const p of [0.01, 0.1, 0.5, 0.9, 0.99]) {
      const x = quantile('ChiSquared', p, { k });
      assert.ok(Math.abs(cdf('ChiSquared', x, { k }) - p) < 1e-9, `k=${k} p=${p} x=${x}`);
    }
  }
});
test('truncatedQuantile inverts the truncated CDF (HalfCauchy = Cauchy on [0,inf))', () => {
  // truncate Cauchy(0,5) to [0,inf): median of the half is scale·tan(π/4)=5.
  const med = truncatedQuantile('Cauchy', 0.5, { location: 0, scale: 5 }, 0, Infinity);
  assert.ok(Math.abs(med - 5) < 1e-6, `got ${med}`);
  // endpoints: u→0 gives lo, u→1 gives large.
  assert.ok(truncatedQuantile('Cauchy', 1e-9, { location: 0, scale: 5 }, 0, Infinity) >= 0);
});

test('truncated Normal retains both finite tails and their conditional median', () => {
  // Independent Simpson integration of exp(-(x*x-81)/2) on [9,10],
  // checked at 2048 and 4096 panels (median difference below 2e-13).
  const expected = 9.075779713738555;
  const params = { mu: 0, sigma: 1 };
  assert.ok(Math.abs(truncatedQuantile('Normal', 0.5, params, 9, 10) - expected) < 1e-9);
  assert.ok(Math.abs(truncatedQuantile('Normal', 0.5, params, -10, -9) + expected) < 1e-9);
  assert.ok(intervalProbability('Normal', params, 9, 10) > 0);
});

test('truncated inverse-gamma and Cauchy retain representable lower tails', () => {
  // IG(1,1) has CDF exp(-1/x); Cauchy's far-tail CDF is -1/(pi*x).
  const inverseGamma = truncatedQuantile('InverseGamma', 0.5, { shape: 1, scale: 1 }, 0.01, 0.02);
  const expectedIG = 1 / (50 + Math.log(2) - Math.log1p(Math.exp(-50)));
  assert.ok(Math.abs(inverseGamma / expectedIG - 1) < 1e-12);
  const cauchy = truncatedQuantile('Cauchy', 0.5, { location: 0, scale: 1 }, -1e20, -1e19);
  assert.ok(Math.abs(cauchy / (-2 / (1e-20 + 1e-19)) - 1) < 1e-12);
});

test('a cut retains its conditional distribution when both survival probabilities underflow', () => {
  // For Weibull(2, 2), X²/4 is unit exponential. The cuts in that
  // coordinate are [900, 901] and [900, infinity).
  const params = { shape: 2, scale: 2 };
  for (const end of [901, Infinity]) {
    const hi = 2 * Math.sqrt(end);
    const fraction = 1 - Math.exp(900 - end);
    assert.ok(Math.abs(logIntervalProbability('Weibull', params, 60, hi)
      - (Math.log(fraction) - 900)) < 1e-12);
    for (const u of [0.25, 0.5, 0.75]) {
      const expected = 2 * Math.sqrt(900 - Math.log(1 - u * fraction));
      assert.ok(Math.abs(truncatedQuantile('Weibull', u, params, 60, hi) - expected) < 1e-13);
    }
  }
  // The left tail reverses the order of the conditional quantiles.
  const laplace = { location: 1, scale: 2 };
  const left = truncatedQuantile('Laplace', 0.25, laplace, -Infinity, -1599);
  assert.ok(Math.abs(left - (-1599 + 2 * Math.log(0.25))) < 1e-12);
  assert.equal(logIntervalProbability('Laplace', laplace, -Infinity, -1599), -800 - Math.LN2);
  const ray = truncatedQuantile('Rayleigh', 0.5, { scale: 1 }, 40, Infinity);
  assert.ok(Math.abs(ray - Math.sqrt(1600 + 2 * Math.LN2)) < 1e-13);
});

test('truncated exponential-family tails use their conditional mass', () => {
  // For an exponential tail on [a,a+1], the median is a-log((1+e^-1)/2).
  const offset = -Math.log((1 + Math.exp(-1)) / 2);
  assert.ok(Math.abs(truncatedQuantile('Exponential', 0.5, { rate: 1 }, 50, 51) - (50 + offset)) < 1e-12);
  assert.ok(Math.abs(truncatedQuantile('Gamma', 0.5, { shape: 1, rate: 1 }, 50, 51) - (50 + offset)) < 1e-12);
  assert.ok(Math.abs(truncatedQuantile('Laplace', 0.5, { location: 0, scale: 1 }, -101, -100) + (100 + offset)) < 1e-12);
});

test('Gamma-family interval masses retain infinite support endpoints', () => {
  for (const [op, params] of [
    ['Gamma', { shape: .01, rate: .01 }],
    ['ChiSquared', { k: 2 }],
  ] as Array<[string, any]>) {
    assert.equal(cdf(op, -Infinity, params), 0);
    assert.equal(cdf(op, Infinity, params), 1);
    assert.equal(intervalProbability(op, params, 0, Infinity), 1);
  }
  // Erlang(2, rate): P(X > x) = exp(-rate*x) * (1 + rate*x).
  const params = { shape: 2, rate: .1 };
  assert.ok(Math.abs(intervalProbability('Gamma', params, 5, Infinity)
    - Math.exp(-.5)*1.5) < 1e-14);
  assert.ok(Math.abs(intervalProbability('Gamma', params, 20, Infinity)
    - Math.exp(-2)*3) < 1e-14);
});

test('unbounded Gamma quantiles preserve exponential memorylessness', () => {
  // Gamma(1,2) is Exponential(2); conditioning above a shifts every quantile by a.
  for (const lo of [0, 1]) {
    const actual = truncatedQuantile('Gamma', .5, { shape: 1, rate: 2 }, lo, Infinity);
    assert.ok(Math.abs(actual - (lo + Math.log(2)/2)) < 1e-12);
  }
});

test('large-shape truncated Gamma quantiles retain central and tiny upper-tail probabilities', async () => {
  // Independent SciPy inverse / scalar root of the conditional CDF.
  const central = truncatedQuantile('Gamma', .5, { shape: 10000, rate: 1 }, 9990, 10030);
  assert.ok(Math.abs(central - 10009.782546727749) < 2e-10);
  const upper = truncatedQuantile('Gamma', .5, { shape: 10000, rate: 1 },
    11078.196786213406, Infinity);
  // Tail probability above the lower bound is 1e-25; the conditional median
  // has survival 5e-26, without ever subtracting that probability from one.
  assert.ok(Math.abs(upper - 11085.232309584782) < 2e-10);
  const { makeMatCtx } = require('./_materialise-helpers.ts');
  const n = 16384;
  const { ctx } = makeMatCtx(`x ~ iid(normalize(truncate(Gamma(10000.0,1.0),interval(9990.0,10030.0))),${n})`,
    { sampleCount: 1, rootSeed: 117 });
  const draws = (await ctx.getMeasure('x')).samples;
  const fraction = draws.reduce((count: number, x: number) => count + +(x <= 10009.782546727749), 0) / n;
  assert.ok(Math.abs(fraction - .5) <= 6 * Math.sqrt(.25 / n));
});
