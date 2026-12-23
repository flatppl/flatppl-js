'use strict';
// `normalize(weighted(w, <continuous scalar probability leaf>))` with a
// θ-independent `w` resolves its normalizer Z = ∫ w dB by DETERMINISTIC adaptive
// quadrature over the leaf's whole support, not by the seeded importance-sampling
// estimate the materialise fallback reads off the inner measure's tracked
// logTotalmass. Spec §06: "logdensityof(normalize(M), x) =
// logdensityof(M, x) − log Z, with Z = totalmass(M) finite and nonzero".
//
// The sibling of weighted-lebesgue-quad-z.test.ts, which pins the same property
// for a `Lebesgue(box)` base.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { ctxFor } = require('./_ctx-factory.ts');

const H = 'flatppl_compat = "0.1"\n';

async function score(src: string, x: number, N: number, seed?: number): Promise<number> {
  const { ctx } = ctxFor(H + src + `\n__score__ = logdensityof(m, ${x})\n`, N);
  if (seed != null) { ctx.rootKey = seed; ctx.rootSeed = seed; }
  const mm = await ctx.getMeasure('__score__');
  return mm.value ? mm.value.data[0] : mm.samples[0];
}

// e^x·φ(x) = e^{1/2}·φ(x−1), so Z = e^{1/2} exactly and the normalized measure
// is Normal(1, 1). Oracle: mpmath, 40 dps.
const TILT = 'm = normalize(weighted(fn(exp(_)), Normal(mu = 0.0, sigma = 1.0)))';
const TILT_AT_HALF = -1.0439385332046727;

test('positive factors preserve a finite log weight beyond the exponential range', async () => {
  const rate = await score('m = normalize(weighted(fn(2.0*exp(-_)),Exponential(1.0)))', 800, 2);
  assert.ok(Math.abs(rate - (Math.LN2 - 1600)) < 1e-12);
  const square = await score('m = normalize(weighted(fn(2.0*exp(-_^2)),Normal(0.0,1.0)))', 28, 2);
  assert.ok(Math.abs(square - (0.5*Math.log(3/(2*Math.PI)) - 1.5*28**2)) < 1e-12);
  const peak = 'exp(-0.5*((_-0.3)/0.01)^2)';
  const precision = 10001, mean = 3000/precision;
  const expected = 0.5*Math.log(precision/(2*Math.PI)) - 0.5*precision*(1-mean)**2;
  for (const w of [`2.0*${peak}`, `0.5*${peak}`, `${peak}/2.0`, `${peak}*exp(800.0)`, `(1.0+1.0)*${peak}`]) {
    const lp = await score(`m = normalize(weighted(fn(${w}),Normal(0.0,1.0)))`, 1, 2);
    assert.ok(Math.abs(lp - expected) < 1e-10, `${w}: ${lp}`);
  }
  const raw = await score(`m = weighted(fn(2.0*${peak}),Normal(0.0,1.0))`, 1, 2);
  assert.ok(Math.abs(raw - (Math.LN2 - 0.5*(70**2 + 1 + Math.log(2*Math.PI)))) < 1e-10);
});

test('exponential tilts cancel extreme offsets in both log densities and draws', async () => {
  for (const offset of [-800, 800]) {
    const law = `m = normalize(weighted(fn(exp(${offset}.0-_^2)),Normal(0.0,1.0)))`;
    // Completing the square gives N(0, 1/3) in the variance convention.
    const lp = await score(law, 0, 2);
    assert.ok(Math.abs(lp - 0.5 * Math.log(3 / (2 * Math.PI))) < 1e-12);
    const { ctx } = ctxFor(law, 32);
    const m = await ctx.getMeasure('m');
    assert.ok(m.logWeights.every(Number.isFinite));
    const x = m.samples;
    for (let i = 1; i < x.length; ++i) {
      assert.ok(Math.abs(m.logWeights[i] - m.logWeights[0] + x[i]**2 - x[0]**2) < 1e-12);
    }
  }
  const narrow = 'm = normalize(weighted(fn(exp(-0.5*((_-0.3)/0.01)^2)),Normal(0.0,1.0)))';
  const precision = 10001, mean = 3000 / precision;
  const want = (Math.log(precision / (2 * Math.PI)) - precision * (1 - mean)**2) / 2;
  assert.ok(Math.abs(await score(narrow, 1, 2) - want) < 1e-9);
});

test('gaussian tilt: log-density matches the closed-form Z = e^{1/2}', async () => {
  const v = await score(TILT, 0.5, 1);
  assert.ok(Math.abs(v - TILT_AT_HALF) < 1e-11,
    `logdensityof = ${v}, want ${TILT_AT_HALF}`);
});

test('gaussian tilt: Z does not move with the seed or the sample count', async () => {
  const vals: number[] = [];
  for (const seed of [0xBA5E, 1, 12345, 99999]) {
    for (const N of [1, 64, 20000]) vals.push(await score(TILT, 0.5, N, seed));
  }
  const spread = Math.max(...vals) - Math.min(...vals);
  assert.equal(spread, 0, `Z must be deterministic; spread ${spread} over ${vals.length} runs`);
});

test('semi-infinite support: weighted Exponential normalizes to Gamma(2, 2)', async () => {
  // w(x) = x over Exponential(rate = 2): Z = E[X] = 1/2, so the result is
  // Gamma(shape = 2, rate = 2). logpdf at 1 = log 1 + log 2 − 2 − log(1/2).
  const v = await score('m = normalize(weighted(fn(_), Exponential(rate = 2.0)))', 1.0, 1);
  assert.ok(Math.abs(v - -0.6137056388801094) < 1e-10, `logdensityof = ${v}`);
});

test('unit-interval support: weighted Beta(2, 3) normalizes by Z = 2/5', async () => {
  const v = await score('m = normalize(weighted(fn(_), Beta(alpha = 2.0, beta = 3.0)))', 0.3, 1);
  assert.ok(Math.abs(v - 0.2799018851328186) < 1e-12, `logdensityof = ${v}`);
});

test('positive support: weighted LogNormal normalizes by its own mean', async () => {
  // w(x) = x over LogNormal(0, 1): Z = E[X] = e^{1/2}, and x·p(x)/Z is
  // LogNormal(1, 1). logpdf at 2 = −log 2 − log√(2π) − (log 2 − 1)²/2.
  const want = -Math.log(2) - 0.5 * Math.log(2 * Math.PI)
    - Math.pow(Math.log(2) - 1, 2) / 2;
  const v = await score('m = normalize(weighted(fn(_), LogNormal(mu = 0.0, sigma = 1.0)))', 2.0, 1);
  assert.ok(Math.abs(v - want) < 1e-10, `logdensityof = ${v}, want ${want}`);
});

test('the unnormalized measure keeps its own level (no divisor applies)', async () => {
  const v = await score('m = weighted(fn(exp(_)), Normal(mu = 0.0, sigma = 1.0))', 0.5, 1);
  // log(e^{0.5}·φ(0.5)) = 0.5 + log φ(0.5) = TILT_AT_HALF + log Z.
  assert.ok(Math.abs(v - (TILT_AT_HALF + 0.5)) < 1e-12, `logdensityof = ${v}`);
});

test('a heavy-tailed base is normalized, not mistaken for a divergence', async () => {
  // Cauchy has no mean, so `Z = ∫ e^{−x²} dCauchy` is the case that separates a
  // real divergence from a base whose own tail is heavy: the inverse-CDF map
  // cancels the base density, so the integrand is the weight alone and decays.
  const v = await score(
    'm = normalize(weighted(x -> exp(0.0 - x * x), Cauchy(location = 0.0, scale = 1.0)))',
    0.5, 1);
  assert.ok(Number.isFinite(v), `expected a finite log-density, got ${v}`);
});

test('tail integrals use both probability tails through maps and cuts', async () => {
  const phi = (x: number) => Math.exp(-x*x/2) / Math.sqrt(2 * Math.PI);
  const cdf = (x: number) => require('@stdlib/math-base-special-erfc')(-x / Math.SQRT2) / 2;
  for (const [law, mass, numerator] of [
    // Exponential tilting shifts the standard normal by the coefficient.
    ['weighted(fn(exp(2.0*_)),Normal(0,1))', Math.exp(2), Math.exp(2) * phi(1)],
    ['logweighted(fn(-2.0*_),Normal(0,1))', Math.exp(2), Math.exp(-2) * phi(1)],
    ['weighted(fn(exp(2.0*_)),truncate(Normal(0,1),nonnegreals))', Math.exp(2)*cdf(2), Math.exp(2)*phi(1)],
    ['weighted(fn(exp(_)),pushfwd(fn(2.0*_+1.0),Normal(0,1)))', Math.exp(3), Math.E * phi(0) / 2],
    ['weighted(fn(_^8),Normal(0,1))', 105, phi(1)],
    ['weighted(fn(_^2),LogNormal(0,1))', Math.exp(2), phi(0)],
    // E[exp(tX)] = rate / (rate-t). The exp image has density 2/x³.
    ['weighted(fn(exp(0.8*_)),Exponential(1.0))', 5, Math.exp(-0.2)],
    ['weighted(fn(_),pushfwd(fn(exp(_)),Exponential(2.0)))', 2, 2],
    // Pareto moments are α/(α-k) at unit scale. Student t has variance ν/(ν-2).
    ['weighted(fn(_),Pareto(1.5,1.0))', 3, 1.5],
    ['weighted(fn(_^2),Pareto(3.0,1.0))', 3, 3],
    ['weighted(fn(_^2),StudentT(5.0))', 5/3, 8/(3*Math.PI*Math.sqrt(5)) * (5/6)**3],
  ] as const) {
    const { ctx } = ctxFor(`m = ${law}\nz = totalmass(m)\np = densityof(normalize(m),1.0)`, 2);
    const z = (await ctx.getMeasure('z')).samples[0];
    const p = (await ctx.getMeasure('p')).samples[0];
    assert.ok(Math.abs(z / mass - 1) < 1e-10, `${law}: mass ${z}`);
    assert.ok(Math.abs(p * mass / numerator - 1) < 1e-10, `${law}: density ${p}`);
  }
});

test('a narrow smooth weight contributes its mass even far from the median', async () => {
  for (const [center, width, base] of [
    [2.5, 0.005, 'Normal(0,1)'], [3.1, 0.01, 'Normal(0,1)'],
    [5.0, 0.1, 'Normal(0,1)'], [3.7, 0.003, 'Exponential(1.0)'],
  ] as const) {
    // Complete the square in the product of the bump and the base density.
    const v = 1 + width**2;
    const z = base === 'Normal(0,1)'
      ? width / Math.sqrt(v) * Math.exp(-(center**2) / (2*v))
      : width * Math.sqrt(2*Math.PI) * Math.exp(width**2/2 - center)
        * require('@stdlib/math-base-special-erfc')((width - center/width)/Math.SQRT2)/2;
    const raw = base === 'Normal(0,1)' ? Math.exp(-(center**2) / 2) / Math.sqrt(2*Math.PI) : Math.exp(-center);
    const { ctx } = ctxFor(`m = weighted(fn(exp(-0.5*((_-${center})/${width})^2)),${base})
      z = totalmass(m)
      p = densityof(normalize(m),${center})`, 2);
    assert.ok(Math.abs((await ctx.getMeasure('z')).samples[0] / z - 1) < 1e-10);
    assert.ok(Math.abs((await ctx.getMeasure('p')).samples[0] * z / raw - 1) < 1e-10);
  }
  const { ctx } = ctxFor('z = totalmass(weighted(fn(exp(-0.5*((_-2.5)/1e-20)^2)),Normal(0,1)))', 2);
  await assert.rejects(ctx.getMeasure('z'), /no positive mass resolved/);
});

test('a smooth background cannot hide narrow peaks in the weight', async () => {
  // Integrate in the scaled argument z on [-40,40]. For x² use both
  // inverse branches, for sin(x) sum the branches around kπ, |k| ≤ 4.
  const normal = 'Normal(0,1)';
  for (const [weight, base, expected] of [
    ['1.0+10000.0*invlogit((x-0.7)/1e-5)*(1.0-invlogit((x-0.7)/1e-5))', normal, 1.0312253933340565],
    ['1.0+10000.0/cosh((x-0.7)/1e-5)^2', normal, 1.0624507866720425],
    ['1.0+10000.0*(tanh((x-0.7)/1e-5)-tanh((x-0.70001)/1e-5))', normal, 1.0624505680937584],
    ['1.0+10000.0*exp(-(sin(x)/1e-5)^2)', normal, 1.07172776439533],
    ['1.0+10000.0*exp(-abs(x^2-1.0)/1e-5)', normal, 1.0483941449110878],
    ['exp(-0.5*((x-1.0)/0.01)^2)+exp(-0.5*((x^2-4.0)/0.0004)^2)', normal, 0.006092373639525926],
    ['1.0+1000.0*exp(-0.5*((log(x)-1.0)/1e-5)^2)', 'Exponential(1.0)', 1.0044962413749583],
    ['1.0+1e5*exp(-0.5*((x-0.3)/1e-6)^2)', 'Uniform(interval(0.0,1.0))', 1 + 0.1*Math.sqrt(2*Math.PI)],
  ] as const) {
    const { ctx } = ctxFor(`z = totalmass(weighted(x -> ${weight},${base}))`, 2);
    const z = (await ctx.getMeasure('z')).samples[0];
    assert.ok(Math.abs(z / expected - 1) < 1e-10, `${weight}: ${z}`);
  }
  const { ctx } = ctxFor(`m = weighted(x -> 1.0+3333.0*exp(-0.5*((x^2-0.25)/0.00003)^2),${normal})
    p = densityof(normalize(m),0.0)`, 2);
  assert.ok(Math.abs((await ctx.getMeasure('p')).samples[0] - 0.3390977264231608) < 1e-10);
});

test('integrable singularities retain finite mass', async () => {
  // E|X|^(-1/2) = Γ(1/4) / (2^(1/4) √π) for standard Normal.
  // For Gamma(2,1) the reciprocal cancels the leading factor x.
  for (const [weight, base, expected] of [
    ['abs(x)^(-0.5)', 'Normal(0,1)', 1.720079974649039],
    ['1.0/x', 'truncate(Gamma(2.0,1.0),interval(0.0,1.0))', 1 - Math.exp(-1)],
  ] as const) {
    const { ctx } = ctxFor(`z = totalmass(weighted(x -> ${weight},${base}))`, 2);
    assert.ok(Math.abs((await ctx.getMeasure('z')).samples[0] - expected) < 1e-10);
  }
});

test('integrable powers and logarithms at cuts retain their mass', async () => {
  const unit = 'Uniform(interval(0.0,1.0))';
  for (const [weight, base, expected] of [
    // Split at 0.3 and integrate each power or logarithm from zero.
    ['-log(abs(x-0.3))', unit, 1 - 0.3*Math.log(0.3) - 0.7*Math.log(0.7)],
    ['abs(x-0.3)^(-0.1)', unit, (0.3**0.9 + 0.7**0.9) / 0.9],
    ['abs(x-0.5)^(-0.5)', unit, 2*Math.SQRT2],
    // x = 0.3 ± t² removes the pole. Numerical integral at 40 digits.
    ['abs(x-0.3)^(-0.5)', 'Normal(0,1)', 1.6820941390394016],
    // The remaining density is 1.5 / sqrt(1-x).
    ['1.0/(1.0-x)', 'Beta(1.0,1.5)', 3],
  ] as const) {
    const { ctx } = ctxFor(`z = totalmass(weighted(x -> ${weight},${base}))`, 2);
    const z = (await ctx.getMeasure('z')).samples[0];
    assert.ok(Math.abs(z / expected - 1) < 1e-10, `${weight}: ${z}`);
  }
});

test('integrable powers with logarithmic or oscillating factors at zero', async () => {
  // For x^(a-1), the moments of (-log x)^k and sin(t log x) on (0,1)
  // are k!/a^(k+1) and -t/(a²+t²). The reciprocal waves integrate to
  // sin(a)-a Ci(a) and cos(a)-a (π/2-Si(a)), respectively.
  for (const [weight, expected] of [
    ['x^(-0.999999)', 1e6],
    ['x^(-0.5)*abs(log(x))', 4],
    ['x^(-0.5)*log(x)^2', 16],
    ['x^(-0.5)*log(x)^4', 768],
    ['x^(-0.9)*abs(log(x))', 100],
    ['x^(-0.9)*abs(log(x))^2.0', 2000],
    ['x^(-0.9)*abs(log(x))^3.0', 60000],
    ['x^(-0.9)*abs(log(x))^2.5', 15*Math.sqrt(Math.PI)/(8*0.1**3.5)],
    ['x^(-0.99)*abs(log(x))', 10000],
    ['x^(-0.9)*(1.0+sin(5.0*log(x)))', 10-5/25.01],
    ['(1.0-x)^(-0.5)*abs(log(1.0-x))', 4],
    ['abs(x-0.4)^(-0.5)*abs(log(abs(x-0.4)))',
      [0.4,0.6].reduce((sum,x) => sum + 2*Math.sqrt(x)*(2-Math.log(x)), 0)],
    ['x^(-0.5)*(1.5+sin(log(x)))', 3-1/1.25],
    ['x^(-0.5)*(1.5+sin(10.0*log(x)))', 3-10/100.25],
    ['1.5+sin(1.0/x)', 2.004067061906929],
    ['1.0+cos(2.0/x)', 0.653086463468454],
    ['(1.5+sin(1.0/x))^2', 2.75 + 3*0.5040670619069284 + 0.346913536531546/2],
  ] as const) {
    const { ctx } = ctxFor(`z = totalmass(weighted(x -> ${weight},Uniform(interval(0.0,1.0))))`, 2);
    const z = (await ctx.getMeasure('z')).samples[0];
    assert.ok(Math.abs(z/expected - 1) < 1e-10, `${weight}: ${z}`);
  }
});

test('inverse logarithmic tails at zero and infinity', async () => {
  const half = 'Uniform(interval(0.0,0.5))';
  const unit = 'Uniform(interval(0.0,1.0))';
  // With t = |log(x)+c| the integral becomes a power of t. For the
  // truncated Normal integrate φ(exp(-t))/t² from log 2 to ∞ at 40 digits.
  for (const [weight, base, expected] of [
    ['1.0/(x*log(x)^2)', half, 2/Math.LN2],
    ['1.0+1e-9/(x*log(x)^2)', half, 1 + 2e-9/Math.LN2],
    // The affine numerator adds 2 Γ(-1,log 2).
    ['(1.0+x)/(x*abs(log(x))^2)', half, 3.570743036544714],
    ['(1.0+x^2)/(x*abs(log(x))^2)', half, 3.132089376433916],
    ['1.0/(x*(log(x)^2+1.0))', half, Math.PI - 2*Math.atan(Math.LN2)],
    ['1.0/(x*abs(log(x))*log(abs(log(x)))^2)', 'Uniform(interval(0.0,0.1))', 10/Math.log(Math.LN10)],
    // The second derivative of Γ at 0.1 gives this log moment.
    ['x^(-0.9)*abs(log(x))^2.0', 'Exponential(1.0)', 1998.673483922574],
    ['1.0/(abs(x)*abs(log(abs(x)))^2)', 'Uniform(interval(-0.5,0.5))', 2/Math.LN2],
    ['1.0/((1.0-x)*abs(log(1.0-x))^1.01)', 'Uniform(interval(0.5,1.0))', 200/Math.LN2**0.01],
    ['1.0/((x-0.3)*abs(log(x-0.3))^6)', 'Uniform(interval(0.3,0.8))', 2/(5*Math.LN2**5)],
    // With u = 1/log(c+x^m), integrate 1/(1-a exp(-1/u)) from zero
    // to 1/log(1+a) for a=1,2. The Cauchy integral has a factor 1/π.
    ['x/log(1.0+x)^2', 'Pareto(1.0,1.0)', 1.993559680665364],
    ['1.0+1e-6*x/log(1.0+x)^2', 'Pareto(1.0,1.0)', 1+1.993559680665364e-6],
    ['abs(x)/log(3.0+x^2)^2', 'Cauchy(0.0,1.0)', 0.4372573790569858],
    ['1.0/(x*log(x)^2)', 'truncate(Lebesgue(reals),interval(0.0,0.5))', 1/Math.LN2],
    ['1.0/(x*log(x)^4)', half, 2/(3*Math.LN2**3)],
    ['1.0/(x*abs(log(x))^1.5)', half, 4/Math.sqrt(Math.LN2)],
    ['1.0/(x*log(x)^2)', 'truncate(Normal(0,1),interval(0.0,0.5))', 0.551929709147881],
    ['x/(1.0+log(x))^2', 'Pareto(1.0,1.0)', 1],
    ['1.0/(x*log(x/2.0)^2)', unit, 1/Math.LN2],
  ] as const) {
    const { ctx } = ctxFor(`z = totalmass(weighted(x -> ${weight},${base}))`, 2);
    const z = (await ctx.getMeasure('z')).samples[0];
    assert.ok(Math.abs(z/expected - 1) < 1e-10, `${weight}: ${z}`);
  }
  for (const weight of ['1.0/(x*abs(log(x/2.0)))', '1.0/(x*abs(log(x/2.0))^0.9)',
    '1.0/(x*log(x/2.0)^2)+1e-12/x']) {
    const { ctx } = ctxFor(`z = totalmass(weighted(x -> ${weight},${unit}))`, 2);
    await assert.rejects(ctx.getMeasure('z'), /finite mass is unresolved/);
  }
});

test('poles at nonlinear cuts and small divergent terms refuse', async () => {
  for (const [weight, base] of [
    ['1.0/abs(x^2-0.3)', 'Uniform(interval(0.0,1.0))'],
    ['1.0/abs(x^3-0.2)', 'truncate(Lebesgue(reals),interval(0.0,1.0))'],
    ['1.0/abs(cos(x+1.0))', 'Uniform(interval(0.0,1.0))'],
    ['abs(x^3-0.6228358639999999)^(-2.0)', 'Uniform(interval(0.0,1.0))'],
    ['1.0+1e-12/x', 'Uniform(interval(0.0,1.0))'],
    ['x^(-0.99)+1e-20/x', 'Uniform(interval(0.0,1.0))'],
    ['x^(-0.99)+1e-20/x', 'Exponential(1.0)'],
    ['1.0+1e-9/(x*abs(log(x)))', 'Uniform(interval(0.0,0.5))'],
    ['1.0+1e-9/(x*abs(log(x)))*(1.0+x^2)', 'Uniform(interval(0.0,0.5))'],
    ['1.0+1e-12*sqrt(1.0+x^2)', 'Cauchy(0.0,1.0)'],
    ['1.0+1e-12*abs(x)^3', 'StudentT(3.0)'],
    ['1.0+1e-12*x', 'InverseGamma(1.0,1.0)'],
    ['x^1.0001/(1.0+log(x))^9.0', 'Pareto(1.0,1.0)'],
    ['x^(-0.5)*abs(log(x))+1e-12/x', 'Uniform(interval(0.0,1.0))'],
    ['1.0+1e-12/x', 'Exponential(1.0)'],
    ['1.0+1e-12/abs(x^2-0.3)', 'Normal(0,1)'],
  ]) {
    const { ctx } = ctxFor(`m = weighted(x -> ${weight},${base})
      z = totalmass(m)
      p = densityof(normalize(m),0.5)`, 2);
    await assert.rejects(ctx.getMeasure('z'), (e: Error) => {
      assert.match(e.message, /finite mass is unresolved/);
      assert.doesNotMatch(e.message, /normalize requires|density:|the tail/);
      return true;
    });
    await assert.rejects(ctx.getMeasure('p'), /finite mass is unresolved/);
  }
});

test('transformed peaks and oscillations retain their full mass', async () => {
  const normal = 'Normal(0,1)', exponential = 'Exponential(1.0)';
  for (const [weight, base, expected] of [
    // Odd part integrates to zero. For the exponential, u = exp(-x)
    // gives the reciprocal sine integral 1 + sin(1) - Ci(1).
    ['2.0+sin(1.0/x)', normal, 2],
    ['2.0+sin(1.0/x)+sin(2.0/x)*0.5', normal, 2],
    ['2.0+sin(1.0/x)', 'pushfwd(fn(2.0*_),Normal(0,1))', 2],
    ['2.0+sin(1.0/x^3)', normal, 2],
    // Integrate β sin(t) / t^(1+β) from 1 to infinity at 35 digits.
    ['2.0+sin(exp(x))', 'Exponential(2.0)', 2.7570600342483225],
    ['2.0+sin(exp(2.0*x))', exponential, 2.2857366463228526],
    ['2.0+cos(exp(x))+0.0*x', exponential, 1.9155890494404262],
    ['sin(exp(x))+1.0', exponential, 1.5040670619069284],
    // Substitute t = 1e5 (exp(x)-1.5) and integrate at 50 digits.
    ['exp(-0.5*(100000.0*(exp(x)-1.5))^2)', normal, 6.140578819496589e-6],
    // Γ(n+1) exp(n) / (a^n (1+n/a)^(n+1)), n = 1e5, a = 0.45.
    ['exp(100000.0*(log(x/0.45)-x/0.45+1.0))', exponential, 0.002274410116484766],
    ['exp(1e5*(1.0-x/0.45+log(x/0.45)))', exponential, 0.002274410116484766],
    ['exp(1e8*(log(x/0.45)-x/0.45+1.0))', exponential, 7.192335371911621e-5],
    ['densityof(Exponential(x),1.0)', 'Uniform(unitinterval)', 1-2/Math.E],
    ['densityof(Normal(0.0,x),0.1)', 'Uniform(unitinterval)', 0.9427196498212662],
    // Integrate φ(x)φ((x²-0.5)/0.1)/0.1 at 50 digits. The Poisson
    // mixture integrates x³ exp(-2x)/3!.
    ['densityof(Normal(x^2,0.1),0.5)', normal, 0.44967156849213894],
    ['densityof(Poisson(x),3)', exponential, 1/16],
    // At this width the second-order correction is below 1e-15.
    ['densityof(Laplace(0.45,1e-8),x)', normal, Math.exp(-(0.45**2)/2)/Math.sqrt(2*Math.PI)],
    ['densityof(Laplace(0.45,1e-8),x)', 'Uniform(interval(0.0,1.0))', 1],
    ['densityof(Laplace(0.45,1e-8),x)', exponential, Math.exp(-0.45)],
  ] as const) {
    const { ctx } = ctxFor(`z = totalmass(weighted(x -> ${weight},${base}))`, 2);
    const z = (await ctx.getMeasure('z')).samples[0];
    assert.ok(Math.abs(z/expected - 1) < 1e-9, `${weight}: ${z}`);
  }
});

test('a periodic exponent includes both adjacent peaks', async () => {
  // x = 0.31 + 2πk + u/1000. Integrate exp(-2e6 sin²(u/2000))
  // times the Normal density divided by 1000 for k = -1,0,1.
  const expected = 1.78823097930039e-11 + 0.00095308581996812514 + 3.63578863185170e-13;
  const phase = '1e6*(cos(x-0.31)-1.0)';
  for (const [op, weight] of [['weighted', `exp(${phase})`], ['logweighted', phase]]) {
    const { ctx } = ctxFor(`z = totalmass(${op}(x -> ${weight},Normal(0,1)))`, 2);
    assert.ok(Math.abs((await ctx.getMeasure('z')).samples[0]/expected - 1) < 1e-9);
  }
});

test('a remote finite cut still resolves the mass near the median', async () => {
  // ∫₀^∞ x² φ(x) dx = 1/2. The omitted tail is below floating-point range.
  const { ctx } = ctxFor('z = totalmass(weighted(fn(_^2),truncate(Normal(0,1),interval(0.0,1e5))))', 2);
  assert.ok(Math.abs((await ctx.getMeasure('z')).samples[0] - 0.5) < 1e-10);
});

test('slow probability tails and cancelling exponentials', async () => {
  // Exponential and Normal moment generating functions, Pareto mean,
  // Student variance, and ∫ dx/(1+x²) = π after cancellation.
  for (const [weight, base, expected] of [
    ['exp(0.99*x)', 'Exponential(1.0)', 100],
    // The exponential density cancels the linear term. Its product
    // peaks at zero even though the weight peaks at x = 5000.
    ['exp(x-0.0001*x^2)', 'Exponential(1.0)', 50*Math.sqrt(Math.PI)],
    ['x', 'Pareto(1.05,1.0)', 21],
    ['x^2', 'StudentT(2.1)', 21],
    ['exp(0.49*x^2)', 'Normal(0,1)', Math.sqrt(50)],
    ['exp(0.5*x^2)/(1.0+x^2)', 'Normal(0,1)', Math.sqrt(Math.PI/2)],
    ['exp(0.5*x^2)/(1.0+x^2)*2.0', 'Normal(0,1)', Math.sqrt(2*Math.PI)],
    ['exp(0.5*x^2)*exp(-abs(x))', 'Normal(0,1)', Math.sqrt(2/Math.PI)],
    ['exp(0.5*x^2)/exp(abs(x))', 'Normal(0,1)', Math.sqrt(2/Math.PI)],
  ] as const) {
    const { ctx } = ctxFor(`z = totalmass(weighted(x -> ${weight},${base}))`, 2);
    const z = (await ctx.getMeasure('z')).samples[0];
    assert.ok(Math.abs(z / expected - 1) < 1e-10, `${weight}: ${z}`);
  }
  const { ctx } = ctxFor('z = totalmass(weighted(x -> exp(0.5*x^2)/(1.0+abs(x)),Normal(0,1)))', 2);
  await assert.rejects(ctx.getMeasure('z'), /finite mass is unresolved/);
});

test('a pole at a cut cannot give a finite normalizer', async () => {
  // Each base has strictly positive density at the pole. The integral
  // dominates a positive multiple of ∫ dx/x near the endpoint.
  for (const [weight, base, lo, hi] of [
    ['1.0/x', 'Normal(0,1)', 0, 1],
    ['1.0/x', 'Exponential(1.0)', 0, 1],
    ['1.0/x^2', 'Normal(0,1)', 0, 1],
    ['1.0/(x-1.0)', 'Normal(0,1)', 1, 2],
    ['1.0/(1.0-x)', 'Normal(0,1)', 0, 1],
  ] as const) {
    const { ctx } = ctxFor(`m = weighted(x -> ${weight},truncate(${base},interval(${lo}.0,${hi}.0)))
      z = totalmass(m)
      p = densityof(normalize(m),0.5)`, 2);
    await assert.rejects(ctx.getMeasure('z'), /finite mass is unresolved/);
    if (weight === '1.0/x' && base === 'Normal(0,1)') {
      await assert.rejects(ctx.getMeasure('p'), /normalize requires/);
    }
  }
});

test('a non-integrable weight is refused, not silently normalized', async () => {
  // e^{x²}·φ(x) grows without bound, so Z = ∫ w dB does not exist. Before the
  // endpoint test the quadrature reported Ẑ = 4.97e12 at rel-err 1.0e-10.
  await assert.rejects(
    score('m = normalize(weighted(x -> exp(x * x), Normal(mu = 0.0, sigma = 1.0)))', 0.5, 1),
    /did not converge on an unbounded interval/);
});

test('a weight the base cannot damp is refused on a heavy-tailed base too', async () => {
  // |x| has no Cauchy expectation. The adaptive routine alone called this
  // converged at Ẑ = 21.9.
  await assert.rejects(
    score('m = normalize(weighted(x -> abs(x), Cauchy(location = 0.0, scale = 1.0)))', 0.5, 1),
    /did not converge on an unbounded interval/);
});

test('an everywhere-zero weight is refused (spec §06 leaves Z = 0 undefined)', async () => {
  await assert.rejects(
    score('m = normalize(weighted(x -> 0.0 * x, Normal(mu = 0.0, sigma = 1.0)))', 0.5, 1),
    /Z = ∫ w dB is 0/);
});

test('a discrete base declines the arm and keeps the existing fallback', async () => {
  // The inverse-CDF arm declines. The count-law mean gives Z = 3.
  const v = await score('m = normalize(weighted(fn(_), Poisson(rate = 3.0)))', 2.0, 4000);
  assert.ok(Math.abs(v - (Math.log(3) - 3)) < 1e-12);
  assert.ok(Number.isFinite(v), `expected a finite log-density, got ${v}`);
});

test('a θ-dependent weight goes to the per-θ arm, at the exact Z(θ)', async () => {
  // The weight references a latent, so Z is per-θ and this arm must not bake one
  // constant. leaf-mass-quad emits Z(θ) as an expression instead, and the value
  // is the closed-form e^{θ²/2}: `normalize(weighted(fn(exp(θ·_)), Normal(0,1)))`
  // is Normal(θ, 1), so the likelihood at 0.5 is log N(0.5; 1, 1) at θ = 1. The
  // Monte-Carlo route this replaced returned −1.885 at N = 1 and −1.654 at
  // N = 4000. leaf-mass-quad.test.ts owns the arm's own witnesses.
  const { buildLogPi } = require('../mcmc-density.ts');
  const src = H
    + 'theta ~ Uniform(interval(0.5, 2.0))\n'
    + 'm = normalize(weighted(x -> exp(theta * x), Normal(mu = 0.0, sigma = 1.0)))\n'
    + 'y ~ m\nK = kernelof(record(y = y))\nL = likelihoodof(K, record(y = 0.5))\n'
    + 'posterior = bayesupdate(L, lawof(theta))\n';
  const at = async (N: number) => {
    const { ctx } = ctxFor(src, N);
    let deriv: any = null;
    for (const [, v] of Object.entries(ctx.derivations as Record<string, any>)) {
      if (v && (v as any).kind === 'bayesupdate') deriv = v;
    }
    const { likOf } = await buildLogPi(ctx, deriv);
    return likOf({ theta: 1.0 });
  };
  const a = await at(1), b = await at(4000);
  assert.equal(a, b, 'the per-θ arm must not move with the sample count');
  assert.ok(Math.abs(a - TILT_AT_HALF) < 1e-7,
    `likelihoodof at θ = 1 is ${a}, closed form ${TILT_AT_HALF}`);
});

test('the arm itself returns null for a θ-dependent weight', () => {
  // The end-to-end θ-dependent shape above never reaches `resolveNormalizeMasses`
  // (the MH route builds its own log-π), so pin the decline on the arm directly:
  // a weight referencing a binding that is neither a constant nor a function is
  // per-θ, and the arm must hand back null rather than bake one Z.
  const { weightedLeafQuadLogZ } = require('../mat-density.ts');
  const leaf = {
    kind: 'call', op: 'Normal',
    kwargs: { mu: { kind: 'lit', value: 0 }, sigma: { kind: 'lit', value: 1 } },
  };
  const node = (body: any) => ({
    kind: 'call', op: 'normalize',
    args: [{
      kind: 'call', op: 'weighted',
      args: [{ kind: 'call', op: 'functionof', params: ['x'], body }, leaf],
    }],
  });
  const tilt = { kind: 'call', op: 'exp',
    args: [{ kind: 'call', op: 'mul', args: [
      { kind: 'ref', ns: 'self', name: 'theta' },
      { kind: 'ref', ns: '%local', name: 'x' }] }] };
  // `theta` is a plain module binding, so it is a latent: decline.
  const latent = { bindings: new Map([['theta', { ir: { kind: 'lit', value: 1 } }]]),
    fixedValues: new Map() };
  assert.equal(weightedLeafQuadLogZ(node(tilt), latent), null);
  // The SAME body with `theta` resolved to a constant is θ-independent, so the
  // arm takes it and reproduces the e^{1/2} normalizer.
  const fixed = { bindings: new Map(), fixedValues: new Map([['theta', 1]]) };
  const logZ = weightedLeafQuadLogZ(node(tilt), fixed);
  assert.ok(Math.abs(logZ - 0.5) < 1e-11, `log Z = ${logZ}, want 0.5`);
});

test('a normalize whose inner is not a weighted declines the arm', async () => {
  // normalize(truncate(...)) reaches the same resolver; the truncate arm must
  // still own it.
  const v = await score(
    'm = normalize(truncate(Normal(mu = 0.0, sigma = 1.0), interval(0.0, 1.0)))', 0.5, 1);
  assert.ok(Number.isFinite(v), `expected a finite log-density, got ${v}`);
});

test('a multi-parameter weight declines the arm (§06 arity is per-axis)', async () => {
  // A 2-parameter weight over a scalar leaf is not the shape this arm reads, so
  // it must decline rather than bind the variate to the first parameter.
  const { ctx } = ctxFor(H
    + 'm = normalize(weighted(2.0, Normal(mu = 0.0, sigma = 1.0)))\n'
    + '__score__ = logdensityof(m, 0.5)\n', 1);
  const mm = await ctx.getMeasure('__score__');
  const v = mm.value ? mm.value.data[0] : mm.samples[0];
  // A constant weight cancels exactly: normalize(weighted(2, B)) = B.
  const want = -0.5 * Math.log(2 * Math.PI) - 0.125;
  assert.ok(Math.abs(v - want) < 1e-12, `logdensityof = ${v}, want ${want}`);
});

test('negative weights invalidate an interval even if no sampled point sees it', async () => {
  const N = 'Normal(0.0,1.0)';
  // Each function is continuous near the witness. The fourth uses
  // cos(x) + cos(2x) = 2(cos(x)+1/4)^2 - 9/8.
  for (const [weight, base] of [
    ['cos(x^2)+0.9999999', N],
    ['sin(exp(x))+0.9999999', N],
    ['cos(x)*sin(x)+0.49999999', N],
    ['cos(x)+cos(2*x)+1.12499999', 'Uniform(interval(0.0,5.0))'],
    ['cos(x)*cos(2*x)+0.99999999', N],
    ['sin(x)+cos(x)+1.41421356', N],
    ['cos(x)+cos(1.4142135*x)+1.98', 'Exponential(1.0)'],
    ['ifelse(x>0.0,cos(x)+0.9999999,1.0)', N],
    ['x^10-x^5+0.2499999', 'Uniform(interval(0.0,1.0))'],
    ['cos(x)+0.9999999', 'normalize(weighted(fn(_^2),Normal(0.0,1.0)))'],
  ]) {
    const { ctx } = ctxFor(`z = totalmass(weighted(x -> ${weight},${base}))`, 2);
    await assert.rejects(ctx.getMeasure('z'), /non-negative weight/, weight);
  }
  const { ctx } = ctxFor('x ~ normalize(weighted(fn(cos(_)+0.9999999),Normal(0.0,1.0)))', 2);
  await assert.rejects(ctx.getMeasure('x'), /non-negative weight/);
});

test('tangent zeros survive cancellation and finite exponential tails', async () => {
  const n = 'Normal(0.0,1.0)', shifted = 'Normal(1.3,0.7)';
  const moment = 0.7**2/2;
  for (const [weight, base, expected] of [
    ['exp(x)-x-1.0', n, Math.expm1(0.5)],
    ['exp(x)-x-1.0', 'Uniform(interval(0.0,1.0))', Math.E-2.5],
    ['exp(x)-x-0.9999', shifted, Math.exp(1.3+moment)-1.3-0.9999],
    ['cosh(x-0.3)-1.0', shifted, Math.cosh(1)*Math.exp(moment)-1],
    ['cos(x)+cos(2.0*x)+1.125', n, Math.exp(-0.5)+Math.exp(-2)+1.125],
    ['cos(x)*sin(x)+0.5', n, 0.5],
  ] as const) {
    const { ctx } = ctxFor(`z = totalmass(weighted(x -> ${weight},${base}))`, 2);
    const z = (await ctx.getMeasure('z')).samples[0];
    assert.ok(Math.abs(z/expected-1) < 1e-10, weight + ': ' + z);
  }
});

test('second moments use the scalar sampler support and quantiles', async () => {
  const { ctx } = ctxFor(`a=totalmass(weighted(fn(_^2),VonMises(0.0,1.0)))
    b=totalmass(weighted(fn(_^2),GeneralizedNormal(0.0,1.0,2.0)))`, 2);
  // Integrate t² exp(cos(t)) / (2π I₀(1)) on [-π,π]. The second law
  // has density exp(-t²) / sqrt(π).
  assert.ok(Math.abs((await ctx.getMeasure('a')).samples[0]-1.6042542988253046) < 1e-11);
  assert.ok(Math.abs((await ctx.getMeasure('b')).samples[0]-0.5) < 1e-11);
});
