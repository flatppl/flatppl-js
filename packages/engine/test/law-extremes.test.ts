'use strict';

// =====================================================================
// law-extremes.test.ts
// =====================================================================
//
// Law scores at extreme parameters equal the closed form.
//
// POISSON AT AN INFINITE RATE. §08 gives `Poisson(rate)` the parameter
// `rate = elementof(nonnegreals)`, and §03 defines `nonnegreals` as
// [0, +inf]. At rate = +inf the density λ^k e^{-λ} / k! is zero at every k,
// so the log density is -inf. §09's ContinuedPoisson shares the arithmetic.
// The formula k ln λ - λ - ln k! gave inf - inf = nan there, and so did
// `Poisson(exp(eta))` once exp(eta) overflows: at eta = 800 the log density is
// below the binary64 range and rounds to -inf.
//
// NORMAL AT A LARGE SCALE. stdlib's logpdf forms -1 / (2 σ²) and (x - μ)²:
// at σ = 1e300 the first is -0 and the second inf, and their product is nan.
// The score is -z² / 2 - ln σ - ln(2π) / 2 with z = (x - μ) / σ.
//
// THE ORACLE is the closed form evaluated in mpmath at 50 digits and rounded
// to binary64. No engine output is consulted.

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { processSource, orchestrator, materialiser } = require('..');
const { createWorkerHandler } = require('../worker.ts');
const sampler = require('../sampler.ts');

const REGISTRY = sampler._internal.REGISTRY;

function score(src: string, target: string): Promise<number> {
  const ps = processSource(src);
  const errs = ps.diagnostics.filter((d: any) => d.severity === 'error');
  assert.deepEqual(errs.map((d: any) => d.message), []);
  const built = orchestrator.buildDerivations(ps.bindings);
  const w = createWorkerHandler();
  w.handle({ type: 'init', seed: 3 });
  const cache = new Map();
  const ctx: any = {
    derivations: built.derivations, bindings: built.bindings,
    fixedValues: built.fixedValues || new Map(), sampleCount: 4,
    rootKey: 3, rootSeed: 3, marginalizationCount: 32,
    moduleRegistry: ps.loweredModule && ps.loweredModule.moduleRegistry,
    getMeasure: (n: string) => {
      if (cache.has(n)) return cache.get(n);
      const m = materialiser.materialiseMeasure(n, ctx); cache.set(n, m); return m;
    },
    sendWorker: (m: any) => Promise.resolve(w.handle(m)),
  };
  return ctx.getMeasure(target).then((m: any) => m.samples[0]);
}

function close(got: number, want: number, what: string) {
  assert.ok(Math.abs(got - want) <= 1e-13 * Math.abs(want), `${what}: ${got} vs ${want}`);
}

// =====================================================================
// Poisson and ContinuedPoisson
// =====================================================================

test('an infinite rate scores -inf at every count', () => {
  for (const law of ['Poisson', 'ContinuedPoisson']) {
    const logpdf = REGISTRY[law].logpdfFn;
    for (const k of [0, 3, 63, 64, 100]) {
      assert.equal(logpdf(k, Infinity), -Infinity, `${law} at k = ${k}`);
    }
  }
  assert.equal(REGISTRY.ContinuedPoisson.logpdfFn(2.5, Infinity), -Infinity, 'ContinuedPoisson at 2.5');
});

test('a nan rate gives nan, also outside the support', () => {
  for (const law of ['Poisson', 'ContinuedPoisson']) {
    const logpdf = REGISTRY[law].logpdfFn;
    assert.ok(Number.isNaN(logpdf(2, NaN)), `${law} at k = 2`);
    assert.ok(Number.isNaN(logpdf(-1, NaN)), `${law} at k = -1`);
  }
});

test('finite and zero rates are unchanged', () => {
  for (const law of ['Poisson', 'ContinuedPoisson']) {
    const logpdf = REGISTRY[law].logpdfFn;
    assert.equal(logpdf(0, 0), 0, `${law}: rate 0 at k = 0`);
    assert.equal(logpdf(2, 0), -Infinity, `${law}: rate 0 at k = 2`);
    // 2 ln 3 - 3 - ln 2!
    close(logpdf(2, 3), -1.4959226032237258, `${law}: rate 3 at k = 2`);
    // The largest finite rate: -rate, exactly representable.
    assert.equal(logpdf(0, Number.MAX_VALUE), -Number.MAX_VALUE, `${law}: largest rate at k = 0`);
  }
});

test('a log-linked Poisson scores -inf where the rate overflows', async () => {
  // sum over cells of y eta - exp(eta) - ln y!, at y = 0, 5, 100.
  const cells = (eta: string) => score(`
lp = logdensityof(Poisson.(exp.(${eta})), [0, 5, 100])
`, 'lp');
  close(await cells('[0.1, -0.2, 0.3]'), -342.8006277770752, 'finite point');
  for (const eta of ['[800.0, 0.0, 0.0]', '[0.0, 800.0, 0.0]', '[0.0, 0.0, 800.0]', '[inf, 0.0, 0.0]']) {
    assert.equal(await cells(eta), -Infinity, eta);
  }
});

test('an iid Poisson sum scores -inf at an infinite rate', async () => {
  const iid = (eta: string) => score(`
lp = logdensityof(iid(Poisson(exp(${eta})), 4), [0, 1, 2, 3])
`, 'lp');
  close(await iid('0.1'), -6.305590322090591, 'eta = 0.1');
  assert.equal(await iid('800.0'), -Infinity, 'eta = 800');
  assert.equal(await iid('inf'), -Infinity, 'eta = +inf');
});

// =====================================================================
// Normal
// =====================================================================

test('Normal scores its standardized residual at a large scale', async () => {
  const iid = (mu: string, s: string) => score(`
lp = logdensityof(iid(Normal(${mu}, ${s}), 4), [1.0e300, -1.0e300, 5.0e299, 1.0])
`, 'lp');
  close(await iid('0.0', '1.0e300'), -2767.9028657256736, 'mu = 0, sigma = 1e300');
  close(await iid('1.0e299', '3.0e300'), -2771.2939815470127, 'mu = 1e299, sigma = 3e300');
});

test('Normal at a tiny scale is -inf off the mean and finite at it', async () => {
  // Over [1, 2, 3, 2] at mu = 2, sigma = 1e-300 the cells at 1 and 3 have
  // z = -/+1e300, so the sum is below the binary64 range: -inf. stdlib gave nan
  // at the cells at 2, where it multiplied -inf by (x - mu)^2 = 0.
  const lp = await score(`
lp = logdensityof(iid(Normal(2.0, 1.0e-300), 4), [1.0, 2.0, 3.0, 2.0])
`, 'lp');
  assert.equal(lp, -Infinity, 'mu = 2, sigma = 1e-300');
  // At x = mu the density is -log(sigma) - log(2 pi)/2, large and finite.
  close(REGISTRY.Normal.logpdfFn(2, 2, 1e-300), 689.8565893650091, 'x = mu, sigma = 1e-300');
});

test('Normal keeps a finite score where x - mu or z squared overflows', () => {
  const logpdf = REGISTRY.Normal.logpdfFn;
  // x - mu = 3e308 overflows; (x - mu) / sigma = 3.
  close(logpdf(1.5e308, -1.5e308, 1e308), -714.6151471753708, 'x - mu overflows');
  // z = 1.4e154: z^2 overflows, z^2 / 2 = 9.8e307 does not.
  close(logpdf(1.4e154, 0, 1), -9.8e307, 'z^2 overflows');
});

test('Normal is unchanged at regular points', () => {
  // sigma itself is checked against posreals before the score (param-domains.ts).
  const logpdf = REGISTRY.Normal.logpdfFn;
  // stdlib's documented values: logpdf(2, 0, 1) and logpdf(-1, 4, 2).
  close(logpdf(2, 0, 1), -2.9189385332046727, 'x = 2, mu = 0, sigma = 1');
  close(logpdf(-1, 4, 2), -4.737085713764618, 'x = -1, mu = 4, sigma = 2');
  assert.ok(Number.isNaN(logpdf(NaN, 0, 1)), 'nan variate');
});
