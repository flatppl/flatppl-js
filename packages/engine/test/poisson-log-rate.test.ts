'use strict';

// =====================================================================
// poisson-log-rate.test.ts
// =====================================================================
//
// A Poisson law whose rate is written exp(eta) scores from eta where the rate
// underflows. At eta = -800, exp(eta) rounds to 0, and the rate-0 limit gives
// -inf at every count y > 0. The log density y eta - exp(eta) - ln y! is
// finite there: -1600.69314718056 at y = 2.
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

test('a written exp rate scores from its exponent where the rate underflows', async () => {
  const at = (y: string) => score(`
lp = logdensityof(Poisson(exp(-800.0)), ${y})
`, 'lp');
  close(await at('2'), -1600.69314718056, 'y = 2');
  close(await at('1'), -800.0, 'y = 1');
  assert.equal(await at('0'), 0, 'y = 0');
  assert.equal(await at('-1'), -Infinity, 'y = -1');
});

test('a subnormal rate scores from its exponent too', async () => {
  // exp(-745) is 2^-1074 and exp(-720) is subnormal: log(rate) is not eta.
  for (const [eta, want] of [['-745.0', -1490.69314718056], ['-720.0', -1440.69314718056]] as const) {
    close(await score(`
lp = logdensityof(Poisson(exp(${eta})), 2)
`, 'lp'), want, `eta = ${eta}`);
  }
  close(await score(`
lp = logdensityof(Poisson.(exp.([-745.0, 0.1])), [2, 0])
`, 'lp'), -1491.7983180986355, 'broadcast cells');
});

test('broadcast and iid log-linked Poisson laws score from the exponent', async () => {
  close(await score(`
lp = logdensityof(Poisson.(exp.([-800.0, -750.0])), [2, 3])
`, 'lp'), -3852.484906649788, 'broadcast cells');
  // exp(-inf) = 0 is the rate-0 limit itself: 0 at y = 0.
  close(await score(`
lp = logdensityof(Poisson.(exp.([-inf, -800.0])), [0, 2])
`, 'lp'), -1600.69314718056, 'a -inf exponent');
  // A fixed splat of rates takes the shared-parameter reduction elsewhere.
  close(await score(`
lp = logdensityof(Poisson.(exp.(fill(-800.0, 3))), [2, 2, 2])
`, 'lp'), -4802.079441541679, 'a splat of rates');
  close(await score(`
lp = logdensityof(iid(Poisson(exp(-800.0)), 2), [2, 2])
`, 'lp'), -3201.38629436112, 'iid');
  close(await score(`
x = rowstack([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
lp = logdensityof(Poisson.(exp.(-800.0 .+ x * [0.0, 50.0])), [2, 1, 3])
`, 'lp'), -4602.484906649788, 'linear predictor');
});

test('a written exp rate scores ContinuedPoisson from its exponent', async () => {
  close(await score(`
hep = standard_module("particle-physics", "0.1")
lp = logdensityof(hep.ContinuedPoisson(exp(-800.0)), 2.5)
`, 'lp'), -2001.2009736023472, 'y = 2.5');
});

// Likelihoods: a fixed splat of rates takes the shared-parameter reduction,
// and a live parameter takes the per-atom loop.
const { inBothModes } = require('./_perf-helpers.ts');
const { ctxFor } = require('./_ctx-factory.ts');
const { buildLogPi } = require('../mcmc-density.ts');

async function likelihood(law: string, data: number[]) {
  const { ctx } = ctxFor(`
a ~ Normal(0, 1)
data = ${JSON.stringify(data)}
y ~ ${law}
P = lawof(record(a = a))
K = kernelof(record(y = y), a = a)
L = likelihoodof(K, record(y = data))
posterior = bayesupdate(L, P)
`, 1);
  return buildLogPi(ctx, ctx.derivations.posterior);
}

inBothModes('a log-linked Poisson likelihood scores from the exponent', 'density.fixedLikelihood', async () => {
  const splat = await likelihood('Poisson.(exp.(fill(-800.0, 3)))', [2, 2, 2]);
  close(splat.likOf({ a: 0 }), -4802.079441541679, 'fixed splat');
  const live = await likelihood('Poisson.(exp.(a .+ [0.0, 0.0]))', [2, 3]);
  // 2 eta + 3 eta - ln 2! - ln 3! at eta = -800.
  close(live.likOf({ a: -800 }), -4002.4849066497880, 'live exponent');
  live.priorLikBatch([{ a: -800 }, { a: -800 }]).lik
    .forEach((x: number) => close(x, -4002.4849066497880, 'live exponent, batch'));
});
