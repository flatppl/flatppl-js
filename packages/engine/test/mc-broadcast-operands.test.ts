'use strict';

// A generative kernel broadcast with scalar operands held constant (§04
// broadcasting: non-collection inputs), scored through the Monte Carlo
// marginal. The model is
//
//   y_i = x_i + a·u_i,  x_i ~ Normal(0, 1),  u_i ~ Uniform(0, 1),
//
// so y_i | a has density (Φ(y) − Φ(y − a)) / a for a > 0, and the likelihood
// of the data is L(a) = ∏_i (Φ(y_i) − Φ(y_i − a)) / a.
//
// ORACLES, closed form, values from scipy.stats.norm.cdf. The evidence
// log Z = log ∫ L(a) N(a; 0, 1) da is by scipy.integrate.quad.
//
// MONTE CARLO BOUND. The engine estimates each factor q_i/a with M draws of
// x. log q̂_i has standard deviation ≈ sqrt((1 − q_i) / (M q_i)) (delta
// method). The factors may share draws, so the bound adds the deviations
// rather than their squares, and allows five of them.

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { processSource, orchestrator } = require('../index.ts');
const clm = require('../clm.ts');
const { createWorkerHandler } = require('../worker.ts');
const { ctxFor } = require('./_ctx-factory.ts');

const DATA = '[-0.3, 0.4, 0.9]';
const model = (operands: string, extra = '') => `
pars = elementof(cartprod(a = reals))
a = pars.a
x = elementof(reals)
y = x + a * draw(Uniform(interval(0, 1)))
transport = kernelof(y, x = x, a = a)
xs ~ iid(Normal(0.0, 1.0), 3)
${extra}ys ~ transport.(${operands})
k_model = kernelof(ys, pars = pars)
L = likelihoodof(k_model, ${DATA})
prior = joint(pars = joint(a = Normal(0.0, 1.0)))
posterior = bayesupdate(L, prior)
`;

// log L(a) and the factors q_i at the data, by scale.
const CLOSED: Record<number, { logL: number; q: number[] }> = {
  0.5: { logL: -3.1539696089634277, q: [0.1702331792276507, 0.19524957888735317, 0.1605181330429163] },
  1: { logL: -3.252246430990141, q: [0.285288093225437, 0.3811686238602506, 0.35576771193026946] },
  2: { logL: -3.9650614869608267, q: [0.37136446778937154, 0.6006224499107662, 0.6802738137068578] },
  4: { logL: -5.748328598731637, q: [0.3820800379055764, 0.6552626330201666, 0.8149722714400222] },
};
const LOG_Z = -3.5301456521960346;

const bound = (q: number[], M: number) =>
  5 * q.reduce((s, qi) => s + Math.sqrt((1 - qi) / (M * qi)), 0);

async function logLikelihood(src: string, a: number, M: number): Promise<number> {
  const { ctx } = ctxFor(src + `ll = logdensityof(L, record(pars = record(a = ${a})))\n`, 1);
  ctx.marginalizationCount = M;
  const m = await ctx.getMeasure('ll');
  return (m.value ? m.value.data : m.samples)[0];
}

const M = 200000;

test('a scalar operand scores the closed-form likelihood', async () => {
  for (const a of [0.5, 1, 2]) {
    const got = await logLikelihood(model('xs, a'), a, M);
    const { logL, q } = CLOSED[a];
    assert.ok(Math.abs(got - logL) < bound(q, M), `a = ${a}: ${got} vs ${logL} (bound ${bound(q, M)})`);
  }
});

test('an operand expression replaces its parameter, so `2 * a` scales the kernel', async () => {
  for (const a of [0.5, 1, 2]) {
    const got = await logLikelihood(model('xs, 2 * a'), a, M);
    const { logL, q } = CLOSED[2 * a];
    const tol = bound(q, M);
    // An ignored operand would score L(a), which lies outside the bound.
    assert.ok(Math.abs(CLOSED[a].logL - logL) > tol, `a = ${a}: the two cases must be distinguishable`);
    assert.ok(Math.abs(got - logL) < tol, `a = ${a}: ${got} vs L(2a) = ${logL} (bound ${tol})`);
  }
});

test('a keyword operand binds by the kernel input name', async () => {
  const got = await logLikelihood(model('x = xs, a = a'), 1, M);
  assert.ok(Math.abs(got - CLOSED[1].logL) < bound(CLOSED[1].q, M), `${got} vs ${CLOSED[1].logL}`);
});

// The per-event density integrates to one in z. With one set of draws for
// every z, each draw contributes a box of width a and height 1/a, so the
// trapezoid sum differs from 1 only by the grid step over a.
test('the per-event density of each operand form integrates to one', () => {
  for (const [operands, scale] of [['xs, a', 1], ['xs, 2 * a', 2]] as const) {
    const built = orchestrator.buildDerivations(processSource(model(operands)).bindings);
    const d = built.derivations.posterior;
    const node = clm.lowerMeasure(d.bodyIR || d.bodyName,
      { derivations: built.derivations, bindings: built.bindings, fixedValues: built.fixedValues },
      { derivation: d });
    assert.ok(node && node.mc, `${operands}: the likelihood lowers to the MC marginal`);
    const event = node.body.args[0];
    assert.equal(event.op, 'mcmarginal');
    assert.deepEqual(event.externalRefs, ['pars'], `${operands}: the operand reaches the boundary`);
    const w = createWorkerHandler();
    w.handle({ type: 'init', seed: 11 });
    w.handle({ type: 'setEnv', env: { pars: { a: 0.5 } }, merge: true });
    const h = 0.005;
    let mass = 0;
    for (let z = -6; z <= 7 + 1e-9; z += h) {
      const r = w.handle({ type: 'logDensityN', ir: event, observed: [z], count: 1,
        mcMarginalizationCount: 4000, mcSeed: 7 });
      assert.notEqual(r.type, 'error', r.message);
      mass += h * Math.exp(r.samples[0]);
    }
    assert.ok(Math.abs(mass - 1) < 2 * h / (0.5 * scale), `${operands}: mass ${mass}`);
  }
});

// The posterior's total mass is the evidence Z. Its error has an importance
// part, sqrt(E[L²] − Z²) / (Z sqrt(N)) = 0.0128 at N = 1000 (quadrature), and
// the Monte Carlo part above at a = 0.5, where the posterior mass lies.
test('the posterior forward view carries the closed-form evidence', async () => {
  const N = 1000;
  const Mpost = 20000;
  const { ctx } = ctxFor(model('xs, a'), N);
  ctx.marginalizationCount = Mpost;
  const m = await ctx.getMeasure('posterior');
  const tol = 5 * 0.0128 + bound(CLOSED[0.5].q, Mpost);
  assert.ok(Math.abs(m.logTotalmass - LOG_Z) < tol, `log Z ${m.logTotalmass} vs ${LOG_Z} (bound ${tol})`);
  assert.ok(m.n_eff > N / 2, `n_eff ${m.n_eff}`);
});

test('a second per-event operand refuses with its reason', async () => {
  const src = model('xs, cs', 'cs = a .* [1.0, 2.0, 3.0]\n');
  await assert.rejects(logLikelihood(src, 1, 100),
    /kernel input `a` receives a per-event collection operand; only the one marginalised latent may vary by event/);
});

test('a posterior whose likelihood reads an unfed input names that input', () => {
  const src = `
mu = elementof(reals)
c = elementof(reals)
y ~ Normal(mu + c, 1.0)
K = kernelof(y, mu = mu)
L = likelihoodof(K, 0.5)
prior = joint(mu = Normal(0.0, 1.0))
posterior = bayesupdate(L, prior)
`;
  const built = orchestrator.buildDerivations(processSource(src).bindings);
  const messages = (built.errors || built.diagnostics || []).map((e: any) => e.message);
  assert.ok(messages.some((m: string) => m.includes("its likelihood reads 'c', which the engine can neither feed")),
    messages.join('\n'));
});
