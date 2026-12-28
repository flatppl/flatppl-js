'use strict';
// `normalize(weighted(w, <continuous scalar probability leaf>))` with a
// θ-DEPENDENT `w` resolves Z(θ) = ∫₀¹ w(F_B⁻¹(u); θ) du as an IR EXPRESSION in
// θ, so the IS density route, the MH route
// and the sampling route all score one measure. Spec §06: "logdensityof(
// normalize(M), x) = logdensityof(M, x) − log Z, with Z = totalmass(M) finite
// and nonzero", and §06 `normalize` makes every θ-slice a probability measure.
//
// THE ORACLE IS CLOSED-FORM. e^{θx}·φ(x) = e^{θ²/2}·φ(x−θ), so
// Z(θ) = e^{θ²/2} exactly and `normalize(weighted((x,t)->exp(t*x), Normal(0,1), θ))`
// is Normal(θ, 1). Every density figure below is that Gaussian's log-pdf; the
// sampling figure is the prior mean, which §06 fixes without any quadrature.
//
// BEFORE THIS ARM the two routes disagreed: the density route baked −log Ẑ from
// the inner measure's tracked `logTotalmass` (an importance-sampling estimate
// over the base's own ensemble, so it moved with the sample count — likOf(θ=1)
// was −1.885 at N = 1, −1.019 at N = 64, −1.654 at N = 4000 against the exact
// −1.0439385332046727) while the sampling route REFUSED the same measure.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { ctxFor } = require('./_ctx-factory.ts');
const { buildLogPi } = require('../mcmc-density.ts');
const { leafLogMassExpr, leafRecognize } = require('../leaf-mass-quad.ts');
const { evaluateExpr } = require('../sampler.ts');
const { gradedUnitCells } = require('../quadrature.ts');

const H = 'flatppl_compat = "0.1"\n';
const TILT = 'm = normalize(weighted((x, t) -> exp(t * x), Normal(mu = 0.0, sigma = 1.0), theta))\n';
const OBS = 'y ~ m\nK = kernelof(record(y = y))\nL = likelihoodof(K, record(y = 0.5))\n'
  + 'posterior = bayesupdate(L, lawof(theta))\n';

// log N(0.5; θ, 1) — the normalized measure's own log-pdf at the observation.
const exactAt = (th: number) => -0.5 * Math.log(2 * Math.PI) - 0.5 * (0.5 - th) ** 2;

async function likAt(src: string, N: number, theta: number, seed?: number): Promise<number> {
  const { proc, ctx } = ctxFor(H + src, N);
  const errs = proc.diagnostics.filter((d: any) => d.severity === 'error');
  assert.equal(errs.length, 0, errs.map((e: any) => e.message).join(' | '));
  if (seed != null) { ctx.rootKey = seed; ctx.rootSeed = seed; }
  let deriv: any = null;
  for (const [, v] of Object.entries(ctx.derivations as Record<string, any>)) {
    if (v && (v as any).kind === 'bayesupdate') deriv = v;
  }
  const { likOf } = await buildLogPi(ctx, deriv);
  return likOf({ theta });
}

// =====================================================================
// The density routes
// =====================================================================

test('the MH route matches the closed-form Z(θ) = e^{θ²/2} at every θ', async () => {
  const PRIOR = 'theta ~ Uniform(interval(0.5, 2.0))\n';
  for (const th of [0.5, 1.0, 2.0]) {
    const v = await likAt(PRIOR + TILT + OBS, 8, th);
    assert.ok(Math.abs(v - exactAt(th)) < 1e-7,
      `θ = ${th}: likelihoodof = ${v}, closed form ${exactAt(th)}`);
  }
});

test('the scored value does not move with the sample count or the seed', async () => {
  const src = 'theta ~ Uniform(interval(0.5, 2.0))\n' + TILT + OBS;
  const vals: number[] = [];
  for (const seed of [0xBA5E, 4711]) {
    for (const N of [1, 64, 4000]) vals.push(await likAt(src, N, 1.0, seed));
  }
  const spread = Math.max(...vals) - Math.min(...vals);
  assert.equal(spread, 0, `Z(θ) must be deterministic; spread ${spread} over ${vals.length} runs`);
  assert.ok(Math.abs(vals[0] - exactAt(1.0)) < 1e-7, `likelihoodof = ${vals[0]}`);
});

test('the IS posterior mean matches the exact posterior', async () => {
  // Prior θ ~ U(0.5, 2), likelihood p(0.5 | θ) = φ(0.5 − θ). The posterior mean
  // ∫θφ(0.5−θ)dθ / ∫φ(0.5−θ)dθ over [0.5, 2] is 1.1219509778 (scipy `quad`, and
  // it is the observation-side check the MH figures above cannot give: it runs
  // through mat-density's own copy of the resolver).
  const { proc, ctx } = ctxFor(H + 'theta ~ Uniform(interval(0.5, 2.0))\n' + TILT + OBS, 60000);
  assert.equal(proc.diagnostics.filter((d: any) => d.severity === 'error').length, 0);
  const p = await ctx.getMeasure('posterior');
  const d: Float64Array = p.samples;
  const lw: Float64Array = p.logWeights;
  let mx = -Infinity;
  for (let i = 0; i < lw.length; i++) if (lw[i] > mx) mx = lw[i];
  let s = 0, w = 0;
  for (let i = 0; i < d.length; i++) { const e = Math.exp(lw[i] - mx); s += e * d[i]; w += e; }
  const mean = s / w;
  assert.ok(Math.abs(mean - 1.1219509778) < 0.01,
    `IS posterior E[θ] = ${mean}, exact 1.1219509778`);
});

test('a latent θ and a constant θ score the same measure alike', async () => {
  // With θ fixed the measure is θ-INDEPENDENT and takes `weightedLeafQuadLogZ`'s
  // ADAPTIVE quadrature at tolerance 1e-10; with θ latent it takes this arm's
  // per-point rule. Two spellings of one measure, so the two numbers must
  // agree — the property a Monte-Carlo estimator here would break by ~0.1 nats.
  const { ctx } = ctxFor(H
    + 'm = normalize(weighted(x -> exp(1.0 * x), Normal(mu = 0.0, sigma = 1.0)))\n'
    + 'ld = logdensityof(m, 0.5)\n', 1);
  const fixed = (await ctx.getMeasure('ld')).samples[0];
  const latent = await likAt('theta ~ Uniform(interval(0.5, 2.0))\n' + TILT + OBS, 8, 1.0);
  assert.ok(Math.abs(latent - fixed) < 1e-7,
    `latent-θ ${latent} vs constant-θ ${fixed}`);
});

// =====================================================================
// The sampling route
// =====================================================================

test('the sampled θ-marginal is the prior, not the Z-tilted prior', async () => {
  // §06 makes each θ-slice a probability measure, so the θ-marginal of the
  // sampled joint is the prior exactly. This shape used to REFUSE on this route
  // (no per-θ expression existed); before that refusal the pooled divisor gave
  // E[θ] = 1.3557 against the prior's 1.0, matching the Z-tilted
  // ∫θe^{θ²/2}/∫e^{θ²/2} = 1.3510637950 over [0, 2].
  const n = 60000;
  const { ctx } = ctxFor(H + 'theta ~ Uniform(interval(0.0, 2.0))\n' + TILT + 'y ~ m\n', n);
  const y = await ctx.getMeasure('y');
  const th = await ctx.getMeasure('theta');
  const lw: Float64Array = y.logWeights;
  let mx = -Infinity;
  for (let i = 0; i < lw.length; i++) if (lw[i] > mx) mx = lw[i];
  let et = 0, ey = 0, w = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(lw[i] - mx);
    et += e * th.samples[i]; ey += e * y.samples[i]; w += e;
  }
  et /= w; ey /= w;
  assert.ok(Math.abs(et - 1.0) < 0.03, `E[θ] = ${et}, prior mean 1.0`);
  assert.ok(Math.abs(et - 1.3510637950) > 0.2, `E[θ] = ${et} is the Z-TILTED 1.3510637950`);
  // y | θ ~ Normal(θ, 1), so E[y] = E[θ] = 1.0 — the variate side of the same
  // statement, which a divisor right for θ but wrong per atom would miss.
  assert.ok(Math.abs(ey - 1.0) < 0.06, `E[y] = ${ey}, exact 1.0`);
});

// =====================================================================
// The mass expression itself
// =====================================================================

function leafMassExpr(node: any, ctx: any) {
  const log = leafLogMassExpr(node, ctx);
  return log && { kind: 'call', op: 'exp', args: [log] };
}

const leafIR = (op: string, body: any, kwargs?: any) => ({
  kind: 'call', op: 'normalize', args: [{
    kind: 'call', op,
    args: [{ kind: 'call', op: 'functionof', params: ['x'], body }, {
      kind: 'call', op: 'Normal',
      kwargs: kwargs || { mu: { kind: 'lit', value: 0 }, sigma: { kind: 'lit', value: 1 } },
    }],
  }],
});
const thetaTimesX = () => ({ kind: 'call', op: 'mul', args: [
  { kind: 'ref', ns: 'self', name: 'theta' }, { kind: 'ref', ns: '%local', name: 'x' }] });
const LATENT_CTX = {
  bindings: new Map([['theta', { ir: { kind: 'lit', value: 1 } }]]), fixedValues: new Map(),
};

test('the emitted Ẑ(θ) tracks e^{θ²/2} across θ', () => {
  const expr = leafMassExpr(leafIR('weighted', { kind: 'call', op: 'exp', args: [thetaTimesX()] }),
    LATENT_CTX);
  for (const th of [0.5, 1, 2, 3]) {
    const got = evaluateExpr(expr, { theta: th });
    const want = Math.exp(th * th / 2);
    assert.ok(Math.abs(got / want - 1) < 1e-5, `θ = ${th}: Ẑ = ${got}, Z = ${want}`);
  }
});

test('the log-space spelling integrates e^ℓ, not ℓ', () => {
  // `logweighted(ℓ, B)` has mass ∫ e^ℓ dB (§06 logweighted), so the two
  // spellings of one measure must emit the same Ẑ. (The density WALKER does not
  // yet score a general function-of-variate `logweighted` numerator — it asks
  // for the §12 product_dist add-fold — so this is pinned at the mass builder.)
  const asLog = leafMassExpr(leafIR('logweighted', thetaTimesX()), LATENT_CTX);
  const asExp = leafMassExpr(leafIR('weighted',
    { kind: 'call', op: 'exp', args: [thetaTimesX()] }), LATENT_CTX);
  for (const th of [0.5, 1, 2]) {
    assert.equal(evaluateExpr(asLog, { theta: th }), evaluateExpr(asExp, { theta: th }));
  }
});

test('the accuracy gate hands back +∞ where the rule cannot resolve Z', () => {
  // ∫ e^{θx²} dΦ = (1−2θ)^{-1/2} for θ < 1/2 and does not exist for θ ≥ 1/2, so
  // one expression must produce both answers. Without the gate the fixed rule
  // returned a large finite number for the divergent side.
  const expr = leafMassExpr(leafIR('weighted', { kind: 'call', op: 'exp', args: [
    { kind: 'call', op: 'mul', args: [
      { kind: 'ref', ns: 'self', name: 'theta' },
      { kind: 'call', op: 'mul', args: [
        { kind: 'ref', ns: '%local', name: 'x' }, { kind: 'ref', ns: '%local', name: 'x' }] }] }] }),
    LATENT_CTX);
  for (const th of [0.1, 0.3]) {
    const got = evaluateExpr(expr, { theta: th });
    assert.ok(Math.abs(got / Math.pow(1 - 2 * th, -0.5) - 1) < 1e-3,
      `θ = ${th}: Ẑ = ${got}, Z = ${Math.pow(1 - 2 * th, -0.5)}`);
  }
  for (const th of [0.5, 1.0, 4.0]) {
    assert.equal(evaluateExpr(expr, { theta: th }), Infinity, `θ = ${th} must refuse`);
  }
});

test('a divergent Z reaches the caller as a loud refusal, not a number', async () => {
  const { ctx } = ctxFor(H + 'theta ~ Uniform(interval(0.5, 2.0))\n'
    + 'm = normalize(weighted((x, t) -> exp(t * x * x), Normal(mu = 0.0, sigma = 1.0), theta))\n'
    + 'y ~ m\n', 64);
  await assert.rejects(() => Promise.resolve(ctx.getMeasure('y')),
    /total mass of the inner measure is Infinity/);
});

test('a θ-INDEPENDENT weight is left to the adaptive arm', () => {
  const noTheta = { kind: 'call', op: 'exp', args: [{ kind: 'ref', ns: '%local', name: 'x' }] };
  assert.equal(leafRecognize(leafIR('weighted', noTheta), LATENT_CTX), null);
  assert.equal(leafMassExpr(leafIR('weighted', noTheta), LATENT_CTX), null);
});

test('a base whose PARAMETERS move with a latent declines — the open shape', () => {
  // F_B⁻¹ is evaluated at rewrite time, so a latent base parameter has no value
  // here and the arm declines. §07's `builtin_fromuniform` is the spec surface
  // that would express it per θ; recorded OPEN in
  // flatppl-dev/TODO-flatppl-js.md rather than closed here.
  const latentMu = { mu: { kind: 'ref', ns: 'self', name: 'theta' },
    sigma: { kind: 'lit', value: 1 } };
  const body = { kind: 'call', op: 'exp', args: [thetaTimesX()] };
  assert.equal(leafMassExpr(leafIR('weighted', body, latentMu), LATENT_CTX), null);
});

test('a discrete base declines (no entry in the inverse-CDF ladder)', () => {
  const node = {
    kind: 'call', op: 'normalize', args: [{
      kind: 'call', op: 'weighted', args: [
        { kind: 'call', op: 'functionof', params: ['x'], body: thetaTimesX() },
        { kind: 'call', op: 'Poisson', kwargs: { rate: { kind: 'lit', value: 3 } } }],
    }],
  };
  assert.equal(leafMassExpr(node, LATENT_CTX), null);
});

test('a weight body too large to inline is refused, not pooled', () => {
  // The fallback at every call site is the mass POOLED over the atom ensemble,
  // which is E[Z] rather than Z(θ) — the number this arm exists to remove — so
  // an over-budget body must throw rather than return null.
  let body: any = thetaTimesX();
  for (let i = 0; i < 120; i++) body = { kind: 'call', op: 'add', args: [body, thetaTimesX()] };
  // The old fixed grid copied this 121-term weight at every node.
  // The exact moment fits. A genuinely oversized body must still refuse.
  const tilt = leafIR('weighted', { kind: 'call', op: 'exp', args: [body] });
  assert.equal(evaluateExpr(leafLogMassExpr(tilt, LATENT_CTX), { theta: 1 }), 121**2 / 2);
  for (let i = 0; i < 10; i++) body = { kind: 'call', op: 'add', args: [body, body] };
  const big = { kind: 'call', op: 'exp', args: [body] };
  assert.throws(() => leafMassExpr(leafIR('weighted', big), LATENT_CTX),
    /over the budget of/);
});

test('the graded rule is a partition of (0,1) with unit total weight', () => {
  const cells = gradedUnitCells(40);
  assert.equal(cells.length, 80);
  let total = 0;
  let prev = 0;
  for (const c of cells) {
    for (let i = 0; i < c.us.length; i++) {
      total += c.ws[i];
      assert.ok(c.us[i] > prev - 1e-300 && c.us[i] < 1, `node ${c.us[i]} outside (0,1)`);
    }
    prev = c.us[c.us.length - 1];
  }
  assert.ok(Math.abs(total - 1) < 1e-15, `Σ weights = ${total}`);
  assert.ok(cells[cells.length - 1].us[0] > 1 - Math.pow(2, -39),
    'the outermost cell must sit inside 2^-39 of the endpoint');
});

test('a moving Gaussian peak uses its own Normal product at each parameter point', async () => {
  for (const width of [0.2, 0.1, 0.05, 0.01]) {
    const { ctx } = ctxFor(`k ~ Normal(0.0,3.0)
y ~ normalize(weighted((x,p)->exp(-0.5*((x-p)/${width})^2),Normal(0.0,1.0),k))
L = likelihoodof(kernelof(y,k=k),0.7)
post = bayesupdate(L,lawof(record(k=k)))`, 8);
    const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
    const v = width**2 / (1 + width**2);
    const want = (k: number) => -0.5 * (Math.log(2*Math.PI*v) + (0.7-k/(1+width**2))**2/v);
    for (const k of [0.7, 2, -1, 0.7]) assert.ok(Math.abs(likOf({ k }) - want(k)) < 1e-10);
    const { logWeights } = await ctx.getMeasure('post');
    const { samples } = await ctx.getMeasure('k');
    for (let i = 0; i < samples.length; i++) {
      assert.ok(Math.abs(logWeights[i] - logWeights[0] - (want(samples[i]) - want(samples[0]))) < 1e-9);
    }
  }
});

test('exponential tilts retain finite log moments far into the tail', async () => {
  for (const base of ['Exponential(1.0)', 'Normal(0.0,1.0)']) {
    const { ctx } = ctxFor(`k ~ Normal(0.0,3.0)
y ~ normalize(weighted((x,p)->exp(p*x),${base},k))
L = likelihoodof(kernelof(y,k=k),0.3)
post = bayesupdate(L,lawof(record(k=k)))`, 2);
    const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
    const normal = base.startsWith('Normal');
    for (const k of normal ? [4,6,10,40] : [0.8,0.9,0.99]) {
      const want = normal ? -0.5 * (Math.log(2*Math.PI) + (0.3-k)**2) : Math.log1p(-k) - (1-k)*0.3;
      assert.ok(Math.abs(likOf({ k }) - want) < 1e-12);
    }
    if (!normal) assert.throws(() => likOf({ k: 1 }), /INFINITE total mass/);
  }
});

test('live weights use the current moments of the probability law', async () => {
  for (const [base, weight, mean, second] of [
    ['Normal(2.0,3.0)', '1.0+p*x^2', 2, 13],
    ['Gamma(2.0,4.0)', '1.0+p*x^2', 0.5, 6/16],
    ['Exponential(3.0)', '1.0+p*x', 1/3, 0],
    ['Beta(2.0,3.0)', '1.0+p*x', 2/5, 0],
  ] as const) {
    const { ctx } = ctxFor(`k ~ Uniform(unitinterval)
y ~ normalize(weighted((x,p)->${weight},${base},k))
L = likelihoodof(kernelof(y,k=k),0.5)
post = bayesupdate(L,lawof(record(k=k)))`, 16);
    const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
    const want = (k: number) => Math.log1p(k * (second ? 0.25 : 0.5)) - Math.log1p(k * (second || mean));
    const { logWeights } = await ctx.getMeasure('post');
    const { samples } = await ctx.getMeasure('k');
    const baseScore = likOf({ k: 0 });
    for (let i = 0; i < samples.length; i++) {
      assert.ok(Math.abs(likOf({ k: samples[i] }) - baseScore - want(samples[i])) < 2e-12);
      assert.ok(Math.abs(logWeights[i] - logWeights[0] - want(samples[i]) + want(samples[0])) < 2e-12);
    }
    assert.throws(() => likOf({ k: -1.1 }), /non-negative weight/);
  }
});

test('a changing amplitude scales the mean of the entire fixed function', async () => {
  for (const [base, term, atHalf, mean] of [
    ['Normal(0.0,1.0)', 'x^4', 1/16, 3],
    ['Normal(0.0,1.0)', 'cos(x)', Math.cos(0.5), Math.exp(-0.5)],
    ['Beta(2.0,3.0)', 'x^2', 1/4, 1/5],
    ['Beta(0.5,0.5)', 'x^2', 1/4, 3/8],
    ['Normal(0.0,1.0)', 'exp(-50.0*(x-1.0)^2)', Math.exp(-12.5), Math.exp(-50/101)/Math.sqrt(101)],
  ] as const) {
    const { ctx } = ctxFor(`k ~ Uniform(unitinterval)
y ~ normalize(weighted((x,p)->1.0+p*${term},${base},k))
L = likelihoodof(kernelof(y,k=k),0.5)
post = bayesupdate(L,lawof(record(k=k)))`, 16);
    const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
    const { samples } = await ctx.getMeasure('k');
    const { logWeights } = await ctx.getMeasure('post');
    const delta = (k: number) => Math.log1p(k*atHalf) - Math.log1p(k*mean);
    const start = likOf({ k: 0 });
    for (let i = 0; i < samples.length; i++) {
      assert.ok(Math.abs(likOf({ k: samples[i] }) - start - delta(samples[i])) < 2e-12);
      assert.ok(Math.abs(logWeights[i] - logWeights[0] - delta(samples[i]) + delta(samples[0])) < 2e-12);
    }
    assert.throws(() => likOf({ k: -2 }), /non-negative weight/);
  }
});

test('moving weights integrate against the density on its own support', async () => {
  // Independent integrals of w(x, 0.3) f(x) split at 0.3, the mode and the fixed peak.
  for (const [base, weight, want] of [
    ['Gamma(3.0,2.0)', 'invlogit(3.0*(x-p))', -1.325784841582893],
    ['Beta(2.0,3.0)', 'invlogit(3.0*(x-p))', 0.5341524178059865],
    ['Normal(0.0,1.0)', '0.05+0.9*invlogit(3.0*(x-p))', -0.6078232230645925],
    ['Gamma(3.0,2.0)', '0.1+exp(-200.0*(x-p)^2)', -1.217830839566925],
    ['Normal(0.0,1.0)', '0.1+1.0/(1.0+100.0*(x-p)^2)', -0.6930030307141759],
    ['Exponential(1.0)', 'exp(-50.0*(x-p)^2)+exp(-200.0*(x-1.0)^2)', -1.0408884764812396],
  ] as const) {
    const { ctx } = ctxFor(`k ~ Uniform(unitinterval)
y ~ normalize(weighted((x,p)->${weight},${base},k))
L = likelihoodof(kernelof(y,k=k),0.5)
post = bayesupdate(L,lawof(record(k=k)))`, 2);
    const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
    assert.ok(Math.abs(likOf({ k: 0.3 }) - want) < 2e-12, weight);
  }
});

test('two exponential terms keep a finite log weight in the far tail', async () => {
  const { ctx } = ctxFor(`k ~ Uniform(unitinterval)
y ~ normalize(weighted((x,p)->exp(-50.0*(x-p)^2)+exp(-200.0*(x-1.0)^2),Exponential(1.0),k))
L = likelihoodof(kernelof(y,k=k),6.5)
post = bayesupdate(L,lawof(record(k=k)))`, 128);
  const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
  const want = -6.5 - 50*6.2**2 - Math.log(0.23244270288764912);
  assert.ok(Math.abs(likOf({ k: 0.3 }) - want) < 2e-12);
  assert.ok((await ctx.getMeasure('y')).logWeights.every(Number.isFinite));
});

test('a shifted exponential weight keeps its constant term in the mass', async () => {
  for (const [base, weight] of [
    ['Normal(0.0,1.0)', '0.1+exp(-0.5*((x-p)/0.05)^2)'],
    ['Exponential(1.0)', '1.0-exp(-p*x)'],
  ]) {
    const { ctx } = ctxFor(`k ~ Gamma(2.0,1.0)
y ~ normalize(weighted((x,p)->${weight},${base},k))
L = likelihoodof(kernelof(y,k=k),0.3)
post = bayesupdate(L,lawof(record(k=k)))`, 2);
    const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
    for (const k of [0.1, 0.3, 0.5, 2]) {
      const z = 0.1 + 0.05/Math.sqrt(1.0025) * Math.exp(-0.5*k*k/1.0025);
      const want = base.startsWith('Normal')
        ? -0.5*(Math.log(2*Math.PI)+0.09) + Math.log((0.1+Math.exp(-200*(0.3-k)**2))/z)
        : -0.3 + Math.log(-Math.expm1(-0.3*k)*(1+k)/k);
      assert.ok(Math.abs(likOf({ k }) - want) < 2e-12);
    }
  }
});

test('logistic masses use the base location, scale and half-line', async () => {
  // Symmetry gives E[sigmoid(k(X-2))] = 1/2 for X symmetric about 2.
  // For X exponential of rate k, exp(-kX) is uniform and E[1/(1+U)] = log 2.
  for (const [base, body, k, logBase, z] of [
    ['Normal(2.0,3.0)', 'invlogit(p*(x-2.0))', 80, -Math.log(3*Math.sqrt(2*Math.PI)), 0.5],
    ['Exponential(2.0)', '1.0/(1.0+exp(-p*x))', 2, Math.log(2)-4, Math.LN2],
  ] as const) {
    const { ctx } = ctxFor(`k ~ Normal(0.0,3.0)
y ~ normalize(weighted((x,p)->${body},${base},k))
L = likelihoodof(kernelof(y,k=k),2.0)
post = bayesupdate(L,lawof(record(k=k)))`, 2);
    const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
    for (const p of [k, -k, 0]) {
      const mass = p === 0 ? 0.5 : p > 0 ? z : 1-z;
      const logw = z === 0.5 ? -Math.LN2 : -Math.log1p(Math.exp(-2*p));
      assert.ok(Math.abs(likOf({ k:p }) - logBase - logw + Math.log(mass)) < 2e-12);
    }
  }
});

test('a remote logistic transition retains a small but finite normalizer', async () => {
  const { ctx } = ctxFor(`k ~ Normal(0.0,3.0)
y ~ normalize(weighted((x,p)->invlogit(3.0*(x-p)),Normal(0.0,1.0),k))
L = likelihoodof(kernelof(y,k=k),0.7)
post = bayesupdate(L,lawof(record(k=k)))`, 2);
  const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
  // The relative error of replacing sigmoid(t) by exp(t) in the integral
  // is bounded by E[exp(2t)]/E[exp(t)] = exp(13.5 - 3k).
  const want = -0.5 * (Math.log(2*Math.PI) + (0.7-3)**2);
  for (const k of [30, 60, 150]) assert.ok(Math.abs(likOf({ k }) - want) < 2e-12);
});

test('a moving logistic weight integrates the transition at each slope', async () => {
  const { ctx } = ctxFor(`k ~ Normal(0.0,3.0)
y ~ normalize(weighted((x,p)->1.0/(1.0+exp(-p*(x-0.5))),Normal(0.0,1.0),k))
L = likelihoodof(kernelof(y,k=k),0.3)
post = bayesupdate(L,lawof(record(k=k)))`, 2);
  const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
  // Direct integration against the standard Normal on [-12,12], step 12/65536.
  for (const [k,z] of [[20,0.3092557804594718], [100,0.30856648577385143]]) {
    const want = -0.5*(Math.log(2*Math.PI)+0.3**2) - Math.log1p(Math.exp(0.2*k)) - Math.log(z);
    assert.ok(Math.abs(likOf({ k }) - want) < 1e-11);
  }
});

test('a change of polynomial basis preserves zeros and negative neighbourhoods', async () => {
  for (const [w, atHalf, mass, invalid] of [
    ['x+p*x^2', (p: number) => 0.5+p/4, (p: number) => 1/2+p/3, -1-Number.EPSILON],
    ['1.0-x+p*x^2-p*x^3', (p: number) => 0.5+p/8, (p: number) => 1/2+p/12, -1.01],
    ['2.0*p*(1.0-x)+3.0*(1.0-p)*(1.0-x)^2', (p: number) => p+0.75*(1-p), () => 1, -0.01],
    ['p*2.0*x+(1.0-p)*3.0*x^2', (p: number) => p+0.75*(1-p), () => 1, -0.01],
    ['x^2-2.0*p*x+p^2', (p: number) => (0.5-p)**2, (p: number) => 1/3-p+p*p],
  ] as const) {
    const { ctx } = ctxFor(`a ~ Normal(0.0,1.0)
y ~ normalize(weighted((x,p)->${w},Lebesgue(unitinterval),a))
L = likelihoodof(kernelof(y,a=a),0.5)
post = bayesupdate(L,lawof(record(a=a)))`, 2);
    const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
    for (const a of [0.2,0.8,0.2]) {
      assert.ok(Math.abs(likOf({a}) - Math.log(atHalf(a)/mass(a))) < 1e-12);
    }
    if (invalid != null) assert.throws(() => likOf({ a: invalid }), /non-negative/);
  }
});

test('a sampled coefficient keeps its shared intermediate values', async () => {
  const sums = Array.from({length: 60}, (_,i) => `a${i+1} = a${i} + a${i}`);
  const { ctx } = ctxFor(`a0 ~ Uniform(unitinterval)
${sums.join('\n')}
y ~ normalize(weighted((x,p)->p*x,Lebesgue(interval(0.0,2.0)),a60))
L = likelihoodof(kernelof(y,a0=a0),1.0)
post = bayesupdate(L,lawof(record(a0=a0)))`, 2);
  const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
  for (const a0 of [0.5, 0.125]) assert.ok(Math.abs(likOf({a0}) + Math.LN2) < 1e-12);
});

test('coefficient extraction preserves sharing through the integration variable', async () => {
  const means = Array.from({length: 32}, (_,i) => `u${i+1} = 0.5*(u${i}+u${i})`);
  // The affine mean is the midpoint value. Logistic symmetry gives
  // a mean of one half against the centred Normal.
  for (const [weight, base, expected] of [
    ['1.0+u32', 'Lebesgue(interval(0.0,2.0))', -Math.LN2],
    ['invlogit(u32)', 'Normal(0.0,1.0)', Math.LN2 - Math.log1p(Math.exp(-0.7)) - 0.5 * (1 + Math.log(2 * Math.PI))],
  ] as const) {
    const { ctx } = ctxFor(`x = elementof(reals)
p = elementof(reals)
u0 = p*x
${means.join('\n')}
w = ${weight}
f = functionof(w, x=x, p=p)
a ~ Uniform(unitinterval)
y ~ normalize(weighted(f,${base},a))
L = likelihoodof(kernelof(y,a=a),1.0)
post = bayesupdate(L,lawof(record(a=a)))`, 2);
    const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
    assert.ok(Math.abs(likOf({a:0.7}) - expected) < 1e-12);
  }
});

test('smooth weights retain their mass across changes of coordinates', async () => {
  // Independent quadrature of w(x) f(x) split at the mode, transition
  // and peak. The score is log(w(0.7) f(0.7)) - log(integral).
  for (const [base, weight, want] of [
    ['Gamma(0.7,1.0)', 'invlogit(3.0*(x-p))', -0.6401179910981198],
    ['StudentT(3.0)', 'invlogit(3.0*(x-p))', -0.6703127891417978],
    ['LogNormal(0.0,0.5)', 'exp(-p*x)', -0.008505643092735216],
    ['Beta(0.8,3.0)', '0.1+exp(-0.5*((x-p)/0.05)^2)', -2.589706123479939],
    ['Normal(0.0,1.0)', 'sqrt(1.0+p*x^2)', -1.2163386810109351],
    ['Normal(0.0,1.0)', 'softplus(x-p)', -0.847478322913735],
    ['Exponential(1.0)', 'softplus(x-p)', -0.9626652912044125],
    ['Normal(0.0,1.0)', 'log1p(exp(x-p))', -0.847478322913735],
    ['Weibull(1.5,1.0)', '1.0-invlogit(3.0*(x-p))', -0.3961799557020196],
    ['Cauchy(0.0,1.0)', '1.0-invlogit(3.0*(x-p))', -2.4559469331258006],
    ['StudentT(1.0)', 'invlogit(3.0*(p-x))', -2.4559469331258006],
    ['Laplace(0.0,1.0)', 'invlogit(3.0*(x-p))', -0.7429159654703223],
    ['Laplace(0.0,1.0)', 'softplus(x-p)', -1.189734335345097],
    ['InverseGamma(3.0,2.0)', 'log1p(exp(x-p))', -0.2830396481850152],
    ['InverseGamma(3.0,2.0)', 'sqrt(1.0+p*x^2)', -0.1477795225442685],
    ['StudentT(4.0)', '(1.0+p*x^2)^0.5', -1.3891685983332114],
    ['InverseGamma(3.0,2.0)', 'invlogit(3.0*(x-p))', -0.061602670263763676],
    ['StudentT(4.0)', '1.0+0.5*cos(p*x)', -1.2506130054972804],
    ['LogNormal(0.0,2.0)', '1.0+0.5*cos(p*x)', -1.153804055442367],
    ['Exponential(1.0)', 'x/(x+p)', -0.599768085912184],
    ['Exponential(1.0)', '1.0/(1.0+p*x^4)', -0.45367265254547184],
    ['Exponential(1.0)', '1.0/(1.0+((x-p)/0.3)^2)^2', -1.5656198016240594],
    ['Normal(0.0,1.0)', '(1.0+((x-p)/0.3)^2)^(-2.0)', -1.4597748091446168],
  ] as const) {
    const { ctx } = ctxFor(`a ~ Uniform(unitinterval)
y ~ normalize(weighted((x,p)->${weight},${base},a))
L = likelihoodof(kernelof(y,a=a),0.7)
post = bayesupdate(L,lawof(record(a=a)))`, 2);
    const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
    assert.ok(Math.abs(likOf({a:0.3}) - want) < 2e-12, weight);
  }
});

test('logistic tails and remote peaks survive repeated observations', async () => {
  // For the exponential base the peak at 830 contributes less than
  // exp(-800). The two logistic spellings have the same integral.
  for (const [base, weight, a, want] of [
    ['Exponential(1.0)', '0.5*(1.0+tanh(2.0*(x-p)))', 6, -47.71502733665],
    ['Normal(0.0,1.0)', '(tanh(2.0*(x-p))+1.0)/2.0', 6, -18.86211347378],
    ['Exponential(1.0)', '0.1+exp(-0.5*((x-p)/0.05)^2)', 830, -2.2],
    ['LogNormal(0.0,0.5)', 'invlogit(3.0*(x-p))', 2.1933184572220266e-9, -2.786925285025],
    ['LogNormal(0.0,0.5)', '0.1+exp(-0.5*((x-p)/0.05)^2)', 2.1933184572220266e-9, -2.519183483804],
  ] as const) {
    const { ctx } = ctxFor(`a ~ Exponential(1.0)
y ~ iid(normalize(weighted((x,p)->${weight},${base},a)),3)
L = likelihoodof(kernelof(y,a=a),[0.3,0.7,1.2])
post = bayesupdate(L,lawof(record(a=a)))`, 2);
    const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
    assert.ok(Math.abs(likOf({a}) - want) < 1e-10, weight);
  }
});

test('normalization cancels a remote logistic scale before rounding', async () => {
  // The tilted law is standard Normal shifted by 3. The relative
  // correction is bounded by exp(13.5 - 3a).
  const want = [0.3,0.7,1.2].reduce((s,x) => s - 0.5*(Math.log(2*Math.PI)+(x-3)**2),0);
  for (const w of ['0.9*invlogit(3.0*(x-p))','invlogit(3.0*(x-p))/2.0',
    '0.45*(1.0+tanh(1.5*(x-p)))','0.5+0.5*tanh(1.5*(x-p))',
    'exp(3.0*(x-p))/(1.0+exp(3.0*(x-p)))']) {
    const { ctx } = ctxFor(`a ~ Exponential(1.0)
y ~ iid(normalize(weighted((x,p)->${w},Normal(0.0,1.0),a)),3)
L = likelihoodof(kernelof(y,a=a),[0.3,0.7,1.2])
post = bayesupdate(L,lawof(record(a=a)))`, 2);
    const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
    for (const a of [240,300,600,1e18]) assert.ok(Math.abs(likOf({a})-want) < 1e-11, w);
  }
});

test('exponential tilting includes every factor at a moving transition', async () => {
  const xs = [0.3,0.7,1.2];
  // With slope s > rate r the logistic integral over the full line
  // is exp(-r*a) π/(s sin(πr/s)). At a=300 the negative tail is negligible.
  for (const [w,r] of [['0.9*invlogit(3.0*(x-p))',1],
    ['invlogit(3.0*(x-p))*exp(-0.5*x)',1.5]] as const) {
    const { ctx } = ctxFor(`a ~ Exponential(1.0)
y ~ iid(normalize(weighted((x,p)->${w},Exponential(1.0),a)),3)
L = likelihoodof(kernelof(y,a=a),[0.3,0.7,1.2])
post = bayesupdate(L,lawof(record(a=a)))`, 2);
    const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
    const want = xs.reduce((s,x) => s+(3-r)*(x-300)-Math.log(Math.PI/(3*Math.sin(Math.PI*r/3))),0);
    assert.ok(Math.abs(likOf({a:300})-want)<1e-10);
  }
});

test('a remote turn-on and a Gaussian peak share a finite log scale', async () => {
  const {ctx} = ctxFor(`a ~ Exponential(1.0)
y ~ iid(normalize(weighted((x,p)->invlogit(4.0*(x-p))*exp(-0.5*((x-1.0)/0.3)^2),Exponential(1.0),a)),3)
L = likelihoodof(kernelof(y,a=a),[0.3,0.7,1.2])
post = bayesupdate(L,lawof(record(a=a)))`, 2);
  const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
  // Completing the square gives N(1+3·0.3²,0.3²) conditioned on x>0.
  for (const a of [180,200,2e5]) assert.ok(Math.abs(likOf({a})+6.20430709295641)<1e-11);
});

test('normalized draws keep relative weights after removing the shared scale', async () => {
  const { ctx } = ctxFor(`a ~ Uniform(interval(1e16,2e16))
y ~ normalize(weighted((x,p)->0.9*invlogit(3.0*(x-p)),Normal(0.0,1.0),a))`, 128);
  const {samples, logWeights} = await ctx.getMeasure('y');
  // Relative to the proposal the log weight is 3x plus a common constant.
  for (let i=1;i<samples.length;i++) {
    assert.ok(Math.abs(logWeights[i]-logWeights[0]-3*(samples[i]-samples[0]))<1e-12);
  }
});

test('a small exponential complement is a linear tilt in the limit', async () => {
  const { ctx } = ctxFor(`a ~ Exponential(1.0)
y ~ normalize(weighted((x,p)->1.0-exp(-p*x),Exponential(1.0),a))
L = likelihoodof(kernelof(y,a=a),0.7)
post = bayesupdate(L,lawof(record(a=a)))`, 2);
  const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
  assert.ok(Math.abs(likOf({a:1e-24}) - (Math.log(0.7)-0.7))<1e-12);
});

test('a logistic complement retains small probabilities in the density and mass', async () => {
  const { ctx } = ctxFor(`a ~ Normal(0.0,1.0)
y ~ normalize(weighted((x,p)->1.0-invlogit(3.0*(x-p)),Normal(0.0,1.0),a))
L = likelihoodof(kernelof(y,a=a),0.7)
post = bayesupdate(L,lawof(record(a=a)))`, 2);
  const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
  // Integrate expit(3*(a-x)) under a standard Normal, split at a.
  assert.ok(Math.abs(likOf({a:-12}) + 7.763938533035475) < 1e-11);
});

test('record fields give the same log odds and softplus in the score and the draws', async () => {
  // Integrate f(x)*w(x) on the support of f, split at the midpoint of the gate.
  for (const [base, gate, soft] of [
    ['Normal(0.0,1.0)', -2.02195993661648, -3.0943189352044356],
    ['Exponential(1.0)', -2.407933357753932, -4.58580718474351],
    ['LogNormal(0.0,0.5)', -3.4209493626822427, -5.02423566057884],
  ] as const) {
    const t='((x-p.m)/p.w)';
    for (const [weight,want] of [[`exp(${t})/(1.0+exp(${t}))`,gate],[`log(1.0+exp(${t}))`,soft]] as const) {
      const {ctx}=ctxFor(`m ~ Uniform(interval(0.0,2.0))
w ~ Uniform(interval(0.1,0.6))
y ~ iid(normalize(weighted((x,p)->${weight},${base},record(m=m,w=w))),3)
L=likelihoodof(kernelof(y,m=m,w=w),[0.3,0.7,1.2])
post=bayesupdate(L,lawof(record(m=m,w=w)))`,32);
      const {likOf}=await buildLogPi(ctx,ctx.derivations.post);
      assert.ok(Math.abs(likOf({m:0.5,w:0.3})-want)<1e-11,base);
      assert.ok((await ctx.getMeasure('post')).logWeights.every(Number.isFinite));
    }
  }
});

test('a remote product keeps the polynomial moment of its tilted law', async () => {
  const xs=[0.3,0.7,1.2];
  // Under the exponential tilt the law is N(3,1), whose second moment is 10.
  const want=xs.reduce((s,x)=>s+2*Math.log(x)-Math.log(10)-0.5*(Math.log(2*Math.PI)+(x-3)**2),0);
  for (const w of ['x^2*invlogit(3.0*(x-p))','x^2*(1.0+tanh(1.5*(x-p)))']) {
    const {ctx}=ctxFor(`a ~ Exponential(1.0)
y ~ iid(normalize(weighted((x,p)->${w},Normal(0.0,1.0),a)),3)
L=likelihoodof(kernelof(y,a=a),[0.3,0.7,1.2])
post=bayesupdate(L,lawof(record(a=a)))`,2);
    const {likOf}=await buildLogPi(ctx,ctx.derivations.post);
    for (const a of [234.5,240,600,1e17]) assert.ok(Math.abs(likOf({a})-want)<1e-10,w);
  }
});

test('probit and softplus likelihoods remain finite for remote proposals', async () => {
  // For a standard Normal, E[Φ(2(X-a))] = Φ(-2a/√5). For a unit
  // exponential, E[softplus(X-a)] = softplus(-a)+exp(-a)*softplus(a).
  for (const [base,weight,a,want] of [
    ['Normal(0.0,1.0)','invprobit(2.0*(x-p))',20,-1754.1010726567172],
    ['Exponential(1.0)','softplus(x-p)',2000,-3*Math.log(2001)],
    ['Normal(0.0,1.0)','invlogit(3.0*(x-p))^2',1e17,-44.56681559961402],
  ] as const) {
    const {ctx}=ctxFor(`a ~ Exponential(1.0)
y ~ iid(normalize(weighted((x,p)->${weight},${base},a)),3)
L=likelihoodof(kernelof(y,a=a),[0.3,0.7,1.2])
post=bayesupdate(L,lawof(record(a=a)))`,2);
    const {likOf}=await buildLogPi(ctx,ctx.derivations.post);
    assert.ok(Math.abs(likOf({a})-want)<1e-10,weight);
  }
});

test('a logistic window retains both tails when its edges round to one', async () => {
  for (const w of ['invlogit(8.0*(x-p.a))-invlogit(8.0*(x-p.b))',
    '0.9*(invlogit(8.0*(x-p.a))-invlogit(8.0*(x-p.b)))',
    '(invlogit(8.0*(x-p.a))-invlogit(8.0*(x-p.b)))/1.1',
    '0.9*invlogit(8.0*(x-p.a))-invlogit(8.0*(x-p.b))*0.9',
    'invlogit(8.0*(x-p.a))/2.0-invlogit(8.0*(x-p.b))/2.0',
    'invlogit(8.0*(x-p.a))*2.0/4.0-0.5*invlogit(8.0*(x-p.b))',
    '0.5*invlogit(8.0*(x-p.a))+(-0.5*invlogit(8.0*(x-p.b)))',
    '(invlogit(8.0*(x-p.a))-invlogit(8.0*(x-p.b)))/(1.0+1.0)',
    '(invlogit(8.0*(x-p.a))-invlogit(8.0*(x-p.b)))*(1.0/2.0)',
    'exp(p.a)*invlogit(8.0*(x-p.a))-invlogit(8.0*(x-p.b))*exp(p.a)',
    '(invlogit(8.0*(x-p.a))-invlogit(8.0*(x-p.b)))/(1.0+p.a^2)',
    '0.9/(1.0+exp(-8.0*(x-p.a)))-0.9/(1.0+exp(-8.0*(x-p.b)))',
    '(tanh(4.0*(x-p.a))-tanh(4.0*(x-p.b)))/2.0',
    '0.45*(tanh(4.0*(x-p.a))-tanh(4.0*(x-p.b)))']) {
  const { ctx } = ctxFor(`a ~ Normal(0.0,1.0)
b ~ Normal(0.0,1.0)
y ~ normalize(weighted((x,p)->${w},
    Normal(0.0,1.0),record(a=a,b=b)))
L = likelihoodof(kernelof(y,a=a,b=b),0.7)
post = bayesupdate(L,lawof(record(a=a,b=b)))`, 2);
  const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
  // Integrate the product of the rising and falling sigmoids. The
  // constant factor 1 - exp(8*(a-b)) cancels on normalization.
  assert.ok(Math.abs(likOf({a:-5,b:-4.9}) + 31.724402134574717) < 1e-11);
  assert.throws(() => likOf({a:-4.9,b:-5}), /non-negative/);
  }
});

test('a positive floor preserves the stable point weight and integral', async () => {
  const t = '((x-p.m)/p.w)';
  // Integrate over z = (x-125)/10. Split at z = -2.5 and integrate
  // the logistic or softplus correction to the step or positive part.
  for (const [w,want] of [
    [`log(1.0+exp(${t}))`,-10.1711406213637],
    [`log1p(exp(${t}))`,-10.1711406213637],
    [`0.9*exp(${t})/(1.0+exp(${t}))`,-10.07686941554899],
    [`exp(${t})*0.9/(exp(${t})+1.0)`,-10.07686941554899],
  ] as const) {
    const {ctx}=ctxFor(`m ~ Uniform(interval(100.0,150.0))
w ~ Uniform(interval(0.01,1.0))
y ~ iid(normalize(weighted((x,p)->0.05+${w},Normal(125.0,10.0),record(m=m,w=w))),3)
L=likelihoodof(kernelof(y,m=m,w=w),[118.0,126.0,131.0])
post=bayesupdate(L,lawof(record(m=m,w=w)))`,2);
    const {likOf}=await buildLogPi(ctx,ctx.derivations.post);
    assert.ok(Math.abs(likOf({m:100,w:0.02})-want)<1e-10,w);
  }
});

test('small tail probabilities retain their log likelihood under sums and differences', async () => {
  // For a Normal base integrate Φ(2(X-a)) as Φ(-2a/√5). For a unit
  // exponential, integration by parts gives Φ(-2a)+exp(1/8-a)Φ(2a-1/2).
  const interval='0.9*(invprobit(2.0*(x-p))-invprobit(2.0*(x-p-0.5)))';
  const complement='0.9-0.9*invprobit((x-p)/0.5)';
  const normal='Normal(0.0,1.0)', exp='Exponential(1.0)';
  for (const [w,base,a,want] of [
    [interval,normal,-5,-146.89278662310755],
    [interval,exp,-3,-21.569130594199112],
    [`exp(p)*(${interval})`,normal,-5,-146.89278662310755],
    [complement,normal,-5,-174.51332395687083],
    [complement,exp,-3,-25.426331514050535],
    // At this shift the slower rising term gives a Normal(2,1) tilt.
    ['invlogit(3.0*(x-p))+invlogit(2.0*(x-p))',normal,400,-5.36681559961402],
    // Integrate the positive part using the first truncated moment,
    // then integrate log1p(exp(-abs(x-p))) around the cut.
    ['softplus(x-p)','LogNormal(0.0,0.5)',2000,-5655.376499677795],
    ['log1p(exp(x-p))','Gamma(0.7,1.0)',10000,-19.998451731515555],
  ] as const) {
    const {ctx}=ctxFor(`a ~ Normal(0.0,1.0)
y ~ iid(normalize(weighted((x,p)->${w},${base},a)),3)
L=likelihoodof(kernelof(y,a=a),[0.3,0.7,1.2])
post=bayesupdate(L,lawof(record(a=a)))`,2);
    const {likOf}=await buildLogPi(ctx,ctx.derivations.post);
    const score=likOf({a});
    assert.ok(Math.abs(score-want)<1e-9, `${w} on ${base}: ${score}`);
  }
});

test('the probit likelihood retains the distance to either endpoint of a bounded law', async () => {
  // Reflect X to 1-X. For Beta(2,3) integrate 12 x (1-x)² Φ(2(x-a))
  // after substituting u = 4(a-1)(1-x) and removing exp(-2(a-1)²).
  for (const [base,x,data] of [
    ['Beta(2.0,3.0)','x','0.3,0.7,0.9'],
    ['Beta(3.0,2.0)','1.0-x','0.7,0.3,0.1'],
  ]) {
    const {ctx}=ctxFor(`a ~ Exponential(1.0)
y ~ iid(normalize(weighted((x,p)->invprobit(2.0*(${x}-p)),${base},a)),3)
L=likelihoodof(kernelof(y,a=a),[${data}])
post=bayesupdate(L,lawof(record(a=a)))`,2);
    const {likOf}=await buildLogPi(ctx,ctx.derivations.post);
    assert.ok(Math.abs(likOf({a:2000})+8727.371067965978)<1e-10);
    assert.ok(Math.abs(likOf({a:1e17})/1e17+4.4)<1e-14);
  }
});

test('a positive probit outside log range is distinct from a zero weight', async () => {
  const {ctx} = ctxFor(`z = logdensityof(weighted(x->x^2,Normal(0.0,1.0)),0.0)
s = logdensityof(weighted(x->invprobit(x),Normal(0.0,1.0e200)),-1.0e200)`,2);
  assert.equal((await ctx.getMeasure('z')).samples[0], -Infinity);
  await assert.rejects(ctx.getMeasure('s'), /log probability.*outside the numerical range/);
});

test('signed and live factors keep a positive exponential weight in log space', async () => {
  const { ctx } = ctxFor(`k ~ Gamma(2.0,1.0)
y ~ normalize(weighted((x,p)->p*exp(-x),Exponential(1.0),k))
L = likelihoodof(kernelof(y,k=k),800.0)
post = bayesupdate(L,lawof(record(k=k)))
lp = logdensityof(post,record(k=1.5))
tail = logdensityof(normalize(weighted(x->x^2*exp(-x),Exponential(1.0))),800.0)
s = logdensityof(normalize(weighted(fn(-2.0*(-1.0*exp(-0.5*((_-0.3)/0.01)^2))),Normal(0.0,1.0))),1.0)`, 2);
  const v = 0.01**2/(1+0.01**2), mu = 0.3/(1+0.01**2);
  assert.ok(Math.abs((await ctx.getMeasure('lp')).samples[0] - (Math.log(3)-1.5-1600)) < 1e-12);
  // The tilted law is Gamma(3,2).
  assert.ok(Math.abs((await ctx.getMeasure('tail')).samples[0] - (Math.log(4*800**2)-1600)) < 1e-12);
  assert.ok(Math.abs((await ctx.getMeasure('s')).samples[0] + 0.5*(Math.log(2*Math.PI*v)+(1-mu)**2/v)) < 1e-11);
});

test('the log odds include live factors on either side of the quotient', async () => {
  // For odds a exp((x-120)/w) integrate a logistic centred at
  // 120-w log(a). Split the Normal integral there at 48 decimal digits.
  const t = '((x-120.0)/p.w)';
  for (const [weight, a, w, expected] of [
    [`p.a*exp(${t})/(1.0+p.a*exp(${t}))`, 2, 0.02, -108.29669547799664],
    [`p.a/(p.a+exp(-${t}))`, 2, 0.02, -108.29669547799664],
    [`2.0*exp(${t})/(2.0+2.0*exp(${t}))`, 2, 0.02, -108.98772660757757],
    [`1.0/(1.0+p.a*exp(${t}))`, 0.3, 0.008, -2129.162187948456],
  ] as const) {
    const { ctx } = ctxFor(`a ~ Uniform(interval(0.1,5.0))
w ~ Uniform(interval(0.005,1.0))
y ~ iid(normalize(weighted((x,p)->${weight},Normal(125.0,10.0),record(a=a,w=w))),3)
L = likelihoodof(kernelof(y,a=a,w=w),[118.0,126.0,131.0])
post = bayesupdate(L,lawof(record(a=a,w=w)))`, 2);
    const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
    assert.ok(Math.abs(likOf({ a, w }) - expected) < 1e-10, weight);
  }
});

test('a change of sign in a coefficient restores the original quotient', async () => {
  const { ctx } = ctxFor(`a ~ Normal(0.0,1.0)
y ~ normalize(weighted((x,p)->exp(x)/(p+exp(x)),Beta(1.0,1.0),a))
L = likelihoodof(kernelof(y,a=a),0.7)
post = bayesupdate(L,lawof(record(a=a)))`, 2);
  const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
  for (const a of [1, -0.25, 0, 3]) {
    const mass = Math.log((a + Math.E) / (a + 1));
    const expected = 0.7 - Math.log(a + Math.exp(0.7)) - Math.log(mass);
    assert.ok(Math.abs(likOf({ a }) - expected) < 1e-11, String(a));
  }
});

test('a reciprocal square has the same integral and the same pole in every factorization', async () => {
  for (const weight of [
    '1.0/(1.0+p*x)^2', '(1.0/(1.0+p*x))^2',
    '1.0/((1.0+p*x)*(1.0+p*x))', '1.0/(1.0+2.0*p*x+p^2*x^2)',
  ]) {
    const likelihood = async (base: string) => {
      const { ctx } = ctxFor(`a ~ Normal(0.0,1.0)
y ~ normalize(weighted((x,p)->${weight},${base},a))
L = likelihoodof(kernelof(y,a=a),0.5)
post = bayesupdate(L,lawof(record(a=a)))`, 2);
      return (await buildLogPi(ctx, ctx.derivations.post)).likOf;
    };
    // Integration by parts gives Z = 1 - e E1(1) on the positive half-line.
    const positive = await likelihood('Exponential(1.0)');
    const expected = -0.5 - 2 * Math.log(1.5) - Math.log(0.4036526376768059);
    assert.ok(Math.abs(positive({ a: 1 }) - expected) < 1e-10, weight);
    const real = await likelihood('Normal(0.0,1.0)');
    assert.throws(() => real({ a: 0.1 }), /quadrature|infinite mass|diverge/i);
    assert.ok(Math.abs(real({ a: 0 }) + 0.125 + Math.log(2*Math.PI)/2) < 1e-12, weight);
  }
});

test('a symmetric CDF has mean one half over an interval centered on its edge', async () => {
  for (const base of ['Uniform(interval(-2.0,3.0))', 'Lebesgue(interval(-2.0,3.0))']) {
    const { ctx } = ctxFor(`a ~ Normal(0.0,1.0)
y ~ normalize(weighted((x,p)->invlogit(8.0*(x-p)),${base},a))
L = likelihoodof(kernelof(y,a=a),0.5)
post = bayesupdate(L,lawof(record(a=a)))`, 2);
    const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
    assert.ok(Math.abs(likOf({ a: 0.5 }) + Math.log(5)) < 1e-12);
  }
});

test('a scaled contrast preserves its sign and log mass in either orientation', async () => {
  // Integrate the two CDF terms separately. For Phi(2*(x-p)) under
  // Normal(0,1) the mean is Phi(-2*p/sqrt(5)). For a logistic window
  // over Exponential(1) use the positive product of the opposite tails.
  const window = '(invlogit(8.0*(x-p))-invlogit(8.0*(x-p-0.1)))';
  const interval = '(invprobit(2.0*(x-p))-invprobit(2.0*(x-p-0.5)))';
  for (const [weight, base, a, expected] of [
    // Exponential tilting shifts the mean to -0.5. The second moment
    // follows by differentiating the tilted interval mass twice at zero.
    ['exp(-0.5*x)*'+interval, 'Normal(0.0,1.0)', 20, -1731.2017118336998],
    ['x^2*'+interval, 'Normal(0.0,1.0)', 20, -1773.5132866606284],
    // Independent integrals of positive products, split at each edge.
    [window+'*'+window, 'Normal(0.0,1.0)', 0.5, -7.205608369774892],
    [window+'^2', 'Normal(0.0,1.0)', 0.5, -7.205608369774892],
    ['(invlogit(8.0*(x-p-0.1))-invlogit(8.0*(x-p)))*(invlogit(8.0*(x-0.4))-invlogit(8.0*(x-0.2)))',
      'Exponential(1.0)', 12, -2.551556339518816],
    ['exp(p)*tanh(4.0*(x-p))-exp(p)*tanh(4.0*(x-p-0.1))',
      'Exponential(1.0)', -5, -13.208326267991342],
    ['(p-200.0)*(invlogit(3.0*(x-p))-1.0)', 'Laplace(0.0,1.0)', 3, -4.193615651571085],
    // E[Phi(3*(X-p))] = Phi(-3p) + exp(1/18-p)*Phi(3p-1/3).
    ['invprobit(3.0*(x-p))-0.5*invprobit(3.0*(x-p+1.0))', 'Exponential(1.0)', 0, -1.9549483740731022],
    // Independent integration against the Gamma(5/2,1/2) density.
    ['invlogit(x-p)*exp(-0.5*x)', 'ChiSquared(5.0)', 10000, -68.39617006645858],
    // Independent integration of the tilted t density times the Gaussian interval.
    ['exp(-0.5*x)*(invprobit(2.0*(x-p))-invprobit(2.0*(x-p-0.5)))',
      'StudentT(4.0)', -4, -112.17372085542176],
    ['exp(p)-exp(p)*invprobit(2.0*(x-p))', 'Normal(0.0,1.0)', -5, -174.51332395687083],
    // At -150 the Laplace left tail gives Z/|p-200| to working precision:
    // exp(p) times the integral of exp(t)/(1+exp(3t)) divided by two.
    ['(p-200.0)*(invlogit(3.0*(x-p))-1.0)', 'Laplace(0.0,1.0)', -150,
      -900 - 4*2.2 - 3*Math.log(Math.PI/(3*Math.sin(Math.PI/3)))],
    ['1.0/(2.0+2.0*exp(-8.0*(x-p)))-1.0/(2.0+2.0*exp(-8.0*(x-p-0.1)))',
      'Exponential(1.0)', -5, -13.2083262679626],
    ['-0.9*(invlogit(8.0*(x-p-0.1))-invlogit(8.0*(x-p)))',
      'Exponential(1.0)', -5, -13.2083262679626],
  ] as const) {
    const { ctx } = ctxFor(`a ~ Normal(0.0,1.0)
y ~ iid(normalize(weighted((x,p)->${weight},${base},a)),3)
L = likelihoodof(kernelof(y,a=a),[0.3,0.7,1.2])
post = bayesupdate(L,lawof(record(a=a)))`, 2);
    const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
    assert.ok(Math.abs(likOf({ a }) - expected) < 1e-9, weight);
  }
});

test('positive integer powers preserve window orientation and gate multiplicity', async () => {
  const score = async (weight: string) => {
    const { ctx } = ctxFor(`a ~ Normal(0.0,1.0)
y ~ iid(normalize(weighted((x,p)->${weight},Normal(0.0,1.0),a)),3)
L = likelihoodof(kernelof(y,a=a),[0.3,0.7,1.2])
post = bayesupdate(L,lawof(record(a=a)))`, 2);
    return (await buildLogPi(ctx, ctx.derivations.post)).likOf;
  };
  const hi = 'invprobit(2.0*(x-p))', lo = 'invprobit(2.0*(x-p-1.0))';
  const w = `(${hi}-${lo})`;
  // High-precision integration of the cubed CDF difference against φ.
  for (const weight of [w+'^3', [w,w,w].join('*')]) {
    const likOf = await score(weight);
    assert.ok(Math.abs(likOf({a:0}) + 2.500865432088) < 1e-9);
    assert.ok(Math.abs(likOf({a:2}) + 37.342444797206) < 1e-9);
  }
  const reversed = await score(`(${lo}-${hi})^3`);
  assert.throws(() => reversed({a:0}), /non-negative weight/);
  // At p=240 the logistic power tilts the Normal to mean 3k to working precision.
  for (const k of [3,5]) {
    const likOf = await score('invlogit(3.0*(x-p))^'+k);
    const expected = [0.3,0.7,1.2].reduce((s,x) => s-0.5*((x-3*k)**2+Math.log(2*Math.PI)),0);
    assert.ok(Math.abs(likOf({a:240})-expected) < 1e-9);
  }
});

test('draws check a live weight on its support before evaluating it in log space', async () => {
  const difference = 'exp(-p*x)-exp(-(p+3.0)*x)';
  const product = 'exp(-p*x)*(1.0-exp(-3.0*x))';
  for (const [body, base, mass] of [
    [difference, 'Exponential(1.0)', (p: number) => 3/((p+1)*(p+4))],
    [product, 'Uniform(unitinterval)', (p: number) => -Math.expm1(-p)/p + Math.expm1(-p-3)/(p+3)],
    ['exp(-0.1*x^2)-exp(-(0.1+p)*x^2)', 'Normal(0,1)',
      (p: number) => 1/Math.sqrt(1.2) - 1/Math.sqrt(1.2+2*p)],
  ] as const) {
    const { ctx } = ctxFor(`a ~ Uniform(interval(0.1,2.0))
y ~ normalize(weighted((x,p)->${body}, ${base}, a))`, 128);
    const y = await ctx.getMeasure('y');
    const a = await ctx.getMeasure('a');
    // The conditional density ratio is w(x,p)/Z(p) at each proposal.
    const ratios = Array.from(y.samples as Float64Array, (x, i) => {
      const p = a.samples[i];
      const w = base === 'Normal(0,1)' ? Math.exp(-0.1*x*x) * -Math.expm1(-p*x*x)
        : Math.exp(-p*x) * -Math.expm1(-3*x);
      return w/mass(p);
    });
    const total = ratios.reduce((s, v) => s+v, 0);
    assert.equal(ratios.length, 128);
    ratios.forEach((v, i) => assert.ok(Math.abs(y.logWeights[i] - Math.log(v/total)) < 1e-11, body));
  }
  // The draw need not hit the negative part to prove the weight invalid.
  const { ctx } = ctxFor(`a ~ Uniform(interval(0.1,2.0))
y ~ normalize(weighted((x,p)->exp(-p*x)-exp(-(p+3.0)*x+0.000001), Exponential(1.0), a))`, 2);
  await assert.rejects(ctx.getMeasure('y'), /requires a non-negative weight/);
});

test('integer powers use the sign and log magnitude of each window', async () => {
  const score = async (weight: string) => {
    const { ctx } = ctxFor(`a ~ Normal(0.0,1.0)
y ~ iid(normalize(weighted((x,p)->${weight},Normal(0.0,1.0),a)),3)
L = likelihoodof(kernelof(y,a=a),[0.3,0.7,1.2])
post = bayesupdate(L,lawof(record(a=a)))`, 16);
    const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
    return { ctx, likOf };
  };
  // Integrate φ(x) |F(s(x-p-1))-F(s(x-p))|^k by independent quadrature.
  for (const [gate, slope, square, fourth, sixth] of [
    ['invprobit', 2, [-2.2221432211270655, -23.143298945153497], -2.9249579697830863, -3.9948761210084283],
    ['invlogit', 3, [-2.216394236866284, -13.765733048266153], -2.798693065120551, -3.7611265955949804],
  ] as const) {
    const left = `${gate}(${slope}.0*(x-p-1.0))`, right = `${gate}(${slope}.0*(x-p))`;
    const r = `(${left}-${right})`;
    for (const w of [`${r}^2`, `${r}*${r}`, `(-(${right}-${left}))^2`]) {
      const { ctx, likOf } = await score(w);
      for (const [i, expected] of square.entries()) assert.ok(Math.abs(likOf({a:2*i})-expected) < 1e-10, w);
      const post = await ctx.getMeasure('post');
      for (const [i, logW] of post.logWeights.entries()) {
        const ll = likOf({ a:post.fields.a.samples[i] });
        assert.ok(Math.abs(logW+Math.log(post.logWeights.length)-ll) < 1e-10, w);
      }
    }
    for (const [k, expected] of [[4, fourth], [6, sixth]]) {
      const { likOf } = await score(`${r}^${k}`);
      assert.ok(Math.abs(likOf({a:0})-expected) < 1e-10);
    }
    for (const k of [1,3,5]) {
      const { likOf } = await score(`${r}^${k}`);
      assert.throws(() => likOf({a:0}), /requires a non-negative weight/);
      const { ctx } = ctxFor(`z = totalmass(weighted(x -> (${gate}(x-1.0)-${gate}(x))^${k},Normal(0,1)))`, 2);
      await assert.rejects(async () => ctx.getMeasure('z'), /requires a non-negative weight/);
    }
    const constant = await score(`${left}^0`);
    const original = [0.3,0.7,1.2].reduce((s,x) => s-0.5*(x*x+Math.log(2*Math.PI)),0);
    assert.ok(Math.abs(constant.likOf({a:240})-original) < 1e-12);
  }
  // These edges cross, so no single ordering works for every x.
  const varying = await score('(invlogit(x)-invlogit(2.0*(x-p)))^2');
  assert.ok(Math.abs(varying.likOf({a:0})+3.762046517816774) < 1e-10);
  const tail = await score('(0.5+atan(3.0*(x-p))/pi)^3');
  assert.ok(Math.abs(tail.likOf({a:240})+3.739575402237918) < 1e-10);
  // log(1-exp(-exp(-x))) = -x to working precision at x=800.
  const { ctx } = ctxFor(`W = weighted(x -> (1.0-exp(-exp(-x)))^2, Exponential(1.0))
l = logdensityof(W, 800.0)`, 2);
  const result = await ctx.getMeasure('l');
  assert.equal(result.value?.data[0] ?? result.samples[0], -2400);
});

test('a nested exponential gap keeps its log magnitude in either order', async () => {
  const left = 'exp(-exp(-x))';
  for (const [right, gap] of [['1.0', 1], ['exp(-exp(1.0-x))', Math.expm1(1)]] as const) {
    for (const [u,v] of [[left,right],[right,left]]) {
      for (const [x,k] of [[740,2],[800,4]]) {
        const { ctx } = ctxFor(`W = weighted(x -> (${u}-${v})^${k}, Exponential(1.0))
l = logdensityof(W, ${x}.0)`, 2);
        const result = await ctx.getMeasure('l');
        // The first term of the gap is ±gap*exp(-x). All higher
        // terms are smaller by at least another factor of exp(-x).
        const expected = -x + k * (Math.log(gap)-x);
        assert.ok(Math.abs((result.value?.data[0] ?? result.samples[0])-expected) < 1e-11);
      }
    }
  }
});

test('a remote cut retains the log mass below the normal floating-point range', async () => {
  const data = [0.3,0.7,1.2];
  const likelihood = async (weight: string, rate: number) => {
    const { ctx } = ctxFor(`a ~ Normal(0.0,1.0)
y ~ iid(normalize(weighted((x,p)->${weight},Exponential(${rate}.0),a)),3)
L = likelihoodof(kernelof(y,a=a),[0.3,0.7,1.2])
post = bayesupdate(L,lawof(record(a=a)))`, 2);
    return (await buildLogPi(ctx, ctx.derivations.post)).likOf;
  };
  for (const rate of [1,3]) {
    for (const q of [0.5,1.5,2.5]) {
      const score = await likelihood(`invlogit(${rate}.0*(x-p))^${q}`, rate);
      for (const t of [710,716,722,726,728,734,735,740,741,743,744,744.5,746,747,752,758,764,900]) {
        // u=exp(-rate*x) is uniform. Integrate (1+exp(t)*u)^(-q)
        // from 0 to 1. Here log(1+exp(t)) rounds to t.
        const z = -t + Math.log(Math.abs(Math.expm1((1-q)*t)/(1-q)));
        const expected = data.reduce((s,x) => s+Math.log(rate)-rate*x-q*(t-rate*x)-z,0);
        assert.ok(Math.abs(score({a:t/rate})-expected) < 1e-10);
      }
    }
  }
  // Integrate exp(-3u) Phi(2u)^2.5 in u=x-p with scipy quad and log_ndtr.
  const probit = await likelihood('invprobit(2.0*(x-p))^2.5',3);
  assert.ok(Math.abs(probit({a:247})+907543.47329767) < 1e-8);
  const { ctx } = ctxFor(`W = weighted(x -> invlogit(3.0*(x-247.0))^1.5,Exponential(3.0))
l = logdensityof(normalize(W),0.3)`, 2);
  const result = await ctx.getMeasure('l');
  const expected = Math.log(3)-0.9-1.5*(741-0.9)+741-Math.LN2;
  assert.ok(Math.abs((result.value?.data[0] ?? result.samples[0])-expected) < 1e-10);
});

test('a remote cut with a maximum at its boundary preserves the interior integral', async () => {
  const { ctx } = ctxFor(`a ~ Normal(0.0,20.0)
y ~ iid(normalize(weighted((x,p)->invlogit(3.0*(x-p))^0.5,Gamma(3.0,2.0),a)),3)
L = likelihoodof(kernelof(y,a=a),[0.3,0.7,1.2])
post = bayesupdate(L,lawof(record(a=a)))`, 2);
  const { likOf, priorLikBatch } = await buildLogPi(ctx,ctx.derivations.post);
  // The left tail tilts the rate by -1.5. The error is bounded by the
  // Gamma(3,0.5) tail above a/2 plus exp(-1.5*a), below 1e-120 here.
  const expected = 3*(3*Math.log(0.5)-Math.LN2) + 2*Math.log(0.3*0.7*1.2) - 1.1;
  const points = [1228.67,1228.68,1228.69].map(a => ({a}));
  const { lik } = priorLikBatch(points);
  for (const [i,point] of points.entries()) {
    assert.ok(Math.abs(likOf(point)-expected) < 1e-10);
    assert.ok(Math.abs(lik[i]-expected) < 1e-10);
  }
});

test('a remote peak one float from a cut keeps ordered integration points', async () => {
  // Integrate (1+u/p)^(k-1) exp(-rate*u) G(u)^1.5 in u=x-p with
  // scipy quad and log_ndtr. The constant Gamma factors cancel.
  for (const [k, rate, p, last, logistic, probit] of [
    [5, 3, 279.55, 0.9, -1328.1511278948676, -697745.4757861308],
    [5, 3, 296.3, 1.2, -1402.6247996572474, -783682.4219121084],
    [5, 3, 616.16, 1.2, -2850.7900212183754, -3403328.7175942077],
    [4, 2.5, 300.92, 1.2, -1854.9517649173224, -808844.3283058107],
    [4, 2.5, 695.59, 1.2, -4230.515380628089, -4340319.391054645],
  ]) {
    for (const [gate, expected] of [['invlogit(3.0*(x-p))', logistic], ['invprobit(2.0*(x-p))', probit]] as const) {
      const { ctx } = ctxFor(`a ~ Normal(0.0,20.0)
y ~ iid(normalize(weighted((x,p)->${gate}^1.5,Gamma(${k}.0,${rate}),a)),3)
L = likelihoodof(kernelof(y,a=a),[0.3,0.7,${last}])
post = bayesupdate(L,lawof(record(a=a)))`, 2);
      const { likOf, priorLikBatch } = await buildLogPi(ctx, ctx.derivations.post);
      const points = [{a: p-1}, {a: p}, {a: p+1}];
      const { lik } = priorLikBatch(points);
      assert.ok(Math.abs(lik[1]-expected) <= 1e-12*Math.abs(expected));
      for (const [i, point] of points.entries()) assert.equal(lik[i], likOf(point));
    }
  }
});

test('a reflected gate can lie entirely beyond the edge of a positive support', async () => {
  // Integrate f(x)*Phi(2*(a-x))^1.5 in u=-6*a*x with scaled erfc.
  for (const [base, at20, at900] of [
    ['Weibull(2.0,1.0)', -244.88579582521805, -11837.897061270649],
    ['Exponential(1.0)', -258.03069189306126, -11862.480645050886],
    ['Gamma(3.0,2.0)', -236.20829672036453, -11817.94903143322],
  ] as const) {
    const { ctx } = ctxFor(`a ~ Normal(0.0,20.0)
y ~ iid(normalize(weighted((x,p)->invprobit(-2.0*(x-p))^1.5,${base},a)),3)
L = likelihoodof(kernelof(y,a=a),[0.3,0.7,1.2])
post = bayesupdate(L,lawof(record(a=a)))`, 2);
    const { likOf } = await buildLogPi(ctx,ctx.derivations.post);
    assert.ok(Math.abs(likOf({a:-20})-at20) < 1e-10);
    assert.ok(Math.abs(likOf({a:-900})-at900) < 1e-8);
  }
});

test('fractional gates retain their normalizer across the Weibull tail', async () => {
  const { ctx } = ctxFor(`a ~ Normal(0.0,20.0)
y ~ normalize(weighted((x,p)->invlogit(3.0*(x-p))^1.5,Weibull(2.0,1.0),a))
L = likelihoodof(kernelof(y,a=a),0.7)
post = bayesupdate(L,lawof(record(a=a)))`, 2);
  const { likOf, priorLikBatch } = await buildLogPi(ctx,ctx.derivations.post);
  // At these cuts the relative error of replacing the gate by exp(4.5*(x-a))
  // is bounded in the integral by 1.5*exp(-3*a)*M(7.5)/M(4.5) < 8e-32.
  // M(t) = 1 + t*sqrt(pi)*exp(t²/4)*(1+erf(t/2))/2 for Weibull(2,1).
  const expected = -4.142532333852493;
  const points = [27.2, 27.3, 28, 40].map(a => ({a}));
  const { lik } = priorLikBatch(points);
  for (const [i, point] of points.entries()) {
    assert.ok(Math.abs(likOf(point) - expected) < 1e-11);
    assert.ok(Math.abs(lik[i] - expected) < 1e-11);
  }
});

test('a remote probit cut can put the weighted mode far from the base quartiles', async () => {
  // Integrate f(x)*Phi(2*(x-a))^q with SciPy quad on each side of
  // the mode, after subtracting the peak log density.
  for (const [base, q, a, expected] of [
    ['Weibull(1.5,1.0)', 0.5, 83, -18184.486343927863],
    ['Weibull(2.0,1.0)', 0.5, 40, -2240.0957424987078],
    ['Weibull(2.0,1.0)', 1.5, 1289.56, -11208027.46966545],
    ['Weibull(2.0,1.0)', 2.5, 899.24, -10088169.75751676],
    ['Weibull(2.0,1.0)', 1.5, 3000, -60710438.48926015],
    ['Rayleigh(1.0)', 2.5, 2000, -54501506.6919761],
    ['Normal(0.0,1.0)', 2.5, 240, -780202.7752826784],
    ['Normal(0.0,1.0)', 1.5, -1600, -3.7668155996140182],
  ] as const) {
    const { ctx } = ctxFor(`a ~ Normal(0.0,20.0)
y ~ iid(normalize(weighted((x,p)->invprobit(2.0*(x-p))^${q},${base},a)),3)
L = likelihoodof(kernelof(y,a=a),[0.3,0.7,1.2])
post = bayesupdate(L,lawof(record(a=a)))`, 2);
    const { likOf } = await buildLogPi(ctx,ctx.derivations.post);
    assert.ok(Math.abs(likOf({a}) / expected - 1) < 1e-12, base);
  }
});

test('close cuts retain both sides of a crossing', async () => {
  // Integrate the squared CDF difference times exp(-x^2/2) with scipy
  // quad. At 1e-16 the CDF can round two quartiles to the same value.
  for (const [gate,near,shifted] of [
    ['invlogit',-3.7620465178167755,-3.762046714259786],
    ['invprobit',-3.306766298637589,-3.3067664677758386],
  ] as const) {
    const { ctx } = ctxFor(`a ~ Normal(0.0,1.0)
y ~ iid(normalize(weighted((x,p)->(${gate}(x)-${gate}(2.0*(x-p)))^2,Normal(0,1),a)),3)
L = likelihoodof(kernelof(y,a=a),[0.3,0.7,1.2])
post = bayesupdate(L,lawof(record(a=a)))`, 2);
    const { likOf } = await buildLogPi(ctx,ctx.derivations.post);
    for (const a of [-1e-16,1e-18,1e-16]) assert.ok(Math.abs(likOf({a})-near) < 1e-11);
    assert.ok(Math.abs(likOf({a:1e-8})-shifted) < 1e-11);
  }
});

test('the non-negative contrast bound depends on the distance between the edges', async () => {
  const { ctx } = ctxFor(`a ~ Normal(0.0,1.0)
y ~ normalize(weighted((x,p)->invlogit(3.0*(x-p))-0.5*invlogit(3.0*(x-1.9)),Normal(0.0,1.0),a))
L = likelihoodof(kernelof(y,a=a),0.7)
post = bayesupdate(L,lawof(record(a=a)))`, 2);
  const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
  // Integrate each sigmoid against the Gaussian. Far to the left their
  // ratio tends to exp(3*(1.9-a)), which must be at least one half.
  assert.ok(Math.abs(likOf({ a: 2 }) + 2.14917741095843) < 1e-10);
  assert.throws(() => likOf({ a: 2.2 }), /non-negative/);
});

test('a sigmoid can offset a growing exponential on either tail', async () => {
  // The weight exp(-x)/(1+exp(-2x)) is 1/(2 cosh x).
  // Its Laplace(0,1) integral is log(2)/2 by symmetry.
  for (const sign of [-1, 1]) {
    const { ctx } = ctxFor(`a ~ Normal(0.0,1.0)
y ~ normalize(weighted((x,p)->exp(-p*x)/(1.0+exp(-2.0*p*x)),Laplace(0.0,1.0),a))
L = likelihoodof(kernelof(y,a=a),0.5)
post = bayesupdate(L,lawof(record(a=a)))`, 2);
    const { likOf } = await buildLogPi(ctx, ctx.derivations.post);
    const expected = -0.5 - Math.log(2 * Math.cosh(0.5) * Math.LN2);
    assert.ok(Math.abs(likOf({ a: sign }) - expected) < 1e-11);
  }
});

test('a gate within three floats of a truncation retains the intervening mass', async () => {
  // Integrate in u = |x| - a at 40 digits. The base density ratios
  // are (1+u/a)^4 exp(-3u) and exp(-au-u²/2), respectively.
  for (const k of [1, 2, 3]) {
    const p = 279.55 + k * 2**-44, q = 400.0000000000001 + k * 2**-44;
    for (const [measure, x, expected] of [
      [`truncate(weighted(x -> invlogit(3.0*(x-${p}))^1.5,Gamma(5.0,3.0)),interval(279.55,inf))`,
        279.56, 0.58002932961916],
      // At k = 1 multiplication by the rate rounds both endpoints together.
      [`truncate(weighted(x -> invlogit(3.0*(x-${q}))^1.5,Gamma(5.0,3.0)),interval(400.0000000000001,inf))`,
        400.0100000000001, 0.58183541725270],
      [`weighted(x -> invprobit(3.0*(-${p}-x))^1.5,truncate(Normal(0.0,1.0),interval(-inf,-279.55)))`,
        -279.56, 2.86030627590955],
    ] as const) {
      const { ctx } = ctxFor(`l = logdensityof(normalize(${measure}),${x})`, 2);
      const result = await ctx.getMeasure('l');
      assert.ok(Math.abs((result.value?.data[0] ?? result.samples[0]) - expected) < 2e-11);
    }
  }
});

test('both one-float panels contribute across a steep transition', async () => {
  // At the central float the score is 52 log(2) - 1.5 log(2) minus the
  // log integral of exp(-u/2^52) sigmoid(u)^1.5 over [-1,1] at 40 digits.
  const { ctx } = ctxFor(`W = weighted(x -> invlogit(4503599627370496.0*(x-1.0000000000000002))^1.5,Exponential(1.0))
T = truncate(W,interval(1.0,1.0000000000000004))
l = logdensityof(normalize(T),1.0000000000000002)`, 2);
  const result = await ctx.getMeasure('l');
  assert.ok(Math.abs((result.value?.data[0] ?? result.samples[0]) - 35.322251802373904) < 1e-12);
});
