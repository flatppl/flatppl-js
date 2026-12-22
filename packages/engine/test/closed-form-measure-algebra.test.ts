'use strict';

// Closed-form regression tests for the measure-algebra ops that have a
// tractable analytical reference distribution. Existing test files cover
// individual primitives (jointchain density, chain MC marginal density,
// pushfwd-as-LogNormal, etc.); this file adds the *cross-component
// sample-statistics* and *posterior-importance* checks that pin
// the sampling path against the closed-form measure-theoretic answer.
//
// Each test uses a small Normal-only model so the analytical reference
// is unambiguous. Tolerances are 3σ-ish at SAMPLE_COUNT = 8192.
//
// Coverage:
//   - joint(M1, M2) — components independent ⇒ empirical Cov ≈ 0
//   - jointchain(prior, K) — variates (θ, y) with y|θ ~ N(θ, 1):
//       Cov(θ, y) = Var(θ),  Var(y) = Var(θ) + 1
//   - bayesupdate(L, prior) — Normal-Normal conjugate posterior
//       prior θ ~ N(0, 1), likelihood N(y_obs; θ, 1), y_obs = 2
//       ⇒ posterior θ ~ N(1, 0.5).  Importance-weighted moments match.

const { test } = require('node:test');
const assert = require('node:assert/strict');

const { processSource, orchestrator, materialiser } = require('..');
const { createWorkerHandler } = require('../worker.ts');

const SAMPLE_COUNT = 8192;
const ROOT_SEED    = 0xC10D5F;  // distinct from other test files

function makeCtx(source: any) {
  const lifted = processSource(source);
  const built  = orchestrator.buildDerivations(lifted.bindings);
  const worker = createWorkerHandler();
  worker.handle({ type: 'init', seed: ROOT_SEED });
  const cache = new Map();
  const ctx = {
    derivations: built.derivations,
    bindings:    built.bindings,
    fixedValues: built.fixedValues || new Map(),
    getMeasure:  (name: any) => {
      if (cache.has(name)) return cache.get(name);
      const p = materialiser.materialiseMeasure(name, ctx);
      cache.set(name, p);
      return p;
    },
    sendWorker:  (msg: any) => {
      const reply = worker.handle(msg);
      if (reply && reply.type === 'error') return Promise.reject(new Error(reply.message));
      return Promise.resolve(reply);
    },
    sampleCount: SAMPLE_COUNT,
    rootSeed:    ROOT_SEED,
  };
  return ctx;
}

// =====================================================================
// Statistics helpers — operate on Float64Array samples, optional logW
// =====================================================================

function unweightedMean(xs: any) {
  let s = 0;
  for (let i = 0; i < xs.length; i++) s += xs[i];
  return s / xs.length;
}

function unweightedVar(xs: any) {
  const m = unweightedMean(xs);
  let s = 0;
  for (let i = 0; i < xs.length; i++) s += (xs[i] - m) * (xs[i] - m);
  return s / xs.length;
}

function unweightedCov(xs: any, ys: any) {
  const mx = unweightedMean(xs);
  const my = unweightedMean(ys);
  let s = 0;
  for (let i = 0; i < xs.length; i++) s += (xs[i] - mx) * (ys[i] - my);
  return s / xs.length;
}

// Weighted statistics with logWeights normalised by their logSumExp.
function weightedMean(xs: any, logW: any) {
  if (!logW) return unweightedMean(xs);
  let lse = -Infinity;
  for (let i = 0; i < logW.length; i++) {
    if (logW[i] > lse) lse = logW[i];
  }
  let num = 0, den = 0;
  for (let i = 0; i < xs.length; i++) {
    const w = Math.exp(logW[i] - lse);
    num += w * xs[i];
    den += w;
  }
  return num / den;
}

function weightedVar(xs: any, logW: any) {
  if (!logW) return unweightedVar(xs);
  const m = weightedMean(xs, logW);
  let lse = -Infinity;
  for (let i = 0; i < logW.length; i++) {
    if (logW[i] > lse) lse = logW[i];
  }
  let num = 0, den = 0;
  for (let i = 0; i < xs.length; i++) {
    const w = Math.exp(logW[i] - lse);
    num += w * (xs[i] - m) * (xs[i] - m);
    den += w;
  }
  return num / den;
}

// =====================================================================
// joint(M1, M2): independent product ⇒ cross-covariance vanishes
// =====================================================================

test('joint positional: components independent — empirical Cov(M1, M2) ≈ 0', async () => {
  // Closed form: M1 ⊗ M2 has Cov(X, Y) = 0 by construction. With
  // SAMPLE_COUNT = 8192, the SE of the sample covariance under iid
  // unit-variance Gaussians is roughly 1/√N ≈ 0.011 — 3σ ≈ 0.035.
  const ctx = makeCtx(`
M1 = Normal(mu = 0.0, sigma = 1.0)
M2 = Normal(mu = 0.0, sigma = 1.0)
J  = joint(M1, M2)
`);
  const J = await ctx.getMeasure('J');
  assert.ok(J.elems && J.elems.length === 2, 'tuple measure with two elems');
  const xs = J.elems[0].samples;
  const ys = J.elems[1].samples;
  // Marginals: each ~ N(0, 1).
  assert.ok(Math.abs(unweightedMean(xs)) < 0.05,
    'M1 marginal mean ≈ 0, got ' + unweightedMean(xs));
  assert.ok(Math.abs(unweightedMean(ys)) < 0.05,
    'M2 marginal mean ≈ 0, got ' + unweightedMean(ys));
  assert.ok(Math.abs(unweightedVar(xs) - 1) < 0.10,
    'M1 marginal var ≈ 1, got ' + unweightedVar(xs));
  assert.ok(Math.abs(unweightedVar(ys) - 1) < 0.10,
    'M2 marginal var ≈ 1, got ' + unweightedVar(ys));
  // Independence: cross-covariance vanishes.
  const cov = unweightedCov(xs, ys);
  assert.ok(Math.abs(cov) < 0.05,
    'joint should produce independent components ⇒ Cov ≈ 0, got ' + cov);
});

// =====================================================================
// jointchain(prior, K): variates (θ, y) with y = θ + ε, ε ~ N(0, 1)
// ⇒ Cov(θ, y) = Var(θ) = 1, Var(y) = 2, Var(θ) = 1
// =====================================================================

test('jointchain 2-arg: Cov(θ, y) = Var(θ), Var(y) = Var(θ) + 1 (closed-form)', async () => {
  // jointchain pattern:  θ ~ N(0,1);  y | θ ~ N(θ, 1).
  // Marginal y is N(0, √2), so Var(y) = 2. By construction
  // y = θ + ε with ε independent of θ, ε ~ N(0,1), giving
  //   Cov(θ, y) = Var(θ) = 1
  //   Corr(θ, y) = 1 / √2 ≈ 0.7071
  const ctx = makeCtx(`
theta = draw(Normal(mu = 0.0, sigma = 1.0))
prior = lawof(record(theta = theta))
K(r) = joint(y = Normal(mu = r.theta, sigma = 1.0))
joint_model = jointchain(prior, K)
`);
  const m = await ctx.getMeasure('joint_model');
  assert.ok(m.fields, 'joint_model materialises as record measure');
  const thetas = m.fields.theta.samples;
  const ys     = m.fields.y.samples;
  // Marginal moments.
  assert.ok(Math.abs(unweightedMean(thetas)) < 0.05,
    'E[θ] ≈ 0, got ' + unweightedMean(thetas));
  assert.ok(Math.abs(unweightedMean(ys))     < 0.06,
    'E[y] ≈ 0, got ' + unweightedMean(ys));
  const varTheta = unweightedVar(thetas);
  const varY     = unweightedVar(ys);
  assert.ok(Math.abs(varTheta - 1) < 0.10,
    'Var(θ) ≈ 1, got ' + varTheta);
  assert.ok(Math.abs(varY - 2) < 0.20,
    'Var(y) = Var(θ) + 1 ≈ 2 (Normal(0, √2) marginal), got ' + varY);
  // Cross-covariance — the core jointchain identity.
  const cov = unweightedCov(thetas, ys);
  assert.ok(Math.abs(cov - 1) < 0.10,
    'Cov(θ, y) = Var(θ) ≈ 1 by jointchain structure, got ' + cov);
});

// =====================================================================
// bayesupdate: Normal-Normal conjugate posterior
// =====================================================================

test('bayesupdate: Normal-Normal conjugate ⇒ posterior N(1, 0.5) at y_obs = 2', async () => {
  // Closed-form conjugate prior:
  //   θ ~ N(μ₀=0, σ₀²=1),  y | θ ~ N(θ, σ²=1),  y_obs = 2
  //   σ²_post = (σ² σ₀²) / (σ² + σ₀²) = 0.5
  //   μ_post  = σ²_post · (μ₀/σ₀² + y_obs/σ²) = 0.5 · 2 = 1.0
  // Importance sampling reweights prior atoms by L(θ_i) = N(y_obs; θ_i, 1):
  // the weighted mean and variance of the prior atoms converge to
  // μ_post and σ²_post.
  //
  // Tolerances are forgiving because importance sampling with prior =
  // proposal can be high-variance when the posterior is concentrated
  // relative to the prior (n_eff < N). With σ_prior = σ_lik = 1 the
  // overlap is decent, but we still budget ~10% absolute error.
  // Use the same lawof(record(...))+functionof(joint(y=...),...) pattern
  // as the bayesian_inference fixtures — that's the shape the bayesupdate
  // classifier recognises today (record-shaped prior + record-shaped obs).
  const ctx = makeCtx(`
mu = draw(Normal(mu = 0.0, sigma = 1.0))
prior = lawof(record(mu = mu))
obs_dist = joint(y = Normal(mu = mu, sigma = 1.0))
K = functionof(obs_dist, mu = mu)
L = likelihoodof(K, record(y = 2.0))
posterior = bayesupdate(L, prior)
`);
  const post = await ctx.getMeasure('posterior');
  assert.ok(post.fields && post.fields.mu, 'posterior should be a record measure with mu field');
  assert.ok(post.logWeights, 'posterior atoms should carry logWeights');

  const mus = post.fields.mu.samples;
  const lw  = post.logWeights;
  // Weighted moments against analytical posterior N(1, 0.5).
  const muHat   = weightedMean(mus, lw);
  const varHat  = weightedVar(mus, lw);
  assert.ok(Math.abs(muHat - 1.0) < 0.10,
    'posterior mean μ_post = 1.0, got ' + muHat);
  assert.ok(Math.abs(varHat - 0.5) < 0.10,
    'posterior variance σ²_post = 0.5, got ' + varHat);

  // n_eff should be a meaningful fraction of N — sanity check that
  // the reweighting wasn't degenerate.
  assert.ok(post.n_eff > SAMPLE_COUNT * 0.3,
    'n_eff > 30% of N (reasonable IS overlap), got ' + post.n_eff);
});

// =====================================================================
// superpose density (engine-concepts §11 — the discrete-selector
// `select` path). superpose is *additive* and *un-normalised*:
//   ν = Σ_k M_k  ⇒  p_ν(x) = Σ_k p_{M_k}(x)
// so logdensityof(superpose(...), x) = logsumexp_k logp_{M_k}(x),
// exactly (no Monte-Carlo, no −logN — the EXACT discrete sibling of
// the kchain MC marginal). Closed-form Normal references.
// =====================================================================

function normalLogpdf(x: any, mu: any, sigma: any) {
  return -Math.log(sigma) - 0.5 * Math.log(2 * Math.PI)
    - (x - mu) * (x - mu) / (2 * sigma * sigma);
}

// =====================================================================
// pushfwd through a functionof with derived / multiple params (audit
// H5 tail). The body is inlined down to the param set BEFORE
// evaluation (inlineBoundaryDerivations) so a derived value binding
// between the boundary and the body transforms the BASE's atoms —
// previously it resolved via getMeasure to the like-named module-graph
// value (computed from the module's decoupled draw): silent-wrong.
// Multi-param functions auto-splat a record base by field name (§04).
// =====================================================================

test('pushfwd(f, M) with a derived-param body transforms M, not the module draw (H5)', async () => {
  // b = 2·x reaches f's boundary x through a derived binding. The
  // module x ~ N(0,1) is DECOUPLED from the base M = N(5, 0.1); the
  // conflated answer is exp(2·x_module) (mean ≈ e² ≈ 7.4), the correct
  // one exp(2·m_i) exactly per atom.
  const ctx = makeCtx(`
x = draw(Normal(mu = 0.0, sigma = 1.0))
b = 2.0 * x
f = functionof(exp(b), x = x)
M = Normal(mu = 5.0, sigma = 0.1)
nu = pushfwd(f, M)
`);
  const [NU, M] = await Promise.all([ctx.getMeasure('nu'), ctx.getMeasure('M')]);
  let maxErr = 0;
  for (let i = 0; i < SAMPLE_COUNT; i++) {
    maxErr = Math.max(maxErr,
      Math.abs(NU.samples[i] - Math.exp(2 * M.samples[i])) / Math.exp(2 * M.samples[i]));
  }
  assert.ok(maxErr < 1e-12,
    `pushfwd must transform the BASE atoms exactly; max rel err ${maxErr}`);
});

test('pushfwd(f, M): multi-param f auto-splats a record base by field name (§04)', async () => {
  const ctx = makeCtx(`
a = elementof(reals)
b = elementof(reals)
f = functionof(a + 2.0 * b, a = a, b = b)
M = joint(a = Normal(1.0, 0.1), b = Normal(10.0, 0.1))
nu = pushfwd(f, M)
`);
  const [NU, M] = await Promise.all([ctx.getMeasure('nu'), ctx.getMeasure('M')]);
  let maxErr = 0;
  for (let i = 0; i < SAMPLE_COUNT; i++) {
    const expect = M.fields.a.samples[i] + 2 * M.fields.b.samples[i];
    maxErr = Math.max(maxErr, Math.abs(NU.samples[i] - expect));
  }
  assert.ok(maxErr < 1e-12,
    `multi-param pushfwd must splat the record base; max err ${maxErr}`);
});

// =====================================================================
// Labelled jointchain components (spec §06 keyword form, as in the keyword form of `joint`): each
// name holds its component's variate as it is, so a record-valued component nests under its name
// and an array stays whole (audit M5). Each later kernel receives the record of the preceding named
// variates by the ordinary calling convention, so a kernel with one input takes that record whole
// (`K(r) = Normal(r.a, 1.0)`). Sampling and density agree on the shape.
// =====================================================================

test('labelled jointchain: single-field components rename to the labels; density consumes the spec shape (M5)', async () => {
  const ctx = makeCtx(`
theta = draw(Normal(mu = 0.0, sigma = 1.0))
prior = lawof(theta)
K(r) = Normal(r.theta, 1.0)
jc = jointchain(theta = prior, o = K)
lp = logdensityof(jc, record(theta = 0.3, o = 0.8))
`);
  // Sampling shape: the labels, not the source names.
  const m = await ctx.getMeasure('jc');
  assert.deepEqual(Object.keys(m.fields).sort(), ['o', 'theta']);
  // Density consumes the SAME spec-labelled shape, closed form:
  // logp = logφ(0.3; 0, 1) + logφ(0.8; 0.3, 1).
  const lp = await ctx.getMeasure('lp');
  const expected = normalLogpdf(0.3, 0, 1) + normalLogpdf(0.8, 0.3, 1);
  assert.ok(Math.abs(lp.samples[0] - expected) < 1e-10,
    `labelled jointchain density: got ${lp.samples[0]}, expected ${expected}`);
});

test('labelled jointchain: a record-valued component nests under its label, and the kernel takes the record (M5)', async () => {
  // Spec §06 keyword form, as in the keyword form of `joint`: "A record-valued component becomes a
  // nested record under its name." K receives the record `record(theta = ...)` and reads that inner record.
  const ctx = makeCtx(`
M = joint(a = Normal(0.0, 1.0), b = Normal(0.0, 2.0))
K(r) = Normal(r.theta.a + r.theta.b, 1.0)
jc = jointchain(theta = M, o = K)
lp = logdensityof(jc, record(theta = record(a = 0.1, b = 0.2), o = 0.5))
`);
  const m = await ctx.getMeasure('jc');
  assert.deepEqual(Object.keys(m.fields).sort(), ['o', 'theta']);
  assert.deepEqual(Object.keys(m.fields.theta.fields).sort(), ['a', 'b']);
  // logp = logφ(0.1; 0, 1) + logφ(0.2; 0, 2) + logφ(0.5; 0.1 + 0.2, 1).
  const lp = await ctx.getMeasure('lp');
  const expected = normalLogpdf(0.1, 0, 1) + normalLogpdf(0.2, 0, 2) + normalLogpdf(0.5, 0.3, 1);
  assert.ok(Math.abs(lp.samples[0] - expected) < 1e-10,
    `nested labelled jointchain density: got ${lp.samples[0]}, expected ${expected}`);
});

test('keyword joint and jointchain hold an array-valued component whole', async () => {
  // "Each name holds its component's variate as it is, whether scalar, array or record, so
  // `joint(obs = iid(Normal(0, 1), 3))` is a measure over records `record(obs = v)` with a vector `v`."
  const v = [0.3, -0.4, 0.9];
  const sumLogN = v.reduce((acc, x) => acc + normalLogpdf(x, 0, 1), 0);
  const ctx = makeCtx(`
J = joint(obs = iid(Normal(0, 1), 3))
lj = logdensityof(J, record(obs = [0.3, -0.4, 0.9]))
K(r) = Normal(sum(r.obs), 1.0)
C = jointchain(obs = iid(Normal(0, 1), 3), y = K)
lc = logdensityof(C, record(obs = [0.3, -0.4, 0.9], y = 1.0))
`);
  const m = await ctx.getMeasure('C');
  assert.deepEqual(Object.keys(m.fields).sort(), ['obs', 'y']);
  assert.equal(m.fields.obs.value.shape[m.fields.obs.value.shape.length - 1], 3, 'obs is one vector of length 3');
  const lj = await ctx.getMeasure('lj');
  assert.ok(Math.abs(lj.samples[0] - sumLogN) < 1e-10, `joint: ${lj.samples[0]} vs ${sumLogN}`);
  const lc = await ctx.getMeasure('lc');
  const wantC = sumLogN + normalLogpdf(1.0, 0.8, 1);
  assert.ok(Math.abs(lc.samples[0] - wantC) < 1e-10, `jointchain: ${lc.samples[0]} vs ${wantC}`);
});

// =====================================================================
// Function-of-variate weight over a RECORD base (audit M6(2)).
// The weight is a function of the WHOLE structured variate; matWeighted
// feeds the base as per-atom records (the same contract whole-record
// kernel params use) so get_field resolves per atom. Used to throw
// "collectRefArrays: … neither .value nor .samples".
// =====================================================================

test('weighted(fn-of-record-variate, joint(...)): logW_i = log g(r_i), atom-aligned (M6)', async () => {
  const ctx = makeCtx(`
m = joint(a = Normal(0.0, 1.0), b = Normal(2.0, 1.0))
g = r -> exp(0 - r.a^2)
w = weighted(g, m)
`);
  const [W, M] = await Promise.all([ctx.getMeasure('w'), ctx.getMeasure('m')]);
  const N = SAMPLE_COUNT;
  const baseline = -Math.log(N);
  let maxErr = 0;
  for (let i = 0; i < N; i++) {
    const expected = -(M.fields.a.samples[i] ** 2);
    maxErr = Math.max(maxErr, Math.abs((W.logWeights[i] - baseline) - expected));
  }
  assert.ok(maxErr < 1e-12,
    `record-base weight must be g(r_i) atom-aligned; max err ${maxErr}`);
  // Field structure intact (the weight shifts top-level logWeights only).
  assert.deepEqual(Object.keys(W.fields).sort(), ['a', 'b']);
});

// =====================================================================
// normalize density with NON-closed-form mass (audit M3).
// normalize(M) = M / Z; density shifts by −log Z. The closed-form-Z case
// lowers to logweighted(−logZ, inner) at expansion; the non-closed case
// (truncate base, …) carries a massFrom spec the materialiser resolves
// from the inner measure's TRACKED logTotalmass (truncate's exact CDF
// mass here) and rewrites to the same logweighted form. Previously the
// bare normalize node scored with a silent 0 shift — the UNNORMALIZED
// density (off by exactly log 2 for the half-normal).
// =====================================================================

test('normalize(truncate) density: exact half-normal (M3 — −logZ applied)', async () => {
  const ctx = makeCtx(`
half_normal = normalize(truncate(Normal(0.0, 1.0), interval(0.0, inf)))
lp1 = logdensityof(half_normal, 0.5)
lp2 = logdensityof(half_normal, 1.5)
`);
  const [m1, m2] = await Promise.all([ctx.getMeasure('lp1'), ctx.getMeasure('lp2')]);
  // Half-normal: p(x) = 2·φ(x) for x ≥ 0 (Z = 0.5 via the exact CDF mass).
  const e1 = Math.LN2 + normalLogpdf(0.5, 0, 1);
  const e2 = Math.LN2 + normalLogpdf(1.5, 0, 1);
  assert.ok(Math.abs(m1.samples[0] - e1) < 1e-9,
    `half-normal logp(0.5): got ${m1.samples[0]}, expected ${e1}`);
  assert.ok(Math.abs(m2.samples[0] - e2) < 1e-9,
    `half-normal logp(1.5): got ${m2.samples[0]}, expected ${e2}`);
});

test('normalize(truncate) density via broadcast(logdensityof, M, pts) (M3 batched route)', async () => {
  const ctx = makeCtx(`
half_normal = normalize(truncate(Normal(0.0, 1.0), interval(0.0, inf)))
pts = [0.5, 1.5]
lps = broadcast(logdensityof, half_normal, pts)
`);
  const m = await ctx.getMeasure('lps');
  const expected = [0.5, 1.5].map((x) => Math.LN2 + normalLogpdf(x, 0, 1));
  assert.ok(Math.abs(m.samples[0] - expected[0]) < 1e-9
    && Math.abs(m.samples[1] - expected[1]) < 1e-9,
    `batched half-normal logp: got [${m.samples[0]}, ${m.samples[1]}], expected [${expected}]`);
});

test('normalize(weighted(2, truncate)) density: weight absorbed by the mass (Z = 1)', async () => {
  // The tracked mass composes algebraically through the chain:
  // Z = 2 · 0.5 = 1, so the normalized density equals the half-normal —
  // the constant weight is absorbed exactly.
  const ctx = makeCtx(`
m = normalize(weighted(2.0, truncate(Normal(0.0, 1.0), interval(0.0, inf))))
lp = logdensityof(m, 0.5)
`);
  const m = await ctx.getMeasure('lp');
  const expected = Math.LN2 + normalLogpdf(0.5, 0, 1);
  assert.ok(Math.abs(m.samples[0] - expected) < 1e-9,
    `normalize(weighted(2, trunc)) logp: got ${m.samples[0]}, expected ${expected}`);
});

test('likelihood records may have a parameter named shape', async () => {
  const ctx = makeCtx(`
mu = elementof(reals)
shape = elementof(posreals)
y ~ Normal(mu, shape)
K = kernelof(y, mu = mu, shape = shape)
L = likelihoodof(K, 1)
lp = logdensityof(L, record(mu = 0, shape = 2))
`);
  const actual = (await ctx.getMeasure('lp')).samples[0];
  const expected = normalLogpdf(1, 0, 2);
  assert.ok(Math.abs(actual - expected) < 1e-12, `${actual} != ${expected}`);
});

test('likelihoodof(iid(normalize(truncate(Normal(θ), S)))) applies −logZ(θ) per atom', async () => {
  // Inline normalize(truncate(M, S)) where M's params are the fed θ (the HS3
  // check-time likelihood, spec §06 `model_R = normalize(truncate(model, R))`).
  // This Path B body reaches the scorer with no massFrom ref, so the −logZ(θ)
  // = −log[Φ((hi−μ)/σ) − Φ((lo−μ)/σ)] normalization must be resolved at the
  // fixed point. Previously it was dropped, scoring the UNNORMALIZED truncated
  // density (off by Σᵢ logZ — a parameter-dependent, non-cancelling error).
  const ctx = makeCtx(`
mean = elementof(reals)
sigma = elementof(posreals)
m = normalize(truncate(Normal(mu = mean, sigma = sigma), interval(-2.0, 2.0)))
obs = [0.5, -0.3]
L = likelihoodof(iid(m, lengthof(obs)), obs)
lp = logdensityof(L, record(mean = 0.0, sigma = 1.0))
`);
  const m = await ctx.getMeasure('lp');
  // Independent oracle: truncated-Normal(0,1) on [-2,2]. Z = ∫_{-2}^{2} φ(x) dx
  // by fine composite-midpoint quadrature of the standard-normal pdf — fully
  // independent of the engine's CDF path under test.
  const N = 200000, lo = -2, hi = 2, dx = (hi - lo) / N;
  let Z = 0;
  for (let j = 0; j < N; j++) {
    Z += Math.exp(normalLogpdf(lo + (j + 0.5) * dx, 0, 1)) * dx;
  }
  const logZ = Math.log(Z);
  const expected = [0.5, -0.3]
    .reduce((s, x) => s + (normalLogpdf(x, 0, 1) - logZ), 0);
  assert.ok(Math.abs(m.samples[0] - expected) < 1e-9,
    `iid normalize(truncate(N(θ))) logp: got ${m.samples[0]}, expected ${expected}`);
});

test('superpose density: log p(x) = log[ p_A(x) + p_B(x) ] (raw additive)', async () => {
  const ctx = makeCtx(`
A = Normal(mu = 0.0, sigma = 1.0)
B = Normal(mu = 4.0, sigma = 1.0)
S = superpose(A, B)
lp = logdensityof(S, 1.0)
`);
  const m = await ctx.getMeasure('lp');
  const expected = Math.log(
    Math.exp(normalLogpdf(1.0, 0, 1)) + Math.exp(normalLogpdf(1.0, 4, 1)));
  assert.ok(Math.abs(m.samples[0] - expected) < 1e-10,
    `superpose logp: got ${m.samples[0]}, expected ${expected}`);
});

test('superpose density: superpose(m, m) = log 2 + logp_m (additivity)', async () => {
  const ctx = makeCtx(`
m = Normal(mu = 2.0, sigma = 0.5)
T = superpose(m, m)
lpt = logdensityof(T, 1.3)
lpm = logdensityof(m, 1.3)
`);
  const [T, M] = await Promise.all([ctx.getMeasure('lpt'), ctx.getMeasure('lpm')]);
  assert.ok(Math.abs(T.samples[0] - (Math.LN2 + M.samples[0])) < 1e-10,
    `expected log2 + logp_m = ${Math.LN2 + M.samples[0]}, got ${T.samples[0]}`);
  // And against the closed form directly.
  assert.ok(Math.abs(M.samples[0] - normalLogpdf(1.3, 2, 0.5)) < 1e-10);
});

test('superpose density: weighted summands ⇒ log Σ w_k p_k', async () => {
  // superpose(weighted(0.25, A), weighted(0.75, B)) at x=1.3.
  // Un-normalised: density = 0.25·p_A + 0.75·p_B (NOT divided by Σw —
  // that's what normalize() would do; superpose alone does not).
  const ctx = makeCtx(`
A = Normal(mu = 0.0, sigma = 1.0)
B = Normal(mu = 5.0, sigma = 2.0)
S = superpose(weighted(0.25, A), weighted(0.75, B))
lp = logdensityof(S, 1.3)
`);
  const m = await ctx.getMeasure('lp');
  const expected = Math.log(
    0.25 * Math.exp(normalLogpdf(1.3, 0, 1))
    + 0.75 * Math.exp(normalLogpdf(1.3, 5, 2)));
  assert.ok(Math.abs(m.samples[0] - expected) < 1e-10,
    `weighted superpose logp: got ${m.samples[0]}, expected ${expected}`);
});

test('superpose density: 3-component superpose sums all branches', async () => {
  const ctx = makeCtx(`
A = Normal(mu = -3.0, sigma = 1.0)
B = Normal(mu =  0.0, sigma = 0.5)
C = Normal(mu =  3.0, sigma = 2.0)
S = superpose(A, B, C)
lp = logdensityof(S, 0.4)
`);
  const m = await ctx.getMeasure('lp');
  const expected = Math.log(
    Math.exp(normalLogpdf(0.4, -3, 1))
    + Math.exp(normalLogpdf(0.4, 0, 0.5))
    + Math.exp(normalLogpdf(0.4, 3, 2)));
  assert.ok(Math.abs(m.samples[0] - expected) < 1e-10,
    `3-component superpose logp: got ${m.samples[0]}, expected ${expected}`);
});

test('superpose density: totalmass additivity stays consistent with density', async () => {
  // superpose(weighted(2, m), weighted(3, m)) has total mass 2+3 = 5
  // (existing materialiser invariant) AND density = log[(2+3)·p_m] =
  // log 5 + logp_m — the two views must agree.
  const ctx = makeCtx(`
m  = Normal(mu = 0.0, sigma = 1.0)
S  = superpose(weighted(2.0, m), weighted(3.0, m))
lp = logdensityof(S, 0.6)
`);
  const m = await ctx.getMeasure('lp');
  const expected = Math.log(5) + normalLogpdf(0.6, 0, 1);
  assert.ok(Math.abs(m.samples[0] - expected) < 1e-10,
    `got ${m.samples[0]}, expected log5 + logp = ${expected}`);
});

// =====================================================================
// measure-valued ifelse density (engine-concepts §11). ifelse(c,a,b)
// with c ~ Bernoulli(p) is the 2-branch discrete-selector mixture;
// marginalising the (anonymous) selector gives the EXACT closed-form
//   log p(x) = log[ p·p_a(x) + (1−p)·p_b(x) ]
// =====================================================================

test('ifelse density: log[ p·p_A(x) + (1−p)·p_B(x) ] (Bernoulli selector)', async () => {
  const ctx = makeCtx(`
A = Normal(mu = 0.0, sigma = 1.0)
B = Normal(mu = 5.0, sigma = 2.0)
c = draw(Bernoulli(p = 0.3))
M = ifelse(c, A, B)
lp = logdensityof(M, 1.3)
`);
  const m = await ctx.getMeasure('lp');
  const expected = Math.log(
    0.3 * Math.exp(normalLogpdf(1.3, 0, 1))
    + 0.7 * Math.exp(normalLogpdf(1.3, 5, 2)));
  assert.ok(Math.abs(m.samples[0] - expected) < 1e-10,
    `ifelse logp: got ${m.samples[0]}, expected ${expected}`);
});

test('ifelse density: p=0.5 ⇒ log[ ½(p_A + p_B) ]', async () => {
  const ctx = makeCtx(`
A = Normal(mu = -2.0, sigma = 1.0)
B = Normal(mu =  2.0, sigma = 1.0)
c = draw(Bernoulli(p = 0.5))
M = ifelse(c, A, B)
lp = logdensityof(M, 0.0)
`);
  const m = await ctx.getMeasure('lp');
  const expected = Math.log(
    0.5 * Math.exp(normalLogpdf(0.0, -2, 1))
    + 0.5 * Math.exp(normalLogpdf(0.0, 2, 1)));
  assert.ok(Math.abs(m.samples[0] - expected) < 1e-10,
    `got ${m.samples[0]}, expected ${expected}`);
});

test('ifelse density: identical branches ⇒ logp_m for ANY p (invariant)', async () => {
  // ifelse(c, m, m): mixture = p·p_m + (1−p)·p_m = p_m regardless of p.
  const ctx = makeCtx(`
m = Normal(mu = 1.0, sigma = 0.7)
c = draw(Bernoulli(p = 0.137))
M = ifelse(c, m, m)
lp  = logdensityof(M, 0.4)
lpm = logdensityof(m, 0.4)
`);
  const [M, Mm] = await Promise.all([ctx.getMeasure('lp'), ctx.getMeasure('lpm')]);
  assert.ok(Math.abs(M.samples[0] - Mm.samples[0]) < 1e-10,
    `ifelse(c,m,m) should equal logp_m: got ${M.samples[0]} vs ${Mm.samples[0]}`);
  assert.ok(Math.abs(Mm.samples[0] - normalLogpdf(0.4, 1, 0.7)) < 1e-10);
});

test('ifelse density: degenerate p=1 ⇒ branch A; p=0 ⇒ branch B', async () => {
  const ctx = makeCtx(`
A = Normal(mu = 0.0, sigma = 1.0)
B = Normal(mu = 9.0, sigma = 1.0)
cT = draw(Bernoulli(p = 1.0))
cF = draw(Bernoulli(p = 0.0))
MT = ifelse(cT, A, B)
MF = ifelse(cF, A, B)
lpT = logdensityof(MT, 0.5)
lpF = logdensityof(MF, 0.5)
`);
  const [T, F] = await Promise.all([ctx.getMeasure('lpT'), ctx.getMeasure('lpF')]);
  // p=1: log[1·p_A + 0·p_B] = logp_A (the −Inf branch drops out).
  assert.ok(Math.abs(T.samples[0] - normalLogpdf(0.5, 0, 1)) < 1e-10,
    `p=1 ⇒ logp_A, got ${T.samples[0]}`);
  assert.ok(Math.abs(F.samples[0] - normalLogpdf(0.5, 9, 1)) < 1e-10,
    `p=0 ⇒ logp_B, got ${F.samples[0]}`);
});

test('ifelse density ≡ superpose(weighted(p,A), weighted(1−p,B)) density', async () => {
  // Cross-construct consistency: ifelse and superpose ride the SAME
  // select core, so the two spellings of the same mixture must give
  // bit-comparable densities.
  const ctx = makeCtx(`
A = Normal(mu = 0.0, sigma = 1.0)
B = Normal(mu = 4.0, sigma = 1.5)
c = draw(Bernoulli(p = 0.4))
viaIf = ifelse(c, A, B)
viaSup = superpose(weighted(0.4, A), weighted(0.6, B))
lpIf  = logdensityof(viaIf, 2.1)
lpSup = logdensityof(viaSup, 2.1)
`);
  const [I, S] = await Promise.all([ctx.getMeasure('lpIf'), ctx.getMeasure('lpSup')]);
  assert.ok(Math.abs(I.samples[0] - S.samples[0]) < 1e-10,
    `ifelse=${I.samples[0]} vs superpose=${S.samples[0]} — shared core must agree`);
});

// ---- ifelse SAMPLING (matSelect gather) vs closed-form mixture -----
// X = ifelse(c~Bernoulli(p), A, B):
//   E[X]   = p·μ_A + (1−p)·μ_B
//   E[X²]  = p·(σ_A²+μ_A²) + (1−p)·(σ_B²+μ_B²)
//   Var[X] = E[X²] − E[X]²
//   P(X from branch A) = p
test('ifelse sampling: mixture mean / variance / branch fraction (closed-form)', async () => {
  const p = 0.3, muA = 0, sgA = 1, muB = 10, sgB = 2;
  const ctx = makeCtx(`
A = Normal(mu = 0.0, sigma = 1.0)
B = Normal(mu = 10.0, sigma = 2.0)
c = draw(Bernoulli(p = 0.3))
M = ifelse(c, A, B)
x = draw(M)
`);
  const m = await ctx.getMeasure('x');
  const xs = m.samples;
  const EX  = p * muA + (1 - p) * muB;                 // = 7
  const EX2 = p * (sgA * sgA + muA * muA)
            + (1 - p) * (sgB * sgB + muB * muB);
  const VX  = EX2 - EX * EX;
  const meanHat = unweightedMean(xs);
  const varHat  = unweightedVar(xs);
  // Branch-A fraction: A-mass sits near 0, B-mass near 10 → split @5.
  let nA = 0;
  for (let i = 0; i < xs.length; i++) if (xs[i] < 5) nA++;
  const fracA = nA / xs.length;
  assert.ok(Math.abs(meanHat - EX) < 0.15,
    `mixture mean: got ${meanHat}, expected ${EX}`);
  assert.ok(Math.abs(varHat - VX) / VX < 0.10,
    `mixture variance: got ${varHat}, expected ${VX}`);
  assert.ok(Math.abs(fracA - p) < 0.02,
    `branch-A fraction: got ${fracA}, expected p=${p}`);
});

test('ifelse sampling: p=1 ⇒ all branch A; p=0 ⇒ all branch B', async () => {
  const ctx = makeCtx(`
A = Normal(mu = -5.0, sigma = 0.5)
B = Normal(mu =  5.0, sigma = 0.5)
cT = draw(Bernoulli(p = 1.0))
cF = draw(Bernoulli(p = 0.0))
xT = draw(ifelse(cT, A, B))
xF = draw(ifelse(cF, A, B))
`);
  const [T, F] = await Promise.all([ctx.getMeasure('xT'), ctx.getMeasure('xF')]);
  assert.ok(Math.abs(unweightedMean(T.samples) - (-5)) < 0.1,
    `p=1 ⇒ branch A (μ=−5), got ${unweightedMean(T.samples)}`);
  assert.ok(Math.abs(unweightedMean(F.samples) - 5) < 0.1,
    `p=0 ⇒ branch B (μ=+5), got ${unweightedMean(F.samples)}`);
});

// ---- comparison-selector ifelse: deterministic-given-θ condition ----
// engine-concepts §11/§12. The condition `c = z > 0` (z ~ Normal) is a
// {0,1} selector with no closed-form Bernoulli p — but it is
// DETERMINISTIC given the ensemble, so the per-atom branch weights are
// EXACT indicators (log c_i / log(1 − c_i)), emitted by classifyIfelse
// as value IRs over the selector ref and evaluated per atom by
// walkSelect. The rule (audit M2): the selector's INTRINSIC draw is
// marginalised; everything the selector CONDITIONS ON stays per-atom.
test('comparison-selector ifelse density: EXACT per-atom conditional (M2)', async () => {
  // The selector c = (z > 0) is DETERMINISTIC given the ensemble — the
  // per-atom branch weights are exact indicators, so logdensityof scores
  // the per-atom CONDITIONAL p(x | z_i): atom i gets logp_A(x) when
  // z_i > 0 and logp_B(x) otherwise (audit M2 — the former pooled
  // P̂(true) frequency scored every atom at the atom-independent
  // marginal, off by the full branch separation).
  const ctx = makeCtx(`
z = draw(Normal(mu = 0.0, sigma = 1.0))
c = z > 0.0
A = Normal(mu = -3.0, sigma = 1.0)
B = Normal(mu =  3.0, sigma = 1.0)
M = ifelse(c, A, B)
lp = logdensityof(M, 0.5)
`);
  const [m, zs] = await Promise.all([ctx.getMeasure('lp'), ctx.getMeasure('z')]);
  const lpA = normalLogpdf(0.5, -3, 1);
  const lpB = normalLogpdf(0.5, 3, 1);
  let maxErr = 0;
  for (let i = 0; i < SAMPLE_COUNT; i++) {
    const expected = zs.samples[i] > 0 ? lpA : lpB;
    maxErr = Math.max(maxErr, Math.abs(m.samples[i] - expected));
  }
  assert.ok(maxErr < 1e-10,
    `per-atom conditional must be exact; max err ${maxErr}`);
});

test('selector semantics: intrinsic draw marginalised, stochastic ancestors conditioned', async () => {
  // Two ifelse spellings with stochastic selectors, two DIFFERENT
  // conditionals (engine-concepts §12: weights are P(i=k | θ)):
  //  - cCF ~ Bernoulli(0.5): the selector's own draw is marginalised
  //    → every atom scores the atom-independent 50/50 MIXTURE.
  //  - cMC = (z > 0): no intrinsic draw; the selector conditions on z
  //    → atom i scores the CONDITIONAL of the branch z_i selects.
  const ctx = makeCtx(`
z = draw(Normal(mu = 0.0, sigma = 1.0))
cMC = z > 0.0
cCF = draw(Bernoulli(p = 0.5))
A = Normal(mu = 0.0, sigma = 1.0)
B = Normal(mu = 4.0, sigma = 2.0)
lpMC = logdensityof(ifelse(cMC, A, B), 1.7)
lpCF = logdensityof(ifelse(cCF, A, B), 1.7)
`);
  const [MC, CF, zs] = await Promise.all(
    [ctx.getMeasure('lpMC'), ctx.getMeasure('lpCF'), ctx.getMeasure('z')]);
  const lpA = normalLogpdf(1.7, 0, 1);
  const lpB = normalLogpdf(1.7, 4, 2);
  // Bernoulli spelling: exact mixture, identical at every atom.
  const mix = Math.log(0.5 * Math.exp(lpA) + 0.5 * Math.exp(lpB));
  assert.ok(Math.abs(CF.samples[0] - mix) < 1e-10
    && Math.abs(CF.samples[SAMPLE_COUNT - 1] - mix) < 1e-10,
    `Bernoulli selector: expected the marginal mixture ${mix}, got ${CF.samples[0]}`);
  // Comparison spelling: exact per-atom conditional.
  let maxErr = 0;
  for (let i = 0; i < SAMPLE_COUNT; i++) {
    const expected = zs.samples[i] > 0 ? lpA : lpB;
    maxErr = Math.max(maxErr, Math.abs(MC.samples[i] - expected));
  }
  assert.ok(maxErr < 1e-10,
    `comparison selector: per-atom conditional max err ${maxErr}`);
});

test('MC-weight ifelse: sampling mixture mean / variance (closed-form)', async () => {
  // Sampling never needed P(true) (matSelect gathers by the realised
  // condition), so the generated mixture is exact regardless of the
  // density-weight estimation. z~N(0,1) ⇒ symmetric 50/50 split of
  // Normal(−3,1) and Normal(3,1): E[X]=0, Var[X]=0.5(1+9)·2/2=10.
  const ctx = makeCtx(`
z = draw(Normal(mu = 0.0, sigma = 1.0))
c = z > 0.0
A = Normal(mu = -3.0, sigma = 1.0)
B = Normal(mu =  3.0, sigma = 1.0)
x = draw(ifelse(c, A, B))
`);
  const xs = (await ctx.getMeasure('x')).samples;
  const meanHat = unweightedMean(xs);
  const varHat  = unweightedVar(xs);
  let nA = 0;
  for (let i = 0; i < xs.length; i++) if (xs[i] < 0) nA++;
  const fracA = nA / xs.length;
  assert.ok(Math.abs(meanHat - 0) < 0.15,
    `mixture mean: got ${meanHat}, expected 0`);
  assert.ok(Math.abs(varHat - 10) / 10 < 0.10,
    `mixture variance: got ${varHat}, expected 10`);
  assert.ok(Math.abs(fracA - 0.5) < 0.03,
    `branch-A fraction: got ${fracA}, expected 0.5`);
});

// =====================================================================
// retain mode (engine-concepts §11): when the selector binding is
// observed in an enclosing joint, walkSelect reads the threaded value
// and scores `walk(branch_k, x)` — picking the conditional, NOT
// logsumexp-ing the mixture. The selector's prior mass is paid by the
// joint's selector field separately (avoids double-counting).
// =====================================================================

test('retain mode: joint(c,ifelse) density = logBernoulli(c) + branch density', async () => {
  // Construction:
  //   c ~ Bernoulli(0.3); m = ifelse(c, A, B); joint(c=c, m=m)
  // Observed (c=1, m=0.5):
  //   density of c field = log P(c=1) = log 0.3
  //   density of m field (retain — c is in env): pick branch 0 (A
  //     since c=1 is truthy in K=2 Bernoulli ifelse), score
  //     logp_A(0.5). NO logsumexp, NO double-count of log P(c).
  const ctx = makeCtx(`
A = Normal(mu = 0.0, sigma = 1.0)
B = Normal(mu = 5.0, sigma = 1.0)
c = draw(Bernoulli(p = 0.3))
m = ifelse(c, A, B)
jc = joint(c = c, m = m)
lp = logdensityof(jc, record(c = 1.0, m = 0.5))
`);
  const M = await ctx.getMeasure('lp');
  const expected = Math.log(0.3) + normalLogpdf(0.5, 0, 1);
  assert.ok(Math.abs(M.samples[0] - expected) < 1e-10,
    `retain joint logp: got ${M.samples[0]}, expected ${expected}`);
});

test('retain mode: c=0 picks branch B (Bernoulli false ⇒ second branch)', async () => {
  // Symmetric to the c=1 case: c=0 (falsy) routes to branch 1 (B).
  const ctx = makeCtx(`
A = Normal(mu = 0.0, sigma = 1.0)
B = Normal(mu = 5.0, sigma = 1.0)
c = draw(Bernoulli(p = 0.3))
m = ifelse(c, A, B)
jc = joint(c = c, m = m)
lp = logdensityof(jc, record(c = 0.0, m = 5.2))
`);
  const M = await ctx.getMeasure('lp');
  const expected = Math.log(0.7) + normalLogpdf(5.2, 5, 1);
  assert.ok(Math.abs(M.samples[0] - expected) < 1e-10,
    `retain c=0 logp: got ${M.samples[0]}, expected ${expected}`);
});

test('retain mode: joint(i, xs[i]) — K-way Categorical (1-based)', async () => {
  // Categorical selector (1-based per FlatPPL spec), retain x's
  // conditional given the observed selector.
  //   i ~ Categorical([0.2, 0.3, 0.5]);
  //   xs = [draw(M1), draw(M2), draw(M3)];
  //   x = xs[i];
  //   joint(i=i, x=x) observed (i=2, x=4.5) ⇒ second branch (M2):
  //   density = log P(i=2) + logp_M2(4.5) = log 0.3 + logN(4.5; 5, 1).
  const ctx = makeCtx(`
M1 = Normal(mu = 0.0, sigma = 1.0)
M2 = Normal(mu = 5.0, sigma = 1.0)
M3 = Normal(mu = 9.0, sigma = 1.0)
i  = draw(Categorical(p = [0.2, 0.3, 0.5]))
xs = [draw(M1), draw(M2), draw(M3)]
x  = xs[i]
jc = joint(i = i, x = x)
lp = logdensityof(jc, record(i = 2.0, x = 4.5))
`);
  const M = await ctx.getMeasure('lp');
  const expected = Math.log(0.3) + normalLogpdf(4.5, 5, 1);
  assert.ok(Math.abs(M.samples[0] - expected) < 1e-10,
    `retain Categorical logp: got ${M.samples[0]}, expected ${expected}`);
});

test('retain mode: differs from marginalize (no enclosing joint ⇒ logsumexp)', async () => {
  // Same A, B, p — but observing m alone (no joint, no c in env) ⇒
  // marginalised mixture density. Verifies the retain branch in
  // walkSelect only fires when the selector is in scope.
  const ctx = makeCtx(`
A = Normal(mu = 0.0, sigma = 1.0)
B = Normal(mu = 5.0, sigma = 1.0)
c = draw(Bernoulli(p = 0.3))
m = ifelse(c, A, B)
lp_marginal = logdensityof(m, 0.5)
`);
  const M = await ctx.getMeasure('lp_marginal');
  const expected = Math.log(
    0.3 * Math.exp(normalLogpdf(0.5, 0, 1))
    + 0.7 * Math.exp(normalLogpdf(0.5, 5, 1)));
  assert.ok(Math.abs(M.samples[0] - expected) < 1e-10,
    `marginalised logp: got ${M.samples[0]}, expected ${expected}`);
});

// =====================================================================
// normalized mixture (engine-concepts §11): the spec's canonical
//   mix = normalize(superpose(weighted(w1, M1), weighted(w2, M2)))
// normalize(M) is lowered to logweighted(−log Z, M) with CLOSED-FORM
// Z = Σ w_k. Probability mixture ⇒ Z=1 (0-shift no-op); an
// unnormalized base divides every atom by Z exactly.
// =====================================================================

test('normalized mixture: density = log[ w1·p_A + w2·p_B ] (Σw=1, Z=1)', async () => {
  const ctx = makeCtx(`
A = Normal(mu = 0.0, sigma = 1.0)
B = Normal(mu = 5.0, sigma = 2.0)
mix = normalize(superpose(weighted(0.25, A), weighted(0.75, B)))
lp = logdensityof(mix, 1.3)
`);
  const m = await ctx.getMeasure('lp');
  const expected = Math.log(
    0.25 * Math.exp(normalLogpdf(1.3, 0, 1))
    + 0.75 * Math.exp(normalLogpdf(1.3, 5, 2)));
  assert.ok(Math.abs(m.samples[0] - expected) < 1e-10,
    `normalized mixture logp: got ${m.samples[0]}, expected ${expected}`);
});

test('normalized mixture: normalize(superpose(2·m, 3·m)) ≡ m (Z=5 divided out)', async () => {
  const ctx = makeCtx(`
m  = Normal(mu = 1.0, sigma = 0.7)
mn = normalize(superpose(weighted(2.0, m), weighted(3.0, m)))
lpn = logdensityof(mn, 0.4)
lpm = logdensityof(m, 0.4)
`);
  const [Mn, Mm] = await Promise.all([ctx.getMeasure('lpn'), ctx.getMeasure('lpm')]);
  assert.ok(Math.abs(Mn.samples[0] - Mm.samples[0]) < 1e-10,
    `normalize(2m+3m) must equal m: got ${Mn.samples[0]} vs ${Mm.samples[0]}`);
  assert.ok(Math.abs(Mm.samples[0] - normalLogpdf(0.4, 1, 0.7)) < 1e-10);
});

test('normalized mixture: integrates to 1 (trapezoid over a wide grid)', async () => {
  // ∫ p_mix(x) dx ≈ 1 for a proper normalized mixture. Evaluate the
  // closed-form density on a grid in ONE binding via vectorized
  // broadcast(fn(logdensityof(mix, _)), grid) — bit-identical to a
  // per-point loop (same logpdf catalogue), but one materialise instead
  // of thousands. Then trapezoid-integrate in JS.
  const lo = -12, hi = 15, n = 1500, h = (hi - lo) / n;
  const ctx = makeCtx(`
A = Normal(mu = -2.0, sigma = 0.8)
B = Normal(mu =  3.0, sigma = 1.3)
mix = normalize(superpose(weighted(0.4, A), weighted(0.6, B)))
grid = linspace(${lo.toFixed(1)}, ${hi.toFixed(1)}, ${n + 1})
logd = broadcast(fn(logdensityof(mix, _)), grid)
`);
  const lp = (await ctx.getMeasure('logd')).samples;
  assert.equal(lp.length, n + 1, `expected ${n + 1} grid densities`);
  let integral = 0;
  for (let i = 0; i <= n; i++) {
    const w = (i === 0 || i === n) ? 0.5 : 1.0;
    integral += w * Math.exp(lp[i]);
  }
  integral *= h;
  assert.ok(Math.abs(integral - 1.0) < 2e-3,
    `normalized mixture must integrate to 1, got ${integral}`);
});

// =====================================================================
// stochastic-phase array indexing (engine-concepts §11) — the draw-
// style spelling of a discrete mixture:
//   i ~ Categorical(w); xs = [draw(M1),…]; x = xs[i]
// recognised onto the SAME select core. Density (selector
// marginalised) = logsumexp_k(log w_k + logp_{M_k}); sampling gathers
// branch i per atom. Categorical is spec 1-based.
// =====================================================================

test('xs[i] density: K-component categorical mixture (closed-form)', async () => {
  const ctx = makeCtx(`
M1 = Normal(mu = 0.0, sigma = 1.0)
M2 = Normal(mu = 5.0, sigma = 1.0)
M3 = Normal(mu = 9.0, sigma = 1.0)
i  = draw(Categorical(p = [0.2, 0.3, 0.5]))
xs = [draw(M1), draw(M2), draw(M3)]
x  = xs[i]
lp = logdensityof(x, 4.0)
`);
  const m = await ctx.getMeasure('lp');
  const expected = Math.log(
    0.2 * Math.exp(normalLogpdf(4.0, 0, 1))
    + 0.3 * Math.exp(normalLogpdf(4.0, 5, 1))
    + 0.5 * Math.exp(normalLogpdf(4.0, 9, 1)));
  assert.ok(Math.abs(m.samples[0] - expected) < 1e-9,
    `xs[i] mixture logp: got ${m.samples[0]}, expected ${expected}`);
});

test('xs[i] ≡ explicit superpose(weighted…) density (shared core)', async () => {
  const ctx = makeCtx(`
M1 = Normal(mu = 0.0, sigma = 1.0)
M2 = Normal(mu = 5.0, sigma = 2.0)
i  = draw(Categorical(p = [0.35, 0.65]))
xs = [draw(M1), draw(M2)]
viaIdx = xs[i]
viaSup = normalize(superpose(weighted(0.35, M1), weighted(0.65, M2)))
lpIdx = logdensityof(viaIdx, 2.4)
lpSup = logdensityof(viaSup, 2.4)
`);
  const [I, S] = await Promise.all([ctx.getMeasure('lpIdx'), ctx.getMeasure('lpSup')]);
  assert.ok(Math.abs(I.samples[0] - S.samples[0]) < 1e-10,
    `xs[i]=${I.samples[0]} vs normalize(superpose)=${S.samples[0]}`);
});

test('xs[i] sampling: mixture mean + per-branch fractions = w (closed-form)', async () => {
  const ctx = makeCtx(`
M1 = Normal(mu = 0.0, sigma = 1.0)
M2 = Normal(mu = 5.0, sigma = 1.0)
M3 = Normal(mu = 9.0, sigma = 1.0)
i  = draw(Categorical(p = [0.2, 0.3, 0.5]))
xs = [draw(M1), draw(M2), draw(M3)]
x  = draw(xs[i])
`);
  const m = await ctx.getMeasure('x');
  const xs = m.samples;
  const EX = 0.2 * 0 + 0.3 * 5 + 0.5 * 9;            // = 6.0
  let n1 = 0, n2 = 0, n3 = 0;
  for (let k = 0; k < xs.length; k++) {
    if (xs[k] < 2.5) n1++; else if (xs[k] < 7) n2++; else n3++;
  }
  const N = xs.length;
  assert.ok(Math.abs(unweightedMean(xs) - EX) < 0.15,
    `mixture mean: got ${unweightedMean(xs)}, expected ${EX}`);
  assert.ok(Math.abs(n1 / N - 0.2) < 0.025
    && Math.abs(n2 / N - 0.3) < 0.025
    && Math.abs(n3 / N - 0.5) < 0.025,
    `branch fractions [${n1 / N}, ${n2 / N}, ${n3 / N}] vs [0.2,0.3,0.5]`);
});

// =====================================================================
// broadcast(logdensityof, M, points) — evaluate a tractable density
// at many points. flatppl-js EAGER reference realisation
// (engine-concepts §11): maps the trusted single-point logdensityof
// over the points; tractable M ⇒ NO sampling. Result is a value
// array (one logp per point).
// =====================================================================

test('broadcast(logdensityof, M, pts): plain leaf == analytic logpdf vector', async () => {
  const ctx = makeCtx(`
A = Normal(mu = 0.0, sigma = 1.0)
pts = [0.0, 1.0, 2.5, 5.0]
lps = broadcast(logdensityof, A, pts)
`);
  const m = await ctx.getMeasure('lps');
  const P = [0.0, 1.0, 2.5, 5.0];
  assert.equal(m.samples.length, P.length, 'one logp per point');
  for (let i = 0; i < P.length; i++) {
    assert.ok(Math.abs(m.samples[i] - normalLogpdf(P[i], 0, 1)) < 1e-10,
      `point ${P[i]}: got ${m.samples[i]}, expected ${normalLogpdf(P[i], 0, 1)}`);
  }
});

test('broadcast(logdensityof, mixture, pts): per-point closed-form mixture', async () => {
  const ctx = makeCtx(`
A = Normal(mu = 0.0, sigma = 1.0)
B = Normal(mu = 5.0, sigma = 2.0)
mix = normalize(superpose(weighted(0.3, A), weighted(0.7, B)))
pts = [-1.0, 0.0, 1.0, 2.5, 5.0, 8.0]
lps = broadcast(logdensityof, mix, pts)
`);
  const m = await ctx.getMeasure('lps');
  const P = [-1.0, 0.0, 1.0, 2.5, 5.0, 8.0];
  for (let i = 0; i < P.length; i++) {
    const exp = Math.log(
      0.3 * Math.exp(normalLogpdf(P[i], 0, 1))
      + 0.7 * Math.exp(normalLogpdf(P[i], 5, 2)));
    assert.ok(Math.abs(m.samples[i] - exp) < 1e-10,
      `point ${P[i]}: got ${m.samples[i]}, expected ${exp}`);
  }
});

test('broadcast(logdensityof, ifelse, pts) ≡ broadcast over normalize(superpose) — shared core through broadcast', async () => {
  const ctx = makeCtx(`
A = Normal(mu = 0.0, sigma = 1.0)
B = Normal(mu = 5.0, sigma = 2.0)
c = draw(Bernoulli(p = 0.3))
viaIf = ifelse(c, A, B)
viaSup = normalize(superpose(weighted(0.3, A), weighted(0.7, B)))
pts = [0.0, 1.3, 4.0, 6.5]
lpsIf  = broadcast(logdensityof, viaIf, pts)
lpsSup = broadcast(logdensityof, viaSup, pts)
`);
  const [I, S] = await Promise.all([ctx.getMeasure('lpsIf'), ctx.getMeasure('lpsSup')]);
  assert.equal(I.samples.length, 4);
  for (let i = 0; i < 4; i++) {
    assert.ok(Math.abs(I.samples[i] - S.samples[i]) < 1e-10,
      `point ${i}: ifelse=${I.samples[i]} vs normalize(superpose)=${S.samples[i]}`);
  }
});

test('broadcast(logdensityof, mix, pts): inline point vector trapezoids to 1', async () => {
  // ∫ p_mix dx ≈ 1 via a single broadcast over a fine inline grid —
  // exercises broadcast(logdensityof,…) with an inline (non-binding)
  // points expression and confirms it is a proper density.
  const lo = -10, hi = 14, n = 4000, h = (hi - lo) / n;
  let grid = '';
  for (let i = 0; i <= n; i++) {
    grid += (i ? ', ' : '') + (lo + i * h).toFixed(6);
  }
  const ctx = makeCtx(`
A = Normal(mu = -1.0, sigma = 0.9)
B = Normal(mu =  4.0, sigma = 1.4)
mix = normalize(superpose(weighted(0.45, A), weighted(0.55, B)))
lps = broadcast(logdensityof, mix, [${grid}])
`);
  const m = await ctx.getMeasure('lps');
  let integral = 0;
  for (let i = 0; i <= n; i++) {
    const w = (i === 0 || i === n) ? 0.5 : 1.0;
    integral += w * Math.exp(m.samples[i]);
  }
  integral *= h;
  assert.ok(Math.abs(integral - 1.0) < 2e-3,
    `broadcast density must integrate to 1, got ${integral}`);
});

// =====================================================================
// Reference-measure guard (engine-concepts §11/§12). logsumexp-ing a
// continuous (Lebesgue) branch with a discrete branch requires a common
// reference. Fixed scalar atoms extend Lebesgue with Dirac references;
// general counting mixtures still refuse. Sampling is unchanged.
// =====================================================================

test('fixed-atom reference: spike-and-slab scores its atom probability', async () => {
  const ctx = makeCtx(`
A = Normal(mu = 0.0, sigma = 1.0)
S = Dirac(value = 0.0)
c = draw(Bernoulli(p = 0.3))
M = ifelse(c, A, S)
lp = logdensityof(M, 0.0)
`);
  const m = await ctx.getMeasure('lp');
  assert.ok(Math.abs(m.samples[0] - Math.log(0.7)) < 1e-12);
});

test('ref-measure guard: spike-and-slab SAMPLING stays well-defined (density-only guard)', async () => {
  const ctx = makeCtx(`
A = Normal(mu = 0.0, sigma = 1.0)
S = Dirac(value = 7.0)
c = draw(Bernoulli(p = 0.25))
x = draw(ifelse(c, A, S))
`);
  const m = await ctx.getMeasure('x');           // must NOT throw
  // ifelse(c, A, S): c true (prob p=0.25) → A=Normal; c false
  // (prob 1−p=0.75) → S=Dirac@7. The atom at exactly 7.0 carries
  // ≈ 1−p = 0.75 of the mass.
  let atom = 0;
  for (let i = 0; i < m.samples.length; i++) if (m.samples[i] === 7.0) atom++;
  const frac = atom / m.samples.length;
  assert.ok(Math.abs(frac - 0.75) < 0.04,
    `spike (Dirac/false-branch) fraction ≈ 1−p = 0.75, got ${frac}`);
});

test('ref-measure guard: superpose(Normal, Poisson) density is refused (continuous ⊕ discrete)', async () => {
  const ctx = makeCtx(`
A = Normal(mu = 0.0, sigma = 1.0)
B = Poisson(rate = 2.0)
lp = logdensityof(superpose(A, B), 1.0)
`);
  await assert.rejects(() => ctx.getMeasure('lp'),
    /no common reference: the references disagree on the overlap/);
});

test('ref-measure guard: homogeneous discrete superpose(Poisson,Bernoulli) is allowed + correct', async () => {
  const ctx = makeCtx(`
A = Poisson(rate = 2.0)
B = Bernoulli(p = 0.5)
lp = logdensityof(superpose(A, B), 1.0)
`);
  const m = await ctx.getMeasure('lp');          // must NOT throw
  // raw additive: p_Pois(1;2) + p_Bern(1;0.5) = 2·e^-2 + 0.5
  const expected = Math.log(2 * Math.exp(-2) + 0.5);
  assert.ok(Math.abs(m.samples[0] - expected) < 1e-9,
    `homogeneous-discrete superpose: got ${m.samples[0]}, expected ${expected}`);
});

test('ref-measure guard: homogeneous continuous superpose(Normal,Cauchy) is allowed', async () => {
  const ctx = makeCtx(`
A = Normal(mu = 0.0, sigma = 1.0)
B = Cauchy(location = 0.0, scale = 1.0)
lp = logdensityof(superpose(A, B), 0.5)
`);
  const m = await ctx.getMeasure('lp');          // must NOT throw
  const expected = Math.log(
    Math.exp(normalLogpdf(0.5, 0, 1))
    + (1 / (Math.PI * (1 + 0.5 * 0.5))));
  assert.ok(Math.abs(m.samples[0] - expected) < 1e-9,
    `Normal+Cauchy superpose: got ${m.samples[0]}, expected ${expected}`);
});

test('fixed-atom reference: nested mixture retains its atom probability', async () => {
  const ctx = makeCtx(`
A = Normal(mu = 0.0, sigma = 1.0)
B = Normal(mu = 3.0, sigma = 1.0)
S = Dirac(value = 0.0)
inner = superpose(B, S)
c = draw(Bernoulli(p = 0.5))
M = ifelse(c, A, inner)
lp = logdensityof(M, 0.0)
`);
  const m = await ctx.getMeasure('lp');
  assert.ok(Math.abs(m.samples[0] - Math.log(0.5)) < 1e-12);
});

// =====================================================================
// broadcast(logdensityof, M, pts): the batched closed-form pass
// (points-batched density) must be BIT-IDENTICAL to the single-point
// reference route — the invariant of that optimisation, pinned here
// independently of any analytic reference.
// =====================================================================

test('broadcast(logdensityof) batched ≡ per-point single logdensityof (bit-identical)', async () => {
  const grid = [-3.0, -1.25, 0.0, 0.4, 2.7, 5.0, 8.5];
  let src = `
A = Normal(mu = 0.0, sigma = 1.3)
B = Normal(mu = 5.0, sigma = 2.0)
c = draw(Bernoulli(p = 0.35))
mix = ifelse(c, A, B)
lps = broadcast(logdensityof, mix, [${grid.join(', ')}])
`;
  // one single-point logdensityof binding per grid point
  grid.forEach((x, i) => { src += `p${i} = logdensityof(mix, ${x})\n`; });
  const ctx = makeCtx(src);
  const batched = await ctx.getMeasure('lps');
  assert.equal(batched.samples.length, grid.length);
  for (let i = 0; i < grid.length; i++) {
    const single = (await ctx.getMeasure('p' + i)).samples[0];
    assert.ok(Math.abs(batched.samples[i] - single) < 1e-12,
      `point ${grid[i]}: batched ${batched.samples[i]} vs single-point `
      + `reference ${single} (must be bit-identical)`);
  }
});

// =====================================================================
// §11 (2a): INLINE-measure ifelse branches — ifelse(c, Normal(..),
// Normal(..)) (sampleable-leaf branches, no named bindings). Same
// select core; must match the named-branch form exactly. Value-valued
// ifelse stays declined (evaluator path) — covered by logical-ops
// tests; the suite-green gate guards that.
// =====================================================================

test('inline-branch ifelse: density == named-branch ifelse == analytic', async () => {
  const ctx = makeCtx(`
A = Normal(mu = 0.0, sigma = 1.0)
B = Normal(mu = 5.0, sigma = 2.0)
c = draw(Bernoulli(p = 0.3))
named  = ifelse(c, A, B)
inline = ifelse(c, Normal(mu = 0.0, sigma = 1.0), Normal(mu = 5.0, sigma = 2.0))
lpN = logdensityof(named, 1.3)
lpI = logdensityof(inline, 1.3)
`);
  const [N, I] = await Promise.all([ctx.getMeasure('lpN'), ctx.getMeasure('lpI')]);
  const expected = Math.log(
    0.3 * Math.exp(normalLogpdf(1.3, 0, 1))
    + 0.7 * Math.exp(normalLogpdf(1.3, 5, 2)));
  assert.ok(Math.abs(I.samples[0] - expected) < 1e-10,
    `inline-branch ifelse density: got ${I.samples[0]}, expected ${expected}`);
  assert.ok(Math.abs(I.samples[0] - N.samples[0]) < 1e-12,
    `inline must equal named-branch ifelse: ${I.samples[0]} vs ${N.samples[0]}`);
});

test('inline-branch ifelse: sampling mixture mean/variance (closed-form)', async () => {
  const p = 0.3, muA = -8, sgA = 1, muB = 8, sgB = 1;     // well-separated
  const ctx = makeCtx(`
c = draw(Bernoulli(p = 0.3))
x = draw(ifelse(c, Normal(mu = -8.0, sigma = 1.0), Normal(mu = 8.0, sigma = 1.0)))
`);
  const xs = (await ctx.getMeasure('x')).samples;
  const EX = p * muA + (1 - p) * muB;                       // = 3.2
  const EX2 = p * (sgA * sgA + muA * muA) + (1 - p) * (sgB * sgB + muB * muB);
  const VX = EX2 - EX * EX;
  let nA = 0;
  for (let i = 0; i < xs.length; i++) if (xs[i] < 0) nA++;   // clean split
  assert.ok(Math.abs(unweightedMean(xs) - EX) < 0.15,
    `mean: got ${unweightedMean(xs)}, expected ${EX}`);
  assert.ok(Math.abs(unweightedVar(xs) - VX) / VX < 0.10,
    `variance: got ${unweightedVar(xs)}, expected ${VX}`);
  assert.ok(Math.abs(nA / xs.length - p) < 0.02,
    `branch-A fraction ≈ p = ${p}, got ${nA / xs.length}`);
});

// =====================================================================
// bayesupdate: Gamma-Poisson conjugate posterior (multi-observation)
// =====================================================================
//
// Closed-form conjugate prior:
//   λ ~ Gamma(α₀, β₀),  y_i | λ ~ Poisson(λ) IID, i = 1..n
//   ⇒ λ | y ~ Gamma(α₀ + Σy_i, β₀ + n)
//
// With α₀=2, β₀=1, counts_data=[2,3,7,6,4], Σy = 22, n = 5:
//   posterior λ ~ Gamma(24, 6)
//   E[λ | data] = 24/6 = 4
//   Var[λ | data] = 24/36 = 2/3
//
// Importance sampling reweights prior atoms by L(λ_i) = Π Poisson(y_k; λ_i):
// the weighted moments converge to the closed-form Gamma(24, 6) moments.
//
// Also exercises classifyIid resolving `iid(Poisson(λ), n)` where
// `n = lengthof(counts_data)` is a binding ref to a fixed-phase
// expression — the regression covered structurally in
// iid-multi-axis.test.ts. Here we additionally pin the numerical
// posterior moments end-to-end.

// Closed-form log-pdf helpers.
function logGamma(x: number): number {
  // Stirling-series approximation good enough for ratios across atoms
  // — Numerical Recipes / Lanczos coefficients would tighten this
  // further but the differences we test against cancel the bulk.
  let g = 0, z = x;
  while (z < 7) { g -= Math.log(z); z += 1; }
  // Stirling for log Γ(z) at z ≥ 7
  const z2 = 1 / (z * z);
  g += (z - 0.5) * Math.log(z) - z + 0.5 * Math.log(2 * Math.PI)
     + (1/12 - (1/360 - (1/1260 - 1/(1680*z2)) * z2) * z2) / z;
  return g;
}
function gammaLogPdf(x: number, shape: number, rate: number): number {
  if (x <= 0) return -Infinity;
  return shape * Math.log(rate) - logGamma(shape)
       + (shape - 1) * Math.log(x) - rate * x;
}

test('bayesupdate: Gamma-Poisson conjugate ⇒ posterior Gamma(24, 6)', async () => {
  // Spec §08 Gamma(shape, rate); per-observation Poisson IID over the
  // count data. Forward kernel boundary-includes lambda so the
  // posterior atoms carry λ samples + importance weights from
  // the per-atom log-likelihood L(λ) = Π Poisson(counts_k | λ).
  const ctx = makeCtx(`
counts_data = [2, 3, 7, 6, 4]
n = lengthof(counts_data)
lambda = draw(Gamma(shape = 2.0, rate = 1.0))
prior = lawof(record(lambda = lambda))
y_dist = joint(y = iid(Poisson(rate = lambda), n))
K = functionof(y_dist, lambda = lambda)
L = likelihoodof(K, record(y = counts_data))
posterior = bayesupdate(L, prior)
`);
  const post = await ctx.getMeasure('posterior');
  assert.ok(post.fields && post.fields.lambda, 'posterior is a record measure with lambda');
  assert.ok(post.logWeights, 'posterior atoms carry logWeights');

  const lambdas = post.fields.lambda.samples;
  const lw     = post.logWeights;

  // Plan B: weighted moments against analytical Gamma(24, 6).
  const muHat   = weightedMean(lambdas, lw);
  const varHat  = weightedVar(lambdas, lw);
  // Closed-form: mean = 24/6 = 4, var = 24/36 = 2/3 ≈ 0.6667.
  assert.ok(Math.abs(muHat - 4.0) < 0.10,
    'posterior E[λ] = 24/6 = 4.0, got ' + muHat);
  assert.ok(Math.abs(varHat - (2/3)) < 0.10,
    'posterior Var[λ] = 24/36 = 2/3, got ' + varHat);

  // Plan A: log-density consistency. For each posterior atom λ_i,
  //   log p_engine(λ_i) = log p_prior(λ_i) + lw_i
  // should differ from
  //   log p_closed(λ_i) = log Gamma(λ_i; 24, 6)
  // by an additive normalising constant that's the SAME for every
  // atom (engine returns unnormalised log-posterior; closed-form is
  // the normalised Gamma(24, 6)). Check that the per-atom difference
  // is consistent across atoms — i.e. spread (max-min) is small.
  let minDiff =  Infinity, maxDiff = -Infinity;
  for (let i = 0; i < lambdas.length; i++) {
    const lam = lambdas[i];
    if (!(lam > 0)) continue;          // skip any pathological atoms
    const logPrior  = gammaLogPdf(lam, 2.0, 1.0);
    const logPostEn = logPrior + lw[i];
    const logPostCl = gammaLogPdf(lam, 24.0, 6.0);
    const d = logPostEn - logPostCl;
    if (d < minDiff) minDiff = d;
    if (d > maxDiff) maxDiff = d;
  }
  // Numerically the spread should be near floating-point fuzz; allow
  // 1e-6 to absorb Stirling-series rounding in logGamma above.
  assert.ok(maxDiff - minDiff < 1e-6,
    'log p_engine − log p_Gamma(24,6) varies across atoms — engine '
    + 'posterior shape mismatches closed-form. spread=' + (maxDiff - minDiff));

  // n_eff sanity — Gamma(2,1) is concentrated near small λ; data with
  // mean 4.4 pulls the posterior away from the prior mode (2), so ESS
  // will be lossy but should still be a meaningful fraction.
  assert.ok(post.n_eff > SAMPLE_COUNT * 0.10,
    'n_eff > 10% of N (importance overlap reasonable), got ' + post.n_eff);
});

// =====================================================================
// bayesupdate: Normal-InverseGamma linear regression
//   sigma² ~ InverseGamma(5, 5);   sigma = sqrt(sigma²)
//   alpha, beta | sigma ~ Normal(0, 3 sigma)
//   y_i ~ Normal(alpha + beta x_i, sigma)     (broadcast Normal kernel)
//
// NIG conjugate posterior parameters (closed form):
//   μ_n  ≈ (1.1355, 1.8739)
//   a_n  = a_0 + n/2 = 5 + 2 = 7
//   b_n  ≈ 5.3035
//   E[sigma²|data] = b_n / (a_n − 1) ≈ 0.8839
//
// Density exercises walkBroadcast (per-atom × per-element Normal logpdf
// over the broadcast(Normal, means, sigma) variate).
// =====================================================================

test('bayesupdate: NIG linear regression ⇒ posterior moments match closed form', async () => {
  const ctx = makeCtx(`
x_data = [1.1, 1.5, 1.3, 1.4]
y_data = [3.2, 4.1, 3.4, 3.9]
sigma2 = draw(InverseGamma(shape = 5.0, scale = 5.0))
sigma  = sqrt(sigma2)
alpha  = draw(Normal(mu = 0.0, sigma = sigma * 3.0))
beta   = draw(Normal(mu = 0.0, sigma = sigma * 3.0))
prior  = lawof(record(alpha = alpha, beta = beta, sigma = sigma))
means  = alpha .+ beta .* x_data
y      = draw(broadcast(Normal, means, sigma))
forward_kernel = kernelof(record(y = y),
                          alpha = alpha, beta = beta, sigma = sigma)
L         = likelihoodof(forward_kernel, record(y = y_data))
posterior = bayesupdate(L, prior)
`);
  const post = await ctx.getMeasure('posterior');
  assert.ok(post.fields && post.fields.alpha && post.fields.beta && post.fields.sigma,
    'posterior is a record measure with alpha/beta/sigma');
  assert.ok(post.logWeights, 'posterior atoms carry logWeights');

  const alphas = post.fields.alpha.samples;
  const betas  = post.fields.beta.samples;
  const sigmas = post.fields.sigma.samples;
  const lw     = post.logWeights;

  // Plan B: weighted moments against the NIG closed form.
  const aHat   = weightedMean(alphas, lw);
  const bHat   = weightedMean(betas,  lw);
  // E[sigma² | data] = b_n / (a_n − 1) = 5.3035 / 6 ≈ 0.8839.
  let sigma2Sum = 0, lse = -Infinity;
  for (let i = 0; i < lw.length; i++) if (lw[i] > lse) lse = lw[i];
  let den = 0;
  for (let i = 0; i < lw.length; i++) {
    const w = Math.exp(lw[i] - lse);
    sigma2Sum += w * sigmas[i] * sigmas[i];
    den += w;
  }
  const sigma2Hat = sigma2Sum / den;

  // Importance-sampling variance can be loose when the prior overlaps
  // the posterior modestly; allow a few % absolute tolerance on each
  // moment. n_eff sanity check below pins the overlap quality.
  assert.ok(Math.abs(aHat - 1.1355) < 0.20,
    'posterior E[α] = μ_n[1] ≈ 1.1355, got ' + aHat);
  assert.ok(Math.abs(bHat - 1.8739) < 0.20,
    'posterior E[β] = μ_n[2] ≈ 1.8739, got ' + bHat);
  assert.ok(Math.abs(sigma2Hat - 0.8839) < 0.20,
    'posterior E[σ²] = b_n/(a_n−1) ≈ 0.8839, got ' + sigma2Hat);

  // n_eff: the prior is moderately diffuse relative to the posterior
  // (3-σ scale on the coefficients), so a fair fraction of atoms
  // should overlap meaningfully.
  assert.ok(post.n_eff > SAMPLE_COUNT * 0.02,
    'n_eff > 2% of N (importance overlap), got ' + post.n_eff);
});

// =====================================================================
// Structural projection — spec §06 case-2 (the closed-form marginal).
// `pushfwd(fn(get(_, S)), M)` on an explicit named product (joint/record)
// is a MARGINALIZATION over the un-selected components. The engine rewrites
// it at classification time to the projected product (a `record` derivation,
// or an `alias` for a single-name selector), so sampling drops the
// marginalized fields and density scores Σ_{k∈S} logp_{M_k}
// closed-form (the dropped components integrate to 1). Non-projection f and
// non-named-product bases (positional iid + integer indices, jointchain)
// stay on the bijection-required `pushfwd` path.
// =====================================================================

test('structural projection: density is the closed-form marginal Σ_{k∈S} logp_k (§06 case-2)', async () => {
  const ctx = makeCtx(`
M = joint(a = Normal(0.0, 1.0), b = Normal(5.0, 1.0), c = Normal(-2.0, 1.0))
proj = pushfwd(fn(get(_, ["a", "c"])), M)
lp = logdensityof(proj, record(a = 0.5, c = -0.3))
`);
  // proj rewrites to the projected record — no bijection needed; b is gone.
  assert.equal(ctx.derivations.proj.kind, 'record');
  assert.deepEqual(Object.keys(ctx.derivations.proj.fields).sort(), ['a', 'c']);
  const lp = await ctx.getMeasure('lp');
  // logφ(0.5; 0,1) + logφ(−0.3; −2,1) — b marginalised (integrates to 1).
  const expected = normalLogpdf(0.5, 0, 1) + normalLogpdf(-0.3, -2, 1);
  assert.ok(Math.abs(lp.samples[0] - expected) < 1e-10,
    `projection marginal density: got ${lp.samples[0]}, expected ${expected}`);
});

test('structural projection: sampling has the selected marginal law (§06 case-2)', async () => {
  const ctx = makeCtx(`
M = joint(a = Normal(0.0, 1.0), b = Normal(5.0, 1.0), c = Normal(-2.0, 1.0))
proj = pushfwd(fn(get(_, ["a", "c"])), M)
`);
  const proj = await ctx.getMeasure('proj');
  assert.deepEqual(Object.keys(proj.fields).sort(), ['a', 'c'],
    'projection keeps only the selected fields (b marginalised out)');
  // M is a constructor, not a captured draw. Its marginal fixes the law,
  // not the random stream used to represent that law.
  const a = proj.fields.a.samples;
  const c = proj.fields.c.samples;
  assert.ok(Math.abs(unweightedMean(a)) < 0.06);
  assert.ok(Math.abs(unweightedMean(c) + 2) < 0.06);
  assert.ok(Math.abs(unweightedVar(a) - 1) < 0.08);
  assert.ok(Math.abs(unweightedVar(c) - 1) < 0.08);
  assert.ok(Math.abs(unweightedCov(a, c)) < 0.06);
});

test('structural projection: single-name selector is the bare component (alias), density exact (§06 case-2)', async () => {
  const ctx = makeCtx(`
M = joint(a = Normal(1.0, 0.5), b = Normal(5.0, 1.0))
pa = pushfwd(fn(get(_, "a")), M)
lp = logdensityof(pa, 1.3)
`);
  assert.equal(ctx.derivations.pa.kind, 'alias');
  const lp = await ctx.getMeasure('lp');
  const expected = normalLogpdf(1.3, 1.0, 0.5);
  assert.ok(Math.abs(lp.samples[0] - expected) < 1e-10,
    `single-field projection density: got ${lp.samples[0]}, expected ${expected}`);
});

test('structural projection: a non-projection f stays on the bijection-required pushfwd path', async () => {
  // `get(_, "a") + 1.0` is a genuine transform, not a pure projection — it
  // must NOT be rewritten to a record/alias, and density without a bijection
  // annotation refuses loudly (spec §06 case-3).
  const ctx = makeCtx(`
M = joint(a = Normal(0.0, 1.0), b = Normal(0.0, 1.0))
nu = pushfwd(fn(get(_, "a") + 1.0), M)
lp = logdensityof(nu, 1.2)
`);
  assert.equal(ctx.derivations.nu.kind, 'pushfwd');
  await assert.rejects(() => Promise.resolve(ctx.getMeasure('lp')),
    /requires a bijection annotation/,
    'a non-projection pushfwd density must refuse without a bijection');
});

// =====================================================================
// Structural projection over a RECORD-VALUED base — spec §06 case-2
// with the product structure one step away from the pushfwd.
//
// Three base shapes, one identity each:
//   - `joint(aa = …, bb = …)` — the plain named product, and a
//     single-element ARRAY selector `["aa"]` stays record-shaped (§07
//     subset selection) where the bare name `"aa"` does not (§07 element
//     access).
//   - `lawof(record(c = a, d = b))` — the total law of recorded variates
//     (§04 "Reification to measures"). A law pushed through a
//     deterministic map is the law of the mapped value, so the projection
//     is the law of the retained subrecord.
//   - a base whose product structure is NOT readable in the IR (a `joint`
//     behind a `normalize`). No closed form is claimed; sampling is the
//     exact projection of the base's own weighted atoms.
//
// Oracles are closed form, cross-checked against Distributions.jl:
// logpdf(Normal(0,1), 0.5) = −1.0439385332046727,
// logpdf(Exponential(rate=2), 0.5) = −0.3068528194400547,
// logpdf(Normal(1.5,2), 0.5) = −1.737085713764618,
// logpdf(Normal(2,1), 2.3) = −0.9639385332046727.
// =====================================================================

test('projection of a joint: a one-element array selector keeps the record shape', async () => {
  const ctx = makeCtx(`
M = joint(aa = Normal(0.0, 1.0), bb = Exponential(2.0))
pa = pushfwd(fn(get(_, ["aa"])), M)
pb = pushfwd(fn(get(_, ["bb"])), M)
lpa = logdensityof(pa, record(aa = 0.5))
lpb = logdensityof(pb, record(bb = 0.5))
`);
  assert.deepEqual(ctx.derivations.pa, { kind: 'record', fields: { aa: '__anon0' } });
  const pa = await ctx.getMeasure('pa');
  assert.deepEqual(Object.keys(pa.fields), ['aa'],
    'an array selector is §07 subset selection — the variate stays a record');
  const lpa = await ctx.getMeasure('lpa');
  assert.ok(Math.abs(lpa.samples[0] - normalLogpdf(0.5, 0, 1)) < 1e-12,
    `Normal marginal: got ${lpa.samples[0]}, expected ${normalLogpdf(0.5, 0, 1)}`);
  // Exponential(rate) per §08: logpdf = log(rate) − rate·x.
  const expLp = Math.log(2) - 2 * 0.5;
  const lpb = await ctx.getMeasure('lpb');
  assert.ok(Math.abs(lpb.samples[0] - expLp) < 1e-12,
    `Exponential marginal: got ${lpb.samples[0]}, expected ${expLp}`);
  // Sampled marginal moments: Normal(0,1) and Exponential(rate=2)
  // (mean 1/2, var 1/4). 3σ at N = 8192 is ~0.033 for the Normal mean.
  const pb = await ctx.getMeasure('pb');
  assert.ok(Math.abs(weightedMean(pa.fields.aa.samples, pa.logWeights)) < 0.04);
  assert.ok(Math.abs(weightedVar(pa.fields.aa.samples, pa.logWeights) - 1) < 0.06);
  assert.ok(Math.abs(weightedMean(pb.fields.bb.samples, pb.logWeights) - 0.5) < 0.02);
  assert.ok(Math.abs(weightedVar(pb.fields.bb.samples, pb.logWeights) - 0.25) < 0.03);
});

test('projection of a record law is the law of the retained subrecord (§04, §06 case-2)', async () => {
  const ctx = makeCtx(`
a ~ Normal(1.5, 2.0)
b ~ Exponential(2.0)
R = lawof(record(c = a, d = b))
pc = pushfwd(fn(get(_, ["c"])), R)
bare = pushfwd(fn(get(_, "c")), R)
lpc = logdensityof(pc, record(c = 0.5))
lbare = logdensityof(bare, 0.5)
`);
  // The projection resolves to the retained draw itself, so the marginal
  // scores against that binding's own law with no bijection in sight.
  assert.deepEqual(ctx.derivations.pc, { kind: 'record', fields: { c: 'a' } });
  assert.deepEqual(ctx.derivations.bare, { kind: 'alias', from: 'a' });
  const expected = normalLogpdf(0.5, 1.5, 2.0);   // −1.737085713764618
  for (const nm of ['lpc', 'lbare']) {
    const lp = await ctx.getMeasure(nm);
    assert.ok(Math.abs(lp.samples[0] - expected) < 1e-12,
      `${nm}: got ${lp.samples[0]}, expected ${expected}`);
  }
  const pc = await ctx.getMeasure('pc');
  assert.deepEqual(Object.keys(pc.fields), ['c'], 'the d column is dropped');
  assert.ok(Math.abs(weightedMean(pc.fields.c.samples, pc.logWeights) - 1.5) < 0.08);
  assert.ok(Math.abs(weightedVar(pc.fields.c.samples, pc.logWeights) - 4) < 0.25);
});

test('projection descends a nested path (§07 `r.a` ≡ `get(r, "a")`)', async () => {
  // §07's ARRAY selector is subset selection WITHIN one record, so
  // `get(_, ["a", "x"])` names two fields of the same record and is NOT a
  // path into `a`. A path is spelled as nested element accesses, in either
  // the `get` or the dot form; both must reach the same closed form.
  for (const f of ['fn(get(get(_, "a"), "x"))', 'fn(_.a.x)']) {
    const ctx = makeCtx(`
M = joint(a = joint(x = Normal(2.0, 1.0), y = Normal(-4.0, 1.0)), b = Exponential(2.0))
px = pushfwd(${f}, M)
lp = logdensityof(px, 2.3)
`);
    assert.equal(ctx.derivations.px.kind, 'alias', `${f} → the inner component`);
    const lp = await ctx.getMeasure('lp');
    const expected = normalLogpdf(2.3, 2.0, 1.0);   // −0.9639385332046727
    assert.ok(Math.abs(lp.samples[0] - expected) < 1e-12,
      `${f}: got ${lp.samples[0]}, expected ${expected}`);
    const px = await ctx.getMeasure('px');
    assert.ok(Math.abs(weightedMean(px.samples, px.logWeights) - 2.0) < 0.04);
  }
});

test('projection of a same-level subset keeps a whole sub-record (§06 case-2)', async () => {
  // `get(_, ["a"])` over a record of records selects the sub-record whole,
  // and its density is the sub-record's own product — y is NOT marginalised
  // (it is inside the selected field), b is.
  const ctx = makeCtx(`
M = joint(a = joint(x = Normal(0.0, 1.0), y = Normal(3.0, 1.0)), b = Exponential(2.0))
pa = pushfwd(fn(get(_, ["a"])), M)
lp = logdensityof(pa, record(a = record(x = 0.5, y = 3.1)))
`);
  assert.equal(ctx.derivations.pa.kind, 'record');
  assert.deepEqual(Object.keys(ctx.derivations.pa.fields), ['a']);
  const lp = await ctx.getMeasure('lp');
  const expected = normalLogpdf(0.5, 0, 1) + normalLogpdf(3.1, 3, 1);
  assert.ok(Math.abs(lp.samples[0] - expected) < 1e-12,
    `nested sub-record marginal: got ${lp.samples[0]}, expected ${expected}`);
});

test('projection of a base with no readable product structure still samples', async () => {
  // `normalize(joint(…))` hides the product from the classifier, so this
  // stays a `pushfwd` derivation. Sampling is exact anyway: the base is N
  // weighted atoms of a record, and the projection drops columns and keeps
  // every weight. Density has no closed form on this path and §06 case-2
  // lets the engine refuse rather than estimate.
  const ctx = makeCtx(`
M = normalize(joint(aa = Normal(1.5, 2.0), bb = Exponential(2.0)))
pa = pushfwd(fn(get(_, ["aa"])), M)
bare = pushfwd(fn(get(_, "aa")), M)
`);
  assert.equal(ctx.derivations.pa.kind, 'pushfwd');
  const pa = await ctx.getMeasure('pa');
  assert.deepEqual(Object.keys(pa.fields), ['aa'], 'the bb column is dropped');
  assert.ok(Math.abs(weightedMean(pa.fields.aa.samples, pa.logWeights) - 1.5) < 0.08,
    'the aa marginal is Normal(1.5, 2)');
  assert.ok(Math.abs(weightedVar(pa.fields.aa.samples, pa.logWeights) - 4) < 0.25);
  // The bare-name spelling is element access, so the variate is the column.
  const bare = await ctx.getMeasure('bare');
  assert.ok(bare.samples && !bare.fields, 'a bare name yields the field itself');
  assert.ok(Math.abs(weightedMean(bare.samples, bare.logWeights) - 1.5) < 0.08);
});

test('projection of an unreadable base descends a nested path too', async () => {
  const ctx = makeCtx(`
M = normalize(joint(a = joint(x = Normal(2.0, 1.0), y = Normal(-4.0, 1.0)),
                    b = Exponential(2.0)))
px = pushfwd(fn(_.a.x), M)
sub = pushfwd(fn(get(get(_, "a"), ["x"])), M)
`);
  assert.equal(ctx.derivations.px.kind, 'pushfwd');
  const px = await ctx.getMeasure('px');
  assert.ok(Math.abs(weightedMean(px.samples, px.logWeights) - 2.0) < 0.04);
  const sub = await ctx.getMeasure('sub');
  assert.deepEqual(Object.keys(sub.fields), ['x']);
  assert.ok(Math.abs(weightedMean(sub.fields.x.samples, sub.logWeights) - 2.0) < 0.04);
});

test('a nested path through a non-record field is not a projection', async () => {
  // Both halves of the path walk have to give up: `a` is a scalar component,
  // so there is no sub-record to descend into, and `zz` is not a field at
  // all. Neither may be rewritten, and neither may be taken as a column
  // projection.
  for (const f of ['fn(_.a.x)', 'fn(_.zz.x)']) {
    const ctx = makeCtx(`
M = joint(a = Normal(0.0, 1.0), b = Exponential(2.0))
nu = pushfwd(${f}, M)
`);
    assert.equal(ctx.derivations.nu.kind, 'pushfwd', `${f} stays a pushfwd`);
    await assert.rejects(() => Promise.resolve(ctx.getMeasure('nu')), undefined,
      `${f} must not silently produce a measure`);
  }
});

test('a mid-path subset selector is not a projection (§07 selects within one record)', async () => {
  // `get(get(_, ["a", "b"]), "x")` would select "x" from TWO sub-records at
  // once, which §07's subset selection does not mean. It must not be
  // rewritten, and it must not be taken as a column projection either.
  const ctx = makeCtx(`
M = joint(a = joint(x = Normal(0.0, 1.0)), b = joint(x = Normal(5.0, 1.0)))
nu = pushfwd(fn(get(get(_, ["a", "b"]), "x")), M)
`);
  assert.equal(ctx.derivations.nu.kind, 'pushfwd');
  await assert.rejects(() => Promise.resolve(ctx.getMeasure('nu')),
    /non-scalar per-atom result/,
    'a mid-path subset selector reaches the generic evaluator and fails there');
});

test('projection of a shared-ancestor record law marginalises the shared ancestor', async () => {
  // §04 preserves the shared t inside one reified law. Projecting aa then
  // integrates t out: aa = t + ε with independent unit-variance Normals,
  // so its marginal is Normal(0, √2). A raw joint of Normal(t,1) measures
  // would instead be conditional on t's current value (§06).
  const source = `
t ~ Normal(0.0, 1.0)
aa ~ Normal(t, 1.0)
bb ~ Normal(t, 1.0)
mm = lawof(record(aa = aa, bb = bb))
pa = pushfwd(fn(get(_, ["aa"])), mm)
lp = logdensityof(pa, record(aa = 0.5))
`;
  assert.deepEqual(processSource(source).diagnostics.filter((d: any) => d.severity === 'error'), []);
  const ctx = makeCtx(source);
  const pa = await ctx.getMeasure('pa');
  assert.deepEqual(Object.keys(pa.fields), ['aa']);
  const lp = await ctx.getMeasure('lp');
  const expected = normalLogpdf(0.5, 0, Math.sqrt(2));  // −1.3280121234846453
  assert.ok(Math.abs(lp.samples[0] - expected) < 1e-10,
    `shared-ancestor marginal: got ${lp.samples[0]}, expected ${expected}`);
  assert.ok(Math.abs(weightedMean(pa.fields.aa.samples, pa.logWeights)) < 0.06);
  assert.ok(Math.abs(weightedVar(pa.fields.aa.samples, pa.logWeights) - 2) < 0.12);
});

// =====================================================================
// A structural projection carries the DROPPED components' mass
// =====================================================================
//
// §06's `pushfwd` entry is mass-preserving — "(f_* M)(Y) = M(f^{-1}(Y))" —
// so for a product measure and a coordinate projection
// (π₁* M)(A) = M(A × Ω₂) = M₁(A)·M₂(Ω₂). The dropped components contribute
// the scalar factor Z_dropped = ∏ₖ totalmass(Mₖ), which is 1 only when every
// dropped component is a probability measure.
//
// Oracles are closed form, cross-checked against Distributions.jl:
// logpdf(Normal(0,1), 0.5)            = −1.0439385332046727
//   + log 3                           =  0.05467375546343711
//   + log 15                          =  1.6641116678975374
//   + log 8                           =  1.035503008475163
// logpdf(Normal(2,1), 2.3) + log 12   =  1.5209681165833278
// =====================================================================

const LOGPHI_HALF = -1.0439385332046727;

test('projection: a dropped weighted component scales the marginal by its mass', async () => {
  const ctx = makeCtx(`
M = joint(aa = Normal(0.0, 1.0), bb = weighted(3.0, Normal(0.0, 1.0)))
A = pushfwd(fn(get(_, ["aa"])), M)
lp = logdensityof(A, record(aa = 0.5))
tm = totalmass(A)
`);
  // §06's mass factor rides on `weighted`, the existing scalar-mass carrier.
  assert.equal(ctx.derivations.A.kind, 'weighted');
  assert.ok(Math.abs(ctx.derivations.A.logShift - Math.log(3)) < 1e-15);
  const lp = await ctx.getMeasure('lp');
  assert.ok(Math.abs(lp.samples[0] - 0.05467375546343711) < 1e-12,
    `dropped-mass marginal density: got ${lp.samples[0]}, expected 0.05467375546343711`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 3) < 1e-12,
    `dropped-mass marginal totalmass: got ${tm.samples[0]}, expected 3`);
});

test('projection: a bare-name selector wraps the component binding directly', async () => {
  // An `alias` marginal already names a binding, so no synthetic one is made.
  const ctx = makeCtx(`
M = joint(aa = Normal(0.0, 1.0), bb = weighted(3.0, Normal(0.0, 1.0)))
A = pushfwd(fn(get(_, "aa")), M)
lp = logdensityof(A, 0.5)
tm = totalmass(A)
`);
  assert.equal(ctx.derivations.A.kind, 'weighted');
  assert.equal(ctx.derivations.A.from, '__anon0');
  const lp = await ctx.getMeasure('lp');
  assert.ok(Math.abs(lp.samples[0] - 0.05467375546343711) < 1e-12,
    `bare-selector marginal density: got ${lp.samples[0]}`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 3) < 1e-12, `bare-selector totalmass: got ${tm.samples[0]}`);
});

test('projection: the KEPT component\'s own weight multiplies the dropped factor', async () => {
  const ctx = makeCtx(`
M = joint(aa = weighted(5.0, Normal(0.0, 1.0)), bb = weighted(3.0, Normal(0.0, 1.0)))
A = pushfwd(fn(get(_, ["aa"])), M)
lp = logdensityof(A, record(aa = 0.5))
tm = totalmass(A)
`);
  const lp = await ctx.getMeasure('lp');
  assert.ok(Math.abs(lp.samples[0] - 1.6641116678975374) < 1e-12,
    `both-weighted marginal density: got ${lp.samples[0]}, expected 1.6641116678975374`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 15) < 1e-11,
    `both-weighted totalmass: got ${tm.samples[0]}, expected 15`);
});

test('projection: a dropped iid of an unnormalised inner measure contributes Z^n', async () => {
  // totalmass(iid(weighted(2, Normal), 3)) = 2³ = 8.
  const ctx = makeCtx(`
M = joint(aa = Normal(0.0, 1.0), bb = iid(weighted(2.0, Normal(0.0, 1.0)), 3))
A = pushfwd(fn(get(_, ["aa"])), M)
lp = logdensityof(A, record(aa = 0.5))
tm = totalmass(A)
`);
  assert.ok(Math.abs(ctx.derivations.A.logShift - Math.log(8)) < 1e-14);
  const lp = await ctx.getMeasure('lp');
  assert.ok(Math.abs(lp.samples[0] - 1.035503008475163) < 1e-12,
    `dropped-iid marginal density: got ${lp.samples[0]}, expected 1.035503008475163`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 8) < 1e-11,
    `dropped-iid totalmass: got ${tm.samples[0]}, expected 8`);
});

test('projection: a nested path drops the siblings at EVERY level', async () => {
  // `_.a.x` keeps x, dropping y (mass 4) inside `a` and b (mass 3) outside:
  // Z = 12.
  const ctx = makeCtx(`
M = joint(a = joint(x = Normal(2.0, 1.0), y = weighted(4.0, Normal(0.0, 1.0))),
          b = weighted(3.0, Normal(0.0, 1.0)))
A = pushfwd(fn(_.a.x), M)
lp = logdensityof(A, 2.3)
tm = totalmass(A)
`);
  assert.ok(Math.abs(ctx.derivations.A.logShift - Math.log(12)) < 1e-14);
  const lp = await ctx.getMeasure('lp');
  assert.ok(Math.abs(lp.samples[0] - 1.5209681165833278) < 1e-12,
    `nested-path marginal density: got ${lp.samples[0]}, expected 1.5209681165833278`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 12) < 1e-11,
    `nested-path totalmass: got ${tm.samples[0]}, expected 12`);
});

test('projection: a probability-only base keeps its unwrapped marginal', async () => {
  // Z = 1, so `weighted(1, M) ≡ M` and the derivation is the bare marginal.
  const ctx = makeCtx(`
M = joint(aa = Normal(0.0, 1.0), bb = iid(Normal(0.0, 1.0), 3))
A = pushfwd(fn(get(_, ["aa"])), M)
lp = logdensityof(A, record(aa = 0.5))
tm = totalmass(A)
`);
  assert.deepEqual(ctx.derivations.A, { kind: 'record', fields: { aa: '__anon0' } });
  const lp = await ctx.getMeasure('lp');
  assert.ok(Math.abs(lp.samples[0] - LOGPHI_HALF) < 1e-12,
    `probability-base marginal density: got ${lp.samples[0]}, expected ${LOGPHI_HALF}`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 1) < 1e-12, `probability-base totalmass: got ${tm.samples[0]}`);
});

test('projection: an uncertified dropped mass refuses on both routes', async () => {
  // A truncation's mass is the CDF difference over the interval, and eleven
  // registered continuous kernels have no CDF row — VonMises among them — so
  // the factor has no closed form. A marginal wrong by an unknown factor is
  // worse than no marginal, so both dispatch points refuse. (A truncated
  // Normal is certified instead; see the CDF-difference tests below.)
  const ctx = makeCtx(`
M = joint(aa = Normal(0.0, 1.0),
          bb = iid(truncate(weighted(2.0, VonMises(0.0, 1.0)), interval(-1.0, 1.0)), 2))
A = pushfwd(fn(get(_, ["aa"])), M)
lp = logdensityof(A, record(aa = 0.5))
`);
  assert.equal(ctx.derivations.A.kind, 'record');
  const isLimitation = (e: any) => e.code === 'ENGINE_LIMITATION'
    && /uncertified mass/.test(e.message);
  await assert.rejects(() => Promise.resolve(ctx.getMeasure('A')), isLimitation,
    'sampling an uncertified-mass projection must refuse');
  await assert.rejects(() => Promise.resolve(ctx.getMeasure('lp')), isLimitation,
    'scoring an uncertified-mass projection must refuse');
});

test('projection: the sampled marginal carries the dropped mass on its atoms', async () => {
  // The empirical projection needs no integration: the atoms are the base's
  // own, and the mass factor rides on the log-weights, so the total mass is
  // log 3 and the importance-weighted mean is still the kept component's.
  const ctx = makeCtx(`
M = joint(aa = Normal(1.5, 2.0), bb = weighted(3.0, Normal(0.0, 1.0)))
A = pushfwd(fn(get(_, ["aa"])), M)
`);
  const A = await ctx.getMeasure('A');
  assert.ok(Math.abs(A.logTotalmass - Math.log(3)) < 1e-12,
    `sampled marginal logTotalmass: got ${A.logTotalmass}, expected ${Math.log(3)}`);
  assert.deepEqual(Object.keys(A.fields), ['aa']);
  assert.ok(Math.abs(weightedMean(A.fields.aa.samples, A.logWeights) - 1.5) < 0.09);
  assert.ok(Math.abs(weightedVar(A.fields.aa.samples, A.logWeights) - 4) < 0.25);
});

// =====================================================================
// Structural projection, continued: a dropped truncation's exact mass, and
// the two product bases the named-`joint` detector does not reach.
//
// Oracle literals. Phi(1) - Phi(-1) = 0.6826894921370861 and
// logpdf(Normal(0,1), x) for x = 0.5, 0.25, 0.0 are
// -1.0439385332046727, -0.9501885332046728 and -0.9189385332046727, all from
// Distributions.jl. Every expected value below is written as a closed-form
// expression over those, never taken from the engine.
// =====================================================================

const PHI_BAND = 0.6826894921370861;     // cdf(Normal(),1) - cdf(Normal(),-1)
const LOGPDF_HALF = -1.0439385332046727; // logpdf(Normal(0,1), 0.5)
const LOGPDF_QUARTER = -0.9501885332046728;
const LOGPDF_ZERO = -0.9189385332046727;

test('projection: a dropped truncate carries its exact CDF-difference mass', async () => {
  // §06 "Support restriction": nu(A) = M(A ∩ S), so mass(truncate(M, S)) is
  // M(S) — here Phi(1) - Phi(-1), NOT 1 and NOT the sampler's accept rate.
  const ctx = makeCtx(`
M = joint(aa = Normal(0.0, 1.0), bb = truncate(Normal(0.0, 1.0), interval(-1.0, 1.0)))
A = pushfwd(fn(get(_, ["aa"])), M)
lp = logdensityof(A, record(aa = 0.5))
tm = totalmass(A)
`);
  const lp = await ctx.getMeasure('lp');
  const wantLp = LOGPDF_HALF + Math.log(PHI_BAND);
  assert.ok(Math.abs(lp.samples[0] - wantLp) < 1e-12,
    `truncate-dropped marginal density: got ${lp.samples[0]}, expected ${wantLp}`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - PHI_BAND) < 1e-12,
    `truncate-dropped marginal totalmass: got ${tm.samples[0]}, expected ${PHI_BAND}`);
});

test('projection: a constant weight under the dropped truncate multiplies its mass', async () => {
  // Restricting the support does not touch the weight, so
  // mass(truncate(weighted(2, M), S)) = 2 * M(S).
  const ctx = makeCtx(`
M = joint(aa = Normal(0.0, 1.0),
          bb = truncate(weighted(2.0, Normal(0.0, 1.0)), interval(-1.0, 1.0)))
A = pushfwd(fn(get(_, ["aa"])), M)
lp = logdensityof(A, record(aa = 0.5))
tm = totalmass(A)
`);
  const lp = await ctx.getMeasure('lp');
  const wantLp = LOGPDF_HALF + Math.log(2 * PHI_BAND);
  assert.ok(Math.abs(lp.samples[0] - wantLp) < 1e-12,
    `weighted-truncate marginal density: got ${lp.samples[0]}, expected ${wantLp}`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 2 * PHI_BAND) < 1e-12,
    `weighted-truncate marginal totalmass: got ${tm.samples[0]}, expected ${2 * PHI_BAND}`);
});

test('projection: the truncate certificate leaves the normalize lowering alone', async () => {
  // `closedFormLogTotalmass`'s truncate arm is opt-in, so a normalize over a
  // truncation keeps its massFrom route: the mass is still a runtime
  // resolution, not a rewrite-time logweighted shift.
  const ctx = makeCtx(`
B = normalize(truncate(Normal(0.0, 1.0), interval(-1.0, 1.0)))
lp = logdensityof(B, 0.5)
`);
  const ir = require('../derivations.ts').expandMeasureIR(
    'B', ctx.derivations, undefined, ctx.bindings);
  assert.equal(ir.op, 'normalize');
  assert.ok(ir.massFrom, 'normalize over a truncate keeps its massFrom spec');
  // The value is still right: the normalized truncated Normal at 0.5.
  const lp = await ctx.getMeasure('lp');
  const wantLp = LOGPDF_HALF - Math.log(PHI_BAND);
  assert.ok(Math.abs(lp.samples[0] - wantLp) < 1e-6,
    `normalized truncate density: got ${lp.samples[0]}, expected ${wantLp}`);
});

test('projection: a positional iid keeping one coordinate contributes Z^(n-1)', async () => {
  // §06 case 2: "projections onto whole factors of independent joint or iid
  // products … Omitted factors contribute their total masses." Keeping
  // coordinate 1 of iid(weighted(2, Normal), 3) leaves 2^2 on the marginal,
  // whose own mass is 2, so the density carries 3 log 2 and the mass is 8.
  const ctx = makeCtx(`
M = iid(weighted(2.0, Normal(0.0, 1.0)), 3)
A = pushfwd(fn(get(_, 1)), M)
lp = logdensityof(A, 0.5)
tm = totalmass(A)
`);
  assert.equal(ctx.derivations.A.kind, 'weighted');
  assert.ok(Math.abs(ctx.derivations.A.logShift - 2 * Math.log(2)) < 1e-15);
  const lp = await ctx.getMeasure('lp');
  const wantLp = LOGPDF_HALF + 3 * Math.log(2);
  assert.ok(Math.abs(lp.samples[0] - wantLp) < 1e-12,
    `iid coordinate marginal density: got ${lp.samples[0]}, expected ${wantLp}`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 8) < 1e-11,
    `iid coordinate marginal totalmass: got ${tm.samples[0]}, expected 8`);
});

test('projection: a positional iid keeping two coordinates is iid over the same inner', async () => {
  // The coordinates are identically distributed, so which two the selector
  // names does not matter: the marginal is iid(M, 2) scaled by Z^2.
  const ctx = makeCtx(`
M = iid(weighted(3.0, Normal(0.0, 1.0)), 4)
A = pushfwd(fn(get(_, [2, 4])), M)
lp = logdensityof(A, [0.5, 0.25])
tm = totalmass(A)
`);
  const lp = await ctx.getMeasure('lp');
  const wantLp = LOGPDF_HALF + LOGPDF_QUARTER + 4 * Math.log(3);
  assert.ok(Math.abs(lp.samples[0] - wantLp) < 1e-12,
    `iid two-coordinate marginal density: got ${lp.samples[0]}, expected ${wantLp}`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 81) < 1e-10,
    `iid two-coordinate marginal totalmass: got ${tm.samples[0]}, expected 81`);
});

test('projection: a probability-only iid base keeps a mass-1 marginal', async () => {
  const ctx = makeCtx(`
M = iid(Normal(0.0, 1.0), 4)
A = pushfwd(fn(get(_, [1, 2])), M)
lp = logdensityof(A, [0.5, 0.25])
tm = totalmass(A)
`);
  assert.deepEqual(ctx.derivations.A, { kind: 'iid', from: ctx.derivations.M.from, dims: [2] });
  const lp = await ctx.getMeasure('lp');
  const wantLp = LOGPDF_HALF + LOGPDF_QUARTER;
  assert.ok(Math.abs(lp.samples[0] - wantLp) < 1e-12,
    `iid probability marginal density: got ${lp.samples[0]}, expected ${wantLp}`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 1) < 1e-12);
});

test('projection: an uncertified iid coordinate refuses rather than answers', async () => {
  const ctx = makeCtx(`
M = iid(truncate(VonMises(0.0, 1.0), interval(-1.0, 1.0)), 3)
A = pushfwd(fn(get(_, 1)), M)
`);
  await assert.rejects(() => Promise.resolve(ctx.getMeasure('A')),
    (e: any) => e.code === 'ENGINE_LIMITATION' && /uncertified mass/.test(e.message));
});

test('projection: a jointchain prefix keeps the base and carries the dropped transition', async () => {
  // §06 jointchain density is p(a)*p(b|a), so integrating b out leaves
  // p(a) * totalmass(K(a)) = 3 p(a) for an unnormalized transition.
  const ctx = makeCtx(`
Kbb1(r) = weighted(3.0, Normal(r.aa, 1.0))
M = jointchain(aa = Normal(0.0, 1.0), bb = Kbb1)
A = pushfwd(fn(get(_, "aa")), M)
lp = logdensityof(A, 0.5)
tm = totalmass(A)
`);
  assert.equal(ctx.derivations.A.kind, 'weighted');
  const lp = await ctx.getMeasure('lp');
  const wantLp = LOGPDF_HALF + Math.log(3);
  assert.ok(Math.abs(lp.samples[0] - wantLp) < 1e-12,
    `chain prefix marginal density: got ${lp.samples[0]}, expected ${wantLp}`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 3) < 1e-11,
    `chain prefix marginal totalmass: got ${tm.samples[0]}, expected 3`);
});

test('projection: a positional jointchain prefix takes the same rule', async () => {
  const ctx = makeCtx(`
M = jointchain(Normal(0.0, 1.0), fn(weighted(3.0, Normal(_, 1.0))))
A = pushfwd(fn(get(_, 1)), M)
lp = logdensityof(A, 0.5)
`);
  const lp = await ctx.getMeasure('lp');
  const wantLp = LOGPDF_HALF + Math.log(3);
  assert.ok(Math.abs(lp.samples[0] - wantLp) < 1e-12,
    `positional chain prefix density: got ${lp.samples[0]}, expected ${wantLp}`);
});

test('projection: a two-step jointchain prefix over normalized transitions scores', async () => {
  // Keeping (aa, bb) of a three-step chain drops a normalized transition, so
  // the marginal is the two-step chain itself: p(aa) * p(bb|aa).
  const ctx = makeCtx(`
Kbb2(r) = Normal(r.aa, 1.0)
M = jointchain(aa = Normal(0.0, 1.0), bb = Kbb2, cc = fn(Normal(0.0, 1.0)))
A = pushfwd(fn(get(_, ["aa", "bb"])), M)
lp = logdensityof(A, record(aa = 0.5, bb = 0.5))
tm = totalmass(A)
`);
  assert.equal(ctx.derivations.A.kind, 'jointchain');
  assert.deepEqual(ctx.derivations.A.labels, ['aa', 'bb']);
  const lp = await ctx.getMeasure('lp');
  const wantLp = LOGPDF_HALF + LOGPDF_ZERO;   // bb | aa = 0.5 evaluated at 0.5
  assert.ok(Math.abs(lp.samples[0] - wantLp) < 1e-12,
    `two-step chain prefix density: got ${lp.samples[0]}, expected ${wantLp}`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 1) < 1e-12);
});

test('projection: a two-step chain prefix carries an unnormalized dropped factor', async () => {
  // Dropping `cc` leaves totalmass(K_cc) = 3 on the retained two-step prefix,
  // so the marginal is 3 * p(aa) * p(bb|aa). This refused while the chain had
  // no working carrier for a scalar mass; both carriers are fixed now.
  const ctx = makeCtx(`
Kbb3(r) = Normal(r.aa, 1.0)
M = jointchain(aa = Normal(0.0, 1.0), bb = Kbb3,
               cc = fn(weighted(3.0, Normal(0.0, 1.0))))
A = pushfwd(fn(get(_, ["aa", "bb"])), M)
lp = logdensityof(A, record(aa = 0.5, bb = 0.5))
tm = totalmass(A)
`);
  assert.equal(ctx.derivations.A.kind, 'weighted');
  const lp = await ctx.getMeasure('lp');
  assert.ok(Math.abs(lp.samples[0] - CHAIN_W3_DENSITY) < 1e-12,
    `two-step prefix with a dropped factor: got ${lp.samples[0]}, `
    + `expected ${CHAIN_W3_DENSITY}`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 3) < 1e-11,
    `two-step prefix totalmass: got ${tm.samples[0]}, expected 3`);
});

test('projection: a chain transition whose mass moves with the variate refuses', async () => {
  // mass(K(a)) = a is not a scalar factor, so the marginal is not
  // Z * p(a) at all. The certificate reads the kernel body, where `a` is an
  // unresolvable local ref, and declines.
  const ctx = makeCtx(`
Kbb4(r) = weighted(r.aa, Normal(0.0, 1.0))
M = jointchain(aa = Exponential(1.0), bb = Kbb4)
A = pushfwd(fn(get(_, "aa")), M)
`);
  await assert.rejects(() => Promise.resolve(ctx.getMeasure('A')),
    (e: any) => e.code === 'ENGINE_LIMITATION' && /uncertified mass/.test(e.message));
});

test('projection: a dropped chain PREFIX is not closed form and keeps the general path', async () => {
  // Integrating out an early step leaves a genuine integral over its variate,
  // which §06 sends to the composed-measure rules. No rewrite, so the density
  // keeps demanding a bijection annotation.
  const ctx = makeCtx(`
Kbb5(r) = Normal(r.aa, 1.0)
M = jointchain(aa = Normal(0.0, 1.0), bb = Kbb5)
A = pushfwd(fn(get(_, "bb")), M)
`);
  assert.equal(ctx.derivations.A.kind, 'pushfwd');
});

test('projection: a one-name keyword chain selector keeps a one-field record', async () => {
  // `get(_, ["aa"])` is subset selection, so the marginal is a record over the
  // base step, where `get(_, "aa")` gives the step's own value.
  const ctx = makeCtx(`
Kbb6(r) = weighted(3.0, Normal(r.aa, 1.0))
M = jointchain(aa = Normal(0.0, 1.0), bb = Kbb6)
A = pushfwd(fn(get(_, ["aa"])), M)
lp = logdensityof(A, record(aa = 0.5))
tm = totalmass(A)
`);
  const lp = await ctx.getMeasure('lp');
  const wantLp = LOGPDF_HALF + Math.log(3);
  assert.ok(Math.abs(lp.samples[0] - wantLp) < 1e-12,
    `record-selector chain prefix density: got ${lp.samples[0]}, expected ${wantLp}`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 3) < 1e-11);
});

test('projection: a one-element index selector on a positional chain declines', async () => {
  // The marginal would be a one-element tuple, which this rewrite has no
  // derivation for, so the projection keeps the general pushfwd path.
  const ctx = makeCtx(`
M = jointchain(Normal(0.0, 1.0), fn(Normal(_, 1.0)))
A = pushfwd(fn(get(_, [1])), M)
`);
  assert.equal(ctx.derivations.A.kind, 'pushfwd');
});

test('projection: a name selector over an iid base names no coordinate', async () => {
  // An iid's factors are indexed, so a field name selects nothing here.
  const ctx = makeCtx(`
M = iid(Normal(0.0, 1.0), 3)
A = pushfwd(fn(get(_, "aa")), M)
`);
  assert.equal(ctx.derivations.A.kind, 'pushfwd');
});

test('projection: a dropped pushfwd component contributes its base mass', async () => {
  // §06 pushfwd is mass-preserving, so the image of the whole space carries
  // the base's mass whatever the forward map is: 2 here.
  const ctx = makeCtx(`
M = joint(aa = Normal(0.0, 1.0),
          bb = pushfwd(fn(exp(_)), weighted(2.0, Normal(0.0, 1.0))))
A = pushfwd(fn(get(_, ["aa"])), M)
lp = logdensityof(A, record(aa = 0.5))
tm = totalmass(A)
`);
  assert.equal(ctx.derivations.A.kind, 'weighted');
  assert.ok(Math.abs(ctx.derivations.A.logShift - Math.log(2)) < 1e-15);
  const lp = await ctx.getMeasure('lp');
  const wantLp = LOGPDF_HALF + Math.log(2);
  assert.ok(Math.abs(lp.samples[0] - wantLp) < 1e-12,
    `pushfwd-dropped marginal density: got ${lp.samples[0]}, expected ${wantLp}`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 2) < 1e-11,
    `pushfwd-dropped marginal totalmass: got ${tm.samples[0]}, expected 2`);
});

test('projection: a projection OF a projection keeps the general path', async () => {
  // The inner marginal still owes 2^2 when the outer projection is lowered, so
  // reading its structure would build a marginal low by that factor. The outer
  // projection stays a pushfwd rather than answering low.
  const ctx = makeCtx(`
M = iid(weighted(2.0, Normal(0.0, 1.0)), 4)
B = pushfwd(fn(get(_, [1, 2])), M)
A = pushfwd(fn(get(_, 1)), B)
`);
  assert.equal(ctx.derivations.A.kind, 'pushfwd');
  assert.equal(ctx.derivations.B.kind, 'weighted');
});

// =====================================================================
// Product mass over DEPENDENT factors.
//
// A `jointchain` kernel step, and a field of a shared-ancestor record law, are
// materialised from their ancestors' atoms and inherit those ancestors'
// weighting events, so summing the factors' masses counted a weighted ancestor
// once per descendant.
//
// Oracle literals from Distributions.jl: logpdf(Normal(0,1), 0.5) =
// -1.0439385332046727 and logpdf(Normal(0.5,1), 0.5) = -0.9189385332046728, so
// the two-variate chain density at (0.5, 0.5) is log w + their sum.
// =====================================================================

const CHAIN_W3_DENSITY = -0.8642647777412357;    // log 3 + the two logpdfs
const CHAIN_W2W5_DENSITY = 0.33970802658470045;  // log 10 + the two logpdfs

test('chain mass: a weighted base is counted once, not once per step', async () => {
  // Exact: the double integral of 3 p(a) p(b|a) over both variates is 3. The
  // engine reported 8.999999999999993.
  const ctx = makeCtx(`
Kbb7(r) = Normal(r.aa, 1.0)
A = jointchain(aa = weighted(3.0, Normal(0.0, 1.0)), bb = Kbb7)
lp = logdensityof(A, record(aa = 0.5, bb = 0.5))
tm = totalmass(A)
`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 3) < 1e-11,
    `weighted-base chain totalmass: got ${tm.samples[0]}, expected 3`);
  const lp = await ctx.getMeasure('lp');
  assert.ok(Math.abs(lp.samples[0] - CHAIN_W3_DENSITY) < 1e-12,
    `weighted-base chain density: got ${lp.samples[0]}, expected ${CHAIN_W3_DENSITY}`);
});

test('chain mass: a weighted TRANSITION multiplies the base rather than doubling it', async () => {
  // The transition's own weight is a FRESH event and the base's an inherited
  // one, so the product is 2 * 5. The engine reported 20.000000000000007.
  const ctx = makeCtx(`
Kbb8(r) = weighted(5.0, Normal(r.aa, 1.0))
A = jointchain(aa = weighted(2.0, Normal(0.0, 1.0)), bb = Kbb8)
lp = logdensityof(A, record(aa = 0.5, bb = 0.5))
tm = totalmass(A)
`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 10) < 1e-10,
    `two-weight chain totalmass: got ${tm.samples[0]}, expected 10`);
  const lp = await ctx.getMeasure('lp');
  assert.ok(Math.abs(lp.samples[0] - CHAIN_W2W5_DENSITY) < 1e-12,
    `two-weight chain density: got ${lp.samples[0]}, expected ${CHAIN_W2W5_DENSITY}`);
});

test('chain mass: a truncate base reaches the product through the residue', async () => {
  // A truncation keeps uniform weights and records its accept rate on
  // logTotalmass, so it has no weighting event to share and arrives as the
  // factor's residue instead.
  const ctx = makeCtx(`
Kbb9(r) = Normal(r.aa, 1.0)
A = jointchain(aa = truncate(Normal(0.0, 1.0), interval(-1.0, 1.0)), bb = Kbb9)
tm = totalmass(A)
`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - PHI_BAND) < 1e-11,
    `truncate-base chain totalmass: got ${tm.samples[0]}, expected ${PHI_BAND}`);
});

test('chain mass: an all-normalized chain still has mass 1', async () => {
  const ctx = makeCtx(`
Kbb10(r) = Normal(r.aa, 1.0)
A = jointchain(aa = Normal(0.0, 1.0), bb = Kbb10)
tm = totalmass(A)
`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 1) < 1e-12);
});

test('chain mass: a shared-ancestor record law counts its latent once', async () => {
  // The same defect off the chain path. Both fields of the record law are
  // materialised from theta's atoms, so both inherit its weighting event. The
  // joint law's mass is 3; the engine reported 9.000000000000002.
  const ctx = makeCtx(`
theta ~ weighted(3.0, Normal(0.0, 1.0))
x ~ Normal(theta, 1.0)
A = lawof(record(t = theta, xx = x))
lp = logdensityof(A, record(t = 0.5, xx = 0.5))
tm = totalmass(A)
`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 3) < 1e-11,
    `shared-ancestor record law totalmass: got ${tm.samples[0]}, expected 3`);
  const lp = await ctx.getMeasure('lp');
  assert.ok(Math.abs(lp.samples[0] - CHAIN_W3_DENSITY) < 1e-12,
    `shared-ancestor record law density: got ${lp.samples[0]}, `
    + `expected ${CHAIN_W3_DENSITY}`);
});

test('chain mass: two INDEPENDENT weighted components still multiply', async () => {
  // Distinct events, so the product is 3 * 5 exactly as before. This is the
  // case a mass read off the PROPAGATED weights would get wrong, since two
  // independently lifted factors carry two -log(N) baselines.
  const ctx = makeCtx(`
A = joint(aa = weighted(3.0, Normal(0.0, 1.0)), bb = weighted(5.0, Normal(0.0, 1.0)))
tm = totalmass(A)
`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 15) < 1e-10,
    `independent two-weight joint totalmass: got ${tm.samples[0]}, expected 15`);
});

test('chain mass: a positional tuple product takes the same rule', async () => {
  const ctx = makeCtx(`
A = jointchain(weighted(3.0, Normal(0.0, 1.0)), fn(Normal(_, 1.0)))
tm = totalmass(A)
`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 3) < 1e-11,
    `positional weighted-base chain totalmass: got ${tm.samples[0]}, expected 3`);
});

test('chain mass: a weighted OVER a chain scores instead of being pruned', async () => {
  // The lowering reads the chain's step variates through the mass-only
  // wrapper, so they are declared inputs. Before, the chain's `aa` surfaced as
  // an undeclared body self-ref, the lowering refused the shape as not
  // self-contained, and the density derivation was cascade-pruned.
  const ctx = makeCtx(`
Kbb11(r) = Normal(r.aa, 1.0)
B = jointchain(aa = Normal(0.0, 1.0), bb = Kbb11)
A = weighted(3.0, B)
lp = logdensityof(A, record(aa = 0.5, bb = 0.5))
tm = totalmass(A)
`);
  assert.ok(ctx.derivations.lp, 'the density query keeps its derivation');
  const lp = await ctx.getMeasure('lp');
  assert.ok(Math.abs(lp.samples[0] - CHAIN_W3_DENSITY) < 1e-12,
    `weighted-over-chain density: got ${lp.samples[0]}, expected ${CHAIN_W3_DENSITY}`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 3) < 1e-11,
    `weighted-over-chain totalmass: got ${tm.samples[0]}, expected 3`);
});

test('chain mass: an ALIAS to a chain is read through too', async () => {
  const ctx = makeCtx(`
Kbb12(r) = Normal(r.aa, 1.0)
B = jointchain(aa = Normal(0.0, 1.0), bb = Kbb12)
A = B
lp = logdensityof(A, record(aa = 0.5, bb = 0.5))
`);
  const lp = await ctx.getMeasure('lp');
  const want = -1.0439385332046727 + -0.9189385332046728;
  assert.ok(Math.abs(lp.samples[0] - want) < 1e-12,
    `alias-to-chain density: got ${lp.samples[0]}, expected ${want}`);
});

test('chain mass: a weighted over a MARGINALIZING chain is left alone', async () => {
  // A `kchain` lowering also needs its `marginal` reduce, which a wrapper does
  // not carry, so the wrapper is NOT read through: declaring the boundary
  // without the reduce would drop the marginalisation silently. Its density is
  // this engine's Monte-Carlo chain marginal, so only the exact mass is pinned.
  const ctx = makeCtx(`
B = kchain(Normal(0.0, 1.0), fn(Normal(_, 1.0)))
A = weighted(3.0, B)
tm = totalmass(A)
`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 3) < 1e-11,
    `weighted-over-kchain totalmass: got ${tm.samples[0]}, expected 3`);
});

test('chain density: a constant variate weight preserves the retained density', async () => {
  const ctx = makeCtx(`
Kbb13(r) = Normal(r.aa, 1.0)
B = jointchain(aa = Normal(0.0, 1.0), bb = Kbb13)
A = weighted(fn(exp(0.0 * _.aa)), B)
lp = logdensityof(A, record(aa = 0.5, bb = 0.5))
`);
  const actual = (await ctx.getMeasure('lp')).samples[0];
  const expected = -Math.log(2 * Math.PI) - 0.5 * 0.5 ** 2;
  assert.ok(Math.abs(actual - expected) < 1e-12, `${actual} != ${expected}`);
});

// =====================================================================
// Product mass over an OPAQUE weighting event.
//
// A superposition's per-atom weights are one opaque array — no scalar offset of
// its own — so the product rule could not tell how much of a descendant's mass
// came from it and counted the whole thing twice.
//
// Oracle literals: a superposition of weighted probability measures has the sum
// of the weights as its mass (§06 superpose, "ν(A) = M₁(A) + M₂(A) + …"), and
// the mixture density at 0.5 is 1.5·pdf(N(0,1),0.5) + 1.5·pdf(N(5,1),0.5) =
// 0.5281219657581097 from Distributions.jl, so the record law's log-density at
// (0.5, 0.5) is log of that plus logpdf(N(0.5,1), 0.5).
// =====================================================================

const MIX_RECORD_LOGDENS = -1.5573665594019641;

test('opaque mass: a superposition latent is counted once, not squared', async () => {
  // Exact mass 1.5 + 1.5 = 3; the engine reported 8.99999999999999.
  const ctx = makeCtx(`
theta ~ superpose(weighted(1.5, Normal(0.0, 1.0)), weighted(1.5, Normal(5.0, 1.0)))
x ~ Normal(theta, 1.0)
A = lawof(record(t = theta, xx = x))
lp = logdensityof(A, record(t = 0.5, xx = 0.5))
tm = totalmass(A)
`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 3) < 1e-11,
    `superposition latent record law totalmass: got ${tm.samples[0]}, expected 3`);
  const lp = await ctx.getMeasure('lp');
  assert.ok(Math.abs(lp.samples[0] - MIX_RECORD_LOGDENS) < 1e-12,
    `superposition latent record law density: got ${lp.samples[0]}, `
    + `expected ${MIX_RECORD_LOGDENS}`);
});

test('opaque mass: asymmetric superposition weights give the sum, not its square', async () => {
  // Exact 2 + 3 = 5; the engine reported 25.00000000000045, the square.
  const ctx = makeCtx(`
theta ~ superpose(weighted(2.0, Normal(0.0, 1.0)), weighted(3.0, Normal(5.0, 1.0)))
x ~ Normal(theta, 1.0)
A = lawof(record(t = theta, xx = x))
tm = totalmass(A)
`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 5) < 1e-10,
    `asymmetric superposition totalmass: got ${tm.samples[0]}, expected 5`);
});

test('opaque mass: a stochastic joint keeps component mass before explicit normalization', async () => {
  // S has mass 3, while the proper draw theta contributes no mass to the
  // measure A. At every theta, totalmass(A) = 3 * 1. Its own marginal law
  // requires explicit normalization (§04), after which its mass is 1.
  const source = `
S = superpose(weighted(1.5, Normal(0.0, 1.0)), weighted(1.5, Normal(5.0, 1.0)))
theta ~ normalize(S)
A = joint(t = S, xx = Normal(theta, 1.0))
P = lawof(draw(normalize(A)))
tm = totalmass(A)
ptm = totalmass(P)
`;
  assert.deepEqual(processSource(source).diagnostics.filter((d: any) => d.severity === 'error'), []);
  const ctx = makeCtx(source);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 3) < 1e-11,
    `named-joint superposition totalmass: got ${tm.samples[0]}, expected 3`);
  const ptm = await ctx.getMeasure('ptm');
  assert.ok(Math.abs(ptm.samples[0] - 1) < 1e-11,
    `normalized draw's law totalmass: got ${ptm.samples[0]}, expected 1`);
});

test('opaque mass: an INDEPENDENT superposition factor still contributes whole', async () => {
  // Nothing is shared here, so the superposition's mass enters once as before.
  const ctx = makeCtx(`
S = superpose(weighted(1.5, Normal(0.0, 1.0)), weighted(1.5, Normal(5.0, 1.0)))
A = joint(aa = S, bb = Normal(0.0, 1.0))
tm = totalmass(A)
`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 3) < 1e-11,
    `independent superposition factor totalmass: got ${tm.samples[0]}, expected 3`);
});

test('opaque mass: a constant weight beside the opaque one splits exactly', async () => {
  // The latent's weights carry the superposition's opaque event AND the outer
  // weighted's constant shift. The constant takes its own offset and the
  // remainder is the opaque event's share, so the mass is 2 * 3 = 6.
  const ctx = makeCtx(`
theta ~ weighted(2.0, superpose(weighted(1.5, Normal(0.0, 1.0)), weighted(1.5, Normal(5.0, 1.0))))
x ~ Normal(theta, 1.0)
A = lawof(record(t = theta, xx = x))
tm = totalmass(A)
`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 6) < 1e-10,
    `weighted-over-superposition totalmass: got ${tm.samples[0]}, expected 6`);
});

test('opaque mass: two superposition ancestors each credit their own', async () => {
  // Each opaque event is introduced by its own factor, so both are attributable
  // and the product is 3 * 4 = 12.
  const ctx = makeCtx(`
theta ~ superpose(weighted(1.5, Normal(0.0, 1.0)), weighted(1.5, Normal(5.0, 1.0)))
phi ~ superpose(weighted(2.0, Normal(0.0, 1.0)), weighted(2.0, Normal(7.0, 1.0)))
x ~ Normal(theta, 1.0)
A = lawof(record(t = theta, p = phi, xx = x))
tm = totalmass(A)
`);
  const tm = await ctx.getMeasure('tm');
  assert.ok(Math.abs(tm.samples[0] - 12) < 1e-10,
    `two-superposition product totalmass: got ${tm.samples[0]}, expected 12`);
});

test('opaque mass: two opaque events introduced together refuse rather than guess', async () => {
  // `x` depends on BOTH superpositions and is materialised first, so it brings
  // in two opaque arrays at once and its mass cannot be split between them.
  // The exact mass is 12 and this engine cannot certify it, so the query
  // refuses; it used to answer 0.03515625, the square over the atom count.
  const ctx = makeCtx(`
theta ~ superpose(weighted(1.5, Normal(0.0, 1.0)), weighted(1.5, Normal(5.0, 1.0)))
phi ~ superpose(weighted(2.0, Normal(0.0, 1.0)), weighted(2.0, Normal(7.0, 1.0)))
x ~ Normal(theta + phi, 1.0)
A = lawof(record(xx = x, t = theta, p = phi))
tm = totalmass(A)
`);
  await assert.rejects(() => Promise.resolve(ctx.getMeasure('tm')),
    (e: any) => e.code === 'ENGINE_LIMITATION' && /uncertified mass/.test(e.message));
});
