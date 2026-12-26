'use strict';

// Generic stochastic kernel-broadcast (spec §04): broadcast(Dist, …) →
// array-valued independent-product measure. v1 = distribution-
// constructor kernel, 1-D collection args + held-constant scalars,
// sampling (closed-form logdensity deferred, like matIid).

const { test } = require('node:test');
const assert = require('node:assert/strict');

const { processSource, orchestrator, materialiser } = require('..');
const { createWorkerHandler } = require('../worker.ts');

function materialise(src: any, target: any, sampleCount: any) {
  const lifted = processSource(src);
  const built = orchestrator.buildDerivations(lifted.bindings);
  const worker = createWorkerHandler();
  worker.handle({ type: 'init', seed: 4242 });
  const cache = new Map();
  const ctx = {
    derivations: built.derivations,
    bindings: built.bindings,
    fixedValues: built.fixedValues || new Map(),
    getMeasure: (n: any) => {
      if (cache.has(n)) return cache.get(n);
      const p = materialiser.materialiseMeasure(n, ctx);
      cache.set(n, p);
      return p;
    },
    sendWorker: (m: any) => {
      const r = worker.handle(m);
      return r && r.type === 'error'
        ? Promise.reject(new Error(r.message)) : Promise.resolve(r);
    },
    sampleCount: sampleCount || 4000,
    rootSeed: 4242,
  };
  return ctx.getMeasure(target);
}

function colMean(m: any, K: any, j: any, N: any) {
  let s = 0;
  for (let i = 0; i < N; i++) s += m.samples[i * K + j];
  return s / N;
}

test('measure-returning lambda kernel: iid-body, positional dot-call broadcasts', async () => {
  // `(a, b) -> iid(Beta(a, b), K)` desugars to a functionof whose body is
  // a BARE `iid(...)` measure (no lawof wrapper) using POSITIONAL inner
  // dist args. Broadcasting it with a POSITIONAL dot-call must classify as
  // a kernelbroadcast and sample, not crash with "iid not evaluable" /
  // "Beta missing parameter alpha" / "unbound %local _a_". The three gaps:
  //   - composite recognizers peel an optional lawof (lambda vs kernelof),
  //   - inner positional dist args map onto the dist's param names,
  //   - positional broadcast args map onto the kernel's surface params.
  // Oracle (Distributions.jl): group 0 ~ Beta(2,5) mean 2/7 ≈ 0.2857,
  // group 1 ~ Beta(3,1) mean 3/4 = 0.75.
  const N = 20000;
  const m = await materialise(
    'K = (a_g, b_g) -> iid(Beta(a_g, b_g), 8)\n' +
    'q ~ K.([2.0, 3.0], [5.0, 1.0])\n', 'q', N);
  assert.deepEqual(m.value.shape, [N, 2, 8], 'shape [N_atom, G=2, K=8]');
  const s = m.value.data; const G = 2, K = 8;
  const gmean = (g: number) => {
    let sum = 0, cnt = 0;
    for (let a = 0; a < N; a++) for (let k = 0; k < K; k++) { sum += s[a * G * K + g * K + k]; cnt++; }
    return sum / cnt;
  };
  assert.ok(Math.abs(gmean(0) - 2 / 7) < 0.01, `group0 mean ${gmean(0)} ≈ 0.2857`);
  assert.ok(Math.abs(gmean(1) - 0.75) < 0.01, `group1 mean ${gmean(1)} ≈ 0.75`);
});

test('measure-returning lambda kernel ≡ canonical kernelof form (kwarg)', async () => {
  // The lambda form and the canonical `kernelof(iid(Normal(mu=mu, …), n),
  // mu=mu)` form must both classify + sample — guards the lawof-peel
  // against regressing the existing kwarg path.
  const N = 4000;
  const m = await materialise(
    'mu_g ~ iid(Normal(0, 5), 3)\n' +
    'Kf = m -> iid(Normal(m, 1), 4)\n' +
    'q ~ Kf.(mu_g)\n', 'q', N);
  assert.deepEqual(m.value.shape, [N, 3, 4], 'lambda kernel over a stochastic mu vector');
});

test('broadcast(Normal, means, sigmas) → [N,K] array measure', async () => {
  const N = 4000;
  const m = await materialise(
    'means = [0.0, 10.0, 100.0]\n' +
    'sigmas = [0.001, 0.001, 0.001]\n' +
    'x ~ broadcast(Normal, means, sigmas)\n', 'x', N);
  assert.equal(m.shape, 'array');
  assert.deepEqual(m.dims, [3]);
  assert.equal(m.samples.length, N * 3);
  assert.equal(m.logTotalmass, 0, 'product of probability measures');
  assert.equal(m.n_eff, N);
  assert.ok(m.value && m.value.shape[0] === N && m.value.shape[1] === 3);
  assert.ok(Math.abs(colMean(m, 3, 0, N) - 0) < 0.05);
  assert.ok(Math.abs(colMean(m, 3, 1, N) - 10) < 0.05);
  assert.ok(Math.abs(colMean(m, 3, 2, N) - 100) < 0.05);
});

test('broadcast: independence — per-element params, not shared', async () => {
  // Distinct, tiny sigmas; each column tracks its own mean tightly.
  const N = 4000;
  const m = await materialise(
    'mu = [-5.0, 5.0]\n' +
    's  = [0.002, 0.002]\n' +
    'v ~ broadcast(Normal, mu, s)\n', 'v', N);
  assert.ok(colMean(m, 2, 0, N) < -4.9 && colMean(m, 2, 1, N) > 4.9);
});

test('broadcast: kwargs form binds by parameter name', async () => {
  const N = 3000;
  const m = await materialise(
    'a = [1.0, 2.0]\n' +
    'b = [0.001, 0.001]\n' +
    'y ~ broadcast(Normal, mu = a, sigma = b)\n', 'y', N);
  assert.deepEqual(m.dims, [2]);
  assert.ok(Math.abs(colMean(m, 2, 0, N) - 1) < 0.02);
  assert.ok(Math.abs(colMean(m, 2, 1, N) - 2) < 0.02);
});

test('broadcast: held-constant scalar arg is not iterated', async () => {
  const N = 3000;
  const m = await materialise(
    'mm = [5.0, 50.0, 500.0]\n' +
    'w ~ broadcast(Normal, mm, 0.001)\n', 'w', N);
  assert.deepEqual(m.dims, [3]);
  assert.ok(Math.abs(colMean(m, 3, 2, N) - 500) < 0.05);
});

test('broadcast(Poisson, rates) — discrete kernel', async () => {
  const N = 5000;
  const m = await materialise(
    'rates = [1.0, 20.0]\n' +
    'c ~ broadcast(Poisson, rates)\n', 'c', N);
  assert.deepEqual(m.dims, [2]);
  assert.ok(Math.abs(colMean(m, 2, 0, N) - 1) < 0.15);
  assert.ok(Math.abs(colMean(m, 2, 1, N) - 20) < 0.6);
});

test('deterministic broadcast(f, …) is NOT classified as a kernel', async () => {
  // Value-broadcast must stay a plain value binding (array data),
  // not an array-valued measure.
  const m = await materialise(
    'A = [1.0, 2.0, 3.0]\n' +
    'B = broadcast(fn(_ * 2.0), A)\n', 'B', 100);
  assert.notEqual(m.shape, 'array');
  assert.deepEqual(Array.from(m.samples).slice(0, 3), [2, 4, 6]);
});

test('deterministic boolean-array broadcast is a value, not null elems', async () => {
  // Regression: a deterministic broadcast producing a boolean array
  // (elementwise comparison, incl. dotted `.<`) was mis-surfaced by
  // fixedValueToMeasure as a 3-element tuple of nulls because the
  // flat-vector check rejected booleans. Booleans coerce to 1/0,
  // exactly like a scalar `true` binding already did.
  const m = await materialise(
    'A = [1.0, 2.0, 3.0]\n' +
    'B = [3.0, 2.0, 9.0]\n' +
    'C = A .< B\n', 'C', 100);
  assert.notEqual(m.shape, 'array');
  assert.ok(m.samples, 'expected flat samples, not elems');
  assert.deepEqual(Array.from(m.samples).slice(0, 3), [1, 0, 1]);
  // explicit broadcast(fn) form must agree (dotted is pure sugar)
  const e = await materialise(
    'A = [1.0, 2.0, 3.0]\n' +
    'B = [3.0, 2.0, 9.0]\n' +
    'C = broadcast(fn(_ < _), A, B)\n', 'C', 100);
  assert.deepEqual(Array.from(e.samples).slice(0, 3), [1, 0, 1]);
});

test('broadcast(Normal,…) closed-form: per-element var + independence', async () => {
  // Exercises the MvNormal(mu, diag(sigma²)) specialization (diag
  // lower_cholesky=diag(σ), diag mulN). Each column j ~ N(mu_j,
  // sigma_j²) independently: sample variance ≈ sigma_j², and the
  // cross-column covariance ≈ 0 (diagonal covariance).
  const N = 20000, K = 3;
  const m = await materialise(
    'mu = [0.0, 0.0, 0.0]\n' +
    'sg = [1.0, 3.0, 0.5]\n' +
    'r ~ broadcast(Normal, mu, sg)\n', 'r', N);
  const mean = [0, 0, 0], col: any[][] = [[], [], []];
  for (let i = 0; i < N; i++) for (let j = 0; j < K; j++) {
    const x = m.samples[i * K + j]; col[j].push(x); mean[j] += x / N;
  }
  const varj = [0, 0, 0];
  for (let j = 0; j < K; j++) {
    for (let i = 0; i < N; i++) varj[j] += (col[j][i] - mean[j]) ** 2 / N;
  }
  assert.ok(Math.abs(varj[0] - 1.0) < 0.1, 'var col0 ≈ 1');
  assert.ok(Math.abs(varj[1] - 9.0) < 0.6, 'var col1 ≈ 9');
  assert.ok(Math.abs(varj[2] - 0.25) < 0.05, 'var col2 ≈ 0.25');
  // cov(col0, col1) ≈ 0 (independent columns)
  let cov01 = 0;
  for (let i = 0; i < N; i++) cov01 += (col[0][i] - mean[0]) * (col[1][i] - mean[1]) / N;
  assert.ok(Math.abs(cov01) < 0.15, 'columns independent (cov≈0), got ' + cov01);
});

test('kernel-broadcast: distribution params are general deterministic exprs', async () => {
  // Regression: a kernel-broadcast whose distribution parameters are
  // themselves composite fixed-phase expressions (nested broadcasts,
  // arithmetic) — the pyhf-uncorrelated_background prior pattern
  // `gamma = draw(Gamma.(tau .+ 1.0, tau))` with
  // `tau = (bkg ./ dbkg) .^ 2`. Previously matKernelBroadcast resolved
  // param IRs through the minimal static resolveIRToValue, which threw
  // "unsupported op 'broadcast'". The resolver now delegates general
  // exprs to the real deterministic evaluator. Gamma(shape=t+1, rate=t)
  // has mean (t+1)/t = 1 + 1/t; tau = [50/3, 52/7]^2 = [277.78, 55.18].
  const N = 12000;
  const m = await materialise(
    'bkg  = [50.0, 52.0]\n' +
    'dbkg = [3.0, 7.0]\n' +
    'tau  = (bkg ./ dbkg) .^ 2\n' +
    'gamma ~ Gamma.(tau .+ 1.0, tau)\n', 'gamma', N);
  assert.equal(m.shape, 'array');
  assert.deepEqual(m.dims, [2]);
  assert.equal(m.logTotalmass, 0, 'product of probability measures');
  assert.ok(Math.abs(colMean(m, 2, 0, N) - (1 + 1 / (2500 / 9))) < 0.01);
  assert.ok(Math.abs(colMean(m, 2, 1, N) - (1 + 1 / (2704 / 49))) < 0.02);
});

test('broadcast: incompatible collection lengths is an error', async () => {
  await assert.rejects(
    materialise('p = [1.0, 2.0, 3.0]\n' +
                'q = [0.1, 0.2]\n' +
                'e ~ broadcast(Normal, p, q)\n', 'e', 100),
    /incompatible collection (lengths|sizes)/);
});

// =====================================================================
// Stochastic-input kernel-broadcast: derivation classification
// =====================================================================
//
// Until this gap was closed, `broadcast(Dist, …)` only classified
// when its collection-arg inputs were fixed-phase (literal arrays
// or fixed-phase-derived expressions). With stochastic-phase
// inputs (e.g. a `means` vector computed from stochastic draws
// via dotted operators), classifyKernelBroadcast's derivation got
// cascade-pruned because the upstream `means` binding itself had
// no derivation — `means = alpha .+ beta .* x_data` lowers to
// `broadcast(functionof(_a + _b), alpha, broadcast(...))` and
// `broadcast` wasn't in EVALUABLE_OPS, so the value-broadcast
// classifier (kind:'evaluate') wouldn't fire for it.
//
// Fix: broadcast joined EVALUABLE_OPS with a special-cased
// isEvaluable rule that skips args[0] (the callable head) —
// mirroring the existing aggregate special case. Sampler-side
// evaluateCall already implemented broadcast at runtime.

test('derivation: deterministic broadcast over stochastic inputs (means = α .+ β .* x)', () => {
  const r = processSource(`
x = [1.0, 2.0, 3.0]
alpha = draw(Normal(mu = 0.0, sigma = 1.0))
beta  = draw(Normal(mu = 0.0, sigma = 1.0))
means = alpha .+ beta .* x
`);
  const built = orchestrator.buildDerivations(r.bindings);
  assert.ok(built.derivations.means, 'means has a derivation');
  assert.equal(built.derivations.means.kind, 'evaluate',
    'deterministic value-broadcast classifies as kind:evaluate');
});

test('derivation: stochastic kernel-broadcast over stochastic means + sigma', () => {
  const r = processSource(`
x = [1.0, 2.0, 3.0, 4.0]
alpha = draw(Normal(mu = 0.0, sigma = 1.0))
beta  = draw(Normal(mu = 0.0, sigma = 1.0))
sigma = draw(Gamma(shape = 2.0, rate = 1.0))
means = alpha .+ beta .* x
y     = draw(broadcast(Normal, means, sigma))
`);
  const built = orchestrator.buildDerivations(r.bindings);
  assert.ok(built.derivations.means, 'means derives (evaluate)');
  assert.ok(built.derivations.y,
    'y derives (alias → kernelbroadcast) even with stochastic-phase inputs');
});

test('derivation: bayesupdate over a broadcast-Normal kernel body derives', () => {
  // Linear regression model — broadcast(Normal, means, sigma) with
  // means stochastic. Before this fix, posterior cascade-pruned.
  const r = processSource(`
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
  const built = orchestrator.buildDerivations(r.bindings);
  assert.ok(built.derivations.posterior,
    'linear-regression posterior derives (was cascade-pruned before)');
  assert.equal(built.derivations.posterior.kind, 'bayesupdate');
});

// =====================================================================
// matKernelBroadcast — per-atom params (prior-predictive samples)
// =====================================================================
//
// matKernelBroadcast originally resolved every parameter via
// `resolveIRToValue`, which only succeeds for atom-independent
// (fixed-phase) values. A stochastic-ancestor param expression like
// `means = alpha .+ beta .* x_data` would blow up trying to resolve
// the upstream draw. After the prepareDensityRefs refactor matKernel
// Broadcast evaluates each parameter expression batched via
// evaluateExprN, so prior-predictive samples of y work end-to-end.

test('matKernelBroadcast samples per-atom params (means = stochastic-ancestor vector)', async () => {
  const m = await materialise(`
x = [0.0, 0.5, 1.0, 1.5, 2.0]
alpha = draw(Normal(mu = 1.0, sigma = 0.01))
beta  = draw(Normal(mu = 2.0, sigma = 0.01))
means = alpha .+ beta .* x
y     = draw(broadcast(Normal, means, 0.01))
`, 'y', 4000);
  // Result is a vector-atom measure shape=[N, K] in `m.value`.
  assert.ok(m.value && Array.isArray(m.value.shape), 'y materialises as a Value');
  assert.equal(m.value.shape.length, 2, 'vector-atom shape [N, K]');
  assert.equal(m.value.shape[1], 5, 'K = length of x_data');
  const N = m.value.shape[0];
  const data = m.value.data;
  // The means are nearly deterministic (α≈1, β≈2, σ≈0.01) so y[j] is
  // tightly concentrated around 1 + 2·x[j] = 1, 2, 3, 4, 5. Average each
  // column and check it tracks the line.
  const xs = [0.0, 0.5, 1.0, 1.5, 2.0];
  for (let j = 0; j < 5; j++) {
    let s = 0;
    for (let i = 0; i < N; i++) s += data[i * 5 + j];
    const colMean = s / N;
    const expected = 1.0 + 2.0 * xs[j];
    assert.ok(Math.abs(colMean - expected) < 0.10,
      `y[:, ${j}] mean ≈ ${expected}, got ${colMean}`);
  }
});

// ---------------------------------------------------------------------
// materialiseKernelBroadcastIR — IR-direct entry exposed for the
// viewer's kernel-sample path. Constructs the broadcast IR shape that
// `expandMeasureRefsInIR` produces (head is `{kind:'ref', ns:'self',
// name:<Dist>}`) and dispatches without a binding-graph derivation.
//
// Repro: `forward_kernel = kernelof(record(y = y), …)` where
// `y ~ Normal.(means, sigma)` — the viewer reifies the kernel body
// to `record(y = broadcast(Normal, means, sigma))`, materialises
// each field. Without an IR-direct kernel-broadcast entry the
// fall-through path tried to materialise 'Normal' as a binding and
// failed with "no derivation for 'Normal'".
// ---------------------------------------------------------------------

test('materialiseKernelBroadcastIR: positional broadcast(Normal, means, σ)', async () => {
  // Build the same ctx the binding-graph path uses, then call
  // materialiseKernelBroadcastIR directly with a synthesised IR
  // (no enclosing binding).
  const N = 3000;
  const lifted = processSource(
    'means = [1.0, 2.0, 3.0]\n' +
    'sigmas = [0.001, 0.001, 0.001]\n');
  const built = orchestrator.buildDerivations(lifted.bindings);
  const worker = createWorkerHandler();
  worker.handle({ type: 'init', seed: 4242 });
  const cache = new Map();
  const ctx: any = {
    derivations: built.derivations,
    bindings: built.bindings,
    fixedValues: built.fixedValues || new Map(),
    getMeasure: (n: any) => {
      if (cache.has(n)) return cache.get(n);
      const p = materialiser.materialiseMeasure(n, ctx);
      cache.set(n, p);
      return p;
    },
    sendWorker: (m: any) => {
      const r = worker.handle(m);
      return r && r.type === 'error'
        ? Promise.reject(new Error(r.message)) : Promise.resolve(r);
    },
    sampleCount: N,
    rootSeed: 4242,
  };
  // The IR shape `expandMeasureRefsInIR` emits for `~ Normal.(means, σ)`.
  const ir = {
    kind: 'call', op: 'broadcast',
    args: [
      { kind: 'ref', ns: 'self', name: 'Normal' },
      { kind: 'ref', ns: 'self', name: 'means' },
      { kind: 'ref', ns: 'self', name: 'sigmas' },
    ],
  };
  const m: any = await materialiser.materialiseKernelBroadcastIR(ir, ctx);
  assert.equal(m.shape, 'array');
  assert.deepEqual(m.dims, [3]);
  assert.equal(m.value.shape[0], N);
  assert.equal(m.value.shape[1], 3);
  // Per-column mean tracks the corresponding mean.
  for (let j = 0; j < 3; j++) {
    let s = 0;
    for (let i = 0; i < N; i++) s += m.value.data[i * 3 + j];
    const cm = s / N;
    assert.ok(Math.abs(cm - (j + 1)) < 0.05, `column ${j} mean ≈ ${j + 1}, got ${cm}`);
  }
});

test('materialiseKernelBroadcastIR: kwargs form (mu = …, sigma = …)', async () => {
  const N = 3000;
  const lifted = processSource('m = [10.0, 20.0]\ns = [0.001, 0.001]\n');
  const built = orchestrator.buildDerivations(lifted.bindings);
  const worker = createWorkerHandler();
  worker.handle({ type: 'init', seed: 4242 });
  const cache = new Map();
  const ctx: any = {
    derivations: built.derivations,
    bindings: built.bindings,
    fixedValues: built.fixedValues || new Map(),
    getMeasure: (n: any) => {
      if (cache.has(n)) return cache.get(n);
      const p = materialiser.materialiseMeasure(n, ctx);
      cache.set(n, p);
      return p;
    },
    sendWorker: (msg: any) => {
      const r = worker.handle(msg);
      return r && r.type === 'error'
        ? Promise.reject(new Error(r.message)) : Promise.resolve(r);
    },
    sampleCount: N,
    rootSeed: 4242,
  };
  const ir = {
    kind: 'call', op: 'broadcast',
    args: [{ kind: 'ref', ns: 'self', name: 'Normal' }],
    kwargs: {
      mu:    { kind: 'ref', ns: 'self', name: 'm' },
      sigma: { kind: 'ref', ns: 'self', name: 's' },
    },
  };
  const m: any = await materialiser.materialiseKernelBroadcastIR(ir, ctx);
  assert.equal(m.value.shape[1], 2);
  for (let j = 0; j < 2; j++) {
    let s = 0;
    for (let i = 0; i < N; i++) s += m.value.data[i * 2 + j];
    const cm = s / N;
    const expected = (j === 0) ? 10 : 20;
    assert.ok(Math.abs(cm - expected) < 0.05);
  }
});

test('materialiseKernelBroadcastIR: rejects non-broadcast IR', async () => {
  const ctx: any = { sampleCount: 100, rootSeed: 0,
    bindings: new Map(), fixedValues: new Map(),
    getMeasure: () => Promise.reject(new Error('unused')),
    sendWorker: () => Promise.reject(new Error('unused')) };
  await assert.rejects(
    materialiser.materialiseKernelBroadcastIR(
      { kind: 'call', op: 'iid', args: [] }, ctx),
    /not a broadcast call/);
});

test('materialiseKernelBroadcastIR: rejects unknown distribution head', async () => {
  const ctx: any = { sampleCount: 100, rootSeed: 0,
    bindings: new Map(), fixedValues: new Map(),
    getMeasure: () => Promise.reject(new Error('unused')),
    sendWorker: () => Promise.reject(new Error('unused')) };
  await assert.rejects(
    materialiser.materialiseKernelBroadcastIR(
      { kind: 'call', op: 'broadcast',
        args: [{ kind: 'ref', ns: 'self', name: 'NotADist' }] },
      ctx),
    /not a sampleable distribution/);
});

// iid OVER a stochastic kernel-broadcast — `iid(Normal.(mu, sigma), L)`.
// The broadcast base is itself an array-valued measure (spec §04
// "Stochastic broadcast"); iid replicates it L times (§06 `iid(M, size)`
// = M^⊗N). Previously the iid binding went UNCLASSIFIED ("no derivation"):
// resolveMeasureBaseName → isMeasureExpr did not recognise
// `broadcast(Dist, …)` as a measure, so the whole `beta` draw failed to
// lower. isMeasureExpr now treats a distribution-headed broadcast as a
// measure. Sampling layout is [N draws, L*D]; column d pools mu[d]/sigma[d].
test('iid(Normal.(mu, sigma), L): the broadcast base classifies + samples', async () => {
  const N = 40000;
  const m = await materialise(
    `beta ~ iid(Normal.([0.5, -1.0], [1.0, 2.0]), 3)`, 'beta', N);
  // L=3 rows × D=2 → 6 columns per draw; column parity selects predictor d.
  assert.ok(m.samples && m.samples.length === N * 6,
    `expected ${N * 6} atoms, got ${m.samples && m.samples.length}`);
  // Pool every (row, draw) by predictor index d = i % 2. Oracle
  // (Distributions.jl): d=0 ~ Normal(0.5, 1), d=1 ~ Normal(-1, 2).
  const mean = [0, 0]; const cnt = [0, 0];
  for (let i = 0; i < m.samples.length; i++) { const d = i % 2; mean[d] += m.samples[i]; cnt[d]++; }
  mean[0] /= cnt[0]; mean[1] /= cnt[1];
  const va = [0, 0];
  for (let i = 0; i < m.samples.length; i++) { const d = i % 2; va[d] += (m.samples[i] - mean[d]) ** 2; }
  va[0] /= cnt[0]; va[1] /= cnt[1];
  assert.ok(Math.abs(mean[0] - 0.5) < 0.05, `col0 mean ${mean[0]} ≈ 0.5`);
  assert.ok(Math.abs(Math.sqrt(va[0]) - 1.0) < 0.05, `col0 sd ${Math.sqrt(va[0])} ≈ 1.0`);
  assert.ok(Math.abs(mean[1] - (-1.0)) < 0.06, `col1 mean ${mean[1]} ≈ -1.0`);
  assert.ok(Math.abs(Math.sqrt(va[1]) - 2.0) < 0.06, `col1 sd ${Math.sqrt(va[1])} ≈ 2.0`);
});

test('iid(Normal.(mu, sigma), L): closed-form density of the nested L×D variate', async () => {
  // The variate of `iid(broadcast(Dist), L)` is `array(L) of array(D)`
  // (nested), so the density walk must peel one D-vector sub-value per
  // iid copy, not flat-consume D scalars. Previously this threw
  // "vector leaf wants 2 entries, only 1 available".
  // INDEPENDENT ORACLE — Distributions.jl: Σ_{ℓ,d} logpdf(Normal(mu[d],
  // sigma[d]), beta[ℓ][d]) for mu=[0.5,-1], sigma=[1,2] and the value below.
  const ORACLE = -8.513072740907871;
  const SRC = `ld = logdensityof(iid(Normal.([0.5, -1.0], [1.0, 2.0]), 3), `
    + `[[0.2, -0.8], [1.1, 0.4], [-0.3, -2.0]])`;
  const m = await materialise(SRC, 'ld', 1);
  assert.ok(Math.abs(m.samples[0] - ORACLE) < 1e-9,
    `iid-broadcast density ${m.samples[0]} ≈ oracle ${ORACLE} (Δ ${Math.abs(m.samples[0] - ORACLE)})`);
});

test('iid(Normal.(mu, sigma), 1) density ≡ the single un-plated broadcast row', async () => {
  // iid(M, 1) = M, so the L=1 nested form must score identically to the
  // bare broadcast row. Guards the peel against an off-by-one on L=1.
  const plated = await materialise(
    `ld = logdensityof(iid(Normal.([0.5, -1.0], [1.0, 2.0]), 1), [[0.2, -0.8]])`, 'ld', 1);
  const bare = await materialise(
    `ld = logdensityof(Normal.([0.5, -1.0], [1.0, 2.0]), [0.2, -0.8])`, 'ld', 1);
  assert.ok(Math.abs(plated.samples[0] - bare.samples[0]) < 1e-12,
    `L=1 plated ${plated.samples[0]} ≡ bare ${bare.samples[0]}`);
});

test('iid(Normal, n) scalar-leaf density is unchanged by the nested-footprint branch', async () => {
  // Regression guard: the flat scalar-stream path must stay byte-identical.
  // Oracle: Σ logpdf(Normal(0,1), x) for x ∈ {0.2, 1.1, -0.3} = -3.4268155996140184.
  const ORACLE = -3.4268155996140184;
  const m = await materialise(`ld = logdensityof(iid(Normal(0, 1), 3), [0.2, 1.1, -0.3])`, 'ld', 1);
  assert.ok(Math.abs(m.samples[0] - ORACLE) < 1e-12,
    `scalar iid density ${m.samples[0]} ≈ ${ORACLE}`);
});

test('iid(Normal.(mu, sigma), L) with stochastic mu/sigma materialises end-to-end', async () => {
  // The reported repro shape: hyperpriors feed the broadcast, then iid
  // over groups. The whole prior + bayesupdate posterior must materialise.
  const SRC = `mu ~ iid(Normal(0, 100), 2)
sigma ~ iid(Exponential(1), 2)
beta ~ iid(Normal.(mu, sigma), 3)
prior = lawof(record(mu = mu, sigma = sigma, beta = beta))`;
  const m = await materialise(SRC, 'beta', 500);
  assert.ok(m.samples && m.samples.length === 500 * 6,
    `beta materialises with stochastic hyperprior params (got ${m.samples && m.samples.length})`);
});

test('Categorical consumes one probability vector per cell, including empty products', async () => {
  const p = '[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]';
  for (const [law, row] of [
    [`broadcast(Categorical, ${p})`, [3, 1]],
    [`Categorical0.(p = ${p})`, [2, 0]],
  ] as const) {
    const { value } = await materialise('x ~ ' + law, 'x', 2);
    assert.deepEqual(value.shape, [2, 2]);
    assert.deepEqual([...value.data], [...row, ...row]);
  }
  const empty = await materialise('x ~ Categorical.(fill([0.0, 1.0], 0))', 'x', 2);
  assert.deepEqual(empty.value.shape, [2, 0]);
});

test('Dirichlet and Multinomial draws retain a vector inside each product cell', async () => {
  const src = 'p ~ Dirichlet.(alpha = [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])\n'
    + 'x ~ Multinomial.([1, 2], p)';
  const { ctx } = require('./_materialise-helpers.ts').makeMatCtx(src, { sampleCount: 4 });
  for (const name of ['p', 'x']) {
    const { value } = await ctx.getMeasure(name);
    assert.deepEqual(value.shape, [4, 2, 3]);
    for (let i = 0; i < 8; i++) {
      const row = value.data.subarray(3 * i, 3 * i + 3);
      const sum = row[0] + row[1] + row[2];
      if (name === 'p') {
        assert.ok(row.every((v: number) => v > 0) && Math.abs(sum - 1) <= 3 * Number.EPSILON);
      } else {
        assert.ok(row.every((v: number) => Number.isInteger(v) && v >= 0));
        assert.equal(sum, 1 + i % 2);
      }
    }
  }
  const empty = await materialise('x ~ Multinomial.(fill(1, 0), [[0.0, 1.0, 0.0]])', 'x', 2);
  assert.deepEqual(empty.value.shape, [2, 0, 3]);
});

test('broadcast vector laws score each cell with its own parameters', async () => {
  const alpha = '[[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]';
  const point = '[[0.2, 0.3, 0.5], [0.2, 0.3, 0.5]]';
  for (const [law, x, expected] of [
    [`Dirichlet.(${alpha})`, point, 2 * 120 * 0.2 * 0.3 * 0.5],
    [`Dirichlet.(alpha = ${alpha})`, point, 2 * 120 * 0.2 * 0.3 * 0.5],
    ['Multinomial.(p = [[0.2, 0.3, 0.5]], n = [1, 2])', '[[1, 0, 0], [0, 2, 0]]', 0.2 * 0.3 ** 2],
  ] as const) {
    const { value } = await materialise(`s = logdensityof(${law}, ${x})`, 's', 2);
    assert.ok(Math.abs(value.data[0] / Math.log(expected) - 1) < 16 * Number.EPSILON);
  }
});
