'use strict';

// `lengthof` of a table is its row count (spec 03-value-types.md: "`lengthof(t)`
// returns the number of table rows"; 07-functions.md: "number of elements
// (vector) / rows (table)"). An iid size written inline as `lengthof(<table>)`
// used to resolve to nothing, so the iid, every draw above it and the posterior
// were dropped, and the engine blamed the posterior's prior instead.

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { processSource, orchestrator } = require('../index.ts');
const { resolveConstant } = require('../ir-shared.ts');
const { _foldShapeCall } = require('../dissolver.ts');
const { makeMatCtx } = require('./_materialise-helpers.ts');

const ref = (name: string) => ({ kind: 'ref', ns: 'self', name });
const lengthof = (arg: any) => ({ kind: 'call', op: 'lengthof', args: [arg] });

function errors(ds: any): string[] {
  return (ds.diagnostics || []).filter((d: any) => d.severity === 'error')
    .map((d: any) => String(d.message));
}

test('resolveConstant reads the row count of a fixed table value', () => {
  // `nrows` is the row count. The two columns hold 4 rows each.
  const table = {
    __table__: true, nrows: 4,
    columns: {
      a: { shape: [4], data: Float64Array.from([1, 2, 3, 4]) },
      b: { shape: [4], data: Float64Array.from([5, 6, 7, 8]) },
    },
  };
  const fixed = new Map<string, any>([['t', table]]);
  assert.equal(resolveConstant(lengthof(ref('t')), new Map(), new Set(), fixed), 4);
  const column = { kind: 'call', op: 'get_field', args: [ref('t'), { kind: 'lit', value: 'a' }] };
  assert.equal(resolveConstant(lengthof(column), new Map(), new Set(), fixed), 4);
});

test('the shape fold writes a statically typed table row count as a literal', () => {
  const tableType = { kind: 'table', nrows: 3, columns: { a: { kind: 'scalar', prim: 'real' } } };
  const bindings = new Map<string, any>([['t', { inferredType: tableType, phase: 'fixed' }]]);
  assert.deepEqual(_foldShapeCall(lengthof(ref('t')), bindings),
    { kind: 'lit', value: 3, numType: 'integer' });
  const rows = _foldShapeCall({ kind: 'call', op: 'indicesof', args: [ref('t')] }, bindings);
  assert.deepEqual(rows.args.map((a: any) => a.value), [1, 2, 3]);
  // §07 gives `sizeof` the domain "vectors, arrays".
  assert.equal(_foldShapeCall({ kind: 'call', op: 'sizeof', args: [ref('t')] }, bindings), null);
});

// Eight-schools shape with a fixed tau, so the posterior has a closed form.
const MODEL = `
data = table(y = [1.5, -0.5, 2.0], s = [1.0, 2.0, 0.5])
mu ~ Normal(0, 2)
theta ~ iid(Normal(mu, 1), lengthof(data))
prior = lawof(record(mu = mu, theta = theta))
y ~ Normal.(theta, data.s)
K = kernelof(record(y = y), mu = mu, theta = theta)
L = likelihoodof(K, record(y = data.y))
post = bayesupdate(L, prior)
`;
const Y = [1.5, -0.5, 2.0];
const S = [1.0, 2.0, 0.5];

test('an iid sized by lengthof(table) classifies with the row count', () => {
  const ds = orchestrator.buildDerivations(processSource(MODEL).bindings);
  assert.deepEqual(errors(ds), []);
  assert.equal(ds.derivations.post?.kind, 'bayesupdate');
  const iid = Object.values(ds.derivations).find((d: any) => d.kind === 'iid') as any;
  assert.deepEqual(iid.dims, [3]);
});

test('the posterior density at a point is the closed-form prior times likelihood', async () => {
  const mu = 0.7, theta = [1.2, -0.3, 1.9];
  const logN = (x: number, m: number, sd: number) =>
    -0.5 * Math.log(2 * Math.PI) - Math.log(sd) - 0.5 * ((x - m) / sd) ** 2;
  let want = logN(mu, 0, 2);
  for (let i = 0; i < 3; i++) want += logN(theta[i], mu, 1) + logN(Y[i], theta[i], S[i]);
  const { ctx } = makeMatCtx(MODEL
    + `lp = logdensityof(post, record(mu = ${mu}, theta = [${theta.join(', ')}]))\n`,
    { sampleCount: 8 });
  const m = await ctx.getMeasure('lp');
  const got = m.value ? m.value.data[0] : m.samples[0];
  assert.ok(Math.abs(got - want) < 1e-10, `log-density ${got}, closed form ${want}`);
});

test('the posterior measure carries the closed-form moments of mu and theta', async () => {
  // Marginally y_i | mu ~ Normal(mu, sqrt(1 + s_i^2)), so mu | y is Normal with
  // precision 1/4 + sum 1/(1 + s_i^2). Given mu, theta_i | y_i, mu has mean
  // (mu + y_i / s_i^2) / (1 + 1 / s_i^2), linear in mu.
  let prec = 1 / 4, num = 0;
  for (let i = 0; i < 3; i++) { prec += 1 / (1 + S[i] ** 2); num += Y[i] / (1 + S[i] ** 2); }
  const muMean = num / prec, muSd = Math.sqrt(1 / prec);
  const thetaMean = Y.map((y, i) => (muMean + y / S[i] ** 2) / (1 + 1 / S[i] ** 2));

  const { ctx } = makeMatCtx(MODEL, { sampleCount: 40000, rootSeed: 7 });
  const post = await ctx.getMeasure('post');
  const lw = post.logWeights;
  const muS = post.fields.mu.samples;
  const th = post.fields.theta;
  assert.ok(lw && muS && th, 'posterior materialises as a weighted record measure');
  let mx = -Infinity;
  for (let i = 0; i < lw.length; i++) if (lw[i] > mx) mx = lw[i];
  const w = Array.from(lw, (l: number) => Math.exp(l - mx));
  const sw = w.reduce((a, b) => a + b, 0);
  let m1 = 0, m2 = 0;
  for (let i = 0; i < w.length; i++) { m1 += w[i] * muS[i]; m2 += w[i] * muS[i] ** 2; }
  const mean = m1 / sw, sd = Math.sqrt(m2 / sw - mean * mean);
  assert.ok(Math.abs(mean - muMean) < 0.05, `mu mean ${mean}, closed form ${muMean}`);
  assert.ok(Math.abs(sd - muSd) < 0.05, `mu sd ${sd}, closed form ${muSd}`);
  for (let j = 0; j < 3; j++) {
    let t1 = 0;
    for (let i = 0; i < w.length; i++) t1 += w[i] * th.samples[i * 3 + j];
    assert.ok(Math.abs(t1 / sw - thetaMean[j]) < 0.05,
      `theta[${j + 1}] mean ${t1 / sw}, closed form ${thetaMean[j]}`);
  }
});

test('an iid size that does not resolve names the binding and the size', () => {
  const src = `
mu ~ Normal(0, 1)
theta ~ iid(Normal(mu, 1), 2.5)
prior = lawof(record(mu = mu, theta = theta))
y ~ Normal.(theta, 1.0)
K = kernelof(record(y = y), mu = mu, theta = theta)
L = likelihoodof(K, record(y = [0.5, 1.0]))
post = bayesupdate(L, prior)
`;
  const ds = orchestrator.buildDerivations(processSource(src).bindings);
  assert.deepEqual(errors(ds), [
    "Binding 'theta' has no value: its iid size `2.5` does not resolve to a constant "
    + "non-negative integer. Plotting 'theta' or anything depending on it will fail.",
  ]);
});

const logNormal = (x: number, m: number, sd: number) =>
  -0.5 * Math.log(2 * Math.PI) - Math.log(sd) - 0.5 * ((x - m) / sd) ** 2;

async function score(src: string, opts: any = {}): Promise<number> {
  const { ctx } = makeMatCtx(src, Object.assign({ sampleCount: 8 }, opts));
  const m = await ctx.getMeasure('lp');
  return m.value ? m.value.data[0] : m.samples[0];
}

test('an iid sized by an element of sizeof resolves to that dimension', async () => {
  // §07: `sizeof` gives the dimensions, so `sizeof(x)[2]` of a 4x2 matrix is 2.
  const src = `
data = table(x1 = [0.0, 1.0, 0.0, 1.0], x2 = [0.0, 0.0, 1.0, 1.0])
x = colstack([data.x1, data.x2])
beta ~ iid(Normal(0.0, 2.0), sizeof(x)[2])
lp = logdensityof(lawof(beta), [1.0, -0.5])
`;
  const ds = orchestrator.buildDerivations(processSource(src).bindings);
  assert.deepEqual(errors(ds), []);
  const iid = Object.values(ds.derivations).find((d: any) => d.kind === 'iid') as any;
  assert.deepEqual(iid.dims, [2]);
  const want = logNormal(1.0, 0, 2) + logNormal(-0.5, 0, 2);
  const got = await score(src);
  assert.ok(Math.abs(got - want) < 1e-12, `log-density ${got}, closed form ${want}`);
});

test('an iid in a function body sized by a field of loaded data resolves', async () => {
  const src = `
data = load_data("data/d.json", cartprod(k = cartpow(nonnegintegers, 5)))
counts(n, p) = iid(Binomial(n, p), lengthof(data.k))
y ~ counts(6, 0.25)
lp = logdensityof(lawof(y), [3, 1, 2, 0, 4])
`;
  const bundle = { sources: { 'data/d.json': '{"k": [3, 1, 2, 0, 4]}' } };
  const opts = { path: 'model.flatppl', bundle };
  const lifted = processSource(src, opts);
  const ds = orchestrator.buildDerivations(lifted.linkedBindings,
    { moduleRegistry: lifted.linkedModuleRegistry });
  assert.deepEqual(errors(ds), []);
  const iid = Object.values(ds.derivations).find((d: any) => d.kind === 'iid') as any;
  assert.deepEqual(iid.dims, [5]);
  const choose6 = [1, 6, 15, 20, 15, 6, 1];
  const want = [3, 1, 2, 0, 4].reduce((s, k) =>
    s + Math.log(choose6[k]) + k * Math.log(0.25) + (6 - k) * Math.log(0.75), 0);
  const got = await score(src, opts);
  assert.ok(Math.abs(got - want) < 1e-12, `log-density ${got}, closed form ${want}`);
});
