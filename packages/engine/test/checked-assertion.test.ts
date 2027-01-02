'use strict';

// §07 Checked values preserve the value type and join both operand phases.
const { ctxFor } = require('./_ctx-factory.ts');
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { processSource } = require('../index.ts');
const sampler = require('../sampler.ts');

function process(src: any) {
  return processSource(src);
}
const errs = (r: any) => r.diagnostics.filter((d: any) => d.severity === 'error');

test('checked reads promoted contents on each call and declared shapes at load', () => {
  const { query, evaluator } = require('../gradient-inference.ts');
  for (const n of [3, 4]) {
    const source = `d = [1.0, 2.0, 3.0]
n = ${n}
m = n
ok = equal(m, lengthof(d))
outputs = checked(d, ok)
`;
    for (const input of ['n', 'm']) {
      const graph = query(source + 'inputs = ' + input);
      const run = evaluator(graph, input, graph.bindings.get('outputs').ir);
      assert.deepEqual([...run(3).data], [1, 2, 3]);
      assert.throws(() => run(4), /assertion failed/);
      assert.deepEqual([...run(3).data], [1, 2, 3]);
    }
    if (n === 4) assert.throws(() => query(source + 'inputs = d'), /assertion failed/);
  }
});

// =====================================================================
// Type pass-through (typeinfer)
// =====================================================================

test('checked: result type is identical to value (real)', () => {
  const r = process(`
v = 3.0
n = checked(value = v, condition = lt(1.0, 2.0))
`);
  const lb = r.loweredModule.bindings.get('n');
  const t = lb && lb.inferredType;
  assert.ok(t && t.kind === 'scalar' && t.prim === 'real',
    `expected scalar real, got ${JSON.stringify(t)}`);
  assert.equal(errs(r).length, 0, JSON.stringify(errs(r)));
});

test('checked: positional value and condition type through (integer)', () => {
  const r = process(`
k = 5
n = checked(k, equal(2, 2))
`);
  const lb = r.loweredModule.bindings.get('n');
  const t = lb && lb.inferredType;
  assert.ok(t && t.kind === 'scalar' && t.prim === 'integer',
    `expected scalar integer, got ${JSON.stringify(t)}`);
  assert.equal(errs(r).length, 0, JSON.stringify(errs(r)));
});

test('a reified checked draw tests the value being scored', async () => {
  const { ctx } = ctxFor(`
x ~ Exponential(1.0)
good = logdensityof(lawof(checked(x, x > 0.0)), 1.0)
bad = logdensityof(lawof(checked(condition = x > 2.0, value = x)), 1.0)
`, 2);
  assert.deepEqual([...(await ctx.getMeasure('good')).samples], [-1, -1]);
  await assert.rejects(ctx.getMeasure('bad'), /assertion failed/);
});

test('checked: array value types through', () => {
  const r = process(`
xs = external(reals)
data = [1.0, 2.0, 3.0]
n = checked(value = data, condition = equal(lengthof(data), 3))
`);
  const lb = r.loweredModule.bindings.get('n');
  const t = lb && lb.inferredType;
  assert.ok(t && t.kind === 'array', `expected array, got ${JSON.stringify(t)}`);
});

// =====================================================================
// Condition must be a boolean (typeinfer)
// =====================================================================

test('checked: real condition is a type error', () => {
  const r = process(`
n = checked(value = 1.0, condition = 2.0)
`);
  assert.ok(errs(r).some((d: any) => /condition must be a boolean/.test(d.message)),
    JSON.stringify(errs(r)));
});

// =====================================================================
// Static and runtime conditions
// =====================================================================

test('checked: statically false conditions fail even with a non-fixed value', () => {
  for (const call of ['checked(x, false)', 'checked(x, ok)', 'checked.(x, [true, false])']) {
    const r = process(`x ~ Normal(0, 1)\nok = 1 > 2\ny = ${call}`);
    assert.match(errs(r)[0].message, /assertion failed/);
  }
  assert.ok(errs(process('x = checked(1, true, false)')).length);
});

test('checked: a stochastic condition raises the phase of a fixed vector', async () => {
  const { proc, ctx } = ctxFor(`
x ~ Normal(0, 1)
y = checked(condition = isfinite(x), value = [2, 3])
z = checked.(value = [2, 3], condition = [true, x < x])
`, 2);
  assert.deepEqual(errs(proc), []);
  assert.equal(proc.bindings.get('y').phase, 'stochastic');
  assert.equal(proc.bindings.get('y').inferredType.elem.prim, 'integer');
  assert.deepEqual(Array.from((await ctx.getMeasure('y')).samples), [2, 3, 2, 3]);
  await assert.rejects(ctx.getMeasure('z'), /assertion failed/);
});

test('checked: parametric conditions survive a FlatPIR round trip', () => {
  const pir = require('../pir-sexpr.ts');
  const r = process(`
x = elementof(reals)
y = 2.0 * checked(condition = x > 0.0, value = 3.0)
`);
  assert.deepEqual(errs(r), []);
  assert.equal(r.bindings.get('y').phase, 'parametric');
  const { module, diagnostics } = pir.fromSexpr(pir.toSexpr(r.loweredModule));
  assert.deepEqual(diagnostics, []);
  assert.deepEqual(require('../typeinfer.ts').inferTypes(module), []);
  const rhs = module.bindings.get('y').rhs;
  assert.equal(sampler.evaluateExpr(rhs, { x: 1 }), 6);
  assert.throws(() => sampler.evaluateExpr(rhs, { x: 0 }), { modelRefusal: true });
});

test('checked: a FlatPIR density keeps its kernel and assertion', () => {
  const { module, diagnostics } = require('../pir-sexpr.ts').fromSexpr(`
(%module
  (%public p y)
  (%bind p (elementof reals))
  (%bind z (ifelse true (%ref self p)
    (sum (broadcast checked (vector (%ref self p)) (vector (gt (%ref self p) 0.0))))))
  (%bind y (checked
    (builtin_logdensityof Normal (record (%field mu 0.0) (%field sigma 1.0)) (%ref self p))
    (gt (%ref self p) 0.0))))
`);
  assert.deepEqual(diagnostics, []);
  const rhs = module.bindings.get('y').rhs;
  assert.ok(Math.abs(sampler.evaluateExpr(rhs, { p: 1 }) + 0.5 * (1 + Math.log(2 * Math.PI))) < 1e-14);
  assert.throws(() => sampler.evaluateExpr(rhs, { p: -1 }), { modelRefusal: true });
  const branch = module.bindings.get('z').rhs;
  assert.equal(sampler.evaluateExpr(branch, { p: 1 }), 1);
  assert.throws(() => sampler.evaluateExpr(branch, { p: -1 }), { modelRefusal: true });
});

test('checked: every operand checks, unrelated bindings do not', async () => {
  const { proc, ctx } = ctxFor(`
x ~ Normal(0, 1)
__invalid_measure_mass_0 = 7.0
good = checked(__invalid_measure_mass_0, isfinite(x))
a = ifelse(false, checked(1, x < x), 2)
b = land(false, checked(true, x < x))
c = lor(true, checked(false, x < x))
`, 2);
  assert.deepEqual(errs(proc), []);
  assert.deepEqual(Array.from((await ctx.getMeasure('good')).samples), [7, 7]);
  for (const name of ['a', 'b', 'c']) await assert.rejects(ctx.getMeasure(name), /assertion failed/);
});

test('checked: invalid likelihood aborts sampling instead of rejecting a proposal', async () => {
  for (const backend of ['is', 'mh', 'auto']) {
    const { proc, ctx } = ctxFor(`
mu ~ Normal(0, 1)
y ~ Normal(checked(mu, mu < mu), 1)
prior = lawof(record(mu = mu))
L = likelihoodof(kernelof(y, mu), 0.0)
posterior = bayesupdate(L, prior)
`, 32);
    assert.deepEqual(errs(proc), []);
    ctx.inferenceOpts = { backend, chains: 2, draws: 8, warmup: 4, seed: 1 };
    await assert.rejects(ctx.getMeasure('posterior'), /assertion failed/);
  }
});

test('checked: valid fixed-phase boolean condition is clean', () => {
  const r = process(`
v = external(reals)
n = checked(value = v, condition = equal(2, 2))
`);
  assert.equal(errs(r).length, 0, JSON.stringify(errs(r)));
});

// =====================================================================
// Runtime value-preserving guard (sampler.evaluateExpr)
// =====================================================================

const lit = (v: any) => ({ kind: 'lit', value: v });

test('checked: runtime returns value when condition is true', () => {
  const ir = { kind: 'call', op: 'checked', args: [lit(42)],
    kwargs: { condition: lit(true) } };
  assert.equal(sampler.evaluateExpr(ir, {}), 42);
});

test('checked: runtime throws when condition is false', () => {
  const ir = { kind: 'call', op: 'checked', args: [lit(42)],
    kwargs: { condition: lit(false) } };
  assert.throws(() => sampler.evaluateExpr(ir, {}), /assertion failed/);
});

test('checked: runtime with no condition is a plain pass-through', () => {
  const ir = { kind: 'call', op: 'checked', args: [lit(7)], kwargs: {} };
  assert.equal(sampler.evaluateExpr(ir, {}), 7);
});

test('checked: fully-positional runtime form', () => {
  const ir = { kind: 'call', op: 'checked', args: [lit(5), lit(true)] };
  assert.equal(sampler.evaluateExpr(ir, {}), 5);
});

test('checked: a known shape does not turn a stochastic condition into a static error', async () => {
  const { proc, ctx } = ctxFor(`
x ~ iid(Normal(0, 1), 2)
y = checked(1, lengthof(x) == 3)
`, 2);
  assert.deepEqual(errs(proc), []);
  await assert.rejects(ctx.getMeasure('y'), /assertion failed/);
});

test('checked: a finite log weight is checked at the requested point', async () => {
  const { proc, ctx } = ctxFor(`
w(x) = checked(1.0, x > 0.0)
m = logweighted(w, Normal(0.0, 1.0))
good = logdensityof(m, 1.0)
bad = logdensityof(m, -1.0)
`, 1);
  assert.deepEqual(errs(proc), []);
  // At ±1 the Normal log density is -1/2 - log(2π)/2. The log weight adds 1.
  const expected = 0.5 - Math.log(2 * Math.PI) / 2;
  assert.ok(Math.abs((await ctx.getMeasure('good')).samples[0] - expected) < 1e-14);
  await assert.rejects(ctx.getMeasure('bad'), /assertion failed/);
});

test('checked: only an assertion forces an otherwise lazy ifelse operand', () => {
  const { proc, ctx } = ctxFor(`
x = elementof(reals)
guard(z) = checked(2.0, z > 0.0)
plain(z) = integer(z)
apply(g, z, c) = g(z, c)
named = ifelse(true, 2.0, sum(guard.([x])))
dotted = ifelse(true, 2.0, sum(checked.(condition = [x > 0.0], value = 2.0)))
bare = ifelse(true, 2.0, apply(checked, x, x > 0.0))
inline = ifelse(true, 2.0, (z -> checked(2.0, z > 0.0))(x))
lazy = ifelse(true, checked(2.0, isfinite(x)), sum(plain.([x])))
`, 1);
  assert.deepEqual(errs(proc), []);
  const env = { x: -1.25, __resolveFnBody: require('../ir-shared.ts').fnBodyResolver(ctx.bindings) };
  for (const name of ['named', 'dotted', 'bare', 'inline', 'lazy']) {
    const rhs = proc.loweredModule.bindings.get(name).rhs;
    for (const run of [() => sampler.evaluateExpr(rhs, env), () => sampler.compileProfileBody(rhs).evalPoint(env)]) {
      if (name === 'lazy') assert.equal(run(), 2);
      else assert.throws(run, /assertion failed/, name);
    }
  }
});

test('checked preserves the marginal law at the observed point', async () => {
  const { ctx } = ctxFor(`
a ~ Normal(0.0, 1.0)
x ~ Normal(a, 1.0)
u = checked(x, x > 0.0)
v = checked(u, u < 2.0)
k ~ Bernoulli(0.3)
z ~ Normal(1.0 * k, 1.0)
K = kernelof(checked(x, x > 0.0), a = a)
gauss = logdensityof(lawof(v), 1.0)
discrete = logdensityof(lawof(checked(z, true)), 1.0)
pair = logdensityof(lawof(record(a = a, z = u)), record(a = 0.5, z = 1.0))
given = logdensityof(K(0.5), 1.0)
unknown = logdensityof(lawof(checked(x, a > 0.0)), 1.0)
outside = logdensityof(lawof(v), 3.0)
`, 8);
  const c = -Math.log(2 * Math.PI) / 2;
  for (const [name, expected] of Object.entries({
    gauss: c - Math.log(2) / 2 - 0.25,
    discrete: c + Math.log(0.3 + 0.7 * Math.exp(-0.5)),
    pair: 2 * c - 0.25, given: c - 0.125,
  })) {
    const { samples } = await ctx.getMeasure(name);
    for (const score of samples) assert.ok(Math.abs(score - expected) < 1e-14, name);
  }
  await assert.rejects(ctx.getMeasure('unknown'), /integrated draw/);
  await assert.rejects(ctx.getMeasure('outside'), /assertion failed/);
});

test('checked kernel likelihood binds observations and parameters before scoring', async () => {
  for (const [body, point] of [
    ['checked(x, x > 0.0)', '1.0'],
    ['checked(x, a > 0.0)', 'obs'],
    ['record(z = z)', 'record(z = obs)'],
  ]) {
    const { ctx } = ctxFor(`
a ~ Normal(0.0, 1.0)
x ~ Normal(a, 1.0)
z = checked(x, x > 0.0)
obs = 1.0
K = kernelof(${body}, a = a)
L = likelihoodof(K, ${point})
score = logdensityof(L, record(a = 0.5))
`, 8);
    const { samples } = await ctx.getMeasure('score');
    for (const v of samples) assert.ok(Math.abs(v + 1.0439385332046727) < 1e-14);
  }
});

test('checked kernel observations apply to every posterior backend', async () => {
  for (const backend of ['is', 'mh', 'auto']) {
    const { ctx } = ctxFor(`
a ~ Normal(0.0, 1.0)
h ~ Normal(0.0, 1.0)
x ~ Normal(a, 1.0)
K = kernelof(checked(x, x > 0.0), a = a)
H = kernelof(checked(x, h > 0.0), a = a)
prior = lawof(record(a = a))
good = bayesupdate(likelihoodof(K, 0.3), prior)
bad = bayesupdate(likelihoodof(K, -0.3), prior)
hidden = bayesupdate(likelihoodof(H, 0.3), prior)
`, 128);
    ctx.inferenceOpts = { backend, chains: 1, draws: 64, warmup: 32, seed: 1 };
    const { fields } = await ctx.getMeasure('good');
    assert.ok(fields.a.samples.length > 0 && fields.a.samples.every(Number.isFinite));
    await assert.rejects(ctx.getMeasure('bad'), /assertion failed/);
    await assert.rejects(ctx.getMeasure('hidden'), /integrated draw/);
  }
});

test('likelihood checks stay outside the integral over a hidden Normal parent', async () => {
  const { ctx } = ctxFor(`
a ~ Normal(0.0, 1.0)
h ~ Normal(a, 1.0)
x ~ Normal(h, 1.0)
K = kernelof(checked(x, x > 0.0), a = a)
P = kernelof(checked(x, a > 0.0), a = a)
prior = lawof(record(a = a))
L = likelihoodof(K, 1.0)
score = logdensityof(L, record(a = 0.5))
bad = logdensityof(likelihoodof(P, 1.0), record(a = -0.5))
good = bayesupdate(L, prior)
fail = bayesupdate(likelihoodof(K, -0.3), prior)
`, 128);
  const { samples } = await ctx.getMeasure('score');
  for (const v of samples) assert.ok(Math.abs(v + 1.3280121234846454) < 1e-14);
  await assert.rejects(ctx.getMeasure('bad'), /assertion failed/);
  ctx.inferenceOpts = { backend: 'mh', chains: 1, draws: 64, warmup: 32, seed: 1 };
  const { fields } = await ctx.getMeasure('good');
  assert.ok(fields.a.samples.length > 0 && fields.a.samples.every(Number.isFinite));
  await assert.rejects(ctx.getMeasure('fail'), /assertion failed/);
});
