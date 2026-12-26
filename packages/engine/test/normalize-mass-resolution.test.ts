'use strict';

// A bare `normalize(M)` that reaches the density walker has to know Z = totalmass(M):
// density(normalize(M), x) = density(M, x) - log Z. The walker used to resolve Z for
// a truncation, a weighting and a mixture only, and scored every other measure with
// Z = 1 — `normalize(joint(weighted(2, Normal(0, 1)), weighted(3, Normal(1, 2))))` came
// out log 6 too high, and so did a pushfwd, locscale, relabel or record around a
// weighted base. A Z it cannot resolve is now refused, naming the measure and its
// source position.
//
// ORACLE: closed form. Every weighted base below is a probability measure scaled by
// a constant, so the normalised density is the probability measure's own density —
// log N(x; m, s) = -log(s sqrt(2 pi)) - ((x - m) / s)^2 / 2 — and a raw (unnormalised)
// score exceeds it by exactly log(weight).

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { ctxFor } = require('./_ctx-factory.ts');
const density = require('../density.ts');
const { parseSetIR } = require('../ir-shared.ts');

const logN = (x: number, m = 0, s = 1) => -0.5 * Math.log(2 * Math.PI) - Math.log(s) - 0.5 * ((x - m) / s) ** 2;

function near(got: number, want: number, tol = 1e-12) {
  assert.ok(Math.abs(got - want) < tol, `got ${got}, want ${want}`);
}

const lit = (value: any) => ({ kind: 'lit', value });
const call = (op: string, ...args: any[]) => ({ kind: 'call', op, args });
const normal = (m: number, s: number) => call('Normal', lit(m), lit(s));
const weighted = (w: number, m: any) => call('weighted', lit(w), m);
const opts = { parseSet: (set: any) => parseSetIR(set, null), resolveMeasureRef: () => null };
const score = (ir: any, point: any) => density.logDensity(ir, point, {}, opts);

test('a restriction checks the parameters of each law before computing its mass', async () => {
  for (const [law, mass] of [
    ['Weibull(2.0, s)', Math.exp(-4) - Math.exp(-9)],
    ['Rayleigh(scale = s)', Math.exp(-2) - Math.exp(-4.5)],
  ] as const) {
    for (const [base, cut, expected] of [
      [law, 'interval(2.0, 3.0)', mass],
      [`iid(${law}, 2)`, 'cartpow(interval(2.0, 3.0), 2)', mass ** 2],
    ] as const) {
      const source = `m = totalmass(truncate(${base}, ${cut}))`;
      for (const scale of ['-1.0', '0.0']) {
        const { ctx } = ctxFor(`s = ${scale}\n${source}`, 2);
        await assert.rejects(ctx.getMeasure('m'), /parameter 'scale'.*outside its declared value set posreals/);
      }
      const { ctx } = ctxFor(`s = 1.0\n${source}`, 2);
      const m = await ctx.getMeasure('m');
      near(m.value ? m.value.data[0] : m.samples[0], expected);
    }
  }
});

async function batched(measure: string, pts: string) {
  const { ctx } = ctxFor(`M = ${measure}\nlp = broadcast(logdensityof, M, ${pts})\n`, 1);
  const m = await ctx.getMeasure('lp');
  return Array.from(m.value ? m.value.data : m.samples) as number[];
}

test('a repeated observation binds only the datum and leaves its weight parameters live', () => {
  const ref = (name: string) => ({ kind: 'ref', ns: 'self', name });
  const fn = { kind: 'call', op: 'functionof', params: ['x'],
    body: call('add', lit(1), call('mul', ref('p'), ref('x'))) };
  const law = call('weighted', fn, call('Exponential', lit(1)));
  for (const [x, p] of [[0.7, 0.1], [0.7, 0.5], [0.2, 0.5], [0.7, 0.2]]) {
    const [lp] = density.logDensityN(law, x, { p: Float64Array.of(p) }, 1, opts);
    near(lp, -x + Math.log1p(x*p));
  }
});

test('a joint of weighted parts divides by the product of the weights', async () => {
  const want = [logN(0.5) + logN(1, 1, 2), logN(1) + logN(-1, 1, 2)];
  const joint = await batched('normalize(joint(weighted(2.0, Normal(0, 1)), weighted(3.0, Normal(1, 2))))',
    '[[0.5, 1.0], [1.0, -1.0]]');
  joint.forEach((got, i) => near(got, want[i]));
  const nested = await batched('normalize(weighted(2.0, joint(Normal(0, 1), Normal(1, 2))))',
    '[[0.5, 1.0], [1.0, -1.0]]');
  nested.forEach((got, i) => near(got, want[i]));
});

test('a record joint divides by the product of the weights', async () => {
  const got = await batched('normalize(joint(a = weighted(2.0, Normal(0, 1)), b = Normal(1, 2)))',
    '[record(a = 0.5, b = 1.0), record(a = 1.0, b = -1.0)]');
  near(got[0], logN(0.5) + logN(1, 1, 2));
  near(got[1], logN(1) + logN(-1, 1, 2));
});

test('an iid plate of a weighted measure divides by weight^n', async () => {
  // iid(Exponential(1), 2) has density exp(-x1 - x2).
  const got = await batched('normalize(weighted(2.0, iid(Exponential(1.0), 2)))',
    '[[0.5, 1.0], [1.0, 2.0]]');
  near(got[0], -1.5);
  near(got[1], -3);
});

test('a weighted Dirac normalises to mass 1 at its atom and -Infinity elsewhere', async () => {
  const got = await batched('normalize(weighted(2.0, Dirac(1.0)))', '[1.0, 2.0]');
  near(got[0], 0);
  assert.equal(got[1], -Infinity);
});

test('a weight that is a function of the variate is still normalised by its integral', async () => {
  // fn(exp(-_)) over [0, 2] integrates to 1 - exp(-2): the density at x is exp(-x) / (1 - exp(-2)).
  const got = await batched('normalize(weighted(fn(exp(-_)), Lebesgue(interval(0, 2))))', '[1.0, 1.5]');
  // The integral is an adaptive quadrature (relative tolerance 1e-8), not a closed form.
  near(got[0], -1 - Math.log(1 - Math.exp(-2)), 1e-7);
  near(got[1], -1.5 - Math.log(1 - Math.exp(-2)), 1e-7);
});

test('a constant reference density cancels between a weighted law and its integral', async () => {
  // Integrating x on [0,b] gives b²/2. For (x−a)₊ the integral is (b−a)²/2.
  for (const [b, w, point, expected] of [
    [2, 'fn(_)', '1.0', 1 / 2],
    [4, 'fn(_)', '1.0', 1 / 8],
    [2, 'fn(max(_ - 0.5, 0.0))', '1.5', 8 / 9],
    [2, 'fn(max(_ - 1.0, 0.0))', '1.5', 1],
  ] as const) {
    const box = `interval(0.0,${b}.0)`;
    for (const base of [`Uniform(${box})`, `Lebesgue(${box})`, `logweighted(log(3.0),Uniform(${box}))`]) {
      const [got] = await batched(`normalize(weighted(${w},${base}))`, `[${point}]`);
      near(Math.exp(got), expected, 1e-10 * expected);
    }
  }
});

test('weighted interval mass and normalization keep the original density after maps and cuts', async () => {
  const phi = (x: number) => Math.exp(logN(x));
  for (const [base, mass, density] of [
    ['Uniform(interval(0.0,2.0))', 1, 0.5],
    ['pushfwd(fn(2.0 * _),Uniform(interval(0.0,1.0)))', 1, 0.5],
    ['pushfwd(fn(2.0 - 2.0 * _),Lebesgue(unitinterval))', 1, 0.5],
    ['truncate(Uniform(interval(0.0,4.0)),interval(0.0,2.0))', 0.5, 0.5],
    // ∫ xφ(x) dx = −φ(x).
    ['truncate(Normal(0.0,1.0),interval(0.0,2.0))', phi(0) - phi(2), phi(1) / (phi(0) - phi(2))],
  ] as const) {
    const { ctx } = ctxFor(`M = weighted(fn(_),${base})
      z = totalmass(M)
      p = densityof(normalize(M),1.0)`, 2);
    near((await ctx.getMeasure('z')).samples[0], mass);
    near((await ctx.getMeasure('p')).samples[0], density);
  }
});

test('fixed scalar weights retain their mass across cuts, maps and constant factors', async () => {
  const phi = (x: number) => Math.exp(logN(x));
  const normal = 'Normal(0.0,1.0)';
  const cut = 'interval(0.0,2.0)';
  const moment = phi(0) - phi(2);
  // Completing the square gives exp(x)φ(x) = exp(1/2)φ(x−1).
  const cdf = (x: number) => 0.5 * require('@stdlib/math-base-special-erfc')(-x / Math.SQRT2);
  const a = Math.log(2);
  const logNormalMoment = Math.exp(0.5) * (cdf(a - 1) - cdf(-a - 1));
  for (const [law, mass, numerator] of [
    [`truncate(weighted(2.0,${normal}),${cut})`, 2 * (cdf(2) - 0.5), 2 * phi(1)],
    [`weighted(2.0,truncate(${normal},${cut}))`, 2 * (cdf(2) - 0.5), 2 * phi(1)],
    [`truncate(logweighted(0.5,Uniform(interval(0.0,4.0))),${cut})`, Math.exp(0.5) / 2, Math.exp(0.5) / 4],
    [`weighted(fn(_),truncate(weighted(2.0,${normal}),${cut}))`, 2 * moment, 2 * phi(1)],
    [`weighted(2.0,weighted(fn(_),truncate(${normal},${cut})))`, 2 * moment, 2 * phi(1)],
    [`weighted(fn(_),truncate(logweighted(0.5,Uniform(interval(0.0,4.0))),${cut}))`, Math.exp(0.5)/2, Math.exp(0.5)/4],
    [`weighted(fn(_),truncate(${normal},nonnegreals))`, phi(0), phi(1)],
    [`weighted(fn(exp(_)),${normal})`, Math.exp(0.5), Math.E * phi(1)],
    ['weighted(fn(_),Exponential(1.0))', 1, Math.exp(-1)],
    [`weighted(fn(_),truncate(pushfwd(fn(exp(_)),${normal}),interval(0.5,2.0)))`, logNormalMoment, phi(0)],
    // ∫₁² 3x⁻³ dx = 9/8.
    ['weighted(fn(_),truncate(Pareto(3.0,1.0),interval(1.0,2.0)))', 9 / 8, 3],
  ] as const) {
    for (const count of [2, 16]) {
      const { ctx } = ctxFor(`M = ${law}\nz = totalmass(M)\np = densityof(normalize(M),1.0)`, count);
      near((await ctx.getMeasure('z')).samples[0], mass, 1e-10 * mass);
      near((await ctx.getMeasure('p')).samples[0], numerator / mass, 1e-10 * numerator / mass);
    }
  }
});

test('the normalizer uses the full volume of a uniform box', async () => {
  // The weight x+y has mean (a+b)/2 on [0,a] × [0,b].
  for (const [set, expected] of [
    ['cartprod(interval(0.0,2.0),interval(0.0,4.0))', 2 / (8 * 3)],
    ['cartpow(interval(0.0,2.0),2)', 2 / (4 * 2)],
  ] as const) {
    const [got] = await batched(`normalize(weighted(v -> v[1]+v[2], Uniform(${set})))`, '[[1.0,1.0]]');
    near(Math.exp(got), expected, 1e-10 * expected);
  }
});

test('pushfwd, locscale and relabel keep the mass of their base', () => {
  const exp = { ...call('pushfwd', { kind: 'ref', ns: 'self', name: 'f' }, weighted(2, normal(0, 1))),
    bijection: { fInv: { body: call('log', { kind: 'ref', ns: '%local', name: 'y' }), paramName: 'y' },
      logVolume: { kind: 'fn', body: { kind: 'ref', ns: '%local', name: 'x' }, paramName: 'x' } } };
  // LogNormal(0, 1): log N(log y) - log y.
  near(score(call('normalize', exp), 1.5), logN(Math.log(1.5)) - Math.log(1.5));
  near(score(exp, 1.5), Math.log(2) + logN(Math.log(1.5)) - Math.log(1.5));
  near(score(call('normalize', call('locscale', weighted(2, normal(0, 1)), lit(1), lit(3))), 2.0),
    logN(2, 1, 3));
  near(score(call('normalize', call('relabel', weighted(2, normal(0, 1)), call('vector', lit('x')))), 0.5),
    logN(0.5));
});

test('draw, lawof and a nested normalize keep the mass of their base', () => {
  near(score(call('normalize', call('draw', weighted(2, normal(0, 1)))), 0.5), logN(0.5));
  near(score(call('normalize', call('lawof', weighted(2, normal(0, 1)))), 0.5), logN(0.5));
  near(score(call('normalize', call('normalize', weighted(2, normal(0, 1)))), 0.5), logN(0.5));
});

test('a record of a weighted part divides by its weight, with the parts named or positional', () => {
  const field = (name: string, value: any) => ({ name, value });
  const fields = { kind: 'call', op: 'joint', args: [],
    fields: [field('a', weighted(2, normal(0, 1))), field('b', normal(1, 2))] };
  near(score(call('normalize', fields), { a: 0.5, b: 1.0 }), logN(0.5) + logN(1, 1, 2));
  near(score(call('normalize', call('joint', weighted(2, normal(0, 1)), normal(1, 2))), [0.5, 1.0]),
    logN(0.5) + logN(1, 1, 2));
});

test('a mixture of mixtures resolves its mass through the nested weights', () => {
  // 0.25 N(0, 1) + 0.75 N(1, 2) carries mass 1 inside a select; the outer weight is 4.
  const inner = { kind: 'call', op: 'select', logweights: null, branches: [
    call('logweighted', lit(Math.log(0.25)), normal(0, 1)), call('logweighted', lit(Math.log(0.75)), normal(1, 2))] };
  const mix = (x: number) => Math.log(0.25 * Math.exp(logN(x)) + 0.75 * Math.exp(logN(x, 1, 2)));
  near(score(call('normalize', weighted(4, inner)), 0.5), mix(0.5));
});

function refusal(ir: any, point: any, message: RegExp) {
  assert.throws(() => score(ir, point), (err: any) => {
    assert.match(err.message, message);
    assert.equal(err.modelRefusal, true);
    return true;
  });
}

test('a measure whose mass is not known is refused, naming it and its position', () => {
  const at = (ir: any) => ({ ...ir, loc: { start: { line: 4, col: 6 }, end: { line: 4, col: 30 } } });
  // §09: ContinuedPoisson is not normalised, so normalize needs its quadrature mass.
  refusal(at(call('normalize', call('ContinuedPoisson', lit(3)))), 1, /normalize\(ContinuedPoisson\) at 5:7 — its total mass Z is not known/);
  refusal(call('normalize', call('joint', weighted(2, normal(0, 1)), call('ContinuedPoisson', lit(3)))),
    [0.5, 1], /normalize\(joint\)/);
  refusal(call('normalize', call('iid', call('ContinuedPoisson', lit(3)), lit(2))), [1, 2], /normalize\(iid\)/);
  refusal(call('normalize', { kind: 'call', target: { ns: 'm', name: 'Mystery' }, args: [] }), 1, /normalize\(Mystery\)/);
  refusal(call('normalize', call('Lebesgue', call('interval', lit(0), lit(2)))), 1, /normalize\(Lebesgue\)/);
  refusal(call('normalize', call('weighted', call('functionof', lit(1)), normal(0, 1))), 0.5, /normalize\(weighted\)/);
  refusal(call('normalize', weighted(2, { kind: 'ref', ns: 'self', name: 'q' })), 0.5, /normalize\(weighted\)/);
});

test('a probability leaf is its own normalisation', () => {
  near(score(call('normalize', normal(1, 2)), 0.5), logN(0.5, 1, 2));
});

test('a truncation whose bounds follow a per-atom parameter is normalised atom by atom', () => {
  // Normal(theta, 1) restricted to [0, 5] has mass Phi(5 - theta) - Phi(-theta).
  const phi = (x: number) => 0.5 * (1 + erf(x / Math.SQRT2));
  const theta = { kind: 'ref', ns: 'self', name: 'theta' };
  const ir = call('normalize', call('truncate', call('Normal', theta, lit(1)),
    call('interval', lit(0), lit(5))));
  const thetas = [0.0, 1.5];
  const got = density.logDensityN(ir, 1.0, { theta: thetas }, 2, opts);
  thetas.forEach((t, i) => near(got[i], logN(1, t, 1) - Math.log(phi(5 - t) - phi(-t)), 1e-9));
});

// Abramowitz-Stegun 7.1.26 is too coarse for 1e-9; use the series for |x| < 4 and the
// continued fraction beyond.
function erf(x: number): number {
  const ax = Math.abs(x);
  let value: number;
  if (ax < 4) {
    let term = ax; let sum = ax;
    for (let n = 1; n < 200; n++) { term *= -ax * ax / n; sum += term / (2 * n + 1); }
    value = 2 / Math.sqrt(Math.PI) * sum;
  } else {
    let f = 0;
    for (let k = 60; k >= 1; k--) f = k / 2 / (ax + f);
    value = 1 - Math.exp(-ax * ax) / Math.sqrt(Math.PI) / (ax + f);
  }
  return x < 0 ? -value : value;
}

test('a truncation whose bound comes from the environment is normalised at that value', () => {
  const bound = { kind: 'ref', ns: 'self', name: 'b' };
  const ir = call('normalize', call('truncate', normal(0, 1), call('interval', lit(0), bound)));
  const phi = (x: number) => 0.5 * (1 + erf(x / Math.SQRT2));
  near(density.logDensity(ir, 1.0, { b: 2 }, opts), logN(1) - Math.log(phi(2) - 0.5), 1e-9);
});

test('normalizers of a measure held constant over many points are resolved once', () => {
  const hoisted = density.hoistNormalizers(call('normalize', weighted(2, normal(0, 1))), opts, {}, ['x']);
  assert.equal(hoisted.op, 'logweighted');
  assert.equal(hoisted.fromNormalize, true);
  near(hoisted.args[0].value, -Math.log(2));
  near(score(hoisted, 0.5), logN(0.5));
  // Inside a joint and under a weight, the nested normalizer is resolved too; the joint's
  // own normalizer needs Z(joint) = 1 * 2, and the outer weight 3 cancels.
  const nested = call('normalize', weighted(3, call('joint', call('normalize', weighted(2, normal(0, 1))), normal(1, 2))));
  const flat = density.hoistNormalizers(nested, opts, {}, ['x']);
  assert.equal(flat.op, 'logweighted');
  near(score(flat, [0.5, 1.0]), logN(0.5) + logN(1, 1, 2));
  const inner = flat.args[1].args[1].args[0];
  assert.equal(inner.op, 'logweighted');
});

test('a normalizer whose mass is not known is left for the walker to refuse', () => {
  const unknown = call('normalize', call('ContinuedPoisson', lit(3)));
  assert.equal(density.hoistNormalizers(unknown, opts, {}, ['x']), unknown);
  const wrapped = weighted(2, unknown);
  assert.equal(density.hoistNormalizers(wrapped, opts, {}, ['x']), wrapped);
});

test('a normalizer that follows the broadcast parameter keeps its per-point mass', () => {
  const rate = { kind: 'ref', ns: '%local', name: 'rate' };
  const dependent = call('normalize', weighted(2, call('Normal', rate, lit(1))));
  assert.equal(density.hoistNormalizers(dependent, opts, {}, ['rate']), dependent);
  // The same measure with the parameter bound elsewhere is constant and is resolved.
  assert.equal(density.hoistNormalizers(dependent, opts, {}, ['other']).op, 'logweighted');
});

test('a measure operand that cannot be resolved is left as written', () => {
  const unresolved = weighted(2, { kind: 'ref', ns: 'self', name: 'q' });
  assert.equal(density.hoistNormalizers(unresolved, opts, {}, ['x']), unresolved);
});

const emptyCut = 'truncate(Uniform(interval(0.0,1.0)),interval(2.0,3.0))';
const weightedEmpty = `weighted(fn(_),${emptyCut})`;

test('empty terms add no mass and supply no draws to a superposition', async () => {
  const normal = 'Normal(0.0,1.0)';
  const emptyCount = 'truncate(Poisson(1.0),interval(0.2,0.8))';
  for (const [terms, mass, density] of [
    [`${emptyCut},${normal}`, 1, Math.exp(logN(1))],
    [`${weightedEmpty},${normal}`, 1, Math.exp(logN(1))],
    [`${weightedEmpty},weighted(fn(_^2),${normal})`, 1, Math.exp(logN(1))],
    [`weighted(3.0,${normal}),${weightedEmpty}`, 3, Math.exp(logN(1))],
    [`superpose(${emptyCut},${weightedEmpty}),${normal}`, 1, Math.exp(logN(1))],
    [`weighted(fn(_),${emptyCount}),Poisson(1.0)`, 1, Math.exp(-1)],
    // A cut retaining half the uniform contributes 1/2 to mass and 1 at x=1.
    [`truncate(Uniform(interval(0.0,1.0)),interval(0.5,1.0)),${normal}`, 1.5, (1 + Math.exp(logN(1))) / 1.5],
  ] as const) {
    const { ctx } = ctxFor(`M = superpose(${terms})
      z = totalmass(M)
      p = densityof(normalize(M),1.0)
      x ~ normalize(M)`, 64);
    near((await ctx.getMeasure('z')).samples[0], mass);
    near((await ctx.getMeasure('p')).samples[0], density);
    assert.ok((await ctx.getMeasure('x')).samples.every(Number.isFinite), terms);
  }
});

test('weighting a sum integrates only over occupied intervals', async () => {
  // ∫₀∞ x exp(−x) dx = 1.
  for (const terms of [`${emptyCut},Exponential(1.0)`, `Exponential(1.0),${weightedEmpty}`]) {
    const { ctx } = ctxFor(`M = weighted(fn(_),superpose(${terms}))
      z = totalmass(M)
      p = densityof(normalize(M),1.0)
      x ~ normalize(M)`, 2);
    near((await ctx.getMeasure('z')).samples[0], 1, 1e-9);
    near((await ctx.getMeasure('p')).samples[0], Math.exp(-1), 1e-9);
    assert.ok((await ctx.getMeasure('x')).samples.every(Number.isFinite));
  }
});

test('an empty restriction or sum has mass zero and cannot be normalized or sampled', async () => {
  for (const m of [emptyCut, weightedEmpty, `superpose(${emptyCut},${weightedEmpty})`]) {
    const { ctx } = ctxFor(`M = ${m}
      z = totalmass(M)
      x ~ M
      y ~ normalize(M)
      p = densityof(normalize(M),1.0)`, 8);
    assert.equal((await ctx.getMeasure('z')).samples[0], 0);
    for (const name of ['x', 'y', 'p']) await assert.rejects(() => ctx.getMeasure(name), /mass/);
  }
});

test('a product cannot draw from a zero sum', async () => {
  const { ctx } = ctxFor(`M = superpose(${emptyCut},${weightedEmpty})
    x ~ iid(M,2)
    y ~ normalize(iid(M,2))
    z, r = rand(iid(M,2),rnginit([1,2,3,4]))`, 8);
  for (const name of ['x', 'y', 'z']) await assert.rejects(() => ctx.getMeasure(name), /zero mass/);
});

test('fixed sums, cuts and products of weights integrate independently of the draw count', async () => {
  const N = 'Normal(0.0,1.0)', P = 'Poisson(2.0)';
  const square = (base: string) => `weighted(fn(_^2),${base})`;
  const phi = Math.exp(logN(1));
  // E[X²] is λ²+λ for Poisson, 2 for unit Exponential and 1 for
  // standard Normal. Symmetry gives its half moment, E[X⁴] is 3.
  for (const [law, mass, atOne] of [
    [square(P), 6, 2 * Math.exp(-2)],
    [`weighted(fn(2.0^_),${P})`, Math.exp(2), 4 * Math.exp(-2)],
    [`weighted(fn(_^2),truncate(${P},interval(1.0,inf)))`, 6, 2 * Math.exp(-2)],
    [`superpose(Poisson(0.1),weighted(fn(100.0*_^2),Poisson(0.01)))`,
      2.01, 0.1 * Math.exp(-0.1) + Math.exp(-0.01)],
    [`superpose(${P},${square(P)})`, 7, 4 * Math.exp(-2)],
    [`superpose(weighted(0.0,${N}),${square(N)})`, 1, phi],
    [`superpose(${square(N)},weighted(2.0,${N}))`, 3, 3 * phi],
    [square(`superpose(${N},Exponential(1.0))`), 3, phi + Math.exp(-1)],
    [square(square(N)), 3, phi],
    [`weighted(fn(_),pushfwd(fn(exp(0.5*_)),${N}))`, Math.exp(0.125), 2 * Math.exp(logN(0))],
    [`superpose(${N},pushfwd(fn(2.0*_),${square(N)}))`, 2, phi + Math.exp(logN(0.5)) / 8],
    [`weighted(fn(_),weighted(fn(max(_,0.0)),${N}))`, 0.5, phi],
    [square(`weighted(2.0,${square(N)})`), 6, 2 * phi],
    [`truncate(${square(N)},interval(0.0,inf))`, 0.5, phi],
    [`superpose(${N},truncate(${square(N)},interval(0.0,inf)))`, 1.5, 2 * phi],
    [`superpose(truncate(${N},interval(3.0,2.0)),${N})`, 1, phi],
  ] as const) {
    const { ctx } = ctxFor(`M = ${law}
      z = totalmass(M)
      p = densityof(normalize(M),1)`, 2);
    near((await ctx.getMeasure('z')).samples[0], mass, 1e-9);
    near((await ctx.getMeasure('p')).samples[0], atOne / mass, 1e-9);
  }
});

test('independent products multiply the integrals of their weights', async () => {
  const m = 'weighted(fn(_^2),Normal(0.0,2.0))';
  for (const law of [`joint(${m}, ${m})`, `iid(${m}, 2)`]) {
    const { ctx } = ctxFor(`z = totalmass(${law})`, 2);
    near((await ctx.getMeasure('z')).samples[0], 16, 1e-9);
  }
});

test('a rare weighted tail contributes to mass and draws even when ordinary draws miss it', async () => {
  const { makeMatCtx } = require('./_materialise-helpers.ts');
  const { ctx } = makeMatCtx(`M = superpose(Normal(0.0,1.0),
    truncate(weighted(fn(1000.0*_^2),Normal(0.0,1.0)),interval(3.0,inf)))
    z = totalmass(M)
    x ~ normalize(M)`, { sampleCount: 100, rootSeed: 413 });
  // Integration by parts gives ∫₃∞ x² φ(x) dx = 3 φ(3) + P(X≥3).
  const tail = 0.5 * require('@stdlib/math-base-special-erfc')(3 / Math.SQRT2);
  const mass = 1 + 1000 * (3 * Math.exp(logN(3)) + tail);
  near((await ctx.getMeasure('z')).samples[0], mass, 1e-8);
  const draws = (await ctx.getMeasure('x')).samples;
  assert.ok(draws.every(Number.isFinite));
  assert.ok(draws.filter((x: number) => x >= 3).length > 80);
});

test('a sum of only empty weighted cuts has zero mass and no normalized density', async () => {
  for (const base of ['Normal(0.0,1.0)', 'Poisson(2.0)']) {
    const empty = `weighted(fn(_^2),truncate(${base},interval(3.0,2.0)))`;
    const { ctx } = ctxFor(`M = superpose(${empty},${empty})
      z = totalmass(M)
      p = densityof(normalize(M),1)
      lp = logdensityof(normalize(M),1)
      x ~ normalize(M)`, 2);
    assert.equal((await ctx.getMeasure('z')).samples[0], 0);
    for (const name of ['p', 'lp', 'x']) {
      await assert.rejects(() => ctx.getMeasure(name), (e: any) => {
        assert.match(e.message, /mass/);
        assert.doesNotMatch(e.message, /__anon|truncateSampleN/);
        return true;
      });
    }
  }
});

test('missed positive count atoms are sampled from their weighted PMF', async () => {
  const count = 'Poisson(0.01)';
  const square = `weighted(fn(_^2),${count})`;
  // The atom at zero cannot occur. A proposal from the original law
  // would miss all positive atoms with probability exp(−0.02).
  for (const term of [square, `weighted(2.0,${square})`, `truncate(${square},interval(0.0,inf))`]) {
    const { ctx } = ctxFor(`x ~ normalize(superpose(weighted(0.0,${count}),${term}))`, 2);
    assert.ok((await ctx.getMeasure('x')).samples.every((k: number) => Number.isInteger(k) && k > 0));
  }
});

test('fixed restrictions remove exactly the points outside the set', async () => {
  const cut = 'interval(0.0,1.0)';
  const normal = 'Normal(0.0,1.0)';
  const vector = 'iid(Normal(0.0,1.0),2)';
  for (const [law, mass] of [
    [`superpose(${normal},D)`, 1],
    [`superpose(weighted(0.5,D),${normal})`, 1],
    [`superpose(${normal},truncate(pushfwd(fn(2.0*_),Dirac(2.0)),${cut}))`, 1],
    [`superpose(${normal},truncate(superpose(Dirac(2.0),Dirac(3.0)),${cut}))`, 1],
    [`superpose(${normal},truncate(Dirac(0.5),${cut}))`, 2],
    [`superpose(${vector},truncate(Dirac([0.5,2.0]),cartpow(${cut},2)))`, 1],
    [`superpose(${vector},truncate(Dirac([0.5,0.5]),cartpow(${cut},2)))`, 2],
    [`superpose(${vector},iid(weighted(0.0,Dirac(2.0)),2))`, 1],
    [`truncate(superpose(Uniform(${cut}),Dirac(2.0)),${cut})`, 1],
  ] as const) {
    const { ctx } = ctxFor(`D = truncate(Dirac(2.0),${cut})
      M = ${law}
      z = totalmass(M)
      x ~ normalize(M)`, 128);
    near((await ctx.getMeasure('z')).samples[0], mass);
    const draws = (await ctx.getMeasure('x')).samples;
    assert.ok(draws.every((x: number) => Number.isFinite(x) && x !== 2), law);
    assert.equal(draws.includes(0.5), mass === 2, law);
  }
});

test('a cut on a weighted point contributes the retained weight in either order', async () => {
  for (const hi of [2, 4]) {
    const { ctx } = ctxFor(`D = Dirac(3.0)
      C = interval(0.0,${hi}.0)
      A = truncate(weighted(x -> x*x,D),C)
      B = weighted(x -> x*x,truncate(D,C))
      a = totalmass(superpose(Normal(0.0,1.0),A))
      b = totalmass(superpose(Normal(0.0,1.0),B))`, 2);
    for (const name of ['a','b']) near((await ctx.getMeasure(name)).samples[0], hi < 3 ? 1 : 10);
  }
});

test('a superposition cannot use a sampled acceptance rate as the mass of a cut', async () => {
  const src = `K = t -> Normal(t,1.0)
    cut = truncate(jointchain(Normal(0.0,1.0),K),cartpow(unitinterval,2))
    rest = iid(Normal(0.0,1.0),2)
    z = totalmass(superpose(cut,rest))`;
  for (const n of [2, 37, 501]) {
    const { ctx } = ctxFor(src, n);
    await assert.rejects(ctx.getMeasure('z'), /uncertified mass/);
  }
});

test('Poisson weighted masses and normalized densities agree with direct PMF sums', async () => {
  // p(k+1) = 2 p(k)/(k+1). The terms past 80 are below 1e-70
  // even with the largest exponential tilt below.
  const p = [Math.exp(-2)];
  for (let k = 1; k <= 80; k++) p.push(p[k-1] * 2 / k);
  for (const [expr, w] of [
    ['(x-1.0)^2', x => (x-1)**2],
    ['x^2-x', x => x*x-x],
    ['x*(x-1.0)*(x-2.0)', x => x*(x-1)*(x-2)],
    ['x^2-3.0*x+2.0', x => x*x-3*x+2],
    ['sqrt(x)', Math.sqrt],
    ['abs(x-2.0)', x => Math.abs(x-2)],
    ['abs(x-4.5)^3', x => Math.abs(x-4.5)**3],
    ['2.0+sin(x)', x => 2+Math.sin(x)],
    ['exp(-abs(x-2.0))', x => Math.exp(-Math.abs(x-2))],
    ['min(x,4.0)', x => Math.min(x,4)],
    ['floor(x/2.0)', x => Math.floor(x/2)],
    ['log1p(x)^2', x => Math.log1p(x)**2],
    ['sqrt(x)*x', x => Math.sqrt(x)*x],
    ['(1.0+x)^(-1.0)', x => 1/(1+x)],
    ['x/(1.0+x)', x => x/(1+x)],
    ['log(1.0+x)', Math.log1p],
    ['x*2.0^x', x => x*2**x],
    ['0.5^x*x^2', x => 0.5**x*x*x],
    ['exp(-0.1*x^2)', x => Math.exp(-0.1*x*x)],
    ['ifelse(x>2.5,1.0,0.0)', x => +(x > 2.5)],
    ['densityof(Poisson(2.0),x)', x => p[x]],
  ] as [string, (x: number) => number][]) {
    const mass = p.reduce((z, pk, k) => z + pk * w(k), 0);
    const { ctx } = ctxFor(`M = weighted(x -> ${expr},Poisson(2.0))
      z = totalmass(M)
      q = densityof(normalize(M),3)`, 2);
    near((await ctx.getMeasure('z')).samples[0], mass);
    near((await ctx.getMeasure('q')).samples[0], p[3] * w(3) / mass);
  }
});

test('bounded count weights retain the normalized draw law through zeros and oscillations', async () => {
  for (const [expr, w] of [
    ['sin(_)^2', x => Math.sin(x)**2],
    ['1.0+sin(_)', x => 1+Math.sin(x)],
    ['invlogit(_-2.0)', x => 1/(1+Math.exp(2-x))],
  ] as [string, (x: number) => number][]) {
    let mass = 0, first = 0, p = Math.exp(-2);
    for (let k = 0; k < 40; k++) {
      mass += p*w(k);
      first += p*w(k)*k;
      p *= 2/(k+1);
    }
    const { ctx } = ctxFor(`M = weighted(fn(${expr}),Poisson(2.0))
      z = totalmass(M)
      x ~ normalize(M)`, 12000);
    near((await ctx.getMeasure('z')).samples[0], mass);
    const { samples, logWeights } = await ctx.getMeasure('x');
    let sum = 0, total = 0;
    for (let i = 0; i < samples.length; i++) {
      const weight = Math.exp(logWeights[i]);
      sum += weight*samples[i];
      total += weight;
    }
    near(sum/total, first/mass, 0.08);
  }
});

test('Poisson count weights use the tilted mode and factorial decay', async () => {
  const { ctx } = ctxFor(`z = totalmass(weighted(fn(1.0/(1.0+_)),Poisson(1000000.0)))
    a = totalmass(weighted(fn(invlogit(_-2.0)),Poisson(400.0)))
    b = totalmass(weighted(fn(min(_,4.0)),Poisson(400.0)))
    c = totalmass(weighted(x -> x^x,Poisson(0.3)))`, 2);
  // E[1/(1+X)] = (1-exp(-rate))/rate.
  near((await ctx.getMeasure('z')).samples[0]*1e6, 1);
  near((await ctx.getMeasure('a')).samples[0], 1);
  near((await ctx.getMeasure('b')).samples[0], 4);
  // Direct sum of exp(-0.3) (0.3 k)^k / k! at high precision.
  near((await ctx.getMeasure('c')).samples[0], 1.450884159933829);
});

test('count tilts compose and retain summable inverse powers at geometric cancellation', async () => {
  for (const [law, mass] of [
    ['weighted(fn(exp(0.5*_)),weighted(fn(_),Poisson(2.0)))', 2 * Math.exp(0.5 + 2 * Math.expm1(0.5))],
    ['weighted(fn(_^2),pushfwd(fn(_-1.0),Poisson(2.0)))', 3],
    ['logweighted(fn(log(_)),Poisson(2.0))', 2],
    ['logweighted(fn(log((_-1.0)^2)),Poisson(2.0))', 3],
    // Sum k²r^k = r(1+r)/(1-r)^3, r = 3/4.
    ['weighted(x -> x^2*1.5^x,Geometric(0.5))', 42],
    ['weighted(x -> 2.0^x/(1.0+x)^2,Geometric(0.5))', Math.PI**2 / 12],
    // The geometric factor cancels, leaving zeta(3/2) or a coth sum.
    ['weighted(x -> 1.25^x/(1.0+x)^1.5,Geometric(0.2))', 0.2*2.6123753486854883],
    ['weighted(x -> 5.0^x/(1.0+x^2),Geometric(0.8))', 0.4*(1+Math.PI/Math.tanh(Math.PI))],
    ['weighted(x -> 2.0^x/(1.0+x)^3,NegativeBinomial(2.0,1.0))', Math.PI**2 / 24],
    ['weighted(x -> 2.0^x/(1.0+x)^3,NegativeBinomial2(2.0,2.0))', Math.PI**2 / 24],
  ] as const) {
    const { ctx } = ctxFor(`z = totalmass(${law})`, 2);
    near((await ctx.getMeasure('z')).samples[0], mass);
  }
  for (const [law, reason] of [
    ['weighted(x -> 2.0^x/(1.0+x),Geometric(0.5))', /infinite count mass/],
    ['weighted(x -> exp(0.5*x+0.1*x^2),Poisson(2.0))', /infinite count mass/],
    ['weighted(x -> x^2-3.0*x+1.0,Poisson(2.0))', /non-negative/],
    ['weighted(x -> x^x,Poisson(2.0))', /infinite count mass/],
    ['weighted(x -> 2.0^x/(1.0+x)^2,NegativeBinomial(2.0,1.0))', /infinite count mass/],
    ['weighted(fn(0.99999+sin(_)),Poisson(2.0))', /tail bound/],
  ] as const) {
    const { ctx } = ctxFor(`M = ${law}\nz = totalmass(M)\nx ~ normalize(M)`, 2);
    await assert.rejects(() => ctx.getMeasure('z'), reason);
    await assert.rejects(() => ctx.getMeasure('x'), reason);
  }
});

test('fixed log weights retain scale and volume over bounded flat measures', async () => {
  const unit = 'Uniform(interval(0.0,1.0))';
  // Integral of exp((a*x)^2) from zero to one by its power series.
  function integral(a: number) {
    let sum = 1, term = 1;
    for (let k = 1; k < 60; k++) {
      term *= a*a/k;
      sum += term/(2*k+1);
    }
    return sum;
  }
  for (const n of [2, 37]) {
    const { ctx } = ctxFor(`A = logweighted(fn(_^2),${unit})
      z = totalmass(A)
      b = totalmass(superpose(Normal(0.0,1.0),A))
      c = totalmass(logweighted(fn(_^2),pushfwd(fn(2.0*_),${unit})))
      d = totalmass(logweighted(fn(_),Lebesgue(interval(0.0,2.0))))
      q = densityof(normalize(logweighted(fn(1000.0+_),${unit})),0.31)
      M = logweighted(x -> 0.0-1000000.0*((x-0.31)^2*(1.0+x^2)),${unit})
      narrow = totalmass(M)
      peak = densityof(normalize(M),0.31)`, n);
    near((await ctx.getMeasure('z')).samples[0], integral(1));
    near((await ctx.getMeasure('b')).samples[0], 1+integral(1));
    near((await ctx.getMeasure('c')).samples[0], integral(2));
    near((await ctx.getMeasure('d')).samples[0], Math.expm1(2));
    near((await ctx.getMeasure('q')).samples[0], Math.exp(0.31)/Math.expm1(1));
    // High-precision integration in u = 1000*(x-0.31).
    const narrow = 0.0016929716874447087;
    near((await ctx.getMeasure('narrow')).samples[0], narrow);
    near((await ctx.getMeasure('peak')).samples[0]*narrow, 1);
  }
});

test('weights on images and normalized restrictions integrate against the original law', async () => {
  for (const n of [2, 37]) {
    const { ctx } = ctxFor(`N = Normal(0.0,1.0)
      A = weighted(fn(_^2),normalize(truncate(N,interval(0.0,inf))))
      z = totalmass(A)
      q = densityof(normalize(A),1.0)
      b = totalmass(weighted(fn(_),pushfwd(fn(log(_)),Uniform(interval(1.0,2.0)))))
      c = totalmass(weighted(fn(_),pushfwd(fn(sqrt(_)),Exponential(1.0))))
      d = totalmass(weighted(fn(_^2),pushfwd(fn(abs(_)^2),N)))
      e = totalmass(weighted(fn(_),pushfwd(fn(sqrt(_)),weighted(fn(_),Exponential(1.0)))))
      T = normalize(truncate(Uniform(interval(0.0,2.0)),interval(0.0,1.0)))
      f = totalmass(truncate(T,interval(0.0,0.5)))`, n);
    near((await ctx.getMeasure('z')).samples[0], 1);
    near((await ctx.getMeasure('q')).samples[0], 2*Math.exp(logN(1)));
    near((await ctx.getMeasure('b')).samples[0], 2*Math.log(2)-1);
    near((await ctx.getMeasure('c')).samples[0], Math.sqrt(Math.PI)/2);
    near((await ctx.getMeasure('d')).samples[0], 3);
    near((await ctx.getMeasure('e')).samples[0], 3*Math.sqrt(Math.PI)/4);
    near((await ctx.getMeasure('f')).samples[0], 0.5);
  }
});

test('count envelopes bound sums, products and rounded weights', async () => {
  // Poisson expectations by direct PMF summation. The factorial decay
  // dominates every listed weight well before the last term.
  for (const [w, f] of [
    ['2.0*sin(x)^2', (k:number) => 2*Math.sin(k)**2],
    ['1.0-cos(x)^2', (k:number) => Math.sin(k)**2],
    ['sin(x)^2+1.0', (k:number) => 1+Math.sin(k)**2],
    ['floor(x/2.0)+1.0', (k:number) => Math.floor(k/2)+1],
    ['ceil(x/2.0)', (k:number) => Math.ceil(k/2)],
    ['exp(-abs(x-2.0)/2.0)', (k:number) => Math.exp(-Math.abs(k-2)/2)],
    ['tanh(x)', Math.tanh],
    ['max(x-2.0,0.0)', (k:number) => Math.max(k-2,0)],
    ['cosh(0.1*x)', (k:number) => Math.cosh(0.1*k)],
  ] as const) {
    let mass = 0, p = Math.exp(-2);
    for (let k=0; k<50; k++, p*=2/k) mass += p*f(k);
    const { ctx } = ctxFor(`z = totalmass(weighted(x -> ${w},Poisson(2.0)))`, 2);
    near((await ctx.getMeasure('z')).samples[0], mass);
  }
  const { ctx } = ctxFor(`z = totalmass(weighted(x -> 2.0*x^(x+0.0)+1.0,Poisson(0.3)))
    a = totalmass(weighted(x -> 2.0^x/(1.0+x)^2.5,NegativeBinomial(1.5,1.0)))`, 2);
  near((await ctx.getMeasure('z')).samples[0], 2*1.450884159933829+1);
  // Mellin integral of t^1.5 exp(-t)/(2*(1-exp(-t)))^1.5 / Gamma(2.5).
  near((await ctx.getMeasure('a')).samples[0], 0.601088745185244);
});

test('summable count weights use bounds even at zeros between atoms', async () => {
  // Independent Poisson series. The last two use a geometric majorant
  // with ratio 0.3 e, below 1. The log form avoids overflow of k^k.
  for (const [body, f, rate] of [
    ['abs(sin(x))', (k:number) => Math.abs(Math.sin(k)), 2],
    ['exp(cos(x))', (k:number) => Math.exp(Math.cos(k)), 2],
    ['round(x/3.0)', (k:number) => Math.round(k/3), 2],
    ['(x-3.0)^2+abs(x-1.0)', (k:number) => (k-3)**2+Math.abs(k-1), 2],
    ['ifelse(x>2.5,x^2,1.0)', (k:number) => k>2 ? k*k : 1, 2],
    ['max(1.0-x,0.0)', (k:number) => +(k===0), 2],
    ['1.0/(x-0.5)^2', (k:number) => (k-0.5)**-2, 2],
    ['1.0/(1.0+exp(x))', (k:number) => 1/(1+Math.exp(k)), 2],
    ['exp(0.2*x)+exp(0.3*x)', (k:number) => Math.exp(0.2*k)+Math.exp(0.3*k), 2],
    ['exp(x*log(max(x,1.0)))', (k:number) => 1, 0.3],
    ['x^x/(1.0+x)', (k:number) => 1/(k+1), 0.3],
  ] as const) {
    const { ctx } = ctxFor(`z = totalmass(weighted(x -> ${body},Poisson(${rate})))`, 2);
    let sum = 0, logp = -rate;
    for (let k=0; k<180; ++k) {
      sum += Math.exp(logp + (rate===0.3 && k>0 ? k*Math.log(k) : 0)) * f(k);
      logp += Math.log(rate/(k+1));
    }
    near((await ctx.getMeasure('z')).samples[0], sum);
  }
});
