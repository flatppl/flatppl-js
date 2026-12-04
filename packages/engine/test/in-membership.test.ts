'use strict';

// Value-level `x in S` membership (spec §07 "Membership"): `x in S` returns a
// boolean. The deterministic floor reaches it via the determiniser's truncate
// lowering `truncate(M, S) → ifelse(in(v, S), density, neg(inf))`, so the
// engine must evaluate `in` (and the `interval(lo,hi)` / named-set operands) as
// a VALUE, not merely as a measure-layer set descriptor. Regression for the
// gap where `in`/`interval` had no evaluable-op registration and any binding
// containing `x in S` yielded "no derivation".

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { makeMatCtx } = require('./_materialise-helpers.ts');

const inSet = (x: string, s: string) => scoreValue(`lp = ifelse(${x} in ${s}, 1.0, 0.0)`, 'lp');

test('complex membership checks both finite components of each scalar', async () => {
  assert.equal(await inSet('complex(2.0, -3.0)', 'complexes'), 1);
  assert.equal(await inSet('3.0', 'complexes'), 1);
  assert.equal(await inSet('complex(1.0, inf)', 'complexes'), 0);
  assert.equal(await inSet('[complex(1.0, 0.0), complex(1.0, inf)]', 'cartpow(complexes, 2)'), 0);
});

async function scoreValue(src: string, name: string): Promise<any> {
  const { ctx } = makeMatCtx(src, { sampleCount: 1 });
  const m = await ctx.getMeasure(name);
  if (m && m.value && m.value.data) return m.value.data[0];
  if (m && m.samples && m.samples.length) return m.samples[0];
  throw new Error(`no value for binding '${name}'`);
}

test('`x in interval(lo,hi)` gates ifelse — closed interval (spec §03/§07)', async () => {
  // in-support → then-branch; out-of-support → else-branch.
  assert.equal(await scoreValue('lp = ifelse(0.5 in interval(-1.0, 2.0), 10.0, 20.0)', 'lp'), 10.0);
  assert.equal(await scoreValue('lp = ifelse(2.5 in interval(-1.0, 2.0), 10.0, 20.0)', 'lp'), 20.0);
  // `interval` is the CLOSED interval [lo, hi] — endpoints are members.
  assert.equal(await scoreValue('lp = ifelse(2.0 in interval(-1.0, 2.0), 10.0, 20.0)', 'lp'), 10.0);
  assert.equal(await scoreValue('lp = ifelse(-1.0 in interval(-1.0, 2.0), 10.0, 20.0)', 'lp'), 10.0);
});

test('`x in <named set>` membership via ifelse', async () => {
  // reals: any finite; posreals strict > 0; nonnegreals >= 0.
  assert.equal(await inSet('3.5', 'reals'), 1.0);
  assert.equal(await inSet('1.5', 'posreals'), 1.0);
  assert.equal(await inSet('0.0', 'posreals'), 0.0);       // strict > 0
  assert.equal(await inSet('-2.0', 'posreals'), 0.0);
  assert.equal(await inSet('0.0', 'nonnegreals'), 1.0);    // >= 0
  assert.equal(await inSet('-1.0', 'nonnegreals'), 0.0);
  // unitinterval [0, 1] closed.
  assert.equal(await inSet('0.5', 'unitinterval'), 1.0);
  assert.equal(await inSet('1.0', 'unitinterval'), 1.0);
  assert.equal(await inSet('1.5', 'unitinterval'), 0.0);
  // integer sets take integer values (a real is a static error, §07 `in`
  // "The type of x must match the element type of set S"): pos >= 1; nonneg >= 0.
  assert.equal(await inSet('3', 'integers'), 1.0);
  assert.equal(await inSet('integer(3.0)', 'integers'), 1.0);
  assert.equal(await inSet('2', 'posintegers'), 1.0);
  assert.equal(await inSet('0', 'posintegers'), 0.0);      // >= 1
  assert.equal(await inSet('0', 'nonnegintegers'), 1.0);   // >= 0
  assert.equal(await inSet('-1', 'nonnegintegers'), 0.0);
  // booleans take booleans.
  assert.equal(await inSet('true', 'booleans'), 1.0);
  assert.equal(await inSet('false', 'booleans'), 1.0);
});

test('`v in cartpow(S, n)` is the per-cell conjunction (spec §03)', async () => {
  // §03 "Cartesian power": `cartpow(S, size)` is the Cartesian power of `S`, so
  // a point is a member exactly when every cell is in `S`. The determiniser's
  // set-valued image over a VECTOR variate emits this in place of the scalar
  // `in S` (invert.rs::Image::vector_condition, e.g. `pushfwd(exp, ·)`).
  const inPow = async (v: string, s: string) =>
    scoreValue(`lp = ifelse(${v} in cartpow(${s}, 3), 1.0, 0.0)`, 'lp');
  assert.equal(await inPow('[1.0, 2.0, 3.0]', 'posreals'), 1.0);
  // One cell outside S falsifies the whole conjunction, in any position.
  assert.equal(await inPow('[0.0, 2.0, 3.0]', 'posreals'), 0.0);
  assert.equal(await inPow('[1.0, 2.0, -3.0]', 'posreals'), 0.0);
  // The element set is any set the scalar form takes, including an interval.
  assert.equal(await inPow('[0.5, 0.5, 0.5]', 'unitinterval'), 1.0);
  assert.equal(await inPow('[0.5, 1.5, 0.5]', 'unitinterval'), 0.0);
  assert.equal(await inPow('[1.0, 2.0, 3.0]', 'interval(0.0, 4.0)'), 1.0);
  assert.equal(await inPow('[1.0, 2.0, 5.0]', 'interval(0.0, 4.0)'), 0.0);
});

test('`in cartpow` refuses a point whose length is not the power', async () => {
  await assert.rejects(
    () => scoreValue('lp = ifelse([1.0, 2.0] in cartpow(posreals, 3), 1.0, 0.0)', 'lp'),
    /`in` over cartpow expects a length-3 1-D point, got length 2/);
});

test('`in cartpow` checks each whole element at the declared shape', async () => {
  const support = 'cartpow(stdsimplex(3), 2)';
  assert.equal(await inSet('[[0.25, 0.25, 0.5], [0.0, 0.5, 0.5]]', support), 1);
  assert.equal(await inSet('[[0.25, 0.25, 0.5], [0.0, 0.5, 0.25]]', support), 0);
  assert.equal(await inSet('rowstack([[1.0, 0.0], [0.0, 1.0]])', 'cartpow(unitinterval, [2, 2])'), 1);
  await assert.rejects(
    () => scoreValue(
      'lp = ifelse([1.0, 2.0, 3.0] in cartpow(cartpow(posreals, 2), 3), 1.0, 0.0)', 'lp'),
    /`in` over cartpow expects a length-2 1-D point/);
});

test('truncate in-support density lowers through the `in` gate', async () => {
  // The determiniser's truncate density: ifelse(in(v, S), logdensity, neg(inf)).
  // In-support, this returns the Normal log-density; verify against closed form.
  const v = await scoreValue(
    'lp = ifelse(0.5 in interval(-1.0, 2.0), '
    + 'builtin_logdensityof(Normal, record(mu = 0.0, sigma = 1.0), 0.5), neg(inf))',
    'lp',
  );
  const expect = -0.5 * Math.log(2 * Math.PI) - 0.5 * 0.25; // log N(0.5; 0, 1)
  assert.ok(Math.abs(v - expect) < 1e-12, `${v} vs ${expect}`);
});

test('truncate out-of-support lowers to -inf through the `in` gate', async () => {
  // Out of support the gate returns neg(inf) (log 0 = -∞). A fixed-phase
  // binding that resolves to a non-finite value (here via builtin_logdensityof
  // forcing the fixed-value path) must materialise as -Infinity, not surface as
  // a spurious "no derivation" — fixedValueToMeasure accepts ±inf, not just
  // finite scalars.
  const v = await scoreValue(
    'lp = ifelse(2.5 in interval(-1.0, 2.0), '
    + 'builtin_logdensityof(Normal, record(mu = 0.0, sigma = 1.0), 2.5), neg(inf))',
    'lp',
  );
  assert.equal(v, -Infinity);
});

test('a fixed-phase non-finite scalar (logdensity + -inf) materialises', async () => {
  // add(builtin_logdensityof(...), neg(inf)) is fixed-phase, resolves to -inf,
  // and must materialise (was dropped by the finite-only fixedValueToMeasure guard).
  const v = await scoreValue(
    'lp = add(builtin_logdensityof(Normal, record(mu = 0.0, sigma = 1.0), 2.5), neg(inf))',
    'lp',
  );
  assert.equal(v, -Infinity);
});
