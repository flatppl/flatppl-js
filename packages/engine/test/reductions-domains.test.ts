'use strict';

// Spec §07 reductions × input-domain coverage:
//
//   sum, mean, prod          — real OR complex arrays (any rank)
//   var, std                 — real arrays (any rank)
//   maximum, minimum         — real arrays (any rank)
//   cumsum, cumprod          — vectors (rank-1)
//   cummax, cummin           — real vectors (rank-1)
//   lengthof                 — vectors, tables
//   sizeof                   — vectors, arrays (any rank)
//
// One test per (op, domain) combination. The engine-side coverage
// gap before this file: rank-≥2 reductions and complex sum/mean/prod
// silently fell through the rank-1 type signatures.

const { test } = require('node:test');
const assert = require('node:assert/strict');

const { processSource, orchestrator } = require('..');
const sampler = require('../sampler.ts');
const valueLib = require('../value.ts');
const ARITH_OPS = sampler._internal.ARITH_OPS;

test('broadcast integer sums remain counts in a Multinomial', () => {
  const r = processSource(`words = [1, 2, 1]
    count(i) = sum(ifelse.(words .== i, 1, 0))
    counts = count.([1, 2])
    y ~ Multinomial(sum(counts), [0.5, 0.5])
    p = prod(counts)
    m = mean(counts)`);
  assert.deepEqual(r.diagnostics.filter((d: any) => d.severity === 'error'), []);
  assert.equal(r.bindings.get('counts').inferredType.elem.prim, 'integer');
  assert.equal(r.bindings.get('p').inferredType.prim, 'integer');
  assert.equal(r.bindings.get('m').inferredType.prim, 'real');
});

function ev(src: string) {
  const lifted = processSource(src);
  const errs = lifted.diagnostics.filter((d: any) => d.severity === 'error');
  assert.deepEqual(errs.map((d: any) => d.message), [],
    'unexpected errors: ' + JSON.stringify(errs));
  return orchestrator.buildDerivations(lifted.bindings).fixedValues;
}

// =====================================================================
// sum / mean / prod — real (rank-1)
// =====================================================================

test('sum on rank-1 real vector', () => {
  const fv = ev('s = sum([1.0, 2.0, 3.0, 4.0])');
  assert.equal(fv.get('s'), 10);
});

test('mean on rank-1 real vector', () => {
  const fv = ev('m = mean([1.0, 2.0, 3.0, 4.0])');
  assert.equal(fv.get('m'), 2.5);
});

test('prod on rank-1 real vector', () => {
  const fv = ev('p = prod([1.0, 2.0, 3.0, 4.0])');
  assert.equal(fv.get('p'), 24);
});

// Empty input — sum and prod are the monoid units (empty-array ruling,
// flatppl-dev/empty-arrays-ruling.md), already conformant; pinned here so a
// future change is deliberate.
test('sum([]) = 0, prod([]) = 1 (monoid units)', () => {
  const empty = { shape: [0], data: new Float64Array(0) };
  assert.equal(ARITH_OPS.sum(empty), 0);
  assert.equal(ARITH_OPS.prod(empty), 1);
});

// =====================================================================
// sum / mean / prod — real (rank-2 matrix; spec says "arrays")
// =====================================================================

test('sum on rank-2 real matrix reduces over every entry', () => {
  const fv = ev(`
M = rowstack([[1.0, 2.0], [3.0, 4.0]])
s = sum(M)
`);
  assert.equal(fv.get('s'), 10);
});

test('mean on rank-2 real matrix', () => {
  const fv = ev(`
M = rowstack([[1.0, 2.0], [3.0, 4.0]])
m = mean(M)
`);
  assert.equal(fv.get('m'), 2.5);
});

test('prod on rank-2 real matrix', () => {
  const fv = ev(`
M = rowstack([[1.0, 2.0], [3.0, 4.0]])
p = prod(M)
`);
  assert.equal(fv.get('p'), 24);
});

// =====================================================================
// sum / mean / prod — real (rank-3)
// =====================================================================

test('sum on rank-3 real tensor (fill(1, [2,3,4]) ⇒ 24)', () => {
  const fv = ev(`
T = fill(1.0, [2, 3, 4])
s = sum(T)
`);
  assert.equal(fv.get('s'), 24);
});

// =====================================================================
// sum / mean / prod — complex (rank-1)
// =====================================================================

test('sum on complex rank-1 (real-only entries) ≡ regular sum', () => {
  // ARITH_OPS-level test (complex value literals through surface
  // syntax flow through complex() one-by-one and the literal-list
  // path doesn't yet produce a complex-typed Value).
  const v = valueLib.complexValue(
    new Float64Array([1, 2, 3]),
    new Float64Array([0, 0, 0]),
    [3]);
  const s = ARITH_OPS.sum(v);
  assert.deepEqual(s, { re: 6, im: 0 });
});

test('sum on complex rank-1 with imaginary parts', () => {
  const v = valueLib.complexValue(
    new Float64Array([1, 2, 3]),
    new Float64Array([4, 5, 6]),
    [3]);
  const s = ARITH_OPS.sum(v);
  assert.deepEqual(s, { re: 6, im: 15 });
});

test('mean on complex rank-1', () => {
  const v = valueLib.complexValue(
    new Float64Array([2, 4, 6]),
    new Float64Array([10, 20, 30]),
    [3]);
  const m = ARITH_OPS.mean(v);
  assert.deepEqual(m, { re: 4, im: 20 });
});

// Empty input, complex branch — the same undefined-0/0 error as the real
// branch (empty-array ruling), but through isComplexValue's separate
// early-return rather than _arrLike's.
test('mean on an empty complex rank-1 throws (same as the real branch)', () => {
  const v = valueLib.complexValue(new Float64Array(0), new Float64Array(0), [0]);
  assert.throws(() => ARITH_OPS.mean(v), /mean: undefined for an empty array/);
});

test('prod on complex rank-1 — multiplicative complex algebra', () => {
  // (1 + 0i) * (2 + 1i) * (0 + 1i)
  //   = (2 + 1i) * (0 + 1i)
  //   = (2*0 − 1*1) + (2*1 + 1*0) i = -1 + 2i
  const v = valueLib.complexValue(
    new Float64Array([1, 2, 0]),
    new Float64Array([0, 1, 1]),
    [3]);
  const p = ARITH_OPS.prod(v);
  assert.ok(Math.abs(p.re - -1) < 1e-12);
  assert.ok(Math.abs(p.im -  2) < 1e-12);
});

// =====================================================================
// var / std / maximum / minimum — real arrays of any rank
// =====================================================================

test('var on rank-1 (sample variance per spec §07)', () => {
  const fv = ev('v = var([1.0, 2.0, 3.0, 4.0])');
  // Bessel-corrected: mean=2.5; SS = 2.25+0.25+0.25+2.25 = 5; /(n-1) = 5/3.
  assert.ok(Math.abs(fv.get('v') - (5 / 3)) < 1e-12);
});

test('std on rank-1 = sqrt(var) (Bessel-corrected per spec §07)', () => {
  const fv = ev('s = std([1.0, 2.0, 3.0, 4.0])');
  assert.ok(Math.abs(fv.get('s') - Math.sqrt(5 / 3)) < 1e-12);
});

test('var on rank-2 reduces over all entries (sample variance per spec §07)', () => {
  const fv = ev(`
M = rowstack([[1.0, 2.0], [3.0, 4.0]])
v = var(M)
`);
  // Bessel-corrected: mean=2.5; SS=5; /(n-1) = 5/3
  assert.ok(Math.abs(fv.get('v') - (5 / 3)) < 1e-12);
});

test('maximum on rank-1', () => {
  const fv = ev('m = maximum([3.0, 1.0, 7.0, 5.0])');
  assert.equal(fv.get('m'), 7);
});

test('minimum on rank-2', () => {
  const fv = ev(`
M = rowstack([[3.0, 1.0], [7.0, 5.0]])
m = minimum(M)
`);
  assert.equal(fv.get('m'), 1);
});

// Empty input — maximum / minimum are the lattice identities of the
// extended reals (empty-array ruling), already conformant; pinned here
// so a future change is deliberate.
test('maximum([]) = -Infinity, minimum([]) = +Infinity (lattice identities)', () => {
  const empty = { shape: [0], data: new Float64Array(0) };
  assert.equal(ARITH_OPS.maximum(empty), -Infinity);
  assert.equal(ARITH_OPS.minimum(empty), Infinity);
});

// Empty input — var / std have no count to divide by (empty-array
// ruling): an error, not the 0/0 the formula would silently give.
//
// n = 1 also throws: §04 "Relationship to broadcasting" states var/std
// "are undefined over a single element" (§07's own formula is 0/0
// there too), so this is the same undefined case as n = 0, not a ruled
// 0. Matches the Rust StableHLO emitter's n < 2 refusal.
test('var([]) / std([]) throw (empty-array ruling); var([x]) / std([x]) throw (§04, undefined over a single element)', () => {
  const empty = { shape: [0], data: new Float64Array(0) };
  const one = { shape: [1], data: Float64Array.from([3.0]) };
  assert.throws(() => ARITH_OPS.var(empty), /var: undefined for an empty array/);
  assert.throws(() => ARITH_OPS.std(empty), /std: undefined for an empty array/);
  assert.throws(() => ARITH_OPS.var(one), /var: undefined over a single element/);
  assert.throws(() => ARITH_OPS.std(one), /std: undefined over a single element/);
});

// =====================================================================
// cumsum / cumprod — vectors only per spec §07
// =====================================================================

test('cumsum on rank-1', () => {
  const fv = ev('cs = cumsum([1.0, 2.0, 3.0, 4.0])');
  const cs: any = fv.get('cs');
  assert.deepEqual(Array.from(cs.data), [1, 3, 6, 10]);
});

test('cumprod on rank-1', () => {
  const fv = ev('cp = cumprod([1.0, 2.0, 3.0, 4.0])');
  const cp: any = fv.get('cp');
  assert.deepEqual(Array.from(cp.data), [1, 2, 6, 24]);
});

// Empty input — scans preserve shape, so cumsum / cumprod give the
// empty vector (empty-array ruling), already conformant; pinned here
// so a future change is deliberate.
test('cumsum([]) / cumprod([]) preserve shape', () => {
  const empty = { shape: [0], data: new Float64Array(0) };
  assert.deepEqual(Array.from((ARITH_OPS.cumsum(empty) as any).data), []);
  assert.deepEqual(Array.from((ARITH_OPS.cumprod(empty) as any).data), []);
});

// =====================================================================
// cummax / cummin — running extrema, shape-preserving scans.
// Oracle: Julia's accumulate(max, xs) / accumulate(min, xs).
// =====================================================================

test('cummax on rank-1', () => {
  const fv = ev('cm = cummax([3.0, 1.0, 7.0, 5.0])');
  const cm: any = fv.get('cm');
  assert.deepEqual(Array.from(cm.data), [3, 3, 7, 7]);
});

test('cummin on rank-1', () => {
  const fv = ev('cn = cummin([3.0, 1.0, 7.0, 5.0])');
  const cn: any = fv.get('cn');
  assert.deepEqual(Array.from(cn.data), [3, 1, 1, 1]);
});

test('cummax / cummin preserve shape, including the empty vector', () => {
  // A scan, not a reduction: no ±Infinity leaks out of an empty input
  // the way an empty `maximum` gives -Infinity.
  //
  // `zeros(0)` spells the empty vector because `[]` cannot: §05 gives the
  // empty bracket to `AxisList` alone (its `ArrayLiteral` production needs
  // an element), and an axis list is legal only in an aggregation's
  // output_axes or binder. §07 "Empty inputs" still governs the value.
  const fv = ev(`
cm = cummax(zeros(0))
cn = cummin(zeros(0))
one = cummax([2.0])
`);
  assert.deepEqual(Array.from((fv.get('cm') as any).data), []);
  assert.deepEqual(Array.from((fv.get('cn') as any).data), []);
  assert.deepEqual(Array.from((fv.get('one') as any).data), [2]);
});

test('cummax / cummin never emit a value absent from the input', () => {
  // The scan seeds on the first element, so nothing can reach the output
  // that was not in the input. A ±Infinity seed returned
  // `[-Infinity, 1]` here, fabricating a value.
  // Oracle: accumulate(max, [NaN, 1]) == [NaN, NaN] (numpy
  // maximum.accumulate agrees), because max propagates NaN.
  const cm: any = ARITH_OPS.cummax({ shape: [2], data: Float64Array.from([NaN, 1]) });
  const cn: any = ARITH_OPS.cummin({ shape: [2], data: Float64Array.from([NaN, 1]) });
  assert.ok(Number.isNaN(cm.data[0]) && Number.isNaN(cm.data[1]),
    'cummax([NaN, 1]) should be [NaN, NaN], got ' + Array.from(cm.data));
  assert.ok(Number.isNaN(cn.data[0]) && Number.isNaN(cn.data[1]),
    'cummin([NaN, 1]) should be [NaN, NaN], got ' + Array.from(cn.data));
});

test('cummax / cummin last element equals maximum / minimum', () => {
  const fv = ev(`
xs = [3.0, 1.0, 7.0, 5.0]
cm = cummax(xs)
last_cm = cm[4]
mx = maximum(xs)
`);
  assert.equal(fv.get('last_cm'), fv.get('mx'));
});

// =====================================================================
// lengthof — vectors, tables
// =====================================================================

test('lengthof on rank-1 vector', () => {
  const fv = ev('n = lengthof([1.0, 2.0, 3.0, 4.0])');
  assert.equal(fv.get('n'), 4);
});

test('lengthof on shape-explicit Value vector', () => {
  // linspace produces a rank-1 Value.
  const fv = ev('n = lengthof(linspace(0.0, 1.0, 7))');
  assert.equal(fv.get('n'), 7);
});

test('lengthof on a record explicitly converted to a table returns its row count', () => {
  const fv = ev(`
t = table(record(a = [1.0, 2.0, 3.0], b = [4.0, 5.0, 6.0]))
n = lengthof(t)
`);
  assert.equal(fv.get('n'), 3);
});

// =====================================================================
// sizeof — vectors, arrays (any rank)
// =====================================================================

test('sizeof on rank-1 ⇒ [length]', () => {
  const fv = ev('s = sizeof([1.0, 2.0, 3.0])');
  const s: any = fv.get('s');
  assert.deepEqual(Array.from(s.data), [3]);
});

test('sizeof on rank-2 ⇒ [m, n]', () => {
  const fv = ev(`
M = rowstack([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
s = sizeof(M)
`);
  const s: any = fv.get('s');
  assert.deepEqual(Array.from(s.data), [3, 2]);
});

test('sizeof on rank-3 ⇒ [a, b, c]', () => {
  const fv = ev(`
T = fill(0.0, [2, 3, 4])
s = sizeof(T)
`);
  const s: any = fv.get('s');
  assert.deepEqual(Array.from(s.data), [2, 3, 4]);
});

// =====================================================================
// Sanity / regression: F = sum((C - D) .^ 2) on a matrix
// =====================================================================

test('sum / mean of rank-2 zero matrix is 0 (the user F/G pattern)', () => {
  const fv = ev(`
A = rowstack([[1.0, 2.0], [3.0, 4.0]])
B = rowstack([[5.0, 6.0], [7.0, 8.0]])
D = A * B
C = rowstack([[19.0, 22.0], [43.0, 50.0]])
F = sum((C - D) .^ 2)
G = mean((C - D) .^ 2)
`);
  assert.ok(Math.abs(fv.get('F')) < 1e-20);
  assert.ok(Math.abs(fv.get('G')) < 1e-20);
});

test('integer extrema provide dimensions and preserve scan shape', () => {
  const r = processSource(`v = [2, 4] .+ [1, 3]
    n = maximum(v)
    y ~ iid(Normal(0, 1), [lengthof(v), n])
    m = minimum(rowstack([[4, 2], [1, 3]]))
    lo = cummin(v)
    hi = cummax(transpose(v))
    cols = maximum(table(x = v, y = [1.0, 2.0]))
    rows = minimum.([[1, 2], [3, 4]])
    draws(xs) = iid(Normal(0, 1), maximum(cummax(xs)))
    dist = draws(v)`);
  assert.deepEqual(r.diagnostics.filter((d: any) => d.severity === 'error'), []);
  const type = (name: string) => r.bindings.get(name).inferredType;
  assert.equal(type('n').prim, 'integer');
  assert.deepEqual(type('y').shape, [2, 7]);
  assert.equal(type('m').prim, 'integer');
  assert.deepEqual(type('lo'), type('v'));
  assert.equal(type('hi').kind, 'tvector');
  assert.equal(type('hi').elem.prim, 'integer');
  assert.equal(type('cols').fields.x.prim, 'integer');
  assert.equal(type('cols').fields.y.prim, 'real');
  assert.equal(type('rows').elem.prim, 'integer');
});

test('only empty reduced axes introduce infinite extrema', () => {
  const r = processSource(`v = fill(1, 0)
    A = fill(1, [0, 3])
    lo = minimum(v)
    hi = maximum(A)
    running = cummax(v)
    cols = minimum(table(x = v))
    bycol = aggregate(maximum, [.j], A[.i, .j])
    byrow = aggregate(minimum, [.i], A[.i, .j])
    selected = filter(fn(_ > 0), [2, 3])
    last = maximum(selected)
    prefix = cummin(selected)
    offsets = [1, 2, 3]
    rows = aggregate(maximum, [.i], offsets[.i] + selected[.j])
    total = aggregate(minimum, [], selected[.i])`);
  assert.deepEqual(r.diagnostics.filter((d: any) => d.severity === 'error'), []);
  const type = (name: string) => r.bindings.get(name).inferredType;
  assert.equal(type('lo').prim, 'real');
  assert.equal(type('hi').prim, 'real');
  assert.deepEqual(type('running'), type('v'));
  assert.equal(type('cols').fields.x.prim, 'real');
  assert.equal(type('bycol').elem.prim, 'real');
  assert.equal(type('byrow').elem.prim, 'integer');
  assert.equal(type('last').prim, 'real');
  assert.deepEqual(type('prefix'), type('selected'));
  assert.deepEqual(type('rows').shape, [3]);
  assert.equal(type('rows').elem.prim, 'real');
  assert.equal(type('total').prim, 'real');
});

test('extrema over unknown lengths still reject non-scalar and boolean uses', () => {
  for (const [expression, op] of [
    ['maximum(reverse(a)) + [1.0, 2.0]', 'add'],
    ['minimum(filter(fn(_ > 0), a)) - rowstack([[1, 2], [3, 4]])', 'sub'],
    ['land(maximum(indicesof(a)), true)', 'land'],
    ['ifelse(minimum(sizeof(a)), 1, 0)', 'ifelse'],
    ['sum(maximum(bincounts([0.0, 2.0, 4.0], a)))', 'sum'],
  ]) {
    const r = processSource('a = [3, 1, 2]\ny = ' + expression);
    const errors = r.diagnostics.filter((d: any) => d.severity === 'error');
    assert.equal(errors.length, 1, expression);
    assert.ok(errors[0].message.startsWith(op + ':'), errors[0].message);
  }
});
