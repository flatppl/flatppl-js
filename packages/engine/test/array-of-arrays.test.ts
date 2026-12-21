'use strict';

// Arrays of arrays (§03 "Vectors of vectors are not interpreted as matrices
// implicitly") and the §09 ext-linear-algebra records.
//
// `[v, w]` and `[[1, 2], [3, 4]]` evaluate to one nested Value, its leading
// `outerRank` axes indexing the inner arrays. joinblocks and blockdiagmat read
// only nested JS arrays, so a nested Value failed: blockdiagmat([A, B]) and
// joinblocks([v, w]) had no value at all, and joinblocks([[1, 2], [3, 4]])
// refused with "outer rank (0)". fill(A, size) with an array A gave NaN cells
// and was typed as a flat array, sizeof of a bound array of arrays reported
// its inner extents too, and `+ - * / neg` accepted an array of arrays.
//
// ext-linear-algebra returned `{ shape: 'record', fields }`, while a record
// value is the plain field object, so `la.lu(A).U` could not be read. lstsq
// divided by an unpivoted R diagonal: a numerically rank-deficient A gave
// values near 1e15, an exactly rank-deficient one or a wide one threw.
//
// ORACLE: the §07 examples as stated, and numpy 2.5.1 `np.linalg.lstsq(A, b,
// rcond=None)` (the minimum-norm solution) through the python MCP.

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { processSource } = require('..');
const { makeMatCtx } = require('./_materialise-helpers.ts');
const T = require('../types.ts');

function fixed(src: string, name: string): any {
  const errs = (processSource(src).diagnostics || []).filter((d: any) => d.severity === 'error');
  assert.deepEqual(errs.map((d: any) => d.message), [], src);
  return makeMatCtx(src).built.fixedValues.get(name);
}

function array(src: string, name: string): { shape: number[], data: number[] } {
  const v = fixed(src, name);
  assert.ok(v && v.data, `${name} has a value`);
  return { shape: v.shape, data: Array.from(v.data) };
}

// §07 `blockdiagmat`: the stated 5 × 5 result.
test('blockdiagmat reads a vector of matrix bindings (§07 example)', () => {
  const src = 'A = rowstack([[1, 2], [3, 4]])\nB = rowstack([[5, 6, 7], [8, 9, 10]])\n'
    + 'M = blockdiagmat([A, B])';
  assert.deepEqual(array(src, 'M'), { shape: [4, 5], data: [
    1, 2, 0, 0, 0,
    3, 4, 0, 0, 0,
    0, 0, 5, 6, 7,
    0, 0, 8, 9, 10,
  ] });
});

test('joinblocks reads a nested Value, from bindings or a literal', () => {
  assert.deepEqual(array('v = [1.0, 2.0]\nw = [3.0, 4.0]\nx = joinblocks([v, w])', 'x'),
    { shape: [4], data: [1, 2, 3, 4] });
  assert.deepEqual(array('x = joinblocks([[1.0, 2.0], [3.0, 4.0]])', 'x'),
    { shape: [4], data: [1, 2, 3, 4] });
  const A = 'A = rowstack([[1.0, 2.0], [3.0, 4.0]])\n';
  assert.deepEqual(array(`${A}x = joinblocks([[A, A], [A, A]])`, 'x').data,
    array(`${A}x = tile(A, [2, 2])`, 'x').data);
});

// §07 "The block operations satisfy": joinblocks(splitblocks(A, b)) = A and
// tile(A, n) = joinblocks(fill(A, n)).
test('the §07 block identities hold', () => {
  assert.deepEqual(array('x = joinblocks(splitblocks([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2))', 'x'),
    { shape: [6], data: [1, 2, 3, 4, 5, 6] });
  const A = 'A = rowstack([[1.0, 2.0], [3.0, 4.0]])\n';
  assert.deepEqual(array(`${A}x = joinblocks(fill(A, [2, 3]))`, 'x'), array(`${A}x = tile(A, [2, 3])`, 'x'));
});

test('fill with an array fills an array of arrays', () => {
  const x = fixed('x = fill([1.0, 2.0], 3)', 'x');
  assert.deepEqual([x.shape, x.outerRank, Array.from(x.data)], [[3, 2], 1, [1, 2, 1, 2, 1, 2]]);
  assert.deepEqual(array('x = fill([1.0, 2.0], 3)\ny = x[2]', 'y'), { shape: [2], data: [1, 2] });
});

const VW = 'v = [1.0, 2.0]\nw = [3.0, 4.0]\nN = [v, w]\nF = fill(v, 3)\n';

// §07 sizeof of an array of arrays: its outer extents, for the identity
// splitblocks(tile(A, n), sizeof(A)) ≡ fill(A, n) to hold.
test('sizeof of an array of arrays reports its outer extents', () => {
  for (const [expr, n] of [['sizeof(fill(v, 3))', 3], ['sizeof(F)', 3], ['sizeof(N)', 2],
    ['sizeof([[1.0, 2.0], [3.0, 4.0]])', 2], ['sizeof(splitblocks(tile(v, 3), 2))', 3]] as const) {
    assert.deepEqual(array(`${VW}x = ${expr}`, 'x'), { shape: [1], data: [n] }, expr);
  }
});

test('fill with an array is typed as an array of arrays', () => {
  const types = processSource(`${VW}y = F[2]`).loweredModule.bindings;
  assert.equal(T.show(types.get('F').inferredType), 'array of array of real (length 2) (length 3)');
  assert.equal(T.show(types.get('y').inferredType), 'array of real (length 2)');
});

// §07 gives each arithmetic row real or complex arrays, so an array of arrays
// refuses; the dotted form applies the row to each inner array (§04).
test('arithmetic refuses an array of arrays and keeps the dotted forms', () => {
  for (const expr of ['N + N', 'N - N', 'F * 2.0', '2.0 * N', 'N / 2.0', '-N', 'F + F']) {
    const errs = processSource(`${VW}x = ${expr}`).diagnostics.filter((d: any) => d.severity === 'error');
    assert.ok(errs.length === 1 && /is an array of arrays/.test(errs[0].message) && errs[0].loc,
      `${expr}: ${JSON.stringify(errs.map((d: any) => d.message))}`);
  }
  const pow = processSource(`${VW}x = N ^ 2.0`).diagnostics.filter((d: any) => d.severity === 'error');
  assert.match(pow[0].message, /pow: arg 1 expects a scalar/);
  for (const [expr, data] of [['add.(N, N)', [2, 4, 6, 8]], ['sub.(N, N)', [0, 0, 0, 0]],
    ['mul.(F, 2.0)', [2, 4, 2, 4, 2, 4]], ['divide.(F, 2.0)', [0.5, 1, 0.5, 1, 0.5, 1]],
    ['neg.(N)', [-1, -2, -3, -4]]] as const) {
    assert.deepEqual(array(`${VW}x = ${expr}`, 'x').data, data, expr);
  }
});

test('a matrix is not an array of arrays for joinblocks', () => {
  const { ctx } = makeMatCtx('M = rowstack([[1.0, 2.0], [3.0, 4.0]])\nx = joinblocks(M)');
  return assert.rejects(ctx.getMeasure('x'), /outer rank \(0\) must equal inner rank \(2\)/);
});

const LA = 'la = standard_module("ext-linear-algebra", "0.1")\n';

test('svd gives an orthonormal left basis for exact zero singular values', () => {
  // The nonzero left singular subspace is span([1, 0, 0]); its projector is diag(1, 0, 0).
  const src = `${LA}A = rowstack([[0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])\nf = la.svd(A)\nU = f.U\nS = f.S\nV = f.V`;
  const U = array(src, 'U').data, S = array(src, 'S').data, V = array(src, 'V').data;
  assert.deepEqual(S, [1, 0]);
  for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) {
    let dot = 0;
    for (let k = 0; k < 3; k++) dot += U[k * 2 + i] * U[k * 2 + j];
    assert.ok(Math.abs(dot - (i === j ? 1 : 0)) < 1e-12);
  }
  for (let i = 0; i < 3; i++) for (let j = 0; j < 2; j++) {
    let actual = 0;
    for (let k = 0; k < 2; k++) actual += U[i * 2 + k] * S[k] * V[j * 2 + k];
    assert.ok(Math.abs(actual - (i === 0 && j === 1 ? 1 : 0)) < 1e-12);
  }
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
    assert.ok(Math.abs(U[i * 2] * U[j * 2] - (i === 0 && j === 0 ? 1 : 0)) < 1e-12);
  }
});

test('svd retains singular values and reconstruction at disparate scales', () => {
  for (const scale of [1e-200, 1e200]) {
    const src = `${LA}A = rowstack([[${scale}], [${scale}]])\nf = la.svd(A)\nU = f.U\nS = f.S\nV = f.V`;
    const U = array(src, 'U').data, S = array(src, 'S').data, V = array(src, 'V').data;
    assert.ok(Math.abs(S[0] / scale - Math.SQRT2) < 1e-12);
    assert.ok(Math.abs(U[0] ** 2 + U[1] ** 2 - 1) < 1e-12);
    for (const u of U) assert.ok(Math.abs(u * (S[0] / scale) * V[0] - 1) < 1e-12);
    const pair = array(`${LA}S = la.svd(rowstack([[${scale}, ${scale}], [${scale}, 0.0]])).S`, 'S').data;
    assert.ok(Math.abs(pair[0] / scale - (1 + Math.sqrt(5)) / 2) < 1e-12);
    assert.ok(Math.abs(pair[1] / scale - (Math.sqrt(5) - 1) / 2) < 1e-12);
  }
  const S = array(`${LA}S = la.svd(rowstack([[1e200, 0.0], [0.0, 1e-200]])).S`, 'S').data;
  assert.equal(S[0], 1e200);
  assert.equal(S[1], 1e-200);
});

test('svd resolves clustered singular values of a rotated matrix', () => {
  // [[1, δ], [δ, 1]] has singular values 1 ± δ for 0 < δ < 1.
  const S = array(`${LA}S = la.svd(rowstack([[1.0, 1e-8], [1e-8, 1.0]])).S`, 'S').data;
  assert.ok(Math.abs(S[0] - (1 + 1e-8)) < 1e-14);
  assert.ok(Math.abs(S[1] - (1 - 1e-8)) < 1e-14);
});

test('svd retains a small singular value for nearly dependent columns', () => {
  // The product of singular values equals |det A| = 1e-8.
  const src = `${LA}f = la.svd(rowstack([[1.0, 1.0], [0.0, 1e-8]]))\nS = f.S\nU = f.U`;
  const S = array(src, 'S').data, U = array(src, 'U').data;
  assert.ok(Math.abs(S[0] * S[1] / 1e-8 - 1) < 1e-12);
  assert.ok(Math.abs(U[0] * U[1] + U[2] * U[3]) < 1e-12);
});

// §09 `lu(A)`: P·A = L·U. A = [[4, 3], [6, 3]] pivots row 2 first.
test('ext-linear-algebra record members read field by field', () => {
  const A = 'A = rowstack([[4.0, 3.0], [6.0, 3.0]])\n';
  assert.deepEqual(array(`${LA}${A}f = la.lu(A)\nP = f.P`, 'P').data, [0, 1, 1, 0]);
  assert.deepEqual(array(`${LA}${A}f = la.lu(A)\nL = f.L`, 'L').data, [1, 0, 2 / 3, 1]);
  assert.deepEqual(array(`${LA}${A}U = la.lu(A).U`, 'U').data, [6, 3, 0, 1]);
  // Singular values of [[2, 1], [1, 3]] are (5 ± √5) / 2.
  const S = array(`${LA}B = rowstack([[2.0, 1.0], [1.0, 3.0]])\nS = la.svd(B).S`, 'S').data;
  [(5 + Math.sqrt(5)) / 2, (5 - Math.sqrt(5)) / 2].forEach((s, i) =>
    assert.ok(Math.abs(S[i] - s) < 1e-12, `S[${i}] ${S[i]}`));
});

const NUMPY: Record<string, { A: number[][], b: number[], x: number[] }> = {
  full_tall: { A: [[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]], b: [1.0, 2.0, 2.5],
    x: [-0.14285714285714227, 0.49999999999999944] },
  // R of the unpivoted QR has a −4.6e-16 diagonal entry.
  dup_col: { A: [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], b: [1.0, 2.0, 2.0],
    x: [0.3928571428571429, 0.39285714285714285] },
  zero_col: { A: [[1.0, 0.0], [2.0, 0.0], [0.0, 0.0]], b: [1.0, 1.0, 1.0],
    x: [0.6, 0.0] },
  // Column 3 = column 1 + column 2 up to rounding: an R diagonal of −1.9e-16.
  num_rankdef: { A: [[0.1, 0.2, 0.30000000000000004], [0.4, 0.5, 0.9], [0.7, 0.8, 1.5], [1.0, 1.1, 2.1]],
    b: [1.0, 2.0, 3.0, 4.5], x: [-2.6111111111111125, 3.8888888888888977, 1.2777777777777724] },
  wide: { A: [[1.0, 2.0, 3.0], [4.0, 5.0, 6.5]], b: [1.0, 2.0],
    x: [-0.13294797687861354, 0.1156069364161849, 0.30057803468208144] },
  square: { A: [[2.0, 1.0], [1.0, 3.0]], b: [1.0, 2.0],
    x: [0.19999999999999987, 0.5999999999999996] },
};

const lit = (v: number[]) => '[' + v.map((x) => (Number.isInteger(x) ? x.toFixed(1) : String(x))).join(', ') + ']';

for (const [name, { A, b, x }] of Object.entries(NUMPY)) {
  test(`lstsq is numpy's minimum-norm solution: ${name}`, () => {
    const src = `${LA}A = rowstack([${A.map(lit).join(', ')}])\nx = la.lstsq(A, ${lit(b)}, -1.0, 0.0)`;
    const got = array(src, 'x').data;
    assert.equal(got.length, x.length);
    got.forEach((g, i) => assert.ok(Math.abs(g - x[i]) < 1e-12 * Math.max(1, Math.abs(x[i])),
      `x[${i}] ${g} vs ${x[i]}`));
  });
}

test('reverse swaps vector elements without reversing their contents', () => {
  const src = 'v = [1.0, 2.0, 3.0]\nw = [4.0, 5.0, 6.0]\n'
    + 'x = reverse([v, w])\nn = lengthof(x)\na = x[1]\nb = x[2]\n';
  assert.equal(fixed(src, 'n'), 2);
  assert.deepEqual(array(src, 'a'), { shape: [3], data: [4, 5, 6] });
  assert.deepEqual(array(src, 'b'), { shape: [3], data: [1, 2, 3] });
  assert.deepEqual(array(src + 's = sizeof(x)', 's'), { shape: [1], data: [2] });
});

test('reverse preserves the source and reverses any outer length', () => {
  const src = 'a = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]\n'
    + 'r = reverse(a)\nrr = reverse(r)\nn = lengthof(r)';
  assert.equal(fixed(src, 'n'), 3);
  assert.deepEqual(array(src, 'r'), { shape: [3, 2], data: [5, 6, 3, 4, 1, 2] });
  assert.deepEqual(array(src, 'a'), { shape: [3, 2], data: [1, 2, 3, 4, 5, 6] });
  assert.deepEqual(array(src, 'rr'), { shape: [3, 2], data: [1, 2, 3, 4, 5, 6] });
});

test('reverse still refuses a matrix', () => {
  const src = 'M = rowstack([[1.0, 2.0], [3.0, 4.0]])\nr = reverse(M)';
  const errors = processSource(src).diagnostics.filter((d: any) => d.severity === 'error');
  assert.ok(errors.some((d: any) => /reverse.*expects/.test(d.message)));
});

test('addaxes reshapes the outer scan history while preserving each block', () => {
  const source = `
step(acc, x) = acc .+ x
history = scan(step, fill(0.0, [1, 2]), [1.0, 2.0])
result = joinblocks(addaxes(history, 0, 1))
reversed = joinblocks(addaxes(reverse(history), 0, 1))
`;
  assert.deepEqual(array(source, 'result'), { shape: [2, 2], data: [1, 1, 3, 3] });
  assert.deepEqual(array(source, 'reversed'), { shape: [2, 2], data: [3, 3, 1, 1] });
});

test('partition retains boolean cells for stacked conditional masks', () => {
  for (const spec of ['2', '[2, 2]']) {
    const value = fixed(`
flags = [true, false, false, true]
chunks = partition(flags, ${spec})
result = ifelse.(rowstack(chunks), 1, 2)
`, 'result');
    assert.deepEqual(value.shape, [2, 2]);
    assert.deepEqual(Array.from(value.data), [1, 2, 2, 1]);
  }
});

test('array rejects strings and records at any element depth', () => {
  for (const data of ['["a","b","c","d"]', '[record(a=1.0),record(a=3.0)]',
    '[["a"],["b"]]', '[[record(a=1.0)],[record(a=3.0)]]']) {
    for (const call of ['array(v,[lengthof(v)],[1])', 'array(data=v,size=[lengthof(v)],dimorder=[1])']) {
      const { diagnostics } = processSource(`v=${data}\nA=${call}`);
      assert.ok(diagnostics.some((d: any) => d.severity === 'error'
        && /array.*element.*(string|record)/.test(d.message)), data);
    }
  }
});

test('array reshapes the vector of elements and preserves each inner array', async () => {
  const data = '[[1,2],[3,4],[5,6],[7,8]]';
  for (const [order, pair] of [['[1,2]', [5,6]], ['[2,1]', [3,4]]] as const) {
    const src = `A=array(data=${data},size=[2,2],dimorder=${order})\nv=A[2,1]`;
    assert.deepEqual(array(src, 'v'), { shape: [2], data: pair });
    const { ctx } = makeMatCtx(`x ~ Normal(0.0,1.0)
A=array([[x,2.0],[3.0,4.0],[5.0,6.0],[7.0,8.0]],[2,2],${order})
v=A[2,1]
z=A[1,1][1]-x`, {sampleCount: 4});
    const v = (await ctx.getMeasure('v')).value;
    assert.deepEqual(v.shape, [4,2]);
    assert.deepEqual(Array.from(v.data), [...pair, ...pair, ...pair, ...pair]);
    assert.deepEqual(Array.from((await ctx.getMeasure('z')).value.data), [0,0,0,0]);
  }
});
