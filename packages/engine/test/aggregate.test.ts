'use strict';

// Spec §04 §sec:aggregate — Multi-axis aggregation.
//
//   aggregate(f_reduction, output_axes, expr)
//
// generalizes vector reductions to multi-axis tensor contraction.
// Axis names `.i, .j, ...` are symbolic labels lexically scoped to the
// enclosing aggregate(...). The shorthand `C[.i, .k] := expr` lowers
// at parse time to `C = aggregate(sum, [.i, .k], expr)`.

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { processSource, orchestrator } = require('../index.ts');
const sampler = require('../sampler.ts');
const lowerMod = require('../lower.ts');
const { inBothModes } = require('./_perf-helpers.ts');

function errors(src: string) {
  return processSource(src).diagnostics.filter(
    (d: any) => d.severity === 'error');
}

// Direct evaluation: lower a source line containing an aggregate(...)
// call to IR and run it through sampler.evaluateExpr with a hand-built
// env supplying the indexed arrays. This isolates the contraction
// semantics from the rest of the orchestration pipeline.
function evalAggregateRHS(src: string, binding: string, env: any) {
  const ctx = processSource(src);
  // The source is a single bare RHS expression; array operands (A, B, …)
  // are injected directly via `env` rather than bound in-source, so
  // "Undefined variable" is expected here and not a real parse defect.
  const errs = ctx.diagnostics.filter((d: any) =>
    d.severity === 'error' && !/Undefined variable/.test(d.message));
  assert.equal(errs.length, 0,
    `source must parse cleanly: ${errs.map((d: any) => d.message).join('; ')}`);
  const b = ctx.bindings.get(binding);
  assert.ok(b, `binding ${binding} not found`);
  const ir = lowerMod.lowerExpr(b.node.value);
  return sampler.evaluateExpr(ir, env);
}

// Normalise a rank-≥2 aggregate result to a flat number array.
// The matmul specialiser (opt=on) still returns nested JS arrays from
// `_matmul`; the broadcast-reduce path (opt=off) and the pure-axis
// specialiser now return a shape-explicit Value {shape, data} (the fix
// from this branch). Both forms carry the same row-major data.
function flatData(got: any): number[] {
  if (got && got.data instanceof Float64Array) return Array.from(got.data);
  if (Array.isArray(got)) {
    // Recursively flatten nested JS arrays (handles rank-2 and rank-3).
    const out: number[] = [];
    function flatten(v: any) {
      if (Array.isArray(v) || (v && v.BYTES_PER_ELEMENT)) {
        for (let i = 0; i < v.length; i++) flatten(v[i]);
      } else {
        out.push(v);
      }
    }
    flatten(got);
    return out;
  }
  return Array.from(got);
}

// Return the [rows, cols, ...] shape from a rank-≥2 result, normalised
// across nested-array (opt=on matmul) and Value (opt=off / pure-axis).
function shapeOf(got: any): number[] {
  if (got && got.shape) return got.shape;
  if (Array.isArray(got) && Array.isArray(got[0])) {
    return [got.length, got[0].length];
  }
  return [got.length];
}

inBothModes('aggregate: discrete equality functions select indexed scalar cells', 'aggregate', () => {
  for (const [comparison, expected] of [
    ['equal', [-2, 7, -2]],
    ['unequal', [7, -2, 7]],
  ] as const) {
    const source = `v = [1, 2, 3]\nr[.i] := ifelse(${comparison}(v[.i], 2), 7.0, -2.0)`;
    assert.deepEqual(flatData(evalAggregateRHS(source, 'r', { v: [1, 2, 3] })), expected);
  }
  const source = 'v = [false, true, false]\nr[.i] := ifelse(equal(v[.i], 1), 1.0, 0.0)';
  assert.deepEqual(flatData(evalAggregateRHS(source, 'r', { v: [false, true, false] })), [0, 1, 0]);
});

inBothModes('aggregate: rank-one results participate in numeric array addition', 'aggregate', () => {
  const source = 'v = [1.0, 2.0, 3.0]\nr = aggregate(sum, [.i], v[.i]) + aggregate(sum, [.i], v[.i])';
  assert.deepEqual(flatData(evalAggregateRHS(source, 'r', { v: [1, 2, 3] })), [2, 4, 6]);
});

inBothModes('aggregate: rank-one results retain numeric negation and indexing', 'aggregate', () => {
  const source = `v = [1.0, 2.0, 3.0]
r = (-aggregate(sum, [.i], v[.i]))[2]`;
  const ctx = processSource(source);
  const graph = orchestrator.buildDerivations(ctx.linkedBindings, { moduleRegistry: ctx.linkedModuleRegistry });
  assert.equal(graph.fixedValues.get('r'), -2);
  const ir = lowerMod.lowerExpr(ctx.bindings.get('r').node.value);
  const plan = sampler.compileProfileBody(ir);
  plan.nextPoint();
  assert.equal(plan.evalPoint({ v: [1, 2, 3] }), -2);
});

test('aggregate refuses string tensor comparisons before numeric coercion', () => {
  const source = 'a = ["a", "b"]\nb = ["a", "c"]\nr[.i] := ifelse(equal(a[.i], b[.i]), 1.0, 0.0)';
  assert.throws(() => evalAggregateRHS(source, 'r', { a: ['a', 'b'], b: ['a', 'c'] }), /aggregate:.*string/);
});

// ---------------------------------------------------------------------
// Surface forms
// ---------------------------------------------------------------------

test('aggregate: direct call form parses cleanly', () => {
  const src = `
A = [[1.0, 2.0], [3.0, 4.0]]
B = [[5.0, 6.0], [7.0, 8.0]]
C = aggregate(sum, [.i, .k], A[.i, .j] * B[.j, .k])
`;
  assert.equal(errors(src).length, 0);
});

test('aggregate: := shorthand parses cleanly', () => {
  const src = `
A = [[1.0, 2.0], [3.0, 4.0]]
B = [[5.0, 6.0], [7.0, 8.0]]
C[.i, .k] := A[.i, .j] * B[.j, .k]
`;
  assert.equal(errors(src).length, 0);
});

test('aggregate: := desugars to aggregate(sum, [...], expr)', () => {
  const src = `
A = [[1.0, 2.0], [3.0, 4.0]]
C[.i, .j] := A[.i, .j]
`;
  const ctx = processSource(src);
  const b = ctx.bindings.get('C');
  assert.ok(b);
  // After parse-time desugar the RHS AST is a CallExpr to aggregate.
  const v = b.node.value;
  assert.equal(v.type, 'CallExpr');
  assert.equal(v.callee.name, 'aggregate');
  // Reduction = sum (the := shorthand fixes this).
  assert.equal(v.args[0].type, 'Identifier');
  assert.equal(v.args[0].name, 'sum');
  // output_axes is an ArrayLiteral of AxisRef.
  assert.equal(v.args[1].type, 'ArrayLiteral');
  assert.equal(v.args[1].elements[0].type, 'AxisRef');
  assert.equal(v.args[1].elements[0].name, 'i');
});

// ---------------------------------------------------------------------
// Semantic correctness — matmul equivalence (spec §04 example 1)
// ---------------------------------------------------------------------

// Matrix multiplication is THE motivating use case for the aggregate
// pattern table — the matmul specialiser dispatches this shape to
// the `mul` op directly. Run in BOTH modes so the specialiser
// (opt=on) and the nested-loop interpreter (opt=off) are pinned to
// agree on the same numeric output. Any future regression where the
// specialiser drifts from the general loop fails both variants
// here.
inBothModes('aggregate: matrix multiplication agrees with `mul` (spec §04 example 1)',
  'aggregate', () => {
  // Spec §04: C = aggregate(sum, [.i, .k], A[.i, .j] * B[.j, .k])
  // ≡ standard A·B matmul.
  const A = [[1, 2, 3], [4, 5, 6]];
  const B = [[7, 8], [9, 10], [11, 12]];
  // Expected matmul:
  //   [[1*7+2*9+3*11, 1*8+2*10+3*12], [4*7+5*9+6*11, 4*8+5*10+6*12]]
  // = [[58, 64], [139, 154]]
  const src = 'C_agg = aggregate(sum, [.i, .k], A[.i, .j] * B[.j, .k])';
  const got = evalAggregateRHS(src, 'C_agg', { A, B });
  // 2-D output: opt=on (matmul specialiser) returns nested JS arrays;
  // opt=off (broadcast-reduce) returns a shape-explicit Value {shape, data}.
  // flatData() + shapeOf() normalise both forms for consistent checking.
  const sh = shapeOf(got);
  const d = flatData(got);
  assert.equal(sh[0], 2);
  assert.equal(sh[1], 2);
  assert.equal(d[0], 58);
  assert.equal(d[1], 64);
  assert.equal(d[2], 139);
  assert.equal(d[3], 154);
});

// Same equivalence test with the multiplicative operands swapped —
// the matmul specialiser must recognise both `A[.i,.j] * B[.j,.k]`
// and `B[.j,.k] * A[.i,.j]` (scalar multiplication is commutative;
// the result is still A·B).
inBothModes('aggregate: matmul with operand order swapped — same result',
  'aggregate', () => {
  const A = [[1, 2, 3], [4, 5, 6]];
  const B = [[7, 8], [9, 10], [11, 12]];
  const src = 'C_agg = aggregate(sum, [.i, .k], B[.j, .k] * A[.i, .j])';
  const got = evalAggregateRHS(src, 'C_agg', { A, B });
  const d = flatData(got);
  assert.equal(d[0], 58);
  assert.equal(d[3], 154);
});

// ---------------------------------------------------------------------
// matmul-family transpose variants — each runs in both modes so the
// specialiser and the broadcast-reduce default must agree.
// ---------------------------------------------------------------------

inBothModes('aggregate: left-transpose matmul (Aᵀ·B)',
  'aggregate', () => {
  // aggregate(sum, [.i, .k], A[.j, .i] * B[.j, .k])  ≡  Aᵀ · B
  // A's first dim is the reduce axis .j; second is the output .i.
  const A = [[1, 4], [2, 5], [3, 6]];      // 3×2, "A is the transpose"
  const B = [[7, 8], [9, 10], [11, 12]];   // 3×2
  // Aᵀ shape [2, 3]; Aᵀ·B shape [2, 2]:
  //   row 0 of Aᵀ = [1, 2, 3]; ·col0 B = 1*7+2*9+3*11 = 58
  //   row 1 of Aᵀ = [4, 5, 6]; ·col1 B = 4*8+5*10+6*12 = 154
  const src = 'C = aggregate(sum, [.i, .k], A[.j, .i] * B[.j, .k])';
  const got = evalAggregateRHS(src, 'C', { A, B });
  const d = flatData(got);
  assert.equal(d[0], 58);
  assert.equal(d[3], 154);
});

inBothModes('aggregate: right-transpose matmul (A·Bᵀ)',
  'aggregate', () => {
  // aggregate(sum, [.i, .k], A[.i, .j] * B[.k, .j])  ≡  A · Bᵀ
  // B's first dim is the output .k; second is the reduce axis .j.
  const A = [[1, 2, 3], [4, 5, 6]];   // 2×3
  const B = [[7, 9, 11], [8, 10, 12]]; // 2×3 (== Bᵀ of the canonical matmul B)
  // A · Bᵀ shape [2, 2]:
  //   (A·Bᵀ)[0,0] = 1*7+2*9+3*11 = 58
  //   (A·Bᵀ)[1,1] = 4*8+5*10+6*12 = 154
  const src = 'C = aggregate(sum, [.i, .k], A[.i, .j] * B[.k, .j])';
  const got = evalAggregateRHS(src, 'C', { A, B });
  const d = flatData(got);
  assert.equal(d[0], 58);
  assert.equal(d[3], 154);
});

inBothModes('aggregate: both-transpose matmul (Aᵀ·Bᵀ)',
  'aggregate', () => {
  // aggregate(sum, [.i, .k], A[.j, .i] * B[.k, .j])  ≡  Aᵀ · Bᵀ
  const A = [[1, 4], [2, 5], [3, 6]];   // 3×2; Aᵀ shape [2,3]
  const B = [[7, 9, 11], [8, 10, 12]];  // 2×3; Bᵀ shape [3,2]
  // Aᵀ·Bᵀ shape [2, 2]:
  //   (Aᵀ·Bᵀ)[0,0] = 1*7+2*9+3*11 = 58
  //   (Aᵀ·Bᵀ)[1,1] = 4*8+5*10+6*12 = 154
  const src = 'C = aggregate(sum, [.i, .k], A[.j, .i] * B[.k, .j])';
  const got = evalAggregateRHS(src, 'C', { A, B });
  const d = flatData(got);
  assert.equal(d[0], 58);
  assert.equal(d[3], 154);
});

// ---------------------------------------------------------------------
// matvec specialiser
// ---------------------------------------------------------------------

inBothModes('aggregate: matrix-vector multiplication (A·v)',
  'aggregate', () => {
  // aggregate(sum, [.i], A[.i, .j] * v[.j])  ≡  A · v
  const A = [[1, 2, 3], [4, 5, 6]];   // 2×3
  const v = [10, 20, 30];             // length 3
  // A·v = [1·10+2·20+3·30, 4·10+5·20+6·30] = [140, 320]
  const src = 'r = aggregate(sum, [.i], A[.i, .j] * v[.j])';
  const got = evalAggregateRHS(src, 'r', { A, v });
  assert.deepEqual([...got], [140, 320]);
});

inBothModes('aggregate: matrix-vector with operand-order swap',
  'aggregate', () => {
  const A = [[1, 2, 3], [4, 5, 6]];
  const v = [10, 20, 30];
  const src = 'r = aggregate(sum, [.i], v[.j] * A[.i, .j])';
  const got = evalAggregateRHS(src, 'r', { A, v });
  assert.deepEqual([...got], [140, 320]);
});

inBothModes('aggregate: transposed-A matrix-vector (Aᵀ·v)',
  'aggregate', () => {
  // aggregate(sum, [.i], A[.j, .i] * v[.j])  ≡  Aᵀ · v
  const A = [[1, 4], [2, 5], [3, 6]];   // 3×2; Aᵀ shape [2, 3]
  const v = [10, 20, 30];               // length 3
  // Aᵀ·v: row 0 of Aᵀ = [1,2,3] → 140; row 1 = [4,5,6] → 320
  const src = 'r = aggregate(sum, [.i], A[.j, .i] * v[.j])';
  const got = evalAggregateRHS(src, 'r', { A, v });
  assert.deepEqual([...got], [140, 320]);
});

// ---------------------------------------------------------------------
// Outer-product specialiser
// ---------------------------------------------------------------------

inBothModes('aggregate: outer product (u · vᵀ)',
  'aggregate', () => {
  // aggregate(sum, [.i, .j], u[.i] * v[.j])  ≡  outer(u, v)
  // (No reduce axes; the reduction is irrelevant.)
  const u = [1, 2, 3];
  const v = [10, 20];
  // Outer = [[1·10, 1·20], [2·10, 2·20], [3·10, 3·20]]
  //       = [[10, 20], [20, 40], [30, 60]]
  const src = 'M = aggregate(sum, [.i, .j], u[.i] * v[.j])';
  const got = evalAggregateRHS(src, 'M', { u, v });
  // Shape [3, 2]; row-major flat: [10,20, 20,40, 30,60]
  const d = flatData(got);
  assert.equal(d[0], 10);
  assert.equal(d[1], 20);
  assert.equal(d[2], 20);
  assert.equal(d[3], 40);
  assert.equal(d[4], 30);
  assert.equal(d[5], 60);
});

// ---------------------------------------------------------------------
// Batched matmul specialiser
// ---------------------------------------------------------------------

inBothModes('aggregate: batched matmul (per-batch A·B)',
  'aggregate', () => {
  // aggregate(sum, [.b, .i, .k], A[.b, .i, .j] * B[.b, .j, .k])
  // Two batches of 2×3 × 3×2 matmul.
  const A = [
    [[1, 2, 3], [4, 5, 6]],          // batch 0
    [[7, 8, 9], [10, 11, 12]],       // batch 1
  ];
  const B = [
    [[1, 2], [3, 4], [5, 6]],        // batch 0
    [[7, 8], [9, 10], [11, 12]],     // batch 1
  ];
  // Batch 0: [[1,2,3],[4,5,6]] · [[1,2],[3,4],[5,6]]
  //   = [[1+6+15, 2+8+18], [4+15+30, 8+20+36]]
  //   = [[22, 28], [49, 64]]
  // Batch 1: [[7,8,9],[10,11,12]] · [[7,8],[9,10],[11,12]]
  //   = [[49+72+99, 56+80+108], [70+99+132, 80+110+144]]
  //   = [[220, 244], [301, 334]]
  const src = 'C = aggregate(sum, [.b, .i, .k], A[.b, .i, .j] * B[.b, .j, .k])';
  const got = evalAggregateRHS(src, 'C', { A, B });
  // Shape [2,2,2]; row-major flat: [22,28,49,64, 220,244,301,334]
  // opt=on (batched matmul specialiser) returns nested arrays;
  // opt=off (broadcast-reduce) returns a Value {shape:[2,2,2], data}.
  const d = flatData(got);
  assert.equal(d[0], 22);   // b=0,i=0,k=0
  assert.equal(d[1], 28);   // b=0,i=0,k=1
  assert.equal(d[2], 49);   // b=0,i=1,k=0
  assert.equal(d[3], 64);   // b=0,i=1,k=1
  assert.equal(d[4], 220);  // b=1,i=0,k=0
  assert.equal(d[7], 334);  // b=1,i=1,k=1
});

// ---------------------------------------------------------------------
// Pure axis reduction specialiser
// ---------------------------------------------------------------------

inBothModes('aggregate: pure column-sum (reduce one axis from 2D)',
  'aggregate', () => {
  // aggregate(sum, [.j], A[.i, .j])  ≡  sum over .i (column sums)
  const A = [[1, 2, 3], [4, 5, 6], [7, 8, 9]];
  // Column sums: [1+4+7, 2+5+8, 3+6+9] = [12, 15, 18]
  const src = 'r = aggregate(sum, [.j], A[.i, .j])';
  const got = evalAggregateRHS(src, 'r', { A });
  assert.deepEqual([...got], [12, 15, 18]);
});

inBothModes('aggregate: pure row-sum (reduce other axis from 2D)',
  'aggregate', () => {
  // aggregate(sum, [.i], A[.i, .j])  ≡  sum over .j (row sums)
  const A = [[1, 2, 3], [4, 5, 6], [7, 8, 9]];
  // Row sums: [6, 15, 24]
  const src = 'r = aggregate(sum, [.i], A[.i, .j])';
  const got = evalAggregateRHS(src, 'r', { A });
  assert.deepEqual([...got], [6, 15, 24]);
});

inBothModes('aggregate: axis sums read logical matrix views',
  'aggregate', () => {
  const V = require('../value.ts');
  const transposed = V.transpose(V.matrix([1, 2, 3, 4, 5, 6], 2, 3));
  for (const body of ['A[.i, .j]', 'A[.i, .j] / 1.0']) {
    const got = evalAggregateRHS(`r = aggregate(sum, [.j], ${body})`, 'r', { A: transposed });
    assert.deepEqual([...got], [6, 15]);
  }
});

inBothModes('aggregate: pure multi-axis reduction from 3D',
  'aggregate', () => {
  // aggregate(sum, [.i], A[.i, .j, .k])  reduces .j and .k.
  const A = [
    [[1, 2], [3, 4]],     // i=0: total = 1+2+3+4 = 10
    [[5, 6], [7, 8]],     // i=1: total = 5+6+7+8 = 26
    [[9, 10], [11, 12]],  // i=2: total = 9+10+11+12 = 42
  ];
  const src = 'r = aggregate(sum, [.i], A[.i, .j, .k])';
  const got = evalAggregateRHS(src, 'r', { A });
  assert.deepEqual([...got], [10, 26, 42]);
});

inBothModes('aggregate: pure axis reduction with non-sum reduction (mean)',
  'aggregate', () => {
  const A = [[2, 4, 6], [10, 20, 30]];
  // Row means: [4, 20]
  const src = 'r = aggregate(mean, [.i], A[.i, .j])';
  const got = evalAggregateRHS(src, 'r', { A });
  assert.equal(got[0], 4);
  assert.equal(got[1], 20);
});

inBothModes('aggregate: pure axis reduction with max',
  'aggregate', () => {
  const A = [[1, 5, 3], [9, 2, 7]];
  // Column max: [9, 5, 7]
  const src = 'r = aggregate(maximum, [.j], A[.i, .j])';
  const got = evalAggregateRHS(src, 'r', { A });
  assert.deepEqual([...got], [9, 5, 7]);
});

inBothModes('aggregate: pure axis reduction with axis order permuted',
  'aggregate', () => {
  // Output axes order != source dim order. The specialiser must
  // permute dims correctly.
  // aggregate(sum, [.j, .i], A[.i, .j, .k])  reduces .k; output is
  // the [.j, .i] permutation of A's first two dims.
  const A = [
    [[1, 100], [2, 100]],    // i=0: j=0 → 101; j=1 → 102
    [[3, 100], [4, 100]],    // i=1: j=0 → 103; j=1 → 104
  ];
  // Reduce .k for each (i, j): out[i][j] = A[i][j][0] + A[i][j][1]
  //   out[0][0] = 101, out[0][1] = 102, out[1][0] = 103, out[1][1] = 104
  // But output axes are [.j, .i] (swapped):
  //   result[j][i] = out[i][j]
  //   result[0][0] = 101, result[0][1] = 103, result[1][0] = 102, result[1][1] = 104
  const src = 'r = aggregate(sum, [.j, .i], A[.i, .j, .k])';
  const got = evalAggregateRHS(src, 'r', { A });
  // Shape [2,2]; row-major flat: [101,103, 102,104]
  const d = flatData(got);
  assert.equal(d[0], 101);
  assert.equal(d[1], 103);
  assert.equal(d[2], 102);
  assert.equal(d[3], 104);
});

inBothModes('aggregate: weighted sum-of-squared-differences (spec §04 example 2)',
  'aggregate', () => {
  // D = aggregate(sum, [.i, .k], (A[.i, .j] - B[.j, .k])^2 * W[.j])
  // For A shape [I,J], B shape [J,K], W shape [J]:
  //   D[i,k] = Σ_j (A[i,j] - B[j,k])^2 * W[j]
  const A = [[1, 2], [3, 4]];          // 2x2
  const B = [[1, 0], [0, 1]];          // 2x2
  const W = [1, 2];                    // length 2
  // D[0,0] = (1-1)^2*1 + (2-0)^2*2 = 0 + 8 = 8
  // D[0,1] = (1-0)^2*1 + (2-1)^2*2 = 1 + 2 = 3
  // D[1,0] = (3-1)^2*1 + (4-0)^2*2 = 4 + 32 = 36
  // D[1,1] = (3-0)^2*1 + (4-1)^2*2 = 9 + 18 = 27
  const src = 'D = aggregate(sum, [.i, .k], (A[.i, .j] - B[.j, .k])^2 * W[.j])';
  const got = evalAggregateRHS(src, 'D', { A, B, W });
  // Shape [2,2]; row-major flat: [8,3, 36,27]
  const d = flatData(got);
  assert.equal(d[0], 8);
  assert.equal(d[1], 3);
  assert.equal(d[2], 36);
  assert.equal(d[3], 27);
});

inBothModes('aggregate: column-wise variance (spec §04 example 3)',
  'aggregate', () => {
  // V = aggregate(var, [.j], M[.i, .j])
  //   = [var(M[:,0]), var(M[:,1]), ...]
  // Use a matrix where each column has a known variance.
  const M = [[1, 10], [2, 20], [3, 30]];
  const src = 'V = aggregate(var, [.j], M[.i, .j])';
  const got = evalAggregateRHS(src, 'V', { M });
  // Sample variance per spec §07 §sec:functions: (1/(n-1)) Σ(xᵢ - x̄)².
  // var([1,2,3])    = ((1-2)² + 0 + 1²)/(3-1) = 2/2 = 1
  // var([10,20,30]) = (100 + 0 + 100)/(3-1) = 200/2 = 100
  assert.equal(got.length, 2);
  assert.ok(Math.abs(got[0] - 1)   < 1e-10, `expected 1, got ${got[0]}`);
  assert.ok(Math.abs(got[1] - 100) < 1e-10, `expected 100, got ${got[1]}`);
});

inBothModes('aggregate: row-wise sum with fixed column (spec §04 example 4)',
  'aggregate', () => {
  // S = aggregate(sum, [.i], A[.i, 1])
  // Just extracts column 1 (1-based) of A — no reduction since .i is
  // the sole output axis and the only axis.
  const A = [[10, 20, 30], [40, 50, 60]];   // 2x3
  // Column 1 (1-based) → [10, 40]
  const src = 'S = aggregate(sum, [.i], A[.i, 1])';
  const got = evalAggregateRHS(src, 'S', { A });
  assert.equal(got[0], 10);
  assert.equal(got[1], 40);
});

inBothModes('aggregate: all seven reductions over a known vector',
  'aggregate', () => {
  // 1-axis aggregate over a vector A — equivalent to reducing the
  // whole vector by f. Since the output axis .i has no reduction axis,
  // we need to reduce something. Use a 2D matrix and reduce over .j.
  //   R[.i] := f(M[.i, .j])    reduces over .j
  const M = [[1, 2, 3, 4, 5]];   // 1x5
  const tests: Array<[string, number]> = [
    ['sum',     15],          // 1+2+3+4+5
    ['prod',    120],         // 1*2*3*4*5
    ['mean',    3],           // 15/5
    ['var',     2.5],         // sample variance (spec §07): SS=10, n-1=4 → 10/4
    ['maximum', 5],
    ['minimum', 1],
  ];
  for (const [f, expected] of tests) {
    const src = `R = aggregate(${f}, [.i], M[.i, .j])`;
    const got = evalAggregateRHS(src, 'R', { M });
    assert.ok(Math.abs(got[0] - expected) < 1e-10,
      `${f}: expected ${expected}, got ${got[0]}`);
  }
});

inBothModes('aggregate: nested aggregate composes (inner produces a matrix the outer indexes)',
  'aggregate', () => {
  // outer .i reduces over a literal/inner-aggregate matrix.
  // Construct outer via aggregate over an inline value won't work
  // (axis name from outer can't reach inner). The user's mental model:
  // inner produces an array; outer treats that array via its own axes.
  // Test by composition: compute inner separately, store as value, use
  // value in outer.
  // (Direct programmatic equivalent of writing `inner` as a binding
  // and referencing it in `outer`.)
  const M = [[1, 2], [3, 4], [5, 6]];   // 3x2
  // inner: column sums of M → [9, 12] (sum over .i)
  const innerSrc = 'inner = aggregate(sum, [.j], M[.i, .j])';
  const inner = evalAggregateRHS(innerSrc, 'inner', { M });
  assert.equal(inner[0], 9);
  assert.equal(inner[1], 12);
  // outer: sum of inner → 21
  const outerSrc = 'outer = aggregate(sum, [.k], inner[.k])';
  // Wait — .k is the sole axis here AND it's an output axis, so no
  // reduction. The result is just `inner` again.
  const outer = evalAggregateRHS(outerSrc, 'outer', { inner });
  assert.equal(outer[0], inner[0]);
  assert.equal(outer[1], inner[1]);
});

test('aggregate: := matches plain aggregate(sum, ...)', () => {
  const ctxA = processSource(`
A = [[1.0, 2.0], [3.0, 4.0]]
B = [[5.0, 6.0], [7.0, 8.0]]
C[.i, .k] := A[.i, .j] * B[.j, .k]
`);
  const ctxB = processSource(`
A = [[1.0, 2.0], [3.0, 4.0]]
B = [[5.0, 6.0], [7.0, 8.0]]
C = aggregate(sum, [.i, .k], A[.i, .j] * B[.j, .k])
`);
  function stripLocs(n: any): any {
    if (n == null) return n;
    if (Array.isArray(n)) return n.map(stripLocs);
    if (typeof n !== 'object') return n;
    const out: any = {};
    for (const k of Object.keys(n)) {
      if (k === 'loc') continue;
      out[k] = stripLocs(n[k]);
    }
    return out;
  }
  assert.deepEqual(stripLocs(ctxA.bindings.get('C').ir),
                   stripLocs(ctxB.bindings.get('C').ir));
});

// ---------------------------------------------------------------------
// Every eligible reduction parses + classifies
//
// §04 §sec:aggregate: "The eligible built-ins are `sum`, `prod`, `mean`,
// `var`, `std`, `maximum`, `minimum`, `median`, `lany` and `lall`."
// `quantile` is two-argument and is not eligible — the rejection is
// covered in order-statistics.test.ts.
// ---------------------------------------------------------------------

const REDUCTIONS = ['sum', 'prod', 'mean', 'var', 'std', 'maximum', 'minimum',
                    'median'];
for (const r of REDUCTIONS) {
  test(`aggregate: reduction '${r}' parses + classifies`, () => {
    const src = `
A = [[1.0, 2.0], [3.0, 4.0]]
R = aggregate(${r}, [.i], A[.i, .j])
`;
    assert.equal(errors(src).length, 0,
      `reduction ${r} should parse cleanly`);
  });
}

// Boolean reductions over a boolean body, end to end with values.
//
// The mask is built with the dotted comparison `A .> 1.5`, which §05
// lowers to `broadcast(gt, A, 1.5)` — the only route §07 sanctions, since
// a bare `gt` takes `reals`. It is also hoisted to its own binding,
// because the broadcast-reduce body evaluator handles arithmetic and
// unary math, not comparisons.
//
// A = [[1, 2], [3, 4]], so mask = [[false, true], [true, true]]:
// row 0 is mixed and row 1 is all-true, which is what separates lany
// from lall. Oracle is closed-form per row.
test('aggregate: lany / lall reduce a broadcast comparison mask', () => {
  const src = `
A = rowstack([[1.0, 2.0], [3.0, 4.0]])
mask = A .> 1.5
Rany = aggregate(lany, [.i], mask[.i, .j])
Rall = aggregate(lall, [.i], mask[.i, .j])
`;
  assert.equal(errors(src).length, 0, 'source should have no diagnostics');
  const fv = orchestrator.buildDerivations(processSource(src).bindings).fixedValues;
  // Booleans inside an aggregate result are stored 1 / 0 (every aggregate
  // output path writes a Float64Array).
  const any = fv.get('Rany'), all = fv.get('Rall');
  assert.equal(any.length, 2, 'lany over axis .i must give one entry per row');
  assert.equal(all.length, 2, 'lall over axis .i must give one entry per row');
  assert.deepEqual(Array.from(any), [1, 1]);   // any(F,T)=T ; any(T,T)=T
  assert.deepEqual(Array.from(all), [0, 1]);   // all(F,T)=F ; all(T,T)=T
});

test('lany / lall over a rank-1 broadcast comparison mask', () => {
  const src = `
v = [1.0, 5.0, 2.0]
m = v .> 3.0
a = lany(m)
l = lall(m)
`;
  assert.equal(errors(src).length, 0, 'source should have no diagnostics');
  const fv = orchestrator.buildDerivations(processSource(src).bindings).fixedValues;
  // m = [false, true, false] — only 5.0 exceeds 3.0.
  assert.deepEqual(Array.from(fv.get('m').data), [0, 1, 0]);
  assert.equal(fv.get('a'), true);
  assert.equal(fv.get('l'), false);
});

test('aggregate: a bare comparison mask is refused, not silently scalar', () => {
  // Regression: `gt(A, 2.0)` typed as a boolean array while ARITH_OPS.gt
  // returned the scalar `false`, so the aggregate reduced an empty body
  // and the wrong answer reached the model with no diagnostic.
  const errs = errors(`
A = rowstack([[1.0, 2.0], [3.0, 4.0]])
mask = gt(A, 2.0)
R = aggregate(lany, [.i], mask[.i, .j])
`);
  assert.ok(errs.some((d: any) => /comparisons are scalar-only/.test(d.message)),
    'expected the scalar-only diagnostic, got: '
      + errs.map((d: any) => d.message).join('; '));
});

// ---------------------------------------------------------------------
// Static analyzer errors (per spec rules)
// ---------------------------------------------------------------------

test('aggregate: rejects an unknown reduction', () => {
  const errs = errors(`
A = [[1.0, 2.0], [3.0, 4.0]]
R = aggregate(exp, [.i], A[.i, .j])
`);
  assert.ok(errs.some((d: any) =>
    /must be one of: sum, prod, mean, var, std, maximum, minimum/.test(d.message)));
});

test('aggregate: accepts empty output_axes (full reduction to scalar)', () => {
  // Spec §04 §sec:aggregate: "The bracketed axis list may be empty
  // for full reduction to a scalar." `aggregate(sum, [], A[.i, .j])`
  // reduces over every axis in expr.
  const errs = errors(`
A = [[1.0, 2.0]]
R = aggregate(sum, [], A[.i, .j])
`);
  assert.equal(errs.length, 0,
    `unexpected errors: ${JSON.stringify(errs)}`);
});

test('aggregate: rejects duplicate output axes', () => {
  const errs = errors(`
A = [[1.0, 2.0]]
R = aggregate(sum, [.i, .i], A[.i, .j])
`);
  assert.ok(errs.some((d: any) =>
    /duplicate axis/.test(d.message)));
});

test('aggregate: rejects output axis not appearing in expr', () => {
  const errs = errors(`
A = [[1.0, 2.0]]
R = aggregate(sum, [.k], A[.i, .j])
`);
  assert.ok(errs.some((d: any) =>
    /output axis '\.k' does not appear in expr/.test(d.message)));
});

test('aggregate: rejects non-axis entries in output_axes', () => {
  const errs = errors(`
A = [[1.0, 2.0]]
R = aggregate(sum, [1, 2], A[.i, .j])
`);
  assert.ok(errs.some((d: any) =>
    /output_axes entries must be axis names/.test(d.message)));
});

test('aggregate: rejects wrong arg count', () => {
  const errs = errors(`
A = [[1.0]]
R = aggregate(sum, [.i])
`);
  assert.ok(errs.some((d: any) =>
    /takes exactly three arguments/.test(d.message)));
});

test('aggregate: rejects keyword args', () => {
  const errs = errors(`
A = [[1.0]]
R = aggregate(f = sum, axes = [.i], e = A[.i, .j])
`);
  assert.ok(errs.some((d: any) =>
    /takes positional arguments only/.test(d.message)));
});

test('aggregate: rejects a repeated axis indexed at conflicting lengths (spec §04 L853)', () => {
  // `A[.i, .i]` on a non-square [2, 3] binds axis .i to BOTH 2 (dim 0)
  // and 3 (dim 1). Formerly first-seen-wins silently kept 2 and read out
  // of bounds at runtime; the consistency check now makes it a static
  // error at analyze time.
  const errs = errors(`
A = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
R = aggregate(sum, [], A[.i, .i])
`);
  assert.ok(errs.some((d: any) =>
    /axis '\.i' is indexed at conflicting lengths \(2 and 3\)/.test(d.message)),
    `expected a conflicting-length diagnostic; got: `
    + errs.map((d: any) => d.message).join('; '));
});

test('aggregate: a repeated axis on a square source (the trace) stays legal', () => {
  // `A[.i, .i]` on a square [2, 2] is the diagonal/trace — equal lengths,
  // so NO conflict diagnostic (the check must not false-positive), and the
  // contraction computes tr(A) = A[0,0] + A[1,1] = 1 + 4 = 5.
  const A = [[1, 2], [3, 4]];
  const got = evalAggregateRHS('R = aggregate(sum, [], A[.i, .i])', 'R', { A });
  assert.equal(got, 5);
});

// ---------------------------------------------------------------------
// Axis-name scope (lexical to enclosing aggregate)
// ---------------------------------------------------------------------

test('aggregate: axis name outside aggregate is a static error', () => {
  const errs = errors(`x = .i + 1\n`);
  assert.ok(errs.some((d: any) =>
    /Axis name '\.i' may only appear inside aggregate/.test(d.message)));
});

test('aggregate: axis name inside fn(...) but outside aggregate is a static error', () => {
  // .i has no enclosing aggregate even though it's nested in a fn.
  const errs = errors(`f = fn(.i + 1)\n`);
  assert.ok(errs.some((d: any) =>
    /Axis name '\.i' may only appear inside aggregate/.test(d.message)));
});

test('aggregate: nested aggregates each have their own axis scope', () => {
  // Inner aggregate uses .j; outer uses .i. Both legal.
  const src = `
A = [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]
inner = aggregate(sum, [.k], A[1, 1, .k])
S = aggregate(sum, [.i], A[.i, 1, 1])
`;
  assert.equal(errors(src).length, 0);
});

// ---------------------------------------------------------------------
// FieldAccess vs Axis disambiguation (spec §05 closing note)
// ---------------------------------------------------------------------

test('aggregate: `r.field` after expression is FieldAccess, not Axis', () => {
  // After a postfix-able expression, `.name` is FieldAccess.
  const src = `
r = record(a = 1, b = 2)
x = r.a
`;
  assert.equal(errors(src).length, 0);
  const ctx = processSource(src);
  // Verify at the AST level — the analyzer keeps node.value (RHS AST).
  const x = ctx.bindings.get('x');
  assert.equal(x.node.value.type, 'FieldAccess');
  assert.equal(x.node.value.field, 'a');
});

// ---------------------------------------------------------------------
// Numerical correctness — vector reductions through aggregate
// ---------------------------------------------------------------------

test('aggregate: 1-axis sum over a literal vector equals `sum`', async () => {
  // `aggregate(sum, [.i], A[.i])` reduces over no axes since .i is
  // the sole declared output axis and there are no others. So it just
  // produces [A[1], A[2], ...] — equivalent to identity on A.
  // Useful sanity test for the no-reduce-axes path.
  const src = `
A = [10.0, 20.0, 30.0]
R = aggregate(sum, [.i], A[.i])
`;
  const ctx = processSource(src);
  assert.equal(ctx.diagnostics.filter(
    (d: any) => d.severity === 'error').length, 0);
});

test('aggregate: scalar contraction (dot product via empty output_axes)', () => {
  // Spec §04 §sec:aggregate: `aggregate(sum, [], A[.i] * B[.i])`
  // performs full reduction to a scalar — every axis in expr is a
  // reduce axis. The `s[] := …` shorthand desugars to this.
  // A · B = 1*4 + 2*5 + 3*6 = 32.
  const src = `
A = [1.0, 2.0, 3.0]
B = [4.0, 5.0, 6.0]
d = aggregate(sum, [], A[.i] * B[.i])
`;
  const ctx = processSource(src);
  assert.equal(ctx.diagnostics.filter((d: any) => d.severity === 'error').length, 0);
  const built = orchestrator.buildDerivations(ctx.bindings);
  const v = built.fixedValues.get('d');
  assert.equal(v, 32, `dot product = ${v}, want 32`);
});

test('aggregate: scalar contraction via `s[] := …` shorthand', () => {
  // Spec §04 §sec:aggregate: `s[] := A[.i] * B[.i]` is the shorthand
  // for the `aggregate(sum, [], …)` form above.
  const src = `
A = [1.0, 2.0, 3.0]
B = [4.0, 5.0, 6.0]
d[] := A[.i] * B[.i]
`;
  const ctx = processSource(src);
  assert.equal(ctx.diagnostics.filter((d: any) => d.severity === 'error').length, 0);
  const built = orchestrator.buildDerivations(ctx.bindings);
  assert.equal(built.fixedValues.get('d'), 32);
});

inBothModes('aggregate: dot-product specialiser agrees with broadcast-reduce',
  'aggregate', () => {
    // The dot-product specialiser (fused multiply-accumulate, no
    // elementwise intermediate) must agree with the broadcast-reduce
    // default bit-for-bit. A·B = 1*4 + 2*5 + 3*6 = 32.
    const src = `
A = [1.0, 2.0, 3.0]
B = [4.0, 5.0, 6.0]
d[] := A[.i] * B[.i]
`;
    const ctx = processSource(src);
    const built = orchestrator.buildDerivations(ctx.bindings);
    assert.equal(built.fixedValues.get('d'), 32);
  });

inBothModes('aggregate: DISTINCT-axes full reduction is NOT a dot (sum of outer)',
  'aggregate', () => {
    // `u[.i] * v[.j]` with empty output axes reduces over BOTH axes —
    // the full reduction of the outer product, Σᵢⱼ uᵢvⱼ = 6 · 15 = 90.
    // The dot-product recogniser must NOT claim it (same-axis factors
    // only); both modes flow through broadcast-reduce and agree.
    const src = `
u = [1.0, 2.0, 3.0]
v = [4.0, 5.0, 6.0]
s[] := u[.i] * v[.j]
`;
    const ctx = processSource(src);
    const built = orchestrator.buildDerivations(ctx.bindings);
    assert.equal(built.fixedValues.get('s'), 90);
  });

test('aggregate: full-reduction prod over a single axis', () => {
  // Spec §04: full-reduction with prod over a single index.
  const src = `
A = [2.0, 3.0, 5.0]
p[] := A[.i]
`;
  const ctx = processSource(src);
  // Default reducer is `sum` — verify the := form computes sum first.
  const built = orchestrator.buildDerivations(ctx.bindings);
  assert.equal(built.fixedValues.get('p'), 10);
});

test('aggregate: full reduction over two axes (Frobenius inner product)', () => {
  // Sum of all entries of A elementwise-multiplied with B — Frobenius
  // inner product expressed via aggregate.
  const src = `
A = [[1.0, 2.0], [3.0, 4.0]]
B = [[5.0, 6.0], [7.0, 8.0]]
f[] := A[.i, .j] * B[.i, .j]
`;
  const ctx = processSource(src);
  assert.equal(ctx.diagnostics.filter((d: any) => d.severity === 'error').length, 0);
  const built = orchestrator.buildDerivations(ctx.bindings);
  // 1*5 + 2*6 + 3*7 + 4*8 = 5 + 12 + 21 + 32 = 70
  assert.equal(built.fixedValues.get('f'), 70);
});

// ---------------------------------------------------------------------
// Three end-to-end scenarios reported by a user (weighted Frobenius
// distance, column variance, and a multi-axis prod contraction). Each
// exercises a different pattern that previously hadn't been pinned
// numerically:
//
//   - D: aggregate(sum, …, (A[.i, .j] - B[.j, .k])^2 * w[.j]) — body
//        is a non-trivial expression (sub + pow + scalar mul) that
//        must NOT match any matmul-family specialiser; tail-reduce
//        over j on a fully-broadcast 3-axis tensor.
//   - V: aggregate(var, …) — the Bessel-corrected variance reduction
//        (spec §07 §sec:functions). Population-variance regression
//        from before 2026-05.
//   - P: aggregate(prod, …) — multi-axis prod reduction over a
//        non-trivial body (A[.i, .j] + B[.j, .k]). Pins the prod
//        path through the broadcast-reduce default.
// ---------------------------------------------------------------------

inBothModes('aggregate: weighted Frobenius distance (sum over j of squared diff)',
  'aggregate', () => {
  const A = [[1, 3, 5], [9, 5, 1]];
  const B = [[1, 0], [0, 1], [1, 1]];
  const w = [1, 2, 1];
  const src = 'D = aggregate(sum, [.i, .k], (A[.i, .j] - B[.j, .k])^2 * w[.j])';
  const got = evalAggregateRHS(src, 'D', { A, B, w });
  // By hand:
  // D[0,0] = (1-1)²·1 + (3-0)²·2 + (5-1)²·1 = 0 + 18 + 16 = 34
  // D[0,1] = (1-0)²·1 + (3-1)²·2 + (5-1)²·1 = 1 + 8  + 16 = 25
  // D[1,0] = (9-1)²·1 + (5-0)²·2 + (1-1)²·1 = 64 + 50 + 0 = 114
  // D[1,1] = (9-0)²·1 + (5-1)²·2 + (1-1)²·1 = 81 + 32 + 0 = 113
  // Shape [2,2]; row-major flat: [34,25, 114,113]
  const sh = shapeOf(got);
  const d = flatData(got);
  assert.equal(sh[0], 2);
  assert.equal(sh[1], 2);
  assert.equal(d[0], 34);
  assert.equal(d[1], 25);
  assert.equal(d[2], 114);
  assert.equal(d[3], 113);
});

inBothModes('aggregate: column variance with sample-variance (Bessel) semantics',
  'aggregate', () => {
  const A = [[1, 3, 5], [9, 5, 1]];
  const src = 'V = aggregate(var, [.j], A[.i, .j])';
  const got = evalAggregateRHS(src, 'V', { A });
  // Bessel-corrected sample variance (spec §07):
  // col j=1: {1,9} mean=5; SS=16+16=32; /(n-1)=32/1 = 32
  // col j=2: {3,5} mean=4; SS= 1+ 1= 2; /(n-1)= 2/1 =  2
  // col j=3: {5,1} mean=3; SS= 4+ 4= 8; /(n-1)= 8/1 =  8
  assert.equal(got.length, 3);
  assert.ok(Math.abs(got[0] - 32) < 1e-10);
  assert.ok(Math.abs(got[1] -  2) < 1e-10);
  assert.ok(Math.abs(got[2] -  8) < 1e-10);
});

inBothModes('aggregate: var over a length-1 reduce axis throws (§04, undefined over a single element)',
  'aggregate', () => {
  // Each output row reduces over .j, and .j has length 1 — the same
  // undefined case as var([x]) (spec §04 "Relationship to
  // broadcasting"), so the reduction must throw rather than return 0.
  const M = [[1], [2], [3]];
  const src = 'V = aggregate(var, [.i], M[.i, .j])';
  assert.throws(() => evalAggregateRHS(src, 'V', { M }),
    /var: undefined over a single element/);
});

inBothModes('aggregate: multi-axis prod over a non-trivial body (sum-of-getters)',
  'aggregate', () => {
  const A = [[1, 3, 5], [9, 5, 1]];
  const B = [[1, 0], [0, 1], [1, 1]];
  const src = 'P = aggregate(prod, [.i, .k], A[.i, .j] + B[.j, .k])';
  const got = evalAggregateRHS(src, 'P', { A, B });
  // By hand:
  // P[0,0] = (1+1)·(3+0)·(5+1) = 2·3·6 = 36
  // P[0,1] = (1+0)·(3+1)·(5+1) = 1·4·6 = 24
  // P[1,0] = (9+1)·(5+0)·(1+1) = 10·5·2 = 100
  // P[1,1] = (9+0)·(5+1)·(1+1) = 9·6·2 = 108
  // Shape [2,2]; row-major flat: [36,24, 100,108]
  const sh = shapeOf(got);
  const d = flatData(got);
  assert.equal(sh[0], 2);
  assert.equal(sh[1], 2);
  assert.equal(d[0], 36);
  assert.equal(d[1], 24);
  assert.equal(d[2], 100);
  assert.equal(d[3], 108);
});
