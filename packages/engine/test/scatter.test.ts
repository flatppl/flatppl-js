'use strict';

// scatter / scatter0 (spec §07 "Field and element access"): an array of shape
// `size`, zero except at the selected positions, where a repeated position
// holds the sum of its values. Expected values are worked by hand from the
// spec entry, never read back from the engine.

const { test } = require('node:test');
const assert = require('node:assert/strict');

const sampler = require('../sampler.ts');
const V = require('../value.ts');
const { processSource, orchestrator, computeFullDAG } = require('../index.ts');
const { compileInferenceTarget } = require('../gradient-inference.ts');
const { inBothModes } = require('./_perf-helpers.ts');

function fixed(src: string, name = 'x'): any {
  const r = processSource(src);
  assert.deepEqual(r.diagnostics.filter((d: any) => d.severity === 'error').map((d: any) => d.message), [], src);
  return orchestrator.buildDerivations(r.bindings).fixedValues.get(name);
}

function expectArray(src: string, shape: number[], data: number[]) {
  const v = fixed(src);
  assert.deepEqual(v.shape, shape, src);
  assert.deepEqual(Array.from(v.data), data, src);
}

function refuses(src: string, message: RegExp) {
  const errs = processSource(src).diagnostics.filter((d: any) => d.severity === 'error');
  assert.equal(errs.length, 1, src + ': ' + errs.map((d: any) => d.message).join('; '));
  assert.match(errs[0].message, message, src);
}

test('scatter: closed-form values from the spec entry', () => {
  expectArray('x = scatter(2.5, 5, 3)', [5], [0, 0, 2.5, 0, 0]);
  // Position 2 is selected twice: 1 + 3.
  expectArray('x = scatter([1.0, 2.0, 3.0], 4, [2, 4, 2])', [4], [0, 4, 0, 2]);
  expectArray('x = scatter0([1.0, 2.0, 3.0], 4, [1, 3, 1])', [4], [0, 4, 0, 2]);
  expectArray('x = scatter([1.0, 2.0], [2, 3], all, 2)', [2, 3], [0, 1, 0, 0, 2, 0]);
  expectArray('x = scatter([7.0, 8.0], [2, 3], 2, [3, 1])', [2, 3], [0, 0, 0, 8, 0, 7]);
  // Both rows of values land on row 2: [1 + 3, 2 + 4].
  expectArray('x = scatter(rowstack([[1.0, 2.0], [3.0, 4.0]]), [2, 2], [2, 2], all)', [2, 2], [0, 0, 4, 6]);
  expectArray('x = scatter(zeros(0), 3, fill(1, 0))', [3], [0, 0, 0]);
  expectArray('x = scatter(5.0, [1, 3], only, 2)', [1, 3], [0, 5, 0]);
  expectArray('x = scatter0(5.0, [1, 3], only, 0)', [1, 3], [5, 0, 0]);
});

test('scatter: a user function can group counts before integer division', () => {
  const source = `group(x) = scatter(x, 2, [1, 2, 2])
    category(x) = div.(group(x), [1, 2])`;
  expectArray(source + '\nx = category([1, 3, 3])', [2], [1, 3]);
  const real = processSource(source + '\nx = category([1.5, 3.0, 3.0])');
  assert.ok(real.diagnostics.some((d: any) => /div: operands must be integer/.test(d.message)));
});

test('scatter: the result has shape size and the element type of values', () => {
  const type = (src: string) => processSource(src).bindings.get('x').inferredType;
  assert.deepEqual(type('x = scatter([1, 2], 3, [1, 3])'),
    { kind: 'array', rank: 1, shape: [3], elem: { kind: 'scalar', prim: 'integer' } });
  assert.deepEqual(type('x = scatter(2.5, [2, 3], 1, 2)'),
    { kind: 'array', rank: 2, shape: [2, 3], elem: { kind: 'scalar', prim: 'real' } });
  expectArray('x = scatter([1, 2], 3, [1, 3])', [3], [1, 0, 2]);
});

test('scatter: static refusals', () => {
  refuses('x = scatter(1.0, 3, 4)', /^scatter: index 4 out of range \[1, 3\]/);
  refuses('x = scatter0(1.0, 3, 3)', /^scatter0: index 3 out of range \[0, 2\]/);
  refuses('x = scatter(1.0, 3, [1, 5])', /^scatter: index 5 out of range \[1, 3\]/);
  refuses('x = scatter(1.0, 3, 2.0)', /^scatter: `index 1` must be an integer or an integer vector, got real/);
  refuses('x = scatter(1.0, 3, [1.0, 2.0])', /^scatter: `index 1` must be an integer or an integer vector/);
  refuses('x = scatter(1.0, 5.0, 2)', /^scatter: `size` must be an integer or an integer vector, got real/);
  refuses('x = scatter(1.0, 0, 1)', /^scatter: `size` must be a positive integer .*, got 0$/);
  refuses('x = scatter(1.0, [2, 0], 1, 1)', /^scatter: `size` must be a positive integer .*, got \[2, 0\]$/);
  refuses('x = scatter(1.0, [2, 3], 1)', /^scatter: expects one selector per result axis \(2\), got 1$/);
  refuses('x = scatter(1.0, 3, rowstack([[1, 2], [3, 1]]))', /^scatter: index array 1 must have one axis/);
  refuses('x = scatter([1.0, 2.0], 4, [1, 2, 3])', /^scatter: `values` must have shape \[3\]/);
  refuses('x = scatter([1.0], 4, 2)', /^scatter: `values` must be a scalar when every selector is a single index/);
  refuses('x = scatter(1.0, 4, all)', /^scatter: `values` must be an array of shape \[4\], got real$/);
  refuses('x = scatter(true, 3, 1)', /^scatter: `values` must be numeric, got boolean$/);
  refuses('x = scatter(1.0, 3, only)', /^scatter: 'only' selector requires the result axis to have length 1/);
  // §03: a nested literal is a vector of vectors, not a matrix.
  refuses('x = scatter([[1.0, 2.0], [3.0, 4.0]], [2, 2], [2, 2], all)', /vector of vectors .* `rowstack\(\.\.\.\)`/);
});

test('scatter: runtime index and shape errors throw', () => {
  const lit = (value: any) => ({ kind: 'lit', value });
  const call = (op: string, ...args: any[]) => ({ kind: 'call', op, args });
  const ev = (ir: any) => sampler.evaluateExpr(ir, {});
  assert.throws(() => ev(call('scatter', lit(1), lit(3), lit(4))), /scatter: index 4 out of range \[1, 3\]/);
  assert.throws(() => ev(call('scatter', lit(1), lit(3), lit(0))), /scatter: index 0 out of range \[1, 3\]/);
  assert.throws(() => ev(call('scatter0', lit(1), lit(3), lit(3))), /scatter0: index 3 out of range \[0, 2\]/);
  assert.throws(() => ev(call('scatter', lit([1, 2]), lit(3), lit([1, 4]))), /index 4 out of range/);
  assert.throws(() => ev(call('scatter', lit([1, 2]), lit(3), lit(1))), /values has shape \[2\], but the selectors require \[\]/);
  assert.throws(() => ev(call('scatter', lit(1), lit([2, 2]), lit(1))), /one selector per result axis \(2\), got 1/);
});

// Deterministic draws in [-1, 1) for the identity checks.
function lcg(seed: number) {
  let s = seed >>> 0;
  return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 2 ** 31 - 1; };
}

test('scatter is the transpose of get (spec §07), with repeated indices', () => {
  const rand = lcg(7);
  const sel = [3, 1, 3];
  const w = [0, 1, 2].map(() => [0, 1, 2, 3].map(rand));
  const v = sel.map(() => [0, 1, 2, 3].map(rand));
  const lit = (m: number[][]) => 'rowstack([' + m.map((r) => '[' + r.join(', ') + ']').join(', ') + '])';
  const src = `w = ${lit(w)}\nv = ${lit(v)}\n`
    + 'lhs = sum(scatter(v, [3, 4], [3, 1, 3], all) .* w)\n';
  // sum(v .* get(w, [3, 1, 3], all)) computed directly.
  let rhs = 0;
  sel.forEach((row, a) => w[row - 1].forEach((wb, b) => { rhs += v[a][b] * wb; }));
  assert.ok(Math.abs(fixed(src, 'lhs') - rhs) < 1e-12, `${fixed(src, 'lhs')} vs ${rhs}`);
});

test('scatter evaluates per atom with a sampled values argument', () => {
  const ref = (name: string) => ({ kind: 'ref', ns: 'self', name });
  const lit = (value: any) => ({ kind: 'lit', value });
  const ir = { kind: 'call', op: 'scatter', args: [ref('t'), lit(3), lit([2, 2])] };
  const t = { shape: [3, 2], data: Float64Array.of(1, 2, 3, 4, 5, 6) };
  const out = sampler.evaluateExprN(ir, { t }, 3, {});
  const rows = Array.isArray(out) ? out.map((r: any) => Array.from(V.asValue(r).data))
    : [0, 1, 2].map((i) => Array.from(V._sliceRow(out, i).data));
  assert.deepEqual(rows, [[0, 3, 0], [0, 7, 0], [0, 11, 0]]);
});

test('a model using scatter builds its DAG', () => {
  const r = processSource('theta = elementof(reals)\ny = scatter(theta, 3, 2)\n');
  assert.deepEqual(r.diagnostics.filter((d: any) => d.severity === 'error'), []);
  const dag = computeFullDAG(orchestrator.buildDerivations(r.bindings).bindings);
  assert.ok(dag.nodes.some((n: any) => n.id === 'y'));
  assert.ok(dag.edges.some((e: any) => e.source === 'theta' && e.target === 'y'));
});

function target(dimension: number, body: string) {
  return { dimension, input: 'q', outputs: { value: 'value', gradient: 'grad', point: 'point' },
    source: `q=elementof(cartpow(reals,${dimension}))\ninputs=q\n${body}` };
}

// A gradient through get is a scatter: d/dq sum(c .* q[[2,1,2]]) = scatter(c, 3, [2,1,2]).
inBothModes('scatter in a gradient expression with repeated indices', 'evaluate.numericPrograms', () => {
  const query = compileInferenceTarget(target(3, `
c=[0.5,-1.5,2.0]
outputs=(value=sum(c .* q[[2,1,2]]),grad=scatter(c,3,[2,1,2]),point=q)`));
  for (const q of [Float64Array.of(.3, -1.7, 2.1), Float64Array.of(-.5, .4, -.9)]) {
    const { value, grad } = query.valueGrad(q);
    assert.ok(Math.abs(value - (-1.5 * q[0] + 2.5 * q[1])) < 1e-14);
    assert.deepEqual(Array.from(grad), [-1.5, 2.5, 0]);
    // Central differences of the score agree with the scattered gradient.
    for (let i = 0; i < 3; i++) {
      const up = Float64Array.from(q), down = Float64Array.from(q);
      up[i] += 1e-6; down[i] -= 1e-6;
      assert.ok(Math.abs((query.score(up) - query.score(down)) / 2e-6 - grad[i]) < 1e-8);
    }
  }
});

test('numeric programs compile scatter and scatter0', () => {
  const engine = require('../index.ts');
  const { tryCompileNumeric } = require('../numeric-program.ts');
  const compiled = (dimension: number, body: string) => {
    const graph = engine.orchestrator.buildDerivations(engine.processSource(target(dimension, body).source).bindings);
    const run = tryCompileNumeric(graph, 'q', dimension, graph.bindings.get('outputs').ir);
    assert.ok(run, body);
    return run;
  };
  const q = Float64Array.of(1.5, -2, 4);
  assert.deepEqual(Array.from(compiled(3, 'outputs=scatter(q,4,[2,4,2])')(q).data), [0, 5.5, 0, -2]);
  assert.deepEqual(Array.from(compiled(3, 'outputs=scatter0(q,4,[1,3,1])')(q).data), [0, 5.5, 0, -2]);
  assert.deepEqual(Array.from(compiled(3, 'outputs=scatter(q[2],5,3)')(q).data), [0, 0, -2, 0, 0]);
  // Row 2 receives both rows of values: [1.5 + 4, -2 + 1.5].
  assert.equal(compiled(3, 'outputs=sum(scatter(rowstack([[q[1],q[2]],[q[3],q[1]]]),[2,2],[2,2],all) .* rowstack([[1.0,1.0],[10.0,100.0]]))')(q),
    10 * 5.5 + 100 * -0.5);
  assert.deepEqual(Array.from(compiled(3, 'outputs=scatter(q,[1,3],only,all)[1,:]')(q).data), [1.5, -2, 4]);
});
