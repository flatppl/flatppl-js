'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const C = require('../sampler-eval-compile.ts');

const ref = (name: any) => ({ kind: 'ref', ns: 'self', name });
const lit = (v: any) => ({ kind: 'lit', value: v });
const call = (op: any, ...args: any[]) => ({ kind: 'call', op, args });

test('_hasPerAtomRef: true when a per-atom name appears', () => {
  const ir = call('add', ref('x'), call('mul', ref('pars'), lit(2)));
  assert.equal(C._hasPerAtomRef(ir, new Set(['x'])), true);
  assert.equal(C._hasPerAtomRef(ir, new Set(['nope'])), false);
});

test('_hasPerAtomRef: nested under a non-compile op still detected', () => {
  const ir = call('get_field', ref('x'), lit('a'));
  assert.equal(C._hasPerAtomRef(ir, new Set(['x'])), true);
});

test('_COMPILE_ARITY: has the scalar op set, excludes structural ops', () => {
  assert.equal(C._COMPILE_ARITY.add, 2);
  assert.equal(C._COMPILE_ARITY.exp, 1);
  assert.equal(C._COMPILE_ARITY.ifelse, 3);
  assert.equal(C._COMPILE_ARITY.tuple, undefined);
  assert.equal(C._COMPILE_ARITY.get_field, undefined);
  assert.equal(C._COMPILE_ARITY.aggregate, undefined);
});

const batched = require('../sampler-eval-batched.ts');
const sampler = require('../sampler.ts');

// --- compiler core: a Normal-like inverse expression ---

test('compilePlan + runPlan: bit-exact to hand arithmetic over a batch', () => {
  // u = ((cbrt(z*2 / exp(x - b)) - x)/a - 1)/2, with a,b folded scalars.
  // Build it from refs x,z (per-atom) and folded a=0.1,b=0.3.
  const irB = lit(0.3), irA = lit(0.1);
  const ir = call('divide',
    call('sub',
      call('divide',
        call('sub',
          call('pow', call('divide', call('mul', ref('z'), lit(2)),
                            call('exp', call('sub', ref('x'), irB))),
               lit(1 / 3)),
          ref('x')),
        irA),
      lit(1)),
    lit(2));
  const perAtom = new Set(['x', 'z']);
  const plan = C.compilePlan(ir, perAtom);
  assert.ok(plan, 'expression must be compilable');
  const N = 1000;
  const x = new Float64Array(N), z = new Float64Array(N);
  for (let i = 0; i < N; i++) { x[i] = 0.5 + i * 1e-3; z[i] = 1 + i * 2e-3; }
  const refArrays = { x, z };
  const out = C.runPlan(plan, refArrays, {}, null, N);
  assert.equal(out.length, N);
  for (let i = 0; i < N; i++) {
    const inner = (z[i] * 2) / Math.exp(x[i] - 0.3);
    const expected = ((Math.pow(inner, 1 / 3) - x[i]) / 0.1 - 1) / 2;
    assert.equal(out[i], expected, `atom ${i}: ${out[i]} vs ${expected}`);
  }
});

test('compilePlan: returns null for a non-compilable op (get_field with per-atom ref)', () => {
  const ir = call('get_field', ref('x'), lit('a'));   // structural over per-atom x
  assert.equal(C.compilePlan(ir, new Set(['x'])), null);
});

test('compilePlan: returns null for unknown op over per-atom data', () => {
  const ir = call('mystery_op', ref('x'));
  assert.equal(C.compilePlan(ir, new Set(['x'])), null);
});

// The engine's own path: sampler-eval-batched initialises the compiler, and
// the loop runs on its SCALAR_OPS. The timing gates live in test/perf
// (npm run test:perf); this keeps the bits.
test('MC inverse: compiled evaluateExprN equals both interpreter loops bit for bit', () => {
  const { mcInverseWorkload } = require('./_mc-inverse-workload.ts');
  const { ir, refArrays, count, baseEnv } = mcInverseWorkload();
  batched._setCompileEvalN(false);
  batched._setScalarKernels(false);
  const loop = sampler.evaluateExprN(ir, refArrays, count, baseEnv, undefined);
  batched._setScalarKernels(true);
  const kernels = sampler.evaluateExprN(ir, refArrays, count, baseEnv, undefined);
  batched._setCompileEvalN(true);
  const compiled = sampler.evaluateExprN(ir, refArrays, count, baseEnv, undefined);
  for (let i = 0; i < count; i++) {
    assert.ok(Object.is(compiled[i], loop[i]) && Object.is(kernels[i], loop[i]), `atom ${i}`);
  }
});

// --- differential: evaluateExprN with compiler ON must bit-match OFF ---

function evalBoth(ir: any, refArrays: any, N: any) {
  batched._setCompileEvalN(false);
  const off = sampler.evaluateExprN(ir, refArrays, N, {}, undefined);
  batched._setCompileEvalN(true);
  const on = sampler.evaluateExprN(ir, refArrays, N, {}, undefined);
  return { off, on };
}

test('scalar dot calls preserve the batch shape and the order of callable inputs', () => {
  const [a, b] = ['a', 'b'].map(name => ({ kind: 'ref', ns: '%local', name }));
  const subtract = (left: any, right: any) => call('broadcast', {
    kind: 'call', op: 'functionof', params: ['a', 'b'], body: call('sub', left, right),
  }, ref('x'), ref('y'));
  const x = Float64Array.of(3, -1), y = Float64Array.of(1, 2);
  for (const [ir, sign] of [[subtract(a, b), 1], [subtract(b, a), -1]] as const) {
    const { on, off } = evalBoth(ir, { x, y }, 2);
    assert.deepEqual(on, off);
    assert.deepEqual(on, { shape: [2], data: Float64Array.of(2 * sign, -3 * sign) });
  }
});

test('a nested dot call reads comparison results as numeric cells', () => {
  const engine = require('../index.ts');
  const { bindings } = engine.processSource('x ~ Normal(0, 1)\ny = iszero.(x .< 0)');
  const ir = engine.orchestrator.buildDerivations(bindings).bindings.get('y').ir;
  const { on, off } = evalBoth(ir, { x: Float64Array.of(-1, 0, 1) }, 3);
  assert.deepEqual(on, off);
  assert.deepEqual(on.data, Float64Array.of(0, 1, 1));
});

test('evaluateExprN: compiled === interpreted, bit-for-bit (real expr)', () => {
  const N = 4096;
  const x = new Float64Array(N), z = new Float64Array(N);
  for (let i = 0; i < N; i++) { x[i] = Math.sin(i) * 2; z[i] = 1 + (i % 50) * 0.1; }
  const ir = call('add',
    call('mul', call('exp', call('sub', ref('x'), lit(0.3))), ref('z')),
    call('log', call('add', call('abs', ref('z')), lit(1))));
  const { off, on } = evalBoth(ir, { x, z }, N);
  for (let i = 0; i < N; i++) assert.equal(on[i], off[i], `atom ${i}`);
  batched._setCompileEvalN(true);
});

test('evaluateExprN: ineligible IR (get_field) falls back, still correct', () => {
  // record with a per-atom field forces the compiler to bail; result
  // must equal the interpreter (which handles get_field per-atom).
  const N = 16;
  const x = new Float64Array(N); for (let i = 0; i < N; i++) x[i] = i;
  const ir = call('add', call('get_field', ref('rec'), lit('v')), lit(1));
  // rec is per-atom records — interpreter path; just assert ON===OFF.
  const recs = { rec: Array.from({ length: N }, (_, i) => ({ v: i })) };
  // Pass records via refArrays as a plain array (back-compat path);
  // compiler bails (get_field), interpreter computes v+1.
  batched._setCompileEvalN(false);
  let off; try { off = sampler.evaluateExprN(ir, recs, N, {}, undefined); } catch (e: any) { off = 'ERR:' + e.message; }
  batched._setCompileEvalN(true);
  let on; try { on = sampler.evaluateExprN(ir, recs, N, {}, undefined); } catch (e: any) { on = 'ERR:' + e.message; }
  if (typeof off === 'string') assert.equal(on, off);
  else for (let i = 0; i < N; i++) assert.equal(on[i], off[i]);
  batched._setCompileEvalN(true);
});

const fc = require('fast-check');
// fc.xorshift128plus does not exist in fast-check 4.x; the RNG lives in
// the peer package pure-rand. Require it via its sub-path export so we
// can pass a seeded RandomGenerator to new fc.Random(rng).
const { xorshift128plus: _prandXor } = require('pure-rand/generator/xorshift128plus');

// Build a random IR over the ops the compiler emits. Leaves are a
// per-atom ref ('x'/'y') or a numeric literal. Depth-bounded.
function randIR(rng: any, depth: any): any {
  const UN = ['neg', 'abs', 'exp', 'log', 'sqrt', 'sin', 'cos', 'tanh', 'log1p', 'expm1'];
  const BIN = ['add', 'sub', 'mul', 'div', 'pow', 'min', 'max', 'atan2'];
  if (depth <= 0 || rng.nextInt(0, 2) === 0) {
    // Only per-atom leaves so every generated IR is eligible (has a
    // per-atom ref) — atom-independent IRs are a separate correctness
    // concern the earlier unit tests already cover.
    return rng.nextInt(0, 1) === 0 ? ref('x') : ref('y');
  }
  if (rng.nextInt(0, 1) === 0) {
    return call(UN[rng.nextInt(0, UN.length - 1)], randIR(rng, depth - 1));
  }
  return call(BIN[rng.nextInt(0, BIN.length - 1)], randIR(rng, depth - 1), randIR(rng, depth - 1));
}

test('fuzz: compiled === interpreted bit-for-bit over random eligible IRs', () => {
  fc.assert(fc.property(fc.integer({ min: 1, max: 2 ** 31 - 1 }), (seed: any) => {
    const rng = new fc.Random(_prandXor(seed, 0));
    const ir = call('add', randIR(rng, 4), lit(0));   // ensure a call root
    const N = 257;
    const x = new Float64Array(N), y = new Float64Array(N);
    for (let i = 0; i < N; i++) { x[i] = (i - 128) * 0.05; y[i] = 0.2 + (i % 13) * 0.07; }
    batched._setCompileEvalN(false);
    const off = sampler.evaluateExprN(ir, { x, y }, N, {}, undefined);
    batched._setCompileEvalN(true);
    const on = sampler.evaluateExprN(ir, { x, y }, N, {}, undefined);
    // Both must be Float64Array(N) and bit-identical (NaN===NaN handled
    // via Object.is so a NaN-producing op like sqrt(neg) still matches).
    if (!(off && off.length === N && on && on.length === N)) return false;
    for (let i = 0; i < N; i++) if (!Object.is(on[i], off[i])) return false;
    return true;
  }), { numRuns: 300 });
  batched._setCompileEvalN(true);
});

test('toggle: _setCompileEvalN(false) forces the interpreter path', () => {
  const N = 64; const x = new Float64Array(N); for (let i = 0; i < N; i++) x[i] = i * 0.01;
  const ir = call('exp', ref('x'));
  batched._setCompileEvalN(false);
  const off = sampler.evaluateExprN(ir, { x }, N, {}, undefined);
  batched._setCompileEvalN(true);
  const on = sampler.evaluateExprN(ir, { x }, N, {}, undefined);
  for (let i = 0; i < N; i++) assert.equal(on[i], off[i]);
  batched._setCompileEvalN(true);
});
