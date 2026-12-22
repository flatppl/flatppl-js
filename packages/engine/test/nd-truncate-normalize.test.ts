'use strict';

// parseTruncationBox (mat-density.ts) — set IR → per-axis truncation box for
// N-D quadrature (engine G2). Parses interval(...) (1-D) and cartprod(...)
// of intervals (N-D) into { lo, hi, kind } axes; null for any other set
// shape (caller defers to the existing by-name/normalizer path); throws
// above the dimension cap of 3. Consumer wiring is a separate task.

const test = require('node:test');
const assert = require('node:assert');
const matDensity = require('../mat-density.ts');
const { parseTruncationBox } = matDensity;
const { processSource, orchestrator } = require('../index.ts');
const shared = require('../materialiser-shared.ts');
const { ctxFor } = require('./_ctx-factory.ts');

const iv = (lo: any, hi: any) => ({ kind: 'call', op: 'interval', args: [lit(lo), lit(hi)] });
const lit = (v: any) => ({ kind: 'lit', value: v });
const cart = (...xs: any[]) => ({ kind: 'call', op: 'cartprod', args: xs });

test('1-D interval → one finite axis', () => {
  assert.deepEqual(parseTruncationBox(iv(-2, 3)),
    [{ lo: -2, hi: 3, kind: 'finite' }]);
});

test('2-D cartprod of intervals → two finite axes', () => {
  assert.deepEqual(parseTruncationBox(cart(iv(0, 1), iv(-4, 4))),
    [{ lo: 0, hi: 1, kind: 'finite' }, { lo: -4, hi: 4, kind: 'finite' }]);
});

test('semi-infinite interval(0, inf) → semi-lo', () => {
  assert.deepEqual(parseTruncationBox(iv(0, Infinity)),
    [{ lo: 0, hi: Infinity, kind: 'semi-lo' }]);
});

test('unrecognized set shape → null', () => {
  assert.equal(parseTruncationBox({ kind: 'call', op: 'stdsimplex', args: [lit(3)] }), null);
  assert.equal(parseTruncationBox(cart(iv(0, 1), { kind: 'ref', name: 'S' })), null);
});

test('over-cap dimension throws', () => {
  assert.throws(() => parseTruncationBox(cart(iv(0, 1), iv(0, 1), iv(0, 1), iv(0, 1))),
    /dimension 4 exceeds .*cap.*3/i);
});

// Record-form (keyword) cartprod containment. §03 makes `cartprod(a = S1, b
// = S2, ...)` a normative alternative spelling, and the HS3 converter emits
// exactly it (Lebesgue(support = cartprod(x = ..., y = ...))). It is a
// FIELD_FORM (lower.ts) — it lowers to `fields: [{name, value}, ...]` with
// NO `args` key present at all (confirmed against the real surface parser
// AND the FlatPIR S-expr reader, which deletes an empty `args`). So the
// previously-claimed failure mode ("parseTruncationBox reads only
// setIR.args, returns [] for the record form") does not reproduce against
// any genuinely-produced IR — Array.isArray(undefined) is false, so the old
// code already fell through to `return null` for real record-form input.
// It is refused explicitly below instead, rather than left as a silent
// defer to a generic, unrelated-sounding downstream classification error.
test('a one-component positional cartprod still reads as ONE axis', () => {
  // parseTruncationBox reads the region's geometry and is unaffected by the
  // variate-kind fix: the box over `cartprod(interval(0,2))` has one axis,
  // exactly as `interval(0,2)` does. What changed is the VARIATE the region
  // describes (a length-1 vector, not a scalar), which the truncate typing
  // rule below polices — the axis list, and so every Z it drives, is the same.
  assert.deepEqual(parseTruncationBox(cart(iv(0, 2))),
    [{ lo: 0, hi: 2, kind: 'finite' }]);
  assert.deepEqual(parseTruncationBox(cart(iv(0, 2))), parseTruncationBox(iv(0, 2)));
});

test('truncate refuses a region whose variate kind differs from the measure', () => {
  // Spec §06: truncate is ν(A) = M(A ∩ S). A scalar-variate measure against a
  // region of length-1 VECTORS (§03 cartprod + §07 cat) intersects nowhere, so
  // ν is the zero measure and normalize is undefined. Refuse with a LOCATED
  // diagnostic rather than typing silently as measure<real> and then dying in
  // the materialiser with an unlocated "no derivation for '<binding>'".
  const errs = (src: string) => processSource(src).diagnostics
    .filter((d: any) => d.severity === 'error');

  const bad = errs('m = normalize(truncate(Normal(0.0, 1.0), cartprod(interval(0.0, 2.0))))');
  assert.equal(bad.length, 1, 'exactly one diagnostic, not one per inference pass: '
    + bad.map((d: any) => d.message).join(' | '));
  assert.match(bad[0].message, /truncate\(M, S\).*set of array values.*scalar variate/);
  assert.ok(bad[0].loc && bad[0].loc.start && typeof bad[0].loc.start.line === 'number',
    'the diagnostic must carry a source location, got ' + JSON.stringify(bad[0].loc));

  // The record form on a scalar measure is the same mismatch.
  assert.match(
    errs('m = truncate(Normal(0.0, 1.0), cartprod(a = interval(0.0, 2.0)))')[0].message,
    /set of record values.*scalar variate/);

  // The bare interval — the only spelling with a scalar variate — stays clean,
  // as does a matched vector region over a vector-variate measure.
  assert.deepEqual(errs('m = normalize(truncate(Normal(0.0, 1.0), interval(0.0, 2.0)))'), []);
  assert.deepEqual(errs('L = Lebesgue(support = cartprod(interval(0.0, 3.0)))\n'
    + 'm = truncate(L, cartprod(interval(0.0, 2.0)))\n'), []);
});

test('record-form (keyword) cartprod refuses loudly, not silently', () => {
  const namedCart = { kind: 'call', op: 'cartprod',
    fields: [{ name: 'x', value: iv(-5, 5) }, { name: 'y', value: iv(-5, 5) }] };
  assert.throws(() => parseTruncationBox(namedCart),
    /engine gap.*record-form.*cartprod/i);
});

// Adversarial containment: even if some IR producer ever presented a
// cartprod with a truthy-but-empty `args` (the literal shape the original
// defect report assumed for the record form), parseTruncationBox must never
// hand a 0-dimensional box to the caller — that is the failure mode that
// silently integrated over a 0-D box (adaptiveCubature(integ, 0), −logZ =
// −0.693 instead of the correct −5.298 for a constant weight of 2 over
// [-5,5]²; oracle re-derived independently via scipy.integrate.dblquad).
test('an empty positional args array never yields a truthy empty axis list', () => {
  const emptyArgsCart = { kind: 'call', op: 'cartprod', args: [] };
  assert.equal(parseTruncationBox(emptyArgsCart), null);
});

// makeIntegrandND — weight IR + change-of-variables (Task 3). The weight
// body IR here is hand-built to the shape `samplerLib.evaluateExpr` (sampler.ts)
// actually consumes: `{kind:'lit',value}`, `{kind:'ref',name}` (resolveRef
// only reads `ir.name`, ns-agnostic), and `{kind:'call',op,args}` dispatched
// through ARITH_OPS. Confirmed against a REAL lowering — processSource('w =
// x -> 1.0/(1.0+x*x)') then orchestrator.buildDerivations(...).bindings.get
// ('w').ir — which lowers the surface `/` to op **'divide'** (true division),
// NOT 'div' (spec §07: `div` is integer floor division, `Math.floor(a/b)` in
// sampler.ts's ARITH_OPS — using it here would silently compute
// floor(1/(1+x²)) ≡ 0 a.e. and the π/2 test below would not integrate to
// the intended function at all).
const { makeIntegrandND } = matDensity;
const { adaptiveCubature } = require('../quadrature.ts');

// weight body IR for  1  (constant) as a functionof body; evaluateExpr resolves
// a bare literal. Use the sampler evaluator's literal path.
function litBody(v: number) { return { kind: 'lit', value: v }; }

test('makeIntegrandND: finite 2-D box of constant 1 integrates to area', () => {
  const axes = [{ lo: 0, hi: 2, kind: 'finite' }, { lo: -1, hi: 3, kind: 'finite' }];
  const integ = makeIntegrandND(litBody(1), ['v'], axes, {}, {}, true);
  const r = adaptiveCubature(integ, 2);
  assert.ok(Math.abs(r.Z - 8.0) < 1e-8, `Z=${r.Z}`); // area 2×4
});

test('makeIntegrandND: semi-lo change-of-variables integrates 1/(1+x²) over (0,∞) = π/2', () => {
  // weight body: 1/(1+x*x). Build via the sampler expr IR the engine uses.
  const body = { kind: 'call', op: 'divide', args: [
    { kind: 'lit', value: 1 },
    { kind: 'call', op: 'add', args: [{ kind: 'lit', value: 1 },
      { kind: 'call', op: 'mul', args: [{ kind: 'ref', name: 'x' }, { kind: 'ref', name: 'x' }] }] },
  ] };
  const axes = [{ lo: 0, hi: Infinity, kind: 'semi-lo' }];
  const integ = makeIntegrandND(body, ['x'], axes, {}, {});
  const r = adaptiveCubature(integ, 1);
  assert.ok(Math.abs(r.Z - Math.PI / 2) < 1e-6, `Z=${r.Z} vs ${Math.PI / 2}`);
});

test('makeIntegrandND: a ONE-parameter weight over an array variate gets the whole point', () => {
  // §06: a weight receives the variate whole. Over a positional-cartprod
  // support it is an array, so the body indexes the coordinates:
  // ∫₀²∫₀³ v₁v₂ = (2²/2)(3²/2) = 9 (scipy.integrate.dblquad: 9.0).
  const body = { kind: 'call', op: 'mul', args: [
    { kind: 'call', op: 'get', args: [{ kind: 'ref', name: 'v' }, { kind: 'lit', value: 1 }] },
    { kind: 'call', op: 'get', args: [{ kind: 'ref', name: 'v' }, { kind: 'lit', value: 2 }] },
  ] };
  const axes = [{ lo: 0, hi: 2, kind: 'finite' }, { lo: 0, hi: 3, kind: 'finite' }];
  const r = adaptiveCubature(makeIntegrandND(body, ['v'], axes, {}, {}, true), 2);
  assert.ok(Math.abs(r.Z - 9) < 1e-8, `Z=${r.Z} vs 9`);
});

test('supportIsArrayVariate separates the cartprod spellings from a bare interval', () => {
  // `parseTruncationBox` reports ONE axis for both `interval(a,b)` and
  // `cartprod(interval(a,b))`, so the array-variate question is asked
  // separately — §03/§07 make the one-component cartprod a set of length-1
  // vectors while the bare interval stays scalar.
  const { supportIsArrayVariate } = matDensity;
  const iv = (a: number, b: number) => ({ kind: 'call', op: 'interval',
    args: [{ kind: 'lit', value: a }, { kind: 'lit', value: b }] });
  assert.equal(supportIsArrayVariate(iv(0, 2)), false);
  assert.equal(supportIsArrayVariate(
    { kind: 'call', op: 'cartprod', args: [iv(0, 2)] }), true);
  assert.equal(supportIsArrayVariate(
    { kind: 'call', op: 'cartpow', args: [iv(0, 2), { kind: 'lit', value: 1 }] }), true);
  assert.equal(supportIsArrayVariate(null), false);
});

// =====================================================================
// resolveTruncateNormalizers, wired to the N-D path (Task 4) — oracle
// integration tests through the REAL surface→lowering pipeline.
//
// GROUNDING (probed against the actual lowered `D.ir`, not assumed):
//  - Anonymous-binding hoisting splits `normalize(truncate(weighted(...),
//    S), S)` across separate `__anonN` bindings, linked by `self` refs — the
//    top-level `D.ir` is just `normalize(<ref>)`. The real scoring path
//    (matLogdensityof → clm.lowerMeasure) fully inlines these via
//    materialiser-shared's `inlineBoundaryDerivations` before calling
//    `resolveTruncateNormalizers`; the test helper below does the same so it
//    exercises the resolver against the same fully-inlined shape production
//    code sees.
//  - `functionof.params` at the lowered stage is NOT the surface names —
//    it's placeholders (`['_x_', '_y_']`); the surface names live in
//    `paramKwargs` (`['x', 'y']`). `weightedBaseWeightFn`/`makeIntegrandND`
//    are already param-name-agnostic (they thread whatever's in
//    `fn.params` through to `evaluateExpr`'s ns-agnostic ref resolution),
//    so this needed no code change — noted here since the brief assumed
//    `['x','y']` literally.
//  - The spec §03 constant `inf` lowers to `{kind:'const', name:'inf'}`,
//    NOT a numeric `lit` — `interval(0.0, inf)` (O3's semi-infinite bound)
//    would otherwise be silently treated as "not a literal interval" and
//    deferred rather than recognised as a semi-lo axis. Fixed in
//    `numericBoundValue`/`truncateSetBounds` (mat-density.ts) to resolve a
//    `const` bound via the sampler's `resolveConst`, not just a `lit`.
// `op`/`args` names for `weighted`/`Lebesgue`/`cartprod`/`interval` all
// matched the brief's assumption exactly.
function resolvedNegLogZ(src: string) {
  const proc = processSource(src);
  const built = orchestrator.buildDerivations(proc.bindings);
  const ctx = {
    bindings: built.bindings, derivations: built.derivations,
    fixedValues: built.fixedValues || new Map(),
    moduleRegistry: proc.loweredModule && proc.loweredModule.moduleRegistry,
  };
  const D = built.bindings.get('D');
  // Inline the anon-binding refs first (mirrors clm.lowerMeasure's own
  // prep) so resolveTruncateNormalizers's node-shape match on
  // `normalize(truncate(...))` actually sees the truncate inline rather
  // than through a `self` ref the walker doesn't dereference.
  const inlined = shared.inlineBoundaryDerivations(D.ir, new Set(), ctx);
  const ir = JSON.parse(JSON.stringify(inlined));
  matDensity.resolveTruncateNormalizers(ir, {}, ctx);
  // find the rewritten node: op became 'logweighted', args[0].value = -logZ
  let neg: number | null = null;
  const walk = (n: any) => {
    if (!n || typeof n !== 'object') return;
    if (n.kind === 'call' && n.op === 'logweighted' && n.args && n.args[0] && n.args[0].kind === 'lit')
      { neg = n.args[0].value; return; }
    for (const k in n) walk(n[k]);
  };
  walk(ir);
  return neg;
}

test('O2b coupled+kink normalizer refuses an unproved integral', () => {
  // N(x; 1.0 - 0.5·√|y|, 0.5) as an explicit weight; box [0,1]×[-4,4]
  const src = `
D = normalize(truncate(weighted(v ->
    exp(0.0 - 0.5*((v[1] - (1.0 - 0.5*sqrt(abs(v[2]))))/0.5)^2) / (0.5*sqrt(2.0*pi)),
    Lebesgue(cartprod(interval(0.0, 1.0), interval(-4.0, 4.0)))),
    cartprod(interval(0.0, 1.0), interval(-4.0, 4.0))))`;
  // The former numerical estimate matched log Z=1.5844046542638608 here,
  // but the same grids can miss narrow smooth peaks. No exact rule covers it.
  assert.throws(() => resolvedNegLogZ(src), { code: 'ENGINE_LIMITATION' });
});

test('O3 generic unbounded Cauchy weight refuses; the named Cauchy law retains its CDF', async () => {
  const src = `
D = normalize(truncate(weighted(x -> 1.0/(pi*5.0*(1.0 + (x/5.0)^2)),
    Lebesgue(interval(0.0, inf))), interval(0.0, inf)))`;
  assert.throws(() => resolvedNegLogZ(src), { code: 'ENGINE_LIMITATION' });
  // The equivalent named law exposes its exact CDF: symmetric half-line mass.
  const { ctx } = ctxFor('D = normalize(truncate(Cauchy(0.0, 5.0), interval(0.0, inf)))\nlp = logdensityof(D, 5.0)\n', 1);
  const lp = (await ctx.getMeasure('lp')).samples[0];
  assert.ok(Math.abs(lp + Math.log(5 * Math.PI)) < 1e-14);
});

test('record-form (keyword) cartprod truncation region refuses loudly through the real pipeline', async () => {
  // Same model as O1's shape, region re-spelled record-form. Pre-fix (see
  // parseTruncationBox's history), a hand-built `args: []` stub for this
  // spelling reached `resolveTruncateNormalizers` as a truthy empty axis
  // list and silently rewrote this exact model to -logZ = -0.693 (log 2, a
  // 0-D "integral" that just evaluates the weight once) instead of the
  // correct -5.298317... (log 200, scipy-derived independently). Real IR for
  // this spelling never actually carries that `args: []` shape (see the
  // "record-form … refuses loudly" unit test above), so the concrete
  // observable outcome on genuine IR is: the node is refused here rather
  // than silently deferred into a generic downstream classification error.
  // The record-form truncate now has its own derivation, so the box rewrite
  // no longer sees it inline; the mass is refused where it would be estimated.
  const src = `
D = normalize(truncate(weighted(v -> 2.0,
    Lebesgue(cartprod(x = interval(-5.0, 5.0), y = interval(-5.0, 5.0)))),
    cartprod(x = interval(-5.0, 5.0), y = interval(-5.0, 5.0))))
lp = logdensityof(D, record(x = 1.0, y = 2.0))`;
  assert.equal(resolvedNegLogZ(src), null);
  const { ctx } = ctxFor(src, 1);
  await assert.rejects(ctx.getMeasure('lp'), /engine limitation: a truncation to a record set/);
});

test('over-cap 4-D cartprod truncation refuses loudly', () => {
  const src = `
D = normalize(truncate(weighted(v -> 1.0,
    Lebesgue(cartprod(interval(0.0,1.0),interval(0.0,1.0),interval(0.0,1.0),interval(0.0,1.0)))),
    cartprod(interval(0.0,1.0),interval(0.0,1.0),interval(0.0,1.0),interval(0.0,1.0))))`;
  assert.throws(() => resolvedNegLogZ(src), /dimension 4 exceeds .*cap.*3/i);
});

test('Z=0 over the region refuses (everywhere-zero weight)', () => {
  const src = `
D = normalize(truncate(weighted(v -> 0.0,
    Lebesgue(cartprod(interval(0.0,1.0), interval(0.0,1.0)))),
    cartprod(interval(0.0,1.0), interval(0.0,1.0))))`;
  assert.throws(() => resolvedNegLogZ(src), /Z = .*0|normalizer/i);
});

test('unbounded truncation of Exponential (has a closed-form CDF) resolves exactly, no refusal', () => {
  // forward-cdf.ts carries Exponential's CDF (F(x) = 1-e^{-rate·x}), so this —
  // PREVIOUSLY refused by the 1-D scalar-reference fast path, which
  // had no change-of-variables for a non-Normal kernel over an unbounded set —
  // now resolves in closed form instead of throwing. Oracle: for a memoryless
  // Exponential(rate), the survival mass past any lo is exp(-rate·lo) exactly,
  // so log Z = -rate·lo = -1·2 = -2.
  const ir = {
    kind: 'call', op: 'normalize', args: [
      { kind: 'call', op: 'truncate', args: [
        { kind: 'call', op: 'Exponential', args: [], kwargs: { rate: lit(1) } },
        { kind: 'call', op: 'interval', args: [lit(2), { kind: 'const', name: 'inf' }] },
      ] },
    ],
  };
  matDensity.resolveTruncateNormalizers(ir, {}, { bindings: new Map() });
  assert.equal(ir.op, 'logweighted');
  const negLogZ = (ir.args as any[])[0].value;
  assert.ok(Math.abs(negLogZ - 2) <= 1e-12, `-logZ ${negLogZ} == oracle 2 (rate·lo)`);
});

test('unbounded truncation of a scalar measure with NO registered CDF refuses (no silent NaN)', () => {
  // Defense-in-depth for the 1-D scalar-reference fast path: interval(2, inf)
  // resolves to a semi-lo axis (numericBoundValue recognises the `inf` const),
  // and that path has no change-of-variables, so a kernel with no closed-form
  // CDF in forward-cdf.ts must THROW rather than compute dx=inf →
  // logweighted(NaN). GeneralizedNormal is real-line-supported but has no CDF
  // ladder entry (only its density is registered), so it still exercises the
  // guard the Exponential case above no longer needs. Built as a plain IR (no
  // massFrom) so it reaches resolveTruncateNormalizers' truncate branch
  // directly — in a full derivation context such a node is routed to the mass
  // resolver instead, so this exercises the guard in isolation (a future
  // massFrom-absent caller is exactly the risk it covers).
  const ir = {
    kind: 'call', op: 'normalize', args: [
      { kind: 'call', op: 'truncate', args: [
        { kind: 'call', op: 'GeneralizedNormal', args: [],
          kwargs: { mean: lit(0), alpha: lit(1), beta: lit(2) } },
        { kind: 'call', op: 'interval', args: [lit(2), { kind: 'const', name: 'inf' }] },
      ] },
    ],
  };
  assert.throws(() => matDensity.resolveTruncateNormalizers(ir, {}, { bindings: new Map() }),
    /unbounded truncation|has no deterministic quadrature|NaN/i);
});

test('independent restrictions use interval masses across product spellings', async () => {
  const { makeMatCtx } = require('./_materialise-helpers.ts');
  for (const [law, sumRate, rateProduct] of [
    ['iid(Exponential(1.0), n)', 2, 1],
    ['joint(Exponential(1.0), Exponential(2.0))', 3, 2],
    ['Exponential.([1.0, 2.0])', 3, 2],
    ['broadcast(Exponential, rate = rates)', 3, 2],
  ] as const) {
    // At 6 each residual is one unit above its cut. Survival at 5 is exp(-5r).
    const { ctx } = makeMatCtx(`n = 2
rates = [1.0, 2.0]
raw = truncate(${law}, cartpow(interval(5.0, inf), 2))
z = totalmass(raw)
lp = logdensityof(normalize(raw), [6.0, 6.0])`, { sampleCount: 2, rootSeed: 413 });
    const read = async (name: string) => {
      const m = await ctx.getMeasure(name);
      return m.samples?.[0] ?? m.value.data[0];
    };
    assert.ok(Math.abs((await read('z')) / Math.exp(-5 * sumRate) - 1) < 1e-13, law);
    assert.ok(Math.abs(await read('lp') - (Math.log(rateProduct) - sumRate)) < 1e-13, law);
  }
});

test('a box cuts each coordinate of a uniform or volume measure', async () => {
  const { makeMatCtx } = require('./_materialise-helpers.ts');
  for (const [law, cut, mass] of [
    ['Uniform(cartpow(interval(0.0,4.0),2))', 'cartpow(interval(2.0,5.0),2)', 1/4],
    ['Uniform(cartprod(interval(0.0,4.0),interval(0.0,4.0)))',
      'cartprod(interval(0.0,4.0),interval(2.0,3.0))', 1/4],
    ['Lebesgue(cartpow(interval(0.0,4.0),2))', 'cartpow(interval(2.0,4.0),2)', 4],
  ] as const) {
    const { ctx } = makeMatCtx(`raw = truncate(${law}, ${cut})
z = totalmass(raw)
s = densityof(normalize(raw), [2.5, 2.5])`, { sampleCount: 2 });
    for (const [name, expected] of [['z', mass], ['s', 1/4]] as const) {
      const m = await ctx.getMeasure(name);
      assert.ok(Math.abs((m.samples?.[0] ?? m.value.data[0]) - expected) < 1e-13, law);
    }
  }
});
