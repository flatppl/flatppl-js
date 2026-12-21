'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const GQ = require('../generated-quantities.ts');

function recMeasure(fields: Record<string, number[]>, logWeights?: any) {
  const out: any = { fields: {} as Record<string, any>, logWeights: logWeights || null };
  for (const k in fields) out.fields[k] = { samples: Float64Array.from(fields[k]) };
  return out;
}
// Lowered IR for `mu1 - mu2` referencing record fields by self-name.
// The engine uses lowered op names: '-' → 'sub' (see lower.ts line 154).
const subIR = { kind: 'call', op: 'sub', args: [
  { kind: 'ref', ns: 'self', name: 'mu1' },
  { kind: 'ref', ns: 'self', name: 'mu2' },
] };

test('deriveColumn uses the atom count when the first record field is a vector', () => {
  const m = recMeasure({ coefficients: [1, 2, 3, 4, 5, 6], mu1: [3, 5, 7], mu2: [1, 2, 3] });
  m.fields.coefficients.dims = [2];
  const col = GQ.deriveColumn(subIR, m, {});
  assert.deepEqual(Array.from(col), [2, 3, 4]);
});

test('scalar generated quantities reduce the vector of each posterior draw', () => {
  const m = recMeasure({ coefficients: [1, 3, 5, 6, 8, 10], mu1: [3, 5, 7], mu2: [1, 2, 3] });
  m.fields.coefficients.dims = [2];
  const sumIR = { kind: 'call', op: 'sum', args: [{ kind: 'ref', ns: 'self', name: 'coefficients' }] };
  const out = GQ.appendGeneratedQuantities(m, [{ name: 'diff', ir: subIR }, { name: 'total', ir: sumIR }], {});
  assert.deepEqual(Array.from(out.fields.total.samples), [4, 11, 18]);
  assert.deepEqual(Array.from(out.fields.diff.samples), [2, 3, 4]);
});

test('appendGeneratedQuantities adds a field sharing logWeights', () => {
  const lw = Float64Array.from([-0.1, -0.2, -0.3]);
  const m = recMeasure({ mu1: [3, 5, 7], mu2: [1, 2, 3] }, lw);
  const out = GQ.appendGeneratedQuantities(m, [{ name: 'diff', ir: subIR }], {});
  assert.ok(out.fields.diff, 'diff field appended');
  assert.deepEqual(Array.from(out.fields.diff.samples), [2, 3, 4]);
  assert.equal(out.fields.diff.logWeights, lw, 'derived field shares the measure logWeights');
});

test('posterior projections follow renamed kernel inputs, fixed data and derived bindings', async () => {
  const { ctxFor } = require('./_ctx-factory.ts');
  const { measureFromAtoms } = require('../materialiser-shared.ts');
  const { ctx, proc } = ctxFor(`
flatppl_compat = "0.1"
x = elementof(reals)
other = elementof(reals)
offset = [0.0, 3.0]
twice = 2 * x
curve = twice .+ offset
total = -logdensityof(Poisson.(curve .^ 2), [0, 0])
other_curve = other .* offset
new_draw = [x, draw(Normal(x, 1))]
observation ~ Normal.(curve, 1)
K = kernelof(observation, weight = x)
L = likelihoodof(K, [1.0, 2.0])
P = bayesupdate(L, joint(weight = Normal(0.0, 1.0)))
`, 200);
  const weights = Float64Array.of(-2, 0, -1);
  const posterior = measureFromAtoms([{ weight: -2 }, { weight: 1 }, { weight: 3 }], { logWeights: weights });
  const projections = GQ.posteriorVectors(ctx, posterior, ctx.derivations.P, proc.bindings.keys());
  assert.deepEqual([...projections.keys()], ['curve']);
  const value = await projections.get('curve')();
  assert.deepEqual(value.dims, [2]);
  assert.deepEqual(Array.from(value.samples), [-4, -1, 2, 5, 6, 9]);
  assert.equal(value.logWeights, weights);
  const columns = GQ.posteriorVectors(ctx, posterior, ctx.derivations.P, proc.bindings.keys(), true);
  assert.deepEqual([...columns.keys()], ['twice', 'curve', 'total']);
  const total = await columns.get('total')();
  assert.deepEqual(Array.from(total.samples), [17, 29, 117]);
  assert.equal(total.logWeights, weights);
  const mle = measureFromAtoms([{ weight: 1 }]);
  const signature = require('../signatures.ts').signatureOf('L', ctx.bindings);
  const atFit = GQ.posteriorVectors(ctx, mle, signature, proc.bindings.keys(), true);
  assert.deepEqual([...atFit.keys()], ['twice', 'curve', 'total']);
  assert.deepEqual(Array.from((await atFit.get('curve')()).samples), [2, 5]);
});

test('scratch predicates preserve paired rows and their weights without admitting new draws', async () => {
  const { ctxFor } = require('./_ctx-factory.ts');
  const { ctx, proc } = ctxFor(`
flatppl_compat = "0.1"
x ~ Normal(0.0, 1.0)
y ~ Normal(0.0, 1.0)
p = [x, 2 * x, y]
high = p[2] > 0.8
flags = p .> 0.8
larger = x > y
new_draw = x > draw(Normal(y, 1.0))
`, 3);
  const weights = Float64Array.of(0, Math.log(2), 0);
  const draws = recMeasure({ x: [1, 0, 3], y: [-1, 2, 3] }, weights);
  const cut = { kind: 'likelihood', inputs: [{ paramName: 'x' }, { paramName: 'y' }] };
  const numeric = GQ.posteriorVectors(ctx, draws, cut, proc.bindings.keys(), true);
  assert.deepEqual([...numeric.keys()], ['p']);
  const columns = GQ.posteriorVectors(ctx, draws, cut, proc.bindings.keys(), true, { includeBoolean: true });
  assert.equal(columns.has('new_draw'), false);
  const high = await columns.get('high')();
  assert.equal(high.logWeights, weights);
  assert.deepEqual([...high.samples], [1, 0, 1]);
  assert.deepEqual([...(await columns.get('larger')()).samples], [1, 0, 0]);
  assert.deepEqual([...(await columns.get('flags')()).samples], [1, 1, 0, 0, 0, 1, 1, 1, 1]);
});

test('posterior expressions keep each restored array together when indexing a draw', async () => {
  const { ctxFor } = require('./_ctx-factory.ts');
  const { ctx, proc } = ctxFor(`
x ~ iid(Normal(0, 1), 2)
y ~ Normal(sum(x), 1)
P = bayesupdate(likelihoodof(kernelof(y, x), 0.0), lawof((x = x)))
difference = x[2] - x[1]
`, 3);
  const atoms = recMeasure({ x: [1, 4, 9, 3, 5, 6] });
  atoms.fields.x.dims = [2];
  const columns = GQ.posteriorVectors(ctx, atoms, ctx.derivations.P, proc.bindings.keys(), true);
  assert.deepEqual(Array.from((await columns.get('difference')()).samples), [3, -6, 1]);
});

test('posterior summaries can reuse a broadcast helper across joined vectors', async () => {
  const { ctxFor } = require('./_ctx-factory.ts');
  const { measureFromAtoms } = require('../materialiser-shared.ts');
  const { ctx, proc } = ctxFor(`
flatppl_compat = "0.1"
x ~ Normal(0, 1)
y ~ Normal(x, 1)
P = bayesupdate(likelihoodof(kernelof(y, x), 0.0), lawof((x = x)))
square(t) = t * t
xs = joinblocks([[x, 1.0], [2.0, x]])
total = sum(square.(xs) .+ square.(xs .+ 1))
`, 2);
  const atoms = measureFromAtoms([{ x: 0 }, { x: 2 }]);
  const columns = GQ.posteriorVectors(ctx, atoms, ctx.derivations.P, proc.bindings.keys(), true);
  assert.deepEqual(Array.from((await columns.get('total')()).samples), [20, 44]);
});

test('a posterior kchain shares its simulated indicators with the derived count', async () => {
  const { ctxFor } = require('./_ctx-factory.ts');
  const { measureFromAtoms } = require('../materialiser-shared.ts');
  const { ctx, proc } = ctxFor(`
p ~ Uniform(unitinterval)
x ~ Normal(0, 1)
y ~ Binomial(5, p)
P = bayesupdate(likelihoodof(kernelof(y, p, x), 3), lawof((p = p, x = x)))
unrelated ~ Binomial(7, p)
z ~ iid(Binomial(1, p), 4)
total = sum(z)
K = kernelof((z = z, total = total), p, x)
population = kchain(P, K)
`, 10);
  const fit = measureFromAtoms([{ p: 0, x: 1 }, { p: 0.5, x: 2 }, { p: 1, x: 3 }]);
  const columns = GQ.posteriorVectors(ctx, fit, ctx.derivations.P, proc.bindings.keys(), true);
  assert.deepEqual([...columns.keys()], ['z', 'total']);
  const z = await columns.get('z')();
  const total = await columns.get('total')();
  assert.deepEqual(z.dims, [4]);
  assert.deepEqual(Array.from(total.samples), [0, z.samples.slice(4, 8).reduce((a: number, b: number) => a + b), 4]);
});
