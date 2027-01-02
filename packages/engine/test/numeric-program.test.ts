'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const { compileInferenceTarget } = require('../gradient-inference.ts');
const { inBothModes } = require('./_perf-helpers.ts');

function target(dimension: number, body: string) {
  return { dimension, input: 'q', outputs: { value: 'value', gradient: 'grad', point: 'point' },
    source: `q=elementof(cartpow(reals,${dimension}))\ninputs=q\n${body}` };
}

function compiledOutput(dimension: number, body: string, expression?: any) {
  const engine = require('../index.ts');
  const { tryCompileNumeric } = require('../numeric-program.ts');
  const parsed = engine.processSource(target(dimension, body).source);
  const graph = engine.orchestrator.buildDerivations(parsed.bindings);
  const run = tryCompileNumeric(graph, 'q', dimension, expression ?? graph.bindings.get('outputs').ir);
  assert.ok(run);
  return run;
}

test('cumulative products preserve signs and zeros in the numeric evaluator', () => {
  const run = compiledOutput(4, 'outputs = cumprod(q)');
  assert.deepEqual([...run(Float64Array.of(-2, -3, 0, 4)).data], [-2, 6, 0, 0]);
});

test('cumulative broadcasts read strided inputs in order and retain shared values', () => {
  const run = compiledOutput(4, `
steps = 2.0 .* q .- 1.0
outputs = (path=cumsum(steps), steps=steps, weight=cumprod(1.0 .- reverse(q)))`);
  const result = run(Float64Array.of(1, -2, 4, 0));
  assert.deepEqual([...result.path.data], [1, -4, 3, 2]);
  assert.deepEqual([...result.steps.data], [1, -5, 7, -1]);
  assert.deepEqual([...result.weight.data], [1, -3, -9, -0]);
});

test('static sizes feed array constructors without flattening nested arrays', () => {
  const run = compiledOutput(2, 'outputs = (matrix=sizeof(rowstack([q,q])), outer=ones(sizeof([q,q])))');
  const result = run(Float64Array.of(3, 5));
  assert.deepEqual([...result.matrix.data], [2, 2]);
  assert.deepEqual([...result.outer.data], [1, 1]);
});

test('numeric broadcasts retain the inner rank of fixed vectors and matrix blocks', () => {
  const run = compiledOutput(2, `
rows = [[[2., 3., 5.]]]
blocks = splitblocks(rowstack([[1., 2., 3., 4.], [5., 6., 7., 8.]]), [2, 2])
scaled = ((s, M) -> s * M[2,1]).(rowstack([q]), blocks)
outputs = (totals = ((s, r) -> s * sum(sum.(r))).(q, rows), cells = scaled[1,:])`);
  const result = run(Float64Array.of(1, 2));
  assert.deepEqual(result.totals.data, Float64Array.of(10, 20));
  assert.deepEqual(result.cells.data, Float64Array.of(5, 14));
});

test('a complex score and pullback keep both components through a broadcast', () => {
  const run = compiledOutput(4, `
z = complex.(q[[1, 2]], q[[3, 4]])
phase = cis.(q[[1, 2]])
w = z .* phase
bar = complex.(0.0, [1.0, 1.0])
outputs = (sum(abs2.(w)), real.(bar .* conj.(w)), imag.(conj.(z)))`);
  const [value, imag, negative] = run(Float64Array.of(0, Math.PI, 3, 4));
  assert.ok(Math.abs(value - (Math.PI ** 2 + 25)) < 1e-12);
  assert.ok(Math.abs(imag.data[0] - 3) < 1e-12 && Math.abs(imag.data[1] + 4) < 1e-12);
  assert.deepEqual([...negative.data], [-3, -4]);
});

test('the two Bessel projections use distinct scalar and broadcast results', () => {
  const run = compiledOutput(2, `
sf = standard_module("special-functions", "0.1")
outputs = (r = real.(sf.bessel_i.(0.5, q)), i = imag.(sf.bessel_i.(0.5, q)),
  slope = imag(sf.bessel_i_grad_v(0.0, q[1])), base = real(sf.bessel_i(0.0, q[1])))`);
  const { r, i, slope, base } = run(Float64Array.of(-1, 1));
  // I_(1/2)(-x) = i I_(1/2)(x) on the principal branch.
  assert.ok(Math.abs(r.data[0]) < 1e-14);
  assert.ok(Math.abs(i.data[0] - Math.sqrt(2 / Math.PI) * Math.sinh(1)) < 1e-12);
  assert.ok(Math.abs(i.data[0] - r.data[1]) < 1e-12);
  assert.ok(Math.abs(slope - Math.PI * base) < 1e-12);
});

test('a complex triangular factor contributes its imaginary part to an LU solve', () => {
  const run = compiledOutput(2, `
m = standard_module("ext-linear-algebra", "0.1")
P = rowstack([[1.0, 0.0], [0.0, 1.0]])
U = complex.(P, P)
factors = record(P = P, L = P, U = U)
solution = m.lu_solve(factors, q)
outputs = (imag.(solution), transpose(m.solve_triangular(P, q, true, false)), trace(diagmat(q)))`);
  const [im, row, trace] = run(Float64Array.of(2, 4));
  assert.deepEqual([...im.data], [-1, -2]);
  assert.equal(row.t, 'T');
  assert.equal(trace, 6);
});

test('compiled scalar cotangents scale the vector pullback', () => {
  const { query } = require('../gradient-inference.ts');
  const { tryCompileNumeric } = require('../numeric-program.ts');
  const graph = query(`
q = elementof(cartpow(reals, 2))
weight = elementof(reals)
inputs = (q, weight)
outputs = (transpose(q) * q, 2 * weight * q)`, {});
  const run = tryCompileNumeric(graph, 'q', 2, graph.bindings.get('outputs').ir, 'weight');
  const [value, grad] = run(Float64Array.of(2, 3), -1.5);
  assert.equal(value, 13);
  assert.deepEqual([...grad.data], [-6, -9]);
});

test('numeric programs keep rectangular factorizations and real matrix views', () => {
  const run = compiledOutput(2, `
m = standard_module("ext-linear-algebra", "0.1")
A = rowstack([q, [0.0, 2.0], [0.0, 0.0]])
sv = m.svd(A)
B = m.pinv(A, -1.0, 0.0)
T = rowstack([q, [1.0, 2.0]])
outputs = (sv.S, B[1, :], diag(transpose(A), 1), m.solve_triangular(T, [4.0, 4.0], true, false))`);
  const [s, row, off, x] = run(Float64Array.of(4, 0));
  assert.deepEqual([...s.data], [4, 2]);
  assert.deepEqual([...row.data], [0.25, 0, 0]);
  assert.deepEqual([...off.data], [0, 0]);
  assert.deepEqual([...x.data], [1, 1.5]);
});

test('numeric spline kernels accept changing points with fixed knots', () => {
  const run = compiledOutput(1, `
s = standard_module("splines", "0.1")
knots = [0.0, 0.0, 1.0, 1.0]
outputs = (s.bspline_basis(q[1], knots, 1), s.interp_linear(q[1], [0.0, 1.0], [2.0, 6.0], "error"))`);
  for (const x of [0.25, 0.75]) {
    const [basis, y] = run(Float64Array.of(x));
    assert.deepEqual([...basis.data], [1 - x, x]);
    assert.equal(y, 2 + 4 * x);
  }
  assert.throws(() => run(Float64Array.of(-1)), /outside/);
});

test('axis extrema keep the first tie and propagate NaN', () => {
  const run = compiledOutput(4, `
A = rowstack([q[[1, 2]], q[[3, 4]]])
outputs = (aggregate(maximum, [.i], A[.i, .j]), aggregate(minimum, [.i], A[.i, .j]))`);
  const [high, low] = run(Float64Array.of(-0, 0, 2, NaN));
  assert.deepEqual([...high.data], [-0, NaN]);
  assert.deepEqual([...low.data], [-0, NaN]);
});

test('colstack puts each vector on the column axis for reductions and slicing', () => {
  const run = compiledOutput(3, `
A = colstack([q, [0.0, 3.0, 5.0]])
outputs = (aggregate(maximum, [.i], A[.i, .j]), transpose(A)[:, 2])`);
  const [peak, row] = run(Float64Array.of(-0, 7, NaN));
  assert.deepEqual([...peak.data], [-0, 7, NaN]);
  assert.deepEqual([...row.data], [7, 3]);
});

test('real projects complex standard results before scalar and broadcast storage', () => {
  const run = compiledOutput(3, `
sf = standard_module("special-functions", "0.1")
ratio = real.(sf.bessel_i_scaled.(1.0, q)) ./ real.(sf.bessel_i_scaled.(0.0, q))
outputs = (ratio = ratio, branch = real(sf.bessel_i_scaled(0.5, q[1])))`);
  const result = run(Float64Array.of(-2, 0, 1000));
  // I1 / I0 remains finite even when both unscaled functions overflow.
  assert.ok(Math.abs(result.ratio.data[0] + 0.697774657964008) < 1e-12);
  assert.equal(result.ratio.data[1], 0);
  assert.ok(Math.abs(result.ratio.data[2] - 0.9994998748748043) < 1e-12);
  assert.ok(Math.abs(result.branch) < 1e-15);
});

test('real in numeric callbacks preserves numeric cells and converts Boolean results', () => {
  const run = compiledOutput(3, `
as_real(x) = real(x > 0.0)
outputs = (direct = real(q[1] > 0.0), cast = real.(q), signs = as_real.(q))`);
  const q = Float64Array.of(-0, 2.5, Infinity);
  const result = run(q);
  assert.equal(result.direct, 0);
  assert.deepEqual(result.cast.data, q);
  assert.deepEqual(result.signs.data, Float64Array.of(0, 1, 1));
});

test('numeric Cartesian products check record fields by name, including nested sets', () => {
  const run = compiledOutput(3, `
point=(scale=q[1], state=(levels=[q[2], q[3]]))
outputs=point in cartprod(state=cartprod(levels=cartpow(unitinterval,2)), scale=posreals)`);
  assert.equal(run(Float64Array.of(3, 0, 1)), true);
  assert.equal(run(Float64Array.of(0, 0, 1)), false);
  assert.equal(run(Float64Array.of(1, 0, 2)), false);
});

test('numeric scalar densities bind parameters by name and check their domains', () => {
  const run = compiledOutput(2, `
outputs = (count=builtin_logdensityof(Binomial, (p=q[1], n=3), 2),
    present=builtin_logdensityof(Bernoulli, (p=q[2]), true))`);
  const result = run(Float64Array.of(0.5, 0.25));
  assert.ok(Math.abs(result.count - Math.log(3 / 8)) < 1e-14);
  assert.equal(result.present, Math.log(0.25));
  assert.throws(() => run(Float64Array.of(1.1, 0.5)), /Binomial.*parameter/);
});

test('numeric Bernoulli and Binomial cells keep the observation guard before parameter checks', () => {
  const run = compiledOutput(3, `
outputs = (single=builtin_logdensityof(Bernoulli, (p=q[1]), q[2]),
           count=builtin_logdensityof(Binomial, (n=integer(q[3]), p=q[1]), q[2]))`);
  assert.deepEqual(run(Float64Array.of(0, 0, 3)), { single: 0, count: 0 });
  assert.deepEqual(run(Float64Array.of(1, 1, 3)), { single: 0, count: -Infinity });
  assert.deepEqual(run(Float64Array.of(-1, Infinity, 0)), { single: -Infinity, count: -Infinity });
  assert.throws(() => run(Float64Array.of(-1, 1, 3)), /Bernoulli.*parameter 'p'/);
  assert.throws(() => run(Float64Array.of(.5, 1, 0)), /Binomial.*parameter 'n'/);
});

test('density broadcasts refresh shared parameters and preserve per-cell support', () => {
  const run = compiledOutput(2, `
score(m,s,x) = builtin_logdensityof(Normal, (sigma=s, mu=m), x)
outputs = (common=score.(q[1], q[2], [0.0, 1.0, inf]), varying=score.(q, 1.0, [0.0, 1.0]))`);
  const normal = (z: number, s: number) => -Math.log(Math.sqrt(2 * Math.PI) * s) - z * z / 2;
  for (const [mu, sigma] of [[1, 2], [0, 1]]) {
    const { common, varying } = run(Float64Array.of(mu, sigma));
    for (const x of [0, 1]) {
      assert.ok(Math.abs(common.data[x] - normal((x - mu) / sigma, sigma)) < 1e-14);
      assert.ok(Math.abs(varying.data[x] - normal(x - [mu, sigma][x], 1)) < 1e-14);
    }
    assert.equal(common.data[2], -Infinity);
  }
  assert.throws(() => run(Float64Array.of(0, -1)), /Normal.*sigma/);
});

test('a shared Normal scale preserves overflowing residuals and infinite observations', () => {
  const run = compiledOutput(3, `
score(m,s,x) = builtin_logdensityof(Normal, (mu=m, sigma=s), x)
outputs = score.([q[1], 0.0], q[2], [q[3], inf])`);
  const wide = run(Float64Array.of(-1e308, 1e308, 1e308));
  assert.equal(wide.data[0], -Math.log(1e308) - Math.log(2 * Math.PI) / 2 - 2);
  assert.deepEqual(run(Float64Array.of(0, -1, -Infinity)).data, Float64Array.of(-Infinity, -Infinity));
  assert.throws(() => run(Float64Array.of(0, -1, 0)), /Normal.*sigma/);
});

inBothModes('Normal sums preserve shared and varying scales in observation order', 'density.sharedParameters', () => {
  const run = compiledOutput(4, `
score(m,s,x) = builtin_logdensityof(Normal, (mu=m, sigma=s), x)
y = [-1e308, 2., 0., 3.]
outputs = (common=sum(score.(q, q[1], y)),
           varying=sum(builtin_logdensityof.(Normal, broadcast(record, mu=0., sigma=q), y)))`);
  const q = Float64Array.of(1e308, 1, Number.MIN_VALUE, 2);
  const normal = (z: number, s: number) => -Math.log(s) - Math.log(2 * Math.PI) / 2 - z * z / 2;
  const { common, varying } = run(q);
  // The first shared-scale difference overflows. The third scale is subnormal.
  assert.equal(common, [-2, 1e-308, 0, 1e-308].reduce((r, z) => r + normal(z, q[0]), 0));
  assert.equal(varying, [-1, 2, 0, 1.5].reduce((r, z, i) => r + normal(z, q[i]), 0));
  q[2] = 0;
  assert.throws(() => run(q), /Normal.*sigma/);
});

inBothModes('Normal prior sums read each input without overflowing the squared norm', 'density.sharedParameters', () => {
  const run = compiledOutput(2, `
outputs = sum(builtin_logdensityof.(Normal, broadcast(record, mu=[0.], sigma=[1.]), q))`);
  assert.equal(run(Float64Array.of(1e154, 1e154)), -1e308);
  assert.equal(run(Float64Array.of(-1, 0)), -Math.log(2 * Math.PI) - 0.5);
});

test('fixed binomial cells preserve impossible counts and endpoint probabilities', () => {
  const run = compiledOutput(1, `
score(n,p,k) = builtin_logdensityof(Binomial, (p=p, n=n), k)
outputs = (sizes=score.([1, 2, 3], q[1], 2), counts=score.(2, q[1], [0, 1, 2]))`);
  for (const p of [0.5, 0, 1, 0.25]) {
    const { sizes, counts } = run(Float64Array.of(p));
    const expected = [[0, p*p, 3*p*p*(1-p)], [(1-p)**2, 2*p*(1-p), p*p]];
    for (const [i, scores] of [sizes, counts].entries()) {
      scores.data.forEach((v: number, j: number) => assert.ok(Math.abs(Math.exp(v) - expected[i][j]) < 1e-15));
    }
  }
  assert.throws(() => run(Float64Array.of(1.1)), /Binomial.*parameter/);
});

test('numeric programs use fixed shape components and vector support checks', () => {
  const run = compiledOutput(2, `
n = [5, 2][2]
outputs = (increasing=q in ordered(n), simplex=q in stdsimplex(n), centered=q in zerosum(n))`);
  assert.deepEqual(run(Float64Array.of(0.25, 0.75)), { increasing: true, simplex: true, centered: false });
  assert.deepEqual(run(Float64Array.of(0, 0)), { increasing: false, simplex: false, centered: true });
  assert.deepEqual(run(Float64Array.of(-1, 2)), { increasing: true, simplex: false, centered: false });
  assert.deepEqual(run(Float64Array.of(0, NaN)), { increasing: false, simplex: false, centered: false });
});

test('numeric scans read table rows and fixed tuple arguments', () => {
  const run = compiledOutput(2, `
step(s, row, p) = row.x * s + row.y * p[1] + p[2]
rows = table(x=q, y=reverse(q))
outputs = scan(step, 0.0, rows, (q[1], q[2]))`);
  assert.deepEqual(run(Float64Array.of(2, 3)).data, Float64Array.of(9, 34));
  assert.deepEqual(run(Float64Array.of(1, 4)).data, Float64Array.of(8, 37));
});

test('numeric programs factor and invert a covariance built from a vector', () => {
  const run = compiledOutput(2, `
cov = self_outer(q) + eye(2)
outputs = (pivot=lower_cholesky(cov)[2,2], first=inv(cov)[1,:])`);
  const { pivot, first } = run(Float64Array.of(1, 2));
  assert.ok(Math.abs(pivot - Math.sqrt(3)) < 1e-14);
  assert.ok(Math.abs(first.data[0] - 5 / 6) < 1e-14);
  assert.ok(Math.abs(first.data[1] + 1 / 3) < 1e-14);
  assert.deepEqual(run(Float64Array.of(0, 0)).first.data, Float64Array.of(1, 0));
});

test('numeric programs solve with a whole Cholesky factor and its transpose', () => {
  const run = compiledOutput(2, `
L = lower_cholesky(rowstack([[q[1], 2.0], [2.0, 5.0]]))
b = rowstack([q, q])[:, 2]
outputs = (forward=linsolve(L, q), backward=linsolve(transpose(L), b),
           lower=inv(L)[2,:], upper=inv(transpose(L))[1,:])`);
  const result = run(Float64Array.of(4, 6));
  assert.deepEqual(result.forward.data, Float64Array.of(2, 2));
  assert.deepEqual(result.backward.data, Float64Array.of(1.5, 3));
  assert.deepEqual(result.lower.data, Float64Array.of(-.25, .5));
  assert.deepEqual(result.upper.data, Float64Array.of(.5, -.25));
  assert.deepEqual([...run(Float64Array.of(4, Infinity)).forward.data], [NaN, Infinity]);
  assert.throws(() => run(Float64Array.of(-1, 6)), /not positive definite/);
});

inBothModes('a projected block of a Cholesky factor need not be triangular', 'evaluate.numericPrograms', () => {
  const query = compileInferenceTarget(target(2, `
A = rowstack([[q[1], 0., 1., 2.], [0., 1., 2., 1.], [1., 2., 6., 4.], [2., 1., 4., 6.]])
block = splitblocks(lower_cholesky(A), [2, 2])[2, 1]
outputs = (value = block[1,2], grad = linsolve(block, q), point = q)`));
  assert.deepEqual(query.valueGrad(Float64Array.of(1, 5)), { value: 2, grad: Float64Array.of(3, -1) });
});

test('nested numeric aggregates bind axis lengths in their own scope', () => {
  const run = compiledOutput(6, `
A=array(q,[2,3],[1,2])
outputs=aggregate(sum,[],aggregate(sum,[.i],A[.j,.i])[.j])`);
  assert.equal(run(Float64Array.of(1, 2, 3, 4, 5, 6)), 21);
});

inBothModes('a selected vector block forms an outer product with a transposed vector', 'evaluate.numericPrograms', () => {
  const query = compileInferenceTarget(target(52, `
blocks = splitblocks(q, 26)
row = transpose([1.0, 2.0])
A = add(blocks[1] * row, blocks[2] * row)
outputs = (value = A[1,2], grad = zeros(52), point = q)`));
  const q = Float64Array.from({ length: 52 }, (_, i) => i + 1);
  assert.deepEqual(query.valueGrad(q), { value: 56, grad: new Float64Array(52) });
});

inBothModes('numeric column sums preserve independent accumulation order and signed zero', 'evaluate.numericPrograms', () => {
  const query = compileInferenceTarget(target(9, `
A=array(q,[3,3],[1,2])
cols=aggregate(sum,[.j],A[.i,.j])
outputs=(value=cols[1],grad=cat(cols,zeros(6)),point=q)`));
  const q = Float64Array.of(1e17, -0, -Infinity, -1e17, -0, 3, 2, -0, Infinity);
  const { value, grad } = query.valueGrad(q);
  assert.equal(value, 2);
  assert.deepEqual(Array.from(grad), [2, 0, NaN, 0, 0, 0, 0, 0, 0]);
});

test('threshold counts preserve ties, comparison direction and unordered grids', () => {
  const q = Float64Array.of(-Infinity, 0, 1.5, 2, Infinity, NaN);
  for (const edges of [[-1, 0, 0, 2], [0, -1, 2, 0]]) {
    const run = compiledOutput(q.length, `
edges = [${edges.join(',')}]
outputs = (
  below = aggregate(sum,[.i],edges[.j] < q[.i]),
  through = aggregate(sum,[.i],q[.i] >= edges[.j]),
  above = aggregate(sum,[.i],q[.i] < edges[.j]),
  from = aggregate(sum,[.i],edges[.j] >= q[.i])
)`);
    const counts = (matches: (x: number, y: number) => boolean) =>
      q.map(x => edges.filter(y => matches(x, y)).length);
    const result = run(q);
    assert.deepEqual(result.below.data, counts((x, y) => y < x));
    assert.deepEqual(result.through.data, counts((x, y) => y <= x));
    assert.deepEqual(result.above.data, counts((x, y) => y > x));
    assert.deepEqual(result.from.data, counts((x, y) => y >= x));
  }
});

test('a fitted threshold grid can change order between evaluations', () => {
  const run = compiledOutput(5, `
points = [-1.0, 0.0, 1.0]
outputs = (
  below = aggregate(sum,[.i],q[.j] < points[.i]),
  above = aggregate(sum,[.i],points[.i] <= q[.j])
)`);
  for (const q of [Float64Array.of(-Infinity, 0, 0, 1, Infinity),
    Float64Array.of(2, 1, 0, -1, -2), Float64Array.of(-2, NaN, 0, 0, 1),
    Float64Array.of(-2, -1, 0, 1, 2)]) {
    const result = run(q);
    assert.deepEqual([...result.below.data], [-1, 0, 1].map(x => q.filter(y => y < x).length));
    assert.deepEqual([...result.above.data], [-1, 0, 1].map(x => q.filter(y => x <= y).length));
  }
});

test('nested broadcasts keep scalar subexpressions, repeated inputs and expanding axes', () => {
  const run = compiledOutput(4, `
v = q .* q
pair(x,y) = x .* 2 .- y
outputs = (
  masked = ifelse.(false, 0.0, v .* 2 .* ifelse.(false, 1.0, q) .^ (2 .- 1.0)),
  repeated = sin.(q) .+ sin.(q),
  expanded = q .+ cos.([q[1]]),
  custom = pair(q, v)
)`);
  const q = Float64Array.of(-2, -1, 0, 3);
  const result = run(q);
  assert.deepEqual(result.masked.data, q.map(x => x * x * 2 * x));
  assert.deepEqual(result.repeated.data, q.map(x => 2 * Math.sin(x)));
  assert.deepEqual(result.expanded.data, q.map(x => x + Math.cos(q[0])));
  assert.deepEqual(result.custom.data, q.map(x => 2 * x - x * x));
});

test('named pointwise chains preserve shared values and sum in index order', () => {
  const run = compiledOutput(4, `
doubled = q .* 2
shifted = doubled .+ 1
scaled = shifted .* 0.5
total = sum(scaled)
outputs = (doubled=doubled, total=total)`);
  for (const q of [Float64Array.of(1e17, 1, -1e17, 3), Float64Array.of(2, 4, 6, 8)]) {
    const { doubled, total } = run(q);
    assert.deepEqual(doubled.data, q.map(x => x * 2));
    assert.equal(total, q.reduce((s, x) => s + (x * 2 + 1) * 0.5, 0));
  }
});

test('fused masks have the same cell type as scalar and stored alternatives', () => {
  const run = compiledOutput(4, `
mask = ifelse.(q .> 0, true, false)
selected = ifelse.(q .> 1, mask, q .< 0)
outputs = (stored=sum(selected), scalar=sum(ifelse.(q .> 1, ifelse.(q .> 0, true, false), false)))`);
  assert.deepEqual(run(Float64Array.of(1, 2, -3, 4)), { stored: 3, scalar: 2 });
});

test('numeric scratch reuse preserves a view retained across later bindings and evaluations', () => {
  const run = compiledOutput(6, `
A=array(q,[2,3],[1,2])
square=A .* A
keep=square[:,2]
shifted=q .+ sum(q)
later=shifted .* shifted
outputs=(keep=keep,total=sum(later))`);
  const first = run(Float64Array.of(1, 2, 3, 4, 5, 6));
  assert.equal(first.total, 3619);
  const second = run(Float64Array.of(0, -1, 3, 2, 4, -2));
  assert.equal(second.total, 322);
  assert.deepEqual(first.keep.data, Float64Array.of(4, 25));
  assert.deepEqual(second.keep.data, Float64Array.of(1, 16));
});

test('numeric Cartesian power membership preserves extended-real and interval boundaries', () => {
  const run = compiledOutput(2, `
n=2
real_pair=cartpow(reals,n)
outputs=(extended=q in real_pair, positive=q in cartpow(posreals,n),
    nonnegative=q in cartpow(nonnegreals,n), unit=q in cartpow(unitinterval,n))`);
  assert.deepEqual(run(Float64Array.of(-Infinity, Infinity)),
    { extended: true, positive: false, nonnegative: false, unit: false });
  assert.deepEqual(run(Float64Array.of(Infinity, 1)),
    { extended: true, positive: true, nonnegative: true, unit: false });
  assert.deepEqual(run(Float64Array.of(-0, 1)),
    { extended: true, positive: false, nonnegative: true, unit: true });
  assert.deepEqual(run(Float64Array.of(0, NaN)),
    { extended: false, positive: false, nonnegative: false, unit: false });
});

test('numeric Cartesian power membership visits each member of fixed shapes and strided views', () => {
  const run = compiledOutput(6, `
shape=[2,3]
A=array(q,shape,[1,2])
window=interval(-1.0,1.0)
outputs=(matrix=A in cartpow(window,shape), column=A[:,2] in cartpow(window,2))`);
  assert.deepEqual(run(Float64Array.of(-1, 0, 0, 0, 1, 0)), { matrix: true, column: true });
  assert.deepEqual(run(Float64Array.of(-1, 0, 2, 0, 1, 0)), { matrix: false, column: true });
  assert.deepEqual(run(Float64Array.of(-1, 0, 0, 0, 2, 0)), { matrix: false, column: false });
});

test('numeric logsumexp and maximum reduce strided vectors and preserve the empty identities', () => {
  const run = compiledOutput(6, `
matrix = array(q, [3, 2], [1, 2])
v = matrix[:, 2]
empty = fill(q[1], 0)
outputs = (total=logsumexp(v), peak=maximum(v),
    empty_total=logsumexp(empty), empty_peak=maximum(empty))`);
  const result = run(Float64Array.of(7, 1000, 8, 1000, 9, -Infinity));
  assert.deepEqual(result, {
    total: 1000 + Math.log(2), peak: 1000, empty_total: -Infinity, empty_peak: -Infinity,
  });
  for (const limit of [-Infinity, Infinity]) {
    const result = run(Float64Array.of(7, limit, 8, -Infinity, 9, -Infinity));
    assert.equal(result.total, limit);
    assert.equal(result.peak, limit);
    assert.ok(Number.isNaN(run(Float64Array.of(7, limit, 8, NaN, 9, -Infinity)).total));
  }
  const nan = run(Float64Array.of(7, NaN, 8, 2, 9, -Infinity));
  assert.ok(Number.isNaN(nan.total) && Number.isNaN(nan.peak));
});

test('logsumexp and its shifted weights can share a strided input across a branch', () => {
  const run = compiledOutput(6, `
matrix = array(q, [3, 2], [1, 2])
x = matrix[:, 2]
score = ifelse(q[1] > 0, logsumexp(x), 0.0)
w = exp.(x .- maximum(x))
outputs = (score=score, probabilities=w ./ sum(w))`);
  for (const sign of [-1, 1]) {
    const result = run(Float64Array.of(sign, 1000, 0, 1000, 0, -Infinity));
    assert.equal(result.score, sign > 0 ? 1000 + Math.log(2) : 0);
    assert.deepEqual([...result.probabilities.data], [0.5, 0.5, 0]);
  }
  for (const peak of [Infinity, -Infinity, NaN]) {
    const result = run(Float64Array.of(1, peak, 0, -Infinity, 0, -Infinity));
    assert.equal(result.score, peak);
    assert.ok(result.probabilities.data.every(Number.isNaN));
  }
});

test('softmax and logsoftmax retain strided vector orientation and normalize before rounding', () => {
  const run = compiledOutput(6, `
matrix = array(q, [3, 2], [1, 2])
v = transpose(matrix[:, 2])
outputs = (p=softmax(v), lp=logsoftmax(v), empty=softmax(fill(q[1], 0)))`);
  const { p, lp, empty } = run(Float64Array.of(Infinity, 1e30, NaN, 1e30, 0, -Infinity));
  const next = run(Float64Array.of(0, -1000, 0, 0, 0, -Infinity));
  assert.deepEqual(p, { shape: [3], data: Float64Array.of(0.5, 0.5, 0), t: 'T' });
  assert.deepEqual(lp, { shape: [3], data: Float64Array.of(-Math.LN2, -Math.LN2, -Infinity), t: 'T' });
  assert.deepEqual(empty, { shape: [0], data: new Float64Array() });
  assert.equal(next.lp.data[0], -1000);
});

test('numeric broadcasts normalize each vector independently', () => {
  const run = compiledOutput(4, `
rows = [q[[1,2]], q[[3,4]]]
outputs = (first=softmax.(rows)[1], second=logsoftmax.(rows)[2])`);
  const { first, second } = run(Float64Array.of(1, NaN, 1000, 1000));
  assert.deepEqual(first.data, Float64Array.of(NaN, NaN));
  assert.deepEqual(second.data, Float64Array.of(-Math.LN2, -Math.LN2));
  assert.throws(() => run(Float64Array.of(1, 2, NaN, Infinity)), /\+Infinity/);
  assert.throws(() => run(Float64Array.of(1, 2, NaN, -Infinity)), /NaN/);
  assert.throws(() => run(Float64Array.of(-Infinity, -Infinity, 1, 2)), /all-\(-Infinity\)/);
});

test('numeric programs join scan blocks after adding axes to the outer array', () => {
  const run = compiledOutput(2, `
step(acc, x) = acc .+ x
history = scan(step, fill(0.0, [2, 1]), q)
joined = joinblocks(addaxes(reverse(history), 1, 0))
outputs = (first=joined[:,1], second=joined[:,2])`);
  const { first, second } = run(Float64Array.of(2,3));
  assert.deepEqual(first.data, Float64Array.of(5,5));
  assert.deepEqual(second.data, Float64Array.of(2,2));
});

test('numeric programs tile and split the strided blocks used in a gradient', () => {
  const run = compiledOutput(3, `
matrix = transpose(rowstack([[0.0, 1.0], [2.0, 3.0]]))
solution = linsolve(matrix, q[[1, 2]])
repeated = tile(addaxes(solution, 0, 1), [2, 3])
blocks = splitblocks(repeated, [2, 1])
block = blocks[2, 3]
outer = solution * transpose(q)
outputs = (block = block[:, 1], column = outer[:, 2], vector = tile(solution, 2), row = transpose(solution))`);
  const result = run(Float64Array.of(6, 13, 2));
  assert.deepEqual(result.block.data, Float64Array.of(4, 3));
  assert.deepEqual(result.column.data, Float64Array.of(52, 39));
  assert.deepEqual(result.vector.data, Float64Array.of(4, 3, 4, 3));
  assert.deepEqual(result.row, { shape: [2], data: Float64Array.of(4, 3), t: 'T' });
});

test('numeric linear solves preserve the singular-matrix error', () => {
  const run = compiledOutput(2, `
matrix = rowstack([[q[1], 0.0], [1.0, 0.0]])
outputs = linsolve(matrix, q)`);
  assert.throws(() => run(Float64Array.of(2, 3)), /linsolve: matrix is singular/);
});

inBothModes('stored diagonal solves preserve infinite components', 'evaluate.numericPrograms', () => {
  const query = compileInferenceTarget(target(2, `
matrix = diagmat([2.0, 4.0])
solution = linsolve(matrix, q)
outputs = (value = solution[2], grad = solution, point = q)`));
  assert.deepEqual(query.valueGrad(Float64Array.of(Infinity, 6)), {
    value: 1.5, grad: Float64Array.of(Infinity, 1.5),
  });
});

test('numeric density broadcasts select fixed interval support per cell', () => {
  const run = compiledOutput(2, `
support = interval(-1.0, 1.0)
outputs = builtin_logdensityof.(Uniform, broadcast(record, support=[support]), q)`);
  assert.deepEqual(run(Float64Array.of(0,0.5)).data, Float64Array.of(-Math.log(2),-Math.log(2)));
  assert.deepEqual(run(Float64Array.of(0,2)).data, Float64Array.of(-Math.log(2),-Infinity));
});

inBothModes('numeric pure-axis sums use the ordinary signed-zero behavior', 'evaluate.numericPrograms', () => {
  const query = compileInferenceTarget(target(1, `
outputs=(value=q[1],grad=aggregate(sum,[.i],q[.i]),point=q)`));
  assert.equal(query.valueGrad(Float64Array.of(-0)).grad[0], 0);
});

test('dynamic Cartesian power shapes retain ordinary membership and shape errors', () => {
  const engine = require('../index.ts');
  const { tryCompileNumeric } = require('../numeric-program.ts');
  const prepared = target(2, `
outputs=(value=ifelse(q in cartpow(reals,integer(q[1])),1.0,0.0),grad=[0.0,0.0],point=q)`);
  const graph = engine.orchestrator.buildDerivations(engine.processSource(prepared.source).bindings);
  assert.equal(tryCompileNumeric(graph, 'q', 2, graph.bindings.get('outputs').ir), null);
  const query = compileInferenceTarget(prepared);
  assert.equal(query.score(Float64Array.of(2, 0)), 1);
  assert.throws(() => query.score(Float64Array.of(3, 0)), /cartpow expects a length-3 1-D point/);
});

test('nested vectors retain their ordinary Cartesian power membership', () => {
  const query = compileInferenceTarget(target(2, `
v=[[q[1]],[q[2]]]
outputs=(value=ifelse(v in cartpow(cartpow(posreals,1),2),1.0,0.0),grad=[0.0,0.0],point=q)`));
  assert.equal(query.score(Float64Array.of(1, Infinity)), 1);
  assert.equal(query.score(Float64Array.of(1, 0)), 0);
});

test('numeric lets keep sequential bindings and lexical shadowing', () => {
  const ref = (name: string, ns = 'self') => ({ kind: 'ref', ns, name });
  const lit = (value: number) => ({ kind: 'lit', value });
  const call = (op: string, ...args: any[]) => ({ kind: 'call', op, args });
  const bind = (name: string, value: any, body: any) => ({
    kind: 'call', op: 'let', assigns: [{ name, value }], body,
  });
  const nested = bind('x', call('add', ref('x'), lit(1)), ref('x', '%local'));
  const run = compiledOutput(1, 'x=10.0\nouter(t)=x*t\noutputs=q',
    bind('x', call('get', ref('q'), lit(1)), call('add', nested,
      { kind: 'call', target: ref('outer'), args: [ref('x')] })));
  assert.equal(run(Float64Array.of(3)), 34);
});

test('vector-valued broadcasts preserve their cells and polynomial coefficients', () => {
  const run = compiledOutput(2, `
pair(x)=[x,polynomial([2.0,-1.0,0.5],x)]
rows=pair.(q)
outputs=(values=(row->row[2]).(rows),first=pair.([q[1]])[1][1],
    empty=polynomial(zeros(0),q[1]),constant=polynomial([q[2]],inf))`);
  const { values, first, empty, constant } = run(Float64Array.of(2,4));
  assert.deepEqual(values.data, Float64Array.of(2,6));
  assert.deepEqual([first, empty, constant], [2,0,4]);
});

test('identical numeric calls share a value within each evaluation', (t: import('node:test').TestContext) => {
  const ops = require('../sampler-eval-compile.ts').SCALAR_OPS;
  const gamma = t.mock.method(ops, 'loggamma');
  const run = compiledOutput(1, `outputs=loggamma(q[1])+ifelse(q[1]>0.0,loggamma(q[1]),0.0)`);
  gamma.mock.resetCalls();
  for (const x of [3,4]) assert.ok(Math.abs(run(Float64Array.of(x))-2*Math.log(x === 3 ? 2 : 6)) < 1e-12);
  assert.equal(gamma.mock.callCount(), 2);
});

test('terminal scans stop only when the carry stays fixed for every remaining item', () => {
  const run = compiledOutput(1, `
step(s,i,p)=ifelse(s>=p,s,s+1)
vary(s,i)=ifelse(i>0,s,s+1)
outputs=(terminal=scan(step,q[1],zeros(8),3)[8],
    zero_based=get0(scan(vary,q[1],[1,-1,1,-1]),3),
    early=scan(step,q[1],zeros(8),3)[2],
    history=scan(step,q[1],zeros(4),3))`);
  const result = run(Float64Array.of(0));
  assert.deepEqual([result.terminal,result.zero_based,result.early], [3,2,2]);
  assert.deepEqual(result.history.data, Float64Array.of(1,2,3,3));
});

test('strided reads of a filled array retain each call\'s value', () => {
  const run = compiledOutput(1, `
matrix=array(fill(q[1],6),[2,3],[2,1])
outputs=transpose(matrix)[:,2]`);
  for (const x of [-0,2.5,-4]) {
    assert.deepEqual(run(Float64Array.of(x)).data, Float64Array.of(x,x,x));
  }
});

inBothModes('numeric scan programs keep guarded records and own their returned gradients', 'evaluate.numericPrograms', () => {
  const query = compileInferenceTarget(target(2, `
step(s,t,p)=ifelse(t<=2.0,(a=s.a+p[1]*t,b=s.b*p[2]),s)
history=scan(step,(a=q[1],b=1.0),[1.0,2.0,3.0],[q[2],2.0])
a=history.a[3]
b=history.b[3]
outputs=(value=-a^2/2.0-b*q[2]^4/4.0,grad=[-a,-3.0*a-b*q[2]^3],point=q)`));
  let previous: Float64Array | undefined;
  let saved: number[] | undefined;
  for (const q of [Float64Array.of(.7,-1.2),Float64Array.of(-.4,.8),Float64Array.of(.7,-1.2)]) {
    const initial=Array.from(q), a=q[0]+3*q[1];
    const result=query.valueGrad(q);
    assert.ok(Math.abs(result.value-(-a*a/2-q[1]**4))<1e-14);
    assert.ok(Math.abs(result.grad[0]+a)<1e-14);
    assert.ok(Math.abs(result.grad[1]-(-3*a-4*q[1]**3))<1e-14);
    assert.equal(query.score(q),result.value);
    assert.deepEqual(Array.from(q),initial);
    if(previous)assert.deepEqual(Array.from(previous),saved);
    previous=result.grad;saved=Array.from(result.grad);
  }
});

inBothModes('numeric programs preserve matrix views, gathers, and aggregate reduction order', 'evaluate.numericPrograms', () => {
  const query=compileInferenceTarget(target(3,`
A=rowstack([[q[1],q[2]],[q[2],q[3]]])
B=transpose(A)[[2,1],:]
y=aggregate(sum,[],B[.i,.j]^2)
outputs=(value=y,grad=[2.0*q[1],4.0*q[2],2.0*q[3]],point=q)`));
  for(const q of [Float64Array.of(.3,-1.7,2.1),Float64Array.of(-.5,.4,-.9)]){
    const expected=q[0]**2+2*q[1]**2+q[2]**2;
    assert.ok(Math.abs(query.score(q)-expected)<1e-14);
    assert.deepEqual(query.valueGrad(q).grad,Float64Array.of(2*q[0],4*q[1],2*q[2]));
  }
});

inBothModes('explicit-layout arrays retain row-major and column-major coordinates', 'evaluate.numericPrograms', () => {
  const query = compileInferenceTarget(target(6, `
A=array(q,[2,3],[1,2])
B=array(q,[2,3],[2,1])
weights=rowstack([[1.0,2.0,3.0],[4.0,5.0,6.0]])
outputs=(value=sum(A .* weights)+sum(B .* weights),grad=[2.0,6.0,5.0,9.0,8.0,12.0],point=q)`));
  const q = Float64Array.of(.25,-.5,.75,1.0,-1.25,1.5);
  const expected = 2*q[0]+6*q[1]+5*q[2]+9*q[3]+8*q[4]+12*q[5];
  assert.deepEqual(query.valueGrad(q), {
    value: expected, grad: Float64Array.of(2,6,5,9,8,12),
  });
});

inBothModes('an empty array dimension list retains its scalar element', 'evaluate.numericPrograms', () => {
  const query = compileInferenceTarget(target(1, `
dimensions=indicesof0(zeros(0))
outputs=(value=array(q,dimensions,dimensions),grad=[1.0],point=q)`));
  for (const x of [.5,-0]) {
    assert.ok(Object.is(query.valueGrad(Float64Array.of(x)).value, x));
  }
});

test('compiled explicit layouts preserve rank-N order and strided dynamic selections', () => {
  const engine = require('../index.ts');
  const { tryCompileNumeric } = require('../numeric-program.ts');
  const prepared = target(7, `
A=array(q[[1,2,3,4,5,6]],[2,1,3],[3,1,2])
B=array(A[integer(q[7]),1,:],[3,1],[1,2])
weights=ifelse(q[7]<1.5,[1.0,0.0,2.0,0.0,3.0,0.0],[0.0,1.0,0.0,2.0,0.0,3.0])
cotangent=array(weights,[2,1,3],[3,1,2])
pullback=((position,c)->get0(c,mod(position,2),0,div(position,2))).(
    indicesof0(zeros(6)),[cotangent])
outputs=(value=B[1,1]+2.0*B[2,1]+3.0*B[3,1],
    grad=cat(pullback,[0.0]),point=q)`);
  const graph = engine.orchestrator.buildDerivations(engine.processSource(prepared.source).bindings);
  const program = tryCompileNumeric(graph, 'q', 7, graph.bindings.get('outputs').ir);
  for (const row of [1,2,1]) {
    const q = Float64Array.of(.25,-.5,.75,1.0,-1.25,1.5,row);
    const result = program(q), offset = row - 1;
    assert.equal(result.value, q[offset]+2*q[offset+2]+3*q[offset+4]);
    assert.deepEqual(result.grad.data, row === 1
      ? Float64Array.of(1,0,2,0,3,0,0) : Float64Array.of(0,1,0,2,0,3,0));
    assert.deepEqual(result.point.data, q);
  }
  const nested = target(4, `
rows=[[[q[1],q[2]]],[[q[3],q[4]]]]
firsts=(block->sum((row->row[1]).(block))).(rows)
outputs=(value=sum(firsts),grad=[1.0,0.0,1.0,0.0],point=q)`);
  const nestedGraph = engine.orchestrator.buildDerivations(engine.processSource(nested.source).bindings);
  const nestedProgram = tryCompileNumeric(nestedGraph, 'q', 4, nestedGraph.bindings.get('outputs').ir);
  const result = nestedProgram(Float64Array.of(.25,-.5,.75,1.0));
  assert.equal(result.value, 1);
  assert.deepEqual(result.grad.data, Float64Array.of(1,0,1,0));
});

inBothModes('numeric programs resolve standard members without shadowing user functions', 'evaluate.numericPrograms', () => {
  const query=compileInferenceTarget(target(1,`
special=standard_module("special-functions","0.1")
erfc(x)=x*x
x=q[1]
outputs=(value=erfc(x)+special.erfc(x),grad=[2.0*x-2.0/sqrt(pi)*exp(-x*x)],point=q)`));
  const result=query.valueGrad(Float64Array.of(.5));
  assert.ok(Math.abs(result.value-(.25+.4795001221869535))<1e-15);
  assert.ok(Math.abs(result.grad[0]-(1-2/Math.sqrt(Math.PI)*Math.exp(-.25)))<1e-15);
});

inBothModes('numeric programs keep ordinary index conversion and range diagnostics', 'evaluate.numericPrograms', () => {
  const query=compileInferenceTarget(target(1,`outputs=(value=[3.0,7.0][integer(q[1])],grad=[0.0],point=q)`));
  assert.equal(query.score(Float64Array.of(1)),3);
  assert.throws(()=>query.score(Float64Array.of(1.9)),/integer: value 1.9 is not an integer/);
  assert.equal(query.score(Float64Array.of(2)),7);
  assert.throws(()=>query.valueGrad(Float64Array.of(3)),/evaluateExpr: get index 3 out of bounds for length 2/);
  assert.throws(()=>query.score(Float64Array.of(0)),/evaluateExpr: get index 0 out of bounds for length 2/);
});

inBothModes('unsupported numerical graphs retain the ordinary evaluator', 'evaluate.numericPrograms', () => {
  const query=compileInferenceTarget(target(1,`
xs=filter((x,p)->x<p,[1.0,2.0,3.0],q[1])
outputs=(value=sum(xs),grad=[0.0],point=q)`));
  for(const x of [.5,2.5,4,.5])assert.equal(query.score(Float64Array.of(x)),[1,2,3].filter(v=>v<x).reduce((a,b)=>a+b,0));
});

test('fixed selector arrays retain scatter order and report invalid indices only when read', () => {
  const run = compiledOutput(4, `
positions = [2, 2, 2, 1]
outputs = (selected=q[positions], spread=scatter0(q, 4, [1, 1, 1, 0]),
           guarded=ifelse(q[4] > 0., q[[1, 5]], get0(q, [3, 0])),
           checked=ifelse(q[4] == 0., scatter0(q, 4, [0, 1, 2, 4]), scatter(q, 4, positions)))`);
  const result = run(Float64Array.of(1e16, -1e16, 1, -3));
  assert.deepEqual(result.selected.data, Float64Array.of(-1e16, -1e16, -1e16, 1e16));
  assert.deepEqual(result.guarded.data, Float64Array.of(-3, 1e16));
  assert.deepEqual(result.spread.data, Float64Array.of(-3, 1, 0, 0));
  assert.deepEqual(result.checked.data, result.spread.data);
  assert.throws(() => run(Float64Array.of(1, 2, 3, 1)), /get index 5 out of bounds/);
  assert.throws(() => run(Float64Array.of(1, 2, 3, 0)), /scatter0: index 4 out of range/);
});

test('strict CSP keeps numerical inference on the ordinary evaluator', (t: import('node:test').TestContext) => {
  t.mock.method(globalThis,'Function',function(){throw new EvalError('CSP forbids string compilation');});
  const query=compileInferenceTarget(target(1,`outputs=(value=-q[1]^2/2.0,grad=[-q[1]],point=q)`));
  assert.deepEqual(query.valueGrad(Float64Array.of(.7)),{value:-(.7**2)/2,grad:Float64Array.of(-.7)});
  assert.equal(query.score(Float64Array.of(-1.3)),-(1.3**2)/2);
});


inBothModes('numeric output and unreduced branch maps preserve signed zeros', 'evaluate.numericPrograms', () => {
  const query=compileInferenceTarget(target(1,`outputs=(value=q[1],grad=aggregate(sum,[.i],ifelse(q[.i]<0.0,q[.i],-q[.i])),point=q)`));
  for(const x of [0,-0]){
    const result=query.valueGrad(Float64Array.of(x));
    assert.ok(Object.is(result.value,x));
    assert.ok(Object.is(result.grad[0],-x));
  }
});

inBothModes('nested broadcasts and vector orientations keep ordinary array semantics', 'evaluate.numericPrograms', () => {
  const nested=compileInferenceTarget(target(2,`
rows=[[q[1],2.0],[q[2],4.0]]
outputs=(value=sum(sum.(rows)),grad=[1.0,1.0],point=q)`));
  assert.deepEqual(nested.valueGrad(Float64Array.of(.5,-1.5)),{value:5,grad:Float64Array.of(1,1)});
  const mapped=compileInferenceTarget(target(2,`
rows=(row->row .* 2.0).([q])
outputs=(value=sum(sum.(rows)),grad=[2.0,2.0],point=q)`));
  assert.deepEqual(mapped.valueGrad(Float64Array.of(.5,-1.5)),{value:-2,grad:Float64Array.of(2,2)});
  const outer=compileInferenceTarget(target(2,`outputs=(value=sum(q*transpose(q)),grad=fill(2.0*sum(q),2),point=q)`));
  const r=outer.valueGrad(Float64Array.of(.5,-1.5));
  assert.equal(r.value,1);
  assert.deepEqual(r.grad,Float64Array.of(-2,-2));
});

inBothModes('numeric scan table projections retain row range diagnostics', 'evaluate.numericPrograms', () => {
  const query=compileInferenceTarget(target(1,`
history=scan((s,t)->(x=s.x+t),(x=0.0),[1.0,2.0])
outputs=(value=history[integer(q[1])].x,grad=[0.0],point=q)`));
  assert.equal(query.score(Float64Array.of(2)),3);
  assert.throws(()=>query.valueGrad(Float64Array.of(3)),/get row index 3 out of bounds for table with 2 rows/);
  assert.equal(query.score(Float64Array.of(1)),1);
});

inBothModes('large fixed numerical inputs avoid function argument limits', 'evaluate.numericPrograms', () => {
  const count=160000;
  const prepared=target(1,`
data=load_data("data.json",cartpow(reals,${count}))
outputs=(value=sum(data .* q[1]),grad=[${count}.0],point=q)`);
  const query=compileInferenceTarget({...prepared,opts:{path:'model/query.flatppl',bundle:{sources:{'model/data.json':JSON.stringify(Array(count).fill(1))}}}});
  assert.deepEqual(query.valueGrad(Float64Array.of(2)),{value:2*count,grad:Float64Array.of(count)});
});

inBothModes('zero-length scans and convolution kernels retain their ordinary results', 'evaluate.numericPrograms', () => {
  const query=compileInferenceTarget(target(1,`
history=scan((s,t)->s+t,q[1],zeros(0))
y=conv([q[1],q[1]+1.0],zeros(0))
outputs=(value=sum(history)+sum(y)+sum(zeros([2,0])*zeros(0)),grad=[0.0],point=q)`));
  assert.deepEqual(query.valueGrad(Float64Array.of(-3)),{value:0,grad:Float64Array.of(0)});
});

inBothModes('numeric contractions preserve ordered accumulation and zero identities', 'evaluate.numericPrograms', () => {
  const query = compileInferenceTarget(target(3, `
A=rowstack([[1.0,2.0,3.0],[-1.0,4.0,0.0]])
y=sum(A*q)+sum(conv(q,[2.0,-1.0]))+sum(crosscorr(q,[2.0,-1.0]))
outputs=(value=y,grad=[1.0,8.0,4.0],point=q)`));
  for (const q of [Float64Array.of(.25,-.5,2),Float64Array.of(-0,0,-0)]) {
    assert.deepEqual(query.valueGrad(q), {
      value: q[0] + 8*q[1] + 4*q[2],
      grad: Float64Array.of(1,8,4),
    });
  }
  const ordered = compileInferenceTarget(target(3, `
outputs=(value=(rowstack([[1e16,1.0,-1e16]])*q)[1],grad=[1e16,1.0,-1e16],point=q)`));
  assert.equal(ordered.score(Float64Array.of(1,1,1)),0);
});

inBothModes('invalid convolution sizes keep the ordinary diagnostic', 'evaluate.numericPrograms', () => {
  const query=compileInferenceTarget(target(1,`outputs=(value=sum(conv([q[1]],[1.0,2.0])),grad=[0.0],point=q)`));
  assert.throws(()=>query.score(Float64Array.of(1)),/conv: kernel length \(2\) > vector length \(1\)/);
});

inBothModes('numeric scan assignments snapshot overlapping vector carries', 'evaluate.numericPrograms', () => {
  const query = compileInferenceTarget(target(2, `
h=scan((s,t)->[s[2],s[1]+t],[q[1],q[2]],[1.0,2.0,3.0])
last=h[3]
y=ifelse(q[1]>0.0,last,[-last[2],-last[1]])
outputs=(value=sum(y),grad=ifelse(q[1]>0.0,[1.0,1.0],[-1.0,-1.0]),point=q)`));
  for (const q of [Float64Array.of(.7,-1.2),Float64Array.of(-.4,.8)]) {
    const sign = q[0] > 0 ? 1 : -1;
    assert.deepEqual(query.valueGrad(q), {
      value: sign * (q[0] + q[1] + 6),
      grad: Float64Array.of(sign, sign),
    });
  }
});

inBothModes('dynamic tensor views survive compiled binding boundaries', 'evaluate.numericPrograms', () => {
  const bindings = ['b0=q[2]'];
  for (let i=1;i<=220;i++) bindings.push(`b${i}=b${i-1}+q[3]`);
  const query = compileInferenceTarget(target(3, `
A=rowstack([[q[2],q[3]],[q[3],q[2]]])
selected=A[integer(q[1]),:]
${bindings.join('\n')}
outputs=(value=sum(selected .* [1.0,2.0])+b220,grad=ifelse(q[1]<1.5,[0.0,2.0,222.0],[0.0,3.0,221.0]),point=q)`));
  for (const row of [1,2,1]) {
    const result = query.valueGrad(Float64Array.of(row,.25,-.5));
    assert.equal(result.value, row === 1 ? 2*.25-222*.5 : 3*.25-221*.5);
    assert.deepEqual(result.grad, row === 1 ? Float64Array.of(0,2,222) : Float64Array.of(0,3,221));
  }
});

inBothModes('scalar Boolean bindings retain primitive argument types', 'evaluate.numericPrograms', () => {
  const query = compileInferenceTarget(target(1, `
b=q[1]>0.0
outputs=(value=ifelse(isfinite(b),5.0,9.0),grad=[0.0],point=q)`));
  assert.equal(query.score(Float64Array.of(1)),9);
  assert.equal(query.valueGrad(Float64Array.of(-1)).value,9);
});

inBothModes('masked vector sums retain duplicate update order and positive-zero identity', 'evaluate.numericPrograms', () => {
  const query = compileInferenceTarget(target(4, `
positions=indicesof(zeros(4))
indices=[2,2,2,1]
g=aggregate(sum,[.i],ifelse(positions[.i]==indices[.j],q[.j],0.0))
outputs=(value=0.0,grad=g,point=q)`));
  for (const [q, expected] of [
    [[1e16,1,-1e16,-0],[0,0,0,0]],
    [[2,-3,4,5],[5,3,0,0]],
    [[-0,-0,-0,-0],[0,0,0,0]],
  ]) assert.deepEqual(query.valueGrad(Float64Array.from(q)).grad,Float64Array.from(expected));
  const empty = compileInferenceTarget(target(4, `
positions=indicesof(zeros(4))
indices=indicesof(zeros(0))
updates=zeros(0)
outputs=(value=0.0,grad=aggregate(sum,[.i],ifelse(positions[.i]==indices[.j],updates[.j],0.0)),point=q)`));
  assert.deepEqual(empty.valueGrad(Float64Array.of(1,2,3,4)).grad,new Float64Array(4));
});

inBothModes('zero-based masked sums use dynamic selector equality without index coercion', 'evaluate.numericPrograms', () => {
  const query = compileInferenceTarget(target(6, `
positions=indicesof0(zeros(6))
indices=floor.(q)
updates=[10.0,20.0,30.0,40.0,50.0,60.0]
g=aggregate(sum,[.i],ifelse(indices[.j]==positions[.i],updates[.j],0.0))
outputs=(value=0.0,grad=g,point=q)`));
  for (const q of [Float64Array.of(0,-0,2,2.5,6,Infinity),Float64Array.of(NaN,-Infinity,5,4,3,2)]) {
    const expected = Float64Array.from({length:6}, (_, i) =>
      Array.from(q).reduce((sum,index,j) => sum+(Math.floor(index)===i ? 10*(j+1) : 0),0));
    assert.deepEqual(query.valueGrad(q).grad,expected);
  }
});

inBothModes('other masked-sum positions and nonzero branches retain ordinary evaluation', 'evaluate.numericPrograms', () => {
  const query = compileInferenceTarget(target(3, `
positions=[2,1,3]
indices=[1,2,1]
a=aggregate(sum,[.i],ifelse(positions[.i]==indices[.j],q[.j],0.0))
range=indicesof(zeros(3))
b=aggregate(sum,[.i],ifelse(range[.i]==indices[.j],q[.j],1.0))
outputs=(value=0.0,grad=a+b,point=q)`));
  assert.deepEqual(query.valueGrad(Float64Array.of(2,3,4)).grad,Float64Array.of(10,11,3));
});

test('numeric masked sums ignore fractional selectors rather than coercing them', () => {
  // Probe numeric IR directly: source typing permits discrete equality only,
  // while this lowering must also preserve equality for arbitrary ABI cells.
  const { tryCompileNumeric } = require('../numeric-program.ts');
  const values = require('../value.ts');
  const sampler = require('../sampler.ts');
  const ref = (name: string) => ({ kind: 'ref', ns: 'self', name });
  const axis = (name: string) => ({ kind: 'axis', name });
  const get = (name: string, a: string) => ({ kind: 'call', op: 'get', args: [ref(name),axis(a)] });
  const body = { kind: 'call', op: 'aggregate', args: [ref('sum'),
    { kind: 'call', op: 'vector', args: [axis('i')] },
    { kind: 'call', op: 'ifelse', args: [
      { kind: 'call', op: 'equal', args: [get('positions','i'),get('q','j')] },
      get('updates','j'), { kind: 'lit', value: 0 },
    ] },
  ] };
  const positions = values.asValue([0,1,2,3]);
  const updates = values.asValue([1e16,1,-1e16,-0,NaN,Infinity]);
  const graph = { bindings: new Map([['q',{ inferredType: {
    kind: 'array', shape: [6], elem: { kind: 'scalar', prim: 'real' },
  } }]]), fixedValues: new Map([['positions',positions],['updates',updates]]) };
  const compiled = tryCompileNumeric(graph,'q',6,body);
  for (const q of [Float64Array.of(0,-0,1.5,4,NaN,Infinity),Float64Array.of(1,1,1,0,9,-Infinity)]) {
    const expected = sampler.evaluateExpr(body,{q:values.asValue(q),positions,updates});
    assert.deepEqual(compiled(q).data,values.asValue(expected).data);
  }
});

// §07 `only` selects the sole element of a length-1 axis under get and get0
// alike: it is not the integer index 1, so get0 must not read position 1.
const ONLY_BODY = `
M=rowstack([[q[1],q[2],q[3]]])
N=transpose(rowstack([q]))
A=array(q,[1,3,1],[1,2,3])
s1=get0([q[2]],only)+10.0*get0(M,only,2)+100.0*get(M,only,2)+1000.0*get0(N,1,only)
s2=10000.0*get(N,3,only)+100000.0*get0(A,only,2,only)+sum(get0(M,only,all) .* [1.0,2.0,4.0])
s=s1+s2`;

test('numeric programs compile only in every selector position under get and get0', () => {
  const run = compiledOutput(3, ONLY_BODY + '\noutputs=s');
  // q2 + 10 q3 + 100 q2 + 1000 q2 + 10000 q3 + 100000 q3 + (q1 + 2 q2 + 4 q3)
  for (const q of [Float64Array.of(.5, -1.25, 2), Float64Array.of(-3, .75, -.5)])
    assert.equal(run(q), q[0] + 1103 * q[1] + 110014 * q[2]);
});

inBothModes('only selects position 0 under get and get0', 'evaluate.numericPrograms', () => {
  const query = compileInferenceTarget(target(3, ONLY_BODY + '\noutputs=(value=s,grad=[1.0,1103.0,110014.0],point=q)'));
  for (const q of [Float64Array.of(.5, -1.25, 2), Float64Array.of(-3, .75, -.5)]) {
    const { value, grad } = query.valueGrad(q);
    assert.equal(value, q[0] + 1103 * q[1] + 110014 * q[2]);
    assert.equal(query.score(q), value);
    assert.deepEqual(Array.from(grad), [1, 1103, 110014]);
  }
});

test('array layouts address blocks by the stride of the vector axis', () => {
  for (const [order, pair] of [['[1,2]', [5,6]], ['[2,1]', [3,4]]] as const) {
    const run = compiledOutput(1, `A=array([[q[1],2.0],[3.0,4.0],[5.0,6.0],[7.0,8.0]],[2,2],${order})
outputs=[A[2,1][1],A[2,1][2],A[1,1][1]]`);
    assert.deepEqual([...run(Float64Array.of(-2)).data], [...pair, -2]);
  }
  const matrix = compiledOutput(1, `A=array([q[1] .* eye(2), eye(2), 2.0 .* eye(2), 3.0 .* eye(2)],[2,2],[1,2])
outputs=[A[2,1][1,1],A[1,1][1,1],A[2,2][2,2]]`);
  assert.deepEqual([...matrix(Float64Array.of(-2)).data], [2,-2,3]);
});

inBothModes('an empty array dimension list retains its vector element', 'evaluate.numericPrograms', () => {
  const query = compileInferenceTarget(target(2, `
dims=indicesof0(zeros(0))
v=array([q],dims,dims)
outputs=(value=v[2],grad=[0.0,1.0],point=q)`));
  assert.equal(query.score(Float64Array.of(3, -2)), -2);
});

test('checked: compiled queries keep inline and named checks in unselected operands', () => {
  for (const expression of [
    'ifelse(true, 1, guarded)',
    'ifelse(q[1] > 0, checked(1, q[1] > 0), 0)',
    'land(false, checked(true, q[1] > 0))',
    'lor(true, checked(false, q[1] > 0))',
  ]) {
    const run = compiledOutput(1, `guarded = checked(1, q[1] > 0)
unused = checked(1, q[1] < 0)
outputs = ${expression}`);
    assert.doesNotThrow(() => run(Float64Array.of(1)));
    assert.throws(() => run(Float64Array.of(0)), /assertion failed/);
  }
});
