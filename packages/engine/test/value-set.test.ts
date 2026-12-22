'use strict';

// =====================================================================
// value-set.test.ts — static value-set inference (spec §11 third %meta
// slot; engine-concepts §17.3 valueset domain)
// =====================================================================
//
// Pins typeinfer's `fillValuesets` (the producer catalogue + the
// natural-extent fallback) and the `value-set.ts` lattice. The expected
// sets are the CROSS-ENGINE oracle: they mirror flatppl-rust's
// `flatppl-infer` golden `valueset_producers_and_simplex_chain`
// (crates/infer/tests/golden.rs), so the two engines agree at the
// `%meta` value-set layer.

const { test } = require('node:test');
const assert = require('node:assert/strict');

const { processSource } = require('../index.ts');
const VS = require('../value-set.ts');

// Value set (rendered) of binding `name`'s outermost node.
function vsOf(src: string, name: string): string {
  const r = processSource(src);
  const b = r.loweredModule.bindings.get(name);
  return VS.toSexpr(b && b.rhs && b.rhs.meta && b.rhs.meta.valueset);
}

// =====================================================================
// 1. Producer catalogue (spec §08 supports + §07 normalization fns)
// =====================================================================

test('valueset: distribution supports (§08 Domain/Support column)', () => {
  assert.equal(vsOf('m = Normal(mu = 0.0, sigma = 1.0)', 'm'), 'reals');
  assert.equal(vsOf('m = LogNormal(mu = 0.0, sigma = 1.0)', 'm'), 'posreals');
  assert.equal(vsOf('m = Exponential(rate = 1.0)', 'm'), 'nonnegreals');
  // Gamma/ChiSquared density is nonzero at x=0 (Gamma(1,β)=Exponential; α≤1
  // diverges/is finite there), so their §08 support includes 0 — nonnegreals,
  // like Exponential. (The HMC transform notion stays `positive`; see
  // transforms.ts SUPPORT_BY_DIST, boundary is measure-zero.)
  assert.equal(vsOf('m = Gamma(shape = 1.0, rate = 1.0)', 'm'), 'nonnegreals');
  assert.equal(vsOf('m = ChiSquared(k = 2.0)', 'm'), 'nonnegreals');
  assert.equal(vsOf('m = Beta(alpha = 1.0, beta = 1.0)', 'm'), 'unitinterval');
  assert.equal(vsOf('m = Bernoulli(p = 0.5)', 'm'), 'booleans');
  assert.equal(vsOf('m = Categorical(p = [0.3, 0.7])', 'm'), 'posintegers');
  assert.equal(vsOf('m = Poisson(rate = 3.0)', 'm'), 'nonnegintegers');
  assert.equal(vsOf('m = Dirichlet(alpha = [1.0, 1.0, 1.0])', 'm'), '(stdsimplex 3)');
  assert.equal(
    vsOf('mu = [0.0, 0.0]\ncov = rowstack([[1.0, 0.0], [0.0, 1.0]])\nm = MvNormal(mu = mu, cov = cov)', 'm'),
    '(cartpow reals 2)');
});

test('valueset: elementof / reference-measure supports / draw', () => {
  assert.equal(vsOf('m = elementof(posreals)', 'm'), 'posreals');
  assert.equal(vsOf('m = elementof(interval(0.0, 5.0))', 'm'), '(interval 0.0 5.0)');
  assert.equal(vsOf('m = Lebesgue(support = reals)', 'm'), 'reals');
  assert.equal(vsOf('m = Counting(support = nonnegintegers)', 'm'), 'nonnegintegers');
  // §03 "Ordered vectors" / "Zero-sum vectors".
  assert.equal(vsOf('m = elementof(ordered(3))', 'm'), '(ordered 3)');
  assert.equal(vsOf('m = elementof(zerosum(4))', 'm'), '(zerosum 4)');
  assert.equal(vsOf('m = Lebesgue(support = zerosum(3))', 'm'), '(zerosum 3)');
  // A draw lands in the measure's support (golden: Dirichlet draw → simplex).
  assert.equal(vsOf('x ~ Dirichlet(alpha = [1.0, 1.0, 1.0])', 'x'), '(stdsimplex 3)');
});

test('valueset: §07 normalization / range-constrained functions', () => {
  assert.equal(vsOf('z = softmax([0.0, 1.0])', 'z'), '(stdsimplex 2)');
  // l1unit lands on the simplex only for a provably-nonnegative vector.
  assert.equal(vsOf('w = [3.0, 1.0]\np = l1unit(w)', 'p'), '(stdsimplex 2)');
  assert.equal(vsOf('x = elementof(reals)\ny = exp(x)', 'y'), 'posreals');
  assert.equal(vsOf('x = elementof(reals)\ny = abs(x)', 'y'), 'nonnegreals');
  assert.equal(vsOf('x = elementof(reals)\ny = invlogit(x)', 'y'), 'unitinterval');
});

test('valueset: truncate restricts to the truncation set; reweighting preserves', () => {
  assert.equal(
    vsOf('m = truncate(Normal(mu = 0.0, sigma = 1.0), interval(0.0, 1.0))', 'm'),
    '(interval 0.0 1.0)');
  // weighted/normalize never grow the support.
  assert.equal(vsOf('m = normalize(Beta(alpha = 1.0, beta = 1.0))', 'm'), 'unitinterval');
  assert.equal(vsOf('m = weighted(2.0, Exponential(rate = 1.0))', 'm'), 'nonnegreals');
});

// =====================================================================
// 2. Natural-extent fallback (every value-typed node ≥ its type's extent)
// =====================================================================

test('valueset: natural-extent fallback for non-producer nodes', () => {
  // `add` is not a producer; it falls back to the type's natural extent.
  assert.equal(vsOf('x = elementof(reals)\ny = x + 1.0', 'y'), 'reals');
  assert.equal(vsOf('n = elementof(integers)\nm = n + 1', 'm'), 'integers');
});

// =====================================================================
// 3. The value-set.ts lattice (mirrors Rust ValueSet::{is_bounded,
//    subset_of, natural_of})
// =====================================================================

test('valueset lattice: isBounded', () => {
  assert.equal(VS.isBounded(VS.UNITINTERVAL), true);
  assert.equal(VS.isBounded(VS.BOOLEANS), true);
  assert.equal(VS.isBounded(VS.stdsimplex(3)), true);
  // ordered(1) is all of ℝ; zerosum(1) is the single point {[0]}.
  assert.equal(VS.isBounded(VS.ordered(1)), false);
  assert.equal(VS.isBounded(VS.ordered(3)), false);
  assert.equal(VS.isBounded(VS.zerosum(1)), true);
  assert.equal(VS.isBounded(VS.zerosum(2)), false);
  assert.equal(VS.isBounded(VS.zerosum('%dynamic')), null);
  assert.equal(VS.isBounded(VS.interval(0, 1)), true);
  assert.equal(VS.isBounded(VS.interval(0, Infinity)), false);
  assert.equal(VS.isBounded(VS.REALS), false);
  assert.equal(VS.isBounded(VS.INTEGERS), false);
  assert.equal(VS.isBounded(VS.cartpow(VS.UNITINTERVAL, 3)), true);
  assert.equal(VS.isBounded(VS.cartpow(VS.REALS, 3)), false);
  assert.equal(VS.isBounded(VS.cartpow(VS.UNITINTERVAL, '%dynamic')), null);
  assert.equal(VS.isBounded(VS.UNKNOWN), null);
});

// Positional `cartprod` (spec §03, an ARRAY variate over possibly-differing
// factors). Its boundedness drives the §06 Lebesgue mass class for a box
// support, so a box has to read `finite`, not `unknown`.
test('valueset lattice: cartprod', () => {
  const box = VS.cartprod([VS.interval(0, 2), VS.interval(-1, 1)]);
  // Bounded iff EVERY factor is; one unbounded factor decides false outright,
  // and an unknown factor otherwise makes the whole unknown.
  assert.equal(VS.isBounded(box), true);
  assert.equal(VS.isBounded(VS.cartprod([VS.interval(0, 1), VS.REALS])), false);
  assert.equal(VS.isBounded(VS.cartprod([VS.interval(0, 1), VS.UNKNOWN])), null);
  // An unbounded factor beats an unknown one — false, not null.
  assert.equal(VS.isBounded(VS.cartprod([VS.REALS, VS.UNKNOWN])), false);

  // Structural equality: same arity, same factors, in order.
  assert.equal(VS.equal(box, VS.cartprod([VS.interval(0, 2), VS.interval(-1, 1)])), true);
  assert.equal(VS.equal(box, VS.cartprod([VS.interval(-1, 1), VS.interval(0, 2)])), false,
    'factor ORDER is significant — a positional product is not a set of factors');
  assert.equal(VS.equal(box, VS.cartprod([VS.interval(0, 2)])), false);
  const named = VS.cartprod(box.elems, ['x', 'y']);
  assert.equal(VS.equal(named, box), false);
  assert.equal(VS.equal(named, VS.cartprod(box.elems, ['y', 'x'])), false);
  assert.equal(VS.equal(named, VS.cartprod(box.elems, ['x', 'y'])), true);
  assert.equal(VS.equal(box, VS.cartpow(VS.interval(0, 2), 2)), false,
    'a cartprod never equals a cartpow — different vocabulary entries');

  // `%meta` rendering, as a §03 set expression.
  assert.equal(VS.toSexpr(box), '(cartprod (interval 0.0 2.0) (interval -1.0 1.0))');
  assert.equal(VS.toSexpr(VS.cartprod([VS.REALS, VS.INTEGERS])), '(cartprod reals integers)');
});

test('valueset: setExprValueset reads a positional cartprod set expression', () => {
  const iv = (lo: number, hi: number) => ({
    kind: 'call', op: 'interval',
    args: [{ kind: 'lit', value: lo }, { kind: 'lit', value: hi }],
  });
  const cart = (...args: any[]) => ({ kind: 'call', op: 'cartprod', args });
  assert.equal(VS.toSexpr(VS.setExprValueset(cart(iv(0, 1), iv(2, 4)))),
    '(cartprod (interval 0.0 1.0) (interval 2.0 4.0))');
  // Arity 1 KEEPS the wrapper. §03 makes a member the `cat` of one element per
  // component and §07 `cat(x)` is `vector(x)` for a scalar, so this is the set
  // of length-1 vectors over [0,1] — not the interval itself.
  assert.equal(VS.toSexpr(VS.setExprValueset(cart(iv(0, 1)))),
    '(cartprod (interval 0.0 1.0))');
  // An unresolvable factor makes the whole product unknown rather than
  // producing a product with a hole in it.
  assert.equal(VS.setExprValueset(cart(iv(0, 1), { kind: 'ref', name: 'S' })), VS.UNKNOWN);
  // Degenerate and record-form spellings carry no positional entry.
  assert.equal(VS.setExprValueset(cart()), VS.UNKNOWN);
  assert.equal(VS.setExprValueset({
    kind: 'call', op: 'cartprod',
    fields: [{ name: 'a', value: iv(0, 1) }, { name: 'b', value: iv(0, 1) }],
  }), VS.UNKNOWN);
});

test('valueset lattice: subsetOf (conservative)', () => {
  assert.equal(VS.subsetOf(VS.POSREALS, VS.REALS), true);
  assert.equal(VS.subsetOf(VS.UNITINTERVAL, VS.NONNEGREALS), true);
  assert.equal(VS.subsetOf(VS.POSINTEGERS, VS.INTEGERS), true);
  assert.equal(VS.subsetOf(VS.interval(0, 1), VS.NONNEGREALS), true);
  assert.equal(VS.subsetOf(VS.interval(-1, 1), VS.NONNEGREALS), false);
  assert.equal(VS.subsetOf(VS.stdsimplex(3), VS.cartpow(VS.UNITINTERVAL, 3)), true);
  assert.equal(VS.subsetOf(VS.stdsimplex(3), VS.cartpow(VS.NONNEGREALS, '%dynamic')), true);
  // ordered(n) and zerosum(n) are real n-vectors with no sign constraint.
  assert.equal(VS.subsetOf(VS.ordered(3), VS.cartpow(VS.REALS, 3)), true);
  assert.equal(VS.subsetOf(VS.zerosum(3), VS.cartpow(VS.REALS, '%dynamic')), true);
  assert.equal(VS.subsetOf(VS.ordered(3), VS.cartpow(VS.REALS, 4)), false);
  assert.equal(VS.subsetOf(VS.zerosum(3), VS.cartpow(VS.NONNEGREALS, 3)), false);
  assert.equal(VS.subsetOf(VS.ordered(3), VS.zerosum(3)), false);
  assert.equal(VS.equal(VS.ordered(3), VS.ordered(3)), true);
  assert.equal(VS.equal(VS.ordered(3), VS.zerosum(3)), false);
  // Unproven (not disproven) → false.
  assert.equal(VS.subsetOf(VS.REALS, VS.POSREALS), false);
  assert.equal(VS.subsetOf(VS.UNKNOWN, VS.REALS), false);
});

test('valueset lattice: naturalOf', () => {
  const T = require('../types.ts');
  assert.equal(VS.naturalOf(T.REAL), 'reals');
  assert.equal(VS.naturalOf(T.INTEGER), 'integers');
  assert.deepEqual(VS.naturalOf(T.array(1, [3], T.REAL)), VS.cartpow('reals', 3));
  assert.deepEqual(VS.naturalOf(T.measure(T.REAL)), 'reals');
  assert.equal(VS.naturalOf(T.funcType([], T.REAL)), 'unknown');   // callable, not a value
});

// =====================================================================
// 4. FlatPIR third-%meta-slot emission + cross-engine parity
// =====================================================================

test('valueset: toSexpr emits the third %meta slot (golden parity)', () => {
  // flatppl-rust golden `valueset_producers_and_simplex_chain`: a
  // Dirichlet draw + softmax both land on the simplex; a Categorical's
  // support is posintegers.
  const r = processSource('x ~ Dirichlet(alpha = [1.0, 1.0, 1.0])\n'
    + 'z = softmax([0.0, 1.0])\nc = Categorical(p = x)');
  const out = require('../pir-sexpr.ts').toSexpr(r.loweredModule, { meta: true })
    .replace(/\s+/g, ' ');
  assert.ok(out.includes('%stochastic (stdsimplex 3)'),
    'Dirichlet draw → (stdsimplex 3): ' + out);
  // softmax matches the Rust golden byte-for-byte on BOTH slots — the
  // type (length-preserving → concrete 2) and the value-set. The grouped
  // wrapper goes around the whole softmax call (spec §11).
  assert.ok(out.includes('(%meta ((%array 1 (2) (%scalar real)) %fixed (stdsimplex 2)) (softmax'),
    'softmax → (%array 1 (2) real) %fixed (stdsimplex 2): ' + out);
  assert.ok(/%stochastic posintegers\) \(Categorical/.test(out),
    'Categorical support → posintegers: ' + out);
});

test('broadcast keeps the scalar image or support for named and inline heads', () => {
  const inputs = `
r = [1.0, 2.0, 3.0]
p = [0.2, 0.5, 0.7]
n = [3, 4, 5]
ts ~ iid(Normal(0.0, 1.0), 3)
us ~ iid(Exponential(1.0), 3)
K(x) = Exponential(x)
Alias = Exponential
g(x) = exp(x)
f(x) = sqrt(x)
`;
  for (const [binding, set] of [
    ['x ~ Exponential.(r)', 'nonnegreals'],
    ['x ~ broadcast(Exponential, r)', 'nonnegreals'],
    ['x ~ broadcast(Exponential, rate = r)', 'nonnegreals'],
    ['x ~ Gamma.(r, 1.0)', 'nonnegreals'],
    ['x ~ Weibull.(r, 1.0)', 'nonnegreals'],
    ['x ~ ChiSquared.(r)', 'nonnegreals'],
    ['x ~ Rayleigh.(r)', 'nonnegreals'],
    ['x ~ broadcast(fn(Exponential(_)), r)', 'nonnegreals'],
    ['x ~ K.(r)', 'nonnegreals'],
    ['x ~ broadcast(Alias, r)', 'nonnegreals'],
    ['x ~ Normal.(0.0, r)', 'reals'],
    ['x ~ InverseGamma.(r, 1.0)', 'posreals'],
    ['x ~ LogNormal.(r, 1.0)', 'posreals'],
    ['x ~ Pareto.(r, 1.0)', 'posreals'],
    ['x ~ Beta.(r, 1.0)', 'unitinterval'],
    ['x ~ Poisson.(r)', 'nonnegintegers'],
    ['x ~ Binomial.(n, p)', 'nonnegintegers'],
    ['x ~ Geometric.(p)', 'nonnegintegers'],
    ['x ~ NegativeBinomial.(r, p)', 'nonnegintegers'],
    ['x ~ Bernoulli.(p)', 'booleans'],
    ['x = exp.(ts)', 'posreals'],
    ['x = exp.(r)', 'posreals'],
    ['x = broadcast(exp, r)', 'posreals'],
    ['x = broadcast(fn(exp(_)), ts)', 'posreals'],
    ['x = g.(ts)', 'posreals'],
    ['x = abs.(ts)', 'nonnegreals'],
    ['x = sqrt.(us)', 'nonnegreals'],
    ['x = sqrt.(r)', 'nonnegreals'],
    ['x = broadcast(f, r)', 'nonnegreals'],
    ['x = softplus.(ts)', 'nonnegreals'],
    ['x = Exponential.(r)', 'nonnegreals'],
  ]) {
    assert.equal(vsOf(inputs + binding, 'x'), `(cartpow ${set} 3)`, binding);
  }
});

test('broadcast lifts a compatible cell set over the result axes', () => {
  const inputs = `
rates = elementof(cartpow(posreals, [2, 3]))
z = elementof(cartpow(complexes, 3))
`;
  assert.equal(vsOf(inputs + 'x = exp.(rates)', 'x'), '(cartpow (cartpow posreals 3) 2)');
  assert.equal(vsOf(inputs + 'x ~ Exponential.(rates)', 'x'), '(cartpow (cartpow nonnegreals 3) 2)');
  assert.equal(vsOf('x = broadcast(exp, 1.0)', 'x'), 'posreals');
  assert.equal(vsOf(inputs + 'x = broadcast(exp, x = z)', 'x'), '(cartpow complexes 3)');
  assert.equal(vsOf(inputs + 'x = exp.(z)', 'x'), '(cartpow complexes 3)');
  assert.equal(vsOf('x = exp(complex(1.0, 2.0))', 'x'), 'complexes');
});

test('broadcast keeps the vector event length separate from the batch length', () => {
  const src = `a = [[1.0,1.0,1.0],[2.0,2.0,2.0]]
K(r) = Dirichlet(alpha = r)
L = K
`;
  assert.equal(vsOf(src + 'x = Dirichlet([1.0,1.0,1.0])', 'x'), '(stdsimplex 3)');
  for (const call of ['Dirichlet.(a)', 'broadcast(Dirichlet, alpha = a)',
    'broadcast(r -> Dirichlet(r), a)', 'K.(a)', 'L.(a)']) {
    const r = processSource(src + 'x ~ ' + call);
    const meta = r.loweredModule.bindings.get('x').rhs.meta;
    assert.deepEqual(meta.type.elem.shape, [3], call);
    assert.equal(VS.toSexpr(meta.valueset), '(cartpow (stdsimplex 3) 2)', call);
  }
  assert.equal(vsOf('n = elementof(posintegers)\na = elementof(cartpow(cartpow(posreals,n),2))\nx = Dirichlet.(a)', 'x'),
    '(cartpow (stdsimplex %dynamic) 2)');
  assert.equal(vsOf('x = Multinomial.([1,2],[[0.2,0.3,0.5],[0.2,0.3,0.5]])', 'x'),
    '(cartpow (cartpow nonnegintegers 3) 2)');
});

test('a posterior keeps the named support of its broadcast prior', () => {
  for (const law of ['Exponential.([1.0,2.0])', 'broadcast(r -> Exponential(r), [1.0,2.0])']) {
    const r = processSource(`s ~ ${law}
y ~ Normal.(0.0, s)
prior = lawof(record(s = s))
L = likelihoodof(kernelof(record(y = y), s = s), record(y = [0.1,-0.5]))
posterior = bayesupdate(L, prior)`);
    const out = require('../pir-sexpr.ts').toSexpr(r.loweredModule, { meta: true });
    for (const [name, op] of [['prior', 'lawof'], ['posterior', 'bayesupdate']]) {
      const set = r.loweredModule.bindings.get(name).rhs.meta.valueset;
      assert.equal(VS.toSexpr(set), '(cartprod (%field s (cartpow nonnegreals 2)))', name);
      assert.ok(out.includes(`${VS.toSexpr(set)}) (${op} `), name);
    }
  }
});

test('a standard module distribution has the same support in each cell', () => {
  const src = 'hep = standard_module("particle-physics", "0.1")\n';
  assert.equal(vsOf(src + 'x = hep.ContinuedPoisson(2.0)', 'x'), 'nonnegreals');
  for (const head of ['hep.ContinuedPoisson', 'r -> hep.ContinuedPoisson(r)']) {
    assert.equal(vsOf(src + `x = broadcast(${head}, [2.0,3.0])`, 'x'), '(cartpow nonnegreals 2)');
  }
});
