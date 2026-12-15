'use strict';

// =====================================================================
// Standard-module registry (spec §09)
// =====================================================================
//
// `standard_module(name, compat)` in surface FlatPPL resolves to a
// registry of engine-provided synthetic modules. Unlike `load_module`,
// which compiles user-authored `.flatppl` text, a standard module is
// implemented in JS — its bindings are engine functions exposed through
// a synthetic LoweredModule-shaped descriptor.
//
// Architectural decisions (TODO-flatppl-js.md "Multi-file models",
// locked 2026-05-10):
//   - Standard modules are engine-provided. The standard-module
//     category exists for capabilities that need engine support
//     (performance, primitives not expressible in base FlatPPL).
//   - Each entry is indexed by (name, version). Requests use the same
//     compatibility ranges as `flatppl_compat` (§04).
//
// This file lands the REGISTRY SKELETON. Initial registry is empty;
// each standard module is added in its own follow-up commit (see TODO
// §09 — particle-physics, regression, ext-linear-algebra,
// special-functions, polynomials, distances).

// One entry per registered (name, compat) pair.
//
//   name        — module identifier (e.g. 'particle-physics')
//   compat      — version compat string (e.g. '0.1')
//   bindings    — Map<binding-name, BindingDescriptor>
//                 where BindingDescriptor is:
//                   { kind: 'function', impl: (...args) => any, sig?: Signature }
//                   { kind: 'distribution', /* TBD: spec for distribution refs */ }
//                   { kind: 'value', value: any }
//                 The classifier exposes the binding name through the
//                 standard-module's `get_field` access; runtime
//                 dispatch reads the descriptor's `impl`.
interface StandardModuleEntry {
  name: string;
  compat: string;
  bindings: Map<string, BindingDescriptor>;
  /** Members that are REGISTRY-resident distributions, not descriptors. */
  distributions?: ReadonlySet<string>;
  /** Spec §09 members of this module that this engine does not implement. */
  unimplemented?: ReadonlySet<string>;
}

interface BindingDescriptor {
  kind: 'function' | 'distribution' | 'value';
  /** For 'function': the JS callable. Surface form `mod.foo(args)`
   *  dispatches through this. */
  impl?: (...args: any[]) => any;
  /** For 'value': a precomputed JS value (number / Value / record). */
  value?: any;
  /** Optional type signature in the engine's types.ts SIGNATURE_FACTORIES
   *  shape. When omitted, typeinfer falls back to `deferred`. */
  sig?: any;
  /** Real-input result specialization, retaining real matrix consumers when
   * the function also admits complex inputs. Argument validation uses sig. */
  realResult?: any;
  /** Internal density-kernel name for a standard-module measure constructor. */
  op?: string;
}

// The registry. Indexed by `${name}@${compat}`, where the entry holds a version.
const _REGISTRY = new Map<string, StandardModuleEntry>();

/** §04 module metadata accepts fixed string bindings, just as load_module
 * does. Resolve aliases once before lowering and runtime registry extraction. */
function canonicalizeStandardModuleArgs(ast: any): void {
  const strings = require('./bundle-deps.ts').fixedStringAliases(ast);
  // analyze's qualifyBoundCalls already maps explicit base calls to bare
  // builtin heads, and shadowed calls to self heads. Preserve that decision.
  for (const statement of ast.body) {
    const call = statement.value;
    const head = call?.callee;
    if (call?.type !== 'CallExpr' || head?.type !== 'Identifier' || head.name !== 'standard_module') continue;
    call.args = call.args.map((arg: any) => arg.type === 'Identifier' && typeof strings[arg.name] === 'string'
      ? { type: 'StringLiteral', value: strings[arg.name], loc: arg.loc } : arg);
  }
}

/** §04 compatibility components. Use the same unsigned bounds as Rust. */
function versionParts(text: string): bigint[] | null {
  const parts = text.replace(/^\p{White_Space}+|\p{White_Space}+$/gu, '').split('.');
  if (parts.length > 3 || parts.some(part => !part || /[^0-9]/.test(part))) return null;
  const numbers = parts.map(part => BigInt(part));
  return numbers.some(part => part > 0xffffffffffffffffn) ? null : numbers;
}

/** §04 caret ranges start at the requested version and hold its breaking prefix. */
function matchesVersion(version: bigint[], range: bigint[]): boolean {
  const [major, minor = 0n, patch = 0n] = version;
  const [minMajor, minMinor = 0n, minPatch = 0n] = range;
  if (major !== minMajor || minor < minMinor || (minor === minMinor && patch < minPatch)) return false;
  if (minMajor !== 0n || range.length === 1) return true;
  return minor === minMinor && (minMinor !== 0n || range.length === 2 || patch === minPatch);
}

/** Look up a standard module by name and a union of §04 compatibility ranges. */
function lookupStandardModule(name: string, compat: string): StandardModuleEntry | null {
  if (typeof compat !== 'string') return null;
  const exact = _REGISTRY.get(`${name}@${compat}`);
  if (exact) return exact;
  const ranges = compat.split(',').map(versionParts);
  if (ranges.some(range => range === null)) return null;
  for (const entry of _REGISTRY.values()) {
    if (entry.name !== name) continue;
    const version = versionParts(entry.compat);
    if (version && ranges.some(range => range && matchesVersion(version, range))) return entry;
  }
  return null;
}

/** Resolve a qualified §09 binding, following local callable aliases. */
function standardModuleBinding(call: any, bindings: any, irField: string): BindingDescriptor | null {
  return standardModuleMember(call, bindings, irField)?.descriptor ?? null;
}

function standardModuleMember(call: any, bindings: any, irField: string) {
  let target = call?.target;
  const seen = new Set<string>();
  while (target?.ns === 'self' && !seen.has(target.name)) {
    seen.add(target.name);
    const rhs = bindings.get(target.name)?.[irField];
    if (rhs?.kind !== 'ref') return null;
    target = rhs;
  }
  if (call?.kind !== 'call' || !target || target.ns === 'self') return null;
  const module = bindings.get(target.ns)?.[irField];
  if (module?.op !== 'standard_module') return null;
  const entry = lookupStandardModule(module.args?.[0]?.value, module.args?.[1]?.value);
  const descriptor = entry?.bindings.get(target.name);
  return descriptor && entry ? { module: entry.name, name: target.name, descriptor } : null;
}

/**
 * Alias → the REGISTRY distributions its `standard_module(name, compat)`
 * provides, read off the source AST so the lowerer can tell a module
 * distribution call (`hepphys.ContinuedPoisson(3.0)`, a measure) from a
 * module function call (a value).
 */
function moduleDistributionsOf(bindings: Map<string, any>): Map<string, ReadonlySet<string>> {
  const out = new Map<string, ReadonlySet<string>>();
  for (const [name, b] of bindings) {
    const v = b && (b.effectiveValue || b.node?.value);
    if (v?.type !== 'CallExpr' || v.callee?.name !== 'standard_module') continue;
    const [n, c] = (v.args || []).map((a: any) => a?.value);
    const entry = typeof n === 'string' && typeof c === 'string' ? lookupStandardModule(n, c) : null;
    if (entry?.distributions) out.set(name, entry.distributions);
  }
  return out;
}

/**
 * Register a standard module. Called once at engine boot per module;
 * subsequent calls for the same (name, compat) replace the previous
 * entry (useful for tests).
 */
function registerStandardModule(entry: StandardModuleEntry): void {
  const key = `${entry.name}@${entry.compat}`;
  _REGISTRY.set(key, entry);
}

/**
 * List all registered standard modules. Used by the viewer's module
 * navigator and by introspection tests.
 */
function listStandardModules(): Array<{ name: string; compat: string }> {
  const out: Array<{ name: string; compat: string }> = [];
  for (const entry of _REGISTRY.values()) {
    out.push({ name: entry.name, compat: entry.compat });
  }
  return out;
}

/**
 * Test-only: clear all registered modules. Used by test setup to
 * avoid cross-test pollution.
 */
function _clearStandardModules(): void {
  _REGISTRY.clear();
}

// =====================================================================
// Built-in standard-module registrations
// =====================================================================
//
// Each standard module is registered as one entry below. Adding a new
// binding to a module: extend that module's `bindings` map. Adding a
// new module: copy a `_register*` function and call it from
// `_registerBuiltinStandardModules`.
//
// Conventions:
//   - Signatures use the engine's types.ts factories (funcType,
//     kernelType, scalar(...)).
//   - Functions take their arguments in the SAME ORDER as
//     sig.inputs — the standard-module dispatcher matches actual
//     kwargs / positional args to that order before invoking.
//   - Complex-valued functions return `{re, im}` JS objects matching
//     sampler-complex.ts's scalar convention.

const T = require('./types.ts');

// --- polynomials ------------------------------------------------------
//
// `chebyshev(n, x)` — Chebyshev polynomial of the first kind T_n(x),
// computed via the three-term recurrence
//
//   T_0(x) = 1,   T_1(x) = x,   T_n(x) = 2x · T_{n-1}(x) − T_{n-2}(x).
//
// Numerically stable for moderate n (no fast cancellation for typical
// inputs); for very large n / |x| > 1 the recurrence is still well-
// conditioned for T_n itself (it's bounded by 1 inside [-1, 1] and
// grows polynomially outside). spec §09 polynomials module.

function _chebyshev(n: number, x: number): number {
  if (!Number.isFinite(n) || !Number.isInteger(n) || n < 0) {
    throw new Error('chebyshev: n must be a non-negative integer (got ' + n + ')');
  }
  if (n === 0) return 1;
  if (n === 1) return x;
  let prev = 1, cur = x;
  for (let k = 2; k <= n; k++) {
    const next = 2 * x * cur - prev;
    prev = cur;
    cur = next;
  }
  return cur;
}

// `legendre(n, x)` — Legendre polynomial P_n(x), three-term recurrence
//
//   P_0 = 1,  P_1 = x,  n·P_n = (2n−1)·x·P_{n−1} − (n−1)·P_{n−2}.
//
// (spec §09; oracle: matches the explicit closed forms P_2=(3x²−1)/2,
// P_3=(5x³−3x)/2, P_4=(35x⁴−30x²+3)/8 to machine precision.)
function _legendre(n: number, x: number): number {
  if (!Number.isFinite(n) || !Number.isInteger(n) || n < 0) {
    throw new Error('legendre: n must be a non-negative integer (got ' + n + ')');
  }
  if (n === 0) return 1;
  if (n === 1) return x;
  let prev = 1, cur = x;
  for (let k = 2; k <= n; k++) {
    const next = ((2 * k - 1) * x * cur - (k - 1) * prev) / k;
    prev = cur;
    cur = next;
  }
  return cur;
}

// `hermite(n, x)` — physicist's Hermite polynomial H_n(x) (spec §09
// names the physicist's variant explicitly), three-term recurrence
//
//   H_0 = 1,  H_1 = 2x,  H_n = 2x·H_{n−1} − 2(n−1)·H_{n−2}.
//
// (oracle: matches H_2=4x²−2, H_3=8x³−12x, H_4=16x⁴−48x²+12.)
function _hermite(n: number, x: number): number {
  if (!Number.isFinite(n) || !Number.isInteger(n) || n < 0) {
    throw new Error('hermite: n must be a non-negative integer (got ' + n + ')');
  }
  if (n === 0) return 1;
  if (n === 1) return 2 * x;
  let prev = 1, cur = 2 * x;
  for (let k = 2; k <= n; k++) {
    const next = 2 * x * cur - 2 * (k - 1) * prev;
    prev = cur;
    cur = next;
  }
  return cur;
}

// `laguerre(n, x)` — Laguerre polynomial L_n(x), three-term recurrence
//
//   L_0 = 1,  L_1 = 1−x,  n·L_n = (2n−1−x)·L_{n−1} − (n−1)·L_{n−2}.
//
// (oracle: matches L_2=(x²−4x+2)/2, L_3=(−x³+9x²−18x+6)/6.)
function _laguerre(n: number, x: number): number {
  if (!Number.isFinite(n) || !Number.isInteger(n) || n < 0) {
    throw new Error('laguerre: n must be a non-negative integer (got ' + n + ')');
  }
  if (n === 0) return 1;
  if (n === 1) return 1 - x;
  let prev = 1, cur = 1 - x;
  for (let k = 2; k <= n; k++) {
    const next = ((2 * k - 1 - x) * cur - (k - 1) * prev) / k;
    prev = cur;
    cur = next;
  }
  return cur;
}

function _registerPolynomials() {
  const bindings = new Map<string, BindingDescriptor>();
  const polySig = () => T.funcType(
    [{ name: 'n', type: T.INTEGER }, { name: 'x', type: T.REAL }],
    T.REAL,
  );
  bindings.set('chebyshev', { kind: 'function', sig: polySig(), impl: _chebyshev });
  bindings.set('legendre',  { kind: 'function', sig: polySig(), impl: _legendre });
  bindings.set('hermite',   { kind: 'function', sig: polySig(), impl: _hermite });
  bindings.set('laguerre',  { kind: 'function', sig: polySig(), impl: _laguerre });
  registerStandardModule({
    name: 'polynomials',
    compat: '0.1',
    bindings,
  });
}

// --- particle-physics -------------------------------------------------
//
// `resonance_breitwigner(sigma, m, width, ma, mb, l, d)` — complex-
// valued relativistic Breit-Wigner amplitude with a mass-dependent
// width for a two-body decay R → a b with orbital angular momentum
// l, per spec §09 particle-physics module + Section 50 of Navas et al.
// (2024).
//
// Definition:
//   BW(σ) = 1 / (m² − σ − i · m · Γ(σ))
//
// with mass-dependent width
//   Γ(σ) = Γ · (m/√σ) · (p(σ)/p_0) · (F_l(p(σ)) / F_l(p_0))²
//
// where p(σ) is the breakup momentum, F_l is the Blatt-Weisskopf
// barrier factor, and p_0 = p(m²). F_l² = z^l / χ_l(z) with z = (d·p)²
// (spec §09 `blatt_weisskopf`), so the squared ratio carries the
// numerator (p/p_0)^{2l}: Γ(σ) ∝ (p/p_0)^{2l+1}, as in the PDG review
// "Resonances". Auxiliary helpers below.

// Källén function λ(x, y, z) = x² + y² + z² − 2xy − 2yz − 2xz.
function _kaellen(x: number, y: number, z: number): number {
  return x * x + y * y + z * z - 2 * (x * y + y * z + x * z);
}

// Breakup momentum p(σ) for R → a b at invariant mass-squared σ. For
// σ above threshold (σ ≥ (ma + mb)²) the momentum is real-positive;
// below threshold it's analytically continued (the engine returns the
// real magnitude; sub-threshold behaviour is not load-bearing for the
// canonical-mass-region resonance peak the function represents).
function _breakupMomentum(sigma: number, ma: number, mb: number): number {
  const lam = _kaellen(sigma, ma * ma, mb * mb);
  // Sub-threshold: clamp to zero (the BW form's denominator stays
  // finite via the iΓ imaginary part).
  if (lam <= 0) return 0;
  return Math.sqrt(lam) / (2 * Math.sqrt(sigma));
}

// Barrier polynomials χ_ℓ(z), ascending in z, for ℓ = 0..7 (spec §09
// `blatt_weisskopf`): χ_ℓ(z) = z^{ℓ+1} (j_ℓ(√z)² + y_ℓ(√z)²). Each row
// follows the closed form x²(j_ℓ² + y_ℓ²) = Σ_k (2ℓ−k)!(2ℓ−2k)! /
// (k!((ℓ−k)!)²) (2x)^{2k−2ℓ}, checked exactly in the tests.
const _BARRIER_CHI: number[][] = [
  [1],
  [1, 1],
  [9, 3, 1],
  [225, 45, 6, 1],
  [11025, 1575, 135, 10, 1],
  [893025, 99225, 6300, 315, 15, 1],
  [108056025, 9823275, 496125, 18900, 630, 21, 1],
  [18261468225, 1404728325, 58939650, 1819125, 47250, 1134, 28, 1],
];

// Blatt-Weisskopf 1/χ_ℓ(z) in the dimensionless variable z = (p · d)²,
// the F_ℓ² factor without its z^ℓ numerator (the caller supplies it).
// The spec defines ℓ = 0..7; any other ℓ throws.
function _blattWeisskopfSquared(l: number, pd2: number): number {
  const chi = _BARRIER_CHI[l];
  if (chi === undefined) {
    throw new Error('resonance_breitwigner: Blatt-Weisskopf factor for l='
      + l + ' is not defined (spec §09 defines 0..7)');
  }
  let value = chi[chi.length - 1];
  for (let k = chi.length - 2; k >= 0; k--) value = value * pd2 + chi[k];
  return 1 / value;
}

// Small Wigner d-function d^j_{m1 m2}(β) = <j m1| exp(-iβJ_y) |j m2> (spec
// §09, PDG phase convention), taking cos β. The momenta come doubled
// (tj = 2j, tm1 = 2m1, tm2 = 2m2) so half-integer spin stays integral.
// Wigner's alternating sum cancels catastrophically at high spin (relative
// error 1.8e-3 at 2j = 80), so evaluate the Jacobi form instead:
//   d = (-1)^λ √(k! (k+a+b)! / ((k+a)! (k+b)!))
//         · sin(β/2)^a · cos(β/2)^b · P_k^(a,b)(cos β),
// k = min(j±m1, j±m2), a = |m1-m2|, b = 2j-2k-a, λ = m1-m2 when k is j+m2
// or j-m1 and 0 otherwise. P_k comes from the three-term recurrence in its
// degree, which is stable on [-1, 1].
function _wignerdDoubled(name: string, tj: number, tm1: number, tm2: number, cosbeta: number): number {
  if (![tj, tm1, tm2].every(Number.isInteger) || tj < 0
      || Math.abs(tm1) > tj || Math.abs(tm2) > tj
      || (tj - tm1) % 2 !== 0 || (tj - tm2) % 2 !== 0) {
    const doubled = name.endsWith('_doublearg');
    const shown = doubled ? [tj, tm1, tm2] : [tj / 2, tm1 / 2, tm2 / 2];
    const names = doubled ? ['two_j', 'two_m1', 'two_m2'] : ['j', 'm1', 'm2'];
    throw new Error(name + ': ' + names.map((n, i) => n + ' = ' + shown[i]).join(', ')
      + ' is not an angular momentum with |m1|, |m2| <= j and j - m1, j - m2 integers (spec §09)');
  }
  if (!(cosbeta >= -1 && cosbeta <= 1)) return NaN;  // outside interval(-1, 1)
  const jp1 = (tj + tm1) / 2, jm1 = (tj - tm1) / 2;
  const jp2 = (tj + tm2) / 2, jm2 = (tj - tm2) / 2;
  const k = Math.min(jp1, jm1, jp2, jm2);
  const a = Math.abs(tm1 - tm2) / 2;
  const b = tj - 2 * k - a;
  const odd = (k === jp2 || k === jm1) && ((tm1 - tm2) / 2) % 2 !== 0;
  // k! (k+a+b)! / ((k+a)! (k+b)!) as a product of b ratios. It is at most
  // binom(2j, j), about 1e23 at 2j = 80, so it needs no log-gamma.
  let ratio = 1;
  for (let i = 1; i <= b; i++) ratio *= (k + a + i) / (k + i);
  const x = cosbeta;
  let p0 = 1, p1 = k === 0 ? 1 : (a + 1) + (a + b + 2) * (x - 1) / 2;
  for (let n = 2; n <= k; n++) {
    const s = 2 * n + a + b;
    const p2 = ((s - 1) * (s * (s - 2) * x + a * a - b * b) * p1
      - 2 * (n + a - 1) * (n + b - 1) * s * p0) / (2 * n * (n + a + b) * (s - 2));
    p0 = p1; p1 = p2;
  }
  const c = Math.sqrt((1 + cosbeta) / 2), sn = Math.sqrt((1 - cosbeta) / 2);
  const d = Math.sqrt(ratio) * Math.pow(sn, a) * Math.pow(c, b) * p1;
  return odd ? -d : d;
}

// Wigner D = exp(-i(m1 α + m2 γ)) d^j_{m1 m2}(β) (spec §09), doubled momenta.
function _wignerDDoubled(name: string, tj: number, tm1: number, tm2: number,
  alpha: number, cosbeta: number, gamma: number): { re: number; im: number } {
  const d = _wignerdDoubled(name, tj, tm1, tm2, cosbeta);
  const phase = -(tm1 * alpha + tm2 * gamma) / 2;
  return { re: d * Math.cos(phase), im: d * Math.sin(phase) };
}

function _resonanceBreitwigner(
  sigma: number, m: number, width: number,
  ma: number, mb: number, l: number, d: number,
): { re: number; im: number } {
  if (!Number.isFinite(sigma) || sigma <= 0) {
    return { re: NaN, im: NaN };  // outside the support
  }
  const m2 = m * m;
  const p = _breakupMomentum(sigma, ma, mb);
  const p0 = _breakupMomentum(m2, ma, mb);
  // F_l(p)² / F_l(p0)² ratio in the mass-dependent width. The factor
  // d appears squared in pd2; p · d has units of (energy · length).
  const pd2 = (p * d) * (p * d);
  const p0d2 = (p0 * d) * (p0 * d);
  // F_l² = z^l / χ_l(z). `_blattWeisskopfSquared` is the 1/χ_l(z) part only,
  // so the z^l numerator is applied here; dropping it leaves the width wrong
  // for every l ≥ 1.
  const F2  = Math.pow(pd2, l) * _blattWeisskopfSquared(l, pd2);
  const F02 = Math.pow(p0d2, l) * _blattWeisskopfSquared(l, p0d2);
  // Γ(σ) — guard against p0 = 0 (massless daughters at threshold);
  // in the degenerate ℓ=0, ma=mb=0 case Γ(σ) collapses to Γ as the
  // ratios cancel exactly (spec §09 closing note). The reformulation
  // below preserves that limit via `(m/√σ) · (p · F²) / (p0 · F0²)`
  // — the factors cancel when ma=mb=0, l=0.
  const sqrtSigma = Math.sqrt(sigma);
  let gammaSigma: number;
  if (p0 === 0) {
    // Threshold-only resonance — fall back to mass-independent width.
    gammaSigma = width;
  } else {
    gammaSigma = width * (m / sqrtSigma) * (p / p0) * (F2 / F02);
  }
  // BW(σ) = 1 / (m² − σ − i · m · Γ(σ)). Real denominator (m²-σ),
  // imag denominator (−m·Γ). Reciprocal of a complex (a − ib) is
  // (a + ib) / (a² + b²).
  const reDen = m2 - sigma;
  const imDen = -m * gammaSigma;
  const norm = reDen * reDen + imDen * imDen;
  return { re: reDen / norm, im: -imDen / norm };
}

// --- spec-surfaced particle-physics helpers (§09) --------------------
// `kallen` is `_kaellen` directly. The spec's `breakup_momentum(m, ma, mb)`
// takes the invariant mass m (not σ=m²) that `_breakupMomentum` expects, and
// `blatt_weisskopf(l, p, d)` is F_ℓ = √(zˡ/χ_ℓ(z)) with z=(d·p)², whereas
// `_blattWeisskopfSquared` is 1/χ_ℓ(z) (the zˡ numerator is supplied here).
function _breakupMomentumMass(m: number, ma: number, mb: number): number {
  return _breakupMomentum(m * m, ma, mb);
}
function _blattWeisskopf(l: number, p: number, d: number): number {
  const z = (d * p) * (d * p);
  return Math.sqrt(Math.pow(z, l) * _blattWeisskopfSquared(l, z));
}

// --- systematic-interpolation functions (spec §09 hepphys.interp_*) ----
// All share the signature (left, center, right, alpha): anchor outputs at
// alpha = −1, 0, +1, evaluated at alpha. These match the pyhf interpcodes
// (verified against pyhf's interpolators to machine precision):
//   pwlin → code0, pwexp → code1, poly2_lin → code2,
//   poly6_lin → code4p (histosys default), poly6_exp → code4 (normsys default).

function _interpPwlin(left: number, center: number, right: number, alpha: number): number {
  return alpha >= 0 ? center + alpha * (right - center)
                    : center + alpha * (center - left);
}
function _interpPwexp(left: number, center: number, right: number, alpha: number): number {
  // interp_pwlin applied in log-space (requires left, center, right > 0).
  return Math.exp(_interpPwlin(Math.log(left), Math.log(center), Math.log(right), alpha));
}
function _interpPoly2Lin(left: number, center: number, right: number, alpha: number): number {
  const S = (right - left) / 2;
  const A = (right + left) / 2 - center;
  if (alpha > 1) return (center + S + A) + (alpha - 1) * (S + 2 * A);
  if (alpha < -1) return (center - S + A) + (alpha + 1) * (S - 2 * A);
  return center + S * alpha + A * alpha * alpha;
}
// 6th-order interpolation: A⁻¹ (pyhf code4/code4p, α0 = 1) maps the boundary
// vector b to the polynomial coefficients a₁…a₆ for |α| < 1.
const _POLY6_AINV = [
  [15 / 16, -15 / 16, -7 / 16, -7 / 16, 1 / 16, -1 / 16],
  [3 / 2, 3 / 2, -9 / 16, 9 / 16, 1 / 16, 1 / 16],
  [-5 / 8, 5 / 8, 5 / 8, 5 / 8, -1 / 8, 1 / 8],
  [-3 / 2, -3 / 2, 7 / 8, -7 / 8, -1 / 8, -1 / 8],
  [3 / 16, -3 / 16, -3 / 16, -3 / 16, 1 / 16, -1 / 16],
  [1 / 2, 1 / 2, -5 / 16, 5 / 16, 1 / 16, 1 / 16],
];
// pyhf code4: multiplicative factor, polynomial inside [−1,1], EXPONENTIAL
// continuation outside. f(α) = center · I(α) with I built from the ratios.
function _interpPoly6Exp(left: number, center: number, right: number, alpha: number): number {
  const du = right / center, dd = left / center;
  if (alpha >= 1) return center * Math.pow(du, alpha);
  if (alpha <= -1) return center * Math.pow(dd, -alpha);
  const ldu = Math.log(du), ldd = Math.log(dd);
  const b = [du - 1, dd - 1, ldu * du, -ldd * dd, ldu * ldu * du, ldd * ldd * dd];
  let fac = 1;
  for (let i = 0; i < 6; i++) {
    let ci = 0;
    for (let j = 0; j < 6; j++) ci += _POLY6_AINV[i][j] * b[j];
    fac += ci * Math.pow(alpha, i + 1);
  }
  return center * fac;
}
// pyhf code4p: ADDITIVE delta, polynomial inside [−1,1], LINEAR continuation
// outside. f(α) = center + Δ(α).
function _interpPoly6Lin(left: number, center: number, right: number, alpha: number): number {
  const du = right - center, dd = center - left;
  if (alpha > 1) return center + alpha * du;
  if (alpha < -1) return center + alpha * dd;
  const S = 0.5 * (du + dd), A = 0.0625 * (du - dd);
  const a2 = alpha * alpha;
  return center + alpha * S + A * (3 * a2 * a2 * a2 - 10 * a2 * a2 + 15 * a2);
}

// The interp functions are scalar in the spec §09 signature, but HistFactory
// applies them to PER-BIN histogram vectors (spec §12 histosys: vector
// anchors, scalar α). Wrap the scalar core so a Value/array anchor broadcasts
// elementwise (scalar args broadcast across bins), returning a Value vector;
// all-scalar calls (normsys: scalar lo/hi factors) stay scalar.
const _valueLib = require('./value.ts');
function _interpElementwise(
  core: (l: number, c: number, r: number, a: number) => number,
): (l: any, c: any, r: any, a: any) => any {
  const asArr = (x: any): number[] | null =>
    _valueLib.isValue(x) ? Array.from(x.data as Float64Array)
      : (Array.isArray(x) ? x : null);
  return (left, center, right, alpha) => {
    const aL = asArr(left), aC = asArr(center), aR = asArr(right), aA = asArr(alpha);
    if (!aL && !aC && !aR && !aA) return core(left, center, right, alpha);
    const n = (aL || aC || aR || aA)!.length;
    const el = (x: any, xa: number[] | null, i: number) => (xa ? xa[i] : x);
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      out[i] = core(el(left, aL, i), el(center, aC, i), el(right, aR, i), el(alpha, aA, i));
    }
    return _valueLib.vector(out);
  };
}

function _registerParticlePhysics() {
  const bindings = new Map<string, BindingDescriptor>();
  const interpSig = T.funcType(
    [{ name: 'left', type: T.REAL }, { name: 'center', type: T.REAL },
     { name: 'right', type: T.REAL }, { name: 'alpha', type: T.REAL }],
    T.REAL,
  );
  for (const [name, impl] of [
    ['interp_pwlin', _interpPwlin],
    ['interp_pwexp', _interpPwexp],
    ['interp_poly2_lin', _interpPoly2Lin],
    ['interp_poly6_lin', _interpPoly6Lin],
    ['interp_poly6_exp', _interpPoly6Exp],
  ] as Array<[string, (l: number, c: number, r: number, a: number) => number]>) {
    bindings.set(name, { kind: 'function', sig: interpSig, impl: _interpElementwise(impl) });
  }
  bindings.set('resonance_breitwigner', {
    kind: 'function',
    sig: T.funcType(
      [
        { name: 'sigma', type: T.REAL },
        { name: 'm',     type: T.REAL },
        { name: 'width', type: T.REAL },
        { name: 'ma',    type: T.REAL },
        { name: 'mb',    type: T.REAL },
        { name: 'l',     type: T.INTEGER },
        { name: 'd',     type: T.REAL },
      ],
      T.COMPLEX,
    ),
    impl: _resonanceBreitwigner,
  });
  bindings.set('kallen', {
    kind: 'function',
    sig: T.funcType(
      [{ name: 'x', type: T.REAL }, { name: 'y', type: T.REAL }, { name: 'z', type: T.REAL }],
      T.REAL,
    ),
    impl: _kaellen,
  });
  bindings.set('breakup_momentum', {
    kind: 'function',
    sig: T.funcType(
      [{ name: 'm', type: T.REAL }, { name: 'ma', type: T.REAL }, { name: 'mb', type: T.REAL }],
      T.REAL,
    ),
    impl: _breakupMomentumMass,
  });
  bindings.set('blatt_weisskopf', {
    kind: 'function',
    sig: T.funcType(
      [{ name: 'l', type: T.INTEGER }, { name: 'p', type: T.REAL }, { name: 'd', type: T.REAL }],
      T.REAL,
    ),
    impl: _blattWeisskopf,
  });
  // Wigner rotation functions (spec §09). The doubled forms take 2j, 2m1, 2m2.
  const dSig = (names: string[]) => T.funcType(
    [...names.map((name) => ({ name, type: T.INTEGER })), { name: 'cosbeta', type: T.REAL }],
    T.REAL);
  const DSig = (names: string[]) => T.funcType(
    [...names.map((name) => ({ name, type: T.INTEGER })), { name: 'alpha', type: T.REAL },
     { name: 'cosbeta', type: T.REAL }, { name: 'gamma', type: T.REAL }],
    T.COMPLEX);
  bindings.set('wignerd', {
    kind: 'function', sig: dSig(['j', 'm1', 'm2']),
    impl: (j: number, m1: number, m2: number, cb: number) =>
      _wignerdDoubled('wignerd', 2 * j, 2 * m1, 2 * m2, cb),
  });
  bindings.set('wignerd_doublearg', {
    kind: 'function', sig: dSig(['two_j', 'two_m1', 'two_m2']),
    impl: (tj: number, tm1: number, tm2: number, cb: number) =>
      _wignerdDoubled('wignerd_doublearg', tj, tm1, tm2, cb),
  });
  bindings.set('wignerD', {
    kind: 'function', sig: DSig(['j', 'm1', 'm2']),
    impl: (j: number, m1: number, m2: number, a: number, cb: number, g: number) =>
      _wignerDDoubled('wignerD', 2 * j, 2 * m1, 2 * m2, a, cb, g),
  });
  bindings.set('wignerD_doublearg', {
    kind: 'function', sig: DSig(['two_j', 'two_m1', 'two_m2']),
    impl: (tj: number, tm1: number, tm2: number, a: number, cb: number, g: number) =>
      _wignerDDoubled('wignerD_doublearg', tj, tm1, tm2, a, cb, g),
  });
  const distributions = require('./builtins.ts').PARTICLE_PHYSICS_DISTRIBUTIONS;
  const parameters = require('./builtins.ts').PARTICLE_PHYSICS_PARAMS;
  for (const name of distributions) {
    bindings.set(name, { kind: 'distribution', op: name,
      sig: T.kernelType(parameters[name].map((name: string) => ({ name, type: T.REAL })), T.measure(T.REAL)) });
  }
  registerStandardModule({
    name: 'particle-physics',
    compat: '0.1',
    bindings,
    distributions,
  });
}

// --- ext-linear-algebra ----------------------------------------------
//
// Matrix factorisations, decompositions, and operations not in `base`.
// Spec §09. Multi-output decompositions return records.
//
// Factor records remain ordinary records. Solvers reuse those factors, while
// rank, least squares, pseudoinversion and conditioning share the economy SVD.

const extLinalg = require('./ext-linalg.ts');

function _registerExtLinearAlgebra() {
  const bindings = new Map<string, BindingDescriptor>();

  // For dynamic-shape matrix args + record returns, the signature uses
  // %dynamic dims and a record-of-matrices result type. The dispatcher
  // doesn't enforce concrete dims today — it threads the args through
  // the impl unchanged. Concrete shape validation happens inside the
  // impl (square-matrix checks, etc.).
  const dynMat = T.array(2, ['%dynamic', '%dynamic'], T.REAL);
  const complexMat = T.array(2, ['%dynamic', '%dynamic'], T.COMPLEX);
  const complexVec = T.array(1, ['%dynamic'], T.COMPLEX);

  bindings.set('lu', {
    kind: 'function',
    sig: T.funcType(
      [{ name: 'A', type: complexMat }],
      T.record({ P: dynMat, L: complexMat, U: complexMat }),
    ),
    realResult: T.record({ P: dynMat, L: dynMat, U: dynMat }),
    impl: extLinalg._lu,
  });

  bindings.set('kron', {
    kind: 'function',
    sig: T.funcType(
      [{ name: 'A', type: complexMat }, { name: 'B', type: complexMat }],
      complexMat,
    ),
    realResult: dynMat,
    impl: extLinalg._kron,
  });

  bindings.set('matexp', {
    kind: 'function',
    sig: T.funcType(
      [{ name: 'A', type: complexMat }],
      complexMat,
    ),
    realResult: dynMat,
    impl: extLinalg._matexp,
  });

  // Cutoffs share one SVD rule: s>max(atol,rtol*smax), with -1
  // selecting max(m,n)*epsilon. RHS rank is refined at ordinary call sites.
  const dynVec = T.array(1, ['%dynamic'], T.REAL);
  const cutoffs = [
    { name: 'rtol', type: T.REAL },
    { name: 'atol', type: T.REAL },
  ];
  bindings.set('lstsq', {
    kind: 'function',
    sig: { ...T.funcType(
      [{ name: 'A', type: complexMat }, { name: 'b', type: T.any() }, ...cutoffs], complexVec,
    ), rhsResult: { input: 'b', rowsFrom: 'A', axis: 1 } },
    realResult: dynVec,
    impl: extLinalg._lstsq,
  });

  const solves = require('./ext-linalg-solves.ts');
  bindings.set('solve_triangular', {
    kind: 'function',
    sig: { ...T.funcType([
      { name: 'A', type: complexMat }, { name: 'b', type: T.any() },
      { name: 'lower', type: T.BOOLEAN, fixed: true },
      { name: 'unit_diagonal', type: T.BOOLEAN, fixed: true },
    ], complexVec), rhsResult: { input: 'b' } },
    realResult: dynVec,
    impl: solves.solveTriangular,
  });
  bindings.set('lu_solve', {
    kind: 'function',
    sig: { ...T.funcType([
      { name: 'factors', type: T.record({ P: dynMat, L: complexMat, U: complexMat }) },
      { name: 'b', type: T.any() },
    ], complexVec), rhsResult: { input: 'b' } },
    realResult: dynVec,
    impl: solves.luSolve,
  });
  bindings.set('cholesky_solve', {
    kind: 'function',
    sig: { ...T.funcType([
      { name: 'L', type: complexMat }, { name: 'b', type: T.any() },
    ], complexVec), rhsResult: { input: 'b' } },
    realResult: dynVec,
    impl: solves.choleskySolve,
  });
  bindings.set('eigh', {
    kind: 'function',
    sig: T.funcType([{ name: 'A', type: complexMat }], T.record({ values: dynVec, vectors: complexMat })),
    realResult: T.record({ values: dynVec, vectors: dynMat }),
    impl: extLinalg._eigh,
  });
  bindings.set('eigvalsh', {
    kind: 'function',
    sig: T.funcType([{ name: 'A', type: complexMat }], dynVec),
    impl: extLinalg._eigvalsh,
  });
  bindings.set('pinv', {
    kind: 'function',
    sig: T.funcType([{ name: 'A', type: complexMat }, ...cutoffs], complexMat),
    realResult: dynMat,
    impl: extLinalg._pinv,
  });
  bindings.set('cond', {
    kind: 'function',
    sig: T.funcType([{ name: 'A', type: complexMat }], T.REAL),
    impl: extLinalg._cond,
  });

  // Real matrices can have complex spectra, so the eigen result uses a
  // conservative complex codomain. Columns are normalized right eigenvectors.
  bindings.set('eigen', {
    kind: 'function',
    sig: T.funcType(
      [{ name: 'A', type: complexMat }],
      T.record({ values: complexVec, vectors: complexMat }),
    ),
    impl: extLinalg._eigen,
  });

  // eigmax(A) / eigmin(A): defined when every eigenvalue is real.
  bindings.set('eigmax', {
    kind: 'function',
    sig: T.funcType([{ name: 'A', type: complexMat }], T.REAL),
    impl: extLinalg._eigmax,
  });
  bindings.set('eigmin', {
    kind: 'function',
    sig: T.funcType([{ name: 'A', type: complexMat }], T.REAL),
    impl: extLinalg._eigmin,
  });

  // Economy SVD, r=min(m,n): U(m×r), S(r), V(n×r), A=U diag(S) Vᴴ.
  bindings.set('svd', {
    kind: 'function',
    sig: T.funcType(
      [{ name: 'A', type: complexMat }],
      T.record({ U: complexMat, S: dynVec, V: complexMat }),
    ),
    realResult: T.record({ U: dynMat, S: dynVec, V: dynMat }),
    impl: extLinalg._svd,
  });

  // Numerical rank uses the same singular value cutoffs as pinv and lstsq.
  bindings.set('rank', {
    kind: 'function',
    sig: T.funcType([{ name: 'A', type: complexMat }, ...cutoffs], T.INTEGER),
    impl: extLinalg._rank,
  });

  registerStandardModule({
    name: 'ext-linear-algebra',
    compat: '0.1',
    bindings,
  });
}

// --- special-functions ----------------------------------------------
//
// Spec §09. Bessel J/I may have a complex principal value for negative real
// arguments and noninteger order. The other members return real values.

const _erf = require('@stdlib/math-base-special-erf');
// erfc keeps its own implementation: 1 - erf(x) cancels to 0 in the upper tail.
const _erfc = require('@stdlib/math-base-special-erfc');
// erfcx(x) = exp(x²)·erfc(x) stays finite where erfc underflows.
const _erfcx = require('@stdlib/math-base-special-erfcx');
const _digamma = require('@stdlib/math-base-special-digamma');
const _polygamma = require('@stdlib/math-base-special-polygamma');

function _registerSpecialFunctions() {
  const bindings = new Map<string, BindingDescriptor>();
  const unarySig = () => T.funcType([{ name: 'x', type: T.REAL }], T.REAL);
  bindings.set('erf',  { kind: 'function', sig: unarySig(), impl: _erf });
  bindings.set('erfc', { kind: 'function', sig: unarySig(), impl: _erfc });
  bindings.set('erfcx', { kind: 'function', sig: unarySig(), impl: _erfcx });
  bindings.set('digamma', { kind: 'function', sig: unarySig(), impl: _digamma });
  bindings.set('polygamma', {
    kind: 'function',
    sig: T.funcType([{ name: 'n', type: T.INTEGER }, { name: 'x', type: T.REAL }], T.REAL),
    impl: _polygamma,
  });
  const bessel = require('./bessel-real-order.ts');
  for (const [name, impl, result] of [
    ['bessel_j', bessel.besselJ, T.COMPLEX], ['bessel_y', bessel.besselY, T.REAL],
    ['bessel_i', bessel.besselI, T.COMPLEX], ['bessel_k', bessel.besselK, T.REAL],
    ['bessel_j_grad_v', bessel.besselJGradV, T.COMPLEX], ['bessel_y_grad_v', bessel.besselYGradV, T.REAL],
    ['bessel_i_grad_v', bessel.besselIGradV, T.COMPLEX], ['bessel_k_grad_v', bessel.besselKGradV, T.REAL],
  ]) bindings.set(name, { kind: 'function', impl: result === T.COMPLEX
    ? (v: number, z: number) => {
      const value = impl(v, z);
      return typeof value === 'number' ? { re: value, im: 0 } : value;
    } : impl,
    sig: T.funcType([{ name: 'v', type: T.REAL }, { name: 'z', type: T.REAL }], result) });
  bindings.set('airy', { kind: 'function', sig: unarySig(), impl: bessel.airy });
  bindings.set('airy_grad_x', { kind: 'function', sig: unarySig(), impl: bessel.airyGradX });
  // These are exactly the regularized gamma and beta CDFs already used by
  // scalar probability transforms. Keep their numerical implementation shared.
  bindings.set('gammainc', { kind: 'function', sig: T.funcType([
    { name: 'a', type: T.REAL }, { name: 'x', type: T.REAL },
  ], T.REAL), impl: (a: number, x: number) => require('./forward-cdf.ts').cdf('Gamma', x, { shape: a, rate: 1 }) });
  bindings.set('betainc', { kind: 'function', sig: T.funcType([
    { name: 'a', type: T.REAL }, { name: 'b', type: T.REAL }, { name: 'x', type: T.REAL },
  ], T.REAL), impl: (a: number, b: number, x: number) => require('./forward-cdf.ts').cdf('Beta', x, { alpha: a, beta: b }) });
  const extensions = require('./special-functions.ts');
  for (const [name, parameters] of [
    ['gammaincc', ['a', 'x']], ['log_gammainc', ['a', 'x']], ['log_gammaincc', ['a', 'x']],
    ['gammainc_grad_a', ['a', 'x']], ['erfcx_grad_x', ['x']],
    ['betaincc', ['a', 'b', 'x']], ['log_betainc', ['a', 'b', 'x']], ['log_betaincc', ['a', 'b', 'x']],
    ['betainc_grad_a', ['a', 'b', 'x']], ['betainc_grad_b', ['a', 'b', 'x']],
    ['beta', ['a', 'b']], ['logbeta', ['a', 'b']],
    ['bessel_i_scaled', ['v', 'z']], ['bessel_k_scaled', ['v', 'z']],
    ['log_bessel_i', ['v', 'z']], ['log_bessel_k', ['v', 'z']], ['log_ndtr', ['x']],
  ] as Array<[string, string[]]>) bindings.set(name, {
    kind: 'function', impl: extensions[name],
    sig: T.funcType(parameters.map(name => ({ name, type: T.REAL })),
      name === 'bessel_i_scaled' ? T.COMPLEX : T.REAL),
  });
  registerStandardModule({
    name: 'special-functions',
    compat: '0.1',
    bindings,
  });
}

// Engine-startup registration: runs once on module require so the
// registry is populated before typeinfer / orchestrator / sampler
// consult it. Tests that need a clean slate (cross-test isolation)
// call `_clearStandardModules()` and re-register with bespoke
// descriptors via `registerStandardModule` directly.
function _registerBuiltinStandardModules() {
  _registerPolynomials();
  registerStandardModule(require('./standard-distances.ts').distancesModule());
  registerStandardModule(require('./standard-splines.ts').splinesModule());
  _registerParticlePhysics();
  const regression = require('./regression.ts');
  registerStandardModule({ name: 'regression', compat: '0.1',
    bindings: new Map([...regression.NAMES].map((name: string) => {
      const sig = regression.signature(T, name);
      return [name, { kind: 'distribution' as const, op: name,
        sig: T.kernelType(Object.entries(sig.kwargs).map(([name, type]) => ({ name, type })), sig.result) }];
    })), distributions: regression.NAMES });
  registerStandardModule(require('./standard-pyhf.ts').pyhfModule(_interpPoly6Exp, _interpPoly6Lin));
  _registerExtLinearAlgebra();
  _registerSpecialFunctions();
}

_registerBuiltinStandardModules();

module.exports = {
  canonicalizeStandardModuleArgs,
  moduleDistributionsOf,
  lookupStandardModule,
  standardModuleBinding,
  standardModuleMember,
  registerStandardModule,
  listStandardModules,
  _clearStandardModules,
  _registerBuiltinStandardModules,
  // Exported for tests
  _internal: {
    _chebyshev,
    _legendre,
    _hermite,
    _laguerre,
    _resonanceBreitwigner,
    _breakupMomentum,
    _breakupMomentumMass,
    _kaellen,
    _blattWeisskopfSquared,
    _blattWeisskopf,
  },
};
