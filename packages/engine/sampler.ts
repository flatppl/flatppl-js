'use strict';

// Sampler — one-step `rand(state, measure, env)` and analytical `density()`
// for FlatPPL's built-in measure-typed distributions.
//
// =====================================================================
// Where this sits
// =====================================================================
//
// This module is the per-step backend the higher-level sampling
// orchestrator builds on. Its scope:
//
//   1. Take a FlatPIR-JSON measure expression (e.g. `Normal(mu=theta1,
//      sigma=1)`) and an environment binding referenced names to concrete
//      values, plus an RNG state, and produce one sample.
//
//   2. Provide analytical density / quantile information for visualization
//      (histogram + density-curve overlay; quantile-based plot ranges).
//
// What it deliberately *doesn't* do (yet, or ever):
//
//   - Walk dependency graphs / decide what to sample first. That's the
//     orchestrator's job, in a higher-level module that consumes this one.
//   - Cache samples. Cache lives in the orchestrator (signature-keyed).
//   - Handle posterior measures (`bayesupdate`, function-weighted
//     `weighted`, multivariate truncation). Per the FlatPPL spec, `rand`
//     refuses these. The sampler returns `Unsampleable` for them; the
//     v1.5 importance-sampling path is added separately.
//
// =====================================================================
// Architecture
// =====================================================================
//
// We use stdlib for both the analytical side (PDF, CDF, quantile, mean,
// variance) and the per-distribution sampling formulas (Box–Muller for
// Normal, ITS for Exponential, Marsaglia–Tsang for Gamma, …). Sampling
// is wired through stdlib's `prng` option, which expects a
// `() → [0, 1)`-returning closure. We bridge our pure-functional Philox
// (state in, value out, new state out) to that stateful interface via a
// small adapter that mutates internally and exposes `getState()` so the
// caller can read the trailing state when sampling completes.
//
// Why use stdlib rather than rolling our own:
//
//   - Saves writing and verifying ~15 distribution-sampler implementations.
//   - Density / quantile / variance / etc. come for free from the same
//     packages — the visualizer needs all of them.
//   - stdlib is well-tested, broadly used, and stays maintained.
//
// Cost: pulling stdlib into the engine package adds ~1 MB to the bundle
// and complicates state ownership (stdlib's `prng` holds onto a closure
// that mutates its captured Philox state). We accept this for v1; if
// bundle size becomes a real issue we can swap stdlib out for hand-rolled
// implementations distribution by distribution behind the same registry
// interface.
//
// =====================================================================
// Distribution registry
// =====================================================================
//
// Per FlatPPL spec, distributions take parameters with specific names.
// stdlib uses partly different conventions (Exponential's rate is called
// `lambda`, Gamma's params are alpha/beta, …). We map at the registry
// boundary — the IR keeps the spec names, the sampler's stdlib calls use
// the translated names. See `PARAM_TRANSLATION` below for the full table.

import type { IRNode } from './engine-types';

const rng = require('./rng.ts');
const types = require('./types.ts');
const valueLib = require('./value.ts');
const paramDomains = require('./param-domains.ts');
const valueOps = require('./value-ops.ts');
const perfConfig = require('./perf-config.ts');

// Math special functions from stdlib for the gamma / loggamma /
// probit / invprobit op handlers in ARITH_OPS below. The bulk of
// stdlib (per-distribution Ctor + randFn + logpdfFn) moved to
// sampler-registry.ts in the §17 module split.
const stdlibGamma    = require('@stdlib/math-base-special-gamma');
const stdlibGammaln  = require('@stdlib/math-base-special-gammaln');
const stdlibErfc     = require('@stdlib/math-base-special-erfc');
const stdlibErfcinv  = require('@stdlib/math-base-special-erfcinv');

// Distribution registry — the REGISTRY catalog plus dispatch helpers
// (lookupDistribution, resolveParams, regionBoundsFromIR), the Philox
// PRNG bridge, and the support-bounds normaliser, all hoisted to
// sampler-registry.ts so standard modules can add distributions
// without touching the evaluator core here.
const registry = require('./sampler-registry.ts');

const VECTOR_SET_OPS = new Set(['stdsimplex', 'ordered', 'zerosum']);

// Membership in a §03 vector set, shared by `in`, reference densities and
// truncate. The affine equations still apply under the free-coordinate
// reference measure. Allow summation/chart roundoff scaled to the coordinates;
// a fixed absolute tolerance would accept small but wholly non-zero vectors.
function inVectorSet(x: ArrayLike<number>, set: string): boolean {
  for (let i = 0; i < x.length; i++) if (Number.isNaN(+x[i])) return false;
  if (set === 'stdsimplex') {
    for (let i = 0; i < x.length; i++) if (!(+x[i] >= 0)) return false;
  } else if (set === 'ordered') {
    for (let i = 1; i < x.length; i++) if (!(+x[i] > +x[i - 1])) return false;
  }
  if (set === 'stdsimplex' || set === 'zerosum') {
    let sum = 0, magnitude = 0;
    for (let i = 0; i < x.length; i++) {
      sum += +x[i];
      magnitude += Math.abs(+x[i]);
    }
    const target = set === 'stdsimplex' ? 1 : 0;
    return valueLib.withinRoundoff(sum, target, x.length, Math.max(magnitude, target));
  }
  return true;
}
const {
  REGISTRY,
  isKnownDistribution,
  listDistributions,
  lookupDistribution,
  resolveParams,
  resolveParamsN,
  hasRandNFn,
  regionBoundsFromIR,
  makePhiloxPrngAdapter,
  makeBulkUniformPrngAdapter,
  readSupport,
} = registry;

// Unified op-declaration registry + dispatcher (engine-concepts §18).
// Phase 2: declared ops route through `opsModule.dispatch` instead of
// `ARITH_OPS[op](...)` at evaluateCall time. The ARITH_OPS entries
// remain for ops that haven't migrated yet; the conformance suite
// (test/ops-conformance.test.ts) pins both paths to agree. Migration
// finishes when no op's ARITH_OPS entry is needed any more.
const opsModule = require('./ops.ts');
require('./ops-declarations.ts');     // side-effect: trigger op registrations
// Only sampling consumes the retained logarithmic parameter. The public
// parameter resolver and density primitives keep their declared arities.
function resolveSamplingParams(measureIR: any, entry: any, env: any) {
  const params = resolveParams(measureIR, entry, env);
  if (measureIR.op === 'NegativeBinomial') {
    const beta = measureIR.kwargs?.beta || measureIR.args?.[1];
    if (beta?.exponentialTiltLogInverseFailure) {
      const tail = +evaluateExpr(beta.args[0].args[0], env);
      if (tail > Math.log(Number.MAX_VALUE)) params.push(tail);
    }
  } else if (measureIR.op === 'NegativeBinomial2') {
    let mu = measureIR.kwargs?.mu || measureIR.args?.[0];
    while (mu?.op === 'checked') mu = mu.args[0];
    if (mu?.exponentialTiltLogMean && (!Number.isFinite(params[1]/params[0]) || params[1]/params[0] === 0)) {
      params.push(+evaluateExpr(mu.args[0].args[0], env));
    }
  }
  return params;
}


/**
 * Sample one value from a built-in measure expression.
 *
 * Pure: returns [value, new_state]. The input `state` is not modified.
 *
 * `measureIR` is a FlatPIR-JSON call node (kind: 'call', op: <name>, ...).
 * `env` resolves any references inside parameter expressions to concrete
 * numeric values.
 *
 * Throws if `measureIR.op` is not a known distribution. Callers should
 * check `isKnownDistribution(op)` first when they expect non-builtin
 * measures (or use `canSample()`).
 */

function rand(state: any, measureIR: any, env: any) {
  const entry = lookupDistribution(measureIR);
  const params = resolveSamplingParams(measureIR, entry, env);

  // Bridge our pure Philox to stdlib's stateful prng option.
  const prng = makePhiloxPrngAdapter(state);
  const factoryOpts = { prng };
  const sampler = entry.randFn.factory(...params, factoryOpts);

  const value = sampler();
  return [value, prng.getState()];
}

/**
 * Build a reusable sampler closure for `measureIR` with parameters
 * resolved against `env`. Use this when you want to draw N samples
 * from a *fixed-parameter* distribution — building stdlib's factory
 * once and calling its returned function N times is dramatically
 * faster than calling rand() N times (factory creation dominates the
 * per-draw cost; a single `sampler()` call is just one PRNG read +
 * one transform).
 *
 * Returns:
 *   {
 *     draw():    number  — draw one sample, advances internal state
 *     getState(): rng.State — current Philox state for handing back
 *                              to the caller after a batch
 *   }
 *
 * Caller must NOT use this when params depend on per-draw upstreams
 * (e.g. mu = mu_i, sigma = 1) — the factory bakes in the params at
 * construction time. The orchestrator's per-i ref path should keep
 * calling rand() per draw, or rebuild the sampler per chunk.
 */
function makeSampler(state: any, measureIR: any, env: any) {
  const entry = lookupDistribution(measureIR);
  const params = resolveSamplingParams(measureIR, entry, env);
  const prng = makePhiloxPrngAdapter(state);
  const sampler = entry.randFn.factory(...params, { prng });
  return {
    draw: sampler,
    getState: () => prng.getState(),
  };
}

/**
 * Build a sampler whose params are supplied per draw rather than baked
 * in at factory time. This is the per-i-params FALLBACK path: the stdlib
 * factory closure is built ONCE (with only the prng bound), then each
 * `drawWith(env)` call resolves the IR's param expressions against the
 * current env and invokes the closure with those numerics. The randNFn
 * family (Normal/LogNormal/Uniform/Exponential) is folded onto
 * makeBulkSampler's `perI` mode instead; this remains the per-i
 * realisation for everything else (Gamma/Beta/Dirac/… and non-interval
 * Uniforms).
 *
 * Why this matters: stdlib's distribution `factory(...params, opts)`
 * does non-trivial setup work — argument validation, internal
 * lookup-table builds for some discrete dists, etc. When params change
 * per atom, building a fresh factory per draw makes that setup cost
 * dominate (commonly ~10× the actual sampling cost). The
 * `factory(opts)` form returns a closure that accepts params per call,
 * so the setup happens once and per-draw cost collapses to the inner
 * transform + a single evaluateExpr per param.
 *
 * Generic across the whole REGISTRY — no per-distribution code, since
 * every stdlib `random-base-*` module exposes the same dual signature.
 *
 * Returns:
 *   {
 *     drawWith(env): number  — resolve params against `env`, draw one
 *                              sample. Advances internal prng state.
 *     getState():    rng.State — current Philox state for handing back
 *                                to the caller after a batch.
 *   }
 */
function makeParametricSampler(state: any, measureIR: any) {
  const entry = lookupDistribution(measureIR);
  const prng = makePhiloxPrngAdapter(state);
  const sampler = entry.randFn.factory({ prng });
  return {
    drawWith(env: any) {
      const params = resolveSamplingParams(measureIR, entry, env);
      return sampler(...params);
    },
    getState: () => prng.getState(),
  };
}

/**
 * Bulk-sample `n` iid draws from a fixed-parameter distribution in one
 * call (commit 3 of the RNG splitting thread — Option C hybrid).
 *
 * Two paths:
 *
 *   1. If the registry entry exposes `randNFn`, take the explicit
 *      batched path: one `philoxN*` cipher batch + vectorised
 *      transform, no per-atom JS function dispatch. Used for Normal /
 *      LogNormal (Box-Muller — NOT bit-equivalent to scalar randFn)
 *      and Uniform / Exponential (bit-equivalent to scalar randFn).
 *
 *   2. Otherwise fall back to the scalar randFn loop, but feed it
 *      through `makeBulkUniformPrngAdapter` so the Philox cipher
 *      cost is amortized across N draws. Rejection samplers (Gamma,
 *      Beta, …) consume variable uniforms per atom — the adapter
 *      handles that transparently via its on-demand refill.
 *
 * `out` is optional; if provided the caller's Float64Array(n) is
 * reused, avoiding a buffer alloc on the hot path.
 *
 * Returns `{ samples: Float64Array, state: PhiloxState }`. State is
 * threaded back so the caller can continue without losing position.
 *
 * Per-draw-upstream params (per-i kwargs) ARE supported via the optional
 * trailing `perI = { refArrays, count, repeat }` arg: for the randNFn
 * family it resolves each param into a per-atom column (resolveParamsN),
 * atom-major-expands for repeat>1, and runs one philoxN* draw through the
 * SAME per-element transform as the static path — the single batched leaf
 * math (engine-concepts §11, Q2 fold). A non-randNFn dist or a Uniform
 * whose support isn't interval(lo,hi) returns `{ unhandled: true }` so the
 * caller falls back to makeParametricSampler. Omit `perI` for static params.
 */
// Expand a per-atom param column to atom-major length n = count*repeat:
// atom i's value is shared across its `repeat` inner draws, matching the
// output layout out[i*repeat + j] (the iid(M, repeat) per-outer-atom
// fan-out). A scalar column is atom-independent and stays scalar (the
// transform reads it as a stride-0 broadcast — no allocation). When
// repeat === 1 the column is already length count === n, so it's
// returned unchanged.
function _expandPerAtomColumn(col: any, count: number, repeat: number): any {
  if (typeof col === 'number') return col;
  if (repeat === 1) return col;
  const n = count * repeat;
  const exp = new Float64Array(n);
  for (let i = 0; i < count; i++) {
    const v = col[i];
    const base = i * repeat;
    for (let j = 0; j < repeat; j++) exp[base + j] = v;
  }
  return exp;
}

function makeBulkSampler(
  state: any, measureIR: any, env: any, n: number, out?: Float64Array,
  perI?: { refArrays: any, count: number, repeat?: number },
) {
  if (measureIR.op === 'Uniform' && require('./reference-support.ts').usesStructuredSupport(measureIR)) {
    return sampleUniformSupport(state, measureIR, env, n, perI);
  }
  const entry = lookupDistribution(measureIR);

  // Per-i batched mode: at least one distribution parameter varies per
  // outer atom (it references an upstream draw). Only the randNFn family
  // can batch this — one philoxN* draw + the per-element transform loop
  // (the SAME loop body the static path uses, fed per-atom param columns
  // instead of scalars). This retires the worker's per-draw stdlib
  // randFn.factory (ziggurat) second realisation for those dists
  // (engine-concepts §11, Q2 fold). Anything we can't batch — a
  // non-randNFn dist, or a Uniform whose support isn't interval(lo, hi)
  // — returns { unhandled: true } so the worker keeps its per-draw
  // scalar makeParametricSampler loop (one endpoint, not one algorithm).
  if (perI) {
    if (typeof entry.randNFn !== 'function') return { unhandled: true } as any;
    const cols = resolveParamsN(measureIR, entry, perI.refArrays, perI.count, env);
    if (cols === null) return { unhandled: true } as any;
    const repeat = perI.repeat || 1;
    const expanded = cols.map((c: any) => _expandPerAtomColumn(c, perI.count, repeat));
    const r = entry.randNFn(state, expanded, n, out);
    return { samples: r.out, state: r.state };
  }

  const params = resolveSamplingParams(measureIR, entry, env);

  if (typeof entry.randNFn === 'function') {
    // Path 1: explicit batched. randNFn handles the philoxN* call +
    // transform internally, returning { state, out }.
    const r = entry.randNFn(state, params, n, out);
    return { samples: r.out, state: r.state };
  }

  // Path 2: bulk-uniform adapter feeds the scalar randFn loop. The
  // adapter pre-fills N*4 uniforms in one cipher batch and serves
  // them via .prng() — closure dispatch becomes a buffer read, and
  // rejection samplers refill on demand.
  const prng = makeBulkUniformPrngAdapter(state, n);
  const sampler = entry.randFn.factory(...params, { prng });
  // §06 Dirac admits any variate type. Only real scalar atoms fit the
  // numeric leaf buffer; preserve every other atom for structured packing.
  const point = params[0];
  const dest = measureIR.op === 'Dirac'
    && typeof point !== 'number' && typeof point !== 'boolean'
    ? new Array(n) : (out ?? new Float64Array(n));
  for (let i = 0; i < n; i++) dest[i] = sampler();
  return { samples: dest, state: prng.getState() };
}

/** §08: a uniform product has independent uniform factors. On a simplex,
 * normalizing independent unit-exponential draws gives Dirichlet(1, …, 1). */
function sampleUniformSupport(state: any, ir: any, env: any, n: number,
    perAtom?: { refArrays: any, count: number, repeat?: number }) {
  const support = require('./reference-support.ts');
  const arg = support.supportArg(ir);
  const prng = makeBulkUniformPrngAdapter(state, n);
  const resolve = (callEnv: any) => {
    const s = support.resolveValueSupport(arg, (a: any) => evaluateExpr(a, callEnv));
    if (!s) throw new Error('Uniform: cannot resolve the continuous support');
    support.uniformLogVolume(s);
    return s;
  };
  const drawScalar = (s: any) => {
    const u = prng();
    return s.hi * u + (1 - u) * s.lo;
  };
  const fill = (s: any, data: Float64Array, offset: number): number => {
    switch (s.kind) {
      case 'interval':
        data[offset++] = drawScalar(s);
        return offset;
      case 'vectorset': {
        if (s.n === 1) {
          data[offset] = s.set === 'stdsimplex' ? 1 : 0;
          return offset + 1;
        }
        let total = 0;
        for (let i = offset; i < offset + s.n; i++) {
          // The finite-precision generator can emit zero. Its log must stay finite.
          data[i] = -Math.log(prng() || Number.EPSILON);
          total += data[i];
        }
        for (let i = offset; i < offset + s.n; i++) data[i] /= total;
        return offset + s.n;
      }
      case 'power':
        for (let i = 0; i < s.n; i++) offset = fill(s.elem, data, offset);
        return offset;
      case 'product':
        for (const part of s.parts) offset = fill(part, data, offset);
        return offset;
      default: throw new Error('Uniform: unsupported product component ' + s.kind);
    }
  };
  const sampler = (s: any): (() => any) => {
    if (s.kind === 'interval') return () => drawScalar(s);
    if (s.kind === 'record') {
      const fields = s.fields.map((f: any) => [f.name, sampler(f.support)]);
      return () => Object.fromEntries(fields.map(([name, draw]: [string, () => any]) => [name, draw()]));
    }
    const shape = support.axes(s), width = support.width(s), levels = support.levels(s);
    return () => {
      const data = new Float64Array(width);
      fill(s, data, 0);
      return valueLib.setLevels({ shape, data }, levels);
    };
  };
  const samples = new Array(n);
  if (!perAtom) {
    const draw = sampler(resolve(env));
    for (let i = 0; i < n; i++) samples[i] = draw();
  } else {
    const drawEnv = { ...env };
    const refs = Object.entries(perAtom.refArrays);
    const repeat = perAtom.repeat ?? 1;
    const accessors = refs.map(([name, v]) => [name, valueLib.isValue(v)
      ? (i: number) => valueLib._sliceRow(v, i) : (i: number) => (v as any)[i]] as const);
    for (let i = 0; i < perAtom.count; i++) {
      for (const [name, at] of accessors) drawEnv[name] = at(i);
      const draw = sampler(resolve(drawEnv));
      for (let j = 0; j < repeat; j++) samples[i * repeat + j] = draw();
    }
  }
  return { samples, state: prng.getState() };
}

/**
 * Batched leaf-distribution draw — the FlatPDL `builtin_sample` leaf
 * endpoint, realised over the in-process bulk sampler.
 *
 * Draws prod(dims) iid samples from a SCALAR built-in leaf distribution
 * in ONE `makeBulkSampler` batch (no per-draw walker loop), then shapes
 * the flat result to the FlatPDL `builtin_sample` / spec-§06 `iid`
 * output contract:
 *
 *   dims = []        → a scalar number                      (one draw)
 *   dims = [n]       → a length-n JS number[]               (vector of scalars)
 *   dims = [n,m,...] → a shape-explicit Value {shape, data} (rank ≥ 2, spec §03)
 *
 * State is THREADED (not split): returns the advanced rng state so the
 * caller continues — matching `rand`'s `(value, new_state)` and
 * `builtin_sample`'s `(X, new_rngstate)` contracts (spec §07). This is
 * the single batched realisation of the leaf endpoint shared by
 * `builtin_sample`, `rand(iid(<leaf>, dims), state)`, and a bare scalar
 * leaf draw `rand(<leaf>, state)` (walkLeaf delegates here at dims=[]),
 * so all leaf paths in the value-position rand primitive agree
 * bit-for-bit and leaves are batched draws per engine-concepts §11.
 *
 * Caller owns param resolution: any value-position refs in `distIR`'s
 * kwargs must already be resolved into `env` (iid semantics — the leaf's
 * params are drawn ONCE and shared across all prod(dims) draws). `distIR`
 * must be a REGISTRY (scalar) distribution call; multivariate kernels are
 * derived measures handled by the materialiser, not this leaf endpoint.
 */
function sampleLeafN(state: any, distIR: any, env: any, dims: number[]) {
  const total = dims.reduce((p: number, d: number) => p * d, 1);
  // 0-dim and n-dim share one path: a scalar draw is just a batch of 1,
  // so the leaf math (randNFn / bulk-uniform) is identical regardless of
  // whether the caller asked for a scalar or a vector.
  const n = (dims.length === 0) ? 1 : total;
  const r = makeBulkSampler(state, distIR, env, n);
  if (dims.length === 0) return { value: r.samples[0], state: r.state };
  if (distIR.op === 'Uniform' && Array.isArray(r.samples) && valueLib.isValue(r.samples[0])) {
    const stacked = require('./broadcast-shape.ts').tryStackBroadcastCells(r.samples, dims);
    if (stacked) return { value: stacked, state: r.state };
  }
  // 1-D: a plain JS number[] (a vector of scalars, spec §03) — the
  // shape-explicit Value form is reserved for rank ≥ 2. Matches the
  // historic per-draw walkIid output so consumers index it unchanged.
  if (dims.length === 1) return { value: Array.from(r.samples), state: r.state };
  if (Array.isArray(r.samples)) {
    return { value: _reshapeNested(r.samples, dims), state: r.state };
  }
  // Multi-axis: an explicit rank-≥2 array as a shape-explicit Value
  // (spec §03 "vectors of vectors are not matrices" — flat storage + a
  // dims descriptor; the form downstream mul/add/sub recognise).
  return { value: { shape: dims.slice(), data: r.samples }, state: r.state };
}

/**
 * Build a parameterized stdlib constructor for analytical queries.
 * Returns the stdlib distribution instance — has methods like .pdf(x),
 * .cdf(x), .quantile(p), .mean, .variance, .stdev, .support, etc.
 *
 * Useful when a caller wants more than density curves (e.g. plot
 * range determination, posterior summaries).
 */
function makeAnalytical(measureIR: any, env: any) {
  const entry = lookupDistribution(measureIR);
  const params = resolveParams(measureIR, entry, env);
  return new entry.Ctor(...params);
}

/**
 * Compute analytical density (or PMF) values for a built-in distribution,
 * suitable for plotting overlay on a sample histogram.
 *
 * Returns:
 *   {
 *     xs: Float64Array,
 *     ys: Float64Array,
 *     support: [low, high],
 *     reference: 'lebesgue' | 'counting',
 *   }
 *
 * For continuous (Lebesgue) distributions, xs is a grid spanning the
 * inter-quantile range [q(qLo), q(qHi)] (defaults: 0.001..0.999, clipped
 * to support if narrower). For discrete (counting) distributions, xs
 * is the integer atoms in that quantile range.
 */
function density(measureIR: any, env: any, opts: any) {
  opts = opts || {};
  const entry = lookupDistribution(measureIR);
  const dist = makeAnalytical(measureIR, env);

  // Plot range can be set three ways, in priority order:
  //   1. opts.range = [lo, hi]   — explicit override. Used when the
  //      caller already has a sample histogram and wants the analytical
  //      curve to align exactly with the bars (no extending past the
  //      first/last bin edge).
  //   2. quantile bounds          — opts.qLo, opts.qHi (defaults
  //      0.001..0.999). Useful when no histogram is available; keeps
  //      heavy-tailed distributions readable by trimming the far tails.
  //   3. distribution support     — fallback when the quantile call
  //      returns ±Infinity (e.g. Cauchy at q=0). Discrete dists may
  //      land here even with finite quantiles.
  let lo, hi;
  if (Array.isArray(opts.range) && opts.range.length === 2) {
    lo = opts.range[0];
    hi = opts.range[1];
  } else {
    const qLo = opts.qLo != null ? opts.qLo : 0.001;
    const qHi = opts.qHi != null ? opts.qHi : 0.999;
    lo = isFinite(dist.quantile(qLo)) ? dist.quantile(qLo) : null;
    hi = isFinite(dist.quantile(qHi)) ? dist.quantile(qHi) : null;
    const support = readSupport(dist);
    if (lo == null) lo = support[0];
    if (hi == null) hi = support[1];
  }

  if (entry.discrete) {
    // Counting reference: evaluate the PMF at integer atoms in the range.
    // stdlib uses `.pmf` for discrete distributions and `.pdf` for
    // continuous; we dispatch by the registry's `discrete` flag.
    const lo_ = Math.ceil(lo);
    const hi_ = Math.floor(hi);
    const n = Math.max(0, hi_ - lo_ + 1);
    const xs = new Float64Array(n);
    const ys = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const k = lo_ + i;
      xs[i] = k;
      ys[i] = dist.pmf(k);
    }
    return { xs, ys, support: [lo_, hi_], reference: 'counting' };
  } else {
    // Lebesgue reference: evaluate the PDF on a uniform grid.
    const points = opts.gridPoints != null ? opts.gridPoints : 200;
    const xs = new Float64Array(points);
    const ys = new Float64Array(points);
    const step = (hi - lo) / (points - 1);
    for (let i = 0; i < points; i++) {
      const x = lo + i * step;
      xs[i] = x;
      ys[i] = dist.pdf(x);
    }
    return { xs, ys, support: [lo, hi], reference: 'lebesgue' };
  }
}

// =====================================================================
// Parameter resolution
// =====================================================================
//
// FlatPIR measure-call IR carries kwargs (object) holding the parameter
// expressions, plus optional positional args. We need to: (1) resolve
// each param's expression to a concrete number using `env`, (2) reorder
// to stdlib's positional order, (3) translate names where they differ.

/**
 * Evaluate a FlatPIR-JSON expression to a concrete value in the given
 * env. Supports the subset of expressions that can appear inside
 * distribution parameters: literals, refs, basic arithmetic. Throws on
 * forms it doesn't understand — those need the orchestrator to provide
 * pre-resolved values in env.
 */
function evaluateExpr(ir: IRNode, env: any): any {
  // Do not probe a lazy binding Proxy for an absent evaluator hook.
  if (ir.kind === 'call' && env
      && Object.prototype.hasOwnProperty.call(env, '__bodyEval')
      && typeof env.__bodyEval === 'function') return env.__bodyEval(ir, env);
  switch (ir.kind) {
    case 'lit':
      return ir.value;
    case 'const':
      return resolveConst(ir.name);
    case 'ref':
      return resolveRef(ir, env);
    case 'axis': {
      // Axis labels are bound by the enclosing aggregate(...) iteration
      // through `env.__axisEnv` (a per-iteration map). The analyzer
      // enforces that axes only appear inside an aggregate; outside that
      // scope env.__axisEnv is absent and we throw — matches the
      // "axes are not values" invariant of spec §05.
      const axisEnv = env && env.__axisEnv;
      const name = (ir as any).name;
      if (!axisEnv || !(name in axisEnv)) {
        throw new Error(`evaluateExpr: axis '.${name}' is not in scope ` +
          `(legal only inside aggregate(...))`);
      }
      return axisEnv[name];
    }
    case 'call':
      return evaluateCall(ir, env);
    default:
      throw new Error(`evaluateExpr: unsupported IR node kind '${(ir as any).kind}'`);
  }
}

// =====================================================================
// Batched IR evaluation — the foundation for per-atom paths across the
// engine (worker.evaluateN, density.applyAtomScalar, future profileN).
// =====================================================================
// Extracted to sampler-eval-batched.ts (sampler split; module map in ARCHITECTURE.md).
// The module exposes the ARITH_OPS_N table + dispatcher functions;
// sampler.ts calls `initARITHOPSN(ARITH_OPS)` below (after ARITH_OPS is
// fully defined) to populate the table.

const _evalBatched = require('./sampler-eval-batched.ts');
const {
  evaluateExprN, ARITH_OPS_N, isBatch,
} = _evalBatched;

function resolveConst(name: any) {
  switch (name) {
    case 'pi':  return Math.PI;
    case 'e':   return Math.E;
    case 'inf': return Infinity;
    case '-inf': return -Infinity;
    case 'im':  return { re: 0, im: 1 };  // imaginary unit (spec §03)
    case 'unitinterval': return { kind: 'interval', a: 0, b: 1 };
    default:
      throw new Error(`evaluateExpr: unknown constant '${name}'`);
  }
}

// =====================================================================
// Complex arithmetic primitives (spec §03 / §07)
// =====================================================================
// Extracted to sampler-complex.ts (sampler split; module map in ARCHITECTURE.md).

const _complex = require('./sampler-complex.ts');
const {
  _isComplex, _toComplex,
  _cAdd, _cSub, _cNeg, _cMul, _cDiv, _cConj, _cAbs, _cAbs2,
  _cExp, _cLog, _cSqrt, _cPow,
} = _complex;

// `let(assigns, body)` is a self-contained binding graph: each assign is
// evaluated once, in order, and later assigns and the body read it by name.
// A function body keeps its intermediate bindings this way rather than as a
// tree of copies, so evaluation costs one step per binding.
// The scope is a child of `env`: creating it costs nothing per name in `env`,
// a lazy value (a getter) there is computed only if read, and an assign
// shadows a name of the same spelling.
function _evaluateLet(ir: any, env: any) {
  const scope: any = Object.create(env ?? null);
  for (const a of ir.assigns || []) {
    Object.defineProperty(scope, a.name, {
      value: evaluateExpr(a.value, scope), writable: true, enumerable: true, configurable: true,
    });
  }
  return evaluateExpr(ir.body, scope);
}

// A copy of `env` that a callable may extend. It keeps `env`'s prototype, so
// the names of an enclosing `let` scope (a child of its env) stay visible.
function copyEnv(env: any, extra?: any): any {
  const out = Object.create(env == null ? Object.prototype : Object.getPrototypeOf(env));
  return Object.assign(out, env, extra);
}

/** A callback owns its parameters and memo identity, while compiled reads may
 *  inherit captures (§04 explicit callback parameters). Legacy density walkers
 *  snapshot own bindings, so retain their materialized environment fallback. */
function callbackFrame(env: any, bodyEval: any, params: string[]): any {
  const compiled = typeof bodyEval === 'function' && env
    && Object.prototype.hasOwnProperty.call(env, '__bodyEval') && typeof env.__bodyEval === 'function';
  const frame = compiled ? Object.create(env) : copyEnv(env);
  if (!compiled) {
    for (const name in env) if (!Object.prototype.hasOwnProperty.call(frame, name)) {
      Object.defineProperty(frame, name, { value: env[name], writable: true, enumerable: true, configurable: true });
    }
  }
  Object.defineProperty(frame, '__bodyEval', {
    value: bodyEval, writable: true, enumerable: true, configurable: true,
  });
  for (const name of params) Object.defineProperty(frame, name, {
    value: undefined, writable: true, enumerable: true, configurable: true,
  });
  return frame;
}

function resolveRef(ir: any, env: any) {
  // Both 'self' and '%local' references look up by name in the same env.
  // Cross-module refs (ns = <module>) would require the orchestrator to
  // populate env with the appropriate scoped values; we don't distinguish.
  // `flatpplUnresolvedRef`: a ref with no value in env (a draw read through
  // a measure) leaves the expression without a fixed value. It is not a
  // failure of the expression (fixed-values.ts `_compute`).
  if (env == null || !(ir.name in env)) {
    const unbound: any = new Error(
      `evaluateExpr: unbound ${ir.ns} reference '${ir.name}' — env must ` +
      `provide values for all upstream-resolved names`
    );
    unbound.flatpplUnresolvedRef = true;
    unbound.flatpplRefName = ir.name;
    throw unbound;
  }
  return env[ir.name];
}

// Shape-aware add/sub/neg dispatcher (used inline in the
// ARITH_OPS table below). engine-concepts §20 / TODO Phase 1:
// whenever either operand is a Value, route through value-ops —
// no bare-number unwrap branch. valueOps handles rank-0 + rank-N
// via NumPy-style broadcasting (stride-0 read on rank-0 operands),
// so a rank-0 constant Value flowing into a batched op produces
// the right result without pre-replicating it to a length-N buffer.
//
// Complex extension: when either operand is a complex scalar ({re, im}),
// promote both to complex and dispatch through the complex helper. The
// shape-rich Value path stays real-only for now; per-atom complex
// Values are deferred (storage decision: separate re/im Float64Arrays
// in Value.im — lands when needed).
/** A plain record value: not a Value, array, table, set, complex scalar or typed array. */
function isRecordOperand(v: any): boolean {
  return v !== null && typeof v === 'object' && !Array.isArray(v) && v.BYTES_PER_ELEMENT === undefined
    && v.__table__ !== true && !valueLib.isValue(v) && !_isComplex(v) && typeof v.kind !== 'string';
}

/** Refuse a record where a number is required. The static check cannot see a record fed to an input
 * of unknown type (`fn(Normal(_, 1.0))`, an unannotated `k(aa) = ...`), which used to score NaN. */
function refuseRecordOperand(where: string, what: string, v: any, loc?: any): never {
  const line = loc?.start?.line != null ? ` (line ${loc.start.line + 1})` : '';
  throw new Error(`${where}${line}: ${what} is a record with fields ${Object.keys(v).join(', ')}, not a number. `
    + 'A record reaches a numeric slot when a step input of unknown type is fed the record of the preceding '
    + 'variates (spec §04 "Auto-splatting"); read a field, such as `r.' + (Object.keys(v)[0] ?? 'a') + '`, or declare the input type.');
}

function _shapeAwareBinop(opName: any, scalarFn: any, a: any, b: any, complexFn: any) {
  // Rank-one aggregates return typed arrays; keep them on the numeric path too.
  if (valueLib.isValue(a) || valueLib.isValue(b) || Array.isArray(a) || Array.isArray(b)
      || ArrayBuffer.isView(a) || ArrayBuffer.isView(b)) {
    return valueOps[opName](valueLib.asValue(a), valueLib.asValue(b));
  }
  if (_isComplex(a) || _isComplex(b)) {
    return complexFn(_toComplex(a), _toComplex(b));
  }
  if (isRecordOperand(a)) refuseRecordOperand(opName, 'the first operand', a);
  if (isRecordOperand(b)) refuseRecordOperand(opName, 'the second operand', b);
  return scalarFn(a, b);
}

// Apply a column-wise reduction to a table (spec §07 "Table reductions":
// "When `sum`, `mean`, or `var` is applied to a table, the reduction
// operates column-wise and returns a record whose fields are the column
// names and values are the per-column reductions"). Used by the
// reduction-table entries (sum, mean, var, std, prod, maximum, minimum)
// to dispatch table inputs without each entry re-implementing the
// column iteration.
// Column-wise table reduction (spec §07): a record of per-column results,
// each column reduced over the ROW axis. A scalar-per-row column reduces to a
// scalar (the flattening ARITH_OPS reducer = axis-0 reduce of a vector); a
// vector-per-entry column (Value [N, ...cells], spec §03 "3-vector per entry")
// reduces element-wise over the N rows to a [...cells] Value; a table column
// recurses to a nested record.
// Reverse a table's ROW order (§07 `reverse`), column by column, keeping every
// column's cell shape. A column is [N, ...cells], so row i occupies the cell-
// length block at i*cellLen; a vector column therefore moves as a block rather
// than being reversed elementwise. A table-valued column recurses.
function _reverseTableRows(t: any): any {
  const columns: Record<string, any> = {};
  for (const k in t.columns) columns[k] = _reverseColumnRows(t.columns[k]);
  return { __table__: true, columns, nrows: t.nrows };
}
function _reverseColumnRows(col: any): any {
  if (col && col.__table__ === true) return _reverseTableRows(col);
  const dense = (col && col.struct !== undefined) ? valueLib.densify(col) : col;
  if (!valueLib.isValue(dense)) {
    // A non-Value column (plain JS array) — reverse a copy.
    if (Array.isArray(dense)) return dense.slice().reverse();
    return dense;
  }
  const N = dense.shape[0];
  const cellLen = dense.shape.slice(1).reduce((a: number, b: number) => a * b, 1);
  // Same row-block permutation for every buffer the column carries.
  const permute = (src: Float64Array): Float64Array => {
    const out = new Float64Array(src.length);
    for (let i = 0; i < N; i++) {
      const from = i * cellLen;
      const to = (N - 1 - i) * cellLen;
      for (let j = 0; j < cellLen; j++) out[to + j] = src[from + j];
    }
    return out;
  };
  // Spread the input rather than rebuilding a bare `{shape, data}`: a column may
  // carry `dtype`, `im` (complex), `outerRank` (nested vectors) or `struct`, and
  // reversing rows changes none of them. Rebuilding dropped every one — a complex
  // column lost its imaginary half and stopped being a complex Value at all,
  // which is a wrong value with no error. Spreading also carries any tag added
  // later, so this cannot silently regress the same way again. `im` is the one
  // tag that is itself row-ordered, so it gets the same permutation as `data`.
  const out: any = { ...dense, shape: dense.shape.slice(), data: permute(dense.data) };
  if (dense.im instanceof Float64Array) out.im = permute(dense.im);
  return out;
}

function _tableReduceOp(t: any, opName: string): any {
  const out: Record<string, any> = {};
  for (const k in t.columns) out[k] = _reduceColumn(t.columns[k], opName);
  return out;
}
function _reduceColumn(col: any, opName: string): any {
  if (col && col.__table__ === true) return _tableReduceOp(col, opName);
  if (valueLib.isValue(col) && col.shape.length > 1 && !valueLib.isComplexValue(col)) {
    return _reduceRowAxis(col, opName);
  }
  return (ARITH_OPS as any)[opName](col);
}
// Per-cell reduction of a dense real Value [N, ...cells] over the leading (row)
// axis, returning a [...cells] Value. Cell j of row i is data[i*cellLen + j].
function _reduceRowAxis(col: any, opName: string): any {
  const dense = (col.struct !== undefined) ? valueLib.densify(col) : col;
  const N = dense.shape[0];
  const cells = dense.shape.slice(1);
  const cellLen = cells.reduce((a: number, b: number) => a * b, 1);
  const data = dense.data;
  const out = new Float64Array(cellLen);
  for (let j = 0; j < cellLen; j++) {
    if (opName === 'sum' || opName === 'mean') {
      let s = 0; for (let i = 0; i < N; i++) s += data[i * cellLen + j];
      out[j] = opName === 'mean' ? s / N : s;
    } else if (opName === 'prod') {
      let p = 1; for (let i = 0; i < N; i++) p *= data[i * cellLen + j];
      out[j] = p;
    } else if (opName === 'maximum') {
      // A NaN cell propagates (spec §07, "NaN inputs") — this is a
      // separate hand-rolled reduction from ARITH_OPS.maximum, so it
      // needs its own isNaN check.
      let m = -Infinity; for (let i = 0; i < N; i++) { const x = data[i * cellLen + j]; if (Number.isNaN(x)) { m = NaN; break; } if (x > m) m = x; }
      out[j] = m;
    } else if (opName === 'minimum') {
      let m = Infinity; for (let i = 0; i < N; i++) { const x = data[i * cellLen + j]; if (Number.isNaN(x)) { m = NaN; break; } if (x < m) m = x; }
      out[j] = m;
    } else if (opName === 'var' || opName === 'std') {
      // n = 1 is undefined (spec §04 "Relationship to broadcasting",
      // §07's formula gives 0/0) — throws like the bare-head ARITH_OPS
      // var/std. n = 0 is left as-is: out of scope here, not touched by
      // the empty-array ruling for this row-axis (matrix-column) path.
      if (N === 1) {
        throw new Error(`${opName}: undefined over a single element — the formula's n-1 divisor is 0 (spec §04 "Relationship to broadcasting")`);
      }
      if (N === 0) { out[j] = 0; continue; }
      let s = 0; for (let i = 0; i < N; i++) s += data[i * cellLen + j];
      const mu = s / N;
      let v = 0; for (let i = 0; i < N; i++) { const d = data[i * cellLen + j] - mu; v += d * d; }
      v = v / (N - 1);
      out[j] = opName === 'std' ? Math.sqrt(v) : v;
    } else if (opName === 'median') {
      const cell = new Float64Array(N);
      for (let i = 0; i < N; i++) cell[i] = data[i * cellLen + j];
      out[j] = (ARITH_OPS as any).median({ shape: [N], data: cell });
    } else if (opName === 'lany') {
      // Booleans in a cell buffer are 0 / 1, and so is the result —
      // the storage convention for a boolean inside an array.
      let hit = 0;
      for (let i = 0; i < N; i++) if (data[i * cellLen + j]) { hit = 1; break; }
      out[j] = hit;
    } else if (opName === 'lall') {
      let hit = 1;
      for (let i = 0; i < N; i++) if (!data[i * cellLen + j]) { hit = 0; break; }
      out[j] = hit;
    /* c8 ignore start -- unreachable: every op routed here by
       `_reduceColumn` has a branch above. The throw replaces a silent
       fall-through that left the cell buffer zero-filled, so a future
       reduction added to the table-reduction switch without a row-axis
       branch fails loudly instead of returning zeros. */
    } else {
      throw new Error('table reduction: unsupported op ' + opName);
    }
    /* c8 ignore stop */
  }
  return { shape: cells, data: out };
}

// Maglev OSR miscompile, nodejs/node#66457, fixed in V8 15.2.
function complexScalar(re: number, im: number) {
  return { re, im };
}

const collectionDomain = require('./collection-domain-heads.ts');

// A nested Value (`[v, w]` and `[[1, 2], [3, 4]]` evaluate to one, its leading
// `outerRank` axes indexing inner arrays, §03 "Vectors of vectors are not
// interpreted as matrices") as nested JS arrays of its inner Values. Any other
// argument is returned as it is.
function _nestedCells(V: any): any {
  if (!valueLib.isNestedVectorValue(V)) return V;
  const D = valueLib.densify(V);
  const outer = D.shape.slice(0, V.outerRank), inner = D.shape.slice(V.outerRank);
  const size = inner.reduce((a: number, b: number) => a * b, 1);
  let next = 0;
  const build = (axis: number): any => {
    if (axis === outer.length) {
      const cell = { shape: inner.slice(), data: D.data.slice(next * size, (next + 1) * size) };
      next++;
      return cell;
    }
    return Array.from({ length: outer[axis] }, () => build(axis + 1));
  };
  return build(0);
}

const ARITH_OPS = {
  add: (a: any, b: any) => _shapeAwareBinop('add', (x: any, y: any) => x + y, a, b, _cAdd),
  sub: (a: any, b: any) => _shapeAwareBinop('sub', (x: any, y: any) => x - y, a, b, _cSub),
  // mul: engine-concepts §20 / TODO Phase 1 — whenever either operand
  // is a Value, route through value-ops.mul (which handles rank-0,
  // rank-1 vec/transposed-vec inner/outer, rank-2 matmul/matvec via
  // Klein-4 transpose-tag dispatch, plus rank-0 broadcasting). Both
  // bare numbers → scalar JS fast path. No bare-number scalar unwrap
  // branch — Value scalars produce Value outputs.
  mul: (a: any, b: any) => _shapeAwareBinop('mul', (x: any, y: any) => x * y, a, b, _cMul),
  // Spec §07: `div(a, b) = ⌊a/b⌋` — integer floor division (integer
  // domain, integer result), distinct from `/` which lowers to `divide`
  // (true division). Reachable only via an explicit `div(a, b)` call
  // (the `/` operator lowers to `divide`).
  div: (a: any, b: any) => Math.floor(a / b),
  divide: (a: any, b: any) => {
    if (_isComplex(a) || _isComplex(b)) {
      return _cDiv(_toComplex(a), _toComplex(b));
    }
    if (isRecordOperand(a)) refuseRecordOperand('divide', 'the first operand', a);
    if (isRecordOperand(b)) refuseRecordOperand('divide', 'the second operand', b);
    return a / b;
  },
  // spec §07: mod(a, b) = a − b·⌊a/b⌋ (floor-modulo, sign of divisor),
  // NOT JS `%` truncated remainder. Mirrors value-ops.floorMod.
  mod: (a: any, b: any) => a - b * Math.floor(a / b),
  neg: (a: any) => {
    if (_isComplex(a)) return _cNeg(a);
    // Rank-one aggregates use typed arrays; all numeric array storage has
    // the same shape-preserving negation as an explicit Value (§07).
    if (valueLib.isValue(a) || Array.isArray(a) || ArrayBuffer.isView(a)) {
      return valueOps.neg(valueLib.asValue(a));
    }
    if (isRecordOperand(a)) refuseRecordOperand('neg', 'the operand', a);
    return -a;
  },
  pos: (a: any) => _isComplex(a) ? a : +a,
  // identity(x): returns x unchanged. Spec §07 — first-class function
  // form is useful as a default `f` argument (e.g. pushfwd(identity, M)
  // ≡ M) and as a placeholder during interactive editing.
  identity: (a: any) => a,
  // Common unary maths — extend EVALUABLE_OPS in orchestrator.js
  // alongside any addition here so the static gate matches. Complex
  // arguments dispatch to the complex helpers (spec §07: exp / log /
  // sqrt / abs / abs2 extend naturally; sin/cos defer until needed).
  abs:   (a: any) => _isComplex(a) ? _cAbs(a) : Math.abs(a),
  abs2:  (a: any) => _isComplex(a) ? _cAbs2(a) : a * a,
  exp:   (a: any) => _isComplex(a) ? _cExp(a) : Math.exp(a),
  log:   (a: any) => _isComplex(a) ? _cLog(a) : Math.log(a),
  log2: (a: any) => Math.log2(a),
  log10: (a: any) => Math.log10(a),
  log1p: (a: any) => Math.log1p(a),
  expm1: (a: any) => Math.expm1(a),
  log1mexp: (a: any) => require('./value-ops.ts')._log1mexp(a),
  softplus: (a: any) => require('./value-ops.ts')._softplus(a),
  logaddexp: (a: any, b: any) => require('./value-ops.ts')._logaddexp(a, b),
  sqrt:  (a: any) => _isComplex(a) ? _cSqrt(a) : Math.sqrt(a),
  sin:   (a: any) => _isComplex(a) ? _complex._cSin(a) : Math.sin(a),
  cos:   (a: any) => _isComplex(a) ? _complex._cCos(a) : Math.cos(a),
  tan:   (a: any) => _isComplex(a) ? _complex._cTan(a) : Math.tan(a),
  asin:  (a: any) => _isComplex(a) ? _complex._cAsin(a) : Math.asin(a),
  acos:  (a: any) => _isComplex(a) ? _complex._cAcos(a) : Math.acos(a),
  atan:  (a: any) => _isComplex(a) ? _complex._cAtan(a) : Math.atan(a),
  atan2: (y: any, x: any) => Math.atan2(y, x),
  sinh:  (a: any) => _isComplex(a) ? _complex._cSinh(a) : Math.sinh(a),
  cosh:  (a: any) => _isComplex(a) ? _complex._cCosh(a) : Math.cosh(a),
  tanh:  (a: any) => _isComplex(a) ? _complex._cTanh(a) : Math.tanh(a),
  asinh: (a: any) => _isComplex(a) ? _complex._cAsinh(a) : Math.asinh(a),
  acosh: (a: any) => _isComplex(a) ? _complex._cAcosh(a) : Math.acosh(a),
  atanh: (a: any) => _isComplex(a) ? _complex._cAtanh(a) : Math.atanh(a),
  floor: (a: any) => Math.floor(a),
  ceil:  (a: any) => Math.ceil(a),
  round: valueOps._roundEven,
  pow:   (a: any, b: any) => {
    if (_isComplex(a) || _isComplex(b)) {
      return _cPow(_toComplex(a), _toComplex(b));
    }
    return Math.pow(a, b);
  },
  // Complex constructor + accessors (spec §03 / §07).
  complex: (re: any, im: any) => {
    // Two-arg constructor: complex(re, im) → {re, im}. (One-arg form
    // `complex(x)` is the scalar restrictor — identity if already
    // complex; lift if real.)
    if (im === undefined) {
      if (_isComplex(re)) return re;
      if (typeof re === 'number') return { re: re, im: 0 };
      throw new Error('complex: single-arg restrictor requires real or complex input');
    }
    return { re: +re, im: +im };
  },
  real: (z: any) => _isComplex(z) ? z.re : +z,
  imag: (z: any) => _isComplex(z) ? z.im : 0,
  conj: (z: any) => _isComplex(z) ? _cConj(z) : +z,
  cis: (theta: any) => ({ re: Math.cos(+theta), im: Math.sin(+theta) }),
  // Binary scalar reductions (spec §07). Distinct from the variadic
  // `maximum` / `minimum` reductions, which take an array argument.
  min:   (a: any, b: any) => Math.min(a, b),
  max:   (a: any, b: any) => Math.max(a, b),
  // Special functions: gamma function family and link functions (spec
  // §07 "Elementary functions"). Domain checks are minimal here —
  // stdlib returns NaN / Infinity for out-of-domain inputs which the
  // caller can detect via isfinite / isnan.
  gamma:     (a: any) => stdlibGamma(a),
  loggamma:  (a: any) => stdlibGammaln(a),
  // Link functions:
  //   logit(p)    = log(p / (1−p))                            on (0,1)
  //   invlogit(x) = 1 / (1 + exp(−x))                         on ℝ
  //   probit(p)   = Φ⁻¹(p)  via the erfcinv identity          on (0,1)
  //   invprobit(x)= Φ(x)    via the erfc identity             on ℝ
  // probit and invprobit reach ±∞ at the endpoints (spec §07).
  logit:     (p: any) => Math.log(p / (1 - p)),
  invlogit:  (x: any) => 1 / (1 + Math.exp(-x)),
  probit:    (p: any) => -Math.SQRT2 * stdlibErfcinv(2 * p),
  invprobit: (x: any) => 0.5 * stdlibErfc(-x / Math.SQRT2),
  // Comparison ops produce booleans (per spec §07). Spec preserves
  // strict typing — no implicit numeric→boolean cast — so the
  // operands are treated as reals and the result is JS boolean.
  lt:      (a: any, b: any) => a < b,
  le:      (a: any, b: any) => a <= b,
  gt:      (a: any, b: any) => a > b,
  ge:      (a: any, b: any) => a >= b,
  equal:   (a: any, b: any) => valueOps._discreteEqual(a, b),
  unequal: (a: any, b: any) => !valueOps._discreteEqual(a, b),
  // §07 predicates inspect both components of a complex scalar.
  isfinite: (a: any) => _isComplex(a) ? Number.isFinite(a.re) && Number.isFinite(a.im) : Number.isFinite(a),
  isinf:    (a: any) => _isComplex(a) ? Math.abs(a.re) === Infinity || Math.abs(a.im) === Infinity : !Number.isNaN(a) && !Number.isFinite(a),
  isnan:    (a: any) => _isComplex(a) ? Number.isNaN(a.re) || Number.isNaN(a.im) : Number.isNaN(a),
  iszero:   (a: any) => _isComplex(a) ? a.re === 0 && a.im === 0 : a === 0,
  // Logic / conditionals (spec §07). FlatPPL booleans are strict — we
  // don't coerce truthy values, the typeinfer pass already requires
  // boolean operands. lxor is exclusive-or; ifelse is the conditional
  // expression returning the first or second branch by cond.
  land:    (a: any, b: any) => !!a && !!b,
  lor:     (a: any, b: any) => !!a || !!b,
  lxor:    (a: any, b: any) => !a !== !b,
  lnot:    (a: any) => !a,
  ifelse:  (c: any, a: any, b: any) => c ? a : b,
  _signed_pow: valueOps._signedPowScalar,
  _image_gate: valueOps._imageGateScalar,
  // Vector constructor — turns positional args into a JS array.
  // Lower than the typed Float64Array path used for materialised
  // measures: this is for inline `[a, b, c]` literals that surface
  // as (call vector (lit …) (lit …) …) IR. Reductions below take
  // these arrays directly.
  // vector(x1, x2, ...) — per spec §03, a rank-1 array. When all
  // entries are scalar numerics/booleans we lift to a shape-explicit
  // Value (engine-concepts §2.1 contract); when entries are themselves
  // vectors/records/etc. we keep a JS array of those elements —
  // preserving the "vector of vectors" distinction from a matrix that
  // spec §03 establishes (matrices are made explicitly via rowstack /
  // colstack).
  // Migrated to ops-declarations.ts as kind='variadic' (engine-
  // concepts §18 Phase 5b).
  vector: (...xs: any[]) => opsModule.dispatch('vector', xs),
  // cat(...) — structural concatenation per spec §07. Three shape
  // classes; mixing is a runtime error (the type checker rejects
  // most mixes statically but the runtime check guards programmatic
  // cases). Like `vector`, cat lives in ARITH_OPS so fixed-phase
  // pre-eval and fn-body evaluations can compute it, but it is NOT
  // listed in EVALUABLE_OPS — cat of stochastic refs produces a
  // per-atom vector, which doesn't fit the scalar-per-atom worker
  // contract. Vector-valued stochastic bindings have their own
  // tuple / array materialiser paths.
  // rowstack(vs) — turn a vector of vectors into a matrix where the
  // input vectors become rows. colstack does the same but as columns.
  // Spec §07. All input vectors must have the same length.
  // rowstack / colstack lift a vector-of-vectors into a true rank-2
  // matrix. Per spec §03 "vectors of vectors are not interpreted as
  // matrices implicitly, but can be turned into matrices explicitly
  // using rowstack or colstack" — so the result MUST be a shape-
  // explicit Value (rank=2), not just a nested array. Without this,
  // `mul`/`add`/`sub` on rowstack outputs would fall through the
  // valueLib.isValue branch and yield NaN.
  rowstack: (vs: any) => {
    // Accept BOTH input forms (engine-concepts §2.1 C7):
    //   - Legacy JS array of inner Values / Float64Arrays / JS arrays
    //   - Tagged nested-vector Value: shape=[N, k], outerRank=1.
    //     This is what `vector(V1, V2, …)` now produces when its
    //     args are themselves Values.
    // Both denote the same vec-of-vecs; output is always a flat
    // rank-2 matrix Value (no outerRank tag — every axis is a
    // loop axis at the matrix level).
    // Type inference proves the argument is a vector of vectors, so a rank-2
    // Value is one whatever its outerRank tag. Variate binding in the
    // density path drops the tag.
    if (valueLib.isValue(vs) && vs.shape.length === 2) {
      return valueLib.promoteNestedToMatrix(valueLib._logicalDense(vs));
    }
    if (valueLib.isValue(vs) ? valueLib.numel(vs.shape) === 0 : Array.isArray(vs) && vs.length === 0) {
      return { shape: [0, 0], data: new Float64Array(0) };
    }
    if (!Array.isArray(vs)) _refuseStackInput('rowstack', vs);
    const m = vs.length;
    const firstRow = vs[0];
    const n = valueLib.isValue(firstRow) ? firstRow.shape[firstRow.shape.length - 1]
                                          : firstRow.length;
    const out = _stackOut(m * n);
    for (let i = 0; i < m; i++) {
      const row = vs[i];
      const rowLen = valueLib.isValue(row) ? row.shape[row.shape.length - 1] : row.length;
      if (rowLen !== n) {
        throw new Error('rowstack: row length mismatch at index ' + i);
      }
      for (let j = 0; j < n; j++) _stackCell(out, i * n + j, row, j);
    }
    return _stackResult(out, [m, n]);
  },
  colstack: (vs: any) => {
    // Symmetric to rowstack but writes the input columns into the
    // output matrix's columns (i.e. transposes the storage layout).
    // For a tagged nested-vector Value the row-major storage holds
    // each "column" contiguously, so we must walk it explicitly
    // rather than just stripping the tag.
    if (valueLib.isValue(vs) && vs.shape.length === 2) {
      const colsN = vs.shape[0];
      const m = vs.shape[1];
      const out = _stackOut(m * colsN);
      const columns = valueLib._logicalDense(vs);
      if (valueLib.isComplexValue(columns)) out.im = new Float64Array(m * colsN);
      for (let c = 0; c < colsN; c++) {
        for (let i = 0; i < m; i++) {
          _stackCell(out, i * colsN + c, columns, c * m + i);
        }
      }
      return _stackResult(out, [m, colsN]);
    }
    if (valueLib.isValue(vs) ? valueLib.numel(vs.shape) === 0 : Array.isArray(vs) && vs.length === 0) {
      return { shape: [0, 0], data: new Float64Array(0) };
    }
    if (!Array.isArray(vs)) _refuseStackInput('colstack', vs);
    const cols = vs.length;
    const firstCol = vs[0];
    const m = valueLib.isValue(firstCol) ? firstCol.shape[firstCol.shape.length - 1]
                                          : firstCol.length;
    const out = _stackOut(m * cols);
    for (let c = 0; c < cols; c++) {
      const col = vs[c];
      const colLen = valueLib.isValue(col) ? col.shape[col.shape.length - 1] : col.length;
      if (colLen !== m) {
        throw new Error('colstack: column length mismatch at index ' + c);
      }
      for (let r = 0; r < m; r++) _stackCell(out, r * cols + c, col, r);
    }
    return _stackResult(out, [m, cols]);
  },
  // ---- Linear algebra (spec §07) ------------------------------------
  // Ops dispatch on Value
  // inputs. Value path bridges through nested-array form for the
  // matrix-decomposition algorithms (atom-indep one-shot ops; the
  // realloc cost is negligible against the algorithm work). transpose
  // and adjoint use the free Klein-4 tag flip on Value input (no
  // data allocation).
  //
  // Legacy nested-JS-array inputs continue to work unchanged — the
  // existing linear-algebra test suite exercises them via the IR
  // pipeline. Materialisers produce Values, so the
  // Value path becomes the default.
  //
  // Matrices in legacy form are nested JS arrays (row-major):
  // M[i][j] is row i, col j. Vectors are flat JS arrays.
  // Migrated to ops-declarations.ts as kind='rank-polymorphic'
  // (engine-concepts §18 Phase 5a). The dispatcher hands the input
  // to `logical` as-is — atom-batched callers wrap with explicit
  // `broadcast(fn(transpose(_)), …)`.
  transpose: (M: any) => opsModule.dispatch('transpose', [M]),
  adjoint:   (M: any) => opsModule.dispatch('adjoint',   [M]),
  // Migrated to ops-declarations.ts (engine-concepts §18 Phase 2);
  // these entries delegate so direct ARITH_OPS callers (mat-*, tests)
  // keep working with the single-sourced implementation.
  trace:      (M: any): any => opsModule.dispatch('trace', [M]),
  diagmat:    (v: any): any => opsModule.dispatch('diagmat', [v]),
  self_outer: (v: any): any => opsModule.dispatch('self_outer', [v]),
  // Migrated to ops-declarations.ts (engine-concepts §18 Phase 2);
  // these entries delegate so direct ARITH_OPS callers keep working.
  cross:     (a: any, b: any): any => opsModule.dispatch('cross', [a, b]),
  det:       (A: any): any => opsModule.dispatch('det', [A]),
  logabsdet: (A: any): any => opsModule.dispatch('logabsdet', [A]),
  inv:       (A: any): any => opsModule.dispatch('inv', [A]),
  // Engine-internal metricsum symmetry guard (engine-concepts §23) —
  // dispatch shim mirroring `inv`. Throws on non-symmetric / non-
  // square metrics; returns the input unchanged on success.
  _ms_check_symmetric: (A: any): any => opsModule.dispatch('_ms_check_symmetric', [A]),
  // Migrated to ops-declarations.ts as kind='rank-polymorphic'
  // (engine-concepts §18 Phase 5a): A is square matrix, b is
  // vector OR matrix. The dispatcher passes both through to logical
  // as-is.
  linsolve: (A: any, b: any): any => opsModule.dispatch('linsolve', [A, b]),
  // Migrated to ops-declarations.ts (engine-concepts §18 Phase 2).
  lower_cholesky: (A: any): any => opsModule.dispatch('lower_cholesky', [A]),
  // qr(A) → record(Q, R) (spec §07 "Linear algebra"), the Householder QR.
  qr: (A: any): any => require('./ext-linalg.ts')._qr(A),
  row_gram:       (A: any): any => opsModule.dispatch('row_gram',       [A]),
  col_gram:       (A: any): any => opsModule.dispatch('col_gram',       [A]),
  // quadform(A, x) — quadratic form xᵀ A x (spec §07). Implemented
  // as the closed-form composition `dot(x, mul(A, x))`. Numerically
  // stable; reuses the existing matvec + inner-product dispatch
  // (auto-batched: if x is atom-batched, mul(A, x) routes through
  // the rank-2 × rank-1 atom-aware variant and the dot folds via
  // the elementwise + sum pair).
  quadform:       (A: any, x: any): any => {
    const matrix = valueLib.asValue(A);
    const vector = valueLib.asValue(x);
    valueLib.requireMatrix(matrix, 'quadform');
    const Ax = valueOps.mul(matrix, vector);
    if (valueLib.isComplexValue(Ax)) return valueOps.mul(valueLib.adjoint(vector), Ax);
    const elem = valueOps.mulElem(vector, Ax);
    // Reduce to scalar — sum over all dims (rank-1 input has only
    // one).
    const data = elem.data;
    let s = 0;
    for (let i = 0; i < data.length; i++) s += data[i];
    return s;
  },
  // array(data, size, dimorder) — n-D array from a flat data vector
  // per spec §07. size is an n-vector of positive dimensions;
  // dimorder is a permutation of [1..n] listing axes from slowest- to
  // fastest-varying as `data` is traversed. dimorder = [1,2,...,n]
  // is row-major (C order); reversed is column-major (Fortran).
  //
  // dimorder doesn't imply memory layout in FlatPPL — it only
  // specifies how the vector of elements fills the n-D shape.
  array: (data: any, size: any, dimorder: any) => {
    // Spec §07 explicit rank-N constructor. Result is a shape-explicit
    // rank-N Value per the §2.1 contract (formerly a nested JS array,
    // which conflated rank-2 results with rank-1-of-rank-1 vector-of-
    // vectors).
    const sizeArr = valueLib.isValue(size) ? Array.from(size.data) : Array.from(size);
    const doArr = valueLib.isValue(dimorder) ? Array.from(dimorder.data)
                                              : Array.from(dimorder);
    const source = valueLib._logicalDense(valueLib.asValue(data));
    const dataArr = source.data;
    const n = sizeArr.length;
    if (doArr.length !== n) {
      throw new Error('array: dimorder length ' + doArr.length
        + ' must match size length ' + n);
    }
    let total = 1;
    for (let i = 0; i < n; i++) total *= ((sizeArr[i] as number) | 0);
    const dataLen = source.shape[0];
    if (dataLen !== total) {
      throw new Error('array: prod(size) = ' + total
        + ' does not match data length ' + dataLen);
    }
    if (n === 0) return valueLib._sliceRow(source, 0);
    const shape = sizeArr.map((x: any) => (x | 0));
    const cell = source.shape.slice(1);
    const width = valueLib.numel(cell);
    const result = (data: Float64Array, im?: Float64Array) => {
      const out = { shape: [...shape, ...cell], data, ...(im ? { im } : {}) };
      return cell.length ? valueLib.setLevels(out, [n, ...valueLib.levelAxesOf(source).slice(1)]) : out;
    };
    // Fast path: dimorder is the identity (1, 2, ..., n) — data is
    // already row-major in shape order.
    let identity = true;
    for (let i = 0; i < n; i++) {
      if (((doArr[i] as number) | 0) !== i + 1) { identity = false; break; }
    }
    if (identity) return result(dataArr.slice(), source.im?.slice());
    // Permuted dimorder — decode each linear-in-input index into the
    // output's row-major position.
    const stridesInDimorder = new Array(n);
    let strideAcc = 1;
    for (let i = n - 1; i >= 0; i--) {
      stridesInDimorder[i] = strideAcc;
      strideAcc *= shape[((doArr[i] as number) | 0) - 1];
    }
    // Row-major strides on the output shape.
    const outStrides = new Array(n);
    let oacc = 1;
    for (let i = n - 1; i >= 0; i--) { outStrides[i] = oacc; oacc *= shape[i]; }
    const coord = new Array(n);
    const out = new Float64Array(dataArr.length);
    const im = source.im && new Float64Array(dataArr.length);
    for (let k = 0; k < total; k++) {
      let rem = k;
      for (let i = 0; i < n; i++) {
        const axis = ((doArr[i] as number) | 0) - 1;
        const stride = stridesInDimorder[i];
        coord[axis] = Math.floor(rem / stride) % shape[axis];
        rem %= stride;
      }
      let outIdx = 0;
      for (let a = 0; a < n; a++) outIdx += coord[a] * outStrides[a];
      for (let j = 0; j < width; j++) {
        out[outIdx * width + j] = dataArr[k * width + j];
        if (im) im[outIdx * width + j] = source.im[k * width + j];
      }
    }
    return result(out, im);
  },
  // fill(x, size) — array of shape `size` filled with x. `size` is
  // either a positive integer (1-D shape) or a vector of positive
  // integers (multi-axis shape). Per spec §07; result is a shape-
  // explicit Value (engine-concepts §2.1).
  fill: (x: any, size: any) => {
    const dims = _sizeAsDims(size);
    const total = dims.reduce((a, b) => a * b, 1);
    // Complex literals and scalar broadcasts can retain the JS-array form.
    if (Array.isArray(x)) x = valueLib.asValue(x);
    // An array `x` fills an array of arrays (§07 "scalar or array"): every
    // cell is a copy of x, so the result nests with x's axes inside.
    if (valueLib.isValue(x) && x.shape.length > 0) {
      const X = valueLib._logicalDense(x);
      const n = X.data.length;
      const d = new Float64Array(total * n);
      for (let i = 0; i < total; i++) d.set(X.data, i * n);
      const out: any = valueLib.setLevels({ shape: [...dims, ...X.shape], data: d }, [dims.length]);
      if (valueLib.isComplexValue(X)) {
        out.im = new Float64Array(total * n);
        for (let i = 0; i < total; i++) out.im.set(X.im, i * n);
        out.dtype = 'complex';
      }
      return out;
    }
    if (_isComplex(x) || valueLib.isComplexValue(x)) {
      const z = valueLib.readComplex(valueLib.asValue(x));
      return valueLib.complexValue(new Float64Array(total).fill(z.re[0]),
        new Float64Array(total).fill(z.im[0]), dims);
    }
    const d = new Float64Array(total);
    const v = (x === true) ? 1 : (x === false) ? 0 : +x;
    d.fill(v);
    return { shape: dims, data: d };
  },
  zeros: (size: any) => {
    const dims = _sizeAsDims(size);
    const total = dims.reduce((a, b) => a * b, 1);
    return { shape: dims, data: new Float64Array(total) };
  },
  ones: (size: any) => {
    const dims = _sizeAsDims(size);
    const total = dims.reduce((a, b) => a * b, 1);
    const d = new Float64Array(total);
    d.fill(1);
    return { shape: dims, data: d };
  },
  // eye(n) — n × n identity matrix. Spec §07. Returns a structured
  // (diag-stored) Value.
  eye: (n: any) => {
    const k = n | 0;
    if (k <= 0) return { shape: [0, 0], data: new Float64Array(0) };
    const d = new Float64Array(k);
    d.fill(1);
    return valueLib.diagMatrix(d);
  },
  // onehot(i, n) — length-n basis vector with 1 at position i (1-based
  // per FlatPPL convention). Spec §07.
  onehot: (i: any, n: any) => {
    const idx = i | 0;
    const k = n | 0;
    if (k <= 0) return { shape: [0], data: new Float64Array(0) };
    if (idx < 1 || idx > k) {
      throw new Error('onehot: index ' + idx + ' out of range [1, ' + k + ']');
    }
    const data = new Float64Array(k);
    data[idx - 1] = 1;
    return { shape: [k], data: data };
  },
  // Scalar restrictors (spec §07). Identity at runtime; static typing
  // catches domain violations at type-check time when they're
  // discernible. The runtime versions check the obvious cases.
  boolean: valueOps._booleanScalar,
  integer: valueOps._integerScalar,
  // string(x): the identity on strings (spec §07).
  string: (x: any): any => {
    if (typeof x !== 'string') throw new Error('string: argument must be a string');
    return x;
  },
  // linspace(from, to, n) — endpoint-inclusive range of n real numbers
  // evenly spaced from `from` to `to`. n=1 returns [from]; both endpoints
  // are included exactly (not computed via accumulating step). Spec §07.
  // Result is a rank-1 Value (engine-concepts §2.1).
  linspace: (from: any, to: any, n: any) => {
    const k = n | 0;
    if (k <= 0) return { shape: [0], data: new Float64Array(0) };
    const data = new Float64Array(k);
    if (k === 1) { data[0] = +from; return { shape: [1], data }; }
    const lo = +from, hi = +to;
    for (let i = 0; i < k; i++) {
      // Use the parametric form (1−t)·lo + t·hi so the endpoints land
      // exactly on lo and hi without floating-point drift.
      const t = i / (k - 1);
      data[i] = (1 - t) * lo + t * hi;
    }
    return { shape: [k], data };
  },
  // extlinspace(from, to, n) — like linspace but with -inf and +inf
  // prepended/appended. Useful for overflow-bin definitions in binned
  // analyses. Spec §07.
  extlinspace: (from: any, to: any, n: any) => {
    const k = n | 0;
    if (k <= 0) {
      const d0 = new Float64Array(2);
      d0[0] = -Infinity; d0[1] = Infinity;
      return { shape: [2], data: d0 };
    }
    const data = new Float64Array(k + 2);
    data[0] = -Infinity;
    data[k + 1] = Infinity;
    if (k === 1) { data[1] = +from; return { shape: [k + 2], data }; }
    const lo = +from, hi = +to;
    for (let i = 0; i < k; i++) {
      const t = i / (k - 1);
      data[i + 1] = (1 - t) * lo + t * hi;
    }
    return { shape: [k + 2], data };
  },
  // partition(xs, spec) — split a vector into groups. spec may be a
  // positive integer (equal-size groups) or a vector of positive
  // integers (custom group sizes). Spec §07. Returns a vector of
  // sub-vectors (JS arrays of JS arrays).
  // partition(xs, spec) — split a vector into groups. Spec §07 result
  // is a "vector of vectors" — per spec §03 this is NOT a matrix. The
  // runtime rep is a JS array of rank-1 Value vectors.
  partition: (xs: any, spec: any) => {
    const src = valueLib.isValue(xs) ? xs.data : xs;
    const n = src.length;
    if (typeof spec === 'number') {
      const k = spec | 0;
      if (k <= 0) throw new Error('partition: group size must be positive, got ' + k);
      if (n % k !== 0) {
        throw new Error('partition: length ' + n + ' not divisible by group size ' + k);
      }
      const groups = n / k;
      const out = new Array(groups);
      for (let g = 0; g < groups; g++) {
        const d = new Float64Array(k);
        for (let i = 0; i < k; i++) d[i] = +src[g * k + i];
        out[g] = { shape: [k], data: d };
      }
      return out;
    }
    const specSrc = valueLib.isValue(spec) ? spec.data : spec;
    if (Array.isArray(specSrc) || (specSrc && specSrc.BYTES_PER_ELEMENT)) {
      let total = 0;
      for (let i = 0; i < specSrc.length; i++) total += (specSrc[i] | 0);
      if (total !== n) {
        throw new Error('partition: spec sums to ' + total + ' but vector length is ' + n);
      }
      const out = new Array(specSrc.length);
      let cursor = 0;
      for (let g = 0; g < specSrc.length; g++) {
        const sz = specSrc[g] | 0;
        const d = new Float64Array(sz);
        for (let i = 0; i < sz; i++) d[i] = +src[cursor + i];
        out[g] = { shape: [sz], data: d };
        cursor += sz;
      }
      return out;
    }
    throw new Error('partition: spec must be a positive integer or a vector of positive integers');
  },
  // reverse(xs) — reverse element order in a vector or rows in a table.
  reverse: (xs: any) => {
    // §07: "reverses the order of elements in a vector or rows in a table."
    if (xs && xs.__table__ === true) return _reverseTableRows(xs);
    if (valueLib.isValue(xs) && xs.shape.length > 1 && xs.outerRank === 1) {
      return _reverseColumnRows(xs);
    }
    if (valueLib.isValue(xs) && xs.shape.length === 1) {
      const n = xs.shape[0];
      const out = new Float64Array(n);
      for (let i = 0; i < n; i++) out[n - 1 - i] = xs.data[i];
      return { shape: [n], data: out };
    }
    if (xs && xs.BYTES_PER_ELEMENT) {
      const n = xs.length;
      const out = new Float64Array(n);
      for (let i = 0; i < n; i++) out[n - 1 - i] = xs[i];
      return { shape: [n], data: out };
    }
    if (Array.isArray(xs)) {
      const out = new Array(xs.length);
      for (let i = 0; i < xs.length; i++) out[xs.length - 1 - i] = xs[i];
      return out;
    }
    throw new Error('reverse: argument must be a vector');
  },
  // tile(A, size) — repeat A along each axis. `size` is a positive
  // integer (rank-1 A) or a vector of positive integers (one per
  // axis, must match A's rank). Result is a rank-equal Value with
  // shape elementwise (A.shape * size). Spec §07.
  tile: (A: any, size: any) => {
    const aV = valueLib.isValue(A) ? valueLib.densify(A) : valueLib.asValue(A);
    const reps = _sizeAsDims(size);
    if (reps.length !== aV.shape.length) {
      throw new Error('tile: size length ' + reps.length
        + ' must match A.rank = ' + aV.shape.length);
    }
    const outShape = aV.shape.map((d: number, i: number) => d * reps[i]);
    const outLen = outShape.reduce((a: number, b: number) => a * b, 1);
    const out = new Float64Array(outLen);
    // Row-major strides for A and out.
    const aStrides = new Array(aV.shape.length);
    let acc = 1;
    for (let i = aV.shape.length - 1; i >= 0; i--) {
      aStrides[i] = acc; acc *= aV.shape[i];
    }
    const oStrides = new Array(outShape.length);
    acc = 1;
    for (let i = outShape.length - 1; i >= 0; i--) {
      oStrides[i] = acc; acc *= outShape[i];
    }
    // Walk the OUTPUT index in row-major order; for each coordinate,
    // its position in A is (oi mod A.shape[axis]).
    const coord = new Array(outShape.length).fill(0);
    for (let k = 0; k < outLen; k++) {
      let aIdx = 0;
      for (let ax = 0; ax < outShape.length; ax++) {
        aIdx += (coord[ax] % aV.shape[ax]) * aStrides[ax];
      }
      out[k] = aV.data[aIdx];
      // Increment coord (least-significant axis first).
      for (let ax = outShape.length - 1; ax >= 0; ax--) {
        coord[ax]++;
        if (coord[ax] < outShape[ax]) break;
        coord[ax] = 0;
      }
    }
    return { shape: outShape, data: out };
  },
  // splitblocks(A, blocksize) — split A into a nested array of
  // equal-shaped blocks. blocksize is a scalar (rank-1 A) or a
  // vector of positive integers (must divide A's shape elementwise).
  // The outer-shape is A.shape ⊘ blocksize; each inner block has
  // shape blocksize. Spec §07.
  splitblocks: (A: any, blocksize: any) => {
    const aV = valueLib.isValue(A) ? valueLib.densify(A) : valueLib.asValue(A);
    const bs = _sizeAsDims(blocksize);
    if (bs.length !== aV.shape.length) {
      throw new Error('splitblocks: blocksize length ' + bs.length
        + ' must match A.rank = ' + aV.shape.length);
    }
    const outerShape: number[] = [];
    for (let i = 0; i < bs.length; i++) {
      if (bs[i] <= 0 || aV.shape[i] % bs[i] !== 0) {
        throw new Error('splitblocks: axis ' + i + ' size ' + aV.shape[i]
          + ' is not divisible by blocksize ' + bs[i]);
      }
      outerShape.push(aV.shape[i] / bs[i]);
    }
    const aStrides = new Array(aV.shape.length);
    let acc = 1;
    for (let i = aV.shape.length - 1; i >= 0; i--) {
      aStrides[i] = acc; acc *= aV.shape[i];
    }
    function buildBlock(blockCoord: number[]): any {
      const bsize = bs.reduce((a: number, b: number) => a * b, 1);
      const data = new Float64Array(bsize);
      const inner = new Array(bs.length).fill(0);
      const bStrides = new Array(bs.length);
      let ba = 1;
      for (let i = bs.length - 1; i >= 0; i--) { bStrides[i] = ba; ba *= bs[i]; }
      for (let k = 0; k < bsize; k++) {
        let aIdx = 0;
        for (let ax = 0; ax < bs.length; ax++) {
          aIdx += (blockCoord[ax] * bs[ax] + inner[ax]) * aStrides[ax];
        }
        data[k] = aV.data[aIdx];
        for (let ax = bs.length - 1; ax >= 0; ax--) {
          inner[ax]++;
          if (inner[ax] < bs[ax]) break;
          inner[ax] = 0;
        }
      }
      return { shape: bs.slice(), data };
    }
    // §07: the outer array has rank(A) axes, each cell a block. Keep both in
    // one Value whose outerRank tag marks the outer axes, so a broadcast
    // iterates every outer axis and hands each block whole.
    const blockSize = bs.reduce((a: number, b: number) => a * b, 1);
    const blocks = outerShape.reduce((a: number, b: number) => a * b, 1);
    const data = new Float64Array(blocks * blockSize);
    const blockCoord = new Array(outerShape.length).fill(0);
    for (let k = 0; k < blocks; k++) {
      data.set(buildBlock(blockCoord).data, k * blockSize);
      for (let ax = outerShape.length - 1; ax >= 0; ax--) {
        blockCoord[ax]++;
        if (blockCoord[ax] < outerShape[ax]) break;
        blockCoord[ax] = 0;
      }
    }
    return valueLib.setLevels({ shape: outerShape.concat(bs), data }, [outerShape.length]);
  },
  // joinblocks(A) — inverse of splitblocks. A is a nested array of
  // equal-shape inner Values; result is a single Value whose shape
  // is the ELEMENTWISE PRODUCT of outer shape and inner shape (same
  // rank required). Spec §07.
  joinblocks: (A: any) => {
    A = _nestedCells(A);
    // Derive outer + inner shapes by walking the nested structure.
    const outerShape: number[] = [];
    let cur: any = A;
    while (Array.isArray(cur)) {
      outerShape.push(cur.length);
      cur = cur[0];
    }
    if (!valueLib.isValue(cur) && !(cur && cur.BYTES_PER_ELEMENT)
        && !Array.isArray(cur)) {
      throw new Error('joinblocks: innermost element must be an array/Value, '
        + 'got ' + (typeof cur));
    }
    const innerV = valueLib.isValue(cur) ? cur : valueLib.asValue(cur);
    const innerShape = innerV.shape.slice();
    if (outerShape.length !== innerShape.length) {
      throw new Error('joinblocks: outer rank (' + outerShape.length
        + ') must equal inner rank (' + innerShape.length + ')');
    }
    // Result shape is the ELEMENTWISE product (spec §07).
    const outShape = outerShape.map((d: number, i: number) => d * innerShape[i]);
    const outLen = outShape.reduce((a: number, b: number) => a * b, 1);
    const out = new Float64Array(outLen);
    // Output row-major strides.
    const oStrides = new Array(outShape.length);
    let acc = 1;
    for (let i = outShape.length - 1; i >= 0; i--) {
      oStrides[i] = acc; acc *= outShape[i];
    }
    function fillBlock(node: any, outerIdx: number[]) {
      if (Array.isArray(node)) {
        for (let i = 0; i < node.length; i++) {
          fillBlock(node[i], outerIdx.concat([i]));
        }
        return;
      }
      const block = valueLib.isValue(node) ? node : valueLib.asValue(node);
      if (block.shape.length !== innerShape.length
          || !block.shape.every((d: number, i: number) => d === innerShape[i])) {
        throw new Error('joinblocks: inner blocks must all share the same '
          + 'shape; got ' + JSON.stringify(block.shape)
          + ' vs expected ' + JSON.stringify(innerShape));
      }
      // Result entry at logical coordinate
      //   (outerIdx[ax] * innerShape[ax] + innerCoord[ax])
      // for each axis. Walk every innerCoord and write into out.
      const innerSize = innerShape.reduce((a: number, b: number) => a * b, 1);
      const ic = new Array(innerShape.length).fill(0);
      for (let k = 0; k < innerSize; k++) {
        let pos = 0;
        for (let ax = 0; ax < outShape.length; ax++) {
          pos += (outerIdx[ax] * innerShape[ax] + ic[ax]) * oStrides[ax];
        }
        out[pos] = block.data[k];
        for (let ax = innerShape.length - 1; ax >= 0; ax--) {
          ic[ax]++;
          if (ic[ax] < innerShape[ax]) break;
          ic[ax] = 0;
        }
      }
    }
    fillBlock(A, []);
    return { shape: outShape, data: out };
  },
  // blockdiagmat(mats) — block-diagonal matrix from a vector of
  // matrices. All off-diagonal blocks are zero. Result rows/cols
  // are the sums of input rows/cols. Spec §07.
  blockdiagmat: (mats: any) => {
    // Accept a JS array of matrices, a nested Value of them (`[A, B]`
    // evaluates to one, §2.1 outerRank) OR an empty rank-1 Value
    // (vector(...) with no args).
    mats = _nestedCells(mats);
    if (valueLib.isValue(mats)) {
      if (mats.shape.length === 1 && mats.shape[0] === 0) {
        return { shape: [0, 0], data: new Float64Array(0) };
      }
      throw new Error('blockdiagmat: argument must be a vector of matrices');
    }
    if (!Array.isArray(mats)) {
      throw new Error('blockdiagmat: argument must be a vector of matrices');
    }
    if (mats.length === 0) {
      return { shape: [0, 0], data: new Float64Array(0) };
    }
    const blocks: any[] = mats.map((m: any) => {
      const v = valueLib.isValue(m) ? valueLib.densify(m) : valueLib.asValue(m);
      if (v.shape.length !== 2) {
        throw new Error('blockdiagmat: each block must be a matrix, got shape='
          + JSON.stringify(v.shape));
      }
      return v;
    });
    let totalRows = 0, totalCols = 0;
    for (const b of blocks) { totalRows += b.shape[0]; totalCols += b.shape[1]; }
    const out = new Float64Array(totalRows * totalCols);
    let r0 = 0, c0 = 0;
    for (const b of blocks) {
      const [m, n] = b.shape;
      for (let i = 0; i < m; i++) {
        for (let j = 0; j < n; j++) {
          out[(r0 + i) * totalCols + (c0 + j)] = b.data[i * n + j];
        }
      }
      r0 += m; c0 += n;
    }
    return { shape: [totalRows, totalCols], data: out };
  },
  // bandedmat(v, rows) — matrix with `rows` rows where row i contains
  // v shifted right by i (zeros elsewhere). Result is rows × (rows +
  // length(v) - 1). Spec §07.
  bandedmat: (v: any, rows: any) => {
    const vV = valueLib.isValue(v) ? v : valueLib.asValue(v);
    if (vV.shape.length !== 1) {
      throw new Error('bandedmat: v must be a rank-1 vector');
    }
    const k = vV.shape[0];
    const m = (+rows) | 0;
    if (m <= 0) throw new Error('bandedmat: rows must be a positive integer, got ' + rows);
    const cols = m + k - 1;
    const out = new Float64Array(m * cols);
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < k; j++) {
        out[i * cols + i + j] = vV.data[j];
      }
    }
    return { shape: [m, cols], data: out };
  },
  // conv(v, kernel) — 1-D valid-mode convolution. Spec §07:
  //   result_i = ⟨ v[i : i + K - 1], reverse(kernel) ⟩
  // No padding / striding / windowing; requires lengthof(kernel)
  // ≤ lengthof(v). Result length = lengthof(v) − K + 1.
  conv: (v: any, kernel: any) => {
    const vV = valueLib.isValue(v) ? v : valueLib.asValue(v);
    const kV = valueLib.isValue(kernel) ? kernel : valueLib.asValue(kernel);
    if (vV.shape.length !== 1 || kV.shape.length !== 1) {
      throw new Error('conv: both arguments must be rank-1 vectors');
    }
    const n = vV.shape[0], K = kV.shape[0];
    if (K > n) {
      throw new Error('conv: kernel length (' + K + ') > vector length (' + n + ')');
    }
    const outLen = n - K + 1;
    const out = new Float64Array(outLen);
    for (let i = 0; i < outLen; i++) {
      let s = 0;
      // Σ v[i+j] · kernel[K-1-j]  for j=0..K-1
      for (let j = 0; j < K; j++) s += vV.data[i + j] * kV.data[K - 1 - j];
      out[i] = s;
    }
    return { shape: [outLen], data: out };
  },
  // crosscorr(v, kernel) — 1-D valid-mode cross-correlation. Same
  // shape as `conv` but kernel is NOT reversed. Spec §07.
  crosscorr: (v: any, kernel: any) => {
    const vV = valueLib.isValue(v) ? v : valueLib.asValue(v);
    const kV = valueLib.isValue(kernel) ? kernel : valueLib.asValue(kernel);
    if (vV.shape.length !== 1 || kV.shape.length !== 1) {
      throw new Error('crosscorr: both arguments must be rank-1 vectors');
    }
    const n = vV.shape[0], K = kV.shape[0];
    if (K > n) {
      throw new Error('crosscorr: kernel length (' + K + ') > vector length (' + n + ')');
    }
    const outLen = n - K + 1;
    const out = new Float64Array(outLen);
    for (let i = 0; i < outLen; i++) {
      let s = 0;
      for (let j = 0; j < K; j++) s += vV.data[i + j] * kV.data[j];
      out[i] = s;
    }
    return { shape: [outLen], data: out };
  },
  // diag(A, k) — extract the k-th diagonal of a matrix A as a
  // vector. k=0 main diagonal, k>0 super-diagonals, k<0 sub-
  // diagonals. Spec §07.
  diag: (A: any, k: number) => {
    const aV = valueLib._logicalDense(valueLib.asValue(A));
    if (aV.shape.length !== 2) {
      throw new Error('diag: argument must be a rank-2 matrix, got shape='
        + JSON.stringify(aV.shape));
    }
    if (!Number.isInteger(k)) throw new Error('diag: k must be an integer');
    const [m, n] = aV.shape;
    // Diagonal k starts at (i, j) = (max(-k, 0), max(k, 0)) and runs
    // while both i < m and j < n.
    const iStart = k < 0 ? -k : 0;
    const jStart = k > 0 ?  k : 0;
    const len = Math.max(0, Math.min(m - iStart, n - jStart));
    const out = new Float64Array(len);
    const im = valueLib.isComplexValue(aV) ? new Float64Array(len) : null;
    for (let t = 0; t < len; t++) {
      const index = (iStart + t) * n + jStart + t;
      out[t] = aV.data[index];
      if (im) im[t] = aV.im[index];
    }
    return im ? valueLib.complexValue(out, im, [len]) : { shape: [len], data: out };
  },
  // addaxes(A, n_leading, n_trailing) — reshape A by inserting
  // n_leading singular (size-1) axes before A's axes and n_trailing
  // after (spec §07). Size-1 axes leave numel and the flat buffer
  // unchanged, so this is a ZERO-COPY shape rewrite on the Value —
  // the same lazy-metadata pattern as the Klein-4 transpose tag.
  // It is the explicit, layout-agnostic alternative to implicit
  // NumPy/Julia axis insertion in `broadcast` (spec commit 87c9be1):
  // addaxes(b,1,0) gives NumPy-style alignment, addaxes(b,0,1)
  // Julia-style — the engine never picks for the user.
  addaxes: (A: any, nLeading: any, nTrailing: any) => {
    const _intAxis = (x: any, what: any) => {
      const n = (x && Array.isArray(x.shape) && x.data) ? x.data[0] : +x;
      if (!Number.isInteger(n) || n < 0) {
        throw new Error('addaxes: ' + what +
          ' must be a non-negative integer, got ' + x);
      }
      return n;
    };
    const nl = _intAxis(nLeading, 'n_leading');
    const nt = _intAxis(nTrailing, 'n_trailing');
    const v = valueLib.asValue(A);
    if (valueLib.isTransposeView(v)) {
      // addaxes is a logical-shape rewrite; composing it with a
      // pending transpose/adjoint tag would make "last two axes"
      // ambiguous. Apply addaxes to a non-transposed array.
      throw new Error('addaxes: argument is a transposed/adjoint view; '
        + 'addaxes operates on logical (non-transposed) array shape');
    }
    // Reshape the outer array. The cell dimensions are stored in the same
    // shape vector but are not axes of A (§03 arrays of arrays).
    const levels = valueLib.levelAxesOf(v);
    const rank = levels[0] ?? v.shape.length;
    const shape = [
      ...new Array(nl).fill(1), ...v.shape.slice(0, rank),
      ...new Array(nt).fill(1), ...v.shape.slice(rank),
    ];
    const out: any = { shape: shape, data: v.data };     // shared buffer
    if (v.dtype) out.dtype = v.dtype;
    if (v.im instanceof Float64Array) out.im = v.im;     // complex rides along
    if (levels.length > 0) levels[0] += nl + nt;
    return valueLib.setLevels(out, levels);
  },
  // Migrated to ops-declarations.ts as kind='variadic' (engine-
  // concepts §18 Phase 5b).
  cat: (...xs: any[]) => opsModule.dispatch('cat', xs),
  // Reductions over an array. Spec §07:
  //   sum / mean / prod  — real or complex arrays (any rank)
  //   var / std          — real arrays (any rank)
  //   maximum / minimum  — real arrays (any rank)
  //   lengthof           — vectors, tables
  //   sizeof             — vectors, arrays (any rank)
  // For complex Values the reduction operates on the parallel re/im
  // buffers (applying the conjugation bit lazily where needed). All
  // reductions flatten over EVERY entry, so multi-dim inputs reduce
  // to a single scalar.
  sum: (a: any) => {
    if (a && a.__table__ === true) return _tableReduceOp(a, 'sum');
    const cplx = _complexVecParts(a);
    if (cplx) {
      let sR = 0, sI = 0;
      for (let i = 0; i < cplx.re.length; i++) {
        sR += cplx.re[i]; sI += cplx.im[i];
      }
      return complexScalar(sR, sI);
    }
    const arr = _arrLike(a);
    let s = 0;
    for (let i = 0; i < arr.length; i++) s += arr[i];
    return s;
  },
  // mean(xs) per spec §07 divides by the element count. n = 0 has no
  // count to divide by — the empty-array ruling makes this an error
  // rather than the 0/0 = NaN the formula would silently produce.
  mean: (a: any) => {
    if (a && a.__table__ === true) return _tableReduceOp(a, 'mean');
    const cplx = _complexVecParts(a);
    if (cplx) {
      const n = cplx.re.length;
      if (n === 0) throw new Error('mean: undefined for an empty array — the formula divides by the element count, which is 0 (spec §07)');
      let sR = 0, sI = 0;
      for (let i = 0; i < n; i++) { sR += cplx.re[i]; sI += cplx.im[i]; }
      return complexScalar(sR / n, sI / n);
    }
    const arr = _arrLike(a);
    if (arr.length === 0) throw new Error('mean: undefined for an empty array — the formula divides by the element count, which is 0 (spec §07)');
    let s = 0;
    for (let i = 0; i < arr.length; i++) s += arr[i];
    return s / arr.length;
  },
  prod: (a: any) => {
    if (a && a.__table__ === true) return _tableReduceOp(a, 'prod');
    const cplx = _complexVecParts(a);
    if (cplx) {
      let pR = 1, pI = 0;
      for (let i = 0; i < cplx.re.length; i++) {
        const r = cplx.re[i], j = cplx.im[i];
        const nR = pR * r - pI * j;
        const nI = pR * j + pI * r;
        pR = nR; pI = nI;
      }
      return complexScalar(pR, pI);
    }
    const arr = _arrLike(a);
    let p = 1;
    for (let i = 0; i < arr.length; i++) p *= arr[i];
    return p;
  },
  // lengthof(x) per spec §07: "number of elements (vector) / rows
  // (table)". Vectors are rank-1 arrays — for shape-explicit Values
  // we use shape[0]. Tables (record-of-columns) aren't yet first-class
  // in the engine runtime; if a record-like value reaches here we
  // return the first field's length, matching the spec's "rows" notion.
  lengthof: (a: any) => {
    if (valueLib.isValue(a)) return a.shape.length === 0 ? 1 : a.shape[0];
    // First-class table (spec §03): row count is explicit on the marker.
    if (a && a.__table__ === true) return a.nrows || 0;
    if (a && !Array.isArray(a) && typeof a === 'object'
        && a.BYTES_PER_ELEMENT === undefined) {
      // Legacy record-of-columns shape. Length = first column's length.
      // Kept for the rare callers that hand-construct this form.
      for (const k in a) {
        if (!Object.prototype.hasOwnProperty.call(a, k)) continue;
        const col = a[k];
        if (valueLib.isValue(col)) return col.shape[0];
        if (col && typeof col.length === 'number') return col.length;
      }
      return 0;
    }
    return _arrLike(a).length;
  },
  // sizeof returns a length-rank vector of the array's per-axis
  // dimensions. For 1-D vectors/typed arrays this is `[lengthof(a)]`;
  // for shape-tagged Values, the dims come from the shape. Spec §07.
  // Returned as a rank-1 Value per the engine-concepts §2.1 contract.
  sizeof: (a: any) => {
    function _packDims(dims: number[]): any {
      const out = new Float64Array(dims.length);
      for (let i = 0; i < dims.length; i++) out[i] = dims[i];
      return { shape: [dims.length], data: out };
    }
    // §07 gives `sizeof` the domain `vectors, arrays` — a table is neither, and
    // has no per-axis dimension vector to report. It used to fall through to
    // the empty-dims return below and hand back `[]` silently. Use `lengthof`
    // for a row count.
    if (a && a.__table__ === true) {
      throw new Error('sizeof: argument must be a vector or array (spec §07 '
        + 'domain: vectors, arrays); got a table — use lengthof for its row count');
    }
    // An array of arrays reports its outer extents only: §03 does not read a
    // vector of vectors as a matrix.
    if (valueLib.isValue(a)) return _packDims(a.shape.slice(0, valueLib.outerRankOf(a)));
    if (a == null) return _packDims([0]);
    if (typeof a === 'number') return _packDims([]);
    if (a.BYTES_PER_ELEMENT && typeof a.length === 'number') {
      return _packDims([a.length]);
    }
    if (Array.isArray(a)) {
      const dims: number[] = [];
      let cur: any = a;
      while (Array.isArray(cur)) {
        dims.push(cur.length);
        cur = cur[0];
      }
      return _packDims(dims);
    }
    return _packDims([]);
  },
  // indicesof / indicesof0 (spec §07) — axis indices for arrays /
  // vectors / tables. Implementation materialises a Float64Array
  // (engines may use lazy integer ranges per spec; JS has no
  // built-in range type, so a packed array is the simplest
  // realisation). 1-D / table → single rank-1 Value of length N.
  // Multi-axis array → tuple of per-axis index Values.
  indicesof:  (a: any) => _indicesOfImpl(a, /*zeroBased=*/ false),
  indicesof0: (a: any) => _indicesOfImpl(a, /*zeroBased=*/ true),
  // A NaN input propagates through the order operations (spec §07,
  // "NaN inputs"). `>`/`<` are false against NaN, so a plain running
  // comparison silently skips it — an explicit isNaN check is needed.
  maximum: (a: any) => {
    if (a && a.__table__ === true) return _tableReduceOp(a, 'maximum');
    const arr = _arrLike(a);
    let m = -Infinity;
    for (let i = 0; i < arr.length; i++) {
      const x = arr[i];
      if (Number.isNaN(x)) return NaN;
      if (x > m) m = x;
    }
    return m;
  },
  minimum: (a: any) => {
    if (a && a.__table__ === true) return _tableReduceOp(a, 'minimum');
    const arr = _arrLike(a);
    let m = Infinity;
    for (let i = 0; i < arr.length; i++) {
      const x = arr[i];
      if (Number.isNaN(x)) return NaN;
      if (x < m) m = x;
    }
    return m;
  },
  // median(xs) per spec §07: with order statistics x_(1) ≤ … ≤ x_(n),
  // x_((n+1)/2) for odd n and ½(x_(n/2) + x_(n/2+1)) for even n.
  // Reduces over EVERY element of an any-rank array (like maximum /
  // minimum), and column-wise over a table.
  //
  // n = 0 has no order statistics — the empty-array ruling makes this
  // an error, like mean/var/std/quantile over empty (TODO-flatppl-js.md).
  //
  // A NaN anywhere in the input propagates (spec §07, "NaN inputs").
  // The typed-array default sort pushes NaN to the END regardless of
  // its input position, so a post-sort scan would miss one seated
  // before the median index — the check runs on the unsorted array.
  median: (a: any) => {
    if (a && a.__table__ === true) return _tableReduceOp(a, 'median');
    const arr = _arrLike(a);
    for (let i = 0; i < arr.length; i++) if (Number.isNaN(arr[i])) return NaN;
    const s = _sortedCopy(arr);
    const n = s.length;
    if (n === 0) throw new Error('median: undefined for an empty array — no order statistic exists for 0 elements (spec §07)');
    const half = n >> 1;
    // Odd n: the single middle element (0-based index (n-1)/2 = half).
    // Even n: the mean of the two straddling it.
    return (n % 2 === 1) ? s[half] : 0.5 * (s[half - 1] + s[half]);
  },
  // quantile(xs, p) per spec §07: linear interpolation between order
  // statistics (Hyndman-Fan type 7 — the numpy / Julia default). With
  // h = (n−1)p + 1 and k = ⌊h⌋,
  //
  //   quantile(x, p) = x_(k) + (h − k)(x_(k+1) − x_(k)),
  //
  // "taking the second term to vanish when k = n". That guard is what
  // makes n = 1 and p = 1 work at all — x_(k+1) is off the end of the
  // vector in both cases.
  //
  // NOT a table reduction and NOT an aggregate-eligible reduction:
  // §07's Table-reductions paragraph and §04's eligible list both name
  // `median` and omit `quantile`, which is two-argument.
  quantile: (a: any, p: any) => {
    if (a && a.__table__ === true) {
      throw new Error('quantile: argument must be a real array (spec §07 '
        + 'domain: real arrays); got a table — §07 does not list quantile '
        + 'among the table reductions');
    }
    const q = +p;
    // §03: `interval(lo, hi)` is the CLOSED interval, so p = 0 and
    // p = 1 are in domain (§07 pins them to minimum / maximum).
    // Outside it the formula would extrapolate to a plausible-looking
    // number rather than an obvious NaN, so refuse instead.
    if (!(q >= 0 && q <= 1)) {
      throw new Error('quantile: p must lie in interval(0, 1) (spec §07); got ' + p);
    }
    // A NaN in xs propagates (spec §07, "NaN inputs"); check the
    // unsorted array — see the same note on `median`, above.
    const arr = _arrLike(a);
    for (let i = 0; i < arr.length; i++) if (Number.isNaN(arr[i])) return NaN;
    const s = _sortedCopy(arr);
    const n = s.length;
    if (n === 0) throw new Error('quantile: undefined for an empty array — no order statistic exists for 0 elements (spec §07)');
    const h = (n - 1) * q + 1;
    const k = Math.floor(h);
    // 1-based k → 0-based index k−1.
    if (k >= n) return s[n - 1];
    return s[k - 1] + (h - k) * (s[k] - s[k - 1]);
  },
  // lany / lall per spec §07: the lor- and land-reduction of a boolean
  // array. Order-invariant, so both reduce a table column-wise and both
  // are aggregate-eligible (spec §04). Booleans inside an array are
  // stored as 0 / 1 in the Float64Array (see `vector`), while a scalar
  // boolean is a JS boolean — truthiness reads both.
  //
  // Empty input returns each reduction's identity: `lany([])` is false
  // (nothing is true) and `lall([])` is true (vacuously) — RULED, per
  // flatppl-dev/empty-arrays-ruling.md's §07 "Logic and conditionals"
  // edit row (these are the forced lor-/land-reduction identities).
  lany: (a: any) => {
    if (a && a.__table__ === true) return _tableReduceOp(a, 'lany');
    const arr = _arrLike(a);
    for (let i = 0; i < arr.length; i++) if (arr[i]) return true;
    return false;
  },
  lall: (a: any) => {
    if (a && a.__table__ === true) return _tableReduceOp(a, 'lall');
    const arr = _arrLike(a);
    for (let i = 0; i < arr.length; i++) if (!arr[i]) return false;
    return true;
  },
  // Sample variance per spec §07 §sec:functions (line: `var | xs |
  // (1/(n-1)) Σ(xᵢ - x̄)²`). Bessel-corrected — divisor is n-1, not
  // n. n = 0 has none to divide by — the empty-array ruling makes that
  // an error, not the 0/0 the formula would otherwise produce.
  //
  // n = 1 also throws: §04 "Relationship to broadcasting" states var
  // and std "are undefined over a single element", and §07's own
  // formula gives 0/0 at n = 1 — the same undefined case as n = 0, not
  // a ruled 0. Matches the Rust StableHLO emitter's n < 2 refusal
  // (crates/stablehlo/src/norms.rs).
  var: (a: any) => {
    if (a && a.__table__ === true) return _tableReduceOp(a, 'var');
    const arr = _arrLike(a);
    const n = arr.length;
    if (n === 0) throw new Error('var: undefined for an empty array — the formula divides by n-1 samples, and there are none (spec §07)');
    if (n === 1) throw new Error('var: undefined over a single element — the formula\'s n-1 divisor is 0 (spec §04 "Relationship to broadcasting")');
    let s = 0;
    for (let i = 0; i < n; i++) s += arr[i];
    const mu = s / n;
    let v = 0;
    for (let i = 0; i < n; i++) { const d = arr[i] - mu; v += d * d; }
    return v / (n - 1);
  },
  // std = sqrt(var). Per spec §07 §sec:functions
  // (`std | xs | √var(x)`) so the Bessel correction in `var` flows
  // through, including the n = 0 and n = 1 errors (see the comment on
  // `var`, above).
  std: (a: any) => {
    if (a && a.__table__ === true) return _tableReduceOp(a, 'std');
    const arr = _arrLike(a);
    const n = arr.length;
    if (n === 0) throw new Error('std: undefined for an empty array — the formula divides by n-1 samples, and there are none (spec §07)');
    if (n === 1) throw new Error('std: undefined over a single element — the formula\'s n-1 divisor is 0 (spec §04 "Relationship to broadcasting")');
    let s = 0;
    for (let i = 0; i < n; i++) s += arr[i];
    const mu = s / n;
    let v = 0;
    for (let i = 0; i < n; i++) { const d = arr[i] - mu; v += d * d; }
    return Math.sqrt(v / (n - 1));
  },
  // cumsum / cumprod — per spec §07, rank-1 results. Returned as
  // shape-explicit Values per engine-concepts §2.1.
  cumsum: (a: any) => {
    const arr = _arrLike(a);
    const n = arr.length;
    const out = new Float64Array(n);
    let s = 0;
    for (let i = 0; i < n; i++) { s += arr[i]; out[i] = s; }
    return { shape: [n], data: out };
  },
  cumprod: (a: any) => {
    const arr = _arrLike(a);
    const n = arr.length;
    const out = new Float64Array(n);
    let p = 1;
    for (let i = 0; i < n; i++) { p *= arr[i]; out[i] = p; }
    return { shape: [n], data: out };
  },
  // cummax / cummin — running extrema (spec §07). Scans, so they
  // preserve their input's shape; an empty input gives an empty vector.
  //
  // A NaN input propagates (spec §07, "NaN inputs"): once `m` is NaN,
  // every later `x > m` / `x < m` is false, so `m` stays NaN through
  // the rest of the scan without a repeated isNaN check.
  cummax: (a: any) => {
    const arr = _arrLike(a);
    const n = arr.length;
    const out = new Float64Array(n);
    let m = n > 0 ? arr[0] : 0;
    for (let i = 0; i < n; i++) {
      if (Number.isNaN(arr[i])) m = NaN; else if (arr[i] > m) m = arr[i];
      out[i] = m;
    }
    return { shape: [n], data: out };
  },
  cummin: (a: any) => {
    const arr = _arrLike(a);
    const n = arr.length;
    const out = new Float64Array(n);
    let m = n > 0 ? arr[0] : 0;
    for (let i = 0; i < n; i++) {
      if (Number.isNaN(arr[i])) m = NaN; else if (arr[i] < m) m = arr[i];
      out[i] = m;
    }
    return { shape: [n], data: out };
  },
  // Norms and normalization (spec §07). All take a single vector
  // argument. Numerically stable forms — logsumexp uses the standard
  // shift-by-max trick so exp doesn't overflow on large entries.
  //
  // §07 gives all five the domain `real/complex vectors`, so each
  // branches on _complexVecParts and reduces over the per-element
  // modulus |v_i| = hypot(re_i, im_i).
  l1norm: (a: any) => {
    const z = _complexVecParts(a, false);
    if (z) {
      let s = 0;
      for (let i = 0; i < z.re.length; i++) s += Math.hypot(z.re[i], z.im[i]);
      return s;
    }
    const arr = _arrLike(a);
    let s = 0;
    for (let i = 0; i < arr.length; i++) s += Math.abs(arr[i]);
    return s;
  },
  l2norm: (a: any) => {
    const z = _complexVecParts(a, false);
    return z ? _l2Norm(z.re, z.im) : _l2Norm(_arrLike(a));
  },
  // linfnorm(v) = max_i |v_i| (spec §07). Empty input gives 0, the
  // same convention l1norm / l2norm reach as empty sums, and what
  // LinearAlgebra.norm(Float64[], Inf) returns.
  // A NaN component propagates (spec §07, "NaN inputs") — `mag > m` is
  // false against a NaN magnitude, so it needs its own isNaN check.
  linfnorm: (a: any) => {
    const z = _complexVecParts(a, false);
    if (z) {
      let m = 0;
      for (let i = 0; i < z.re.length; i++) {
        const mag = Math.hypot(z.re[i], z.im[i]);
        if (Number.isNaN(mag)) return NaN;
        if (mag > m) m = mag;
      }
      return m;
    }
    const arr = _arrLike(a);
    let m = 0;
    for (let i = 0; i < arr.length; i++) {
      const mag = Math.abs(arr[i]);
      if (Number.isNaN(mag)) return NaN;
      if (mag > m) m = mag;
    }
    return m;
  },
  // l1unit / l2unit — per spec §07, rank-1 normalized vectors. Over an
  // empty input the elementwise formula never evaluates a quotient, so
  // the result is vacuously the empty vector (empty-array ruling); the
  // zero-norm error stays for a non-empty input whose norm is 0.
  //
  // A complex input divides by its REAL norm, so the result stays a
  // complex vector: both parts scale by the same 1/‖v‖.
  l1unit: (a: any) => {
    const z = _complexVecParts(a);
    if (z) {
      let s = 0;
      for (let i = 0; i < z.re.length; i++) s += Math.hypot(z.re[i], z.im[i]);
      return _scaleComplexVec('l1unit', z, s);
    }
    const arr = _arrLike(a);
    if (arr.length === 0) return { shape: [0], data: new Float64Array(0) };
    let s = 0;
    for (let i = 0; i < arr.length; i++) s += Math.abs(arr[i]);
    if (s === 0) throw new Error('l1unit: zero-norm vector has no unit form');
    const out = new Float64Array(arr.length);
    for (let i = 0; i < arr.length; i++) out[i] = arr[i] / s;
    return { shape: [arr.length], data: out };
  },
  l2unit: (a: any) => {
    const z = _complexVecParts(a);
    if (z) return _scaleComplexVec('l2unit', z, _l2Norm(z.re, z.im));
    const arr = _arrLike(a);
    if (arr.length === 0) return { shape: [0], data: new Float64Array(0) };
    const r = _l2Norm(arr);
    if (r === 0) throw new Error('l2unit: zero-norm vector has no unit form');
    const out = new Float64Array(arr.length);
    for (let i = 0; i < arr.length; i++) out[i] = arr[i] / r;
    return { shape: [arr.length], data: out };
  },
  logsumexp: (a: any) => {
    const arr = _arrLike(a);
    const n = arr.length;
    let m = -Infinity;
    for (let i = 0; i < n; i++) m = Math.max(m, arr[i]);
    if (!Number.isFinite(m)) return m;
    let s = 0;
    for (let i = 0; i < n; i++) s += Math.exp(arr[i] - m);
    return m + Math.log(s);
  },
  softmax: (a: any) => _softmax('softmax', _arrLike(a)),
  logsoftmax: (a: any) => _softmax('logsoftmax', _arrLike(a)),
};

// §03 counts a transposed vector as a vector, and these §07 rows map a vector
// to a vector in place, so the result keeps the input's orientation. Only the
// orientation: the complex unit forms already read the logical (conjugated)
// values.
for (const op of ['cumsum', 'cumprod', 'cummax', 'cummin', 'l1unit', 'l2unit', 'softmax', 'logsoftmax']) {
  const f = (ARITH_OPS as any)[op];
  (ARITH_OPS as any)[op] = (a: any) => {
    const out = f(a);
    if ((a?.t === 'T' || a?.t === 'A') && valueLib.isValue(a) && a.shape.length === 1 && out?.shape) out.t = 'T';
    return out;
  };
}

function _refuseStackInput(op: string, vs: any): never {
  const shape = valueLib.isValue(vs) ? JSON.stringify(vs.shape) : typeof vs;
  throw new Error(op + ': expects a vector of vectors, got ' + shape);
}

// rowstack / colstack cells. A complex entry — a `{re, im}` scalar in a JS row,
// or a planar complex Value row — makes the matrix a planar complex Value; the
// real-only copy read `+{re, im}` as NaN and dropped a planar row's `im`.
function _stackOut(len: number): { re: Float64Array; im: Float64Array | null } {
  return { re: new Float64Array(len), im: null };
}
function _stackCell(out: any, k: number, src: any, j: number) {
  let re: number, im = 0;
  if (valueLib.isValue(src)) {
    re = src.data[j];
    if (src.im instanceof Float64Array) im = src.im[j];
  } else {
    const x = src[j];
    if (x && typeof x === 'object' && typeof x.re === 'number' && typeof x.im === 'number') {
      re = x.re; im = x.im;
    } else re = +x;
  }
  out.re[k] = re;
  if (im !== 0 || out.im) {
    if (!out.im) out.im = new Float64Array(out.re.length);
    out.im[k] = im;
  }
}
function _stackResult(out: any, shape: number[]) {
  return out.im ? valueLib.complexValue(out.re, out.im, shape) : { shape, data: out.re };
}

// _arrLike: unwrap Value to its underlying Float64Array data, or pass
// through Float64Array / JS array. Used by reductions (sum, mean,
// l1norm, etc.) so they handle Value inputs uniformly without
// branching on every loop iteration.
function _arrLike(v: any) {
  if (valueLib.isValue(v)) return valueLib.densify(v).data;
  return v;
}

/** §07 normalizations own their result outside a compiled program. */
function _softmax(op: 'softmax' | 'logsoftmax', arr: ArrayLike<number>) {
  const data = new Float64Array(arr.length);
  _softmaxInto(op, arr, 0, 1, arr.length, data, 0);
  return { shape: [arr.length], data };
}

/** §07. Read one logical vector and write into a disjoint dense span.
 * With a finite shift, NaN propagates through the normalization sum. */
function _softmaxInto(
  op: 'softmax' | 'logsoftmax', arr: ArrayLike<number>, offset: number, stride: number,
  n: number, out: Float64Array, start: number,
) {
  if (!n) return;
  let m = -Infinity;
  for (let i = 0; i < n; i++) {
    const x = arr[offset + i * stride];
    if (x > m) m = x;
  }
  if (m === Infinity) throw new Error(op + ': input contains +Infinity');
  if (m === -Infinity) {
    for (let i = 0; i < n; i++) {
      if (Number.isNaN(arr[offset + i * stride])) throw new Error(op + ': input contains NaN and no finite entries');
    }
    throw new Error(op + ': all-(-Infinity) input is undefined');
  }
  let sum = 0;
  if (op === 'softmax') {
    for (let i = 0; i < n; i++) {
      const weight = Math.exp(arr[offset + i * stride] - m);
      out[start + i] = weight;
      sum += weight;
    }
    for (let i = 0; i < n; i++) out[start + i] /= sum;
  } else {
    // Keep the shift separate so a large common offset cannot swallow log(sum).
    for (let i = 0; i < n; i++) sum += Math.exp(arr[offset + i * stride] - m);
    const logSum = Math.log(sum);
    for (let i = 0; i < n; i++) out[start + i] = (arr[offset + i * stride] - m) - logSum;
  }
}

/** Scaled sum of squares preserves §07's Euclidean norm at finite scales. */
function _l2Norm(re: ArrayLike<number>, im?: ArrayLike<number>): number {
  let scale = 0, sum = 1;
  const n = re.length;
  for (let i = 0; i < (im ? 2 * n : n); i++) {
    const x = Math.abs(i < n ? re[i] : im![i - n]);
    if (!Number.isFinite(x)) {
      if (Number.isNaN(x)) return NaN;
      scale = Infinity;
      continue;
    }
    if (x === 0 || scale === Infinity) continue;
    if (x > scale) {
      sum = 1 + sum * (scale / x) ** 2;
      scale = x;
    } else sum += (x / scale) ** 2;
  }
  return scale * Math.sqrt(sum);
}

// Logical (re, im) buffers of a complex VECTOR argument, or null when the
// argument carries no imaginary part. Used by the §07 norms, whose domain
// is `real/complex vectors`.
//
// A complex vector reaches here in either of the engine's two complex
// representations: the planar Value (`dtype: 'complex'`), or the JS array
// of scalar `{re, im}` objects that `vector(...)` falls back to when its
// elements are not plain numbers. Both are live — the second is what a
// surface `[complex(3.0, 4.0), 1.0]` produces — so a norm that reads only
// one of them still drops the imaginary half on the other.
//
// Returning null (rather than an all-zero `im`) keeps the real inputs on
// their existing single-buffer loops.
function _complexVecParts(v: any, logicalSign = true): { re: ArrayLike<number>, im: ArrayLike<number> } | null {
  // readComplex applies the lazy Klein-4 conjugation sign; reading `v.im`
  // raw would give a conjugate view the wrong imaginary sign.
  if (valueLib.isComplexValue(v)) {
    const dense = valueLib.densify(v);
    // Norms ignore conjugation, so they can borrow the stored imaginary part.
    return logicalSign ? valueLib.readComplex(dense) : { re: dense.data, im: dense.im };
  }
  if (!Array.isArray(v)) return null;
  let anyComplex = false;
  for (let i = 0; i < v.length; i++) {
    if (_isComplex(v[i])) { anyComplex = true; break; }
  }
  if (!anyComplex) return null;
  const re = new Float64Array(v.length);
  const im = new Float64Array(v.length);
  for (let i = 0; i < v.length; i++) {
    const e = v[i];
    if (_isComplex(e)) { re[i] = e.re; im[i] = e.im; }
    else { re[i] = +e; }
  }
  return { re, im };
}

// v / s for a complex vector and a real norm s — the shared tail of
// l1unit / l2unit on a complex input (spec §07). Both parts scale by the
// same 1/s, so the result is a complex Value of the same length.
function _scaleComplexVec(op: string, z: { re: ArrayLike<number>, im: ArrayLike<number> }, s: number) {
  const n = z.re.length;
  if (n === 0) return valueLib.complexValue(new Float64Array(0), new Float64Array(0), [0]);
  if (s === 0) throw new Error(op + ': zero-norm vector has no unit form');
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  for (let i = 0; i < n; i++) { re[i] = z.re[i] / s; im[i] = z.im[i] / s; }
  return valueLib.complexValue(re, im, [n]);
}

// Ascending copy of an array-like, for the order statistics (median /
// quantile). Copies because the operand may be a live Value buffer an
// in-place sort would corrupt, and goes through Float64Array so the
// sort is numeric — Array.prototype.sort with no comparator is
// LEXICOGRAPHIC, which would order [10, 9] as [10, 9].
function _sortedCopy(arrLike: any): Float64Array {
  const out = Float64Array.from(arrLike as any, (x: any) => +x);
  out.sort();
  return out;
}

/**
 * indicesof / indicesof0 implementation (spec §07). Produces axis
 * indices for arrays / vectors / tables, with a 0-based variant.
 *
 *   - 1-D vector / typed array         → rank-1 Value of length N
 *   - Multi-axis Value (rank ≥ 2)      → tuple of per-axis index
 *                                        Values (one per axis)
 *   - Nested JS array                  → tuple of per-axis indices
 *   - Record-of-columns (table)        → row indices (rank-1 Value)
 *   - Scalar / unknown shape           → empty rank-1 Value
 *
 * Engines may emit integer ranges per spec; the JS engine has no
 * built-in lazy range, so we materialise a Float64Array.
 */
function _indicesOfImpl(a: any, zeroBased: boolean): any {
  const offset = zeroBased ? 0 : 1;
  function _packRange(n: number): any {
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) out[i] = i + offset;
    return { shape: [n], data: out };
  }
  function _multiAxisTuple(dims: number[]): any {
    if (dims.length === 1) return _packRange(dims[0]);
    return dims.map(_packRange);
  }
  // A table Value — §07 `indicesof`: "For a table, returns the row indices."
  // This must precede the generic object walk below: a table is
  // `{__table__, columns, nrows}`, so that walk finds no column-shaped key
  // (it sees the boolean, the columns wrapper and the row count) and fell
  // through to an EMPTY range, silently.
  if (a && a.__table__ === true) {
    if (typeof a.nrows === 'number') return _packRange(a.nrows);
    for (const k in (a.columns || {})) {
      const col = a.columns[k];
      if (valueLib.isValue(col)) return _packRange(col.shape[0]);
      if (col && typeof col.length === 'number') return _packRange(col.length);
    }
    return _packRange(0);
  }
  if (valueLib.isValue(a)) {
    if (a.shape.length === 0) return _packRange(0);
    if (a.shape.length === 1) return _packRange(a.shape[0]);
    return _multiAxisTuple(a.shape);
  }
  if (a == null) return _packRange(0);
  if (typeof a === 'number') return _packRange(0);
  if (a.BYTES_PER_ELEMENT !== undefined && typeof a.length === 'number') {
    return _packRange(a.length);
  }
  if (Array.isArray(a)) {
    const dims: number[] = [];
    let cur: any = a;
    while (Array.isArray(cur)) {
      dims.push(cur.length);
      cur = cur[0];
    }
    return _multiAxisTuple(dims);
  }
  // Record-of-columns ⇒ table. Row count = first column's length.
  if (typeof a === 'object') {
    for (const k in a) {
      if (!Object.prototype.hasOwnProperty.call(a, k)) continue;
      const col = a[k];
      if (valueLib.isValue(col)) return _packRange(col.shape[0]);
      if (col && typeof col.length === 'number') return _packRange(col.length);
    }
  }
  return _packRange(0);
}

// _sizeAsDims: normalize a `size` argument (per spec §07: positive int
// or vector of positive ints) to a JS number[] of axis lengths.
function _sizeAsDims(size: any): number[] {
  if (typeof size === 'number') {
    if (!Number.isInteger(size) || size < 0) {
      throw new Error('size must be a non-negative integer, got ' + size);
    }
    return [size];
  }
  let arr: any = size;
  if (valueLib.isValue(arr)) arr = arr.data;
  if (arr && arr.BYTES_PER_ELEMENT && typeof arr.length === 'number') {
    arr = Array.from(arr as ArrayLike<number>);
  }
  if (!Array.isArray(arr)) {
    throw new Error('size must be an integer or vector of integers');
  }
  const dims: number[] = new Array(arr.length);
  for (let i = 0; i < arr.length; i++) {
    const n = arr[i];
    if (!Number.isInteger(n) || n < 0) {
      throw new Error('size: axis ' + (i + 1) + ' is not a non-negative integer (got ' + n + ')');
    }
    dims[i] = n as number;
  }
  return dims;
}

const SCATTER_ALL = Symbol('all');
const SCATTER_ONLY = Symbol('only');

/**
 * scatter / scatter0 (spec §07 "Field and element access"): an array of shape
 * `size`, zero except at the selected positions. Positions accumulate, so a
 * position selected more than once holds the sum of its values.
 */
function _scatter(op: string, values: any, size: any, sels: any[]): any {
  const base = op === 'scatter0' ? 0 : 1;
  const dims = _sizeAsDims(size);
  dims.forEach((n, i) => {
    if (n < 1) throw new Error(`${op}: size axis ${i + 1} must be a positive integer, got ${n}`);
  });
  if (sels.length !== dims.length) {
    throw new Error(`${op}: expects one selector per result axis (${dims.length}), got ${sels.length}`);
  }
  const index = (s: any, axis: number): number => {
    if (typeof s !== 'number' || !Number.isInteger(s)) {
      throw new Error(`${op}: index ${axis + 1} must be an integer, got ${String(s)}`);
    }
    if (s < base || s >= dims[axis] + base) {
      throw new Error(`${op}: index ${s} out of range [${base}, ${dims[axis] - 1 + base}]`);
    }
    return s - base;
  };
  // Per axis: the target positions, and whether the axis contributes a `values` axis.
  const axes = sels.map((s: any, k: number) => {
    if (s === SCATTER_ALL) return { at: Array.from({ length: dims[k] }, (_, i) => i), kept: true };
    if (s === SCATTER_ONLY) {
      if (dims[k] !== 1) {
        throw new Error(`${op}(..., only, ...) requires the axis to have length 1, got length ${dims[k]}`);
      }
      return { at: [0], kept: false };
    }
    if (typeof s === 'number') return { at: [index(s, k)], kept: false };
    if (valueLib.isValue(s) && s.shape.length !== 1) {
      throw new Error(`${op}: index array ${k + 1} must have one axis, got ${s.shape.length}`);
    }
    const list = valueLib.isValue(s) ? s.data : s;
    if (!Array.isArray(list) && !ArrayBuffer.isView(list)) {
      throw new Error(`${op}: selector ${k + 1} must be an integer, an integer vector, all or only`);
    }
    return { at: Array.from(list as ArrayLike<number>, (x) => index(x, k)), kept: true };
  });
  if (typeof values === 'boolean' || (Array.isArray(values) && values.some((x) => typeof x === 'boolean'))) {
    throw new Error(`${op}: values must be numbers, not booleans`);
  }
  const v = valueLib._logicalDense(valueLib.asValue(values));
  if (valueLib.isNestedVectorValue(v)) {
    throw new Error(`${op}: values is a vector of vectors (spec §03), not an array with one axis per `
      + 'selected axis; wrap it with `rowstack(...)`');
  }
  const expected = axes.filter((a: any) => a.kept).map((a: any) => a.at.length);
  if (String(v.shape) !== String(expected)) {
    throw new Error(`${op}: values has shape [${v.shape}], but the selectors require [${expected}]`);
  }
  const total = dims.reduce((a, b) => a * b, 1);
  const out: any = { shape: dims, data: new Float64Array(total) };
  if (v.im) { out.im = new Float64Array(total); out.dtype = 'complex'; }
  const strides = dims.map((_, i) => dims.slice(i + 1).reduce((a, b) => a * b, 1));
  // Selector-order nesting visits `values` in row-major order: an unkept axis has one position.
  let next = 0;
  (function place(k: number, offset: number): void {
    if (k === axes.length) {
      out.data[offset] += v.data[next];
      if (v.im) out.im[offset] += v.im[next];
      next++;
      return;
    }
    for (const i of axes[k].at) place(k + 1, offset + i * strides[k]);
  })(0, 0);
  return out;
}

// _buildFilled: nested JS array of shape `dims` with every leaf set to
// `value`. 1-D case yields a flat JS array.
function _buildFilled(dims: number[], value: any): any {
  if (dims.length === 0) return value;
  const n = dims[0];
  const rest = dims.slice(1);
  const out = new Array(n);
  if (rest.length === 0) {
    for (let i = 0; i < n; i++) out[i] = value;
  } else {
    for (let i = 0; i < n; i++) out[i] = _buildFilled(rest, value);
  }
  return out;
}

// Give the unary primitives in `ops.ELEMWISE_OVER_ARRAY` their cell-wise ARRAY
// case here too, from the same map and the same value-ops impls the declared
// logicals use (`ops-declarations._withArrayCase`). Direct ARITH_OPS callers
// (mat-*, the batched facade, tests) then read an array the way typeinfer types
// it instead of coercing the container to NaN. Must run before
// `initARITHOPSN`, which copies these references.
for (const _name in opsModule.ELEMWISE_OVER_ARRAY) {
  const _cellwise = (valueOps as any)[opsModule.ELEMWISE_OVER_ARRAY[_name]];
  const _scalar = (ARITH_OPS as any)[_name];
  (ARITH_OPS as any)[_name] = (a: any) =>
    valueLib.isValue(a) ? _cellwise(a) : _scalar(a);
}
for (const _name in opsModule.SCALAR_ONLY_OVER_VALUE) {
  (ARITH_OPS as any)[_name] = opsModule.scalarOnlyOverValue(_name,
    (valueOps as any)[opsModule.SCALAR_ONLY_OVER_VALUE[_name]], (ARITH_OPS as any)[_name]);
}
// The binary counterpart (`ops.ELEMWISE_OVER_ARRAY_2`) — `divide` over §07's
// "array-scalar" and "transposed-vector–scalar" domains. The value-ops
// elementwise binops require both operands to be Values, so the scalar partner
// is wrapped.
for (const _name in opsModule.ELEMWISE_OVER_ARRAY_2) {
  const _cellwise = (valueOps as any)[opsModule.ELEMWISE_OVER_ARRAY_2[_name]];
  const _scalar = (ARITH_OPS as any)[_name];
  (ARITH_OPS as any)[_name] = (a: any, b: any) =>
    (valueLib.isValue(a) || valueLib.isValue(b))
      ? _cellwise(valueLib.asValue(a), valueLib.asValue(b))
      : _scalar(a, b);
}

// =====================================================================
// Populate ARITH_OPS_N from ARITH_OPS via sampler-eval-batched.
// =====================================================================
// One-shot init — must run AFTER ARITH_OPS is fully defined (above) and
// BEFORE anything calls evaluateExprN. The dispatcher functions
// (evaluateExprN / _evalN / _batchedApproximation / _perAtomFallback)
// were destructured from sampler-eval-batched at the top of this file;
// they close over the same ARITH_OPS_N object this call populates.
// Every route to a table head that does not pass through `evaluateCall` — the fused-loop and profile
// compilers call these entries directly — refuses a record or scalar in a collection slot the same way.
// The profile compiler guards at its own, located call sites and calls the entries below unguarded.
const ARITH_OPS_UNGUARDED: any = Object.assign({}, ARITH_OPS);
for (const head of collectionDomain.COLLECTION_DOMAIN_HEADS.keys()) {
  const entry = (ARITH_OPS as any)[head];
  if (typeof entry !== 'function') continue;
  const second = collectionDomain.collectionSlotsFor(head).includes(1);
  // Fixed-arity forwarding: these entries run inside the fused loops, so no rest array per call.
  (ARITH_OPS as any)[head] = function (this: any, a: any, b: any, c: any) {
    const n = arguments.length;
    if (n > 0) collectionDomain.refuseNonCollectionSlot(head, 0, a);
    if (second && n > 1) collectionDomain.refuseNonCollectionSlot(head, 1, b);
    return n <= 1 ? entry.call(this, a) : n === 2 ? entry.call(this, a, b)
      : n === 3 ? entry.call(this, a, b, c) : entry.apply(this, arguments);
  };
}
_evalBatched.initARITHOPSN(ARITH_OPS);

// =====================================================================
// Wire the single-point profile compiler (sampler-profile-compile.ts).
// =====================================================================
// Same injection shape as initARITHOPSN, and for the same reason — the
// compiler needs `evaluateCall` and `resolveConst`, which stay
// unexported. Function declarations hoist, so `evaluateCall` below is
// already bound here.
const _profileCompile = require('./sampler-profile-compile.ts');
_profileCompile.initProfileCompiler({
  ARITH_OPS, ARITH_OPS_UNGUARDED, evaluateExpr, evaluateCall, resolveConst, getField,
});

// =====================================================================
// Linear-algebra helpers (textbook algorithms; small-matrix sized)
// =====================================================================
// Extracted to sampler-linalg.ts (sampler split; module map in ARCHITECTURE.md).

const _linalg = require('./sampler-linalg.ts');
const _broadcastShape = require('./broadcast-shape.ts');
const {
  _luDecomp, _detLU, _logAbsDetLU,
  _luDecompValue, _detLUValue, _logAbsDetLUValue,
  _linsolveLU, _linsolveLUValue,
  _invGaussJordan, _invValue,
  _cholesky, _choleskyValue,
  _matmul,
} = _linalg;


// Helper: build a one-pass reducer that loops over array indices.
// Avoids repeated Array.prototype.reduce overhead for tight inner
// loops on large literal arrays.
function reduce(step: any, init: any) {
  return (arr: any) => {
    let acc = init;
    for (let i = 0; i < arr.length; i++) acc = step(acc, arr[i]);
    return acc;
  };
}

// Map a set IR shape to numeric [lo, hi] bounds for value-level ops
// that accept a region argument (e.g. selectbins). Recognizes literal
// `interval(lo, hi)` and the named real sets. Anything else throws
// — richer set descriptors live behind orchestrator.parseSetIR, which
// the sampler intentionally doesn't depend on.

// =====================================================================
// aggregate(f_reduction, output_axes, expr) — spec §04 §sec:aggregate
// =====================================================================
// Extracted to sampler-aggregate.ts (sampler split; module map in ARCHITECTURE.md).

const _aggregate = require('./sampler-aggregate.ts');
const { _evalAggregate } = _aggregate;


// Dispatch a `(call target=({ns: <module-alias>, name: X}) args,
// kwargs)` to the standard-module registry's JS impl. See
// `evaluateCall`'s cross-module-call paragraph for context.
//
// `env.__moduleRegistry[<alias>]` provides the resolved (stdName,
// stdCompat) for the module binding. The registry lookup
// (`standard-modules.ts`) then yields the BindingDescriptor whose
// `sig.inputs` is the ordered parameter list. Call arguments
// (kwargs + positional, post-alias-resolution) get matched against
// `sig.inputs` by name / position, evaluated via `evaluateExpr`,
// then passed positionally to `desc.impl`.
//
// Errors are raised at the failing layer (no registry entry, no
// binding, missing param, …) with sources pointing at the call IR's
// `loc`.
/** §04 records/tables bind by surface name when the interface excludes unary positional calls.
 * A complex scalar's planar representation is not a record. */
function _callSplatFields(value: any, argIR: any, names: string[], label: string): any {
  const recordType = argIR.meta?.type?.kind === 'record';
  const record = value && typeof value === 'object'
    && !valueLib.isValue(value) && !Array.isArray(value)
    && !ArrayBuffer.isView(value) && (recordType || !_isComplex(value));
  const fields = value?.__table__ === true ? value.columns : (record ? value : null);
  if (fields && (Object.keys(fields).some(name => !names.includes(name))
      || names.some((name) => !Object.prototype.hasOwnProperty.call(fields, name)))) {
    throw new Error(`evaluateCall: '${label}' record/table fields do not match its arguments`);
  }
  return fields;
}

function _evaluateStandardModuleCall(ir: any, env: any): any {
  const modAlias = ir.target.ns;
  const bindingName = ir.target.name;
  const reg = env && env.__moduleRegistry;
  if (!reg || !reg[modAlias]) {
    throw new Error("evaluateCall: cross-module ref '"
      + modAlias + "." + bindingName
      + "' has no entry in env.__moduleRegistry — host did not "
      + "thread the module registry into the worker session env");
  }
  const modInfo = reg[modAlias];
  if (modInfo.kind !== 'standard') {
    throw new Error("evaluateCall: cross-module ref '"
      + modAlias + "." + bindingName + "' resolves to a "
      + modInfo.kind + " module — only standard_module is currently "
      + "dispatchable at runtime (load_module wiring is a follow-up)");
  }
  const stdMods = require('./standard-modules.ts');
  const entry = stdMods.lookupStandardModule(modInfo.stdName, modInfo.stdCompat);
  if (!entry) {
    throw new Error("evaluateCall: standard module '"
      + modInfo.stdName + "@" + modInfo.stdCompat
      + "' is not provided by this engine");
  }
  const desc = entry.bindings.get(bindingName);
  if (!desc) {
    throw new Error("evaluateCall: standard module '"
      + modInfo.stdName + "@" + modInfo.stdCompat
      + "' has no binding '" + bindingName + "'");
  }
  if (typeof desc.impl !== 'function') {
    throw new Error("evaluateCall: standard module binding '"
      + modInfo.stdName + "." + bindingName
      + "' has no runtime impl (it may be a value-only descriptor)");
  }
  const inputs = (desc.sig && desc.sig.inputs) || [];
  const kwargs = ir.kwargs || {};
  const positional = ir.args || [];
  // §09 higher-order members receive ordinary callables with the same captured
  // environment as direct application. Do not coerce function refs to numbers.
  function argument(value: any, input: any): any {
    if (input.type?.kind !== 'function') return value;
    if (!value?.__flatpplCallable || !value.body) throw new Error('standard module: expected a callable input');
    return (...args: any[]) => {
      const callEnv = copyEnv(env);
      for (let i = 0; i < value.params.length; i++) callEnv[value.params[i]] = args[i];
      return evaluateExpr(value.body, callEnv);
    };
  }
  // §04 applies the same by-name splat to standard-module members. Evaluate a
  // sole argument once so opaque records and literal records take the same path.
  let soleValue: any;
  const sole = positional.length === 1 && Object.keys(kwargs).length === 0;
  if (sole) {
    soleValue = evaluateObject(positional[0], env);
    // Tuples retain their JS-array representation across refs. For a typed
    // multi-input call excluding unary inputs, analysis has already verified
    // this is a tuple splat, rather than a whole vector argument.
    if (Array.isArray(soleValue)
        && !types.acceptsPositional(desc.sig || { inputs }, 1)
        && types.acceptsPositional(desc.sig || { inputs }, soleValue.length)) {
      return desc.impl(...soleValue.map((value: any, i: number) => argument(value, inputs[i])));
    }
    const fields = !types.acceptsPositional(desc.sig || { inputs }, 1)
      && _callSplatFields(soleValue, positional[0],
        inputs.map((input: any) => input.name), `${modAlias}.${bindingName}`);
    if (fields) {
      return desc.impl(...inputs.map((input: any) => argument(fields[input.name], input)));
    }
  }
  const callArgs: any[] = [];
  for (let i = 0; i < inputs.length; i++) {
    const paramName = inputs[i].name;
    let argIR: any;
    if (paramName in kwargs)          argIR = kwargs[paramName];
    else if (i < positional.length)   argIR = positional[i];
    else throw new Error("evaluateCall: '" + modAlias + "."
      + bindingName + "' missing argument '" + paramName + "'");
    callArgs.push(argument(sole ? soleValue : evaluateObject(argIR, env), inputs[i]));
  }
  return desc.impl.apply(null, callArgs);
}


// Resolve a function-positional argument used by higher-order ops
// (filter, reduce, scan) into { body, params } regardless of whether
// the IR is an inline `functionof(...)` call or a self-ref to a named
// fn / functionof / kernelof binding. The orchestrator's pre-eval
// attaches env.__resolveFnBody for the ref path; the inline path
// reads `body` / `params` directly off the functionof IR.
function _resolveFn(fnIR: any, env: any) {
  if (!fnIR) return null;
  // §03 tuples hold objects, including callables. A projected callable keeps
  // its body and interface rather than becoming a numeric runtime value.
  if (fnIR.kind === 'ref' && env?.[fnIR.name]?.__flatpplCallable) return env[fnIR.name];
  if (fnIR.kind === 'call' && fnIR.op !== 'functionof') {
    const value = evaluateExpr(fnIR, env);
    return value?.__flatpplCallable ? value : null;
  }
  if (fnIR.kind === 'ref' && fnIR.ns === 'self') {
    if (typeof env.__resolveFnBody === 'function') {
      const fn = env.__resolveFnBody(fnIR.name);
      if (fn) return fn;
    }
    if (env[fnIR.name] !== undefined
        || !Object.prototype.hasOwnProperty.call(ARITH_OPS, fnIR.name)) return null;
    const { BUILTIN_PARAM_NAMES } = require('./builtin-param-names.ts');
    const params = BUILTIN_PARAM_NAMES[fnIR.name];
    if (!params) return null;
    return {
      params, paramKwargs: params, paramName: params[0],
      body: { kind: 'call', op: fnIR.name,
        args: params.map((name: string) => ({ kind: 'ref', ns: '%local', name })) },
    };
  }
  // Module-aliased ref `(%ref <modAlias> <name>)` — the alias-
  // resolution pass canonicalised an `arr.f = mod.foo; broadcast(arr.f,
  // …)` callsite into a direct module-namespaced callable. Synthesise
  // a wrapper functionof on the fly: parameter list comes from the
  // standard-module descriptor's `sig.inputs`; body is a single call
  // to the module's binding with each param bound as a %local ref.
  // The body's call then dispatches through evaluateCall's cross-
  // module-call path (`_evaluateStandardModuleCall`).
  if (fnIR.kind === 'ref' && fnIR.ns && fnIR.ns !== '%local'
      && env && env.__moduleRegistry && env.__moduleRegistry[fnIR.ns]) {
    return _synthStdModuleFn(fnIR, env);
  }
  if (fnIR.kind === 'call' && fnIR.op === 'functionof'
      && Array.isArray(fnIR.params) && fnIR.body) {
    return {
      body: fnIR.body,
      resultType: fnIR.meta?.type?.result,
      params: fnIR.params,
      paramKwargs: fnIR.paramKwargs,
      orderedInputs: fnIR.orderedInputs,
      paramName: fnIR.params[0],
    };
  }
  return null;
}

/**
 * §03: object arguments and tuple components may be callables. Retain their
 * serializable body and interface instead of resolving them as numeric values.
 */
function evaluateObject(ir: any, env: any): any {
  const fn = ir.kind === 'ref' || ir.op === 'functionof' ? _resolveFn(ir, env) : null;
  return fn ? { ...fn, __flatpplCallable: true } : evaluateExpr(ir, env);
}

// Build a synthetic functionof-shaped wrapper for a module-aliased
// callable ref. Each sig.input becomes a %local param; the body
// is a single call to `(%ref <modAlias> <name>)` with positional args
// bound to the params in declaration order. Used by `_resolveFn` so
// higher-order ops (broadcast, reduce, scan, filter) can iterate a
// std-module callable element-wise without bespoke per-op support.
function _synthStdModuleFn(refIR: any, env: any): any {
  const modInfo = env.__moduleRegistry[refIR.ns];
  if (!modInfo || modInfo.kind !== 'standard') return null;
  const stdMods = require('./standard-modules.ts');
  const entry = stdMods.lookupStandardModule(modInfo.stdName, modInfo.stdCompat);
  if (!entry) return null;
  const desc = entry.bindings.get(refIR.name);
  if (!desc || !desc.sig || !Array.isArray(desc.sig.inputs)) return null;
  // Use the descriptor's actual param names. They map kwarg-by-name
  // when the call passes kwargs; positionally when args are
  // positional. The synthetic body refs each by name as a `%local`.
  const params = desc.sig.inputs.map((i: any) => i.name);
  const paramKwargs = params.slice();
  const args = params.map((p: string) => ({ kind: 'ref', ns: '%local', name: p }));
  const body = {
    kind: 'call',
    target: { ns: refIR.ns, name: refIR.name },
    args,
  };
  // The broadcast frame binds the complete scalar signature in order.
  // Resolve the member once per broadcast and read fresh cells each time.
  const impl = desc.impl;
  if (typeof impl === 'function' && desc.sig.inputs.every((i: any) => i.type?.kind === 'scalar')) {
    const cells = new Array(params.length);
    broadcastPlans.set(body, {
      nextPoint() {},
      clearMemo() { cells.fill(undefined); },
      evalPoint(frame: any) {
        if (frame.__moduleRegistry?.[refIR.ns] !== modInfo) return _evaluateStandardModuleCall(body, frame);
        for (let i = 0; i < params.length; i++) cells[i] = frame[params[i]];
        return impl.apply(null, cells);
      },
    });
  }
  return {
    body,
    params,
    paramKwargs,
    paramName: params[0],
  };
}

// broadcast(callable, inputs…) per spec §04 + commit 87c9be1, extended
// for nested-vector arguments (see test/nested-broadcast.test.ts for
// the conceptual model).
//
//   - Collection inputs are iterated. There are two kinds of collection:
//
//       * "flat" collection — a Value of rank ≥ 1. Every axis is a
//         loop axis; per cell the body sees a scalar.
//
//       * "nested-vector" collection — a JS array whose elements are
//         themselves Values (or further nested arrays). The OUTER JS-
//         array layer is one loop axis; per cell the body sees the
//         inner element WHOLE. This is the Ref-wrap idiom: `[C]` (a
//         length-1 nested-vector wrapping the rank-1 C) holds C
//         constant under broadcast while keeping the outer axis count
//         in agreement with the spec's "same number of axes" rule.
//
//     Mixing flat and nested-vector collections is fine as long as
//     their outer axis counts agree (the spec rule). Nested-vector
//     contributes one outer axis (its JS-array length); flat
//     contributes shape.length outer axes.
//
//   - All collections must have the SAME number of (outer) axes — the
//     engine never inserts leading/trailing axes implicitly;
//     `addaxes(...)` is the explicit way to align ranks.
//
//   - Along each axis, sizes must be equal or 1; size-1 expands by
//     repetition (singleton broadcast).
//
//   - Non-collection inputs (scalars, Value rank-0, function / kernel
//     objects) are loop-invariant. The callable is loop-invariant in
//     exactly this sense; it is not special with respect to iteration.
//
//   - Records and tuples are not allowed as broadcast inputs.
//
//   - No collection inputs ⇒ a single call (everything constant).
//
// Result is either a shape-explicit Value (when every cell returns a
// finite scalar / boolean and there are no nested-vector loop axes —
// the engine-concepts §2.1 convention) or a nested JS array of the
// broadcast shape.
// Plans follow IR lifetime; point values must not survive an invocation.
const broadcastPlans = new WeakMap<object, any>();

function _broadcastApply(fn: any, inputs: any, env: any, resultType?: any, bindRowByName = false): any {
  // §04 holds the measure in logdensityof.(M, points) constant. Its body
  // needs the density walker, not numeric evaluation of measure IR. Keep
  // this dispatch inside broadcast: a top-level score still goes through
  // the materialiser's canonical measure expansion and normalizer handling.
  if (fn.body?.op === 'logdensityof') {
    const density = require('./density.ts');
    // A measure that does not follow the point is constant over the batch, so are its normalizers.
    let measure: any = null;
    return _broadcastApplyFrame(fn, inputs, env, {
      nextPoint() {},
      evalPoint(pointEnv: any) {
        const opts = { tally: 'clamped', resolveMeasureRef: pointEnv.__resolveMeasureRef,
          parseSet: (setIR: any) => require('./ir-shared.ts').parseSetIR(setIR, null) };
        if (measure == null) {
          measure = density.hoistNormalizers(fn.body.args[0], opts, pointEnv, fn.params);
          // A named callback can inline its likelihood here. An empty
          // broadcast still needs no scores.
          if (measure?.op === 'likelihoodof' || measure?.op === 'joint_likelihood') {
            throw require('./ir-shared.ts').broadcastLikelihoodLimitation();
          }
        }
        return density.logDensity(measure, evaluateExpr(fn.body.args[1], pointEnv), pointEnv, opts);
      },
    }, resultType, bindRowByName);
  }
  let bodyPlan = broadcastPlans.get(fn.body);
  if (!bodyPlan) {
    bodyPlan = _profileCompile.compileProfileBody(fn.body);
    broadcastPlans.set(fn.body, bodyPlan);
  }
  try {
    return _broadcastApplyFrame(fn, inputs, env, bodyPlan, resultType, bindRowByName);
  } finally {
    bodyPlan.clearMemo();
  }
}

function _broadcastApplyFrame(fn: any, inputs: any, env: any, bodyPlan: any, resultType?: any, bindRowByName = false): any {
  const P = inputs.length;
  const slots = new Array(P);
  for (let i = 0; i < P; i++) {
    const v = inputs[i];
    slots[i] = _classifyBroadcastSlot(v);
  }

  // The plan advances its memo generation before rebinding each cell.
  const elemEnv = callbackFrame(env, bodyPlan.bodyEval, fn.params);
  function evalBody() {
    if (bindRowByName) {
      const row = elemEnv[fn.params[0]];
      const fields = _callSplatFields(row, {}, fn.paramKwargs || fn.params, 'broadcast');
      if (!fields) throw new Error('broadcast: expected a row record for named inputs');
      for (let p = 0; p < fn.params.length; p++) {
        elemEnv[fn.params[p]] = fields[(fn.paramKwargs || fn.params)[p]];
      }
    }
    bodyPlan.nextPoint();
    return bodyPlan.evalPoint(elemEnv);
  }
  const colls: any[] = [];
  for (let i = 0; i < P; i++) if (slots[i].coll) colls.push(slots[i]);

  if (colls.length === 0) {
    // No collection arguments → a single call (spec).
    for (let p = 0; p < P; p++) elemEnv[fn.params[p]] = slots[p].val;
    return evalBody();
  }

  const bshape = _broadcastShape.mergeBroadcastShapes(colls.map((c: any) => c.outerShape));
  const rank = bshape.length;

  const collOf = new Array(P);
  for (let p = 0, k = 0; p < P; p++) collOf[p] = slots[p].coll ? k++ : -1;

  const idx = new Array(rank).fill(0);
  const total = bshape.reduce((a: number, b: number) => a * b, 1);
  const schema = resultType || fn.resultType || fn.body.meta?.type;
  if (total === 0) {
    const table = _broadcastShape.tryCollectTableRows([], bshape, schema);
    if (table) return table;
  }
  // Fast-path packing: if NO nested-vector slot is present AND every
  // cell returns a finite scalar / boolean, pack into a shape-explicit
  // Value. With a nested-vector slot the per-cell result need not be
  // scalar (often a Value itself), so we go straight to the stacking
  // path that builds a Value-of-stacked-cells when possible, or a
  // nested JS array otherwise.
  const anyNested = colls.some((c: any) => c.kind === 'nested');
  const flat = anyNested ? null : new Float64Array(total);
  let allNumeric = !anyNested;
  let pos = 0;
  // Cell results stashed when at least one slot is a nested-vector
  // (post-hoc stacking).
  const cellResults: any[] = anyNested ? new Array(total) : (null as any);
  function recur(axis: any): any {
    if (axis === rank) {
      for (let p = 0; p < P; p++) {
        if (collOf[p] < 0) { elemEnv[fn.params[p]] = slots[p].val; continue; }
        elemEnv[fn.params[p]] = colls[collOf[p]].getCell(idx);
      }
      return evalBody();
    }
    const out = new Array(bshape[axis]);
    for (let i = 0; i < bshape[axis]; i++) {
      idx[axis] = i;
      const child: any = recur(axis + 1);
      out[i] = child;
      if (axis === rank - 1) {
        // Leaf level — `child` is one cell's value.
        if (rank > 1 && typeof child === 'object') {
          _broadcastShape.tryCollectTableRows([child], bshape, schema);
        }
        if (anyNested) {
          cellResults[pos++] = child;
        } else if (allNumeric) {
          const t = typeof child;
          if (t === 'number') (flat as any)[pos] = child;
          else if (t === 'boolean') (flat as any)[pos] = child ? 1 : 0;
          else allNumeric = false;
          pos++;
        } else {
          pos++;
        }
      }
    }
    return out;
  }
  const nested = recur(0);
  if (rank === 1) {
    const table = _broadcastShape.tryCollectTableRows(nested, bshape, schema);
    if (table) return table;
  }
  if (!anyNested && allNumeric && total === pos) {
    return { shape: bshape.slice(), data: flat };
  }
  if (anyNested) {
    // Try to stack cell results into a shape-explicit Value. Works
    // when every cell is either a scalar number / boolean OR a Value
    // with the SAME inner shape across cells (gufunc-style stacking).
    const stacked = _tryStackBroadcastCells(cellResults, bshape);
    if (stacked) return stacked;
    return cellResults;
  }
  return nested;
}

// Broadcast-shape classification and per-cell stacking live in
// `broadcast-shape.ts` so they can be re-used by future broadcast
// consumers (kernel-broadcast lowering, atom-batched fast paths,
// aggregate's outer-axis classification at `get(arr, .i, .j)`
// sites) without dragging the whole sampler with them. The two
// helpers below are thin local aliases.
const _classifyBroadcastSlot = _broadcastShape.classifyAxisStructure;
const _tryStackBroadcastCells = _broadcastShape.tryStackBroadcastCells;

function getField(obj: any, key: any): any {
  if (obj == null || typeof obj !== 'object') {
    throw new Error(`evaluateExpr: get_field target is not a record (got ${typeof obj})`);
  }
  // Tables store their fields in the column map.
  return obj.__table__ === true && obj.columns ? obj.columns[key] : obj[key];
}

/** §06: last nonnegative count on the lower side of an affine cut, or
 * -1 for an empty lower tail. The quotient only locates a candidate.
 * Usually the adjacent atom brackets the transition. A rounded sum can
 * stay constant for several atoms. In that case bisect the remaining range. */
function lastLowerCount(cut: number, lower: (k: number) => boolean): number {
  const k = Math.max(0, Math.round(cut));
  if (!Number.isSafeInteger(k)) throw new Error('selector: count boundary outside the exact integer range');
  let lo = -1, hi = k;
  if (lower(k)) {
    if (!lower(k + 1)) return k;
    lo = k + 1;
    hi = Number.MAX_SAFE_INTEGER;
    if (lower(hi)) throw new Error('selector: count boundary outside the exact integer range');
  } else if (k === 0 || lower(k - 1)) return k - 1;
  while (hi - lo > 1) {
    const mid = Math.floor(lo + (hi - lo) / 2);
    if (lower(mid)) lo = mid;
    else hi = mid;
  }
  return lo;
}

function evaluateCall(ir: any, env: any): any {
  if (ir.op === 'let') return _evaluateLet(ir, env);
  // Cross-module call dispatch — `(call target=({ns: <module-alias>,
  // name: X}) args, kwargs)` where <module-alias> is a load_module /
  // standard_module binding. Resolves through the env's module
  // registry to the standard-modules.ts BindingDescriptor and
  // invokes the JS impl with the resolved args.
  //
  // The registry is threaded via `env.__moduleRegistry` (a map
  // `<alias> → {kind: 'standard', stdName, stdCompat}`); the host
  // (viewer / test setup / materialiser) pushes it via setEnv
  // alongside fixedValues. Cross-module callsites that bypass the
  // registry (e.g. the alias-resolution pass didn't get to canonicalise
  // because the binding was injected post-hoc) surface a clear error
  // here rather than failing silently.
  if (ir && ir.target && ir.target.ns && ir.target.ns !== 'self') {
    return _evaluateStandardModuleCall(ir, env);
  }
  // Self-target or expression-headed call (spec §11 %call) — a user-defined
  // function application. Expression heads include callable tuple projections.
  // Resolve its body via the
  // env's __resolveFnBody hook (the same resolver higher-order ops use),
  // bind args to params (positional, then kwargs mapped surface→internal),
  // and evaluate the body. Enables scoring a determinized prior whose params
  // come from a reparam function, e.g. Gamma(gamma_shape_rate(2,1)) → the
  // residual gamma_shape_rate(2,1).shape / .rate (#261). __resolveFnBody also
  // resolves `functionof`/`kernelof` bindings; a measure-valued (kernelof)
  // body evaluated here as a value only succeeds if that value is otherwise
  // evaluable — otherwise it falls through to the clear throw, unchanged.
  // Not a resolvable function → fall through to the op-chain (clear error).
  if (ir && (ir.callee || ir.target?.ns === 'self')) {
    const fn = _resolveFn(ir.callee || { kind: 'ref', ns: 'self', name: ir.target.name }, env);
    if (fn && fn.body) {
      const params: string[] = fn.params || [];
      // Surface kwarg names (paramKwargs) map to internal placeholder param
      // names (params) — e.g. an `fn(_)`-sugared function has params
      // ['_arg1_'] / paramKwargs ['arg1']. Bind into the INTERNAL name so the
      // body's %local refs resolve. Mirrors _broadcastLogical
      // (ops-declarations.ts). Spec §05: a call is positional XOR keyword.
      const paramKwargs: string[] = fn.paramKwargs || params;
      // A call inside a compiled scan can read the enclosing bindings in
      // place. Give each call its own parameter slots and memo identity.
      const callEnv = env && Object.prototype.hasOwnProperty.call(env, '__bodyEval')
        && typeof env.__bodyEval === 'function' ? callbackFrame(env, env.__bodyEval, params) : copyEnv(env);
      const posArgs = ir.args || [];
      const kw = ir.kwargs || {};
      const sole = posArgs.length === 1 && Object.keys(kw).length === 0;
      const soleValue = sole ? evaluateObject(posArgs[0], env) : undefined;
      const fields = sole && !types.acceptsPositional(fn, 1)
        ? _callSplatFields(soleValue, posArgs[0],
          params.map((p, i) => paramKwargs[i] || p), ir.target?.name || '<expression>') : null;
      if (!fields && posArgs.length && !types.acceptsPositional(fn, posArgs.length)) {
        throw new Error('evaluateCall: callable does not admit these positional inputs');
      }
      for (let i = 0; i < params.length; i++) {
        const surface = paramKwargs[i] || params[i];
        if (fields) {
          callEnv[params[i]] = fields[surface];
          continue;
        }
        if (i < posArgs.length) {
          callEnv[params[i]] = sole ? soleValue : evaluateObject(posArgs[i], env);
          continue;
        }
        const argIR = (kw[surface] !== undefined) ? kw[surface]
          : (kw[params[i]] !== undefined ? kw[params[i]] : undefined);
        if (argIR !== undefined) callEnv[params[i]] = evaluateObject(argIR, env);
        // else leave unbound → the body's ref throws a clear unbound error.
      }
      return evaluateExpr(fn.body, callEnv);
    }
  }
  const op = ir.op;
  if (op === 'ifelse' && ir.args?.length === 3) {
    return evaluateExpr(ir.args[evaluateExpr(ir.args[0], env) ? 1 : 2], env);
  }
  // aggregate migrated to OpDecl as kind='higher-order' (engine-
  // concepts §18.9 Phase 5c). The OpDecl's logical delegates to
  // `_evalAggregate` from sampler-aggregate.ts — same dispatch as
  // before, routed through the unified op-decl framework for
  // consistency.
  if (op === 'aggregate') {
    return opsModule.dispatchHigherOrder(op, ir, {
      env,
      evaluateExpr,
      resolveFn: _resolveFn,
    });
  }
  if (op in ARITH_OPS) {
    // The hottest arm of the interpreter: an inlined amplitude body
    // reaches it thousands of times per evaluated point. Building `args`
    // with `.map` costs ~29% of a profile sweep, because the per-node
    // callback closure blocks inlining of the recursive `evaluateExpr`.
    // Arities 1 and 2 cover nearly every op and get a fixed-length array
    // literal; the general case pushes into an empty array. Do NOT
    // "simplify" either back to `.map`, and do not use `new Array(n)` —
    // its holey elements measured -2% against this form's -27%, i.e. they
    // give back nearly the whole win.
    const rawArgs = ir.args;
    const n = rawArgs === undefined || rawArgs === null ? 0 : rawArgs.length;
    let args: any[];
    if (n === 1) {
      args = [evaluateExpr(rawArgs[0], env)];
    } else if (n === 2) {
      args = [evaluateExpr(rawArgs[0], env), evaluateExpr(rawArgs[1], env)];
    } else {
      args = [];
      for (let i = 0; i < n; i++) args.push(evaluateExpr(rawArgs[i], env));
    }
    if (collectionDomain.COLLECTION_DOMAIN_HEADS.has(op)) {
      // Located here; the unguarded entry is run so the argument is judged once.
      collectionDomain.refuseNonCollectionArgument(op, args, ir.loc);
      if (!opsModule.isDeclared(op)) return ARITH_OPS_UNGUARDED[op](...args);
    }
    // Phase 2: declared ops dispatch through ops.ts (engine-concepts
    // §18). Both paths return the same result for the declared ops;
    // conformance suite pins this. ARITH_OPS entries that haven't
    // migrated still take the legacy path below.
    if (opsModule.isDeclared(op)) {
      return opsModule.dispatch(op, args);
    }
    return (ARITH_OPS as any)[op](...args);
  }
  // tuple_get(<tuple-expr>, <slot lit>) — engine-internal projection
  // emitted by the analyzer's multi-LHS rewriter. Evaluates the tuple
  // child to a JS array and indexes by the literal slot. The slot is
  // always a numeric literal at IR-construction time.
  if (op === 'tuple_get') {
    const args = ir.args || [];
    if (args.length !== 2) {
      throw new Error(`evaluateExpr: tuple_get expects 2 args, got ${args.length}`);
    }
    const t: any = evaluateExpr(args[0], env);
    const i: any = evaluateExpr(args[1], env) | 0;
    if (!Array.isArray(t)) {
      throw new Error(`evaluateExpr: tuple_get target is not an array (got ${typeof t})`);
    }
    return t[i];
  }
  // tuple(...) — JS array of evaluated args. Used for surface
  // `(a, b, ...)` literals and as an intermediate value when downstream
  // code projects via tuple_get. Callable components retain a serializable
  // body/interface descriptor: tuples contain objects, not only values (§03).
  if (op === 'tuple') {
    return (ir.args || []).map((a: any) => evaluateObject(a, env));
  }
  // fixed(x) — identity at runtime. Spec §03 value types: "fixed(x)
  // is semantically identical to identity(x) during FlatPPL code
  // evaluation, it is merely a hint to tooling." Tools (e.g. the
  // viewer's preset-point recognition) inspect the IR's op === 'fixed'
  // tag to honor the hint; the evaluator just unwraps.
  if (op === 'fixed') {
    const args = ir.args || [];
    if (args.length !== 1) {
      throw new Error(`evaluateExpr: fixed expects 1 arg, got ${args.length}`);
    }
    return evaluateExpr(args[0], env);
  }
  // checked(value, condition) — spec §07 value-preserving assertion.
  // Returns `value` unchanged when `condition` is true, else throws.
  // The condition is fixed-phase (a constant across draws), so the
  // intended failure mode is the load-time static error raised when the
  // condition const-folds to false during fixed-phase evaluation; this
  // runtime guard is defense-in-depth for the case where `value` (and
  // hence the whole `checked`) is stochastic and re-evaluated per draw.
  // Handled inline (not via ARITH_OPS) because `condition` arrives as a
  // kwarg the positional-spread ARITH_OPS shape doesn't carry.
  if (op === 'checked') {
    const args = ir.args || [];
    const kwargs = ir.kwargs || {};
    const valueIR = ('value' in kwargs) ? kwargs.value : args[0];
    const condIR  = ('condition' in kwargs) ? kwargs.condition : args[1];
    if (valueIR == null) {
      throw new Error('evaluateExpr: checked() requires a value argument');
    }
    if (condIR != null) {
      const cond: any = evaluateExpr(condIR, env);
      if (cond !== true && cond !== 1) {
        throw new Error(
          `checked() assertion failed: condition evaluated to ${cond}`);
      }
    }
    return evaluateExpr(valueIR, env);
  }
  // get_field(obj, "name") — record field access. Lowered from
  // surface `obj.field`. Second arg is always a literal string.
  if (op === 'get_field') {
    const args = ir.args || [];
    if (args.length !== 2) {
      throw new Error(`evaluateExpr: get_field expects 2 args, got ${args.length}`);
    }
    const obj: any = evaluateExpr(args[0], env);
    const key: any = args[1] && args[1].kind === 'lit' ? args[1].value : evaluateExpr(args[1], env);
    return getField(obj, key);
  }
  // get(container, sel, ...) / get0(...) — spec §07 unified element /
  // subset / axis-slice access. All of `v[i]`, `A[i,j]`, `A[:,j]`,
  // `v[[1,3]]`, `get(r,"a")`, tuple integer index lower to `get`
  // (1-based); `get0` is the 0-based variant (`get0(v,0)` → first).
  // Pure deterministic value op over plain JS values (the form
  // fixed-phase pre-eval produces): numbers, JS/typed arrays, records
  // (objects), tuples (arrays). Implemented HERE — in the single
  // deterministic-evaluator authority — rather than as yet another
  // ad-hoc indexer, so fixed-phase expressions containing indexing
  // (`Gamma(shape = tau[1] + 1.0, …)`) no longer dead-end.
  if (op === 'get' || op === 'get0') {
    const args = ir.args || [];
    if (args.length < 2) {
      throw new Error(`evaluateExpr: ${op} expects a container and at least one selector`);
    }
    const oneBased = (op === 'get');
    const container: any = evaluateExpr(args[0], env);
    // `all` (axis slice) and `only` (singleton-axis selector) are
    // selector TOKENS, not values — keep them as sentinels so applyGet
    // can dispatch on identity rather than re-parsing a const IR.
    const ALL  = Symbol('all');
    const ONLY = Symbol('only');
    const sels = args.slice(1).map((a: any) => {
      if (a && a.kind === 'const' && a.name === 'all')  return ALL;
      if (a && a.kind === 'const' && a.name === 'only') return ONLY;
      return evaluateExpr(a, env);
    });
    const isArrayLike = (c: any) => Array.isArray(c) || ArrayBuffer.isView(c)
                                  || valueLib.isValue(c);
    // §07 leading-axis selection preserves §03 element kind and nesting.
    // Borrow contiguous storage; a transposed matrix row needs a gather.
    // Keep surviving view tags so conjugation happens exactly once.
    function _sliceLeading(v: any, idx: number): any {
      const dense = v.struct !== undefined ? valueLib.densify(v) : v;
      const transposed = valueLib.isTransposeView(v);
      const conjugated = valueLib.isConjugateView(v);
      const shape = dense.shape;
      if (shape.length === 1) {
        if (dense.im) return { re: dense.data[idx], im: conjugated ? -dense.im[idx] : dense.im[idx] };
        return dense.data[idx];
      }
      const tail = shape.slice(1);
      const tailLen = tail.reduce((a: number, b: number) => a * b, 1);
      function slice(data: Float64Array): Float64Array {
        if (transposed && shape.length === 2) {
          const row = new Float64Array(tailLen);
          for (let j = 0; j < tailLen; j++) row[j] = data[j * shape[0] + idx];
          return row;
        }
        return data.subarray(idx * tailLen, (idx + 1) * tailLen);
      }
      const result: any = { shape: tail, data: slice(dense.data) };
      valueLib.setLevels(result, valueLib.levelsAfterSlice(dense));
      if (dense.dtype) result.dtype = dense.dtype;
      if (dense.im) result.im = slice(dense.im);
      if (transposed && shape.length > 2) result.t = v.t;
      else if (conjugated) result.t = 'C';
      return result;
    }
    // A subset of a flat tensor stays a flat tensor (§03/§07), not a
    // vector-of-vectors. Nested source arrays keep their cell boundaries.
    function packSelection(source: any, cells: any[]): any {
      if (!valueLib.isValue(source) || valueLib.isNestedVectorValue(source)) return cells;
      // Flat tensors have homogeneous cells; scalar subsets need no cell Values.
      if (typeof cells[0] === 'number' || typeof cells[0] === 'boolean') return valueLib.vector(cells);
      const packed = valueLib.packUniformCells(cells.map((cell) =>
        valueLib._logicalDense(valueLib.asValue(cell))));
      if (!packed) return cells; // The empty shape is restored below.
      const out: any = { shape: [cells.length, ...packed.innerShape], data: packed.data };
      if (packed.im) { out.im = packed.im; out.dtype = 'complex'; }
      return out;
    }
    const applyGet = (c: any, ss: any): any => {
      if (ss.length === 0) return c;
      // A full-axis selection preserves the value and its storage views.
      if (valueLib.isValue(c) && ss.length <= c.shape.length
          && ss.every((s: any) => s === ALL)) return c;
      const s = ss[0], rest = ss.slice(1);
      // Table dispatch (spec §03). A table is a `__table__`-marked
      // object holding a column-name → array map plus a row count.
      // - String selector → column array.
      // - Integer selector → record-of-column-values at that row.
      // - ALL → iterate rows, returning an array of row-records.
      if (c && c.__table__ === true && c.columns) {
        if (typeof s === 'string') {
          return applyGet(c.columns[s], rest);
        }
        if (typeof s === 'number' || typeof s === 'boolean') {
          const idx = oneBased ? ((s as number) | 0) - 1 : ((s as number) | 0);
          if (idx < 0 || idx >= c.nrows) {
            throw new Error(`evaluateExpr: ${op} row index ${s} out of `
              + `bounds for table with ${c.nrows} rows`);
          }
          // A row is a record over the columns; table-valued columns become
          // nested records (valueLib.tableRow recurses).
          return applyGet(valueLib.tableRow(c, idx), rest);
        }
        if (s === ALL) {
          const rows: any[] = [];
          for (let i = 0; i < c.nrows; i++) {
            rows.push(applyGet(valueLib.tableRow(c, i), rest));
          }
          return rows;
        }
      }
      if (s === ALL) {                       // whole axis: map over it
        if (!isArrayLike(c)) {
          throw new Error(`evaluateExpr: ${op} ':' axis-slice target is not an array`);
        }
        // For shape-explicit Value, slice along the leading axis and
        // recurse the rest of the selectors over each row.
        if (valueLib.isValue(c)) {
          const n = c.shape[0];
          const out: any[] = [];
          for (let i = 0; i < n; i++) out.push(applyGet(_sliceLeading(c, i), rest));
          return packSelection(c, out);
        }
        const ca = c as any;
        const out: any[] = [];
        for (let i = 0; i < ca.length; i++) out.push(applyGet(ca[i], rest));
        return out;
      }
      if (s === ONLY) {                      // singleton axis: must be size 1
        if (!isArrayLike(c)) {
          throw new Error(`evaluateExpr: ${op} '!' (only) axis target is not an array`);
        }
        if (valueLib.isValue(c)) {
          if (c.shape[0] !== 1) {
            throw new Error(`evaluateExpr: ${op}(..., only, ...) requires the indexed `
              + `axis to have length 1, got length ${c.shape[0]}`);
          }
          return applyGet(_sliceLeading(c, 0), rest);
        }
        const ca = c as any;
        if (ca.length !== 1) {
          throw new Error(`evaluateExpr: ${op}(..., only, ...) requires the indexed `
            + `axis to have length 1, got length ${ca.length}`);
        }
        return applyGet(ca[0], rest);
      }
      // Value-typed subset selectors arise from `[i, j, k]` literals
      // that lower to `vector(...)` and now produce a rank-1 Value.
      // Unwrap to its data view.
      if (valueLib.isValue(s) && s.shape.length === 1) {
        return packSelection(c, Array.from(s.data).map((si: any) => applyGet(c, [si, ...rest])));
      }
      if (Array.isArray(s)) {                // subset selection
        // All-string subset of a record → a sub-record (spec §07);
        // otherwise an array subset along this axis.
        if (s.every((e) => typeof e === 'string')
            && c != null && typeof c === 'object' && !isArrayLike(c)) {
          const r: Record<string, any> = {};
          for (const k of s) r[k] = applyGet(c[k], rest);
          return r;
        }
        return packSelection(c, s.map((si: any) => applyGet(c, [si, ...rest])));
      }
      if (typeof s === 'string') {           // record field
        if (c == null || typeof c !== 'object' || isArrayLike(c)) {
          throw new Error(`evaluateExpr: ${op}(…, "${s}") target is not a record`);
        }
        return applyGet(c[s], rest);
      }
      if (typeof s === 'number' || typeof s === 'boolean') {
        if (!isArrayLike(c)) {
          throw new Error(`evaluateExpr: ${op} index target is not an array (got ${typeof c})`);
        }
        const sn = s as number | boolean;
        const idx = (oneBased ? ((sn as number) | 0) - 1 : ((sn as number) | 0));
        if (valueLib.isValue(c)) {
          const len = c.shape[0];
          if (idx < 0 || idx >= len) {
            throw new Error(`evaluateExpr: ${op} index ${sn} out of `
              + `bounds for length ${len}`);
          }
          return applyGet(_sliceLeading(c, idx), rest);
        }
        const ca = c as any;
        if (idx < 0 || idx >= ca.length) {
          throw new Error(`evaluateExpr: ${op} index ${oneBased ? sn : sn} out of `
            + `bounds for length ${ca.length}`);
        }
        return applyGet(ca[idx], rest);
      }
      throw new Error(`evaluateExpr: ${op} unsupported selector ${String(s)}`);
    };
    const selected = applyGet(container, sels);
    // Nested JS arrays cannot retain dimensions after an empty axis. Keep
    // the source tensor's explicit shape for empty slices/subsets.
    if (valueLib.isValue(container)
        && (container.data.length === 0 || sels.some((s: any) =>
          (valueLib.isValue(s) && s.shape.length === 1 && s.shape[0] === 0)
          || (Array.isArray(s) && s.length === 0)))) {
      const shape: number[] = [];
      let outerRank = 0;
      for (let axis = 0; axis < container.shape.length; axis++) {
        const s = sels[axis];
        const extent = s === undefined || s === ALL ? container.shape[axis]
          : valueLib.isValue(s) && s.shape.length === 1 ? s.shape[0]
          : Array.isArray(s) ? s.length : null;
        if (extent !== null) {
          shape.push(extent);
          if (axis < container.outerRank) outerRank++;
        }
      }
      if (shape.includes(0)) {
        const empty: any = { shape, data: new Float64Array(0) };
        if (outerRank > 0) empty.outerRank = outerRank;
        if (container.dtype) empty.dtype = container.dtype;
        if (container.im) empty.im = new Float64Array(0);
        return empty;
      }
    }
    return selected;
  }
  // scatter(values, size, sel, ...) / scatter0(...) — spec §07, the
  // transpose of get. Dispatched here, not through ARITH_OPS, because `all`
  // and `only` are selector tokens rather than values.
  if (op === 'scatter' || op === 'scatter0') {
    const args = ir.args || [];
    if (args.length < 3) {
      throw new Error(`${op}: expects values, size and at least one selector`);
    }
    const sels = args.slice(2).map((a: any) => {
      if (a && a.kind === 'const' && a.name === 'all')  return SCATTER_ALL;
      if (a && a.kind === 'const' && a.name === 'only') return SCATTER_ONLY;
      return evaluateExpr(a, env);
    });
    return _scatter(op, evaluateExpr(args[0], env), evaluateExpr(args[1], env), sels);
  }
  // Shape functions (spec §07 Approximation functions). All three take
  // kwargs so they don't pass through ARITH_OPS; dispatch explicitly.
  // The kwargs are `coefficients` / `values` (a fixed-phase array) and
  // `x` (the evaluation point), plus `edges` for stepwise.
  if (op === 'polynomial') {
    const kw = ir.kwargs || {};
    const coeffsRaw = kw.coefficients != null ? evaluateExpr(kw.coefficients, env)
                                           : evaluateExpr(ir.args[0], env);
    const x = kw.x != null ? evaluateExpr(kw.x, env)
                           : evaluateExpr(ir.args[1], env);
    // Unwrap shape-explicit Value → underlying typed-array view.
    const coeffs = valueLib.isValue(coeffsRaw) ? coeffsRaw.data : coeffsRaw;
    // Σ a_i · x^i, evaluated Horner-style for numerical stability. The seed
    // is the top coefficient: seeding 0 makes the first step 0 · x, which is
    // NaN at x = ±inf where the polynomial is ±inf.
    if (coeffs.length === 0) return 0;
    let acc = coeffs[coeffs.length - 1];
    for (let i = coeffs.length - 2; i >= 0; i--) acc = acc * x + coeffs[i];
    return acc;
  }
  if (op === 'bernstein') {
    // Bernstein basis on [0, 1]: f(x) = Σ_{k=0..n} a_k · C(n, k) · x^k · (1-x)^{n-k}
    // where n = length(coefficients) - 1. Numerically stable for x ∈ [0,1].
    const kw = ir.kwargs || {};
    const coeffsRaw: any = kw.coefficients != null ? evaluateExpr(kw.coefficients, env)
                                           : evaluateExpr(ir.args[0], env);
    const x = kw.x != null ? evaluateExpr(kw.x, env)
                           : evaluateExpr(ir.args[1], env);
    const coeffs: any = valueLib.isValue(coeffsRaw) ? coeffsRaw.data : coeffsRaw;
    const n = coeffs.length - 1;
    if (n < 0) return 0;
    // Binomial coefficients via Pascal recurrence (n choose k).
    // O(n) per call after pre-computing the row.
    const oneMinusX = 1 - x;
    let acc = 0, binom = 1;
    let xk = 1, omxn = Math.pow(oneMinusX, n);
    // omxn starts as (1-x)^n; will be divided by (1-x) at each step.
    // Handle x === 1 (oneMinusX = 0) carefully.
    if (oneMinusX === 0) {
      // All bases vanish except the last: f(1) = coeffs[n].
      return coeffs[n];
    }
    for (let k = 0; k <= n; k++) {
      acc += coeffs[k] * binom * xk * omxn;
      xk *= x;
      omxn /= oneMinusX;
      binom = binom * (n - k) / (k + 1);
    }
    return acc;
  }
  if (op === 'selectbins') {
    // selectbins(edges, region, counts) — keep counts for bins whose
    // interval [edges[i], edges[i+1]) intersects `region` (last bin closed). Returns a
    // shorter count array per spec §07: no fractional-bin clipping,
    // bins are either fully included or fully excluded.
    //
    // Region is a set IR. We accept literal `interval(lo, hi)` and the
    // named real sets (`reals` / `posreals` / `nonnegreals` /
    // `unitinterval`) inline here — anything richer would require
    // crossing into orchestrator.parseSetIR territory, which the
    // sampler intentionally doesn't depend on.
    const kw = ir.kwargs || {};
    const edgesRaw    = kw.edges    != null ? evaluateExpr(kw.edges,    env)
                                         : evaluateExpr(ir.args[0],  env);
    const regionIR    = kw.region   != null ? kw.region                 : ir.args[1];
    const countsRaw   = kw.counts   != null ? evaluateExpr(kw.counts,   env)
                                         : evaluateExpr(ir.args[2],  env);
    const edges  = valueLib.isValue(edgesRaw)  ? edgesRaw.data  : edgesRaw;
    const counts = valueLib.isValue(countsRaw) ? countsRaw.data : countsRaw;
    const [lo, hi] = regionBoundsFromIR(regionIR, env);
    const includesLo = evaluateExpr({ kind: 'call', op: 'in',
      args: [{ kind: 'lit', value: lo }, regionIR] }, env);
    const n = counts.length;
    if (edges.length !== n + 1) {
      throw new Error('selectbins: edges length must equal counts length + 1');
    }
    const out: any[] = [];
    for (let i = 0; i < n; i++) {
      // A shared endpoint belongs to both sets only for the closed last bin
      // and a region that includes its lower bound (unlike posreals at zero).
      const ends = edges[i + 1] > lo || (i === n - 1 && includesLo && edges[i + 1] === lo);
      if (lo <= hi && edges[i] <= hi && ends) {
        out.push(counts[i]);
      }
    }
    return out;
  }
  if (op === 'in') {
    // x in S (spec §07 "Membership") → boolean. args[0] is the tested scalar;
    // args[1] is a SET descriptor (not a value expression). `interval(lo, hi)`
    // is the CLOSED interval [lo, hi] (spec §03) — exactly the shape the
    // determiniser's truncate gate emits: `ifelse(in(v, S), density, neg(inf))`.
    // Named real/integer sets are also handled so a general `x in S` evaluates.
    const xRaw = evaluateExpr(ir.args[0], env);
    const setIR = require('./let-view.ts').topOf(ir.args[1]);
    // Membership of ONE point in a scalar-element set descriptor.
    const pointIn = (p: any, sIR: any): boolean => {
      // §03 booleans ⊂ integers: a scalar boolean is 0/1, as it is once stored in an array.
      if (typeof p === 'boolean') p = +p;
      sIR = require('./let-view.ts').topOf(sIR);
      if (sIR && sIR.kind === 'call' && sIR.op === 'interval'
          && Array.isArray(sIR.args) && sIR.args.length === 2) {
        const loRaw = evaluateExpr(sIR.args[0], env);
        const hiRaw = evaluateExpr(sIR.args[1], env);
        const lo = valueLib.isValue(loRaw) ? loRaw.data : loRaw;
        const hi = valueLib.isValue(hiRaw) ? hiRaw.data : hiRaw;
        return p >= lo && p <= hi;
      }
      const setName = sIR && sIR.kind === 'const' ? sIR.name
        : (sIR && sIR.kind === 'ref' && sIR.ns === 'self') ? sIR.name
        : null;
      switch (setName) {
        // §03: `reals` is the extended reals (+-inf admitted), `posreals` is
        // (0, +inf] and `nonnegreals` is [0, +inf]; only NaN is in none of them.
        case 'complexes':      return _isComplex(p)
          ? Number.isFinite(p.re) && Number.isFinite(p.im) : Number.isFinite(p);
        case 'reals':          return typeof p === 'number' && !Number.isNaN(p);
        case 'posreals':       return p > 0;
        case 'nonnegreals':    return p >= 0;
        case 'unitinterval':   return p >= 0 && p <= 1;
        case 'integers':       return Number.isInteger(p);
        case 'posintegers':    return Number.isInteger(p) && p >= 1;
        case 'nonnegintegers': return Number.isInteger(p) && p >= 0;
        case 'booleans':       return p === 0 || p === 1;
      }
      // A set held in a BINDING (`window = interval(-3.0, 3.0)`; `x in
      // window`). §03 makes a set a value, so the name need not be one of
      // the named sets above. Its resolved value is the runtime descriptor
      // `interval` evaluates to; membership is the same closed-interval
      // test as the inline spelling.
      if (setName != null && env && setName in env) {
        const sv = env[setName];
        if (sv && sv.kind === 'interval') {
          const lo = sv.a !== undefined ? sv.a : sv.lo;
          const hi = sv.b !== undefined ? sv.b : sv.hi;
          return p >= lo && p <= hi;
        }
      }
      throw new Error("evaluateCall: `in` unsupported set shape (kind="
        + (sIR && sIR.kind) + (sIR && sIR.op ? ", op=" + sIR.op : "") + ")");
    };
    // §03 "Cartesian power": `cartpow(S, size)` "produces the Cartesian power
    // of `S` with shape `size`", so a point is a member exactly when EVERY cell
    // is in `S` — the per-cell conjunction. §05 "Broadcasting syntax" leaves no
    // other spelling: `in` "has no dotted form (its right operand is a set, not
    // a broadcastable value)", so the reduce belongs to `in` itself. The
    // determiniser's set-valued image over a vector variate emits exactly this
    // (flatppl-rust determinizer/src/invert.rs::Image::vector_condition, e.g.
    // `y in cartpow(posreals, 3)` for `pushfwd(exp, ·)`).
    // The number of scalars one element of a set occupies in a positional
    // product's `cat` (§03 "Cartesian product").
    const sizeOf = (sIR: any) => {
      const raw = evaluateExpr(sIR, env);
      return Number(valueLib.isValue(raw) ? raw.data[0] : raw);
    };
    const widthOf = (sIR: any): number => {
      sIR = require('./let-view.ts').topOf(sIR);
      if (sIR && sIR.kind === 'call' && sIR.op === 'cartpow' && sIR.args?.length === 2) {
        return sizeOf(sIR.args[1]) * widthOf(sIR.args[0]);
      }
      if (sIR && sIR.kind === 'call' && VECTOR_SET_OPS.has(sIR.op) && sIR.args?.length === 1) {
        return sizeOf(sIR.args[0]);
      }
      if (sIR && sIR.kind === 'call' && sIR.op === 'cartprod') {
        if (Array.isArray(sIR.fields) && sIR.fields.length > 0) {
          throw new Error('evaluateCall: `in` over a positional cartprod with a record '
            + 'component: a record does not concatenate (spec §03 "Cartesian product")');
        }
        return (sIR.args || []).reduce((a: number, c: any) => a + widthOf(c), 0);
      }
      return 1;
    };
    const _isScalarSet = (s0: any) => { const sIR = require('./let-view.ts').topOf(s0); return !(sIR && sIR.kind === 'call'
      && (sIR.op === 'cartpow' || sIR.op === 'cartprod' || VECTOR_SET_OPS.has(sIR.op))); };
    // Membership of a value in a set descriptor, recursing through product sets.
    const memberOf = (xv: any, setIR: any): boolean => {
    setIR = require('./let-view.ts').topOf(setIR);
    if (setIR?.kind === 'call' && setIR.op === 'cartpow' && setIR.args?.length === 2) {
      const [element, size] = setIR.args;
      const raw = evaluateExpr(size, env);
      const shape: number[] = valueLib.isValue(raw) && raw.shape.length
        ? Array.from(raw.data) : [Number(valueLib.isValue(raw) ? raw.data[0] : raw)];
      const cells = _classifyBroadcastSlot(valueLib.isValue(xv) ? valueLib._logicalDense(xv) : xv);
      if (!cells.coll || shape.length !== cells.outerRank || shape.some((n, i) => n !== cells.outerShape[i])) {
        const expected = shape.length === 1 ? 'a length-' + shape[0] + ' 1-D point' : 'shape [' + shape + ']';
        const actual = cells.outerRank === 1 ? 'length ' + cells.outerShape[0]
          : cells.coll ? 'shape [' + cells.outerShape + ']' : typeof xv;
        throw new Error('evaluateCall: `in` over cartpow expects ' + expected + ', got ' + actual);
      }
      const scalar = _isScalarSet(element);
      if (scalar && cells.kind === 'flat' && !valueLib.isComplexValue(cells.V)) {
        return cells.V.data.every((p: number) => pointIn(p, element));
      }
      const index = new Array<number>(shape.length);
      function everyCell(axis: number): boolean {
        if (axis === shape.length) {
          const point = cells.getCell(index);
          return scalar ? pointIn(point, element) : memberOf(point, element);
        }
        for (let i = 0; i < shape[axis]; i++) {
          index[axis] = i;
          if (!everyCell(axis + 1)) return false;
        }
        return true;
      }
      return everyCell(0);
    }
    let x = xv;
    if (valueLib.isComplexValue(xv)) {
      const { re, im } = valueLib.readComplex(valueLib._logicalDense(xv));
      x = xv.shape.length === 0 ? complexScalar(re[0], im[0])
        : Array.from(re as Float64Array, (r, i) => complexScalar(r, im[i]));
    } else if (valueLib.isValue(xv)) {
      x = xv.shape.length === 0 ? xv.data[0] : xv.data;
    }
    // §03 "Cartesian product": a record lies in `cartprod(name = S, …)` when
    // each field lies in the set of the same name, whatever the field order,
    // and a positional point lies in `cartprod(S1, S2, …)` when each component
    // lies in its set. The determiniser's record truncation emits the record
    // form (`record(s = p) in cartprod(s = cartpow(posreals, 2))`).
    if (setIR && setIR.kind === 'call' && setIR.op === 'cartprod') {
      const named = Array.isArray(setIR.fields) && setIR.fields.length > 0;
      if (named) {
        const names = setIR.fields.map((f: any) => f.name);
        const isRecord = xv && typeof xv === 'object' && !Array.isArray(xv)
          && !ArrayBuffer.isView(xv) && !valueLib.isValue(xv) && !xv.__table__;
        const keys = isRecord ? Object.keys(xv) : [];
        if (!isRecord || keys.length !== names.length
            || !names.every((n: string) => Object.prototype.hasOwnProperty.call(xv, n))) {
          throw new Error('evaluateCall: `in` over cartprod(' + names.join(', ')
            + ') expects a record with exactly those fields, got '
            + (isRecord ? 'fields ' + keys.join(', ') : typeof xv));
        }
        return setIR.fields.every((f: any) => memberOf(xv[f.name], f.value));
      }
      const parts = Array.isArray(setIR.args) ? setIR.args : [];
      // A positional product of record sets is the record set of all their
      // fields, so each component checks its own fields of the record.
      const recordSet = (sp: any) => sp && sp.kind === 'call' && sp.op === 'cartprod'
        && Array.isArray(sp.fields) && sp.fields.length > 0;
      if (parts.length > 0 && parts.every(recordSet)) {
        return memberOf(xv, { kind: 'call', op: 'cartprod',
          fields: parts.flatMap((sp: any) => sp.fields) });
      }
      // A member is the `cat` of one element per component set, so a vector
      // component spans its own width of the point.
      const widths = parts.map(widthOf);
      const total = widths.reduce((a: number, b: number) => a + b, 0);
      const comps = valueLib.isValue(xv) ? Array.from(xv.data)
        : (xv && typeof xv !== 'string' && typeof xv.length === 'number') ? Array.from(xv) : null;
      if (comps == null || comps.length !== total) {
        throw new Error('evaluateCall: `in` over a positional cartprod expects a length-'
          + total + ' 1-D point, got ' + (comps == null ? typeof xv : 'length ' + comps.length));
      }
      let at = 0;
      return parts.every((sp: any, i: number) => {
        const w = widths[i];
        const part = _isScalarSet(sp) ? comps[at] : comps.slice(at, at + w);
        at += w;
        return memberOf(part, sp);
      });
    }
    // §03 `stdsimplex(n)`, `ordered(n)`, `zerosum(n)`: sets of whole n-vectors.
    if (setIR && setIR.kind === 'call' && VECTOR_SET_OPS.has(setIR.op)
        && Array.isArray(setIR.args) && setIR.args.length === 1) {
      const sizeRaw = evaluateExpr(setIR.args[0], env);
      const n = Number(valueLib.isValue(sizeRaw) ? sizeRaw.data[0] : sizeRaw);
      const cells = (x != null && typeof x !== 'string' && typeof x.length === 'number')
        ? x : null;
      if (cells == null || !Number.isInteger(n) || cells.length !== n) {
        throw new Error('evaluateCall: `in` over ' + setIR.op + '(' + n + ') expects a length-'
          + n + ' 1-D point, got ' + (cells == null ? typeof x : 'length ' + cells.length));
      }
      return inVectorSet(cells, setIR.op);
    }
    return pointIn(x, setIR);
    };
    return memberOf(xRaw, setIR);
  }
  // Higher-order value-domain ops (engine-concepts §18.1 Phase 5c):
  // broadcast / reduce / scan / filter migrated to ops-declarations.ts
  // as kind='higher-order'. Their `logical(ir, ctx)` does its own
  // callable resolution and iteration using ctx.evaluateExpr +
  // ctx.resolveFn. aggregate also migrated — it delegates to
  // `_evalAggregate` from sampler-aggregate.ts via its OpDecl.
  if (op === 'broadcast' || op === 'reduce' || op === 'scan' || op === 'filter') {
    return opsModule.dispatchHigherOrder(op, ir, {
      env,
      evaluateExpr,
      resolveFn: _resolveFn,
    });
  }
  if (op === 'bincounts') {
    // bincounts(bins, data) — count data points falling into bins.
    // 1D case: bins is a vector of n+1 edges defining n bins;
    // returns an n-vector of integer counts. Bin semantics: left-
    // closed / right-open for interior bins, the LAST bin is also
    // right-closed so a point exactly at the upper boundary lands in
    // the last bin (spec §07 Binning). Points outside [bins[0], bins[n]]
    // are ignored.
    // Multi-D case (bins is a record of edge vectors): not yet
    // supported — falls through to an explicit error.
    const kw = ir.kwargs || {};
    const binsRaw: any = kw.bins != null ? evaluateExpr(kw.bins, env)
                                 : evaluateExpr(ir.args[0], env);
    const dataRaw = kw.data != null ? evaluateExpr(kw.data, env)
                                 : evaluateExpr(ir.args[1], env);
    const bins = valueLib.isValue(binsRaw) ? binsRaw.data : binsRaw;
    const data = valueLib.isValue(dataRaw) ? dataRaw.data : dataRaw;
    if (!bins || typeof bins.length !== 'number'
        || (bins.length > 0 && typeof bins[0] !== 'number')) {
      throw new Error('bincounts: multi-dimensional binning not yet supported');
    }
    const n: any = bins.length - 1;
    if (n < 0) throw new Error('bincounts: bins must have at least 1 edge');
    for (let k = 1; k < bins.length; k++) {
      if (!(bins[k] > bins[k - 1])) {
        throw new Error('bincounts: the bin edges must be strictly increasing (spec §07)');
      }
    }
    // Spec §07 result: rank-1 integer count vector. Returned as a
    // shape-explicit Value (engine-concepts §2.1).
    const counts = new Float64Array(n);
    const last = n - 1;
    const lo = bins[0], hi = bins[n];
    for (let i = 0; i < data.length; i++) {
      const x = data[i];
      if (x < lo || x > hi) continue;
      // Linear scan — adequate for typical bin counts (≤ few hundred).
      for (let j = 0; j < n; j++) {
        if (x >= bins[j] && (x < bins[j + 1] || (j === last && x === bins[j + 1]))) {
          counts[j]++;
          break;
        }
      }
    }
    return { shape: [n], data: counts };
  }
  if (op === 'stepwise') {
    // Piecewise constant: edges has length n+1, values has length n.
    // For x in [edges[i], edges[i+1]) return values[i]; right edge
    // is closed for the last bin.
    const kw = ir.kwargs || {};
    const edgesRaw  = kw.edges  != null ? evaluateExpr(kw.edges,  env)
                                     : evaluateExpr(ir.args[0], env);
    const valuesRaw: any = kw.values != null ? evaluateExpr(kw.values, env)
                                     : evaluateExpr(ir.args[1], env);
    const x      = kw.x      != null ? evaluateExpr(kw.x,      env)
                                     : evaluateExpr(ir.args[2], env);
    const edges  = valueLib.isValue(edgesRaw)  ? edgesRaw.data  : edgesRaw;
    const values: any = valueLib.isValue(valuesRaw) ? valuesRaw.data : valuesRaw;
    const n = values.length;
    if (edges.length !== n + 1) {
      throw new Error('stepwise: edges length must equal values length + 1');
    }
    if (x < edges[0] || x > edges[n]) return NaN;
    // Linear scan — fine for typical bin counts (≤ few hundred); a
    // binary search would help for very long edge vectors.
    for (let i = 0; i < n; i++) {
      if (x >= edges[i] && (x < edges[i + 1] || (i === n - 1 && x === edges[i + 1]))) {
        return values[i];
      }
    }
    return NaN;
  }
  // §03 `record(t)` — convert a table's columns to a record, the reverse of
  // `table(r)` below. The analyzer admits this spelling and §03 states it
  // normatively ("converted to such records via `record(t)`, due to
  // FlatPPL auto-splatting"); with no field kwargs the generic branch below
  // would otherwise return an empty object.
  if (op === 'record' && (!Array.isArray(ir.fields) || ir.fields.length === 0)
      && Array.isArray(ir.args) && ir.args.length === 1) {
    const tv = evaluateExpr(ir.args[0], env);
    if (tv && tv.__table__ === true) {
      const out: Record<string, any> = {};
      for (const k in tv.columns) {
        if (!Object.prototype.hasOwnProperty.call(tv.columns, k)) continue;
        const colV = tv.columns[k];
        /* c8 ignore start -- statically pre-empted: typeinfer's `inferRecord`
           rejects a table-valued column with the same message before this
           ever runs. Kept as a runtime guard for paths that never ran
           inference (the worker, hand-built IR). */
        if (colV && colV.__table__ === true) {
          throw new Error('record: column \'' + k + '\' of the table is itself a table, but a '
            + 'record field may not be a table (spec §03: record fields are scalars, '
            + 'arrays, or records)');
        }
        /* c8 ignore stop */
        out[k] = colV;
      }
      return out;
    }
    // Already a record — converting is the identity, mirroring `table(t)`.
    if (tv && typeof tv === 'object' && !Array.isArray(tv)) return tv;
    /* c8 ignore start -- unreachable from source: typeinfer's `inferRecord`
       conversion rejects any other argument type statically with the same
       message. Kept as a runtime guard for paths that never ran inference
       (the worker, hand-built IR); the throw always exits the block, so the
       closing brace below is unreachable too. */
    throw new Error('record: a positional argument must be a table (spec §03 `record(t)`)');
  }
  /* c8 ignore stop */
  // record(...) — build a JS object from the call's `fields` array
  // (lowered from surface `record(a=x, b=y)`). Field values are
  // evaluated; keys are static names from the fields array.
  if (op === 'record' && Array.isArray(ir.fields)) {
    const out: Record<string, any> = {};
    for (const f of ir.fields) out[f.name] = evaluateExpr(f.value, env);
    return out;
  }
  // table(col1=..., col2=...) per spec §03 §11. At runtime, a table
  // is a `__table__` marker object: { __table__: true, columns: {col→array} }.
  // The marker distinguishes a table value from a plain record (which
  // is just a JS object with field values). Downstream consumers
  // (get, lengthof, reductions, broadcast) branch on the marker.
  // §03 `table(r)` — promote a record of equal-length vectors. The analyzer
  // admits this spelling and §03 states it normatively, but with no column
  // kwargs the branch below never ran, so the call produced no value at all.
  if (op === 'table' && (!Array.isArray(ir.fields) || ir.fields.length === 0)
      && Array.isArray(ir.args) && ir.args.length === 1) {
    const rv = evaluateExpr(ir.args[0], env);
    if (rv && rv.__table__ === true) return rv;   // already a table: identity
    /* c8 ignore start -- unreachable from source: typeinfer's `inferTable`
       promotion rejects a non-record argument, an unequal-length record and a
       non-vector field statically, with the same three messages. These stay as
       runtime guards because ARITH_OPS / evaluateCall are also driven by paths
       that never ran inference (the worker, hand-built IR). */
    if (!rv || typeof rv !== 'object' || Array.isArray(rv)) {
      throw new Error('table: a positional argument must be a record of '
        + 'equal-length vectors (spec §03 `table(r)`)');
    }
    /* c8 ignore stop */
    const columns: Record<string, any> = {};
    let nrows: number | null = null;
    // Every field is a vector: §03 "Records" — "Field values may be scalars,
    // arrays, or records" — admits no table, so there is no sub-table case here.
    for (const k in rv) {
      if (!Object.prototype.hasOwnProperty.call(rv, k)) continue;
      const colV = rv[k];
      const len = valueLib.isValue(colV) ? colV.shape[0]
                : (colV && typeof colV.length === 'number') ? colV.length : null;
      /* c8 ignore start -- see the guard note above: statically pre-empted. */
      if (len === null) {
        throw new Error(`table: field '${k}' of the promoted record must be a `
          + `vector, got ${typeof colV}`);
      }
      if (nrows !== null && nrows !== len) {
        throw new Error(`table: promoted record field '${k}' has length ${len}, but `
          + `earlier fields have length ${nrows} (spec §03: all columns must have equal length)`);
      }
      /* c8 ignore stop */
      if (nrows === null) nrows = len;
      columns[k] = colV;
    }
    if (nrows === null) throw new Error('table: at least one column required');
    return { __table__: true, columns, nrows };
  }
  if (op === 'table' && Array.isArray(ir.fields)) {
    const columns: Record<string, any> = {};
    let nrows: number | null = null;
    for (const f of ir.fields) {
      const colV = evaluateExpr(f.value, env);
      // A column is a vector (Value / typed array / JS array) or a table
      // (spec §03: a table-valued column). A sub-table column's length is
      // its own row count.
      const isSubTable = colV && colV.__table__ === true;
      const arr = isSubTable ? colV
                : valueLib.isValue(colV) ? colV
                : (colV && colV.BYTES_PER_ELEMENT !== undefined) ? colV
                : Array.isArray(colV) ? colV
                : null;
      if (arr === null) {
        throw new Error(`table: column '${f.name}' must be a vector or a table, got ${typeof colV}`);
      }
      const len = isSubTable ? arr.nrows
                : valueLib.isValue(arr) ? arr.shape[0] : arr.length;
      if (nrows === null) nrows = len;
      else if (nrows !== len) {
        throw new Error(`table: column '${f.name}' has length ${len}, but earlier columns have length ${nrows} (spec §03: all columns must have equal length)`);
      }
      columns[f.name] = arr;
    }
    return { __table__: true, columns, nrows: nrows || 0 };
  }
  // rnginit(<bytes>) / rnginit(<integer>) — produces a fresh Philox state
  // from a byte vector via FNV-1a-based key derivation (rng.seedFromBytes).
  // A scalar seed goes through the SAME byte path, per spec §07 `rnginit`:
  // an integer n in {0, …, 2^64 - 1} "denotes the byte vector of the 8-byte
  // little-endian unsigned encoding of n".
  if (op === 'rnginit') {
    const args = ir.args || [];
    if (args.length !== 1) {
      throw new Error(`evaluateExpr: rnginit expects 1 arg, got ${args.length}`);
    }
    const seedRaw: any = evaluateExpr(args[0], env);
    const scalar = seedScalar(seedRaw);
    if (scalar !== null) return rng.seedFromBytes(seedBytesFromInteger(scalar));
    if (!isByteVector(seedRaw)) {
      throw new Error(`evaluateExpr: rnginit seed must be a non-empty byte vector (array of integers in 0..255) or an integer in 0..2^64-1`);
    }
    const seed = valueLib.isValue(seedRaw) ? Array.from(seedRaw.data) : seedRaw;
    return rng.seedFromBytes(seed);
  }
  // rngstate(<bytes>) — round-trip an externally-serialized state.
  // Round-trip semantics: rngstate(bytesFromState(s)) ≡ s.
  if (op === 'rngstate') {
    const args = ir.args || [];
    if (args.length !== 1) {
      throw new Error(`evaluateExpr: rngstate expects 1 arg, got ${args.length}`);
    }
    const bytesRaw: any = evaluateExpr(args[0], env);
    if (!isByteVector(bytesRaw)) {
      throw new Error(`evaluateExpr: rngstate bytes must be a byte vector (array of integers in 0..255)`);
    }
    const bytes = valueLib.isValue(bytesRaw) ? Array.from(bytesRaw.data) : bytesRaw;
    return rng.stateFromBytes(bytes);
  }
  // rand(<measure-IR>, <state>) — generate a sample from a closed
  // measure with explicit state threading. Per spec §sec:random rand
  // returns a tuple (value, new_state). The measure arg is NOT
  // evaluated as a value — it's passed verbatim to the in-module measure
  // walker (`walk`, below) which handles iid / joint / record /
  // leaf-distribution recursion and threads the rng state. Refused for
  // measures rand can't sample (weighted, logweighted, bayesupdate,
  // multivariate truncation) by the walker's dispatch — those throw with
  // a clear message.
  if (op === 'rand') {
    return evaluateRand(ir, env);
  }
  // rand_succ(state) — the value-domain successor rngstate for a COMPOSITE
  // `rand` (engine-concepts §11). Synthesised by the lift rand_succ
  // rewrite for the state half `tuple_get(rand(iid(<composite>,n), state), 1)`;
  // never surface syntax. The composite draw (matRandSample) takes split
  // lane 0 of the parent key; the successor is split lane 1 — so this
  // depends ONLY on the parent state and never walks the (unwalkable)
  // composite measure. Composite succession chains by SPLIT key-derivation,
  // orthogonal to a leaf rand's successor (the threaded counter-advanced
  // state from sampleLeafN). Returns a fresh rngstate, evaluable
  // synchronously so a chained `rand` consumes it via fixedValues /
  // evaluateExpr. The lane assignment is the single-source-of-truth
  // randSplitLanes helper shared with matRandSample.
  //
  // The successor is derived from state.key ONLY — state.counter is read as
  // a type guard but not used (the SPLIT paradigm: a fresh key per lane,
  // not a counter advance). This is sound because composite state halves
  // always originate from rnginit or a prior rand_succ, both counter-zero;
  // two composite chains that share a key would need to share an rnginit
  // seed, which already makes them the same stream by design.
  if (op === 'rand_succ') {
    const args = ir.args || [];
    if (args.length !== 1) {
      throw new Error(`evaluateExpr: rand_succ expects 1 arg (state), got ${args.length}`);
    }
    const state: any = evaluateExpr(args[0], env);
    if (!state || typeof state !== 'object' || !state.key || !state.counter) {
      throw new Error(`evaluateExpr: rand_succ's arg must be an rngstate (got ${typeof state})`);
    }
    const { succKey } = rng.randSplitLanes(state.key);
    return rng.stateFromKey(succKey[0], succKey[1]);
  }
  if (op === '_logProbitAtEdge') {
    const top = evaluateExpr(ir.args[0],env), d = evaluateExpr(ir.args[1],env);
    // log Φ(top+d) + top²/2. Keep d separate even when top+d rounds to top.
    const erfcx = require('@stdlib/math-base-special-erfcx');
    return Math.log(erfcx(-(top+d)/Math.SQRT2))-Math.LN2-d*(top+d/2);
  }
  // §06: solve a X + b ⋚ 0 for X. A negative slope reverses the side
  // of the cut but preserves its inclusion. Zero slope leaves a point mass.
  if (op === '_logAffineComparison') {
    const [law, scale, shift, test, predicate] = ir.args;
    const entry = lookupDistribution(law);
    const values = resolveParams(law, entry, env);
    paramDomains.checkParams(law.op, entry.params, values);
    const a = +evaluateExpr(scale, env), b = +evaluateExpr(shift, env);
    const op = test.value as 'lt' | 'le' | 'gt' | 'ge';
    const upper = (op === 'gt' || op === 'ge') === (a > 0);
    let cut = -b / a;
    if (predicate) {
      const accepts = (k: number) => !!evaluateExpr(predicate,
        Object.assign(Object.create(env ?? null), { '%selectorAtom': k }));
      if (a === 0) return accepts(0) ? 0 : -Infinity;
      cut = lastLowerCount(cut, k => accepts(k) !== upper);
    } else if (a === 0) return ARITH_OPS[op](b, 0) ? 0 : -Infinity;
    // The lower tail includes its final atom. A continuous law gives
    // the endpoint zero mass for either spelling of the comparison.
    return require('./binned-poisson.ts').logScalarInterval(law, entry, values,
      upper ? cut : -Infinity, upper ? Infinity : cut, false, true);
  }
  if (op === '_logNormalCDF') {
    const hi = evaluateExpr(ir.args[0],env);
    const lo = ir.args.length === 1 ? -Infinity : evaluateExpr(ir.args[1],env);
    const value = lo === -Infinity ? require('./special-functions.ts').log_ndtr(hi)
      : require('./forward-cdf.ts').logIntervalProbability('Normal', {mu:0,sigma:1}, lo, hi);
    // Every nonempty interval has positive Normal mass. An empty
    // interval can give a zero weight.
    if (hi > lo && !Number.isFinite(value))
      throw new Error('weighted: the log probability of a nonempty Normal interval is outside the numerical range');
    return value;
  }
  if (op === '_leafLogMass') {
    if (ir.terms) {
      const fast = require('./leaf-mass-quad.ts').linearLogMass(ir, (arg: any) => +evaluateExpr(arg, env));
      if (fast != null) return fast;
      if (ir.probitBounds && evaluateExpr(ir.args[ir.offset],env) < 0)
        throw new Error('normalize: cannot resolve the probability near the support boundary');
    }
    const logMass = require('./mat-density.ts').weightedLeafQuadLogZ(ir, {
      fixedValues: new Map(Object.entries(env)), moduleRegistry: env.__moduleRegistry,
    });
    if (logMass == null) throw new Error('normalize: cannot integrate the weight at this parameter point');
    return ir.offset ? logMass - evaluateExpr(ir.args[ir.offset],env) : logMass;
  }
  // Internal §06 interval integral. Only the exponential slope is live.
  if (op === '_tiltedPolynomialLogMass') {
    return require('./box-mass.ts').tiltedPolynomialLogMass(ir, +evaluateExpr(ir.args[0], env));
  }
  // §06. Inside a callback the measure closes only when its arguments
  // are bound. Integrate at this point, without sampling any variates.
  if (op === 'totalmass') {
    const measure = require('./density.ts').inlineMeasureRefs(ir.args[0], { resolveMeasureRef: env.__resolveMeasureRef });
    // A named law can capture values the fixed pass has deferred. Let the
    // materialiser expand the law and supply those values to the worker.
    const { collectSelfRefs, valueToPlain } = require('./ir-shared.ts');
    const inputs = Object.create(null);
    for (const name of collectSelfRefs(measure, false, true)) {
      inputs[name] = valueToPlain(resolveRef({ name, ns: 'self' }, env));
    }
    const closed = require('./signatures.ts').substituteBoundaryValues(measure, inputs);
    const { fixedComponentLogMass, totalMassValue } = require('./mat-density.ts');
    const logMass = fixedComponentLogMass(closed, {
      bindings: new Map(), fixedValues: new Map(), moduleRegistry: env.__moduleRegistry,
    });
    if (logMass == null) throw require('./limitations.ts').engineLimitation('totalmass', 'callback integral');
    return totalMassValue(closed, logMass);
  }
  // CLM has already expanded this kernel. Score it at the current atom,
  // including when the score is part of an arithmetic expression.
  if (op === 'logdensityof' && (ir.expandedLikelihood
      || ['truncate', 'weighted', 'logweighted', 'superpose', 'select', 'normalize'].includes(ir.args[0]?.op))) {
    const opts = { tally: 'clamped', resolveMeasureRef: env.__resolveMeasureRef,
      parseSet: (setIR: any) => require('./ir-shared.ts').parseSetIR(setIR, null) };
    return require('./density.ts').logDensity(ir.args[0], evaluateExpr(ir.args[1], env), env, opts);
  }
  // A scalar density in a weight (§06) is evaluated at the current
  // variate, including when that variate also enters the parameters.
  if (op === 'logdensityof' && isKnownDistribution(ir.args[0]?.op)) {
    const [measure, point] = ir.args;
    const params = resolveParams(measure, lookupDistribution(measure), env);
    return require('./density-prims.ts').builtinLogdensityofPositional(
      measure.op, params, evaluateExpr(point, env));
  }
  // An inlined broadcast of a distribution (§04) is an independent product
  // that the density walker can score directly at this atom. Other measures
  // need the orchestrator's expansion and singularity checks.
  if (op === 'logdensityof' && ir.args[0]?.op === 'broadcast') {
    const [measure, point] = ir.args;
    const head = measure.args[0];
    if (head?.kind === 'ref' && isKnownDistribution(head.name)) {
      return require('./density.ts').logDensity(measure, evaluateExpr(point, env), env, { tally: 'clamped' });
    }
  }
  // builtin_logdensityof(kernel, kernel_input, x) — FlatPDL primitive,
  // spec §07 §sec:measure-eval-prims. The single per-kernel
  // log-density ABI: dispatch lives in `density-prims.ts`'s
  // `builtinLogdensityof`. `kernel` resolves to a bare distribution
  // name via three accepted IR shapes:
  //   - {kind:'lit', value:'Normal'}              — string-literal name
  //   - {kind:'call', op:'Normal', args:[]}        — no-arg kernel call
  //   - {kind:'ref', name:'Normal'}               — bare identifier
  //     (only when the name is a known distribution; the lowerer
  //     leaves bare distribution names as refs)
  // `kernel_input` is a record matching the kernel's kwarg interface.
  if (op === 'builtin_logdensityof') {
    const args = ir.args || [];
    if (args.length !== 3) {
      throw new Error(`evaluateExpr: builtin_logdensityof expects 3 args `
        + `(kernel, kernel_input, x), got ${args.length}`);
    }
    const kernelName = _resolveKernelName(args[0], env);
    const kernelInput = evaluateExpr(args[1], env);
    const x = evaluateExpr(args[2], env);
    const densityPrims = require('./density-prims.ts');
    return densityPrims.builtinLogdensityof(kernelName, kernelInput, x);
  }
  // Canonical transports (spec §07 §sec:measure-eval-prims). Same
  // signature for all four (kernel, kernel_input, point); the four
  // functions dispatch into density-prims's `builtinTouniform` etc.
  if (op === 'builtin_touniform' || op === 'builtin_fromuniform'
      || op === 'builtin_tonormal' || op === 'builtin_fromnormal') {
    const args = ir.args || [];
    if (args.length !== 3) {
      throw new Error(`evaluateExpr: ${op} expects 3 args `
        + `(kernel, kernel_input, point), got ${args.length}`);
    }
    const kernelName = _resolveKernelName(args[0], env);
    const kernelInput = evaluateExpr(args[1], env);
    const point = evaluateExpr(args[2], env);
    const densityPrims = require('./density-prims.ts');
    if (op === 'builtin_touniform')   return densityPrims.builtinTouniform(kernelName, kernelInput, point);
    if (op === 'builtin_fromuniform') return densityPrims.builtinFromuniform(kernelName, kernelInput, point);
    if (op === 'builtin_tonormal')    return densityPrims.builtinTonormal(kernelName, kernelInput, point);
    return densityPrims.builtinFromnormal(kernelName, kernelInput, point);
  }
  // builtin_sample(rngstate, kernel, kernel_input, [n, m, ...]) — FlatPDL
  // primitive. We synthesise the measure IR `kernel(...kernel_input)`
  // (optionally wrapped in `iid(..., size)` for the trailing dims) and
  // route through the in-module measure walker, exactly the path `rand`
  // takes — same RNG-state threading, same per-distribution math.
  if (op === 'builtin_sample') {
    const args = ir.args || [];
    if (args.length < 3) {
      throw new Error(`evaluateExpr: builtin_sample expects at least 3 args `
        + `(rngstate, kernel, kernel_input, [n, m, ...]), got ${args.length}`);
    }
    const state: any = evaluateExpr(args[0], env);
    if (!state || typeof state !== 'object' || !state.key || !state.counter) {
      throw new Error(`evaluateExpr: builtin_sample's rngstate must be an rngstate `
        + `(got ${typeof state})`);
    }
    const kernelName = _resolveKernelName(args[1], env);
    const mIR = _synthSampleMeasureIR(kernelName, args[2], args.slice(3), env);
    const opts: any = {};
    if (env && typeof env.__resolveMeasureRef === 'function') {
      opts.resolveMeasureRef = env.__resolveMeasureRef;
    }
    if (env && typeof env.__resolveValueRef === 'function') {
      opts.resolveValueRef = env.__resolveValueRef;
    }
    const r: any = walk(state, mIR, env, opts);
    return [r.value, r.state];
  }
  // interval(a, b) — spec §03 value-set. A determinate value when its
  // endpoints are fixed: evaluate to { kind:'interval', a, b } (the shape
  // Uniform's density support-reader consumes, density-prims.ts). Only a
  // proper finite interval (a < b, both finite) is a value here; anything
  // else is not a usable Uniform support, so refuse with a clear message
  // (deliberately NOT the "not evaluable in sampler context" phrase, which
  // fixed-eval maps to its UNSUPPORTED op-gap sentinel).
  if (op === 'interval') {
    const iargs = ir.args || [];
    if (iargs.length !== 2) {
      throw new Error(`evaluateExpr: interval expects 2 args, got ${iargs.length}`);
    }
    const a = evaluateExpr(iargs[0], env);
    const b = evaluateExpr(iargs[1], env);
    if (typeof a !== 'number' || typeof b !== 'number'
        || !Number.isFinite(a) || !Number.isFinite(b) || !(a < b)) {
      throw new Error(`evaluateExpr: interval(a, b) needs finite a < b (got ${a}, ${b})`);
    }
    return { kind: 'interval', a, b };
  }
  if (['cartpow', 'cartprod', 'stdsimplex', 'zerosum', 'ordered'].includes(op)) {
    const support = require('./reference-support.ts');
    const s = support.resolveValueSupport(ir, (a: any) => evaluateExpr(a, env));
    if (s) return s;
  }
  // Calls to other built-ins, user-defined functions, etc. aren't expected
  // inside distribution parameters in the visualizer's scope. The
  // orchestrator should pre-evaluate those and supply concrete numbers
  // via env if the model uses them.
  //
  // `flatpplUnresolvedRef`: this is a category error (a measure/kernel
  // construction reached as a value, e.g. a disintegrate-synthesised
  // `effectiveValue`), not a broken evaluation — fixed-values.ts's
  // `_compute` reads this tag to keep it a silent UNRESOLVED rather than
  // surfacing a diagnostic for an expression that was never a value.
  if (op === 'logdensityof' && ['likelihoodof', 'joint_likelihood'].includes(ir.args[0]?.op)) {
    const err = require('./limitations.ts').unsupportedRoute('a likelihood score inside an expression', 'value evaluation');
    err.flatpplUnresolvedRef = true;
    throw err;
  }
  const notAValue: any = new Error(
    `evaluateExpr: call op '${op}' not evaluable in sampler context — ` +
    `the orchestrator should pre-resolve this`
  );
  notAValue.flatpplUnresolvedRef = true;
  throw notAValue;
}

// Predicate guarding rnginit / rngstate: argument must be an iterable of
// integers in [0, 255]. Float64Arrays whose entries happen to be small
// integers are also accepted; shape-explicit Values are unwrapped.
function isByteVector(x: any) {
  if (valueLib.isValue(x)) x = x.data;
  // §07: "Any non-empty vector is accepted", so an empty seed is not a seed.
  if (!x || typeof x !== 'object' || typeof x.length !== 'number' || x.length === 0) return false;
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    if (typeof v !== 'number' || !Number.isFinite(v)) return false;
    if (v < 0 || v > 255 || Math.floor(v) !== v) return false;
  }
  return true;
}

// 2^64 — the exclusive upper bound on a scalar `rnginit` seed. Exact as a
// double (a power of two), so the `< SEED_SCALAR_BOUND` test is exact.
const SEED_SCALAR_BOUND = 18446744073709551616;

// The scalar value of an `rnginit` seed argument, or null when the argument is
// not a scalar (and so is a byte vector for `isByteVector` to judge). Throws on
// a scalar the spec's set {0, …, 2^64 - 1} excludes, rather than returning null
// and letting the byte-vector refusal report a shape problem instead.
//
// An integer reaches here as a DOUBLE — a plain number, or a rank-0 Value whose
// storage is a length-1 Float64Array. Nothing in the engine produces a bigint,
// so no bigint case is carried here.
//
// A rank-0 Value is a scalar even though its storage is a length-1
// Float64Array, which `isByteVector` would otherwise read as a one-byte vector.
function seedScalar(x: any): number | null {
  let n: number;
  if (typeof x === 'number') {
    n = x;
  } else if (valueLib.isValue(x) && x.shape.length === 0) {
    n = x.data[0];
  } else {
    return null;
  }
  if (!Number.isInteger(n) || n < 0 || n >= SEED_SCALAR_BOUND) {
    throw new Error(`evaluateExpr: rnginit integer seed must lie in 0..2^64-1, got ${n}`);
  }
  return n;
}

// The 8-byte little-endian unsigned encoding of `n`, per spec §07 `rnginit`.
//
// Exact for every integer a double represents exactly: such an `n` is
// m * 2^e with m < 2^53, so each `n / 256` stays exactly representable and
// `Math.floor` returns the true quotient. A seed above 2^53 that the source
// spelled as a non-representable literal was already rounded to a nearby
// representable integer before reaching here; this encodes the value the
// engine holds.
function seedBytesFromInteger(n: number): number[] {
  const bytes = new Array(8);
  let rest = n;
  for (let i = 0; i < 8; i++) {
    bytes[i] = rest % 256;
    rest = Math.floor(rest / 256);
  }
  return bytes;
}

function evaluateRand(ir: any, env: any): any {
  const args = ir.args || [];
  if (args.length !== 2) {
    throw new Error(`evaluateExpr: rand expects 2 args (measure, state), got ${args.length}`);
  }
  const state: any = evaluateExpr(args[1], env);
  if (!state || typeof state !== 'object' || !state.key || !state.counter) {
    throw new Error(`evaluateExpr: rand's second arg must be an rngstate (got ${typeof state})`);
  }
  // resolveMeasureRef: when the measure arg is a self-ref to another
  // binding (e.g. `m_alias`), the walker needs an IR for that binding.
  // The orchestrator supplies a closure when calling us; the bare-
  // sampler path resolves only literal measure calls inline. If a ref
  // shows up without resolveMeasureRef, the walker throws a clear error.
  //
  // resolveValueRef: parallel hook for value-position refs inside the
  // measure's distribution params (e.g. `Normal(mu = ref a)` where `a`
  // is a stochastic ancestor). When env doesn't pre-carry the value
  // the resolver samples it on demand, threading state. Same passthrough
  // pattern: the orchestrator builds the closure, evaluateRand just
  // forwards what's been parked on env.
  const opts: any = {};
  if (env && typeof env.__resolveMeasureRef === 'function') {
    opts.resolveMeasureRef = env.__resolveMeasureRef;
  }
  if (env && typeof env.__resolveValueRef === 'function') {
    opts.resolveValueRef = env.__resolveValueRef;
  }
  const r: any = walk(state, args[0], env, opts);
  return [r.value, r.state];
}

// Build a synthetic measure IR `kernel(...kernelInputKwargs)` from a
// kernel name + the kernel_input IR + optional trailing dim IRs. Used
// by `builtin_sample(rngstate, kernel, kernel_input, n, m, ...)` to
// route through the in-module `walk` — same path `rand(m, state)` takes.
//
// `kernelInputIR` may be:
//   - an inline `record(...)` call (fields → kernel call kwargs),
//   - a call whose `.kwargs` field is already in the right shape (which
//     the surface grammar doesn't emit but tests may build directly), or
//   - a REF (or any expr) that resolves to a record VALUE — evaluated in
//     `env`, its fields lifted to `lit` IR so the synthesised kernel call
//     carries IR kwargs the same as the inline case (spec §07: kernel_input
//     is a record matching the kernel's kwarg interface; nothing restricts
//     it to a syntactic literal).
function _synthSampleMeasureIR(kernelName: string, kernelInputIR: any,
                                dimIRs: any[], env: any): any {
  let kwargs: Record<string, any>;
  if (kernelInputIR && kernelInputIR.kind === 'call'
      && kernelInputIR.op === 'record'
      && Array.isArray(kernelInputIR.fields)) {
    kwargs = {};
    for (const f of kernelInputIR.fields) kwargs[f.name] = f.value;
  } else if (kernelInputIR && kernelInputIR.kind === 'call'
             && kernelInputIR.kwargs
             && typeof kernelInputIR.kwargs === 'object') {
    kwargs = kernelInputIR.kwargs;
  } else {
    // Resolve a ref / expr to a record value, then lift each field to a
    // lit IR. A record value is a plain object — distinct from a Value
    // (shape-tagged), a typed/JS array, or a table.
    const recVal: any = evaluateExpr(kernelInputIR, env);
    const isPlainRecord = recVal && typeof recVal === 'object'
      && !Array.isArray(recVal)
      && recVal.BYTES_PER_ELEMENT === undefined
      && recVal.__table__ !== true
      && !valueLib.isValue(recVal);
    if (!isPlainRecord) {
      throw new Error('builtin_sample: kernel_input must be a record — an inline '
        + 'record(...) or a binding that resolves to one (got '
        + (recVal === null ? 'null' : typeof recVal) + ')');
    }
    kwargs = {};
    for (const k in recVal) {
      if (Object.prototype.hasOwnProperty.call(recVal, k)) {
        kwargs[k] = { kind: 'lit', value: recVal[k] };
      }
    }
  }
  const distIR: any = { kind: 'call', op: kernelName, kwargs };
  if (dimIRs.length === 0) return distIR;
  // Wrap in iid(M, size). Size is a literal vector when there are
  // multiple trailing dims; bare expr when there is exactly one.
  const sizeIR = (dimIRs.length === 1)
    ? dimIRs[0]
    : { kind: 'call', op: 'vector', args: dimIRs };
  return { kind: 'call', op: 'iid', args: [distIR, sizeIR] };
}

// Resolve the `kernel` arg of `builtin_logdensityof(kernel, …)` to a
// bare distribution name. Per spec §07 §sec:measure-eval-prims, kernel
// is a built-in kernel constructor (the spec restricts to built-ins; an
// arbitrary measure expression is disallowed). We accept the three
// shapes the lowerer can produce:
//   - {kind:'lit', value:'<name>'}              — string literal
//   - {kind:'call', op:'<name>', args:[…]}       — kernel call (we
//     read the op; any args/kwargs on this node are ignored because the
//     `kernel_input` arg carries the real input)
//   - {kind:'ref', name:'<name>'}                — bare identifier
// `<name>` must be a known kernel (REGISTRY entry or a multivariate
// MV_DENSITY_FNS entry); anything else is rejected.
function _resolveKernelName(ir: any, _env: any): string {
  if (!ir) throw new Error('builtin_logdensityof: kernel arg is missing');
  let name: string | null = null;
  if (ir.kind === 'lit' && typeof ir.value === 'string') name = ir.value;
  else if (ir.kind === 'call' && typeof ir.op === 'string') name = ir.op;
  else if (ir.kind === 'ref' && typeof ir.name === 'string') name = ir.name;
  if (name == null) {
    throw new Error('builtin_logdensityof: kernel must be a bare distribution name, '
      + `got IR kind=${ir.kind}`);
  }
  const densityPrims = require('./density-prims.ts');
  if (!densityPrims.isBuiltinKernel(name)) {
    throw new Error(`builtin_logdensityof: '${name}' is not a known built-in kernel`);
  }
  return name;
}


// =====================================================================
// Measure walker (was traceeval.ts) — value-position sampling primitive
// =====================================================================
//
// The single per-draw sample-side walker for FlatPPL measure expressions.
// Given a measure IR and an env mapping value-position refs to numerics,
// draw a value from that measure, threading rng state through any
// stochastic ancestors that env doesn't already carry. It is the engine's
// recursive composite / lazy-ancestor sampling primitive — the leaf base
// case delegates to the single batched leaf endpoint (`sampleLeafN`), and
// composite measures (joint / record / iid-of-composite / weighted / lawof)
// recurse here. Scoring lives in density.ts (the single density impl); this
// is sample-side only. Folded in from the former traceeval.ts so the
// sampler↔traceeval require cycle disappears and there is one sampling
// model in one module (engine-concepts §11).
//
// Public entry: walk(state, ir, env, opts) → { value, state }
//   opts.resolveMeasureRef - `(name) → measureIR` for measure self-refs.
//   opts.resolveValueRef   - `(name, state) → [value, newState]` lazy
//                            resolution of value-position self-refs (e.g.
//                            `rand(M, state)` where M's params reference
//                            stochastic ancestors); threads state and is
//                            expected to cache through env so two refs to
//                            one name share a draw.

function walk(state: any, ir: IRNode, env: any, opts: any) {
  opts = opts || {};
  const ctx = {
    resolveRef: opts.resolveMeasureRef || null,
    resolveValueRef: opts.resolveValueRef || null,
  };
  return walkInner(state, ir, env, ctx);
}

function walkInner(state: any, ir: IRNode, env: any, ctx: any): any {
  // Self-ref to another measure binding — dereference via the supplied
  // resolver so the binding map isn't baked into the walker.
  if (ir && ir.kind === 'ref' && ir.ns === 'self') {
    if (!ctx.resolveRef) {
      // This is where a BARE un-destructured composite `rand` surfaces: a
      // `r = rand(iid(<composite>, n), state)` reaches the worker's bare
      // evaluate path (no resolver), and walking its inner measure ref hits
      // here. The supported surface is to DESTRUCTURE — the draw half then
      // materialises (matRandSample) and the state half threads via
      // rand_succ; the bare 2-tuple (display-array draw + rngstate
      // successor) has no value representation yet (deferred). Fail loud
      // with that guidance rather than a wrong value.
      throw new Error(
        `sampler.walk: encountered measure ref '${ir.name}' but no ` +
        `resolveMeasureRef was supplied. If this is a bare ` +
        `\`rand(<measure>, state)\`, destructure it — \`draw, succ = rand(...)\` ` +
        `— so the draw materialises and the state half threads via rand_succ ` +
        `(a bare un-destructured composite rand is not yet supported). ` +
        `Otherwise inline the measure or pass opts.resolveMeasureRef.`
      );
    }
    const inner = ctx.resolveRef(ir.name);
    if (!inner) {
      throw new Error(`sampler.walk: resolveMeasureRef returned no IR for '${ir.name}'`);
    }
    // Repeated references to one draw within a law denote one value.
    // Measure references still sample afresh at each product coordinate.
    if (inner.kind === 'call' && inner.op === 'draw' && ctx.draws) {
      if (ctx.draws.has(ir.name)) return { value: ctx.draws.get(ir.name), state };
      const result = walkInner(state, inner, env, ctx);
      ctx.draws.set(ir.name, result.value);
      return result;
    }
    return walkInner(state, inner, env, ctx);
  }

  if (!ir || ir.kind !== 'call') {
    if (ctx.lawValue) return walkLawValue(state, ir, env, ctx);
    throw new Error(
      `sampler.walk: expected a measure call IR (or self-ref), got ` +
      `kind=${ir && ir.kind}`
    );
  }
  const op = ir.op;

  // Leaf distribution — base case.
  if (isKnownDistribution(op)) {
    return walkLeaf(state, ir, env, ctx);
  }

  // Dispatch through MEASURE_OP_WALKERS (composite escape-hatch). Adding a
  // new measure-algebra walker is one entry there plus the handler.
  const handler: any = op != null ? (MEASURE_OP_WALKERS as any)[op] : null;
  if (handler) return handler(state, ir, env, ctx);
  if (ctx.lawValue) return walkLawValue(state, ir, env, ctx);
  // A forward-composite value-op in measure position (broadcast / aggregate
  // / scan / reduce / filter, typically under a `lawof`) is a COMPOSITE
  // rand whose DRAW half the materialiser samples (matRandSample) and whose
  // STATE half the lift rand_succ rewrite handles — neither walks here. A
  // bare un-destructured composite rand surfaces earlier, at the
  // measure-ref guard above (its inner measure is a hoisted ref). So this
  // throw is the generic "not a sampleable measure" wall.
  throw new Error(
    `sampler.walk: op '${op}' is not a measure expression we can ` +
    `sample. Known: leaf distributions, ` +
    Object.keys(MEASURE_OP_WALKERS).join(', ') + '.'
  );
}

function walkLeaf(state: any, ir: IRNode, env: any, ctx: any) {
  // Pre-fill env with any value-position refs in the kwargs that aren't
  // already known (the leaf's params may reference stochastic ancestors
  // the caller hasn't materialised yet). fillEnvFromRefs threads state
  // through any recursive sampling the resolver does.
  state = fillEnvFromRefs(state, ir, env, ctx);
  // Single leaf endpoint: a scalar draw is sampleLeafN at dims=[] (a batch
  // of 1). Collapses the former scalar realisation (a per-draw stdlib
  // randFn.factory — ziggurat for Normal/LogNormal) onto the one batched
  // endpoint, so `rand(<leaf>, state)` and `rand(iid(<leaf>, 1), state)[0]`
  // are now bit-for-bit identical with no second leaf realisation in the
  // value-position rand / builtin_sample path (engine-concepts §11
  // stage 4). The worker's per-binding materialisation samplers (rand /
  // makeSampler / makeParametricSampler) are a separate path; folding them
  // onto sampleLeafN too is a follow-up (TODO RNG).
  return sampleLeafN(state, ir, env, []);
}

// MvNormal has no scalar leaf sampler. Spec §08 defines it as
// `locscale(iid(Normal(0, 1), n), mu, lower_cholesky(cov))`, so draw z from
// the batched Normal leaf and apply the spec's canonical `builtin_fromnormal`
// transport `mu + lower_cholesky(cov) * z`. The lift pass lowers a native
// MvNormal draw to the same decomposition.
const STD_NORMAL_IR = {
  kind: 'call', op: 'Normal',
  kwargs: { mu: { kind: 'lit', value: 0 }, sigma: { kind: 'lit', value: 1 } },
};

function walkMvNormal(state: any, ir: IRNode, env: any, ctx: any): any {
  const kw: any = ir.kwargs || {};
  const args = ir.args || [];
  const muIR = kw.mu || args[0];
  const covIR = kw.cov || args[1];
  if (!muIR || !covIR) {
    throw new Error('sampler.walk: MvNormal requires mu and cov (spec §08)');
  }
  state = fillEnvFromRefs(state, ir, env, ctx);
  const mu = evaluateExpr(muIR, env);
  const cov = evaluateExpr(covIR, env);
  paramDomains.checkParams('MvNormal', [], { mu, cov });
  const muShape = valueLib.asValue(mu).shape;
  if (muShape.length !== 1) {
    throw new Error('sampler.walk: MvNormal mu must be a vector (spec §08), got shape '
      + JSON.stringify(muShape));
  }
  const z = sampleLeafN(state, STD_NORMAL_IR, env, [muShape[0]]);
  const densityPrims = require('./density-prims.ts');
  return { value: densityPrims.builtinFromnormal('MvNormal', { mu, cov }, z.value), state: z.state };
}

// The remaining §08 multivariate kernels have no scalar leaf sampler either.
// Each walker draws scalar leaves through sampleLeafN, so the RNG state
// threads exactly as for a leaf, and maps them with multivariate-draws.ts.
function _kernelParam(ir: any, label: string, name: string, pos: number, env: any): any {
  const argIR = (ir.kwargs && ir.kwargs[name]) || (ir.args && ir.args[pos]);
  if (!argIR) throw new Error(`sampler.walk: ${label} requires '${name}' (spec §08)`);
  return evaluateExpr(argIR, env);
}

function _litCall(op: string, kw: Record<string, number>): any {
  const kwargs: Record<string, any> = {};
  for (const k in kw) kwargs[k] = { kind: 'lit', value: kw[k] };
  return { kind: 'call', op, kwargs };
}

function _vectorParam(v: any, label: string, name: string): Float64Array {
  const val = valueLib.asValue(v);
  if (val.shape.length !== 1 || val.shape[0] === 0) {
    throw new Error(`sampler.walk: ${label} '${name}' must be a non-empty vector (spec §08), got shape `
      + JSON.stringify(val.shape));
  }
  return Float64Array.from(valueLib.densify(val).data);
}

function _countParam(v: any, label: string, name: string, min: number): number {
  if (typeof v !== 'number' || !Number.isInteger(v) || v < min) {
    throw new Error(`sampler.walk: ${label} '${name}' must be an integer >= ${min} (spec §08), got ${v}`);
  }
  return v;
}

function walkDirichlet(state: any, ir: IRNode, env: any, ctx: any): any {
  state = fillEnvFromRefs(state, ir, env, ctx);
  const alpha = _vectorParam(_kernelParam(ir, 'Dirichlet', 'alpha', 0, env), 'Dirichlet', 'alpha');
  const K = alpha.length;
  const x = new Float64Array(K);
  let sum = 0;
  // §08 Dirichlet: normalized independent Gamma(alpha_k, 1) draws.
  for (let k = 0; k < K; k++) {
    if (!(alpha[k] > 0) || !Number.isFinite(alpha[k])) {
      throw new Error(`sampler.walk: Dirichlet alpha[${k + 1}] = ${alpha[k]} must be positive and finite`);
    }
    const g = sampleLeafN(state, _litCall('Gamma', { shape: alpha[k], rate: 1 }), env, []);
    x[k] = g.value;
    sum += g.value;
    state = g.state;
  }
  if (!(sum > 0)) throw new Error('sampler.walk: Dirichlet gamma draws all underflowed to zero');
  for (let k = 0; k < K; k++) x[k] /= sum;
  return { value: { shape: [K], data: x }, state };
}

function walkRegression(state: any, ir: any, env: any, ctx: any): any {
  state = fillEnvFromRefs(state, ir, env, ctx);
  const regression = require('./regression.ts');
  const paramsIR = regression.bind(ir.op, ir.args, ir.kwargs);
  const params: Record<string, any> = {};
  for (const key of regression.PARAMS[ir.op]) params[key] = evaluateExpr(paramsIR[key], env);
  const kernel = regression.prepare(ir.op, params);
  const prng = makePhiloxPrngAdapter(state);
  const factories: Record<string, any> = {};
  const draw = (name: string, ...args: number[]) => {
    factories[name] ||= REGISTRY[name].randFn.factory({ prng });
    return factories[name](...args);
  };
  return { value: kernel.sample(draw, prng), state: prng.getState() };
}

function walkMultinomial(state: any, ir: IRNode, env: any, ctx: any): any {
  state = fillEnvFromRefs(state, ir, env, ctx);
  const n = _countParam(_kernelParam(ir, 'Multinomial', 'n', 0, env), 'Multinomial', 'n', 0);
  const p = _vectorParam(_kernelParam(ir, 'Multinomial', 'p', 1, env), 'Multinomial', 'p');
  const K = p.length;
  for (let k = 0; k < K; k++) {
    if (!(p[k] >= 0) || !Number.isFinite(p[k])) {
      throw new Error(`sampler.walk: Multinomial p[${k + 1}] = ${p[k]} must be non-negative and finite`);
    }
  }
  // Sequential conditional binomials: x_k ~ Binomial(n - Σ_{j<k} x_j,
  // p_k / Σ_{j>=k} p_j). The last category takes the remainder.
  const tail = new Float64Array(K + 1);
  for (let k = K - 1; k >= 0; k--) tail[k] = tail[k + 1] + p[k];
  if (!(tail[0] > 0)) throw new Error('sampler.walk: Multinomial p must have positive sum');
  paramDomains.checkParam('Multinomial', 'p', p);
  const x = new Float64Array(K);
  let left = n;
  for (let k = 0; k < K - 1 && left > 0; k++) {
    const q = Math.min(1, p[k] / tail[k]);
    if (q <= 0) continue;
    if (q >= 1) { x[k] = left; left = 0; break; }
    const b = sampleLeafN(state, _litCall('Binomial', { n: left, p: q }), env, []);
    x[k] = b.value;
    left -= b.value;
    state = b.state;
  }
  x[K - 1] += left;
  return { value: { shape: [K], data: x }, state };
}

function _wishartWalker(invert: boolean) {
  const label = invert ? 'InverseWishart' : 'Wishart';
  return function (state: any, ir: IRNode, env: any, ctx: any): any {
    state = fillEnvFromRefs(state, ir, env, ctx);
    const nu = _kernelParam(ir, label, 'nu', 0, env);
    const raw = _kernelParam(ir, label, 'scale', 1, env);
    const scale = Array.isArray(raw) && raw.length > 0 && Array.isArray(raw[0])
      ? require('./value-ops.ts')._nestedToValue(raw) : valueLib.asValue(raw);
    if (scale.shape.length !== 2 || scale.shape[0] !== scale.shape[1]) {
      throw new Error(`sampler.walk: ${label} scale must be a square matrix (spec §08), got shape `
        + JSON.stringify(scale.shape));
    }
    const n = scale.shape[0];
    const draws = require('./multivariate-draws.ts');
    draws.checkWishartNu(label, nu, n);
    paramDomains.checkParam(label, 'scale', scale);
    const base = invert ? ARITH_OPS.inv(scale) : scale;
    const LS = valueLib.densify(ARITH_OPS.lower_cholesky(base)).data;
    const chi2 = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const c = sampleLeafN(state, _litCall('Gamma', { shape: (nu - i) / 2, rate: 0.5 }), env, []);
      chi2[i] = c.value;
      state = c.state;
    }
    let normals: ArrayLike<number> = [];
    if (n > 1) {
      const z = sampleLeafN(state, STD_NORMAL_IR, env, [n * (n - 1) / 2]);
      normals = z.value;
      state = z.state;
    }
    const data = new Float64Array(n * n);
    draws.bartlettAtom(LS, n, chi2, normals, invert, data, 0);
    return { value: { shape: [n, n], data }, state };
  };
}

function _lkjWalker(cholesky: boolean) {
  const label = cholesky ? 'LKJCholesky' : 'LKJ';
  return function (state: any, ir: IRNode, env: any, ctx: any): any {
    state = fillEnvFromRefs(state, ir, env, ctx);
    const n = _countParam(_kernelParam(ir, label, 'n', 0, env), label, 'n', 1);
    const eta = _kernelParam(ir, label, 'eta', 1, env);
    if (typeof eta !== 'number' || !(eta > 0) || !Number.isFinite(eta)) {
      throw new Error(`sampler.walk: ${label} eta = ${eta} must be positive and finite (spec §08)`);
    }
    const draws = require('./multivariate-draws.ts');
    const betas = new Float64Array(Math.max(0, n - 1));
    for (let i = 1; i < n; i++) {
      const b = sampleLeafN(state, _litCall('Beta', draws.onionBetaParams(n, eta, i)), env, []);
      betas[i - 1] = b.value;
      state = b.state;
    }
    let normals: ArrayLike<number> = [];
    if (n > 1) {
      const z = sampleLeafN(state, STD_NORMAL_IR, env, [n * (n - 1) / 2]);
      normals = z.value;
      state = z.state;
    }
    const L = new Float64Array(n * n);
    draws.onionCholeskyAtom(n, betas, normals, L, 0);
    if (cholesky) return { value: { shape: [n, n], data: L }, state };
    const C = new Float64Array(n * n);
    draws.rowGramAtom(L, 0, n, C, 0);
    return { value: { shape: [n, n], data: C }, state };
  };
}

const _INTENSITY_MEASURE_OPS = new Set([
  'weighted', 'logweighted', 'superpose', 'select', 'normalize', 'truncate',
]);

function _inlineMeasureRefs(ir: any, ctx: any, seen: Set<string>): any {
  if (!ir || typeof ir !== 'object') return ir;
  if (ir.kind === 'ref' && ir.ns === 'self') {
    if (!ctx.resolveRef || seen.has(ir.name)) return ir;
    const m = ctx.resolveRef(ir.name);
    const isMeasure = m && m.kind === 'call'
      && (isKnownDistribution(m.op) || _INTENSITY_MEASURE_OPS.has(m.op));
    return isMeasure ? _inlineMeasureRefs(m, ctx, new Set([...seen, ir.name])) : ir;
  }
  if (ir.kind !== 'call' || !_INTENSITY_MEASURE_OPS.has(ir.op)) return ir;
  const out: any = { ...ir };
  if (Array.isArray(ir.args)) out.args = ir.args.map((a: any) => _inlineMeasureRefs(a, ctx, seen));
  if (Array.isArray(ir.branches)) out.branches = ir.branches.map((a: any) => _inlineMeasureRefs(a, ctx, seen));
  return out;
}

// §06: BinnedPoissonProcess(bins, intensity) has independent Poisson bin
// counts whose means are the intensity masses of the bins.
function walkBinnedPoissonProcess(state: any, ir: any, env: any, ctx: any): any {
  const kw = ir.kwargs || {};
  const args = ir.args || [];
  // resolveBinnedRates reads the intensity as measure IR, so inline its
  // measure refs. Its value refs (weights, edges) resolve through env.
  let expanded = ir;
  if (kw.intensity) {
    expanded = { ...ir, kwargs: { ...kw, intensity: _inlineMeasureRefs(kw.intensity, ctx, new Set()) } };
  } else if (args.length >= 2) {
    expanded = { ...ir, args: [args[0], _inlineMeasureRefs(args[1], ctx, new Set()), ...args.slice(2)] };
  }
  state = fillEnvFromRefs(state, expanded, env, ctx);
  const rates = require('./binned-poisson.ts').resolveBinnedRates(expanded, env);
  const data = new Float64Array(rates.data.length);
  for (let k = 0; k < data.length; k++) {
    if (rates.data[k] === 0) continue;
    const c = sampleLeafN(state, _litCall('Poisson', { rate: rates.data[k] }), env, []);
    data[k] = c.value;
    state = c.state;
  }
  return { value: { shape: rates.shape.slice(), data }, state };
}

function walkJoint(state: any, ir: IRNode, env: any, ctx: any) {
  // kwarg-joint / record → record keyed by field name; positional joint →
  // array of per-component samples. Sequential per-component recursion
  // threading state.
  if (Array.isArray(ir.fields)) {
    const out: Record<string, any> = {};
    let st = state;
    for (let i = 0; i < ir.fields.length; i++) {
      const f = ir.fields[i];
      const r = walkInner(st, f.value, env, ctx);
      out[f.name] = r.value;
      st = r.state;
    }
    return { value: out, state: st };
  }
  if (Array.isArray(ir.args)) {
    const components = ir.args;
    const out = new Array(components.length);
    let st = state;
    for (let i = 0; i < components.length; i++) {
      const r = walkInner(st, components[i], env, ctx);
      out[i] = r.value;
      st = r.state;
    }
    return { value: out, state: st };
  }
  throw new Error('sampler.walk: joint with neither fields nor args');
}

function walkIid(state: any, ir: IRNode, env: any, ctx: any) {
  // iid(M, size): `size` is a positive integer or a vector of positive
  // integers (multi-axis shape). Draw prod(size) iid samples of M sharing
  // params (that's what makes it iid vs a vectorised per-index call).
  const args = ir.args || [];
  if (args.length !== 2) {
    throw new Error(`sampler.walk: iid expected 2 args (measure, size), got ${args.length}`);
  }
  const M = args[0];
  // size may reference fixed-phase value bindings — pre-fill before eval.
  state = fillEnvFromRefs(state, args[1], env, ctx);
  const sizeVal: any = evaluateExpr(args[1], env);
  const dims = _sizeAsDims(sizeVal);

  // Leaf-distribution inner: batch all prod(dims) draws in ONE
  // makeBulkSampler call (the single batched leaf endpoint, sampleLeafN)
  // instead of looping the per-draw walker. iid semantics: the leaf's
  // params are resolved ONCE here and shared across every draw. Both
  // builtin_sample and rand(iid(<leaf>, dims), state) route through here,
  // so they stay bit-for-bit equal (engine-concepts §11). Composite inner
  // measures keep the per-draw recursion below. The lift pass hoists an
  // inline inner measure to an anon, so M can arrive as `(ref self <anon>)`
  // — resolve a measure-ref to its IR first so both shapes reach the leaf
  // check.
  let leafM = M;
  if (leafM && leafM.kind === 'ref' && leafM.ns === 'self' && ctx.resolveRef) {
    const resolved = ctx.resolveRef(leafM.name);
    if (resolved) leafM = resolved;
  }
  if (leafM && leafM.kind === 'call' && leafM.op && isKnownDistribution(leafM.op)) {
    state = fillEnvFromRefs(state, leafM, env, ctx);   // resolve leaf params once
    return sampleLeafN(state, leafM, env, dims);
  }

  const total = dims.reduce((p: number, n: number) => p * n, 1);
  // Sequential composite draws: total `total` samples threading state.
  const flat = new Array(total);
  let st = state;
  let allNumeric = true;
  for (let j = 0; j < total; j++) {
    const r = walkInner(st, M, env, ctx);
    flat[j] = r.value;
    const t = typeof r.value;
    if (t !== 'number' && t !== 'boolean') allNumeric = false;
    st = r.state;
  }
  // §06/§03: an iid of a record-valued measure is a table, one row per draw.
  if (dims.length <= 1 && !allNumeric) {
    const table = _broadcastShape.tryCollectTableRows(flat, [total]);
    if (table) return { value: table, state: st };
  }
  if (dims.length <= 1) return { value: flat, state: st };
  // Multi-axis scalar atoms → shape-explicit rank-≥2 Value (spec §03:
  // vectors of vectors are not matrices; downstream value-ops need the tag).
  if (allNumeric) {
    const data = new Float64Array(total);
    for (let j = 0; j < total; j++) data[j] = +flat[j];
    return { value: { shape: dims.slice(), data }, state: st };
  }
  // Heterogeneous / structured atoms: keep the nested-array v0.1 form.
  return { value: _reshapeNested(flat, dims), state: st };
}

// Reshape a flat array of length prod(dims) into a nested JS array of
// shape `dims` (row-major), used by walkIid for heterogeneous atoms.
function _reshapeNested(flat: any[], dims: number[]): any {
  if (dims.length === 0) return flat[0];
  if (dims.length === 1) return flat;
  const n = dims[0];
  const innerDims = dims.slice(1);
  const innerSize = innerDims.reduce((p, n) => p * n, 1);
  const out: any[] = new Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = _reshapeNested(flat.slice(i * innerSize, (i + 1) * innerSize), innerDims);
  }
  return out;
}

// weighted / logweighted: `rand` refuses these outright (spec §07 sec:random:
// "`rand` does not support measures for which this is an intractable
// problem, especially measures involving non-constant weighting (via
// `weighted(f, base)`, `logweighted(g, base)`, or `bayesupdate(L, prior)`)");
// spec §13 lists the same refusal among determinization's refused
// constructs ("a sampled output over a measure that `rand` does not
// support: one with non-constant weighting"). A weighted measure is not a
// probability measure unless renormalized, so sampling its base and
// dropping the weight is a silent wrong answer, not a legal shortcut.
function walkWeightedRefuse(state: any, ir: IRNode, env: any, ctx: any): any {
  const args = ir.args || [];
  if (args.length !== 2) {
    throw new Error(`sampler.walk: weighted/logweighted expected 2 args, got ${args.length}`);
  }
  throw new Error(
    `sampler.walk: '${ir.op}' cannot be sampled directly (spec §07 sec:random) — ` +
    `a weighted measure is not a probability measure unless renormalized. ` +
    `Wrap it in normalize(...) first, or sample its base measure explicitly ` +
    `if discarding the weight is intended.`
  );
}

// Each law samples its own graph. References within that graph share draws.
function walkUnwrap(state: any, ir: IRNode, env: any, ctx: any): any {
  const args = ir.args || [];
  if (args.length !== 1) {
    throw new Error(`sampler.walk: ${ir.op} expected 1 arg, got ${args.length}`);
  }
  if (ir.op !== 'lawof') return walkInner(state, args[0], env, ctx);
  // A new law owns its random values. Keep evaluator hooks, but no sampled
  // ancestors from another law or an earlier IID copy.
  const local = Object.fromEntries(Object.entries(env || {}).filter(([key]) => key.startsWith('__')));
  return walkInner(state, args[0], local, { ...ctx, lawValue: true, draws: new Map() });
}

function walkLawValue(state: any, ir: IRNode, env: any, ctx: any): any {
  state = fillEnvFromRefs(state, ir, env, ctx);
  return { value: evaluateExpr(ir, env), state };
}

function walkRecord(state: any, ir: IRNode, env: any, ctx: any): any {
  const value: Record<string, any> = {};
  for (const field of ir.fields || []) {
    const result = walkLawValue(state, field.value, env, ctx);
    value[field.name] = result.value;
    state = result.state;
  }
  return { value, state };
}

// Structural, conservative check: true only when `ir` is PROVABLY already a
// probability measure without consulting any weight function, so
// normalize(ir) is a no-op (Z = 1). Mirrors a deliberately narrow subset of
// typeinfer.ts's massOfExpr MASS_NORMALIZED rules (leaf distributions,
// normalize's own output, iid of a normalized base) — the walker has no
// type/mass annotations to consult, so it re-derives just enough of that
// judgement here. Under-approximates on purpose: returning false on a case
// that IS actually normalized only costs coverage (falls to
// walkNormalizeRefuse below), whereas a false positive would silently
// sample the wrong distribution — the catastrophic failure mode this wave
// exists to avoid (PR #150 precedent).
function _isProvablyNormalized(ir: any, ctx: any): boolean {
  if (ir && ir.kind === 'ref' && ir.ns === 'self' && ctx && ctx.resolveRef) {
    const resolved = ctx.resolveRef(ir.name);
    if (resolved) return _isProvablyNormalized(resolved, ctx);
  }
  if (!ir || ir.kind !== 'call') return false;
  // Every leaf distribution constructor is normalized (spec §08).
  if (isKnownDistribution(ir.op) || require('./regression.ts').NAMES.has(ir.op)) return true;
  // normalize(...)'s own result is always normalized once it type-checked
  // (spec §06: Z = totalmass(M), the result is M/Z) — so a nested
  // normalize is trivially already normalized.
  if (ir.op === 'normalize') return true;
  // iid(M, n) is a homomorphism on the mass class: iid of a normalized
  // base is itself normalized (product of probability measures).
  if (ir.op === 'iid' && Array.isArray(ir.args) && ir.args.length === 2) {
    return _isProvablyNormalized(ir.args[0], ctx);
  }
  return false;
}

// Apart from sorted IID draws, `rand` needs M to be a probability
// measure — normalize is then the identity (spec §06: "given a measure M
// with finite total mass Z = totalmass(M) > 0, returns the probability
// measure M / Z"; Z = 1 here, nothing rescales, so sampling M directly IS
// sampling normalize(M)). Any other base (weighted(w, M), superpose(...),
// bayesupdate(...), an unrecognised composite, …) has a KNOWN closed-form
// total mass (the density path can score it via logdensityof/totalmass),
// but sampling M/Z in general requires reweighting (importance or
// rejection sampling) this sampler does not implement — refuse with an
// honest diagnostic naming that specific gap, not the generic "not a
// measure we can sample" wall `normalize` used to hit before it had any
// entry in MEASURE_OP_WALKERS.
function walkNormalizeRefuse(state: any, ir: IRNode, env: any, ctx: any): any {
  const args = ir.args || [];
  if (args.length !== 1) {
    throw new Error(`sampler.walk: normalize expected 1 arg, got ${args.length}`);
  }
  const base = require('./density.ts').inlineMeasureRefs(args[0], { resolveMeasureRef: ctx.resolveRef });
  const ordered = require('./tilt.ts').orderedTruncation(base, (x: any) => evaluateExpr(x, env));
  if (ordered) return walkTilt(state, ordered, env, ctx);
  if (_isProvablyNormalized(args[0], ctx)) {
    return walkInner(state, args[0], env, ctx);
  }
  throw new Error(
    `sampler.walk: 'normalize' cannot be sampled here (spec §06 normalize, ` +
    `§07 sec:random) — the total mass is known in closed form, but sampling ` +
    `the normalized measure in general requires reweighting (importance or ` +
    `rejection sampling) that this sampler does not implement. Known ` +
    `normalization is not the same as samplable. If the wrapped measure is ` +
    `itself already normalized, sample it directly instead of wrapping it ` +
    `in normalize(...).`
  );
}

/** §06 exact tilt laws, sharing the iid leaf endpoint and RNG successor. */
function walkTilt(state: any, ir: any, env: any, ctx: any): any {
  const tilt = require('./tilt.ts');
  const spec = ir.tiltLaw || tilt.exactLaw(ir, (x: any) => evaluateExpr(x, env));
  if (!spec) throw new Error('sampler.walk: tilt has no exact sampler for these operands');
  if (spec.kind === 'orderedIid') {
    const draw = walkInner(state, spec.source, env, ctx);
    const data = Float64Array.from(draw.value.data || draw.value);
    tilt.transform(data, spec.set);
    return { value: data, state: draw.state };
  }
  state = fillEnvFromRefs(state, { args: [spec.mu, spec.sigma] }, env, ctx);
  if (spec.kind === 'zeroSumNormals') {
    const law = tilt.conditionalNormal(evaluateExpr(spec.mu, env), evaluateExpr(spec.sigma, env), spec.n);
    const normal = { kind: 'call', op: 'Normal', args: [
      { kind: 'lit', value: 0 }, { kind: 'lit', value: 1 },
    ] };
    const draw = sampleLeafN(state, normal, env, [spec.n]);
    const data = Float64Array.from(draw.value.data || draw.value);
    tilt.transformConditional(data, law);
    return { value: data, state: draw.state };
  }
  tilt.checkParameters(+evaluateExpr(spec.mu, env), +evaluateExpr(spec.sigma, env));
  const normal = { kind: 'call', op: 'Normal', kwargs: {
    mu: spec.set === 'zerosum' ? { kind: 'lit', value: 0 } : spec.mu,
    sigma: spec.sigma,
  } };
  const draw = sampleLeafN(state, normal, env, [spec.n]);
  const data = Float64Array.from(draw.value.data || draw.value);
  tilt.transform(data, spec.set);
  return { value: data, state: draw.state };
}

// §06 pushfwd(f, M): draw x ~ M, return f(x). A lifted MvNormal or matrix
// locscale arrives here as pushfwd(<registry bijection>, iid(Normal(0, 1), n)).
function walkPushfwd(state: any, ir: IRNode, env: any, ctx: any): any {
  const args = ir.args || [];
  if (args.length !== 2) {
    throw new Error(`sampler.walk: pushfwd expected 2 args (f, measure), got ${args.length}`);
  }
  const [fIR, mIR] = args;
  const base = walkInner(state, mIR, env, ctx);
  state = base.state;
  if (fIR && fIR.kind === 'ref' && fIR.ns === 'self') {
    const bij = typeof env?.__resolveBijection === 'function' ? env.__resolveBijection(fIR.name) : null;
    if (bij && bij.registryName) {
      state = fillEnvFromRefs(state, { args: Object.values(bij.paramIRs || {}) }, env, ctx);
      return { value: _registryForward(bij, fIR.name, base.value, env), state };
    }
    if (bij) {
      return { value: _applyUnary({ kind: 'ref', ns: 'self', name: bij.fName }, base.value, env), state };
    }
    const target = ctx.resolveRef ? ctx.resolveRef(fIR.name) : null;
    if (target && target.kind === 'call' && target.op === 'bijection') {
      throw new Error(`sampler.walk: pushfwd through bijection '${fIR.name}' needs its `
        + 'bijection metadata, which this evaluation context does not supply');
    }
  }
  return { value: _applyUnary(fIR, base.value, env), state };
}

function _registryForward(bij: any, name: string, x: any, env: any): any {
  if (!bij.paramIRs) {
    throw new Error(`sampler.walk: bijection '${name}' has registryName='${bij.registryName}' `
      + 'but no paramIRs');
  }
  const entry = require('./bijection-registry.ts').getBijection(bij.registryName);
  if (!entry || !entry.atomBatchedForward) {
    throw new Error(`sampler.walk: bijection registry entry '${bij.registryName}' has no forward map`);
  }
  const params: any = {};
  for (const k in bij.paramIRs) {
    const v = evaluateExpr(bij.paramIRs[k], env);
    params[k] = (Array.isArray(v) && v.length > 0 && Array.isArray(v[0]))
      ? require('./value-ops.ts')._nestedToValue(v)
      : (typeof v === 'number' ? v : valueLib.asValue(v));
  }
  const scalar = typeof x === 'number';
  const z = scalar ? { shape: [1], data: Float64Array.of(x) } : valueLib.densify(valueLib.asValue(x));
  const batched = { shape: [1, ...(scalar ? [1] : z.shape)], data: z.data };
  const y = valueLib.densify(entry.atomBatchedForward(batched, params, 1));
  if (scalar) return y.data[0];
  return { shape: y.shape.slice(1), data: Float64Array.from(y.data) };
}

// Apply a unary FlatPPL function (inline functionof, function binding, or
// builtin function name) to one value.
function _applyUnary(fIR: any, x: any, env: any): any {
  const fn = _resolveFn(fIR, env);
  if (!fn || !fn.body) {
    throw new Error('sampler.walk: pushfwd cannot resolve its function argument '
      + JSON.stringify(fIR && (fIR.name || fIR.op)));
  }
  const params: string[] = fn.params || [];
  if (params.length !== 1) {
    throw new Error(`sampler.walk: pushfwd function must take one input, got ${params.length}`);
  }
  return evaluateExpr(fn.body, copyEnv(env, { [params[0]]: x }));
}

const MEASURE_OP_WALKERS = {
  ...Object.fromEntries([...require('./regression.ts').NAMES].map((name: string) => [name, walkRegression])),
  joint:       walkJoint,
  record:      walkRecord,
  iid:         walkIid,
  weighted:    walkWeightedRefuse,
  logweighted: walkWeightedRefuse,
  normalize:   walkNormalizeRefuse,
  tilt:        walkTilt,
  pushfwd:     walkPushfwd,
  lawof:       walkUnwrap,
  draw:        walkUnwrap,
  MvNormal:    walkMvNormal,
  Dirichlet:   walkDirichlet,
  Multinomial: walkMultinomial,
  Wishart:     _wishartWalker(false),
  InverseWishart: _wishartWalker(true),
  LKJ:         _lkjWalker(false),
  LKJCholesky: _lkjWalker(true),
  BinnedPoissonProcess: walkBinnedPoissonProcess,
};

// Walk a value-position IR collecting every `(ref self <name>)` env doesn't
// know; resolve each via ctx.resolveValueRef (threading state), mutating
// env so a subsequent evaluateExpr sees a populated environment. Value
// position only — measure-position children are handled by the walker's
// own recursion / ctx.resolveRef. Returns the (possibly advanced) state.
function fillEnvFromRefs(state: any, ir: any, env: any, ctx: any) {
  if (!ctx || !ctx.resolveValueRef) return state;
  const refs = new Set<string>();
  collectValueRefs(ir, refs);
  for (const name of refs) {
    if (env && env[name] !== undefined) continue;
    const r = ctx.resolveValueRef(name, state, env);
    if (!r) continue;
    env[name] = r[0];
    state = r[1];
  }
  return state;
}

function collectValueRefs(ir: any, out: Set<string>) {
  if (ir == null || typeof ir !== 'object') return;
  if (ir.kind === 'ref' && ir.ns === 'self') { out.add(ir.name); return; }
  if (Array.isArray(ir.args)) for (const a of ir.args) collectValueRefs(a, out);
  if (ir.kwargs) for (const k in ir.kwargs) collectValueRefs(ir.kwargs[k], out);
  // Don't descend into `fields` / `body` — measure / scope boundaries
  // handled by the surrounding walker's recursion.
}


module.exports = {
  // Primary API
  copyEnv,
  callbackFrame,
  rand,
  inVectorSet,
  walk,
  makeSampler,
  makeParametricSampler,
  makeBulkSampler,
  sampleLeafN,
  density,
  makeAnalytical,
  evaluateExpr,
  evaluateExprN,
  evaluateFieldsN: _evalBatched.evaluateFieldsN,
  isBatch,
  compileProfileBody: _profileCompile.compileProfileBody,

  // Used by the in-module measure walker + the fixed-values value-ref
  // resolver — both dispatch on the distribution registry and resolve
  // param expressions against an env.
  lookupDistribution,
  resolveParams,
  makePhiloxPrngAdapter,
  makeBulkUniformPrngAdapter,
  isRecordOperand,
  refuseRecordOperand,

  // Introspection
  isKnownDistribution,
  listDistributions,
  hasRandNFn,

  // Internal — exported for tests + the sampler-eval-batched cycle
  // (`resolveConst` is read lazily by _evalN's `const` case) +
  // the broadcast OpDecl which delegates per-element iteration to
  // the engine's `_broadcastApply`.
  _internal: {
    REGISTRY,
    ARITH_OPS,
    ARITH_OPS_N,
    _softmaxInto,
    makePhiloxPrngAdapter,
    resolveParams,
    lookupDistribution,
    resolveConst,
    _broadcastApply,
    registryForward: _registryForward,
  },
};
