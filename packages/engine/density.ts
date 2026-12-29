'use strict';

// =====================================================================
// density.js — batched log-density evaluation with consume/rest
// =====================================================================
//
// The single density implementation for the engine. Every production
// density caller (matLogdensityof, matBayesupdate, profileN-logdensity,
// worker.logDensityN) goes through here. Both batched (N atoms in one
// call) and single-point (N=1) evaluation share the same code path —
// batching is the natural primitive, single-point is the trivial case.
//
// Naming follows the engine-wide convention:
//   - `…N(…count…)`   — batched primitive over `count` atoms
//   - `…Consume…`     — returns a `rest` (the unconsumed value
//                       leftover) alongside the result, for callers
//                       that compose with other consumers
//
// Layered API:
//
//   logDensityConsumeN(ir, value, refArrays, count, opts)
//     → { logps: Float64Array(count), rest }
//     The foundation. Walks the IR structure once (atom-independent
//     consume/rest splitting), evaluates per-leaf logpdf N times
//     (the only per-atom work), threads consumed values into `baseEnv`
//     for downstream sub-walks (env-threading).
//
//   logDensityN(ir, value, refArrays, count, opts) → Float64Array
//     Strict batched wrapper — asserts the value was fully consumed
//     (rest === null). Same shape as the worker's logDensityN message.
//
//   logDensityConsume(ir, value, env, opts) → { logp, rest }
//     Single-point convenience: count=1 wrapper around the foundation.
//
//   logDensity(ir, value, env, opts) → number
//     Single-point strict: count=1 wrapper around logDensityN.
//
// Per-atom variation comes from `refArrays` ({ [name]: Float64Array(N) }):
// the value-position refs that change per atom (typically a prior's
// per-atom θ samples). `baseEnv` is the atom-independent portion
// (session env from fixed-phase bindings, plus values written by
// env-threading from consumed observation fields — these are shared
// across atoms since `value` itself is shared).
//
// Value-shape conventions (what `value` may be at each consumer):
//   - number              — single scalar; fully consumed by a leaf
//   - Float64Array/TypedArray — flat numeric vector; prefix-slice
//   - Array (plain JS)    — same as typed array; `.slice` for rest
//   - Object (plain)      — record by field name; shallow copy minus
//                           consumed key
//
// Refs:
//   - Value-position refs (e.g. `Normal(mu = ref a)`) resolve through
//     baseEnv ∪ refArrays. Per-atom resolution happens at each leaf.
//   - Measure-position refs (e.g. `joint(M1ref, M2ref)`) resolve via
//     opts.resolveMeasureRef(name) → ir | null. Production callers
//     (matBayesupdate / matLogdensityof / matBroadcastLogdensity /
//     materialiser.ts in general) PRE-EXPAND via `orchestrator.expand
//     Measure(input, { derivations, bindings })` (engine-concepts
//     §17.1 unification) before invoking the density walker — refs
//     in measure position then never reach walkAcc. The opt is the
//     escape hatch for callers that feed un-expanded IR directly
//     (test/density.test.ts:317 covers it; tests are today's only
//     resolveMeasureRef consumers).

import type { IRNode } from './engine-types';
import type { PredictorRows } from './fixed-predictor-rows.ts';

const samplerLib = require('./sampler.ts');
const valueLib   = require('./value.ts');
const { _isComplex } = require('./sampler-complex.ts');
const densityPrims = require('./density-prims.ts');
const refs = require('./measure-reference.ts');
const stdlibBetaln = require('@stdlib/math-base-special-betaln');
const stdlibBinomcoefln = require('@stdlib/math-base-special-binomcoefln');
const stdlibLn = require('@stdlib/math-base-special-ln');
const stdlibLog1p = require('@stdlib/math-base-special-log1p');
const forwardCdf = require('./forward-cdf.ts');
const bcAxes = require('./kernel-broadcast-axes.ts');
const shared  = require('./materialiser-shared.ts');
const fixedLikelihood = require('./fixed-likelihood.ts');
const predictorRows = require('./fixed-predictor-rows.ts');
const regression = require('./regression.ts');
const { DISTRIBUTION_PARAM_RANKS } = require('./distribution-param-ranks.ts');
const { getOptimization } = require('./perf-config.ts');
const FIXED_OBSERVATIONS = Symbol('fixed observations');

// =====================================================================
// Shape helpers — atom-independent consume/rest splitting
// =====================================================================

/** True iff `rest` is null/undefined or an empty container. */
function isEmptyRest(rest: any) {
  if (rest == null) return true;
  if (typeof rest === 'number') return false;
  if (valueLib.isValue(rest)) return rest.shape.some((n: number) => n === 0);
  if (rest && rest.BYTES_PER_ELEMENT && typeof rest.length === 'number') {
    return rest.length === 0;
  }
  if (Array.isArray(rest)) return rest.length === 0;
  if (typeof rest === 'object') {
    for (const _k in rest) return false;
    return true;
  }
  return false;
}

/**
 * Consume one scalar entry from the head of `value`. Returns
 * { head: number, rest }. Handles:
 *   - bare number → fully consumed; rest = null
 *   - typed array / plain array of length ≥ 1 → element [0] as head,
 *     remaining as rest (a Float64Array subarray view or array slice)
 */
function consumeScalar(value: any) {
  if (value == null) {
    throw new Error('density: scalar leaf has no entry to consume (value exhausted)');
  }
  if (typeof value === 'number') return { head: value, rest: null };
  // A boolean observation for a scalar discrete leaf (e.g. a non-broadcast
  // `z ~ Bernoulli(t)` scored against `true`/`false`) — coerce to 0/1, the
  // same numeric form the array/typed-array branches below already produce
  // for boolean vectors. Without this a single-coin Bernoulli likelihood
  // threw "cannot consume scalar from value of type boolean".
  if (typeof value === 'boolean') return { head: value ? 1 : 0, rest: null };
  // Shape-explicit Value: a rank-1 Value behaves like a
  // typed array; rank-0 yields head and a null rest. Higher-rank
  // Values (matrix observations) can't be consumed by a scalar leaf.
  if (valueLib.isValue(value)) {
    if (value.shape.length === 0) {
      return { head: value.data[0], rest: null };
    }
    if (value.shape.length === 1) {
      const k = value.shape[0];
      if (k === 0) {
        throw new Error('density: scalar leaf has no entry to consume (vector exhausted)');
      }
      return {
        head: value.data[0],
        rest: k === 1 ? null
          : { shape: [k - 1], data: value.data.subarray(1) },
      };
    }
    throw new Error('density: cannot consume scalar from Value of rank '
      + value.shape.length + ' (shape=' + JSON.stringify(value.shape) + ')');
  }
  if (value && value.BYTES_PER_ELEMENT && typeof value.length === 'number') {
    if (value.length === 0) {
      throw new Error('density: scalar leaf has no entry to consume (vector exhausted)');
    }
    return { head: value[0], rest: value.length === 1 ? null : value.subarray(1) };
  }
  if (Array.isArray(value)) {
    if (value.length === 0) {
      throw new Error('density: scalar leaf has no entry to consume (array exhausted)');
    }
    return { head: +value[0], rest: value.length === 1 ? null : value.slice(1) };
  }
  throw new Error('density: cannot consume scalar from value of type '
    + (typeof value));
}

/**
 * Pull the leading n-vector off a value, used by multivariate leaves
 * (MvNormal today; Dirichlet/Wishart/LKJ etc. via their direct mat* paths). Returns:
 *
 *   { head: Float64Array(n) or Value shape=[n], rest }
 *
 * `value` may be:
 *   - Value shape=[n] (k===n)        → head=value.data, rest=null
 *   - Value shape=[k] (k>n)          → head=subarray, rest=Value [k-n]
 *   - Float64Array length n          → head=value, rest=null
 *   - Float64Array length k > n      → head=subarray, rest=subarray
 *   - JS array length n              → head=Float64Array.from, rest=null
 *
 * Records / shape>1 Values are not consumable as a vector — the caller
 * should structurally walk those first.
 */
function consumeVector(value: any, n: any) {
  if (value == null) {
    throw new Error('density: vector leaf has no entry to consume (value exhausted)');
  }
  if (typeof value === 'number') {
    if (n !== 1) {
      throw new Error('density: cannot consume vector of length ' + n + ' from scalar');
    }
    const head = new Float64Array(1);
    head[0] = value;
    return { head, rest: null };
  }
  if (valueLib.isValue(value)) {
    if (value.shape.length !== 1) {
      throw new Error('density: consumeVector expects a rank-1 Value, got shape=' +
        JSON.stringify(value.shape));
    }
    const k = value.shape[0];
    if (k < n) {
      throw new Error('density: vector leaf wants ' + n + ' entries, only '
        + k + ' available');
    }
    return {
      head: value.data.subarray(0, n),
      rest: k === n ? null
        : { shape: [k - n], data: value.data.subarray(n) },
    };
  }
  if (value && value.BYTES_PER_ELEMENT && typeof value.length === 'number') {
    if (value.length < n) {
      throw new Error('density: vector leaf wants ' + n + ' entries, only '
        + value.length + ' available');
    }
    return {
      head: value.subarray(0, n),
      rest: value.length === n ? null : value.subarray(n),
    };
  }
  if (Array.isArray(value)) {
    if (value.length < n) {
      throw new Error('density: vector leaf wants ' + n + ' entries, only '
        + value.length + ' available');
    }
    const head = Float64Array.from(value.slice(0, n));
    return {
      head,
      rest: value.length === n ? null : value.slice(n),
    };
  }
  throw new Error('density: cannot consume vector from value of type '
    + (typeof value));
}

/**
 * Recursively peel `axes.length` nesting levels off `value`, filling
 * `cells` (Float64Array of length Ktot = ∏axes) in row-major order.
 * Returns { cells, rest } where `rest` is the unconsumed residual
 * (null when value is exactly the grid).
 *
 * Each level expects an Array or a rank-1 Value of length axes[depth].
 * The innermost elements are scalars consumed into cells[idx].
 */
function flattenNestedVariate(value: any, axes: number[]): { cells: Float64Array; rest: any } {
  const Ktot = axes.reduce((a: number, b: number) => a * b, 1);
  const cells = new Float64Array(Ktot);
  let idx = 0;

  function peel(node: any, depth: number): any {
    if (depth === axes.length) {
      // leaf: consume one scalar. A §08 Bernoulli variate is a boolean.
      if (typeof node === 'number' || typeof node === 'boolean') {
        cells[idx++] = +node;
        return null;
      }
      if (valueLib.isValue(node) && node.shape.length === 0) {
        cells[idx++] = node.data[0];
        return null;
      }
      // rank-1 Value: consume its first element as a scalar
      if (valueLib.isValue(node) && node.shape.length === 1) {
        cells[idx++] = node.data[0];
        const rest = node.shape[0] > 1
          ? { shape: [node.shape[0] - 1], data: node.data.subarray(1) }
          : null;
        return rest;
      }
      // Float64Array
      if (node && node.BYTES_PER_ELEMENT !== undefined) {
        cells[idx++] = node[0];
        return node.length > 1 ? node.subarray(1) : null;
      }
      throw new Error('density: flattenNestedVariate: unexpected leaf type at depth '
        + depth + ': ' + (typeof node));
    }
    const dim = axes[depth];
    // A flat MATRIX value arrives row-major rather than as nested JS arrays: a
    // rank-≥2 Value {shape, data} (an [L, D] matrix latent from
    // `iid(Normal.(mu,sigma), L)`, threaded by the scorer's flatToScorerPt), or a
    // flat typed array spanning ≥2 axes. Consume the product of the remaining
    // axes (one inner block) directly from its data — row-major order matches the
    // nested-Array peel order. The Value rest is returned RANK-1 so the next peel
    // reuses the rank-1 handlers below (which own the Value-rest contract); a
    // rank-1 Value / single-axis typed array is left entirely to those handlers.
    const isMatrixVal = valueLib.isValue(node) && node.shape.length >= 2;
    const isMultiAxisF64 = node && node.BYTES_PER_ELEMENT !== undefined
      && (axes.length - depth >= 2);
    if (isMatrixVal || isMultiAxisF64) {
      const flat = isMatrixVal ? node.data : node;
      let remaining = 1;
      for (let a = depth; a < axes.length; a++) remaining *= axes[a];
      if (flat.length < remaining) {
        throw new Error('density: flattenNestedVariate: wants ' + remaining
          + ' entries, only ' + flat.length + ' available');
      }
      for (let k = 0; k < remaining; k++) cells[idx++] = flat[k];
      if (flat.length <= remaining) return null;
      return isMatrixVal
        ? { shape: [flat.length - remaining], data: flat.subarray(remaining) }
        : flat.subarray(remaining);
    }
    // Expect an Array of length >= dim at this level
    if (Array.isArray(node)) {
      if (node.length < dim) {
        throw new Error('density: flattenNestedVariate: axis ' + depth
          + ' wants dim=' + dim + ' but got Array of length ' + node.length);
      }
      for (let k = 0; k < dim; k++) {
        // Only the top-level rest threads out. Static typing refuses a point
        // whose inner extent exceeds the grid, so a residual here would mean
        // data dropped silently.
        if (peel(node[k], depth + 1) != null) {
          throw new Error('density: flattenNestedVariate: axis ' + (depth + 1)
            + ' of the point is longer than the grid extent '
            + (depth + 1 < axes.length ? axes[depth + 1] : 'of a scalar cell')
            + '; every inner entry must be consumed');
        }
      }
      return node.length > dim ? node.slice(dim) : null;
    }
    // rank-1 Value: treat as flat vector at this depth? No — if value is nested
    // it comes in as JS arrays. But handle a rank-1 flat Value as a special case
    // (1-D grid): forward to existing consumeVector logic.
    if (valueLib.isValue(node) && node.shape.length === 1 && axes.length === 1) {
      const n = axes[0];
      if (node.shape[0] < n) {
        throw new Error('density: flattenNestedVariate: wants ' + n
          + ' entries, only ' + node.shape[0] + ' available');
      }
      for (let k = 0; k < n; k++) cells[idx++] = node.data[k];
      const rest = node.shape[0] > n
        ? { shape: [node.shape[0] - n], data: node.data.subarray(n) }
        : null;
      return rest;
    }
    // Float64Array flat — only valid for 1-D axes
    if (node && node.BYTES_PER_ELEMENT !== undefined && axes.length === 1) {
      const n = axes[0];
      if (node.length < n) {
        throw new Error('density: flattenNestedVariate: wants ' + n
          + ' entries, only ' + node.length + ' available');
      }
      for (let k = 0; k < n; k++) cells[idx++] = node[k];
      return node.length > n ? node.subarray(n) : null;
    }
    throw new Error('density: flattenNestedVariate: expected Array at depth '
      + depth + ', got ' + (node == null ? 'null' : (typeof node)));
  }

  const rest = peel(value, 0);
  return { cells, rest: rest === undefined ? null : rest };
}

/**
 * Pull a leading n×n matrix off `value`, used by Wishart/InverseWishart/
 * LKJ/LKJCholesky leaves. Returns { head: Value shape=[n, n], rest }.
 * Accepts:
 *   - Value shape=[n, n]               → head=value, rest=null
 *   - Value shape=[n*n]                → reshape head to [n, n], rest=null
 *   - Value shape=[k] with k > n*n     → head=Value [n, n], rest=Value [k-n*n]
 *   - nested array of length n         → flatten + wrap
 */
function consumeMatrix(value: any, n: any) {
  if (value == null) {
    throw new Error('density: matrix leaf has no entry to consume (value exhausted)');
  }
  const N2 = n * n;
  if (valueLib.isValue(value)) {
    if (value.shape.length === 2
        && value.shape[0] === n && value.shape[1] === n) {
      // Matrix kernels consume contiguous logical entries, not structured storage.
      return { head: valueLib._logicalDense(value), rest: null };
    }
    if (value.shape.length === 1) {
      const k = value.shape[0];
      if (k < N2) {
        throw new Error('density: matrix leaf wants ' + n + 'x' + n + ' = '
          + N2 + ' entries, only ' + k + ' available');
      }
      return {
        head: { shape: [n, n], data: value.data.subarray(0, N2) },
        rest: k === N2 ? null
          : { shape: [k - N2], data: value.data.subarray(N2) },
      };
    }
    throw new Error('density: consumeMatrix expects a rank-1 or rank-2 Value, got shape='
      + JSON.stringify(value.shape));
  }
  if (Array.isArray(value) && value.length === n && Array.isArray(value[0])) {
    // nested array
    const flat = new Float64Array(N2);
    for (let i = 0; i < n; i++) {
      const row = value[i];
      if (!Array.isArray(row) || row.length !== n) {
        throw new Error('density: consumeMatrix expects square ' + n + 'x' + n
          + ', got row ' + i + ' length ' + (row && row.length));
      }
      for (let j = 0; j < n; j++) flat[i * n + j] = +row[j];
    }
    return { head: { shape: [n, n], data: flat }, rest: null };
  }
  if (value && value.BYTES_PER_ELEMENT && typeof value.length === 'number') {
    if (value.length < N2) {
      throw new Error('density: matrix leaf wants ' + N2 + ' entries, only '
        + value.length + ' available');
    }
    return {
      head: { shape: [n, n], data: value.subarray(0, N2) },
      rest: value.length === N2 ? null : value.subarray(N2),
    };
  }
  throw new Error('density: cannot consume matrix from value of type '
    + (typeof value));
}

/**
 * Pull a single named field from a record `value`. Returns
 * { head: value[name], rest } where rest is a shallow copy of value
 * with `name` removed (or null when the record was a single-field one).
 * Throws when the key isn't present — the caller's shape didn't match
 * the measure's declared fields.
 */
function consumeField(value: any, name: any) {
  if (!value || typeof value !== 'object' || Array.isArray(value)
      || value.BYTES_PER_ELEMENT) {
    throw new Error('density: cannot consume named field \''
      + name + '\' from non-record value');
  }
  if (!Object.prototype.hasOwnProperty.call(value, name)) {
    throw new Error('density: record missing field \'' + name + '\'');
  }
  const head = value[name];
  const rest: Record<string, any> = {};
  for (const k in value) {
    if (k !== name && Object.prototype.hasOwnProperty.call(value, k)) rest[k] = value[k];
  }
  return { head, rest: isEmptyRest(rest) ? null : rest };
}

// A plain record observation: an object that is neither a typed array, a
// JS array, nor a shape-explicit Value. These are the obs shapes a relabel
// axis-projection (walkAcc relabel branch) must peel by field name; anything
// else is a positional value that passes through the peel unchanged.
function isRecordValue(value: any): boolean {
  return value != null && typeof value === 'object'
    && !Array.isArray(value)
    && !value.BYTES_PER_ELEMENT
    && !valueLib.isValue(value);
}

// Extract the literal axis labels from a relabel's names argument. The lowerer
// emits the `["x", …]` string ArrayLiteral as `vector("x", …)` (a call whose
// args are string literals); a bare literal is also tolerated. Returns null if
// the names arg isn't a static list of string literals (a dynamic relabel —
// the peel then stays label-agnostic and passes the value through).
function relabelAxisNames(namesIR: any): string[] | null {
  if (!namesIR) return null;
  let elems: any[] | null = null;
  if (namesIR.kind === 'call' && namesIR.op === 'vector' && Array.isArray(namesIR.args)) {
    elems = namesIR.args;
  } else if (namesIR.kind === 'lit') {
    elems = [namesIR];
  }
  if (!elems) return null;
  const names: string[] = [];
  for (const e of elems) {
    if (!e || e.kind !== 'lit' || typeof e.value !== 'string') return null;
    names.push(e.value);
  }
  return names;
}

// =====================================================================
// Foundation: batched recursive walker
// =====================================================================
//
// `logDensityConsumeN` walks the IR once (the structural walk is
// atom-independent), accumulating per-atom logpdf contributions into a
// pre-allocated Float64Array. The only per-atom work happens at leaves
// (and at weighted / logweighted operands whose weight expression may
// reference refArrays).
//
// Internal contract:
//   - `acc` is a Float64Array(count) the caller pre-allocates; we add
//     each atom's contribution in place (so composite measures naturally
//     accumulate by recursing with the same acc).
//   - `baseEnv` is the atom-independent env. Env-threading writes the
//     consumed value of an earlier joint-field into baseEnv so later
//     fields' leaf-kwarg refs resolve to the observation (not to a
//     per-atom prior sample).
//   - `refArrays` is { name → Float64Array(count) }. Used only where
//     leaf params (or weight exprs) reference these names; never
//     duplicated structurally.
//   - Returns the (atom-independent) `rest` of `value`.

// ---------------------------------------------------------------------
// Density-walker pipeline (P3b; engine-concepts §18.2 / §20.10)
// ---------------------------------------------------------------------
//
// `logDensityConsumeN(ir, value, refArrays, count, opts)` runs through
// a pipeline of stages. Each stage has signature
//   (ir, value, refArrays, count, opts, next) => { logps, rest }
// where `next(ir, value, refArrays, count, opts)` invokes the rest
// of the pipeline. Stages compose via direct function nesting
// (middleware / MLIR-pass pattern), mirroring the materialiser's
// pipeline (materialiser.ts P3b).
//
// Default pipeline ships with only the terminal `densityCoreStage`
// (which runs the existing acc + walkAcc dispatch), so behaviour is
// unchanged when no stages are registered. Useful pre-dispatch
// stages: density result cache, tracing for profiling, shape
// validation, custom-handler interception for MCMC etc.

interface DensityStage {
  (ir: IRNode, value: any, refArrays: any, count: any, opts: any,
   next: (ir: IRNode, value: any, refArrays: any, count: any, opts: any) => any): any;
  label?: string;
}

const _DENSITY_PIPELINE: DensityStage[] = [];

function registerDensityStage(stage: DensityStage): void {
  if (typeof stage !== 'function') {
    throw new Error('registerDensityStage: stage must be a function');
  }
  _DENSITY_PIPELINE.push(stage);
}

function _resetDensityPipeline(): void {
  _DENSITY_PIPELINE.length = 0;
}

// Terminal stage: existing acc + walkAcc dispatch. Receives `next`
// for signature symmetry but never calls it.
const densityCoreStage: DensityStage = function (ir, value, refArrays, count, opts, _next) {
  const N = count | 0;
  refArrays = refArrays || {};
  const baseEnv = (opts && opts.baseEnv) || {};
  const acc = new Float64Array(N);
  const rest = walkAcc(ir, value, refArrays, N, opts || {}, acc, baseEnv, null);
  return { logps: acc, rest };
};
densityCoreStage.label = 'densityCore';

function _runDensityPipeline(ir: IRNode, value: any, refArrays: any, count: any, opts: any): any {
  let chain: (ir: IRNode, v: any, r: any, c: any, o: any) => any =
    (i, v, r, c, o) => densityCoreStage(i, v, r, c, o, () => {
      throw new Error('density: terminal stage cannot call next');
    });
  for (let i = _DENSITY_PIPELINE.length - 1; i >= 0; i--) {
    const stage = _DENSITY_PIPELINE[i];
    const inner = chain;
    chain = (irX, v, r, c, o) => stage(irX, v, r, c, o, inner);
  }
  return chain(ir, value, refArrays, count, opts);
}

function logDensityConsumeN(ir: IRNode, value: any, refArrays: any, count: any, opts: any) {
  opts = opts || {};
  const N = count | 0;
  // Input-validation gates stay OUTSIDE the pipeline — they're not
  // composable concerns, just argument sanity checks.
  if (N <= 0) throw new Error('density: count must be positive');
  if (!ir) throw new Error('density: missing IR');
  return _runDensityPipeline(ir, value, refArrays, N, opts);
}

// ---------------------------------------------------------------------
// Tracing stage example (density side, P3b observability)
// ---------------------------------------------------------------------
//
// `makeDensityTracingStage(opts?)` mirrors `materialiser.makeTracingStage`
// for density evaluations. Same TraceEntry shape so a unified tracer
// can write materialise + density timings to the same buffer.

interface DensityTraceEntry {
  // Identifier for the density call. Defaults to the IR's `op`
  // field; callers may supply a richer key via opts.keyFn.
  key: string;
  durationMs: number;
  count: number;       // batch size N
  ok: boolean;
  error?: string;
}

interface DensityTracingStageOpts {
  buffer?: DensityTraceEntry[];
  onEvent?: (entry: DensityTraceEntry) => void;
  // Optional clock; same convention as materialiser's tracing stage.
  now?: () => number;
  // Optional key extractor; default uses ir.op || '<noop>'.
  keyFn?: (ir: any) => string;
}

function makeDensityTracingStage(opts?: DensityTracingStageOpts): DensityStage {
  const o = opts || {};
  const buf = o.buffer;
  const onEvent = o.onEvent;
  const now = o.now || (typeof performance !== 'undefined' && performance.now
    ? () => performance.now()
    : () => Date.now());
  const keyFn = o.keyFn || ((ir: any) => (ir && ir.op) || '<noop>');
  const stage: DensityStage = function (ir, value, refArrays, count, ostage, next) {
    const t0 = now();
    const key = keyFn(ir);
    try {
      const r = next(ir, value, refArrays, count, ostage);
      const entry: DensityTraceEntry = {
        key, durationMs: now() - t0, count: count | 0, ok: true,
      };
      if (buf) buf.push(entry);
      if (onEvent) onEvent(entry);
      return r;
    } catch (err: any) {
      const entry: DensityTraceEntry = {
        key, durationMs: now() - t0, count: count | 0, ok: false,
        error: (err && err.message) ? err.message : String(err),
      };
      if (buf) buf.push(entry);
      if (onEvent) onEvent(entry);
      throw err;
    }
  };
  stage.label = 'densityTracing';
  return stage;
}

// In-place recursive accumulator. Adds contributions to `acc` and
// returns rest.
//
// Env-precedence at each leaf (highest first):
//   1. overlay (env-threading: consumed observation field values).
//      Atom-independent. Wins over refArrays because env-threaded
//      values represent the *observed* state of a prior component —
//      not a per-atom prior sample.
//   2. refArrays per-atom values (typically prior θ_i samples).
//   3. baseEnv (session env from fixed-phase bindings).
//
// `overlay` is null when empty; walkLeaf branches on that to skip the
// extra copy when no env-threading is active above us. Composite
// walkers grow the overlay copy-on-write when adding env-threaded
// values.
function walkAcc(ir: IRNode, value: any, refArrays: any, N: any, opts: any, acc: any, baseEnv: any, overlay: any): any {
  if (ir.kind === 'ref' && ir.ns === 'self') {
    const resolver = opts.resolveMeasureRef;
    if (typeof resolver !== 'function') {
      throw new Error('density: measure ref \'' + ir.name
        + '\' without resolveMeasureRef opt');
    }
    const expanded = resolver(ir.name);
    if (!expanded) {
      throw new Error('density: cannot resolve measure ref \'' + ir.name + '\'');
    }
    return walkAcc(expanded, value, refArrays, N, opts, acc, baseEnv, overlay);
  }
  if (ir.kind !== 'call') {
    throw new Error('density: unsupported IR kind \'' + ir.kind + '\'');
  }
  const op = ir.op;
  // draw(M) / lawof(M) → peel and recurse on M. `obs ~ M` lowers to a binding
  // `obs = draw(M)`; inlined into a MEASURE position (a reified kernel body's
  // record field) it denotes the measure M, not a value-position draw — so for
  // density it is transparent. Mirrors the materialiser's sampler-side peel;
  // position-correct because walkAcc only ever walks measures. (A draw NESTED
  // in a value expression rides the per-atom value evaluator, never reaching
  // here as a top-level measure node.)
  if ((op === 'draw' || op === 'lawof')
      && Array.isArray(ir.args) && ir.args.length === 1) {
    return walkAcc(ir.args[0], value, refArrays, N, opts, acc, baseEnv, overlay);
  }
  // relabel(M, names) attaches axis labels (spec §04); it is transparent to the
  // density — the per-point log-density of M is unchanged by its axis names —
  // so peel to M. (The importer wraps `gaussian_dist` etc. as
  // `relabel(Normal(…), ["x"])` to carry the HS3 variate name.)
  //
  // Two observation shapes reach this peel:
  //
  //   (a) A positional value (scalar / vector / array) — e.g. the per-copy
  //       footprint inside `iid(relabel(M), n)`, or a bare draw scored at a
  //       number. The labels are inert; recurse on M with the value verbatim.
  //
  //   (b) A RECORD keyed by the variate name(s) — the single-observation
  //       `likelihoodof(relabel(M, ["x"]), record(x = v))` form. Here the
  //       labels name which record field(s) carry M's observation. Project the
  //       named axes off the record (in label order, the same consume/rest
  //       protocol walkJointFieldsOrPositional uses) and recurse on M with that
  //       projection, returning the residual record as the rest. Without this
  //       the record object falls through to M's scalar leaf, which cannot
  //       consume an object → "cannot consume scalar from value of type object".
  if (op === 'relabel' && Array.isArray(ir.args) && ir.args.length >= 1) {
    const names = relabelAxisNames(ir.args[1]);
    if (names && names.length > 0 && isRecordValue(value)) {
      let cur: any = value;
      // Only a scalar base may consume a scalar here. One label
      // for a vector still projects to a vector of length one.
      if (names.length === 1 && hasScalarDensityFootprint(ir.args[0])) {
        const { head, rest } = consumeField(cur, names[0]);
        const innerRest = walkAcc(ir.args[0], head, refArrays, N, opts, acc, baseEnv, overlay);
        if (!isEmptyRest(innerRest)) {
          throw new Error('relabel(M, [' + names[0] + ']): the name does not match the '
            + 'components of M one to one; give one name per array element or record field '
            + '(spec §04 "Interface adaptation")');
        }
        return rest;
      }
      const heads: any[] = [];
      for (let i = 0; i < names.length; i++) {
        const { head, rest } = consumeField(cur, names[i]);
        heads.push(head);
        cur = rest;
      }
      const innerRest = walkAcc(ir.args[0], heads, refArrays, N, opts, acc, baseEnv, overlay);
      if (!isEmptyRest(innerRest)) {
        throw new Error('relabel(M, [' + names.join(', ') + ']): the names do not match the '
          + 'components of M one to one; give one name per array element or record field '
          + '(spec §04 "Interface adaptation")');
      }
      return cur;
    }
    return walkAcc(ir.args[0], value, refArrays, N, opts, acc, baseEnv, overlay);
  }
  const handler: any = op != null ? (OP_HANDLERS as any)[op] : null;
  if (!opts.pointsBatched && (op === 'select' || op === 'superpose' || op === 'logweighted')
      && getOptimization('density.scalarMixture')) {
    const plan = scalarMixturePlan(ir);
    if (plan && scalarMixtureValue(value)) {
      return walkScalarMixture(plan, value, refArrays, N, opts, acc, baseEnv, overlay);
    }
  }
  if (handler) return handler(ir, value, refArrays, N, opts, acc, baseEnv, overlay);
  if (op === 'Uniform' && require('./reference-support.ts').usesStructuredSupport(ir)) {
    return walkLebesgue(ir, value, refArrays, N, opts, acc, baseEnv, overlay);
  }
  if (op === 'Dirac' && !hasScalarDensityFootprint(ir)) {
    return walkDirac(ir, value, refArrays, N, opts, acc, baseEnv, overlay);
  }

  // Leaf distribution — the only kind not in OP_HANDLERS (because
  // there are many of them and they're discovered via the REGISTRY).
  if (samplerLib.isKnownDistribution(op)) {
    return walkLeaf(ir, value, refArrays, N, opts, acc, baseEnv, overlay);
  }
  throw new Error('density: unsupported measure op \'' + op + '\'');
}

// ---- Per-op handlers (the in-place accumulators) --------------------

/** §08: reuse a kernel's prepared formula for one numeric parameter tuple.
 * Factories own support and parameter checks. The walker retains their result
 * only for the current observation plate and parameter atom. */
function prepareLogpdf(entry: any, params: number[], score: any = densityPrims.builtinLogdensityofPositional): ((x: number) => number) | null {
  const logpdf = score === densityPrims.builtinLogdensityofPositional ? entry.logpdfFn : score;
  return typeof logpdf.factory === 'function' && params.every(Number.isFinite)
    ? logpdf.factory(...params) : null;
}

/** §08 Binomial: coefficients depend on resolved numeric n and k alone.
 * Bound each IR-owned memo when observations or trial counts keep changing.
 * Once full, compute new pairs without replacing useful entries. Large fixed
 * plates then retain their cached prefix instead of cycling through clears. */
function memoBinomialCoefficient(compute: (n: number, k: number) => number) {
  const rows = new Map<number, Map<number, number>>();
  let size = 0;
  return (n: number, k: number): number => {
    let row = rows.get(n);
    const cached = row?.get(k);
    if (cached !== undefined) return cached;
    if (size === 1024) return compute(n, k);
    if (!row) rows.set(n, row = new Map());
    const value = compute(n, k);
    row.set(k, value);
    size++;
    return value;
  };
}

const binomialLogpdfs = new WeakMap<object, any>();
const tiltedBinomialCoefficients = new WeakMap<object, (n: number, k: number) => number>();

/** Use the installed Binomial formula and retain its scalar-coercion fallback.
 * Prepared p terms belong to one atom; only numeric coefficients outlive it. */
function binomialLogpdf(ir: IRNode) {
  if (binomialLogpdfs.has(ir)) return binomialLogpdfs.get(ir);
  const choose = memoBinomialCoefficient(stdlibBinomcoefln);
  const ordinary = densityPrims.builtinLogdensityofPositional;
  const validParams = (n: number, p: number) => Number.isInteger(n) && n >= 0
    && typeof p === 'number' && p > 0 && p < 1;
  const validPoint = (k: any, n: number) => Number.isInteger(k) && k >= 0 && k <= n;
  function score(kernel: string, params: number[], x: any): number {
    const [n, p] = params;
    if (!getOptimization('density.binomialCoefficients') || !validParams(n, p) || !validPoint(x, n)) {
      return ordinary(kernel, params, x);
    }
    return choose(n, x) + (x * stdlibLn(p) + (n - x) * stdlibLog1p(-p));
  }
  score.factory = (n: number, p: number) => {
    const params = [n, p];
    if (!getOptimization('density.binomialCoefficients') || !validParams(n, p)) {
      const prepared = samplerLib._internal.REGISTRY.Binomial.logpdfFn.factory(n, p);
      return (x: any) => typeof x === 'number' ? prepared(x) : ordinary('Binomial', params, x);
    }
    const success = stdlibLn(p), failure = stdlibLog1p(-p);
    return (x: any) => validPoint(x, n)
      ? choose(n, x) + (x * success + (n - x) * failure)
      : ordinary('Binomial', params, x);
  };
  binomialLogpdfs.set(ir, score);
  return score;
}

// The exponent of a rate written exp(eta) or exp.(eta), closed over its let
// graph, or null. A lifted exponential tilt writes its rate this way too.
const writtenLogRates = new WeakMap<object, any>();
function writtenLogRate(p: any): any {
  if (!p || typeof p !== 'object') return null;
  if (!writtenLogRates.has(p)) writtenLogRates.set(p, linkArgument(p, 'exp'));
  return writtenLogRates.get(p);
}

/** §04: recover the input of an explicit link or its elementwise broadcast. */
function linkArgument(p: any, op: 'exp' | 'softmax'): any {
  const { letView } = require('./let-view.ts');
  const view = letView(p);
  let n = view.resolve(view.ir);
  while (n?.op === 'checked') n = view.resolve(n.args[0]);
  if (n?.op === op && !n.target && n.args?.length === 1) return view.close(n.args[0]);
  if (n?.op !== 'broadcast' || n.args?.length !== 2) return null;
  const head = n.args[0];
  const name = head?.kind === 'ref' ? head.name : head?.kind === 'lit' ? head.value : null;
  // `exp.(v)` lowers to broadcast(functionof(_x_ -> exp(_x_)), v).
  const body = head?.op === 'functionof' && head.params?.length === 1 ? head.body : null;
  const lifted = body?.op === op && !body.target && body.args?.length === 1 && body.args[0]?.kind === 'ref'
    && body.args[0].ns === '%local' && body.args[0].name === head.params[0];
  return name === op || lifted ? view.close(n.args[1]) : null;
}

// Where exp(eta) rounds to 0, the log density y eta - exp(eta) - ln y! is
// still finite: exp(eta) is below the rounding of the sum. The rate-0 limit
// would give -inf at every y > 0. A subnormal exp(eta) keeps too few bits for
// log(rate) to stand in for eta: exp(-745) is 2^-1074, whose log is -744.44.
const MIN_NORMAL = 2.2250738585072014e-308;
function rateUnderflowed(rate: number): boolean {
  return rate < MIN_NORMAL;
}

/** §08: only recover a selected in-support probability that lost precision.
 * The ordinary density has already checked the simplex and the observation. */
function underflowedCategory(kernel: string, p: any, x: number): number {
  const index = x - Number(kernel === 'Categorical');
  const data = valueLib.isValue(p) ? p.data : p;
  return Number.isInteger(x) && index >= 0 && index < data.length && data[index] < MIN_NORMAL ? index : -1;
}

function underflowedRateLogpdf(ordinary: any, kernel: string, x: number, eta: number): number {
  const unit = ordinary(kernel, [1], x);
  if (unit === -Infinity) return unit;
  return unit + 1 + (x === 0 ? 0 : x * eta);
}

// Keep log-space tilt scoring outside the ordinary leaf's atom loop.
function exponentialTiltLogpdf(ir: IRNode, kernelName: string) {
  const ordinaryLogpdf = kernelName === 'Binomial' ? binomialLogpdf(ir) : densityPrims.builtinLogdensityofPositional;
  // A parameter may be a `let` graph (let-view.ts): the tilt markers sit on
  // its resolved nodes, and a natural parameter taken out of it is closed
  // over the assigns it reads.
  const { letView } = require('./let-view.ts');
  const param = (p: any) => {
    const view = letView(p);
    let n = view.resolve(view.ir);
    while (n?.op === 'checked') n = view.resolve(n.args[0]);
    return { n, view };
  };
  const pr = param((ir as any).kwargs?.p || (ir as any).args?.[kernelName === 'Binomial' ? 1 : 0]);
  const prob = pr.n;
  if ((kernelName === 'Categorical' || kernelName === 'Categorical0') &&
      prob?.op === 'softmax' && !prob.target) {
    const logits = pr.view.close(prob.args[0]);
    return (kernel: string, params: any[], x: number, env: any) => {
      const score = ordinaryLogpdf(kernel, params, x);
      const index = underflowedCategory(kernel, params[0], x);
      if (index < 0) return score;
      return samplerLib._internal.ARITH_OPS.logsoftmax(samplerLib.evaluateExpr(logits, env)).data[index];
    };
  }
  const logOdds = (kernelName === 'Bernoulli' || kernelName === 'Binomial')
    && prob?.exponentialTiltLogOdds ? pr.view.close(prob.args[0]) : null;
  const probArg = prob?.op === 'neg' ? pr.view.resolve(prob.args[0]) : null;
  const logFailure = kernelName === 'Geometric' && probArg?.exponentialTiltLogFailure
    ? pr.view.close(probArg.args[0]) : null;
  const ra = param((ir as any).kwargs?.rate || (ir as any).args?.[0]);
  const rateParam = ra.n;
  const logRate = kernelName === 'Poisson' || kernelName === 'ContinuedPoisson'
    ? writtenLogRate((ir as any).kwargs?.rate || (ir as any).args?.[0]) : null;
  const ta = param((ir as any).kwargs?.beta || (ir as any).args?.[1]);
  const tailParam = ta.n;
  const inverseFailure = kernelName === 'NegativeBinomial' && tailParam?.exponentialTiltLogInverseFailure
    ? ta.view.close(ta.view.resolve(tailParam.args[0]).args[0]) : null;
  const logMean = kernelName === 'NegativeBinomial2' && rateParam?.exponentialTiltLogMean
    ? ra.view.close(ra.view.resolve(rateParam.args[0]).args[0]) : null;
  // Preserve rare-event scores when the equivalent sampler parameter rounds
  // or exceeds float range. Natural parameters remain ordinary IR children,
  // so reification and substitution keep them attached to current inputs.
  if (!logOdds && !logFailure && !logRate && !inverseFailure && !logMean) return ordinaryLogpdf;
  // Retain the tilt branch's coefficient arithmetic separately from stdlib's
  // ordinary logpmf: both are exact formulas, but their rounding differs.
  let tiltChoose = tiltedBinomialCoefficients.get(ir);
  if (kernelName === 'Binomial' && !tiltChoose) {
    tiltChoose = memoBinomialCoefficient((n, x) => {
      const k = Math.min(x, n - x);
      return k === 0 ? 0 : -Math.log(k) - stdlibBetaln(k, n - k + 1);
    });
    tiltedBinomialCoefficients.set(ir, tiltChoose);
  }
  return (kernel: string, params: any[], x: number, env: any) => {
    if (logRate) {
      const rate = +samplerLib.evaluateExpr(logRate, env);
      if (!rateUnderflowed(params[0]) || rate === -Infinity) return ordinaryLogpdf(kernel, params, x);
      return underflowedRateLogpdf(ordinaryLogpdf, kernel, x, rate);
    }
    if (inverseFailure) {
      const tail = +samplerLib.evaluateExpr(inverseFailure, env);
      const capped = Math.log1p(params[1]);
      const ordinary = ordinaryLogpdf(kernel, params, x);
      if (tail === capped || !Number.isInteger(x) || x < 0) return ordinary;
      const success = (t: number) => t < Math.LN2
        ? Math.log(-Math.expm1(-t)) : Math.log1p(-Math.exp(-t));
      // Multiplying after exp(-tail) underflows would erase a finite mass
      // when alpha is large. On the capped branch higher series terms are
      // below float precision, so combine log(alpha)-tail first.
      const mass = tail > Math.log(Number.MAX_VALUE)
        ? -Math.exp(Math.log(params[0]) - tail) : params[0] * success(tail);
      if (x === 0) return mass;
      return ordinary - params[0] * success(capped) + mass + x * (capped - tail);
    }
    if (logMean) {
      const mean = +samplerLib.evaluateExpr(logMean, env);
      const ordinary = ordinaryLogpdf(kernel, params, x);
      // The representable leaf owns ordinary-scale scoring, including its
      // cancellation-safe large-shape branch. Correct only underflowed tails.
      if (mean >= Math.log(Number.MIN_VALUE) || !Number.isInteger(x) || x < 0) return ordinary;
      return ordinary + (x === 0 ? 0 : x * (mean - Math.log(params[0])));
    }
    if (logFailure) {
      if (!Number.isInteger(x) || x < 0) return -Infinity;
      const failure = +samplerLib.evaluateExpr(logFailure, env);
      const success = failure < -Math.LN2 ? Math.log1p(-Math.exp(failure)) : Math.log(-Math.expm1(failure));
      return success + (x === 0 ? 0 : x * failure);
    }
    const n = kernel === 'Binomial' ? params[0] : 1;
    if (!Number.isInteger(x) || x < 0 || x > n) return -Infinity;
    const eta = +samplerLib.evaluateExpr(logOdds, env);
    const common = Math.log1p(Math.exp(-Math.abs(eta)));
    const success = -Math.max(-eta, 0) - common;
    const failure = -Math.max(eta, 0) - common;
    const k = Math.min(x, n - x);
    const choose = kernel !== 'Binomial' ? 0 : getOptimization('density.binomialCoefficients')
      ? tiltChoose!(n, x) : k === 0 ? 0 : -Math.log(k) - stdlibBetaln(k, n - k + 1);
    const successes = x === 0 ? 0 : eta > 37 ? -Math.exp(Math.log(x) - eta) : x * success;
    const failures = x === n ? 0 : eta < -37 ? -Math.exp(Math.log(n - x) + eta) : (n - x) * failure;
    return choose + successes + failures;
  };
}

/** §06 Dirac consumes the atom's structural footprint. Positional joints
 * concatenate vectors and merge records; nested fields are complete values.
 * Keep observation field order for the atom's exact structural comparison. */
function consumeDirac(value: any, atom: any): any {
  if (typeof atom === 'number' || typeof atom === 'boolean') return consumeScalar(value);
  const prefix = (n: number, scalar = false) => {
    const length = valueLib.isValue(value) ? value.shape[0] : value?.length;
    if (length < n) throw new Error('density: Dirac atom has more entries than the variate');
    if (valueLib.isValue(value) && value.shape.length === 1) {
      const slice = (start: number, end: number) => ({ ...value, shape: [end - start],
        data: value.data.subarray(start, end), ...(value.im ? { im: value.im.subarray(start, end) } : {}) });
      return { head: scalar ? valueLib._sliceRow(value, 0) : slice(0, n), rest: length === n ? null : slice(n, length) };
    }
    if (Array.isArray(value) || value?.BYTES_PER_ELEMENT) {
      return { head: scalar ? value[0] : value.slice(0, n), rest: length === n ? null : value.slice(n) };
    }
    return { head: value, rest: null };
  };
  if (typeof atom !== 'object' || atom == null) return prefix(1, true);
  if (atom.__table__) return { head: value, rest: null };
  if (isRecordValue(atom)) {
    if (Array.isArray(value) || valueLib.isValue(value)) return prefix(1, true);
    let rest = value;
    for (const k of Object.keys(atom)) rest = consumeField(rest, k).rest;
    const head: Record<string, any> = {};
    for (const k of Object.keys(value)) if (Object.prototype.hasOwnProperty.call(atom, k)) head[k] = value[k];
    return { head, rest };
  }
  if (Array.isArray(atom)) return atom.some(Array.isArray) ? { head: value, rest: null } : prefix(atom.length);
  const a = valueLib.asValue(atom);
  if (a.shape.length === 0) return prefix(1, true);
  if (a.shape.length === 1 && !valueLib.isTransposeView(a)) {
    return prefix(a.shape[0]);
  }
  // Matrices and nested arrays remain whole atoms: flattening would erase
  // the §03 distinction between a matrix and a vector of vectors.
  return { head: value, rest: null };
}

function walkDirac(ir: IRNode, value: any, refArrays: any, N: any, opts: any, acc: any, baseEnv: any, overlay: any) {
  const entry = samplerLib.lookupDistribution(ir);
  const names = Object.keys(refArrays);
  const live = _exprUsesAny(ir, names);
  const env = Object.assign({}, baseEnv, overlay);
  const resolveAtom = (i: number) => {
    if (live) {
      for (const k of names) env[k] = valueLib.isValue(refArrays[k])
        ? valueLib._sliceRow(refArrays[k], i) : refArrays[k][i];
      Object.assign(env, overlay);
    }
    return samplerLib.resolveParams(ir, entry, env)[0];
  };
  const first = resolveAtom(0);
  // Unresolved scalar parameters keep the established scalar walker too.
  if (typeof first === 'number' || typeof first === 'boolean') return walkLeaf(ir, value, refArrays, N, opts, acc, baseEnv, overlay);
  if (opts.pointsBatched) {
    for (let i = 0; i < N; i++) {
      const point = valueLib.isValue(value) ? valueLib._sliceRow(value, i) : value[i];
      acc[i] += densityPrims.builtinLogdensityofPositional('Dirac', [live ? resolveAtom(i) : first], point);
    }
    return null;
  }
  const { head, rest } = consumeDirac(value, first);
  const logp = densityPrims.builtinLogdensityofPositional('Dirac', [first], head);
  for (let i = 0; i < N; i++) acc[i] += live && i > 0
    ? densityPrims.builtinLogdensityofPositional('Dirac', [resolveAtom(i)], head) : logp;
  return rest;
}

function walkLeaf(ir: IRNode, value: any, refArrays: any, N: any, opts: any, acc: any, baseEnv: any, overlay: any,
    repeat = 1, affine?: { shift: IRNode; scale: IRNode }) {
  // Consume the shared observation(s), resolve parameters once per atom,
  // then add logpdfs to acc[i] in observation order. An iid scalar leaf
  // supplies repeat > 1 to avoid repeating setup and suffix copies.
  //
  // FlatPDL note (spec §07 §sec:measure-eval-prims, engine-concepts §13.6):
  // per-atom dispatch routes through `densityPrims.builtinLogdensityofPositional`
  // so the leaf path explicitly names the FlatPDL primitive — same
  // numbers as `entry.logpdfFn(head, ...params)`, but the primitive
  // is the cross-engine ABI any future codegen path lowers to.
  const entry = samplerLib.lookupDistribution(ir);
  const kernelName: string = (ir as any).op;
  const blp = exponentialTiltLogpdf(ir, kernelName);
  const refNames = Object.keys(refArrays);
  const overlayKeys = overlay ? Object.keys(overlay) : null;

  // Points-batched mode (broadcast(logdensityof, M, pts), §11/§12):
  // here the N-axis indexes EVALUATION POINTS, not prior atoms — atom
  // i observes `value[i]`. A scalar leaf consumes the whole length-N
  // points vector (no structural rest; M is scalar). Same logpdf
  // catalogue + param resolution as below; only the observation is
  // per-atom instead of shared, so the result is bit-identical to the
  // per-point reference route. (matBroadcastLogdensity guarantees no
  // per-atom prior refs in this mode — the points axis is the only
  // N-axis — so the constant-param path is the normal case; the
  // overlay/baseEnv-resolved param path is kept for generality.)
  if (opts.pointsBatched) {
    const pv = value;
    const ptAt = valueLib.isValue(pv) ? (i: any) => pv.data[i] : (i: any) => pv[i];
    if (refNames.length === 0 && !overlayKeys) {
      const params = samplerLib.resolveParams(ir, entry, baseEnv);
      for (let i = 0; i < N; i++) {
        acc[i] += blp(kernelName, params, ptAt(i), baseEnv);
      }
      return null;
    }
    const callEnv = Object.assign({}, baseEnv);
    if (overlayKeys) {
      for (let j = 0; j < overlayKeys.length; j++) {
        callEnv[overlayKeys[j]] = overlay[overlayKeys[j]];
      }
    }
    for (let i = 0; i < N; i++) {
      for (let j = 0; j < refNames.length; j++) {
        const v = refArrays[refNames[j]];
        callEnv[refNames[j]] = valueLib.isValue(v) ? v.data[i] : v[i];
      }
      if (overlayKeys) {
        for (let j = 0; j < overlayKeys.length; j++) {
          callEnv[overlayKeys[j]] = overlay[overlayKeys[j]];
        }
      }
      const params = samplerLib.resolveParams(ir, entry, callEnv);
      acc[i] += blp(kernelName, params, ptAt(i), callEnv);
    }
    return null;
  }

  // Delay ordinary consumption: its plain-array prefix conversion is linear,
  // while a valid fixed-data reduction needs only the owned region descriptor.
  let consumed: any;
  const consume = () => consumed ??= repeat > 1 ? consumeVector(value, repeat) : consumeScalar(value);
  const restOfPlate = () => repeat > 1
    && (valueLib.isValue(value) ? value.shape[0] : value.length) === repeat ? null : consume().rest;
  // Only the internal prepared scorer can attach ownership. Tilt corrections
  // have their own natural-parameter arithmetic and must never be replaced.
  const ordinary = kernelName === 'Binomial' ? binomialLogpdf(ir) : densityPrims.builtinLogdensityofPositional;
  const reduction = !affine && repeat > 1 && blp === ordinary && getOptimization('density.fixedLikelihood')
    ? opts[FIXED_OBSERVATIONS]?.reduce : null;
  // Hot path: no per-atom refs AND no overlay → params constant across
  // atoms. Resolve once, broadcast.
  if (!affine && refNames.length === 0 && !overlayKeys) {
    const params = samplerLib.resolveParams(ir, entry, baseEnv);
    const reduced = reduction ? reduction(ir, value, repeat, params) : null;
    if (reduced !== null) {
      for (let i = 0; i < N; i++) acc[i] += reduced;
      return restOfPlate();
    }
    const { head, rest } = consume();
    const prepared = repeat > 1 && getOptimization('density.sharedParameters')
      ? prepareLogpdf(entry, params, blp) : null;
    for (let j = 0; j < repeat; j++) {
      const logp = prepared ? prepared(head[j]) : blp(kernelName, params, repeat > 1 ? head[j] : head, baseEnv);
      for (let i = 0; i < N; i++) acc[i] += logp;
    }
    return rest;
  }
  // Per-atom path. callEnv layering (bottom-up): baseEnv, refArrays[i],
  // overlay. Overlay applied last so env-threaded observation values
  // win over per-atom refs.
  //
  // refArrays entries are either Float64Array (scalar-atom parent) or
  // Value (vector-atom parent). Pre-compute the access
  // pattern so the inner loop stays branch-free.
  const callEnv = Object.assign({}, baseEnv);
  const accessors = new Array(refNames.length);
  for (let j = 0; j < refNames.length; j++) {
    const k = refNames[j];
    const v = refArrays[k];
    if (valueLib.isComplexValue(v)) {
      accessors[j] = (i: number) => valueLib._sliceRow(v, i);
    } else if (valueLib.isValue(v)) {
      const shape = v.shape;
      if (shape.length === 1) {
        const data = v.data;
        accessors[j] = (i: any) => data[i];
      } else {
        const tailDims = shape.slice(1);
        const tailLen = tailDims.reduce((a: any, b: any) => a * b, 1);
        const data = v.data;
        accessors[j] = (i: any) => ({
          shape: tailDims,
          data: data.subarray(i * tailLen, (i + 1) * tailLen),
        });
      }
    } else {
      const arr = v;
      accessors[j] = (i: any) => arr[i];
    }
  }
  // Apply the (atom-independent) overlay once outside the loop —
  // refArrays writes would otherwise stomp these names per atom.
  // We re-apply inside the loop after refArrays.
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < refNames.length; j++) {
      const k = refNames[j];
      callEnv[k] = accessors[j](i);
    }
    if (overlayKeys) {
      for (let j = 0; j < overlayKeys.length; j++) {
        const k = overlayKeys[j];
        callEnv[k] = overlay[k];
      }
    }
    const params = samplerLib.resolveParams(ir, entry, callEnv);
    const reduced = reduction ? reduction(ir, value, repeat, params) : null;
    if (reduced !== null) { acc[i] += reduced; continue; }
    const { head } = consume();
    const prepared = repeat > 1 && getOptimization('density.sharedParameters')
      ? prepareLogpdf(entry, params, blp) : null;
    if (affine) {
      // The same affine inverse and volume apply to the entire iid plate.
      // Keep the addition and Jacobian subtraction in observation order.
      const shift = scalarParameter(affine.shift, callEnv);
      const scale = scalarParameter(affine.scale, callEnv);
      if (scale === 0) throw refs.collapseError(refs.line, 'a zero scale is not a bijection');
      if (!Number.isFinite(shift) || !Number.isFinite(scale)) {
        throw new Error('density: scalar locscale requires a finite shift and scale');
      }
      const volume = Math.log(Math.abs(scale));
      for (let j = 0; j < repeat; j++) {
        const x = (head[j] - shift) / scale;
        acc[i] += prepared ? prepared(x) : blp(kernelName, params, x, callEnv);
        subtractLogVolume(acc, i, volume);
      }
      continue;
    }
    for (let j = 0; j < repeat; j++) {
      acc[i] += prepared ? prepared(head[j]) : blp(kernelName, params, repeat > 1 ? head[j] : head, callEnv);
    }
  }
  return restOfPlate();
}

// Additive weights containing density calls use the density walker for those
// terms and the scalar evaluator for other summands. Score arguments need not
// equal the outer weight's variate.
function _isLogdensityFold(node: any): boolean {
  if (!node || node.kind !== 'call') return false;
  if (node.op === 'add' && Array.isArray(node.args) && node.args.length === 2) {
    return _isLogdensityFold(node.args[0]) || _isLogdensityFold(node.args[1]);
  }
  return node.op === 'logdensityof' && Array.isArray(node.args) && node.args.length === 2;
}

// An iid likelihood revisits each position on every step. The remaining
// width identifies its slot. Changing the data replaces the expression
// there, so storage grows with the observation width, never the chain.
type WeightBinding = { base: object; point: number; expr: IRNode };
const scalarWeightBindings = new WeakMap<object, WeightBinding[]>();

// §04 callback inputs: bind one whole consumed variate. Explicit p has
// already specialized the fixed callback to this private unary body.
function _bindVariateWeightBody(wIR: any, baseIR: any, value: any, rest: any, ordinary = false): any {
  /* c8 ignore start */
  // Both call sites already test `op === 'functionof'` with params + body, so
  // this guard never fires today. Kept so a future caller gets null rather
  // than a half-bound body.
  if (!wIR || wIR.kind !== 'call' || wIR.op !== 'functionof'
      || !Array.isArray(wIR.params) || !wIR.body) {
    return null;
  }
  /* c8 ignore stop */
  const { mapIR } = require('./ir-walk.ts');
  if (wIR.params.length !== 1) return null;
  // The variate whole. `_baseBoxDim` distinguishes a length-1 vector variate
  // from a scalar one; two or more consumed coordinates settle it outright.
  const consumedK = _consumedLen(value, rest);
  const boxK = consumedK >= 2 ? consumedK : _baseBoxDim(baseIR);
  const pName = wIR.params[0];
  let body = wIR.body;
  let bound: any;
  if (rest == null && (_isComplex(value) || valueLib.isComplexValue(value))) {
    const v = valueLib._logicalDense(valueLib.asValue(value));
    bound = { kind: 'lit', value: v.shape.length === 0 ? { re: v.data[0], im: v.im[0] } : v };
  } else if (isRecordValue(value)) {
    // §06 passes a unary weight the whole variate, including named fields
    // and their array/matrix shapes. A surrounding joint may leave fields
    // for its next factor; only the fields consumed by this base belong here.
    const consumed = { ...value };
    if (isRecordValue(rest)) {
      for (const name of Object.keys(rest)) delete consumed[name];
    }
    bound = { kind: 'lit', value: consumed };
  } else if (boxK >= 1) {
    const coords = inferConsumedVector(value, boxK);
    /* c8 ignore start */
    // The base density walk already checked that the point supplies every axis.
    if (coords == null) {
      throw new Error('density: weighted(w, M) — the scored point does not supply '
        + 'the variate\'s ' + boxK + ' coordinates');
    }
    /* c8 ignore stop */
    bound = { kind: 'call', op: 'vector', args: coords.map((c) => ({ kind: 'lit', value: c })) };
  } else {
    const x = inferConsumedScalar(value, rest);
    const previous = scalarWeightBindings.get(wIR)?.[_valueLen(rest)];
    if (previous && previous.base === baseIR && Object.is(previous.point, x)) return previous.expr;
    const { countWeight, decimalAtomWeight, reduceWeight, stableWeight } = require('./weight-breakpoints.ts');
    body = stableWeight(ordinary ? reduceWeight(body,pName) : body, pName);
    const count = baseIR?.op === 'pushfwd' && countWeight(baseIR, body, pName);
    const exact = count ? decimalAtomWeight(count.body, pName, count.countAt(x))
      : decimalAtomWeight(body, pName, x);
    if (exact != null) return { kind: 'lit', value: exact };
    bound = { kind: 'lit', value: x };
  }
  const expr = mapIR(body, (n: any) =>
    (n && n.kind === 'ref' && n.name === pName) ? bound : n);
  if (typeof bound.value === 'number') {
    let slots = scalarWeightBindings.get(wIR);
    if (!slots) scalarWeightBindings.set(wIR, slots = []);
    slots[_valueLen(rest)] = { base: baseIR, point: bound.value, expr };
  }
  return expr;
}

function walkWeighted(ir: IRNode, value: any, refArrays: any, N: any, opts: any, acc: any, baseEnv: any, overlay: any): any {
  // weighted(w, base): adds log(w) per atom. Recurse into base first
  // (with the same acc), then add log(w_i). Only a zero weight drops an atom.
  const wIR = ir.args[0];
  // §06. Cancel log(exp(g)) before substituting the point. In particular,
  // a constant fold at the point can overflow even when g is finite.
  const exponent = wIR?.op === 'functionof' && require('./weight-breakpoints.ts').exponentialWeight(wIR.body,undefined,wIR.params[0]);
  if (exponent) {
    // A stable log expression is for point evaluation. The original
    // weight still has to be nonnegative throughout the support.
    if (opts.checkedWeight !== ir) require('./normalize-mass.ts').checkWeightSupport(ir, undefined,
      { refArrays, N, baseEnv, overlay });
    const logged = { ...ir, op: 'logweighted', args: [{ ...wIR, body: exponent }, ir.args[1]] };
    return walkLogWeighted(logged, value, refArrays, N, { ...opts, checkedWeight: logged }, acc, baseEnv, overlay);
  }
  const rest: any = walkAcc(ir.args[1], value, refArrays, N, opts, acc, baseEnv, overlay);
  // A `functionof` weight is a function of the SAME variate the base just
  // consumed — the §12 generic_dist lowering
  // `weighted(x -> w(x), Lebesgue(reals))`, where `w` is the (non-log)
  // density of the variate. Bind the weight's parameter to the whole variate
  // the base consumed and evaluate the body per atom, adding log(w). Any
  // OTHER ref in the body (a model parameter fed as θ) resolves via
  // refArrays / baseEnv / overlay exactly as a leaf's kwargs do. A plain
  // atom-scalar weight — a constant or env/ref expression — takes the
  // evaluateExprN path below.
  //
  // `_bindVariateWeightBody` owns the arity rule and is shared with
  // walkLogWeighted, so weighted and logweighted bind the same whole variate.
  const weight = wIR && wIR.kind === 'call' && wIR.op === 'functionof'
      && Array.isArray(wIR.params) && wIR.params.length >= 1 && wIR.body
    ? _bindVariateWeightBody(wIR, ir.args[1], value, rest, true) : wIR;
  applyAtomScalar(weight, refArrays, N, baseEnv, overlay, acc, addLogW);
  if (wIR?.op === 'functionof' && opts.checkedWeight !== ir) require('./normalize-mass.ts').checkWeightSupport(ir, undefined,
    { refArrays, N, baseEnv, overlay });
  return rest;
}

/** §06 closed tilting laws, evaluated at each atom's current parameters. */
function walkTilt(ir: any, value: any, refArrays: any, N: any, opts: any, acc: any, baseEnv: any, overlay: any): any {
  const tilt = require('./tilt.ts');
  const spec = ir.tiltLaw || tilt.exactLaw(ir);
  if (!spec) throw new Error('density: tilt requires an evaluable normalizer');
  const { head, rest } = consumeVector(value, spec.n);
  // The coordinate convention is the same as Lebesgue(zerosum(n)); its
  // dependent coordinate is supplied by the caller's chart, not an equality
  // test on floating point sums. n=1 still consumes a one-vector.
  const inside = samplerLib.inVectorSet(head, spec.set);
  if (spec.kind === 'orderedIid') {
    walkAcc(spec.source, value, refArrays, N, opts, acc, baseEnv, overlay);
    const logFactorial = tilt.logFactorial(spec.n);
    for (let i = 0; i < N; i++) acc[i] = inside ? acc[i] + logFactorial : -Infinity;
    return rest;
  }
  if (spec.kind === 'zeroSumNormals') {
    const lawAt = tilt.conditionalLaws(spec, refArrays, N, baseEnv, overlay);
    for (let i = 0; i < N; i++) {
      const law = lawAt(i);
      if (!inside) { acc[i] = -Infinity; continue; }
      let squared = 0;
      if (spec.n > 1) for (let j = 0; j < spec.n; j++) squared += ((+head[j] - law.center[j]) / law.sigma[j]) ** 2;
      acc[i] += law.logConstant - squared / 2;
    }
    return rest;
  }
  const mus = new Float64Array(N);
  applyAtomScalar(spec.mu, refArrays, N, baseEnv, overlay, mus,
    (a: any, i: number, mu: number) => { a[i] = mu; });
  const logFactorial = tilt.logFactorial(spec.n);
  applyAtomScalar(spec.sigma, refArrays, N, baseEnv, overlay, acc,
    (a: any, i: number, sigma: number) => {
      tilt.checkParameters(mus[i], sigma);
      if (!inside) { a[i] = -Infinity; return; }
      let squared = 0;
      for (let j = 0; j < spec.n; j++) {
        const z = (+head[j] - (spec.set === 'ordered' ? mus[i] : 0)) / sigma;
        squared += z * z;
      }
      const dimension = spec.set === 'ordered' ? spec.n : spec.n - 1;
      const constant = spec.set === 'ordered' ? logFactorial : Math.log(spec.n) / 2;
      a[i] += constant - dimension * (Math.log(sigma) + Math.log(2 * Math.PI) / 2)
        - squared / 2;
    });
  return rest;
}

/** §06 reference density is one on support, with bounds evaluated at each point. */
function walkLebesgue(ir: IRNode, value: any, refArrays: any, N: any, opts: any, acc: any, baseEnv: any, overlay: any): any {
  const support = require('./reference-support.ts');
  const uniform = ir.op === 'Uniform';
  const resolve = uniform ? support.resolveValueSupport : support.resolveSupport;
  const env = Object.assign({}, baseEnv, overlay);
  const refs = Object.keys(refArrays);
  const at = (i: number) => {
    for (const name of refs) env[name] = valueLib.isValue(refArrays[name])
      ? valueLib._sliceRow(refArrays[name], i) : refArrays[name][i];
    Object.assign(env, overlay);
    const resolved = resolve(support.supportArg(ir),
      (n: any) => samplerLib.evaluateExpr(n, env));
    if (!resolved) throw new Error(ir.op + ': cannot resolve the continuous support');
    return resolved;
  };
  const first = at(0);
  const fixedVolume = uniform ? support.uniformLogVolume(first) : 0;
  let head: any, rest: any = null;
  if (!opts.pointsBatched) {
    if (first.kind === 'record') {
      head = {};
      rest = value;
      for (const field of first.fields) {
        const consumed = consumeField(rest, field.name);
        head[field.name] = consumed.head;
        rest = consumed.rest;
      }
    } else if (support.isComplexSupport(first)) {
      // The variate is one shaped complex value, with both planes retained
      // when passed to the enclosing weight.
      head = value;
    } else if (['vectorset', 'power', 'product'].includes(first.kind)) {
      const axes = support.axes(first);
      if (axes.length > 1) {
        const consumed = flattenNestedVariate(value, axes);
        head = consumed.cells;
        rest = consumed.rest;
      } else {
        ({ head, rest } = consumeVector(value, support.width(first)));
      }
    } else {
      ({ head, rest } = consumeScalar(value));
    }
  }
  for (let i = 0; i < N; i++) {
    const region = i && refs.length ? at(i) : first;
    const logVolume = uniform && region !== first ? support.uniformLogVolume(region) : fixedVolume;
    const point = !opts.pointsBatched ? head
      : valueLib.isValue(value) ? valueLib._sliceRow(value, i) : value[i];
    if (!support.contains(region, point)) acc[i] = -Infinity;
    else if (uniform) acc[i] -= logVolume;
  }
  return rest;
}

function walkLogWeighted(ir: IRNode, value: any, refArrays: any, N: any, opts: any, acc: any, baseEnv: any, overlay: any): any {
  // logweighted(g, base): -Infinity is a zero weight, NaN is invalid.
  const gIR = ir.args[0];
  const rest: any = walkAcc(ir.args[1], value, refArrays, N, opts, acc, baseEnv, overlay);
  // Bind the weight's consumed variate before scoring any nested density.
  // Both the nested measure and its point may depend on that input.
  if (gIR && gIR.kind === 'call' && gIR.op === 'functionof'
      && _isLogdensityFold(gIR.body)) {
    const body = _bindVariateWeightBody(gIR, ir.args[1], value, rest);
    accumulateLogdensityFold(body, refArrays, N, opts, acc, baseEnv, overlay, new Float64Array(N));
  } else if (gIR && gIR.kind === 'call' && gIR.op === 'functionof') {
    // Bind the whole variate exactly as weighted does, then add the body's
    // log-weight directly.
    const gBody = _bindVariateWeightBody(gIR, ir.args[1], value, rest);
    /* c8 ignore start */
    // The branch condition already established `op === 'functionof'`, which is
    // exactly what the binder needs, so null cannot come back here.
    if (gBody == null) {
      throw new Error('density: logweighted(g, M) — g is a reification whose '
        + 'parameters could not be bound to the consumed variate');
    }
    /* c8 ignore stop */
    applyAtomScalar(gBody, refArrays, N, baseEnv, overlay, acc, addRaw);
    if (opts.checkedWeight !== ir) require('./normalize-mass.ts').checkWeightSupport(ir, undefined, { refArrays, N, baseEnv, overlay });
  } else if (_isLogdensityFold(gIR)) {
    accumulateLogdensityFold(gIR, refArrays, N, opts, acc, baseEnv, overlay, new Float64Array(N));
  } else {
    // A node the normalize-mass resolve rewrote carries `-log Z`, whose
    // non-finite values are §06's undefined Z rather than a legal weight.
    applyAtomScalar(gIR, refArrays, N, baseEnv, overlay, acc,
      (ir as any).fromNormalize ? addNormalizeShift : addRaw);
  }
  return rest;
}

// §06: `bayesupdate(L, prior)` lowers to
// `logweighted((x, p) -> logdensityof(p, x), prior, L)`. Build the node that
// spelling reaches the walker as, with L applied at the consumed variate, and
// score it with the logweighted rule, so a posterior scores wherever a
// logweighted measure does.
function walkBayesupdate(ir: IRNode, value: any, refArrays: any, N: any, opts: any, acc: any, baseEnv: any, overlay: any): any {
  let lik: any = ir.args && ir.args[0];
  if (lik && lik.kind === 'ref' && lik.ns === 'self' && typeof opts.resolveMeasureRef === 'function') {
    lik = opts.resolveMeasureRef(lik.name) || lik;
  }
  const kernel = lik && lik.kind === 'call' && lik.op === 'likelihoodof' ? lik.args[0] : null;
  if (!kernel || kernel.kind !== 'call' || kernel.op !== 'functionof'
      || !Array.isArray(kernel.params) || !kernel.body || lik.args.length !== 2) {
    throw new Error('density: bayesupdate below the top level needs a likelihood '
      + 'likelihoodof(functionof(…), obs); this likelihood form is an engine limitation here');
  }
  const { mapIR } = require('./ir-walk.ts');
  const params = new Set<string>(kernel.params);
  const x = { kind: 'ref', ns: '%local', name: '_x_' };
  const body = mapIR(kernel.body, (n: any) => (n.kind === 'ref' && n.ns === 'self' && params.has(n.name)
    ? { kind: 'call', op: 'get_field', args: [x, { kind: 'lit', value: n.name }] } : n));
  const weight = { kind: 'call', op: 'functionof', params: ['_x_'],
    body: { kind: 'call', op: 'logdensityof', args: [body, lik.args[1]] } };
  const lowered = { kind: 'call', op: 'logweighted', args: [weight, ir.args[1]] } as unknown as IRNode;
  return walkLogWeighted(lowered, value, refArrays, N, opts, acc, baseEnv, overlay);
}

function accumulateLogdensityFold(node: any, refArrays: any, N: any, opts: any, acc: any, baseEnv: any, overlay: any, scratch: Float64Array) {
  if (node && node.kind === 'call' && node.op === 'add'
      && Array.isArray(node.args) && node.args.length === 2) {
    accumulateLogdensityFold(node.args[0], refArrays, N, opts, acc, baseEnv, overlay, scratch);
    accumulateLogdensityFold(node.args[1], refArrays, N, opts, acc, baseEnv, overlay, scratch);
    return;
  }
  if (node && node.kind === 'call' && node.op === 'logdensityof'
      && Array.isArray(node.args) && node.args.length === 2) {
    const refs = refArrays ? Object.keys(refArrays) : [];
    let pointVaries = false;
    if (refs.length) {
      require('./ir-walk.ts').walkIR(node.args[1], (n: any) => {
        if (n.kind === 'ref' && refs.includes(n.name)) pointVaries = true;
      });
    }
    if (pointVaries) {
      const accessors = refs.map(name => _refAtomAccessor(refArrays[name]));
      const env = Object.assign({}, baseEnv);
      for (let i = 0; i < N; i++) {
        for (let j = 0; j < refs.length; j++) env[refs[j]] = accessors[j](i);
        if (overlay) Object.assign(env, overlay);
        const point = samplerLib.evaluateExpr(node.args[1], env);
        scratch[i] = logDensity(node.args[0], point, env, opts);
      }
    } else {
      // Preserve one batched walk for the common shared-point product form.
      const env = Object.assign({}, baseEnv, overlay);
      const point = samplerLib.evaluateExpr(node.args[1], env);
      scratch.fill(0);
      const rest = walkAcc(node.args[0], point, refArrays, N, opts, scratch, env, overlay);
      if (!isEmptyRest(rest)) throw new Error('density: logdensityof weight did not consume its scored point');
    }
    // §06 reweighting cannot create mass at a null base atom. In particular,
    // a zero PMF times an infinite density weight is zero, not NaN.
    for (let i = 0; i < N; i++) {
      acc[i] = acc[i] === -Infinity || scratch[i] === -Infinity
        ? -Infinity : acc[i] + scratch[i];
    }
    return;
  }
  applyAtomScalar(node, refArrays, N, baseEnv, overlay, acc, addRaw);
}

function walkTruncate(ir: IRNode, value: any, refArrays: any, N: any, opts: any, acc: any, baseEnv: any, overlay: any) {
  // truncate(M, S): indicator(S) × base density. Per spec §06 this does
  // NOT normalise — density inside S equals base density; outside S
  // it's -Infinity. The consumed scalar is atom-independent, but interval
  // bounds may vary with the current parameters in refArrays or overlay.
  const parseSet = opts.parseSet;
  if (typeof parseSet !== 'function') {
    throw new Error('density: truncate requires parseSet opt');
  }
  // A set with shared bounds is a `let` (let-view.ts).
  const set: any = require('./let-view.ts').letView(ir.args[1]).top();
  // In points-batched mode the N axis indexes evaluation points: atom i scores
  // `points[i]`, so the support gate is per point. Gating every atom on the
  // first point's membership let one out-of-support first point send every
  // point to -Infinity, and one in-support first point let every out-of-support
  // point keep its density.
  const points: any = opts.pointsBatched ? (valueLib.isValue(value) ? value.data : value) : null;
  if (set.kind === 'call' && set.op === 'cartprod') {
    const rest = walkAcc(ir.args[0], value, refArrays, N, opts, acc, baseEnv, overlay);
    // §06's indicator uses the same continuous product geometry as Lebesgue.
    walkLebesgue({ kind: 'call', op: 'Lebesgue', args: [set] }, value, refArrays, N, opts, acc, baseEnv, overlay);
    return rest;
  }
  if (set.kind === 'call' && set.op === 'interval' && set.args?.length === 2) {
    const rest = walkAcc(ir.args[0], value, refArrays, N, opts, acc, baseEnv, overlay);
    const consumed = inferConsumedScalar(value, rest);
    if (consumed != null && points) {
      const lo = atomScalarColumn(set.args[0], refArrays, N, baseEnv, overlay);
      const hi = atomScalarColumn(set.args[1], refArrays, N, baseEnv, overlay);
      if (typeof lo === 'number' && typeof hi === 'number') {
        for (let i = 0; i < N; i++) {
          const x = points[i];
          if (!(x >= lo && x <= hi)) acc[i] = -Infinity;
        }
      } else {
        for (let i = 0; i < N; i++) {
          const x = points[i];
          if (!(x >= (typeof lo === 'number' ? lo : lo[i]) && x <= (typeof hi === 'number' ? hi : hi[i]))) acc[i] = -Infinity;
        }
      }
    } else if (consumed != null) {
      applyAtomScalar(set.args[0], refArrays, N, baseEnv, overlay, acc,
        (a: Float64Array, i: number, lo: number) => { if (!(consumed >= lo)) a[i] = -Infinity; });
      applyAtomScalar(set.args[1], refArrays, N, baseEnv, overlay, acc,
        (a: Float64Array, i: number, hi: number) => { if (!(consumed <= hi)) a[i] = -Infinity; });
    }
    return rest;
  }
  const setDescr = parseSet(set);
  // Unreducible set IR (dynamic / per-atom bounds): scoring while IGNORING
  // the support restriction would return the un-truncated density for
  // out-of-support points — silent-wrong (audit Phase 6, inSet(null)→throw).
  // Fail loud instead; supported forms are named sets + intervals with
  // literal or session-env-resolvable bounds.
  if (setDescr == null) {
    throw new Error('density: truncate set could not be resolved to a '
      + 'structural descriptor (op \''
      + (ir.args[1] && (ir.args[1] as any).op) + '\') — dynamic / per-atom '
      + 'set bounds are not supported in density evaluation');
  }
  const rest = walkAcc(ir.args[0], value, refArrays, N, opts, acc, baseEnv, overlay);
  if (setDescr.kind === 'vectorset') {
    if (points) {
      const n = setDescr.n;
      const rows = valueLib.isValue(value);
      for (let i = 0; i < N; i++) {
        const point = rows ? valueLib._sliceRow(value, i) : points[i];
        // A point of exactly the set's length is its own head: no slice needed.
        const head = point.length === n ? point : consumeVector(point, n).head;
        if (!samplerLib.inVectorSet(head, setDescr.set)) acc[i] = -Infinity;
      }
      return rest;
    }
    const { head } = consumeVector(value, setDescr.n);
    if (!samplerLib.inVectorSet(head, setDescr.set)) for (let i = 0; i < N; i++) acc[i] = -Infinity;
    return rest;
  }
  // `cartpow(S, n)` reaches here as its element set S (parseSetIR), but the
  // variate it restricts is the whole array: every coordinate must lie in S, not
  // only the first.
  if (set.kind === 'call' && set.op === 'cartpow') {
    if (points) {
      const rows = valueLib.isValue(value);
      for (let i = 0; i < N; i++) {
        if (!allInSet(rows ? valueLib._sliceRow(value, i) : points[i], setDescr)) acc[i] = -Infinity;
      }
      return rest;
    }
    const consumedLen = _consumedLen(value, rest);
    const src = valueLib.isValue(value) ? value.data : value;
    for (let j = 0; j < consumedLen; j++) {
      if (!inSet(+src[j], setDescr)) {
        for (let i = 0; i < N; i++) acc[i] = -Infinity;
        break;
      }
    }
    return rest;
  }
  const consumed = inferConsumedScalar(value, rest);
  if (consumed != null) {
    for (let i = 0; i < N; i++) {
      if (!inSet(points ? points[i] : consumed, setDescr)) acc[i] = -Infinity;
    }
  }
  return rest;
}

// True when every scalar of `point` (a number, array, typed array, Value or any
// nesting of them) lies in the set.
function allInSet(point: any, setDescr: any): boolean {
  if (typeof point === 'number') return inSet(point, setDescr);
  const items = valueLib.isValue(point) ? point.data : point;
  for (let j = 0; j < items.length; j++) {
    if (!allInSet(items[j], setDescr)) return false;
  }
  return true;
}

function walkNormalize(ir: IRNode, value: any, refArrays: any, N: any, opts: any, acc: any, baseEnv: any, overlay: any) {
  // normalize(base) = base / totalmass(base); density shifts by −log Z.
  // A normalize node should not normally reach the worker: the expansion
  // lowers the closed-form-Z case to logweighted(−logZ, inner) directly,
  // and the non-closed-form case carries a massFrom spec the materialiser
  // resolves to the same logweighted form pre-scoring (audit M3,
  // mat-density.resolveNormalizeMasses). An UNRESOLVED massFrom here
  // means a scoring path skipped that resolution — scoring with a silent
  // 0 shift would be the unnormalized density, so fail loud instead.
  if ((ir as any).massFrom) {
    throw new Error('density: normalize with unresolved totalmass'
      + ' (massFrom "' + (ir as any).massFrom.ref + '") reached the worker —'
      + ' the scoring path must resolve it via resolveNormalizeMasses');
  }
  // Bare normalize(truncate(base, S)): every OTHER scoring path rewrites
  // this to logweighted(−logZ, truncate(...)) on the main thread before
  // the worker sees it (mat-density.resolveTruncateNormalizers). The one
  // path that bypasses that pre-pass is the per-cell kernel-broadcast walk
  // (walkKernelBroadcastMeasureKernel scores a fresh N=1 sub-walk of the
  // RAW functionof body per row) — a bare normalize(truncate(...)) there
  // would otherwise fall through to the "Z treated as 1" case below and
  // silently drop the per-row truncation normalizer.
  // Resolve Z = M(S) from the current atom, including observed record fields
  // in overlay. Refuse an unresolved normalizer instead of dropping it.
  const inner: any = ir.args && ir.args[0];
  if (inner?.kind === 'ref') {
    const resolved = opts.resolveMeasureRef?.(inner.name);
    if (!resolved) throw new Error('density: normalize requires a resolved base measure');
    // Fixed evaluation can precede the materialiser's canonical expansion.
    // A named base still needs its own mass; it is not implicitly normalized.
    return walkNormalize({ ...ir, args: [resolved] }, value, refArrays, N, opts, acc, baseEnv, overlay);
  }
  // Z has to be known: a silent Z = 1 scores M's density, not M / Z's.
  const base = inlineMeasureRefs(inner, opts);
  const ordered = require('./tilt.ts').orderedTruncation(base);
  if (ordered) return walkTilt(ordered, value, refArrays, N, opts, acc, baseEnv, overlay);
  if (!addNormalizerShift(base, refArrays, N, opts, acc, baseEnv, overlay)) {
    throw unresolvedNormalizerError(ir, inner);
  }
  return walkAcc(ir.args[0], value, refArrays, N, opts, acc, baseEnv, overlay);
}

function unresolvedNormalizerError(ir: any, inner: any): Error {
  const at = ir.loc ? ' at ' + (ir.loc.start.line + 1) + ':' + (ir.loc.start.col + 1) : '';
  const base = inner.op ?? inner.target?.name;
  const err: any = new Error('density: normalize(' + base + ')' + at + ' — its total mass Z is not known '
    + 'here, so the normalised density (M / Z, spec §06 normalize) cannot be scored; dropping Z would '
    + 'score M itself. Z is resolved for a probability leaf, a weighted / truncated / iid / joint / '
    + 'record / pushfwd / locscale / superpose / select measure built from them, and a literal mass.');
  // A property of the model, not of a proposal: the MCMC scorers must not swallow it as -Infinity.
  err.modelRefusal = true;
  return err;
}

// The measure-valued operands of the ops that build a measure from measures:
// `get` lists them, `set` rebuilds the node around replacements.
interface MeasureOperands { get: (ir: any) => any[]; set: (ir: any, list: any[]) => any }
const operandAt = (index: number): MeasureOperands => ({
  get: (ir) => [ir.args[index]],
  set: (ir, [m]) => ({ ...ir, args: ir.args.map((a: any, i: number) => (i === index ? m : a)) }),
});
const allArgs: MeasureOperands = { get: (ir) => ir.args, set: (ir, list) => ({ ...ir, args: list }) };
const partsOfJoint: MeasureOperands = {
  get: (ir) => (Array.isArray(ir.fields) ? ir.fields.map((f: any) => f.value) : ir.args),
  set: (ir, list) => (Array.isArray(ir.fields)
    ? { ...ir, fields: ir.fields.map((f: any, i: number) => ({ ...f, value: list[i] })) }
    : { ...ir, args: list }),
};
const OP_MEASURE_OPERANDS = new Map<string, MeasureOperands>(Object.entries({
  weighted: operandAt(1), logweighted: operandAt(1), pushfwd: operandAt(1),
  truncate: operandAt(0), iid: operandAt(0), locscale: operandAt(0),
  relabel: operandAt(0), draw: operandAt(0), lawof: operandAt(0),
  superpose: allArgs, joint: partsOfJoint, record: partsOfJoint,
  select: { get: (ir: any) => ir.branches, set: (ir: any, list: any[]) => ({ ...ir, branches: list }) },
}));

// Replaces the named measure operands of a measure-building chain with their
// definitions, so the closed-form mass lookups below see the leaf instead of a
// lifted `__anon` binding. Value operands (the weight, the set, the size) stay
// as written.
function inlineMeasureRefs(ir: any, opts: any): any {
  if (ir?.kind === 'ref' && ir.ns === 'self') {
    const resolved = opts.resolveMeasureRef?.(ir.name);
    return resolved ? inlineMeasureRefs(resolved, opts) : ir;
  }
  const operands = OP_MEASURE_OPERANDS.get(ir?.op);
  if (!operands) return ir;
  const before = operands.get(ir);
  const after = before.map((m: any) => inlineMeasureRefs(m, opts));
  return after.every((m: any, i: number) => m === before[i]) ? ir : operands.set(ir, after);
}

// Distributions of this engine that are NOT probability measures: spec §09
// "ContinuedPoisson is not normalized".
const NON_PROBABILITY_LEAVES = new Set(['ContinuedPoisson']);
// Walker-handled multivariate / point-process leaves; all probability measures.
const PROBABILITY_WALKER_LEAVES = new Set(['MvNormal', 'Dirichlet', 'Multinomial',
  'BinnedPoissonProcess', 'PoissonProcess', 'Wishart', 'InverseWishart', 'LKJ', 'LKJCholesky',
  ...require('./regression.ts').NAMES]);

function isProbabilityLeaf(ir: any): boolean {
  const name = ir.op;
  if (NON_PROBABILITY_LEAVES.has(name)) return false;
  return PROBABILITY_WALKER_LEAVES.has(name) || (!(OP_HANDLERS as any)[name] && samplerLib.isKnownDistribution(name));
}

// Adds the `-log Z` shift of `normalize(inner)` to acc and returns true, or
// returns true with no shift when Z is exactly 1, or returns false when Z is
// not known. Every part of a joint / record / iid / pushfwd / ... must resolve.
function addNormalizerShift(inner: any, refArrays: any, N: any, opts: any, acc: any, baseEnv: any, overlay: any): boolean {
  if (inner?.kind !== 'call') return false;
  const { logTotalMassExpr } = require('./normalize-mass.ts');
  const part = (m: any, into: any) => addNormalizerShift(m, refArrays, N, opts, into, baseEnv, overlay);
  const shiftBy = (logMass: any) => applyAtomScalar({ kind: 'call', op: 'neg', args: [logMass] },
    refArrays, N, baseEnv, overlay, acc, addNormalizeShift);
  switch (inner.op) {
    case 'iid': {
      // Z(iid(M, n)) = Z(M)^n, so the shift is n copies of one copy's shift.
      const copy = new Float64Array(N);
      if (!part(inner.args[0], copy)) return false;
      const total = iidCopyCount(samplerLib.evaluateExpr(inner.args[1], baseEnv));
      for (let i = 0; i < N; i++) if (copy[i] !== 0) acc[i] += total * copy[i];
      return true;
    }
    case 'joint': case 'record':
      // The independent product: Z is the product of the parts' masses.
      return OP_MEASURE_OPERANDS.get(inner.op)!.get(inner).every((m: any) => part(m, acc));
    case 'pushfwd': case 'locscale': case 'relabel': case 'draw': case 'lawof':
      // Coordinates and labels change; total mass does not (§06).
      return part(OP_MEASURE_OPERANDS.get(inner.op)!.get(inner)[0], acc);
    case 'normalize':
      return true;
    case 'weighted': case 'logweighted': {
      const weight = inner.args?.[0];
      // A function-of-variate weight needs the integral, which only the
      // main-thread resolver computes.
      if (!weight || (weight.kind === 'call' && weight.op === 'functionof')) return false;
      if (!part(inner.args[1], acc)) return false;
      shiftBy(inner.op === 'weighted' ? { kind: 'call', op: 'log', args: [weight] } : weight);
      return true;
    }
    case 'truncate': {
      const logMass = logTotalMassExpr(inner);
      if (logMass != null) { shiftBy(logMass); return true; }
      const refs = Object.keys(refArrays || {}).filter(name =>
        !(overlay && name in overlay) && _exprUsesAny(inner, [name]));
      const accessors = refs.map(name => _refAtomAccessor(refArrays[name]));
      const env = Object.assign({}, baseEnv, overlay);
      for (let i = 0; i < (refs.length ? N : 1); i++) {
        for (let j = 0; j < refs.length; j++) env[refs[j]] = accessors[j](i);
        const shift = tryResolveTruncateNormalizerShift(inner, opts, env, null);
        if (shift == null) throw require('./limitations.ts').engineLimitation(
          'the conditional truncated normalizer', 'density', 'no proved integral covers this measure at the current parameters (spec §06)');
        if (refs.length) acc[i] += shift;
        else for (let j = 0; j < N; j++) acc[j] += shift;
      }
      return true;
    }
    case 'superpose': case 'select': {
      // §06's recommended mixture spelling is normalize(superpose(weighted(w1, M1), ...)):
      // Z = sum of the weights times the component masses. The unnormalised-yield
      // spelling normalize(superpose(weighted(nu_B, bkg), weighted(nu_S, sig))) must
      // score log(nu_B + nu_S) lower, not as if the weights summed to one.
      const shift = tryResolveSuperposeNormalizerShift(inner, baseEnv, overlay);
      if (shift != null) {
        for (let i = 0; i < N; i++) acc[i] += shift;
        return true;
      }
      const logMass = logTotalMassExpr(inner);
      if (logMass == null) return false;
      shiftBy(logMass);
      return true;
    }
    default:
      return isProbabilityLeaf(inner);
  }
}

// Resolves every normalizer of a measure held constant over a batch of points
// ONCE, rewriting `normalize(M)` to `logweighted(-log Z, M)` (the form the
// main-thread expansion emits), so the per-point walk does not recompute Z for
// every point. A normalizer whose Z is not resolved here is left for the walker,
// which refuses it.
function hoistNormalizers(measure: any, opts: any, env: any, varying: string[]): any {
  const resolved = inlineMeasureRefs(measure, opts);
  // A measure built from the broadcast's own parameter (`score(rate) = logdensityof(M(rate), x)`)
  // has a Z per point.
  if (mentionsAny(resolved, varying)) return measure;
  const rewrite = (node: any): any => {
    if (node?.kind !== 'call') return node;
    if (node.op === 'normalize' && !node.massFrom) {
      const inner = rewrite(inlineMeasureRefs(node.args[0], opts));
      const shift = new Float64Array(1);
      if (!addNormalizerShift(inner, null, 1, opts, shift, env, null)) return node;
      return { kind: 'call', op: 'logweighted', args: [{ kind: 'lit', value: shift[0] }, inner],
        fromNormalize: true, loc: node.loc };
    }
    const operands = OP_MEASURE_OPERANDS.get(node.op);
    if (!operands) return node;
    const before = operands.get(node);
    const after = before.map(rewrite);
    return after.every((m: any, i: number) => m === before[i]) ? node : operands.set(node, after);
  };
  return rewrite(resolved);
}

// Any reference to one of `names` anywhere inside an IR node, whatever its shape.
function mentionsAny(node: any, names: string[]): boolean {
  if (!node || typeof node !== 'object') return false;
  if (node.kind === 'ref' && names.includes(node.name)) return true;
  return Object.keys(node).some(key => key !== 'loc' && mentionsAny(node[key], names));
}

// Resolve the −log Z shift for a bare `normalize(superpose(…))` /
// `normalize(select(…))` reached worker-side (see walkNormalize above).
// Z = Σ_k w_k · totalmass(M_k), and this resolver fires ONLY when every
// term is exact: each component must be a probability measure (mass 1) and
// each weight a value expression, constant in the variate, that the worker
// env can evaluate. Returns null — "fall through", never a zero shift — for
// anything else, so no shape that scores correctly today changes.
function tryResolveSuperposeNormalizerShift(
  baseIR: any, baseEnv: any, overlay: any,
): number | null {
  const branches: any[] = baseIR.op === 'select'
    ? (Array.isArray(baseIR.branches) ? baseIR.branches : [])
    : (Array.isArray(baseIR.args) ? baseIR.args : []);
  if (branches.length === 0) return null;
  // A `select` carrying its own per-branch logweights is the discrete-
  // selector node, whose weights are a selector PRIOR rather than mixture
  // masses. Leave it alone.
  if (baseIR.op === 'select' && baseIR.logweights != null) return null;
  if (baseIR.selectorName) return null;
  const callEnv = overlay ? Object.assign({}, baseEnv, overlay) : baseEnv;
  let Z = 0;
  for (const br of branches) {
    if (!br || br.kind !== 'call') return null;
    let inner = br;
    let w = 1;
    if ((br.op === 'weighted' || br.op === 'logweighted')
        && Array.isArray(br.args) && br.args.length === 2) {
      const wIR = br.args[0];
      // A function-of-the-variate weight (§06's `weighted(f, M)` with f a
      // callable) is not a constant mass — its integral is not Σ w_k.
      if (!wIR || wIR.kind === 'call'
          && (wIR.op === 'functionof' || wIR.op === 'fn')) return null;
      let wv: any;
      try {
        wv = samplerLib.evaluateExpr(wIR, callEnv);
      } catch (_e) {
        return null;
      }
      if (typeof wv !== 'number' || !Number.isFinite(wv)) return null;
      w = br.op === 'logweighted' ? Math.exp(wv) : wv;
      if (!(w >= 0)) return null;
      inner = br.args[1];
    }
    // The component's own mass must be exactly 1, or Z is not Σ w_k. A
    // distribution leaf and a nested `normalize` are the two shapes that
    // guarantee it. `leafParamIRs` is the single owner of §04's leaf
    // binding rule, so both the positional and the keyword spelling of a
    // leaf are recognised here and a surplus keyword declines.
    if (!inner || inner.kind !== 'call') return null;
    const { leafParamIRs } = require('./leaf-params.ts');
    const isProbability = leafParamIRs(inner) != null || inner.op === 'normalize';
    if (!isProbability) return null;
    Z += w;
  }
  if (!(Z > 0) || !Number.isFinite(Z)) {
    throw new Error('density: normalize(superpose(…)) — the superposition\'s '
      + 'total mass is ' + Z + '; normalize is undefined at Z = 0 (spec §06)');
  }
  return -Math.log(Z);
}

// Resolve the −log Z shift for a bare `normalize(truncate(base, S))` reached
// worker-side (see walkNormalize above). Returns the shift (a negative-of-
// log-mass number) or null when the shape can't be resolved — callers must
// treat null as "fall through", not as a zero shift. Mirrors mat-density's
// resolveTruncateNormalizers / truncateLogMass / asScalarFactor, but
// evaluates the base's parameters from the WORKER env (baseEnv ∪ overlay)
// rather than a materialised theta point.
function tryResolveTruncateNormalizerShift(truncateIR: any, opts: any, baseEnv: any, overlay: any): number | null {
  const parseSet = opts && opts.parseSet;
  if (typeof parseSet !== 'function') return null;
  const callEnv = overlay ? Object.assign({}, baseEnv, overlay) : baseEnv;
  const setIR = require('./let-view.ts').topOf(truncateIR.args[1]);
  const setDescr = setIR?.op === 'interval' && setIR.args?.length === 2
    ? { kind: 'interval', lo: +samplerLib.evaluateExpr(setIR.args[0], callEnv),
      hi: +samplerLib.evaluateExpr(setIR.args[1], callEnv) }
    : parseSet(setIR);
  // Unrecognised set shape: not a CDF-bounds case.
  const bounds = require('./ir-shared.ts').scalarSetBounds(setDescr);
  if (!bounds) return null;
  let { lo, hi } = bounds;

  let baseIR: any = truncateIR.args[0];
  const { scalarAffinePushfwd, affinePreimage } = require('./normalize-mass.ts');
  const affine = scalarAffinePushfwd(baseIR);
  if (affine) {
    // A run-time scale picks the orientation of the preimage by its sign.
    const preimage = affinePreimage(lo, hi, +samplerLib.evaluateExpr(affine.shift, callEnv),
      +samplerLib.evaluateExpr(affine.scale, callEnv));
    if (!preimage) return null;
    [lo, hi] = preimage;
    baseIR = affine.leaf;
  }
  if (!baseIR || baseIR.kind !== 'call' || typeof baseIR.op !== 'string') return null;
  const kernelName: string = baseIR.op;
  if (!samplerLib.isKnownDistribution(kernelName)) return null; // multivariate / unknown
  const entry = samplerLib.lookupDistribution(baseIR);
  // The atoms of an affine image of a discrete law are not integers.
  if (affine && entry.discrete) return null;
  if (entry.discrete) {
    // Z is the base's mass on the atoms S contains, closed ends included.
    const dist = samplerLib.makeAnalytical(baseIR, callEnv);
    const Z = forwardCdf.discreteSetProbability((k: number) => dist.cdf(k), bounds);
    if (!(Z > 0) || !Number.isFinite(Z)) {
      throw new Error('density: normalize(truncate(' + kernelName + ', S)) — mass over the '
        + 'truncation set is 0 (Z = 0 is undefined per spec §06)');
    }
    return -Math.log(Z);
  }
  if (bounds.integer) {
    throw new Error('density: normalize(truncate(' + kernelName + ', S)) — a continuous law '
      + 'puts no mass on an integer set (Z = 0 is undefined per spec §06)');
  }
  if (lo === -Infinity && hi === Infinity) return 0;

  let positional: any[];
  try {
    positional = samplerLib.resolveParams(baseIR, entry, callEnv);
  } catch (_e) {
    return null;
  }
  const kernelInput: Record<string, any> = {};
  if (kernelName === 'Uniform') {
    kernelInput.lo = positional[0]; kernelInput.hi = positional[1];
  } else {
    for (let i = 0; i < entry.params.length; i++) kernelInput[entry.params[i]] = positional[i];
  }

  const logZ = forwardCdf.logIntervalProbability(kernelName, kernelInput, lo, hi);
  if (!Number.isFinite(logZ)) {
    throw new Error('density: normalize(truncate(' + kernelName + ', S)) — mass over the '
      + 'truncation set is 0 (Z = 0 is undefined per spec §06)');
  }
  return -logZ;
}

const scalarJointPlans = new WeakMap<object, any>();

/** Compile the argument expressions of a positional joint of scalar leaves.
 *  §06 markovchain lowers to exactly this shape. Keep parameter binding and
 *  density maths in their existing owners; composite leaves keep the walker. */
function scalarJointPlan(ir: any): any {
  if (scalarJointPlans.has(ir)) return scalarJointPlans.get(ir);
  const leaves = ir.args;
  let plan = null;
  if (leaves.length > 1 && leaves.every((leaf: any) => leaf.kind === 'call'
      && !(OP_HANDLERS as any)[leaf.op] && samplerLib.isKnownDistribution(leaf.op) && hasScalarDensityFootprint(leaf))) {
    const entries = leaves.map((leaf: any) => samplerLib.lookupDistribution(leaf));
    // Custom resolvers may consume structural arguments such as unitinterval,
    // which are not ordinary value expressions for the compiler to evaluate.
    if (entries.every((entry: any) => !entry.customResolveParams)) {
      const args = leaves.flatMap((leaf: any) =>
        (leaf.args || []).concat(Object.values(leaf.kwargs || {})));
      plan = { entries, logpdfs: leaves.map((leaf: any) => exponentialTiltLogpdf(leaf, leaf.op)),
        body: samplerLib.compileProfileBody({ kind: 'call', op: 'vector', args }) };
    }
  }
  scalarJointPlans.set(ir, plan);
  return plan;
}

/** Sum §06 conditional densities in order with one private environment per
 *  atom. Repeated suffix and growing overlay copies otherwise cost O(n²).
 *  A new memo generation per leaf preserves changes to the threaded s{i}
 *  names, including names that also occur in a captured environment. */
function walkScalarJoint(ir: any, plan: any, value: any[] | Float64Array, refArrays: any,
    N: number, acc: Float64Array, baseEnv: any, overlay: any): any {
  const refNames = Object.keys(refArrays);
  const leaves = ir.args;
  const atoms = refNames.length === 0 ? 1 : N;
  try {
    for (let i = 0; i < atoms; i++) {
      const env = Object.assign({}, baseEnv);
      for (const name of refNames) {
        const v = refArrays[name];
        env[name] = valueLib.isValue(v) ? _atomSlice(v, i) : v[i];
      }
      if (overlay) Object.assign(env, overlay);
      env.__bodyEval = plan.body.bodyEval;
      for (let j = 0; j < leaves.length; j++) {
        plan.body.nextPoint();
        const params = samplerLib.resolveParams(leaves[j], plan.entries[j], env);
        const lp = plan.logpdfs[j](leaves[j].op, params, +value[j], env);
        // Constant atoms share parameter evaluation, but still add each term
        // separately so an enclosing accumulator keeps its rounding order.
        if (atoms === N) acc[i] += lp;
        else for (let k = 0; k < N; k++) acc[k] += lp;
        env['s' + j] = value[j];
      }
    }
  } finally {
    plan.body.clearMemo();
  }
  return value.length === leaves.length ? null : value.slice(leaves.length);
}

const WHOLE_FIELD = Symbol('whole field variate');

function walkJointFieldsOrPositional(ir: IRNode, value: any, refArrays: any, N: any, opts: any, acc: any, baseEnv: any, overlay: any) {
  // record / kwarg-joint: ir.fields = [{name, value: subIR, source?}, …].
  // Consume named fields in declared order. Thread source identities and
  // explicit chain inputs through the overlay, so references to them see
  // the observed value even when refArrays also has an
  // entry under that name (e.g. matLogdensityof passes per-atom prior
  // samples under the same binding names that the observation pins).
  if (Array.isArray(ir.fields)) {
    const fields = ir.fields;
    let cur = value;
    let curOverlay = overlay;
    const observedSources = new Set(fields.map((f: any) => f.source).filter(Boolean));
    // A retained record observes ALL its source nodes simultaneously (§04
    // lawof). Its display order need not be the trace's dependency order:
    // bind every observed source before any conditional density reads it.
    // Field labels may differ from source names.
    if (isRecordValue(value) && observedSources.size) {
      curOverlay = { ...overlay };
      for (const f of fields) {
        if (f.source && Object.prototype.hasOwnProperty.call(value, f.name)) {
          curOverlay[f.source] = value[f.name];
        }
      }
    }
    for (let i = 0; i < fields.length; i++) {
      const f = fields[i];
      const { head, rest: outerRest } = consumeField(cur, f.name);
      const fieldOpts = f.value?.op === 'pushfwd' ? { ...opts, [WHOLE_FIELD]: true } : opts;
      const innerRest = walkAcc(f.value, head, refArrays, N, fieldOpts, acc, baseEnv, curOverlay);
      if (!isEmptyRest(innerRest)) {
        throw new Error('density: field \'' + f.name
          + '\' did not fully consume its value');
      }
      cur = outerRest;
      if (i + 1 < fields.length) {
        // Copy-on-first-write: don't entangle the caller's overlay
        // across sibling joint walks.
        curOverlay = curOverlay ? Object.assign({}, curOverlay) : {};
        // Only chain steps bind labels. Ordinary joint factors bind no sibling names.
        if (ir.selfThreaded?.includes(f.name) && !observedSources.has(f.name)) curOverlay[f.name] = head;
        if (f.source) curOverlay[f.source] = head;
        // #311 dependent-threaded hierarchical record/joint: `f.threadAs`
        // (set by derivations.ts's `_recognizeDiagonalPushforwardFields`
        // for a transformed field) names this field's ancestor's OWN real
        // binding — thread its OBSERVED inverse image `t^{-1}(head)` under
        // that name too, so a later sibling field whose law self-refs the
        // ancestor DIRECTLY (unmodified IR — e.g. `Normal(a, 1)` literally
        // reads `a`) resolves it to the observed value instead of falling
        // through to refArrays/baseEnv. Only the atom-independent bijection
        // form is supported here (mirrors walkPushfwd's own `needsPerAtom`
        // gate) — a per-atom bijection parameter would need a per-atom
        // overlay, which this single-observation joint walk doesn't carry.
        if (f.threadAs) {
          // Outside the transformed prior's support its conditional laws may
          // have undefined parameters. Consume their fields without scoring.
          if (acc[0] === -Infinity && acc.every((x: number) => x === -Infinity)) {
            for (const remaining of fields.slice(i + 1)) cur = consumeField(cur, remaining.name).rest;
            return cur;
          }
          const bij = f.value && f.value.bijection;
          if (!bij) {
            throw new Error("density: record-field pushforward ancestor '" + f.threadAs
              + "' has threadAs but no bijection metadata (producer bug)");
          }
          const refNames = Object.keys(refArrays || {});
          if (refNames.length > 0 && _bijBodyRefsAny(bij.fInv.body, refArrays)) {
            throw new Error("density: record-field pushforward ancestor '" + f.threadAs
              + "' needs a per-atom bijection inverse to thread into a dependent "
              + 'sibling — not supported (single-observation dependent joint only)');
          }
          curOverlay[f.threadAs] = _pushfwdInverseAtomIndependent(bij, head, baseEnv, curOverlay);
        }
      }
    }
    return cur;
  }
  // Positional joint: args = [M1, M2, ...]. Independent components
  // (`joint(M1,M2)`) ignore each other's values. Dependent positional
  // jointchain (`jointchain(M, K)` → `joint([base, K-body refing s0])`)
  // needs the consumed scalar of component i threaded under the
  // synthetic name `s{i}` so a later component's kernel-body ref
  // resolves to the OBSERVED value — exactly the `fields`/`source`
  // overlay mechanism, positionally. Threading extra `s{i}` keys is
  // inert for independent joints (they never ref them).
  if (Array.isArray(ir.args)) {
    // A fully consumed dense real vector can lend its storage to the same
    // scalar plan. Prefix Values retain the walker's shaped remainder.
    const scalarValues = valueLib.isValue(value)
      && value.shape.length === 1 && value.shape[0] === ir.args.length
      && value.data.length === value.shape[0] && !value.im && valueLib.isDenseStruct(value)
      ? value.data : value;
    const plan = getOptimization('density.scalarJoint')
      && (scalarValues !== value || Array.isArray(value) && value.length >= ir.args.length)
      && !opts.pointsBatched ? scalarJointPlan(ir) : null;
    if (plan) return walkScalarJoint(ir, plan, scalarValues, refArrays, N, acc, baseEnv, overlay);
    let cur = value;
    let curOverlay = overlay;
    for (let i = 0; i < ir.args.length; i++) {
      const before = cur;
      cur = walkAcc(ir.args[i], before, refArrays, N, opts, acc, baseEnv,
        curOverlay);
      if (i + 1 < ir.args.length && (Array.isArray(before)
          || valueLib.isValue(before) && before.shape.length === 1)) {
        if (_consumedLen(before, cur) === 1) {     // consumed one scalar
          curOverlay = curOverlay ? Object.assign({}, curOverlay) : {};
          curOverlay['s' + i] = valueLib.isValue(before) ? valueLib._sliceRow(before, 0) : before[0];
        }
      }
    }
    return cur;
  }
  throw new Error('density: joint with neither fields nor args');
}

const scalarPoints = new WeakMap<object, boolean>();

// Conservative footprint proof: only scalar leaves and wrappers that preserve
// their scalar variate. Unknown, reified and array-valued forms keep the walker.
function hasScalarDensityFootprint(ir: any): boolean {
  if (!ir || ir.kind !== 'call') return false;
  if (ir.op === 'Uniform') return !require('./reference-support.ts').usesStructuredSupport(ir);
  if (ir.op === 'Dirac') {
    // All scalar fast paths, including iid and mixtures, must establish
    // the kernel's reference before scoring a realised point.
    const known = scalarPoints.get(ir);
    if (known !== undefined) return known;
    refs.describe(ir);
    const t = densityPrims.diracAtomType(ir);
    const scalar = t?.kind === 'scalar' && ['real', 'integer', 'boolean'].includes(t.prim);
    scalarPoints.set(ir, scalar);
    return scalar;
  }
  if (!(OP_HANDLERS as any)[ir.op]) return samplerLib.isKnownDistribution(ir.op);
  const args = ir.args || [];
  if ((ir.op === 'weighted' || ir.op === 'logweighted') && args.length === 2) {
    // Leave variate-function binding on its existing consume/rest path.
    if (args[0]?.kind === 'call' && args[0].op === 'functionof') return false;
    return hasScalarDensityFootprint(args[1]);
  }
  if (ir.op === 'normalize' || ir.op === 'truncate') return hasScalarDensityFootprint(args[0]);
  const branches = ir.op === 'superpose' ? args
    : ir.op === 'select' && !ir.selectorName ? ir.branches : null;
  return Array.isArray(branches) && branches.length > 0 && branches.every(hasScalarDensityFootprint);
}

function walkIid(ir: IRNode, value: any, refArrays: any, N: any, opts: any, acc: any, baseEnv: any, overlay: any) {
  // iid(M, size): prod(size) copies of M's footprint. Size is
  // atom-independent — a value-position expression typically of
  // fixed phase, per spec §06 a positive integer (1-D length) or a
  // vector of positive integers (multi-axis shape). We evaluate
  // against baseEnv (no per-atom or overlay coverage); if a user
  // pattern needs per-atom sizes, ragged storage would be a
  // separate refactor.
  const args = ir.args || [];
  if (args.length !== 2) throw new Error('density: iid expected 2 args, got ' + args.length);
  const sizeVal: any = samplerLib.evaluateExpr(args[1], baseEnv);
  const total = iidCopyCount(sizeVal);
  if (total < 0) throw new Error('density: iid size negative: ' + total);
  if (valueLib.isValue(value) && typeof sizeVal !== 'number') {
    const axes = Array.from(valueLib.isValue(sizeVal) ? sizeVal.data : sizeVal) as number[];
    if (axes.length > 1) {
      if (valueLib.outerRankOf(value) !== axes.length
          || axes.some((dim, i) => value.shape[i] !== dim)) {
        throw new Error('density: iid shape [' + axes.join(',')
          + '] does not match observation shape [' + value.shape.join(',') + ']');
      }
      // Collapse only the iid axes. An array-valued base keeps its inner
      // shape and is consumed one whole value at a time by the path below.
      const dense = valueLib._logicalDense(value);
      value = valueLib.batchOf({ ...dense, shape: [total, ...dense.shape.slice(axes.length)] }, []);
    }
  }
  const leaf = args[0];
  // §06 iid repeats one measure at a fixed parameter point. Only its
  // observations change. Never share a resolved reference across calls,
  // kernel frames, or the distinct branches nested under the repeated law.
  if (total > 1) {
    let law = leaf;
    while (law.op === 'weighted' || law.op === 'logweighted') law = law.args[1];
    if (law.op === 'select' || law.op === 'superpose' || law.op === 'pushfwd' || law.op === 'locscale')
      opts = { ...opts, repeated: { law, branches: law.branches ?? law.args, baseEnv, overlay, refArrays } };
  }
  // G1 (spec §06 iid + §03 tables): a record-valued M observed as a TABLE —
  // one row-record per copy. Reuse value.ts tableRow (the single source of
  // truth for row extraction; recurses into table-valued columns) and feed
  // each row through the normal dispatch so M's record/joint walker consumes
  // it. Do NOT resolve the row through refArrays/getMeasure — the per-row
  // record IS the observed value (a measure-algebra scar zone). There is
  // no downstream consumer of "the rest of a table", so a row count that
  // doesn't match `total` is fail-loud (trailing rows would be silently
  // unscored data).
  if (value && value.__table__ === true) {
    const rows = value.nrows;
    if (rows !== total) {
      throw new Error('density: iid over a record variate wants ' + total
        + ' rows, table has ' + rows);
    }
    for (let i = 0; i < total; i++) {
      const row = valueLib.tableRow(value, i);
      const innerRest = walkAcc(args[0], row, refArrays, N, opts, acc, baseEnv, overlay);
      if (!isEmptyRest(innerRest)) {
        throw new Error('density: iid row ' + i
          + ' did not fully consume its record');
      }
    }
    return null;
  }
  // Two value shapes reach an iid plate (spec §06 `iid(M, size)` =
  // M^⊗N over arrays of M's footprint):
  //
  //   (a) M's footprint is a SCALAR (the common `iid(Normal, n)`): the
  //       value is a flat scalar stream and each copy consumes one
  //       entry from its head, threading `rest` — the historical path.
  //
  //   (b) M's footprint is itself a VECTOR/array (e.g.
  //       `iid(Normal.(mu, sigma), L)` — a stochastic kernel-broadcast,
  //       or `iid(MvNormal(…), L)`): the variate type is `array(L) of
  //       array(D)` (per the type checker), so the value is a NESTED
  //       collection of L sub-values. A flat head-consume would slice L
  //       sub-rows where the base wants D scalars from ONE row, so peel
  //       exactly one sub-value per copy and require the base to consume
  //       it fully. (The scalar path's element is a number, which the
  //       base leaf consumes whole — so this branch is correct there too,
  //       but we keep the rest-threading path for it untouched to avoid
  //       disturbing the many flat-iid callers.)
  // Complex scalar cells also need the whole-value path to retain both planes.
  const nestedValue = valueLib.isValue(value)
    && ((value.shape.length > 1 && valueLib.outerRankOf(value) === 1)
        || (value.shape.length === 1 && valueLib.isComplexValue(value)));
  const nestedFootprint = nestedValue || Array.isArray(value) && value.length > 0
    && value.every((el: any) =>
      Array.isArray(el) || valueLib.isValue(el)
      || (el && el.BYTES_PER_ELEMENT && typeof el.length === 'number'));
  if (nestedFootprint) {
    const length = nestedValue ? value.shape[0] : value.length;
    if (length < total) {
      throw new Error('density: iid wants ' + total + ' sub-values, only '
        + length + ' available');
    }
    for (let i = 0; i < total; i++) {
      const point = nestedValue ? valueLib._sliceRow(value, i) : value[i];
      const innerRest = walkAcc(args[0], point, refArrays, N, opts, acc, baseEnv, overlay);
      if (!isEmptyRest(innerRest)) {
        throw new Error('density: iid element ' + i
          + ' did not fully consume its sub-value');
      }
    }
    if (length === total) return null;
    return nestedValue ? { ...value, shape: [length - total, ...value.shape.slice(1)],
      data: value.data.subarray(total * value.data.length / length),
      ...(value.im ? { im: value.im.subarray(total * value.data.length / length) } : {}) } : value.slice(total);
  }
  // §06 iid density is the ordered sum of the leaf log-densities. Resolve
  // its parameters once per atom, not per observation, and consume the
  // vector once instead of repeatedly copying its shrinking suffix.
  // Other footprints and points-batched calls retain the general walker.
  const length = valueLib.isValue(value)
    ? (value.shape.length === 1 ? value.shape[0] : 0) : value?.length;
  if (total > 1 && length >= total && !opts.pointsBatched
      && getOptimization('density.scalarMixture')) {
    const plan = scalarMixturePlan(leaf);
    if (plan && plan.size === 1 && scalarMixtureValue(value)) {
      return walkScalarMixture(plan, value, refArrays, N, opts, acc, baseEnv, overlay, total);
    }
  }
  if (total > 1 && length >= total && !opts.pointsBatched && getOptimization('density.iidLeaf')) {
    const affine = leaf.op === 'locscale' || (leaf.op === 'pushfwd' && leaf.bijection?.derived)
      ? require('./normalize-mass.ts').scalarAffinePushfwd(leaf) : undefined;
    const base = affine?.leaf ?? leaf;
    if (base.kind === 'call' && !OP_HANDLERS[base.op as keyof typeof OP_HANDLERS]
        && samplerLib.isKnownDistribution(base.op) && hasScalarDensityFootprint(base)
        && (!affine || refs.describe(base) === refs.line)) {
      return walkLeaf(base, value, refArrays, N, opts, acc, baseEnv, overlay, total, affine);
    }
  }
  if (total > 1 && length >= total && !opts.pointsBatched
      && getOptimization('density.iidScalar') && hasScalarDensityFootprint(leaf)) {
    const { head, rest } = consumeVector(value, total);
    for (let j = 0; j < total; j++) {
      // Keep every composite operation and addition in its original order.
      walkAcc(leaf, head[j], refArrays, N, opts, acc, baseEnv, overlay);
    }
    return rest;
  }
  // An iid plate shares one parameter frame. Validate its weight and
  // evaluate its log mass once, but add the shift in observation order.
  const normalized = total > 1 && leaf.op === 'logweighted' && leaf.fromNormalize;
  const inner = normalized ? leaf.args[1] : leaf;
  if (total > 1 && (inner.op === 'weighted' || inner.op === 'logweighted')
      && inner.args[0]?.op === 'functionof') {
    require('./normalize-mass.ts').checkWeightSupport(inner, undefined, { refArrays, N, baseEnv, overlay });
    opts = { ...opts, checkedWeight: inner };
  }
  const shift = normalized ? atomScalarColumn(leaf.args[0], refArrays, N, baseEnv, overlay) : null;
  let cur = value;
  for (let i = 0; i < total; i++) {
    cur = walkAcc(inner, cur, refArrays, N, opts, acc, baseEnv, overlay);
    if (shift != null) {
      for (let j = 0; j < N; j++) addNormalizeShift(acc, j, typeof shift === 'number' ? shift : shift[j]);
    }
  }
  return cur;
}

// Copies in an iid plate: a positive integer, or the product of a shape vector.
function iidCopyCount(sizeVal: any): number {
  let total = 0;
  if (typeof sizeVal === 'number') {
    total = sizeVal | 0;
  } else if (sizeVal && typeof sizeVal === 'object') {
    let arr: any = sizeVal;
    if (arr.shape && arr.data) arr = arr.data;
    if (arr.BYTES_PER_ELEMENT && typeof arr.length === 'number') {
      total = 1;
      for (let i = 0; i < arr.length; i++) total *= (arr[i] | 0);
    } else if (Array.isArray(arr)) {
      total = 1;
      for (let i = 0; i < arr.length; i++) total *= (arr[i] | 0);
    }
  }
  return total;
}

function walkJointchainStub() {
  // jointchain isn't a derivation-level shape that ever reaches density
  // — orchestrator.expandMeasureIR canonicalises jointchain into
  // `record` (or `joint`-fields) IR before density sees it. Left as a
  // loud error so a future regression here surfaces immediately.
  throw new Error('density: jointchain should have been canonicalised to '
    + 'record/joint by expandMeasureIR before reaching density');
}

// True if the IR expression `body` references any name present in
// `refArrays` (per-atom kernel inputs). ns-agnostic — `evaluateExpr`'s
// resolveRef keys the env by bare name regardless of namespace. Walks
// args/kwargs of the bijection-body expression tree (calls/binops);
// bijection bodies are flat expressions, no nested measure scopes.
function _bijBodyRefsAny(body: any, refArrays: any): boolean {
  if (body == null || typeof body !== 'object') return false;
  if (body.kind === 'ref' && body.name != null
      && Object.prototype.hasOwnProperty.call(refArrays, body.name)) return true;
  if (Array.isArray(body.args)) {
    for (const a of body.args) if (_bijBodyRefsAny(a, refArrays)) return true;
  }
  // Defensive kwargs recursion: bijection bodies are flat deterministic
  // transforms (binops / positional calls), so a kwarg-bearing sub-node does
  // not arise in practice; mirrors the covered args recursion above.
  /* c8 ignore start */
  if (body.kwargs) {
    for (const k of Object.keys(body.kwargs)) if (_bijBodyRefsAny(body.kwargs[k], refArrays)) return true;
  }
  /* c8 ignore stop */
  return false;
}

// Atom-independent bijection inverse `x = f_inv(y)`, evaluated against
// baseEnv ∪ overlay (overlay wins — the standard env-precedence order,
// see walkAcc's doc comment). Shared by walkPushfwd's atom-independent
// fast path and (#311) walkJointFieldsOrPositional's dependent-ancestor
// threading — the SAME computation, whether the caller then recurses
// into the base measure at x (walkPushfwd) or threads x into the overlay
// for a sibling field's law to consume (the hierarchical record case).
function _pushfwdInverseAtomIndependent(bij: any, y: any, baseEnv: any, overlay: any): any {
  const finvEnv = Object.assign({}, baseEnv);
  if (overlay) Object.assign(finvEnv, overlay);
  finvEnv[bij.fInv.paramName] = y;
  return pushfwdPreimage(y, samplerLib.evaluateExpr(bij.fInv.body, finvEnv));
}

// A bijection maps its variate space onto itself (§06), so f_inv(y) has the
// shape of y: a scalar for a scalar variate, a dense array otherwise.
function pushfwdPreimage(y: any, x: any): any {
  // A pushforward may change the variate space (§04 relabel maps reals onto
  // records), so a record preimage is the base's variate; the base walk checks
  // its structure.
  if (isRecordValue(x)) return x;
  if (!valueLib.isValue(y)) {
    if (typeof x === 'number') return x;
    if (valueLib.isValue(x) && x.shape.length === 0) {
      // The whole-map LADJ of a broadcast sums over cells, and §07 gives
      // `sum` no scalar, so a dotted map over a scalar base has none.
      throw new Error('density: pushfwd over a scalar base needs an undotted '
        + 'forward map: a dotted operator or f.(x) broadcasts over arrays (§04), '
        + 'so write fn(_ * a) for fn(_ .* a)');
    }
    throw new Error('density: unsupported inverse: cannot match the result to the scalar observation');
  }
  const value = Array.isArray(x) ? valueLib.asValue(x) : x;
  if (!valueLib.isValue(value) || value.data.length !== y.data.length) {
    throw new Error('density: pushfwd f_inv must return a variate of shape ['
      + y.shape.join(',') + ']');
  }
  const dense = valueLib._logicalDense(value);
  return valueLib.isNestedVectorValue(y) ? valueLib.batchOf(dense, []) : dense;
}

// Array variate shape of a pushforward base, or null for a scalar or an
// unproven footprint (the scalar consume path keeps those).
function arrayVariateShape(ir: any, env: any): number[] | null {
  if (!ir || ir.kind !== 'call') return null;
  const args = ir.args || [];
  switch (ir.op) {
    case 'broadcast': {
      // A vector-valued cell or a shape-changing map can have a different
      // output footprint. Leave those to the whole-field path.
      if (!samplerLib.isKnownDistribution(args[0]?.name)
          && !(args[0]?.op === 'functionof' && hasScalarDensityFootprint(args[0].body))) return null;
      // §04 A product of scalar laws occupies all outer collection axes.
      // Resolve singleton expansion as in walkBroadcast before inverting it.
      const inputs = [...args.slice(1), ...Object.values(ir.kwargs || {})];
      const { axes } = bcAxes.resolveBroadcastAxes(inputs.map((arg, i) => ({
        name: String(i), collectionAxes: bcAxes.cellAccessor(samplerLib.evaluateExpr(arg, env), false, 1).axes,
      })));
      return axes.length ? axes : null;
    }
    case 'iid': {
      const size: any = samplerLib.evaluateExpr(args[1], env);
      const axes = typeof size === 'number' ? [size | 0]
        : Array.from(valueLib.isValue(size) ? size.data : size, (n: any) => n | 0);
      if (hasScalarDensityFootprint(args[0])) return axes;
      const inner = arrayVariateShape(args[0], env);
      return inner ? [...axes, ...inner] : null;
    }
    case 'joint':
      if (ir.fields) return null;
      {
        let n = 0;
        for (const part of args) {
          if (hasScalarDensityFootprint(part)) { n++; continue; }
          const shape = arrayVariateShape(part, env);
          if (!shape || shape.length !== 1) return null;
          n += shape[0];
        }
        return [n];
      }
    case 'Dirac': {
      const arg = ir.kwargs?.value ?? args[0];
      const shape = arg.meta?.type?.shape;
      if (shape?.length && shape.every(Number.isSafeInteger)) return shape;
      try {
        const point = samplerLib.evaluateExpr(arg, env);
        if (valueLib.isValue(point) && point.shape.length) return point.shape;
        if (Array.isArray(point)) return valueLib.asValue(point).shape;
      } catch { /* The point may depend on a draw. */ }
      return null;
    }
    case 'superpose': case 'select': return arrayVariateShape((ir.branches ?? args)[0], env);
    case 'pushfwd': return arrayVariateShape(args[1], env);
    case 'normalize': case 'truncate': return arrayVariateShape(args[0], env);
    case 'weighted': case 'logweighted': case 'tilt': return arrayVariateShape(args[1], env);
    // §03 `stdsimplex(n)` and `zerosum(n)` are sets of n-vectors.
    case 'Uniform': case 'Lebesgue': {
      const set = refs.describe(ir,undefined,env);
      if (set.keys) return null;
      if (set.shape) return set.shape;
      if (set.size && set.size > 0) return [set.size];
      return set.parts ? [set.parts.length] : null;
    }
    default: return multivariateLawShape(ir, env);
  }
}

// A vector or square-matrix law has the
// length its size parameter gives, read as the density walker reads it. Null
// for any other law, or for a size that does not resolve here.
function multivariateLawShape(ir: any, env: any): number[] | null {
  const descr = densityPrims.multivariateShape(ir.op);
  if (!descr) return null;
  try {
    const kwIR = densityPrims.bindMultivariateParams(ir.op, ir.args, ir.kwargs);
    const kw: Record<string, any> = {};
    for (const k of Object.keys(kwIR)) kw[k] = samplerLib.evaluateExpr(kwIR[k], env);
    const n = descr.sizeFrom(kw);
    if (!Number.isInteger(n) || n < 0) return null;
    return descr.kind === 'matrix' ? [n, n] : [n];
  } catch {
    return null;
  }
}

// Take the pushforward's variate off the head of `value`: a scalar, or one
// whole array of the base's shape.
function consumePushfwdVariate(baseIR: any, value: any, env: any, wholeField: boolean): { head: any; rest: any } {
  // A record-valued pushforward (§04 relabel(M, names) ≡ pushfwd(fn(relabel(_,
  // names)), M) is one) takes the whole record point as its variate.
  if (isRecordValue(value)) return { head: value, rest: null };
  const shape = arrayVariateShape(baseIR, env);
  // A named field has already been separated from its siblings. Its matrix
  // is the whole observed variate even when the base shape is unresolved.
  if (!shape && wholeField && valueLib.isValue(value) && value.shape.length > 1) {
    return { head: valueLib._logicalDense(value), rest: null };
  }
  if (!shape) return consumeScalar(value);
  if (valueLib.isValue(value) && value.shape.length === shape.length
      && value.shape.every((n: number, i: number) => n === shape[i])) {
    return { head: valueLib._logicalDense(value), rest: null };
  }
  if (shape.length === 2 && shape[0] === shape[1] && baseIR.op !== 'iid') return consumeMatrix(value,shape[0]);
  if (shape.length > 1 && Array.isArray(value)) {
    const { cells, rest } = flattenNestedVariate(value, shape);
    return { head: valueLib.batchOf({ shape, data: cells }, []), rest };
  }
  if (shape.length !== 1) {
    throw new Error('density: pushfwd over a base of shape [' + shape.join(',')
      + '] needs an observation of that shape');
  }
  const { head, rest } = consumeVector(value, shape[0]);
  return { head: { shape: [shape[0]], data: Float64Array.from(head) }, rest };
}

// §06 logvolume is the log-volume element of the whole map: one scalar. The
// LADJ synthesised for an unannotated map is per element (bijection-registry
// invertExpr works on scalars), so it sums over an array preimage.
function pushfwdLogVolume(logVolume: any, x: any, env: any, reference: any): number {
  if (refs.charged(reference, x)) return 0;
  if (logVolume.kind === 'scalar') return +logVolume.value;
  const at = (point: any) => {
    // paramName null means a 0-arg function, a closed-form constant.
    if (logVolume.paramName) env[logVolume.paramName] = point;
    return samplerLib.evaluateExpr(logVolume.body, env);
  };
  if (logVolume.elementwise && typeof x !== 'number') {
    let sum = 0;
    for (const i of refs.freeIndices(reference, x.data)) sum += scalarLogVolume(at(x.data[i]));
    return sum;
  }
  if (valueLib.isValue(x) && logVolume.cells) {
    env[logVolume.paramName] = reference.parts
      ? { shape:[x.data.length], data:x.data } : x;
    const free = refs.freeIndices(reference,x.data);
    let total = 0;
    for (const term of logVolume.cells) {
      const col = samplerLib.evaluateExpr(term,env);
      if (col.data?.length !== x.data.length) throw new Error('density: unsupported coordinate layout for the image');
      for (const i of free) total += col.data[i];
    }
    return total;
  }
  return scalarLogVolume(at(x));
}

function scalarLogVolume(lv: any): number {
  if (typeof lv === 'number') return lv;
  if (valueLib.isValue(lv) && lv.data.length === 1 && lv.shape.length === 0) return lv.data[0];
  throw new Error('density: bijection logvolume must return a scalar (§06: the '
    + 'log-volume element of the whole map)');
}

function preimageFullyConsumed(rest: any) {
  if (!isEmptyRest(rest)) {
    throw new Error('density: pushfwd base did not consume the whole preimage');
  }
}

/** §06 counting densities score atoms, even when inversion rounds off their coordinates.
 * Recover a candidate from the base's lattice or point support; the forward
 * round trip below must reproduce the query exactly before it can be scored.
 */
function countingCandidate(ir: any, x: any, env: any): any {
  if (ir.op === 'Dirac') {
    const atom = samplerLib.resolveParams(ir, samplerLib.lookupDistribution(ir), env)[0];
    if (valueLib.isValue(atom) && !atom.im && atom.shape.length === 0) return valueLib.asScalar(atom);
    return typeof atom === 'number' || typeof atom === 'boolean' ? +atom : valueLib.asValue(atom);
  }
  if (samplerLib.isKnownDistribution(ir.op)) return Math.round(x);
  if (ir.op === 'Multinomial' || ir.op === 'BinnedPoissonProcess') {
    return { shape: x.shape, data: Float64Array.from(x.data, Math.round) };
  }
  if (ir.op === 'iid') {
    return { shape: x.shape, data: Float64Array.from(x.data, (v: number) => countingCandidate(ir.args[0], v, env)) };
  }
  if (ir.op === 'joint' && !ir.fields) {
    return { shape: x.shape, data: Float64Array.from(x.data, (v: number, i: number) => countingCandidate(ir.args[i], v, env)) };
  }
  if (ir.op === 'broadcast') {
    if (ir.args[0].name === 'Dirac') {
      const atom = samplerLib.evaluateExpr(ir.kwargs?.value || ir.args[1], env);
      const atoms = valueLib.isValue(atom) ? atom.data : atom;
      return { shape: x.shape, data: Float64Array.from(x.data, (_: number, i: number) =>
        typeof atoms === 'number' ? atoms : atoms[atoms.length === 1 ? 0 : i]) };
    }
    return { shape: x.shape, data: Float64Array.from(x.data, Math.round) };
  }
  if (ir.op === 'weighted' || ir.op === 'logweighted') return countingCandidate(ir.args[1], x, env);
  if (ir.op === 'normalize' || ir.op === 'truncate' || ir.op === 'relabel') return countingCandidate(ir.args[0], x, env);
  const branches = ir.op === 'select' ? ir.branches : ir.op === 'superpose' ? ir.args : null;
  if (branches?.length) {
    let nearest = x, distance = Infinity;
    for (const branch of branches) {
      const candidate = countingCandidate(branch, x, env);
      const d = typeof x === 'number' ? Math.abs(candidate - x)
        : candidate.data.reduce((sum: number, v: number, i: number) => sum + (v - x.data[i]) ** 2, 0);
      if (d < distance) { nearest = candidate; distance = d; }
    }
    return nearest;
  }
  if (ir.op === 'pushfwd' && ir.bijection) {
    const bij = ir.bijection;
    if (bij.registryName) {
      const entry = require('./bijection-registry.ts').getBijection(bij.registryName);
      const params: any = {};
      for (const name of Object.keys(bij.paramIRs)) {
        const v = samplerLib.evaluateExpr(bij.paramIRs[name], env);
        params[name] = Array.isArray(v) ? valueLib.asValue(v) : v;
      }
      const z = entry.atomBatchedInverse({ shape: [1, x.data.length], data: x.data }, params, 1);
      const candidate = countingCandidate(ir.args[1], { shape: x.shape, data: z.data }, env);
      const mapped = entry.atomBatchedForward({ shape: z.shape, data: candidate.data }, params, 1);
      return { shape: x.shape, data: mapped.data };
    }
    if (bij.fForward) {
      const z = _pushfwdInverseAtomIndependent(bij, x, env, null);
      const atom = countingCandidate(ir.args[1], z, env);
      return samplerLib.evaluateExpr(bij.fForward.body, { ...env, [bij.fForward.paramName]: atom });
    }
  }
  return x;
}

function sameCountingPoint(a: any, b: any): boolean {
  if (typeof a === 'number' && typeof b === 'number') return a === b;
  if (valueLib.isValue(a)) a = valueLib._logicalDense(a).data;
  if (valueLib.isValue(b)) b = valueLib._logicalDense(b).data;
  return a.length === b.length && Array.from(a).every((v, i) => v === b[i]);
}

function forwardMatches(bij: any, x: any, y: any, env: any): boolean {
  if (!bij.fForward) throw new Error('density: counting pushfwd requires its forward map');
  const at = Object.assign({}, env, { [bij.fForward.paramName]: x });
  return sameCountingPoint(samplerLib.evaluateExpr(bij.fForward.body, at), y);
}

// Compare in observation coordinates. For a composition, carry the
// reconstructed point through every forward step before testing it.
// A small output never inherits an absolute tolerance from another cell.
function continuousPreimage(x:any, y:any, ref:any, opts:any, forward:(point:any) => any) {
  const project = (point:any, previous?:any[]) => {
    const image = forward(point);
    const box = opts.imageBounds?.(valueLib._logicalDense(point).data,previous);
    return opts.projectImage ? opts.projectImage(image,box) : { cells:valueLib._logicalDense(image).data, box };
  };
  if (ref.pullback) return { x, opts:{ ...opts, projectImage:project, observation:opts.observation ?? y } };
  const matrix = x?.shape?.length === 2 && ['symmetric','LKJ','LKJCholesky'].includes(ref.kind);
  const fixed = x?.shape?.length === 1 && ['zerosum','stdsimplex'].includes(ref.kind);
  if (!matrix && !fixed) return { x, opts };
  const a = valueLib._logicalDense(x).data;
  const observed = valueLib._logicalDense(opts.observation ?? y).data;
  const shape = x.shape, n = shape[0];
  function matchesCell(v:number,i:number,box:any[]) {
    const y = observed[i];
    if (valueLib.withinRoundoff(v,y,n)) return true;
    // The last subtraction can cancel even when its operands each
    // rounded at a much larger scale. No absolute tolerance applies.
    const cell = box?.[i];
    return !!cell && Number.isFinite(v) && Number.isFinite(y)
      && Number.isFinite(cell.lo) && Number.isFinite(cell.hi)
      && cell.lo <= y && y <= cell.hi;
  }
  function matches(data:Float64Array) {
    const {cells,box} = project({shape,data});
    return cells.length === observed.length && cells.every((v:number,i:number) => matchesCell(v,i,box));
  }
  if (fixed) {
    const target = ref.kind === 'zerosum' ? 0 : 1;
    const delta = a.reduce((s:number,v:number) => s+v,0)-target;
    if (delta && Number.isFinite(delta)) {
      // A cancellation can lose precision in just one coordinate. Try
      // each dependent entry before distributing the error over all cells.
      const data = Float64Array.from(a);
      for (let i=0;i<n;i++) {
        data[i] = a[i] - delta;
        if ((!target || data[i] >= 0) && matches(data)) return { x:{shape,data}, opts };
        data[i] = a[i];
      }
      for (let i=0;i<n;i++) data[i] -= delta/n;
      if (matches(data)) return { x:{shape,data}, opts };
    }
  } else {
    // Each mirrored pair can lose significance on a different side.
    const data = Float64Array.from(a);
    for (let i=0;i<n;i++) {
      if (ref.kind === 'LKJ') data[i*n+i] = 1;
      if (ref.kind === 'LKJCholesky') {
        let norm = 0;
        for (let j=0;j<i;j++) norm += data[i*n+j]**2;
        data[i*n+i] = Math.sqrt(1-norm);
      }
      for (let j=0;j<i;j++) data[j*n+i] = ref.kind === 'LKJCholesky' ? 0 : data[i*n+j];
    }
    const {cells,box} = project({shape,data});
    if (ref.kind !== 'LKJCholesky') {
      for (let i=1;i<n;i++) for (let j=0;j<i;j++) {
        const k = j*n+i;
        if (!matchesCell(cells[k],k,box)) data[i*n+j] = data[k] = a[k];
      }
    }
    if (matches(data)) return { x:{shape,data}, opts };
  }
  return { x, opts };
}

/** Only atom locations need per-particle inversion; a live Bernoulli probability does not. */
function countingSupportRefs(ir: any, refs: any): boolean {
  let live = false;
  require('./ir-walk.ts').walkIR(ir, (node: any) => {
    if (node.op === 'Dirac' || (node.op === 'broadcast' && node.args?.[0]?.name === 'Dirac')) {
      live ||= _bijBodyRefsAny(node, refs);
    }
    if (node.bijection) {
      const bij = node.bijection;
      live ||= [bij.fInv?.body, bij.fForward?.body, ...Object.values(bij.paramIRs || {})]
        .some((body) => _bijBodyRefsAny(body, refs));
    }
  });
  return live;
}

// The name a refusal shows for a pushforward's map: its binding, or the
// built-in a bare name desugars to (`cumsum` becomes `fn(cumsum(_))`).
function pushfwdMapLabel(f: any): string | null {
  if (f?.kind === 'ref' && f.name) return f.name;
  const params: any[] = f?.op === 'functionof' && Array.isArray(f.params) ? f.params : [];
  const body = f?.body;
  if (params.length && body?.kind === 'call' && typeof body.op === 'string'
      && Array.isArray(body.args) && body.args.length === params.length
      && body.args.every((a: any, i: number) => a?.kind === 'ref' && a.name === params[i])) {
    return body.op;
  }
  return null;
}

// Scoped locscale operands must pass through ordinary callback binding before
// becoming bijection metadata, whose bodies are intentionally not rewritten.
function walkLocscale(ir: IRNode, value: any, refArrays: any, N: any, opts: any, acc: any, baseEnv: any, overlay: any) {
  const repeat = opts.repeated;
  const pushfwd = repeat?.law === ir
    ? repeat.map ??= require('./ir-shared.ts').scalarLocscalePushfwd(ir)
    : require('./ir-shared.ts').scalarLocscalePushfwd(ir);
  return walkPushfwd(pushfwd, value, refArrays, N, opts, acc, baseEnv, overlay);
}

// Lift a common map through a sum without sharing the volume of one
// summand with another. Resolve the mass of the full sum only once.
function sumUnderMap(base: any, opts: any, env: any): any {
  if (base?.kind === 'ref') base = opts.resolveMeasureRef?.(base.name);
  if (!base) return null;
  if (base.op === 'select') return base;
  if (base.op === 'superpose') return { ...base, branches:base.args, logweights:null };
  if (base.op === 'normalize') base = hoistNormalizers(base, opts, env, []);
  const i = ['weighted','logweighted','pushfwd'].includes(base.op) ? 1 : base.op === 'truncate' ? 0 : -1;
  if (i < 0) return null;
  const inner = sumUnderMap(base.args[i], opts, env);
  return inner && { ...inner, branches: inner.branches.map((part: any) =>
    ({ ...base, args: base.args.map((arg:any,j:number) => i === j ? part : arg) })) };
}

function walkPushfwd(ir: IRNode, value: any, refArrays: any, N: any, opts: any, acc: any, baseEnv: any, overlay: any) {
  const wholeField = !!opts?.[WHOLE_FIELD];
  if (wholeField) opts = { ...opts, [WHOLE_FIELD]: false };
  // pushfwd(f, M) density per spec §06: requires f to be a
  // `bijection(f, f_inv, logvolume)` annotation so we have an inverse
  // and a Jacobian volume element. Then:
  //
  //   log p_{f*M}(y) = log p_M(f_inv(y)) − logvolume(f_inv(y))
  //
  // The bijection metadata travels on `ir.bijection`, attached by
  // `expandMeasureIR` when the f arg was a bijection-typed binding.
  // No callback / resolveBijection opt needed — the IR self-describes.
  //
  // The walker:
  //   1. consume y from the head of `value` (atom-independent scalar)
  //   2. compute x = f_inv(y) — atom-independent if f_inv's body
  //      doesn't reference refArrays (common case: standard bijections
  //      like exp/log, affine maps with literal coefficients)
  //   3. recurse on M with x as the consumed value
  //   4. subtract logvolume(x) — either a literal scalar or a function
  //      of x
  //
  // Per-atom-parameterised bijections (where f_inv's body references
  // refArrays — would arise from MvNormal-via-spec-rewrite with per-
  // atom mu/L) aren't supported here yet because they'd push a per-
  // atom value into the recursive walk, which density.js assumes is
  // atom-independent. MvNormal goes via path B (direct REGISTRY
  // entry) so this gap doesn't bite. When it does, extending the
  // recursive walker to accept per-atom values is the natural next
  // step.
  const bij = ir.bijection;
  const M_ir = ir.args[1];
  // An inverse may miss an atom and skip the entire base. Check every
  // normalizer first, without changing where its shift enters the density.
  const pending = [M_ir];
  let shifts: Float64Array | undefined;
  while (pending.length) {
    const node: any = pending.pop();
    if (node?.kind === 'ref') {
      const resolved = opts.resolveMeasureRef?.(node.name);
      if (resolved) pending.push(resolved);
      continue;
    }
    if (node?.op === 'normalize') {
      const inner = inlineMeasureRefs(node.args[0], opts);
      shifts ??= new Float64Array(N);
      if (!addNormalizerShift(inner, refArrays, N, opts, shifts, baseEnv, overlay)) {
        throw unresolvedNormalizerError(node, inner);
      }
      pending.push(inner);
      continue;
    }
    if (node?.fromNormalize) {
      shifts ??= new Float64Array(N);
      applyAtomScalar(node.args[0], refArrays, N, baseEnv, overlay, shifts, addNormalizeShift);
    }
    const operands = OP_MEASURE_OPERANDS.get(node?.op);
    if (operands) for (const part of operands.get(node)) pending.push(part);
  }
  const env = { ...baseEnv, ...overlay };
  // Check the actual law after application. A kernel can have both valid
  // and invalid inputs, so its open body cannot settle this at analysis.
  const repeat = opts.repeated;
  const repeated = repeat && (ir === repeat.law || ir === repeat.map)
    && overlay === repeat.overlay && baseEnv === repeat.baseEnv && refArrays === repeat.refArrays;
  let imageBounds = repeated ? repeat.imageBounds : undefined;
  if (bij?.fForward && !(repeated && repeat.reference)) {
    const {body,paramName} = bij.fForward;
    const failure = require('./typeinfer.ts').mapDomainError(
      {op:'functionof', params:[paramName], body}, M_ir,
      (name:string) => opts.resolveMeasureRef?.(name), {
        onImage:(bounds:any) => { imageBounds = bounds; },
        resolveFixed:(arg:any) => samplerLib.evaluateExpr(arg,env),
        paramDim:(law:any,key:string,i:number) => {
          const arg = law.kwargs?.[key] ?? law.args?.[i];
          return arg?.meta?.type?.shape?.[0] ?? (arg?.op === 'vector' ? arg.args.length : '%dynamic');
        },
      });
    if (failure) throw new Error('density: '+failure.message);
  }
  const reference = repeated && repeat.reference || refs.describe(M_ir, opts.resolveMeasureRef, env);
  if (repeated) {
    repeat.imageBounds = imageBounds;
    repeat.reference = reference;
  }
  if (refs.constrained(reference)) opts = { ...opts, imageBounds };
  refs.checkScales(reference, bij?.logVolume, env);
  const collapsed = (reason:string) => refs.collapseError(reference, reason);
  if (reference.kind === 'unknown') throw new Error('density: unsupported map: cannot determine the base coordinates or point locations');
  if (reference.moved && bij?.derived) {
    throw new Error('density: unsupported matrix coordinates after a map that may move entries');
  }
  const counting = refs.atomic(reference);
  // A wrapper keeps the base reference. Distribute it over the sum
  // before mapping each summand so equality is tested in the image.
  const differentCharts = reference.alternatives?.some((r:any) =>
    refs.constrained(r) !== refs.constrained(reference) || (refs.constrained(r) && r.kind !== reference.kind));
  if (!counting && (differentCharts || reference.atoms?.length && bij?.fForward)) {
    const sum = sumUnderMap(M_ir, opts, { ...baseEnv, ...overlay });
    if (sum) {
      const branches = sum.branches.map((base:any) => ({ ...ir, args:[ir.args[0],base] }));
      // A common bijection preserves compatibility. For diffuse laws
      // use the proven overlap before mapping, even for a dense scale.
      const inputs = refs.hasAtoms(reference) ? branches : sum.branches;
      return walkSelect({ ...sum, branches }, value, refArrays, N, opts, acc, baseEnv, overlay, inputs);
    }
    throw new Error('density: unsupported image of unresolved mixed factors');
  }
  if (!bij) {
    const parts = require('./normalize-mass.ts').clampedParts(ir.args[0], M_ir, {
      fixedValues: new Map(Object.entries(env)), bindings: new Map(),
    });
    if (parts) return walkSuperpose({ kind: 'call', op: 'superpose', args: parts },
      value, refArrays, N, opts, acc, baseEnv, overlay);
    if (refs.projection(ir.args[0], opts.resolveMeasureRef)) {
      throw new Error('density: unsupported structural projection of this measure');
    }
    if (pushfwdMapLabel(ir.args[0]) === 'reverse') throw new Error('density: unsupported inverse for reverse');
    const name = pushfwdMapLabel(ir.args[0]) || 'anonymous function';
    if (name === 'anonymous function') throw new Error('density: unsupported inverse for this pushfwd map. Supplying a custom inverse requires a bijection annotation');
    throw new Error("density: unsupported inverse. The pushfwd of '" + name
      + "' requires a bijection annotation to supply the inverse and log-volume");
  }
  if (opts.pointsBatched) {
    return walkPushfwdPoints(ir, value, refArrays, N, opts, acc, baseEnv, overlay, counting);
  }
  // Phase 5.1 Session 5d commit 3 — registry fast path.
  //
  // When bij carries `registryName` + `paramIRs` (Sessions 5c+5d
  // additive markers), dispatch through the bijection-registry's
  // atom-batched inverse + logDetJ rather than evaluating the AST
  // f_inv against a scalar y. This handles vector-base pushforwards
  // (e.g. lowered MvNormal: `pushfwd(<affine-marked-bij>, iid(Normal,
  // D))`) that the scalar AST walker can't represent today.
  //
  // Sign convention: registry.logDetJ returns log|det J_{f^{-1}}(y)|
  // (= -log|det J_f(x)| = -log|det L| for affine). The scalar AST
  // path below SUBTRACTS forward logvolume per the formula
  //   log p_{f*M}(y) = log p_M(f_inv(y)) − log|det J_f(x)|
  // The registry path ADDS log|det J_{f^{-1}}(y)| — same number,
  // opposite-sign field.
  if (bij.registryName) {
    const fRefForErr = ir.args[0];
    const fNameForErr = bij.label || (fRefForErr && fRefForErr.name) || 'anonymous function';
    if (!bij.paramIRs) {
      throw new Error("density: pushfwd bijection '" + fNameForErr
        + "' has registryName='" + bij.registryName
        + "' without paramIRs (additive-invariant violation — producer bug)");
    }
    // A conditional registry transform has the same per-atom inputs as a
    // scalar pushforward. Bind whole scalar/vector/matrix atoms before
    // evaluating its parameter expressions; the existing registry inverse
    // and volume calculation remain authoritative for each conditional law.
    const refNames = Object.keys(refArrays);
    if (refNames.length > 0 && _anyKwUsesPerAtom(bij.paramIRs, refNames)) {
      const accessors = refNames.map(name => _refAtomAccessor(refArrays[name]));
      const env = Object.assign({}, baseEnv);
      let rest: any = null;
      for (let i = 0; i < N; i++) {
        for (let j = 0; j < refNames.length; j++) env[refNames[j]] = accessors[j](i);
        Object.assign(env, overlay);
        rest = walkPushfwd(ir, value, {}, 1, opts, acc.subarray(i, i + 1), env, null);
      }
      return rest;
    }
    const bijRegistry = require('./bijection-registry.ts');
    const entry = bijRegistry.getBijection(bij.registryName);
    if (!entry) {
      throw new Error("density: pushfwd bijection '" + fNameForErr
        + "' has registryName='" + bij.registryName
        + "' which is not found in bijection-registry");
    }
    if (!entry.atomBatchedInverse || !entry.logDetJ) {
      throw new Error("density: pushfwd bijection '" + fNameForErr
        + "' uses bijection-registry entry '" + bij.registryName
        + "' which is missing inverse or logDetJ (density not "
        + "supported for this bijection yet)");
    }
    // Resolve each paramIR against baseEnv ∪ overlay. Session 5d MVP:
    // atom-independent params only (per-atom params defer to a later
    // session alongside per-atom MvNormal mu/cov). The eval-env wrap
    // mirrors the AST path's finvEnv construction.
    const paramEnv: Record<string, any> = Object.assign({}, baseEnv);
    if (overlay) Object.assign(paramEnv, overlay);
    const params: any = {};
    for (const k of Object.keys(bij.paramIRs)) {
      const v = samplerLib.evaluateExpr(bij.paramIRs[k], paramEnv);
      // Wrap arrays/matrices into Value form for the registry contract.
      // Literals come through as nested arrays for matrices, flat arrays
      // for vectors, or numbers for scalars.
      if (Array.isArray(v) && v.length > 0 && Array.isArray(v[0])) {
        // rank-2 matrix literal — pack into Value.
        const rows = v.length;
        const cols = v[0].length;
        const data = new Float64Array(rows * cols);
        for (let i = 0; i < rows; i++) {
          for (let j = 0; j < cols; j++) data[i * cols + j] = v[i][j];
        }
        params[k] = { shape: [rows, cols], data };
      } else if (Array.isArray(v)) {
        params[k] = { shape: [v.length], data: Float64Array.from(v) };
      } else if (typeof v === 'number') {
        params[k] = v;
      } else if (v && v.shape && v.data) {
        params[k] = v;
      } else {
        throw new Error("density: paramIRs." + k + " resolved to "
          + "unsupported type " + (typeof v) + " for registry '"
          + bij.registryName + "'");
      }
    }
    // Discover D from the bijection's shapeContract or — pragmatically
    // for 'affine' — from params.b's LAST dim. Future bijections add
    // shape-contract-driven lookup here.
    //
    // 5f-2 / R4: use the last dim, not shape[0]. For atom-INDEP b=[D]
    // they coincide; for atom-BATCHED b=[N,D] (per-atom mean) the event
    // dim is shape[1]. Reading shape[0] there would mistake N for D and
    // over-consume the variate.
    let D;
    if (bij.registryName === 'affine') {
      if (params.b && params.b.shape && params.b.shape.length >= 1) {
        D = params.b.shape[params.b.shape.length - 1];
      }
    } else if (bij.registryName === 'diagonal_affine') {
      D = params.size;
    }
    if (typeof D !== 'number') {
      throw new Error("density: pushfwd bijection '" + fNameForErr
        + "' cannot determine D for bijection-registry '"
        + bij.registryName + "'");
    }
    // 5f-2: atom-DEPENDENT params (per-atom mean b=[N,D] or per-atom
    // scale L=[N,D,D]) reaching this single-observation registry path
    // means a marginal density `logdensityof(hierarchical_X, y)` — the
    // density of a pushfwd whose bijection parameters are themselves
    // random. That's a Monte Carlo marginal, not the closed-form
    // single-obs score this path computes; the y-batch widening that
    // would handle it is deferred. Fail with an actionable diagnostic
    // rather than a cryptic registry shape-mismatch.
    const bAtomBatched = params.b && params.b.shape && params.b.shape.length === 2;
    const LAtomBatched = params.L && params.L.shape && params.L.shape.length === 3;
    if (bAtomBatched || LAtomBatched) {
      throw new Error("density: pushfwd bijection '" + fNameForErr
        + "' has atom-dependent registry params (per-atom mean/scale); "
        + "marginal density of a hierarchical pushfwd is a Monte Carlo "
        + "estimate not supported on the closed-form single-observation "
        + "path (deferred — sampling such models works via matPushfwd)");
    }
    // Consume a length-D vector head from value. wrap into [1, D]
    // atom-batched Value for the registry contract (single observation;
    // an N-atom case wired through matLogdensityof would pre-wrap).
    const { head: yHead, rest: yRest } = consumeVector(value, D);
    const yValue = { shape: [1, D], data: yHead };
    if (bij.registryName === 'diagonal_affine' && params.scale === 0) {
      throw collapsed("pushfwd bijection '" + fNameForErr
        + "' registry call to 'diagonal_affine': inverse requires finite nonzero scale");
    }
    if (reference.parts && refs.hasAtoms(reference) && !counting) {
      const rows = refs.affineRows(params,D);
      if (!rows || reference.parts.length !== D) {
        throw new Error('density: unsupported coupled map of a product with atoms');
      }
      const preimage = new Float64Array(D);
      let logVolume = 0;
      for (let i=0;i<D;i++) {
        const {source,factor,offset} = rows[i];
        const part = reference.parts[source];
        const y = yHead[i];
        const atom = part.atoms?.find((x:number) => factor*x + offset === y);
        preimage[source] = atom ?? (y-offset)/factor;
        if (atom == null) {
          if (refs.charged(part,preimage[source])) {
            throw new Error('density: unsupported inverse rounding onto a different atom');
          }
          logVolume += Math.log(Math.abs(factor));
        }
      }
      walkAcc(M_ir,{shape:[D],data:preimage},refArrays,N,opts,acc,baseEnv,overlay);
      for (let i=0;i<N;i++) subtractLogVolume(acc,i,logVolume);
      return yRest;
    }
    // Permuting a simplex or zero-sum vector preserves its chart volume.
    // A prior image may have changed the dependent coordinate.
    if (bij.registryName === 'affine' && (refs.constrained(reference) || refs.hasAtoms(reference)) && !counting) {
      const L = valueLib._logicalDense(params.L).data;
      const perm = Array.from({ length: D }, (_, i) => L.slice(i * D, (i + 1) * D).indexOf(1));
      if (L.every((v: number) => v === 0 || v === 1)
          && !perm.includes(-1) && new Set(perm).size === D
          && L.reduce((a: number, b: number) => a + b, 0) === D) {
        if (reference.pullback || reference.parts?.some((p: any) => refs.constrained(p))) {
          throw new Error('density: unsupported permutation of transformed coordinate blocks');
        }
        const preimage = new Float64Array(D);
        perm.forEach((j, i) => { preimage[j] = yHead[i] - params.b.data[i]; });
        const checked = continuousPreimage({shape:[D],data:preimage},{shape:[D],data:yHead},reference,opts,
          candidate => ({shape:[D],data:Float64Array.from(perm,(j,i) => candidate.data[j]+params.b.data[i])}));
        walkAcc(M_ir, checked.x, refArrays, N, checked.opts, acc, baseEnv, overlay);
        return yRest;
      }
      if (!L.every((v: number, i: number) => i % (D + 1) === 0 || v === 0)) {
        throw new Error('density: unsupported matrix map on a constrained reference');
      }
    }
    let z;
    try {
      z = entry.atomBatchedInverse(yValue, params, /*N=*/1);
    } catch (err) {
      if (bij.registryName === 'affine' && /singular|zero diagonal/.test((err as Error).message)) {
        throw collapsed('unsupported affine inverse for a singular matrix');
      }
      throw new Error("density: pushfwd bijection '" + fNameForErr
        + "' registry call to '" + bij.registryName
        + "'.atomBatchedInverse failed: " + (err as any).message);
    }
    if (counting) {
      const candidate = countingCandidate(M_ir, { shape: [D], data: z.data }, paramEnv);
      const back = entry.atomBatchedForward({ shape: [1, D], data: candidate.data }, params, 1);
      if (!sameCountingPoint(back.data, yHead)) {
        for (let i = 0; i < N; i++) acc[i] = -Infinity;
        return yRest;
      }
      z = { shape: z.shape, data: candidate.data };
    }
    let logDetJ;
    try {
      logDetJ = counting ? 0 : entry.logDetJ(yValue, params, /*N=*/1);
      if (!counting && bij.registryName === 'affine') {
        const free = refs.freeIndices(reference, z.data);
        if (free.length !== D) {
          const L = valueLib._logicalDense(params.L).data;
          logDetJ = -free.reduce((s: number, i: number) => s + Math.log(Math.abs(L[i * D + i])), 0);
        }
      }
      if (!counting && bij.registryName === 'diagonal_affine') {
        const dimension = refs.freeIndices(reference, z.data).length;
        if (dimension !== D) logDetJ *= dimension / D;
      }
    } catch (err) {
      throw new Error("density: pushfwd bijection '" + fNameForErr
        + "' registry call to '" + bij.registryName
        + "'.logDetJ failed: " + (err as any).message);
    }
    // Recurse on M scoring at z. The base measure is iid(scalar, D),
    // which walkIid loops over scalar leaves consuming from a length-D
    // value. We hand z.data (Float64Array length D) — walkIid +
    // walkLeaf + consumeScalar peel scalars off in order.
    let zForRecurse = { shape: [D], data: z.data };
    if (refs.constrained(reference)) {
      ({ x:zForRecurse, opts } = continuousPreimage(zForRecurse,{shape:[D],data:yHead},reference,opts,
        candidate => ({shape:[D], data:entry.atomBatchedForward({shape:[1,D], data:candidate.data},params,1).data})));
    }
    walkAcc(M_ir, zForRecurse, refArrays, N, opts, acc, baseEnv, overlay);
    // ADD logDetJ per atom (sign convention — see comment block above).
    // Float64Array per-atom logDetJ (future: per-atom params) is not yet
    // reachable: the affine-registry entry returns a scalar logDetJ for a
    // static [D,D] scale, so only the `typeof === 'number'` branch executes.
    if (typeof logDetJ === 'number') {
      if (logDetJ !== 0) for (let i = 0; i < N; i++) acc[i] += logDetJ;
    /* c8 ignore start */
    } else {
      for (let i = 0; i < N; i++) acc[i] += logDetJ[i];
    }
    /* c8 ignore stop */
    return yRest;
  }
  // Consume the head — pushfwd's variate footprint matches M's.
  // A latent parameter may supply a broadcast axis. The axes are shared
  // across atoms, so one row suffices for shape resolution.
  const refNames = Object.keys(refArrays);
  const shapeEnv = Object.assign({}, baseEnv);
  for (const name of refNames) {
    const v = refArrays[name];
    shapeEnv[name] = valueLib.isValue(v) ? valueLib._sliceRow(v, 0) : v[0];
  }
  const { head: y, rest } = consumePushfwdVariate(M_ir, value, Object.assign(shapeEnv, overlay), wholeField);

  // Latent (kernel-fed) bijection params: when f_inv's or logvolume's body
  // references a per-atom refArrays name (the affine shift/scale ARE the
  // latent kernel inputs — e.g. a location-scale StudentT likelihood with
  // latent loc+scale via locscale → pushfwd), the bijection must be
  // evaluated PER ATOM, not once against baseEnv ∪ overlay. The common case
  // (constant or session-bound bijection params) keeps the atom-independent
  // fast path below, unchanged.
  const needsPerAtom = refNames.length > 0 && (
    _bijBodyRefsAny(bij.fInv.body, refArrays)
    || (counting && (countingSupportRefs(M_ir, refArrays)
        || _bijBodyRefsAny(bij.fForward?.body, refArrays)))
    || (!counting && bij.logVolume.kind !== 'scalar' && bij.logVolume.body
        && _bijBodyRefsAny(bij.logVolume.body, refArrays)));

  if (needsPerAtom) {
    const overlayKeys = overlay ? Object.keys(overlay) : null;
    for (let i = 0; i < N; i++) {
      // Per-atom env layering (mirrors walkLeaf): baseEnv, then this atom's
      // refArrays values, then overlay (overlay wins).
      const envI: Record<string, any> = Object.assign({}, baseEnv);
      for (let j = 0; j < refNames.length; j++) {
        const v = refArrays[refNames[j]];
        envI[refNames[j]] = valueLib.isValue(v) ? v.data[i] : v[i];
      }
      if (overlayKeys) {
        for (let j = 0; j < overlayKeys.length; j++) {
          envI[overlayKeys[j]] = overlay[overlayKeys[j]];
        }
      }
      envI[bij.fInv.paramName] = y;
      let xi = pushfwdPreimage(y, samplerLib.evaluateExpr(bij.fInv.body, envI));
      let pointOpts = opts;
      if (bij.fForward && refs.constrained(reference)) {
        ({ x:xi, opts:pointOpts } = continuousPreimage(xi,y,reference,opts, candidate =>
          samplerLib.evaluateExpr(bij.fForward.body, { ...envI, [bij.fForward.paramName]:candidate })));
      }
      if (outsideImage(y, xi)) {
        acc[i] = -Infinity;
        continue;
      }
      if (counting) {
        xi = countingCandidate(M_ir, xi, envI);
        if (!forwardMatches(bij, xi, y, envI)) {
          acc[i] = -Infinity;
          continue;
        }
      }
      // Score the base measure for THIS atom only (N=1). Slice each refArray
      // to a length-1 view so M's own latent-param refs resolve to atom i.
      const refArraysI: Record<string, any> = {};
      for (let j = 0; j < refNames.length; j++) {
        const k = refNames[j];
        // The base measure M's latent params are the columns to slice per atom.
        // The bijection's OWN parameters — f_inv's input (the variate, bound to
        // `y`/xi above) and logVolume's preimage var — are not latents of M and
        // must not be sliced here: a synthesised f_inv param (e.g. `__pf_y` for
        // an inverted `fn(exp(_))`) can appear in refArrays carrying a non-column
        // value (the fed boundary record), which is not a Float64Array/Value and
        // would crash the slice. It is already bound from `y`, so skip it.
        if (k === bij.fInv.paramName
            || (bij.logVolume.paramName != null && k === bij.logVolume.paramName)) continue;
        const v = refArrays[k];
        // Vector-atom (shape rank>1) latent refArrays stay Value-typed at the
        // worker boundary; scalar-column latents (the common and tested case)
        // are unwrapped to a Float64Array and take the else branch below. The
        // Value slice mirrors that Float64Array slice; a vector-latent
        // bijection is not currently constructible at this site.
        /* c8 ignore start */
        if (valueLib.isValue(v)) {
          const tailLen = v.data.length / v.shape[0];
          refArraysI[k] = {
            shape: [1, ...v.shape.slice(1)],
            data: v.data.subarray(i * tailLen, (i + 1) * tailLen),
          };
        } else {
          /* c8 ignore stop */
          // Whole-record boundary inputs use a per-atom object array.
          refArraysI[k] = Array.isArray(v) ? v.slice(i, i + 1) : v.subarray(i, i + 1);
        }
      }
      const accI = new Float64Array(1);
      const restI = walkAcc(M_ir, xi, refArraysI, 1, pointOpts, accI, baseEnv, overlay);
      if (typeof xi !== 'number') preimageFullyConsumed(restI);
      acc[i] += accI[0];
      if (counting) continue;
      const lv = pushfwdLogVolume(bij.logVolume, xi, envI, reference);
      if (lv !== 0) subtractLogVolume(acc, i, lv);
    }
    return rest;
  }

  // Compute the inverse once for a fixed map.
  let x = _pushfwdInverseAtomIndependent(bij, y, baseEnv, overlay);
  if (bij.fForward && refs.constrained(reference)) {
    ({ x, opts } = continuousPreimage(x,y,reference,opts, candidate =>
      samplerLib.evaluateExpr(bij.fForward.body, { ...baseEnv, ...overlay, [bij.fForward.paramName]:candidate })));
  }
  if (outsideImage(y, x)) {
    for (let i = 0; i < N; i++) acc[i] = -Infinity;
    return rest;
  }
  if (counting) {
    const env = Object.assign({}, baseEnv, overlay);
    x = countingCandidate(M_ir, x, env);
    if (!forwardMatches(bij, x, y, env)) {
      for (let i = 0; i < N; i++) acc[i] = -Infinity;
      return rest;
    }
  }
  let volumeReference = reference;
  if (reference.parts && !reference.keys && refs.hasAtoms(reference) && valueLib.isValue(x) && valueLib.isValue(y)) {
    // log(exp(c)) can differ from c. Select the atom by exact equality
    // in the image, then use its original coordinate for the base score.
    const mapped = refs.image(reference, bij, { ...baseEnv, ...overlay });
    const data = Float64Array.from(x.data);
    for (const [i, part] of reference.parts.entries()) {
      if (!refs.hasAtoms(part)) continue;
      const images = mapped.parts?.[i].atoms;
      if (!images || !part.atoms || part.parts || images.length !== part.atoms.length)
        throw new Error('density: unsupported map of these factor locations');
      const j = images.indexOf(y.data[i]);
      if (j >= 0) data[i] = part.atoms[j];
      else if (refs.charged(part,data[i])) {
        // The inverse rounded onto an atom. Score the continuous term
        // at the unmodified inverse and count this coordinate in the volume.
        if (refs.atomic(part)) { acc.fill(-Infinity); return rest; }
        if (volumeReference === reference) {
          volumeReference = { ...reference, parts: reference.parts.slice() };
          opts = { ...opts, diffuseCells: new Set<number>() };
        }
        volumeReference.parts![i] = { ...part, atoms: [] };
        opts.diffuseCells.add(data.length-i);
      }
    }
    x = { shape:x.shape, data };
  }
  // Recurse on M scoring at x. x is atom-independent → walks through
  // M's structure with the standard consume/rest semantics.
  const baseRest = isRecordValue(x)
    ? walkRecordPreimage(M_ir, x, refArrays, N, opts, acc, baseEnv, overlay)
    : walkAcc(M_ir, x, refArrays, N, opts, acc, baseEnv, overlay);
  if (typeof x !== 'number') preimageFullyConsumed(baseRest);
  if (counting) return rest;
  const lv = pushfwdLogVolume(bij.logVolume, x, Object.assign({}, baseEnv, overlay), volumeReference);
  if (lv !== 0) for (let i = 0; i < N; i++) subtractLogVolume(acc, i, lv);
  return rest;
}

// §06: f_inv returns a variate of the base measure. A record preimage the base
// cannot consume is the user's inverse disagreeing with the base, so say that
// rather than surface the walker's consume step.
function walkRecordPreimage(M_ir: any, x: any, refArrays: any, N: any, opts: any, acc: any, baseEnv: any, overlay: any) {
  try {
    return walkAcc(M_ir, x, refArrays, N, opts, acc, baseEnv, overlay);
  } catch (e: any) {
    if (!/^density: (cannot consume|record missing field)/.test(String(e && e.message))) throw e;
    throw new Error('pushfwd: the bijection\'s inverse returned a record with fields '
      + Object.keys(x).join(', ') + ', which is not a variate of the base measure; '
      + 'f_inv must return the base measure\'s variates (spec §06 pushfwd)');
  }
}

// A point y whose preimage f_inv(y) is NaN lies outside the image of f
// (log of a non-positive number), where the pushforward has density 0.
function outsideImage(y: any, x: any): boolean {
  return hasNaN(x) && !hasNaN(y);
}

function hasNaN(v: any): boolean {
  if (typeof v === 'number') return Number.isNaN(v);
  if (valueLib.isValue(v)) return v.data.some(Number.isNaN);
  if (Array.isArray(v)) return v.some(hasNaN);
  if (isRecordValue(v)) return Object.values(v).some(hasNaN);
  return false;
}

// A point already at -Infinity (zero base density) stays there; subtracting an
// infinite logvolume from it would give NaN.
function subtractLogVolume(acc: any, i: number, lv: number) {
  if (acc[i] !== -Infinity) acc[i] -= lv;
}

// pushfwd under `pointsBatched` (broadcast(logdensityof, M, pts)): the N-axis
// indexes scalar evaluation POINTS, not atoms, so atom i scores `points[i]`.
// A scalar AST bijection inverts every point, scores the base once over all the
// preimages and subtracts the logvolume per point. A registry bijection, a
// discrete base or an atom-dependent bijection has no points layout: those score
// each point on its own, the same numbers as the per-point reference route.
function walkPushfwdPoints(ir: IRNode, value: any, refArrays: any, N: any, opts: any, acc: any,
  baseEnv: any, overlay: any, counting: boolean) {
  const bij = ir.bijection;
  const ys = valueLib.isValue(value) ? value.data : value;
  if (bij.registryName || counting || Object.keys(refArrays).length > 0) {
    const single = { ...opts, pointsBatched: false };
    for (let i = 0; i < N; i++) {
      walkPushfwd(ir, ys[i], refArrays, 1, single, acc.subarray(i, i + 1), baseEnv, overlay);
    }
    return null;
  }
  const xs = new Float64Array(N);
  const outside: number[] = [];
  for (let i = 0; i < N; i++) {
    xs[i] = _pushfwdInverseAtomIndependent(bij, ys[i], baseEnv, overlay);
    if (outsideImage(ys[i], xs[i])) outside.push(i);
  }
  walkAcc(ir.args[1], xs, refArrays, N, opts, acc, baseEnv, overlay);
  if (bij.logVolume.kind === 'scalar') {
    const lv = +bij.logVolume.value;
    if (lv !== 0) for (let i = 0; i < N; i++) subtractLogVolume(acc, i, lv);
  } else {
    const lvEnv = Object.assign({}, baseEnv, overlay);
    for (let i = 0; i < N; i++) {
      // paramName null means a 0-arg function, a closed-form constant.
      if (bij.logVolume.paramName) lvEnv[bij.logVolume.paramName] = xs[i];
      const lv = +samplerLib.evaluateExpr(bij.logVolume.body, lvEnv);
      if (lv !== 0) subtractLogVolume(acc, i, lv);
    }
  }
  for (const i of outside) acc[i] = -Infinity;
  return null;
}

// ---- Marginalising pushforward: change-of-variables + MC-integration --
//
// `mcmarginal{…}` is the density rule for a per-event observation that is
// a pushforward BIJECTIVE in one RETAINED innovation but MARGINALISES a
// latent draw (spec §06 case-3 opt-in; engine-concepts §6). It is the
// density sibling of `walkPushfwd`: the retained-innovation inverse and
// forward LADJ are EXACT (bijection-registry.invertExpr), and only the
// latent is integrated — by Monte Carlo, so M is small (≈100).
//
//   log p(z=d | θ) ≈ logsumexp_m[ logp_ret(u*_m) − ladj_fwd(u*_m) ] − log M
//   u*_m = f⁻¹(d; x_m, θ),  x_m ~ marginal,  m = 1..M.
//
// The node is SELF-CONTAINED (the main-thread composition transform folds
// any deterministic outer maps into `inverseIR`/`ladjIR` and inlines the
// marginal's dist IR), so the worker resolves everything from its session
// env + the threaded RNG — no bindings needed here (the dumb-worker
// contract). Per-event: `walkIid` factorises the iid product and calls us
// once per event, consuming one scalar.
//
// The retained latent is a Uniform innovation on `retainedInterval`
// (logp_ret = −log(hi−lo) inside the fibre, −inf outside). Two atom modes:
//   - ATOM-INDEPENDENT marginal (profile case: θ in the session env) — one
//     MC estimate fanned out to every atom.
//   - PER-ATOM marginal (hierarchical/posterior: θ_i in refArrays, e.g. each
//     prior particle's `pars`) — a common-random-numbers loop estimates log
//     p(z | θ_i) per atom. This is what makes bayesupdate over a reified
//     generative kernel produce a posterior (audit §3 / H1 record-param).

// Numerically-stable log Σ exp over a Float64Array (all −inf ⇒ −inf).
function _logSumExp(a: Float64Array): number {
  let mx = -Infinity;
  for (let i = 0; i < a.length; i++) if (a[i] > mx) mx = a[i];
  if (!Number.isFinite(mx)) return mx;          // all −inf (or +inf)
  let s = 0;
  for (let i = 0; i < a.length; i++) s += Math.exp(a[i] - mx);
  return mx + Math.log(s);
}

// Collect every externally-fed ref name reachable in an IR (for the
// atom-dependence check below). BOTH `self` and `%local` are collected:
// the bayesupdate expansion can name the kernel's parametric input either
// way (`self pars` in the inverse/LADJ but `%local _pars_` in the inlined
// marginal dist), and both are looked up by bare name in env (resolveRef).
function _collectSelfRefNames(ir: any, out: Set<string>): void {
  if (!ir || typeof ir !== 'object') return;
  if (ir.kind === 'ref' && (ir.ns === 'self' || ir.ns === '%local') && ir.name) { out.add(ir.name); return; }
  if (Array.isArray(ir.args)) for (const a of ir.args) _collectSelfRefNames(a, out);
  if (ir.kwargs) for (const k in ir.kwargs) _collectSelfRefNames(ir.kwargs[k], out);
  if (Array.isArray(ir.fields)) for (const f of ir.fields) _collectSelfRefNames(f && f.value, out);
  // A `let` binding graph: its assigns and body are part of the expression.
  if (ir.op === 'let') {
    for (const a of ir.assigns || []) _collectSelfRefNames(a && a.value, out);
    _collectSelfRefNames(ir.body, out);
  }
}

// One Monte-Carlo marginal estimate of log p(z | env), drawing M latents from
// `rng`. The retained innovation is inverted EXACTLY (bijection-registry) and
// the latent is integrated by Monte Carlo:
//   logp ≈ logsumexp_m[ logp_ret(u*_m) − ladj_fwd(u*_m) ] − log M
//   u*_m = f⁻¹(z; x_m),  x_m ~ marginalDistIR,  m = 1..M.
// Returns the estimate plus the advanced RNG state. Splitting this out lets
// the per-atom loop reuse the SAME starting `rng` for every atom (common
// random numbers) — see walkMcMarginal.
function _mcMarginalEstimate(node: any, z: number, M: number, rng: any, env: any) {
  // 1. Draw M marginalised latents x_m ~ marginalDistIR (sync, in-worker).
  const drawn = samplerLib.sampleLeafN(rng, node.marginalDistIR, env, [M]);
  const xcol = Float64Array.from(drawn.value);
  // 2. u*_m = inverseIR(z; x), one batched pass (the §20.10 vertical collapse).
  const zcol = new Float64Array(M);
  zcol.fill(z);
  const invRefs: any = { [node.outName]: zcol, [node.marginalRef]: xcol };
  const ustar = _asFloatColumn(samplerLib.evaluateExprN(node.inverseIR, invRefs, M, env), M);
  // 3. ladj_fwd(u*; x), one batched pass.
  const ladjRefs: any = { [node.retainedRef]: ustar, [node.marginalRef]: xcol };
  const ladj = _asFloatColumn(samplerLib.evaluateExprN(node.ladjIR, ladjRefs, M, env), M);
  // 4. Conditional log-density per latent: logp_ret(u*) − ladj_fwd(u*).
  //    Uniform innovation on [lo,hi]: logp_ret = −log(hi−lo) inside, −inf
  //    outside (the support mask bounding the fibre).
  const lo = node.retainedInterval[0], hi = node.retainedInterval[1];
  const logWidth = Math.log(hi - lo);
  const cond = new Float64Array(M);
  for (let m = 0; m < M; m++) {
    const u = ustar[m];
    cond[m] = (u >= lo && u <= hi && Number.isFinite(ladj[m]))
      ? (-logWidth - ladj[m]) : -Infinity;
  }
  // 5. logsumexp over the M innovations − log M.
  return { logp: _logSumExp(cond) - Math.log(M), state: drawn.state };
}

// Per-atom accessor for a refArray entry — mirrors walkLeaf's accessor build.
// A Value unwraps to a scalar (shape [N]) or a leading-axis slice (shape
// [N, …]); a plain JS array (e.g. per-atom record objects from
// measureToPerAtomRecords) indexes directly.
function _refAtomAccessor(v: any): (i: number) => any {
  if (valueLib.isComplexValue(v)) return (i: number) => valueLib._sliceRow(v, i);
  if (valueLib.isValue(v)) {
    const shape = v.shape, data = v.data;
    if (shape.length === 1) return (i: number) => data[i];
    const tail = shape.slice(1);
    const tailLen = tail.reduce((a: number, b: number) => a * b, 1);
    return (i: number) => ({ shape: tail, data: data.subarray(i * tailLen, (i + 1) * tailLen) });
  }
  return (i: number) => v[i];
}

function walkMcMarginal(ir: IRNode, value: any, refArrays: any, N: any, opts: any, acc: any, baseEnv: any, overlay: any) {
  const node: any = ir;
  const { head: z, rest } = consumeScalar(value);
  const M = ((opts && opts.mcMarginalizationCount) | 0) || 100;
  const rng = opts && opts.mcRng;
  if (!rng) {
    throw new Error('density: mcmarginal requires the worker RNG (opts.mcRng) — '
      + 'the logDensityN handler must thread it (Monte Carlo marginalisation '
      + 'draws latents in-worker)');
  }
  // Atom-dependence: which self-refs in the marginal dist / inverse / LADJ
  // arrive PER-ATOM (in refArrays)? If any, the marginal differs per atom —
  // the hierarchical/posterior case (each prior particle carries its own θ,
  // e.g. `pars`). None → the atom-independent profile case (θ in session env).
  const refKeys = refArrays ? Object.keys(refArrays) : [];
  let perAtomKeys: string[] | null = null;
  if (refKeys.length > 0) {
    const names = new Set<string>();
    _collectSelfRefNames(node.marginalDistIR, names);
    _collectSelfRefNames(node.inverseIR, names);
    _collectSelfRefNames(node.ladjIR, names);
    const pk = refKeys.filter((k) => k !== node.outName && names.has(k));
    if (pk.length > 0) perAtomKeys = pk;
  }

  if (!perAtomKeys) {
    // Atom-independent: one estimate fanned out to every atom (iid ⇒ walkIid
    // sums events). Thread the RNG forward so successive events draw fresh.
    const env = Object.assign({}, baseEnv);
    if (overlay) Object.assign(env, overlay);
    const est = _mcMarginalEstimate(node, z, M, rng, env);
    opts.mcRng = est.state;
    for (let i = 0; i < N; i++) acc[i] += est.logp;
    return rest;
  }

  // Per-atom MC marginal (posterior / hierarchical): for each atom build an
  // env carrying that atom's refs and estimate log p(z | θ_i). COMMON RANDOM
  // NUMBERS — every atom reuses the SAME starting `rng` for this event, so the
  // M latents share standard innovations and differ across atoms ONLY through
  // θ_i. The MC noise is then common-mode and largely cancels in the relative
  // posterior weights (otherwise independent per-atom noise makes the
  // importance weights pathological). The stream is advanced once (post-draw
  // state) so the next event draws fresh latents.
  const accessors: Record<string, (i: number) => any> = {};
  for (const k of perAtomKeys) accessors[k] = _refAtomAccessor(refArrays[k]);
  let advanced = rng;
  for (let i = 0; i < N; i++) {
    const env = Object.assign({}, baseEnv);
    for (const k of perAtomKeys) env[k] = accessors[k](i);
    if (overlay) Object.assign(env, overlay);
    const est = _mcMarginalEstimate(node, z, M, rng, env);
    advanced = est.state;
    acc[i] += est.logp;
  }
  opts.mcRng = advanced;
  return rest;
}

// evaluateExprN may return a Float64Array(count) (batched), a number (atom-
// independent broadcast), or a shape-[count] Value. Normalise to a length-M
// Float64Array for the MC reduction.
function _asFloatColumn(r: any, M: number): Float64Array {
  if (r && r.BYTES_PER_ELEMENT !== undefined && r.length === M) return r;
  if (typeof r === 'number') { const a = new Float64Array(M); a.fill(r); return a; }
  if (r && Array.isArray(r.shape) && r.data && r.data.BYTES_PER_ELEMENT !== undefined
      && r.shape.length === 1 && r.shape[0] === M) return r.data;
  if (Array.isArray(r) && r.length === M) return Float64Array.from(r);
  throw new Error('density: mcmarginal batched evaluation produced an '
    + 'unexpected shape (expected length-' + M + ' column)');
}

// Pack a parameter value into one row-major buffer. Evaluation yields a
// Value, a JS array of Values (`rows[idx]`), or per-atom arrays of either.
function _packNestedParam(v: any): { shape: number[]; data: Float64Array } | null {
  if (typeof v === 'number' || typeof v === 'boolean') return { shape: [], data: Float64Array.of(+v) };
  if (valueLib.isValue(v)) {
    if (valueLib.isComplexValue(v)) return null;
    const d = valueLib._logicalDense(v);
    return { shape: d.shape, data: d.data };
  }
  if (v && v.BYTES_PER_ELEMENT !== undefined) return { shape: [v.length], data: Float64Array.from(v) };
  if (!Array.isArray(v) || v.length === 0) return null;
  const parts = v.map(_packNestedParam);
  const inner = parts[0]?.shape;
  if (!inner || parts.some((q: any) => !q || q.shape.length !== inner.length
      || q.shape.some((d: number, k: number) => d !== inner[k]))) return null;
  const size = parts[0]!.data.length;
  const data = new Float64Array(parts.length * size);
  parts.forEach((q: any, k: number) => data.set(q.data, k * size));
  return { shape: [parts.length, ...inner], data };
}

// §08 declares some parameters as vectors or matrices (Categorical's p). §04
// broadcasting iterates only the outer axes, so the trailing `rank` axes form
// one cell, which the accessor returns as a subarray.
function _broadcastCellParam(v: any, usesAtom: boolean, N: number, rank: number, errCtx: string): {
  axes: number[]; accessor: (i: number, j: number) => Float64Array;
} {
  const packed = _packNestedParam(v);
  if (!packed || packed.shape.length < rank) {
    throw new Error('density: ' + errCtx + ' needs an array of rank ' + rank
      + ' in each broadcast cell');
  }
  const atomBatched = usesAtom && packed.shape.length > rank && packed.shape[0] === N;
  const shape = atomBatched ? packed.shape.slice(1) : packed.shape;
  const axes = shape.slice(0, shape.length - rank);
  const cellSize = shape.slice(shape.length - rank).reduce((a: number, b: number) => a * b, 1);
  const atomStride = atomBatched ? axes.reduce((a: number, b: number) => a * b, 1) * cellSize : 0;
  const data = packed.data;
  return {
    axes,
    accessor: (i, j) => data.subarray(i * atomStride + j * cellSize, i * atomStride + (j + 1) * cellSize),
  };
}

// ---- Kernel-broadcast: array-valued independent product measure ----
//
// `broadcast(Dist, c1, c2, …)` (spec §04 sec:higher-order) — independent
// product of `Dist(params_j)` at each j ∈ [0, K). Density at a
// length-K observation y is the SUM of per-element logpdfs:
//
//   logp(y | broadcast(Dist, args)) = Σ_j logpdf_Dist(y[j]; params_j)
//
// Per-atom (outer batch axis i ∈ [0, N)): each parameter expression may
// reference per-atom prior refs (refArrays / overlay), so the effective
// params at (i, j) are evaluated from each arg's resolved shape:
//
//   atom-indep scalar  (number / Value shape=[])    → const value
//   atom-indep K-vec   (Value shape=[K] / Array)    → data[j]
//   per-atom  scalar   (Float64Array(N) / [N])      → data[i]
//   per-atom  K-vec    (Value shape=[N, K])         → data[i*K + j]
//
// This is the natural batched shape (engine-concepts §2.1: leading axis
// is the batch). `evaluateExprN` already produces these shapes; the
// walker just dispatches accessors off them. Singleton intrinsic axes
// (length 1) broadcast across K, mirroring matKernelBroadcast.
//
// Hot path: when NO parameter expression touches a per-atom ref, the
// per-element sum is constant in i — compute it once, fan out to acc[i].
// This is the same atom-indep short-circuit walkLeaf / walkMultivariate
// take when refArrays is empty for them.
//
// FlatPDL note: per-element dispatch goes through
// `densityPrims.builtinLogdensityofPositional`, the same primitive
// walkLeaf uses — same numbers, same cross-engine ABI.
// Build the (i, j) → number accessor for one already-evaluated broadcast
// parameter value `v` (the result of `evaluateExprN`), dispatching on its
// runtime shape exactly as the inline per-parameter loop in `walkBroadcast`
// used to (factored out so `walkKernelBroadcastMeasureKernel`'s user-kernel
// path can share it instead of re-deriving the same shape dispatch).
// `errCtx` labels the parameter in a thrown message (e.g.
// "broadcast(Normal) parameter 'mu'").
function _broadcastParamAccessor(v: any, usesAtom: boolean, N: any, errCtx: string): (i: number, j: number) => number {
  if (typeof v === 'number') {
    const val = +v;
    return (_i, _j) => val;
  }
  if (typeof v === 'boolean') {
    const val = v ? 1 : 0;
    return (_i, _j) => val;
  }
  if (valueLib.isValue(v)) {
    const shape = v.shape;
    const data = v.data;
    if (shape.length === 0) {
      const val = data[0];
      return (_i, _j) => val;
    }
    if (shape.length === 1) {
      // Length-N is ambiguous when N === K; `usesAtom` is the
      // disambiguator: a per-atom expression always produces leading-N.
      // The canonical `valueLib.isAtomBatched` predicate consults
      // outerRank too (P3) so a producer-tagged value is honoured.
      if (usesAtom && valueLib.isAtomBatched(v, N)) {
        return (i, _j) => data[i];
      }
      const K1 = shape[0];
      if (K1 === 1) {
        const val = data[0];
        return (_i, _j) => val;
      }
      return (_i, j) => data[j];
    }
    if (valueLib.isAtomBatched(v, N) && shape.length >= 2) {
      // Atom-batched: shape = [N, d1, ..., dm]. Collection axes = shape[1..].
      // Pi = d1 * d2 * ... * dm (flat size per atom).
      let Pi = 1;
      for (let k = 1; k < shape.length; k++) Pi *= shape[k];
      if (Pi === 1) {
        return (i, _j) => data[i];
      }
      const stride = Pi;
      return (i, j) => data[i * stride + j];
    }
    if (!valueLib.isAtomBatched(v, N) && shape.length >= 2) {
      // Atom-indep multi-dim: shape = [d1, ..., dm].
      // Pi = ∏ shape (flat size).
      let Pi = 1;
      for (let k = 0; k < shape.length; k++) Pi *= shape[k];
      if (Pi === 1) {
        const val = data[0];
        return (_i, _j) => val;
      }
      return (_i, j) => data[j];
    }
    throw new Error('density: ' + errCtx + ' resolved to unsupported shape '
      + JSON.stringify(shape) + ' (expected scalar / [K] / [N] / [N, K] / [d1,d2,...] / [N,d1,...])');
  }
  if (v && v.BYTES_PER_ELEMENT !== undefined && typeof v.length === 'number') {
    const data: any = v;
    if (usesAtom && valueLib.isAtomBatched(v, N)) {
      return (i, _j) => data[i];
    }
    const Kv = data.length;
    if (Kv === 1) {
      const val = data[0];
      return (_i, _j) => val;
    }
    return (_i, j) => data[j];
  }
  if (Array.isArray(v)) {
    const Karr = v.length;
    if (Karr === 1) {
      const val = +v[0];
      return (_i, _j) => val;
    }
    const arr = v;
    return (_i, j) => +arr[j];
  }
  throw new Error('density: ' + errCtx + ' resolved to non-numeric value (type ' + (typeof v) + ')');
}

function walkBroadcast(ir: IRNode, value: any, refArrays: any, N: any, opts: any, acc: any, baseEnv: any, overlay: any,
  grouped?: PredictorRows): any {
  const args = ir.args || [];
  if (args.length < 1) {
    throw new Error('density: broadcast requires at least the kernel head arg');
  }
  // Kernel head must name a built-in sampleable distribution. Same
  // restriction matKernelBroadcast / classifyKernelBroadcast accept.
  const hd: any = args[0];
  // Composite measure-valued kernel head (spec §04): a
  // `functionof` whose BODY is a measure expression (normalize/superpose/
  // weighted/… of sampleable leaves, or a bare distribution leaf) IS a
  // Markov kernel — broadcast(kernel, col) is then the independent product
  // measure, density = Σ per-atom-cell log-densities. The production shape
  // is an INLINE functionof (materialiser-shared's inlineBoundaryDerivations
  // splices the binding's body in before the worker hand-off, and
  // derivations.ts's `_expandStructural` broadcast case now additionally
  // expands any measure-position self-refs INSIDE that body, e.g. `bkg` /
  // `sig`, the same way a top-level measure's components already resolve);
  // a bare self-ref head is the test-only `opts.resolveMeasureRef` escape
  // hatch. A GENERATIVE value-expression body (§06 case 3 — closes over an
  // internal draw, e.g. the `transport` model) does NOT classify here (its
  // op isn't measure-shaped), so it falls through unchanged to the existing
  // loud refusal below — no silent Monte-Carlo fallback.
  let fnHead: any = null;
  if (hd && hd.kind === 'call' && hd.op === 'functionof'
      && Array.isArray(hd.params) && hd.body) {
    fnHead = hd;
  } else if (hd && hd.kind === 'ref' && hd.ns === 'self'
      && typeof (opts && opts.resolveMeasureRef) === 'function') {
    try {
      const headIR = opts.resolveMeasureRef(hd.name);
      if (headIR && headIR.kind === 'call' && headIR.op === 'functionof'
          && Array.isArray(headIR.params) && headIR.body) {
        fnHead = headIR;
      }
    } catch (_) { /* resolver may throw for non-bindings; ignore */ }
  }
  if (fnHead && fnHead.body && fnHead.body.kind === 'call'
      && ((OP_HANDLERS as any)[fnHead.body.op] || samplerLib.isKnownDistribution(fnHead.body.op))) {
    return walkKernelBroadcastMeasureKernel(ir, fnHead, value, refArrays, N, opts, acc, baseEnv, overlay);
  }
  let kernelName: string | null = null;
  if (hd && hd.kind === 'ref' && hd.ns === 'self') kernelName = hd.name;
  // Module-qualified distribution head (e.g. `hepphys.ContinuedPoisson`,
  // ns:'particle-physics'): resolve by name — a distribution's density lives
  // in the shared REGISTRY regardless of its spec §09 module membership.
  // Gated on isKnownDistribution so a module FUNCTION ref can never be
  // mistaken for a kernel head.
  else if (hd && hd.kind === 'ref' && hd.name && (samplerLib.isKnownDistribution(hd.name)
      || require('./regression.ts').NAMES.has(hd.name))) kernelName = hd.name;
  else if (hd && hd.kind === 'lit' && typeof hd.value === 'string') kernelName = hd.value;
  // Reuse the general per-cell kernel walker for vector/matrix-valued leaves.
  if (kernelName && (OP_HANDLERS as any)[kernelName] === walkMultivariate) {
    const params = densityPrims.MV_PARAM_NAMES[kernelName];
    const body = { kind: 'call', op: kernelName,
      args: params.map((name: string) => ({ kind: 'ref', ns: '%local', name })) };
    return walkKernelBroadcastMeasureKernel(ir, { params, paramKwargs: params, body }, value, refArrays, N, opts, acc, baseEnv, overlay);
  }
  if (!kernelName || !samplerLib.isKnownDistribution(kernelName)) {
    // A user-kernel head (not a built-in distribution) reaching the density
    // path is, in the generative-bodied case (engine-concepts §21), the
    // INTRACTABLE-density situation spec §06 case 3 calls out: the kernel
    // body is `lawof(<value-expr-with-internal-draw>)` — a non-bijective
    // transform that MARGINALISES the internal draw, so its pushforward
    // density has no closed form. We refuse LOUDLY with the actionable
    // §06 guidance rather than ever returning a silent NaN. `resolve-
    // MeasureRef` (when supplied) lets us recognise the user-kernel head;
    // without it, the generic refusal still fires (never silent).
    const resolver = opts && opts.resolveMeasureRef;
    let headIsUserKernel = false;
    if (kernelName && typeof resolver === 'function') {
      try {
        const headIR = resolver(kernelName);
        headIsUserKernel = !!(headIR && headIR.kind === 'call'
          && headIR.op === 'functionof');
      } catch (_) { /* resolver may throw for non-bindings; ignore */ }
    }
    if (headIsUserKernel) {
      throw new Error('density: broadcast head \'' + kernelName + '\' is a '
        + 'user-defined kernel, not a built-in distribution. If its body is a '
        + 'generative value-expression that closes over an internal draw '
        + '(engine-concepts §21), its pushforward marginalises that draw and '
        + 'has NO tractable density (spec §06 case 3: the density of the '
        + 'pushforward of an unannotated non-bijection is a static error). '
        + 'Wrap the deterministic map with bijection(f, f_inv, logvolume) to '
        + 'enable the closed-form pushforward density, or opt into a Monte '
        + 'Carlo density estimate. (Sampling/DRAW of this kernel works via '
        + 'the generative kernel-broadcast executor.)');
    }
    throw new Error('density: unsupported broadcast density because '
      + (kernelName ? "'" + kernelName + "'" : 'the broadcast function')
      + ' is not a built-in distribution kernel');
  }
  const entry = samplerLib.lookupDistribution({ kind: 'call', op: kernelName });
  const paramNames: string[] = entry.params;
  const aliases: Record<string, string> = entry.aliases || {};
  const positional: any[] = args.slice(1);
  const kwargsIR: Record<string, any> = (ir as any).kwargs || {};
  const usingKwargs = Object.keys(kwargsIR).length > 0;
  // Map each declared parameter to its IR (kwargs > positional).
  const paramIRs: any[] = new Array(paramNames.length);
  for (let i = 0; i < paramNames.length; i++) {
    const p = paramNames[i];
    if (Object.prototype.hasOwnProperty.call(kwargsIR, p)) {
      paramIRs[i] = kwargsIR[p];
    } else if (aliases[p] && Object.prototype.hasOwnProperty.call(kwargsIR, aliases[p])) {
      paramIRs[i] = kwargsIR[aliases[p]];
    } else if (!usingKwargs && i < positional.length) {
      paramIRs[i] = positional[i];
    } else {
      throw new Error("density: broadcast(" + kernelName + ") missing parameter '"
        + p + "'");
    }
  }
  const reduction = getOptimization('density.fixedLikelihood') ? opts[FIXED_OBSERVATIONS] : null;
  if (!grouped && reduction && !opts.pointsBatched
      && (kernelName === 'Bernoulli' || kernelName === 'Binomial' || kernelName === 'Poisson')) {
    const plan = reduction.groupRows(ir, value, paramIRs);
    if (plan && predictorRows.matches(plan, refArrays, N, baseEnv, overlay)) {
      // Only commit a complete grouped score. The full walker retains the
      // original shape checks and parameter diagnostics on a fallback.
      const scores = new Float64Array(N);
      try {
        if (walkBroadcast(ir, value, refArrays, N, opts, scores, baseEnv, overlay, plan) === null) {
          for (let i = 0; i < N; i++) if (scores[i] !== 0) acc[i] += scores[i];
          return null;
        }
      } catch (_) { /* Retry in original observation order. */ }
    }
  }
  // Evaluate each parameter expression once over the atom batch. The
  // resulting shape and captured refs classify the accessor pattern.
  // Observed joint fields in overlay replace sample columns during scoring.
  const refNames: string[] = refArrays ? Object.keys(refArrays).filter(
    name => !overlay || !Object.prototype.hasOwnProperty.call(overlay, name)) : [];
  const evalOpts = overlay ? { overlay } : undefined;
  const overlayNames = overlay ? Object.keys(overlay) : [];
  const accessors: Array<(i: number, j: number) => any> = new Array(paramNames.length);
  const paramAxes: number[][] = new Array(paramNames.length);
  const paramRanks: Record<string, number> = DISTRIBUTION_PARAM_RANKS[kernelName] || {};
  const perAtomFlags: boolean[] = new Array(paramNames.length);
  const paramVals: any[] = new Array(paramNames.length);
  const sharedParams: boolean[] | null = reduction ? new Array(paramNames.length) : null;
  let anyAtomDep = false;
  for (let pi = 0; pi < paramNames.length; pi++) {
    const pIR = (grouped?.parameters ?? paramIRs)[pi];
    const candidate = reduction?.fixedParameter(pIR);
    const fixed = candidate && !candidate.refs.some((name: string) => refNames.includes(name) || overlayNames.includes(name))
      ? candidate : null;
    const v: any = fixed ? fixed.value : samplerLib.evaluateExprN(pIR, refArrays, N, baseEnv, evalOpts);
    paramVals[pi] = v;
    // §04 collection axes belong to the value. A leading dimension equal
    // to N is not evidence of an atom axis; only per-atom references are.
    const usesAtom = !fixed && _preparedExprUsesAny(pIR, refNames, opts);
    perAtomFlags[pi] = usesAtom;
    const errCtx = "broadcast(" + kernelName + ") parameter '" + paramNames[pi] + "'";
    const rank = paramRanks[paramNames[pi]] || 0;
    if (kernelName === 'Uniform') {
      // The argument is a collection of sets, one per scalar draw.
      const cell = bcAxes.cellAccessor(v, usesAtom, N);
      accessors[pi] = cell.accessor;
      paramAxes[pi] = cell.axes;
    } else if (rank > 0) {
      const cell = _broadcastCellParam(v, usesAtom, N, rank, errCtx);
      accessors[pi] = cell.accessor;
      paramAxes[pi] = cell.axes;
    } else {
      accessors[pi] = _broadcastParamAccessor(v, usesAtom, N, errCtx);
      paramAxes[pi] = shared.collectionAxesOf(v, N, usesAtom) || [];
    }
    if (sharedParams) sharedParams[pi] = (rank === 0 && fixed?.scalar !== undefined)
      || paramAxes[pi].every((dim: number) => dim === 1);
    if (usesAtom) anyAtomDep = true;
  }
  // A rate written exp.(eta) is scored from eta in the cells where it rounds
  // to 0 or below the normal range. Evaluate eta only once such a cell turns up.
  const rateIndex = kernelName === 'Poisson' || kernelName === 'ContinuedPoisson' ? paramNames.indexOf('rate') : -1;
  const logRateIR = rateIndex >= 0 ? writtenLogRate((grouped?.parameters ?? paramIRs)[rateIndex]) : null;
  let logRateAt: ((i: number, j: number) => number) | null = null;
  const logRate = (i: number, j: number): number => {
    if (!logRateAt) {
      const v = samplerLib.evaluateExprN(logRateIR, refArrays, N, baseEnv, evalOpts);
      logRateAt = _broadcastParamAccessor(v, _preparedExprUsesAny(logRateIR, refNames, opts), N,
        'broadcast(' + kernelName + ') log rate');
    }
    return logRateAt(i, j);
  };
  // Build collection axes per param, resolve broadcast axes, get output axes + strides.
  const resolved = bcAxes.resolveBroadcastAxes(
    paramNames.map((p: string, pi: number) => ({ name: p, collectionAxes: paramAxes[pi] })));
  const axes: number[] = resolved.axes;
  const Ktot: number = axes.reduce((a: number, b: number) => a * b, 1);
  if (grouped && (axes.length !== 1 || Ktot !== grouped.observations.length)) return value;

  // §04 fixed splats and scalar/singleton inputs encode the same rank-1
  // product as IID. Reduce only when every parameter is proved shared;
  // generated or varying vectors retain the existing broadcast scorer.
  if (reduction && !grouped && axes.length === 1 && Ktot > 1 && sharedParams!.every(Boolean)) {
    const reduced = new Float64Array(anyAtomDep ? N : 1);
    let complete = true;
    for (let i = 0; i < reduced.length; i++) {
      const params = accessors.map(accessor => accessor(i, 0));
      if (logRateIR && rateUnderflowed(params[rateIndex])) { complete = false; break; }
      const score = reduction.reduce(ir, value, Ktot, params, kernelName);
      if (score === null) { complete = false; break; }
      reduced[i] = score;
    }
    if (complete) {
      for (let i = 0; i < N; i++) acc[i] += reduced[anyAtomDep ? i : 0];
      const length = valueLib.isValue(value) ? value.shape[0] : value?.length;
      return length === Ktot ? null : consumeVector(value, Ktot).rest;
    }
  }

  // Consume the nested [d1]...[dm] variate into a flat row-major scalar buffer.
  const { cells, rest } = grouped ? { cells: grouped.observations, rest: null } : flattenNestedVariate(value, axes);
  const blp = kernelName === 'Binomial' ? binomialLogpdf(ir) : densityPrims.builtinLogdensityofPositional;
  const P = paramNames.length;
  const params = new Array(P);
  const logitsIR = kernelName === 'Categorical' || kernelName === 'Categorical0'
    ? linkArgument(paramIRs[0], 'softmax') : null;
  let logitsAt: ((i: number, j: number) => Float64Array) | undefined;
  const cellLogpdf = (i: number, coord: number[], x: number): number => {
    if (kernelName === 'Uniform') return densityPrims.builtinLogdensityof(kernelName, { support: params[0] }, x);
    if (logitsIR) {
      const score = blp(kernelName, params, x);
      const index = underflowedCategory(kernelName, params[0], x);
      if (index < 0) return score;
      if (!logitsAt) {
        const v = samplerLib.evaluateExprN(logitsIR, refArrays, N, baseEnv, evalOpts);
        logitsAt = _broadcastCellParam(v, _preparedExprUsesAny(logitsIR, refNames, opts), N, 1, 'categorical logits').accessor;
      }
      const logits = logitsAt(i, bcAxes.coordToOffset(coord, resolved.strides.p));
      return samplerLib._internal.ARITH_OPS.logsoftmax(logits).data[index];
    }
    if (!logRateIR || !rateUnderflowed(params[rateIndex])) return blp(kernelName, params, x);
    const eta = logRate(i, bcAxes.coordToOffset(coord, resolved.strides[paramNames[rateIndex]]));
    return eta === -Infinity ? blp(kernelName, params, x) : underflowedRateLogpdf(blp, kernelName, x, eta);
  };
  if (grouped) {
    // The compact plate has one collection axis and the same cell density.
    const strides = paramNames.map(name => resolved.strides[name][0]);
    const coord = [0];
    const atoms = anyAtomDep ? N : Math.min(N, 1);
    for (let i = 0; i < atoms; i++) {
      let total = 0;
      for (let cell = 0; cell < Ktot; cell++) {
        coord[0] = cell;
        for (let p = 0; p < P; p++) params[p] = accessors[p](i, cell * strides[p]);
        total += grouped.multiplicities[cell] * cellLogpdf(i, coord, cells[cell]);
      }
      if (anyAtomDep) acc[i] += total;
      else if (total !== 0) for (let dst = 0; dst < N; dst++) acc[dst] += total;
    }
    return null;
  }

  // §04 independent products and §08 Normal: a scalar or singleton scale is
  // shared across the observation plate. Prepare the existing logpdf formula
  // once per atom, retaining the ordinary path for invalid parameters.
  if (kernelName === 'Normal' && Ktot > 1
      && resolved.strides.sigma.every((stride: number) => stride === 0)
      && getOptimization('density.sharedParameters')) {
    const atoms = anyAtomDep ? N : Math.min(N, 1);
    for (let i = 0; i < atoms; i++) {
      const sigma = accessors[1](i, 0);
      const prepared = Number.isFinite(sigma) && sigma > 0 ? prepareLogpdf(entry, [0, sigma]) : null;
      let total = 0;
      for (let cell = 0; cell < Ktot; cell++) {
        const coord = bcAxes.cellToCoord(cell, axes);
        const mu = accessors[0](i, bcAxes.coordToOffset(coord, resolved.strides.mu));
        total += prepared ? prepared(cells[cell] - mu) : blp(kernelName, [mu, sigma], cells[cell]);
      }
      if (anyAtomDep) acc[i] += total;
      else if (total !== 0) for (let dst = 0; dst < N; dst++) acc[dst] += total;
    }
    return rest;
  }

  if (!anyAtomDep) {
    // Atom-indep: compute the sum once, fan out.
    let total = 0;
    for (let cell = 0; cell < Ktot; cell++) {
      const coord = bcAxes.cellToCoord(cell, axes);
      for (let pi = 0; pi < P; pi++) {
        params[pi] = accessors[pi](0, bcAxes.coordToOffset(coord, resolved.strides[paramNames[pi]]));
      }
      total += cellLogpdf(0, coord, cells[cell]);
    }
    if (total !== 0) for (let i = 0; i < N; i++) acc[i] += total;
    return rest;
  }
  // Per-atom × per-cell loop.
  for (let i = 0; i < N; i++) {
    let total = 0;
    for (let cell = 0; cell < Ktot; cell++) {
      const coord = bcAxes.cellToCoord(cell, axes);
      for (let pi = 0; pi < P; pi++) {
        params[pi] = accessors[pi](i, bcAxes.coordToOffset(coord, resolved.strides[paramNames[pi]]));
      }
      total += cellLogpdf(i, coord, cells[cell]);
    }
    acc[i] += total;
  }
  return rest;
}

// The collection axes of one broadcast argument and an accessor for its cell
// at atom i, row-major offset j. §03 keeps a vector of vectors (a JS array or
// an outerRank-tagged Value) distinct from a matrix: only the axes of its
// first nesting level iterate, and each cell is a whole inner array.
function _broadcastCellAccessor(v: any, usesAtom: boolean, N: number): {
  axes: number[]; accessor: (i: number, j: number) => any;
} {
  return bcAxes.cellAccessor(v, usesAtom, N);
}

// Split a broadcast variate into its cells along `axes`, row-major, leaving
// each cell whole. Returns the cells and the unconsumed tail of the outer axis.
function peelBroadcastCells(value: any, axes: number[]): { cells: any[]; rest: any } {
  if (axes.length === 0) return { cells: [value], rest: null };
  const cells: any[] = [];
  const length = (node: any): number => Array.isArray(node) || node?.BYTES_PER_ELEMENT !== undefined
    ? node.length : valueLib.isValue(node) && node.shape.length > 0 ? node.shape[0] : -1;
  const at = (node: any, k: number, depth: number): any => {
    if (valueLib.isValue(node)) return valueLib._sliceRow(node, k);
    if (node.BYTES_PER_ELEMENT !== undefined && depth + 1 < axes.length) {
      // A flat typed array holds the remaining axes row-major.
      const block = axes.slice(depth + 1).reduce((a: number, b: number) => a * b, 1);
      return node.subarray(k * block, (k + 1) * block);
    }
    return node[k];
  };
  const peel = (node: any, depth: number): void => {
    if (depth === axes.length) { cells.push(node); return; }
    const n = node?.BYTES_PER_ELEMENT !== undefined && depth + 1 < axes.length
      ? node.length / axes.slice(depth + 1).reduce((a: number, b: number) => a * b, 1) : length(node);
    if (!(n >= axes[depth])) {
      throw new Error('density: broadcast variate axis ' + depth + ' wants ' + axes[depth]
        + ' entries, got ' + (n < 0 ? (node == null ? 'null' : typeof node) : n));
    }
    for (let k = 0; k < axes[depth]; k++) peel(at(node, k, depth), depth + 1);
  };
  peel(value, 0);
  const total = length(value), first = axes[0];
  if (value?.BYTES_PER_ELEMENT !== undefined && axes.length > 1) {
    const used = axes.reduce((a: number, b: number) => a * b, 1);
    return { cells, rest: value.length > used ? value.subarray(used) : null };
  }
  if (total <= first) return { cells, rest: null };
  if (Array.isArray(value) || value.BYTES_PER_ELEMENT !== undefined) {
    return { cells, rest: Array.isArray(value) ? value.slice(first) : value.subarray(first) };
  }
  const dense = valueLib._logicalDense(value);
  const row = dense.shape.slice(1).reduce((a: number, b: number) => a * b, 1);
  const tail: any = { shape: [total - first, ...dense.shape.slice(1)], data: dense.data.subarray(first * row) };
  valueLib.setLevels(tail, valueLib.levelAxesOf(dense));
  return { cells, rest: tail };
}

// ---- Kernel-broadcast: composite MEASURE-valued user kernel head ----
//
// broadcast(kernel, col) where `kernel` is a `functionof` whose BODY is a
// composite measure (normalize/superpose/weighted/… of sampleable leaves,
// or a bare distribution leaf) — spec §04: such a functionof IS a Markov
// kernel, so the broadcast is the independent product measure. Density at
// a length-K observation is the SUM of per-cell log-densities, each scored
// by binding the kernel's declared param(s) to that cell's input and
// recursing the EXISTING measure-density walker (`walkAcc`) on the body at
// that cell's datum — the same composite-measure scorer a plain (non-
// broadcast) `normalize(superpose(weighted(...)))` binding already uses
// (mixture-normalize-scorer.test.ts).
//
// Differs from the builtin-distribution path (`walkBroadcast` above) only
// in HOW a cell's log-density is computed: instead of one primitive call
// (`builtinLogdensityofPositional`), each cell recurses the general walker
// on the kernel body — the price of a user-defined (rather than catalogued)
// per-cell distribution. Parameter-shape classification, axis resolution,
// and the atom-indep hot-path short-circuit are otherwise identical to the
// builtin path (and share `_broadcastParamAccessor`).
function walkKernelBroadcastMeasureKernel(ir: IRNode, fnHead: any, value: any, refArrays: any, N: any, opts: any, acc: any, baseEnv: any, overlay: any): any {
  const args = ir.args || [];
  // Internal placeholder names the body's refs use (e.g. `_p_` for a
  // `fn(_)`-sugared single-arg lambda); surface kwarg names a caller's
  // `kernel.(p = …)` dot-call would use (e.g. `p`) — mirrors the surface→
  // internal kwarg mapping sampler.ts's self-target-call arm uses (PR #92).
  const internalNames: string[] = fnHead.params;
  const surfaceNames: string[] = fnHead.paramKwargs || fnHead.params;
  const P = internalNames.length;
  const positional: any[] = args.slice(1);
  const kwargsIR: Record<string, any> = (ir as any).kwargs || {};
  const usingKwargs = Object.keys(kwargsIR).length > 0;
  const paramIRs: any[] = new Array(P);
  for (let i = 0; i < P; i++) {
    const surface = surfaceNames[i] || internalNames[i];
    if (Object.prototype.hasOwnProperty.call(kwargsIR, surface)) {
      paramIRs[i] = kwargsIR[surface];
    } else if (Object.prototype.hasOwnProperty.call(kwargsIR, internalNames[i])) {
      paramIRs[i] = kwargsIR[internalNames[i]];
    } else if (!usingKwargs && i < positional.length) {
      paramIRs[i] = positional[i];
    } else {
      throw new Error("density: broadcast kernel missing parameter '" + surface + "'");
    }
  }

  const refNames: string[] = refArrays ? Object.keys(refArrays).filter(
    name => !overlay || !Object.prototype.hasOwnProperty.call(overlay, name)) : [];
  const evalOpts = overlay ? { overlay } : undefined;
  const accessors: Array<(i: number, j: number) => any> = new Array(P);
  const paramAxes: number[][] = new Array(P);
  let anyAtomDep = false;
  for (let pi = 0; pi < P; pi++) {
    const pIR = paramIRs[pi];
    const v: any = samplerLib.evaluateExprN(pIR, refArrays, N, baseEnv, evalOpts);
    const usesAtom = _preparedExprUsesAny(pIR, refNames, opts);
    if (usesAtom) anyAtomDep = true;
    const cell = _broadcastCellAccessor(v, usesAtom, N);
    accessors[pi] = cell.accessor;
    paramAxes[pi] = cell.axes;
  }

  // A per-atom ref reachable from the BODY (not just from a broadcast
  // argument) makes the score atom-dependent too: a kernel BOUNDARY like
  // `lam` varies per atom under `logdensityof(L, …)`, so the fan-out-once
  // path below would score every atom at atom 0's value.
  if (_preparedExprUsesAny(fnHead.body, refNames, opts)) anyAtomDep = true;

  const resolved = bcAxes.resolveBroadcastAxes(
    internalNames.map((nm: string, pi: number) => ({ name: nm, collectionAxes: paramAxes[pi] })));
  const axes: number[] = resolved.axes;
  const Ktot: number = axes.reduce((a: number, b: number) => a * b, 1);

  // §04 broadcast iterates only the collection axes. A cell may itself be an
  // array or record (a joint or iid body), so peel the axes, not the leaves.
  const { cells, rest } = peelBroadcastCells(value, axes);

  // Score one atom across all cells: bind the kernel's declared param(s) to
  // each cell's input value(s), then recurse the EXISTING measure-density
  // walker on the (inline, already-fully-expanded — derivations.ts's
  // `_expandStructural` broadcast case resolves any nested measure-position
  // refs like a mixture's component names ahead of time) body, scoring it
  // as a single N=1 point at this cell's datum. Env lookups resolve by
  // plain name regardless of `ns` (self / %local), so binding the params
  // directly on a callEnv object is sufficient — no literal substitution
  // needed (contrast walkWeighted's functionof-weight case, which threads a
  // per-atom scalar into the OUTER N-atom batch rather than a fresh N=1
  // sub-walk).
  function scoreAtom(i: number): number {
    const callEnv: any = Object.assign({}, baseEnv);
    if (overlay) Object.assign(callEnv, overlay);
    // Atom i's value of every per-atom ref, so a body ref that is fed as a
    // refArray rather than a fixed-phase value resolves in the N=1 sub-walk
    // — a `kernelof(…, lam = lam)` BOUNDARY threaded through `likelihoodof`,
    // or any stochastic ancestor of a component's parameter. Bound BEFORE
    // the kernel formals so a formal always wins on a name clash. Same
    // per-atom env convention `walkMvBuiltin` uses.
    for (let j = 0; j < refNames.length; j++) {
      const v = refArrays[refNames[j]];
      callEnv[refNames[j]] = valueLib.isValue(v) ? _atomSlice(v, i) : v[i];
    }
    const cellAcc = new Float64Array(1);
    let total = 0;
    // Only the formal parameters vary across cells. Reuse this atom's
    // private environment and accumulator, overwriting every formal.
    for (let cell = 0; cell < Ktot; cell++) {
      const coord = bcAxes.cellToCoord(cell, axes);
      // Compiled value memoization keys on env identity within a point.
      const cellEnv = callEnv.__bodyEval ? Object.assign({}, callEnv) : callEnv;
      for (let pi = 0; pi < P; pi++) {
        cellEnv[internalNames[pi]] = accessors[pi](i, bcAxes.coordToOffset(coord, resolved.strides[internalNames[pi]]));
      }
      cellAcc[0] = 0;
      const cellRest = walkAcc(fnHead.body, cells[cell], {}, 1, opts, cellAcc, cellEnv, undefined);
      if (!isEmptyRest(cellRest)) {
        throw new Error('density: broadcast kernel cell ' + cell + ' did not fully consume its value');
      }
      total += cellAcc[0];
    }
    return total;
  }

  if (!anyAtomDep) {
    // Atom-indep: compute the sum once, fan out.
    const total = scoreAtom(0);
    if (total !== 0) for (let i = 0; i < N; i++) acc[i] += total;
    return rest;
  }
  // Per-atom × per-cell loop.
  for (let i = 0; i < N; i++) {
    acc[i] += scoreAtom(i);
  }
  return rest;
}

// ---- Discrete-selector mixture (engine-concepts §11) ---------------

// Footprint size of a `rest` (how many scalar slots remain). Used only
// to assert that every select branch consumed the SAME observation
// footprint — components of a superpose/mixture/ifelse share one
// variate space (spec §06), so their rests must agree.
function restSize(r: any) {
  if (r == null) return 0;
  if (typeof r === 'number') return 1;
  if (valueLib.isValue(r)) return r.data.length;
  if (Array.isArray(r) || (r && typeof r.length === 'number')) return r.length;
  return 1;
}

function maskReference(scores: Float64Array, point: any, own: any, common: any, batched: boolean) {
  if (!refs.hasAtoms(common)) return;
  if (batched) {
    const points = valueLib.isValue(point) ? point.data : point;
    for (let i = 0; i < scores.length; i++) {
      if (!refs.contributes(own, common, points[i])) scores[i] = -Infinity;
    }
  } else if (!refs.contributes(own, common, point)) scores.fill(-Infinity);
}

const scalarMixturePlans = new WeakMap<object, any>();

/** Recognize §06 superpositions with one scalar reference class, optionally
 *  with a fixed iid component. Keep selectors, mixed references, callable
 *  weights and other composite measures on the consume/rest walker. */
function scalarMixturePlan(ir: any): any {
  if (scalarMixturePlans.has(ir)) return scalarMixturePlans.get(ir);
  scalarMixturePlans.set(ir, null);
  let mixture = ir;
  let shift = null;
  if (mixture.op === 'logweighted' && mixture.args?.length === 2
      && mixture.args[0]?.op !== 'functionof') {
    shift = { expr: mixture.args[0], combine: mixture.fromNormalize ? addNormalizeShift : addRaw };
    mixture = mixture.args[1];
  }
  const branches = mixture.op === 'superpose' ? mixture.args
    : mixture.op === 'select' && !mixture.selectorName && mixture.logweights == null ? mixture.branches : null;
  if (!Array.isArray(branches) || branches.length < 2) return null;
  const components = [];
  let atomic = null;
  let size = null;
  const expressions = [];
  for (const branch of branches) {
    let leaf = branch;
    let weight = null;
    if ((leaf.op === 'weighted' || leaf.op === 'logweighted') && leaf.args?.length === 2) {
      if (leaf.args[0]?.op === 'functionof') return null;
      weight = { expr: leaf.args[0], combine: leaf.op === 'weighted' ? addLogW
        : leaf.fromNormalize ? addNormalizeShift : addRaw };
      expressions.push(weight.expr);
      leaf = leaf.args[1];
    }
    let repeat = 1;
    if (leaf.op === 'iid' && leaf.args?.length === 2) {
      const count = leaf.args[1];
      if (count.kind !== 'lit' || !Number.isSafeInteger(count.value) || count.value < 1) return null;
      repeat = count.value;
      leaf = leaf.args[0];
    }
    if (leaf.kind !== 'call' || (OP_HANDLERS as any)[leaf.op]
        || !samplerLib.isKnownDistribution(leaf.op) || !hasScalarDensityFootprint(leaf)) return null;
    const entry = samplerLib.lookupDistribution(leaf);
    if (entry.customResolveParams) return null;
    // A sum of scalar densities or of point masses needs no reference
    // conversion. A mixture of the two needs the general walker's mask.
    const ref = refs.describe(leaf);
    if (ref.kind !== 'real' && !refs.atomic(ref)) return null;
    if (size !== null && (size !== repeat || atomic !== refs.atomic(ref))) return null;
    size = repeat;
    atomic = refs.atomic(ref);
    expressions.push(...(leaf.args || []), ...Object.values(leaf.kwargs || {}));
    const logpdf = exponentialTiltLogpdf(leaf, leaf.op);
    const ordinary = leaf.op === 'Binomial' ? binomialLogpdf(leaf) : densityPrims.builtinLogdensityofPositional;
    components.push({ leaf, entry, weight, logpdf, ordinary: logpdf === ordinary });
  }
  if (shift) expressions.push(shift.expr);
  // Fold only self-contained scalar expressions. In particular, a fixed
  // family selector must not rebuild its source array at every scored point.
  // No binding environment enters this cache, so live parameters stay live.
  const resolveFixed = require('./fixed-eval.ts').makeResolver();
  const fixed = new WeakMap<object, number>();
  for (const expr of expressions) {
    const value = resolveFixed(expr);
    if (expr.kind === 'call' && typeof value === 'number') fixed.set(expr, value);
  }
  const body = samplerLib.compileProfileBody({ kind: 'call', op: 'vector', args: expressions });
  const plan = { components, size, shift, body, reductions: new WeakMap(),
    bodyEval: (expr: any, env: any) => fixed.has(expr) ? fixed.get(expr) : body.bodyEval(expr, env) };
  scalarMixturePlans.set(ir, plan);
  return plan;
}

/** Only scalar observation streams have the footprint this plan proves. */
function scalarMixtureValue(value: any): boolean {
  return typeof value === 'number' || typeof value === 'boolean'
    || valueLib.isValue(value) && value.shape.length === 1 && !value.im
    || ArrayBuffer.isView(value) && !(value instanceof DataView)
    || Array.isArray(value) && value.every(x => typeof x === 'number' || typeof x === 'boolean');
}

/** Resolve component parameters and scalar weights once per scoring atom.
 *  iid(mixture,n) sums n logsumexp terms. A mixture of iid components sums
 *  within each component first, retaining its one shared component choice.
 *  The existing expression compiler shares repeated family arrays only within
 *  this call; no runtime values or environments survive the final clear. */
function walkScalarMixture(plan: any, value: any, refArrays: any, N: number, opts: any,
    acc: Float64Array, baseEnv: any, overlay: any, repeat = 1): any {
  const total = repeat * plan.size;
  const { head, rest } = total === 1 ? consumeScalar(value) : consumeVector(value, total);
  const refs = Object.keys(refArrays);
  const atoms = refs.length ? N : Math.min(N, 1);
  const components = plan.components;
  const scores = new Float64Array(components.length);
  const params = new Array(components.length);
  const weights = new Array(components.length);
  const prepared = new Array(components.length);
  // A mixture of IID components scores the same owned observation region
  // under each leaf. Its sufficient statistics keep one component choice for
  // the whole plate. Ordinary walking still owns non-fixed data and tilt tails.
  const prepareReduction = repeat === 1 && plan.size > 1 && getOptimization('density.fixedLikelihood')
    ? opts[FIXED_OBSERVATIONS]?.prepareReduction : null;
  let reductions: any = null;
  if (prepareReduction) {
    reductions = plan.reductions.get(value);
    if (!reductions) {
      reductions = components.map((component: any) => component.ordinary
        ? prepareReduction(component.leaf, value, plan.size) : null);
      plan.reductions.set(value, reductions);
    }
  }
  const reduced = reductions ? new Array(components.length) : null;
  try {
    for (let i = 0; i < atoms; i++) {
      const env = Object.assign({}, baseEnv);
      for (const name of refs) {
        const values = refArrays[name];
        env[name] = valueLib.isValue(values) ? _atomSlice(values, i) : values[i];
      }
      if (overlay) Object.assign(env, overlay);
      env.__bodyEval = plan.bodyEval;
      plan.body.nextPoint();
      for (let k = 0; k < components.length; k++) {
        const component = components[k];
        params[k] = samplerLib.resolveParams(component.leaf, component.entry, env);
        if (reduced) reduced[k] = reductions[k] ? reductions[k](params[k]) : null;
        prepared[k] = (!reduced || reduced[k] === null) && total > 1 && getOptimization('density.sharedParameters')
          ? prepareLogpdf(component.entry, params[k], component.logpdf) : null;
        if (component.weight) weights[k] = scalarParameter(component.weight.expr, env);
      }
      const shift = plan.shift ? scalarParameter(plan.shift.expr, env) : 0;
      for (let j = 0; j < repeat; j++) {
        let max = -Infinity;
        for (let k = 0; k < components.length; k++) {
          const component = components[k];
          const summary = reduced?.[k] ?? null;
          scores[k] = summary ?? 0;
          if (summary === null) {
            for (let t = 0; t < plan.size; t++) {
              const x = total === 1 ? head : head[j * plan.size + t];
              scores[k] += prepared[k] ? prepared[k](x) : component.logpdf(component.leaf.op, params[k], x, env);
            }
          }
          if (component.weight) component.weight.combine(scores, k, weights[k]);
          if (scores[k] > max) max = scores[k];
        }
        let logp = max;
        if (max !== -Infinity && max !== Infinity) {
          let sum = 0;
          for (let k = 0; k < components.length; k++) sum += Math.exp(scores[k] - max);
          logp += Math.log(sum);
        }
        for (let dst = i; dst < (refs.length ? i + 1 : N); dst++) {
          acc[dst] += logp;
          if (plan.shift) plan.shift.combine(acc, dst, shift);
        }
      }
    }
  } finally {
    plan.body.clearMemo();
  }
  return rest;
}

function scalarParameter(expr: any, env: any): number {
  const value = samplerLib.evaluateExpr(expr, env);
  if (typeof value === 'number' || typeof value === 'boolean') return +value;
  const data = valueLib.isValue(value) ? value.data : value;
  if (data?.length === 1) return +data[0];
  throw new Error('density: expected a scalar parameter per atom');
}

// Only cache the geometry of the unweighted, uncut references. In particular
// a zero weight on the first observation cannot hide a later crossing.
const lineSums = new WeakMap<object, any>();

function fixedLine(node: any) {
  while (node?.kind === 'call') {
    if (node.op === 'weighted' || node.op === 'logweighted') node = node.args[1];
    else if (node.op === 'truncate' || node.op === 'normalize') node = node.args[0];
    else {
      if (!samplerLib.isKnownDistribution(node.op)) return null;
      const ref = refs.describe(node);
      if (ref === refs.line) return ref;
      if (ref.kind !== 'real' || !(ref.lower < ref.upper)
          || require('./ir-shared.ts').collectSelfRefs(node, true, true).size) return null;
      return ref;
    }
  }
  return null;
}

function walkSelect(ir: IRNode, value: any, refArrays: any, N: any, opts: any, acc: any, baseEnv: any, overlay: any,
    referenceInputs?: any[]) {
  // select(branches, logweights): the discrete-selector mixture — the
  // EXACT (finite, no −logN) discrete sibling of the kchain MC
  // marginal. Density:
  //
  //   log p(x) = logsumexp_k ( logw_k + log p_{branch_k}(x) )
  //
  // Every branch is an alternative measure over ONE shared variate
  // space (spec §06: superpose components share variate space), so
  // each consumes the same observation footprint from `value`; we
  // walk each into its own scratch accumulator, combine per atom via
  // a numerically-stable logsumexp, then add to the caller's `acc`.
  // `logweights:null` ⇒ all-zero (raw superpose ν = Σ M_k; each
  // component self-carries any weighted()/normalize() factor through
  // its own expanded sub-IR). Closed-form: zero sampling — the branch
  // walks are themselves closed-form for tractable components.
  // Only direct sums flatten. A weight, selector or pushforward creates
  // its own measure with its own reference.
  const summands = (b: any): any[] => b.op === 'superpose' ? b.args.flatMap(summands)
    : b.op === 'select' && !b.selectorName && !b.logweights ? b.branches.flatMap(summands) : [b];
  const repeat = opts.repeated;
  const repeated = repeat && !referenceInputs && repeat.branches === ir.branches
    && overlay === repeat.overlay && baseEnv === repeat.baseEnv && refArrays === repeat.refArrays;
  const plain = !referenceInputs && !ir.selectorName && !ir.logweights;
  const plan = repeated ? repeat.selection : plain && lineSums.get(ir.branches);
  const branches: any[] = plan ? plan.branches : !ir.selectorName && !ir.logweights && Array.isArray(ir.branches)
    ? ir.branches.flatMap(summands) : ir.branches;
  if (!Array.isArray(branches) || branches.length === 0) {
    throw new Error('density: select requires a non-empty branches array');
  }
  const supplied = (name: string) => overlay && Object.prototype.hasOwnProperty.call(overlay, name);
  if (!supplied(ir.selectorName) && (ir.conditionalOnly || ir.selectorInputs?.some((n:string) => !supplied(n)))) {
    throw new Error('density: unsupported marginal of a stochastic selector: cannot compute the branch probabilities exactly');
  }
  const K = branches.length;
  const own = plan ? plan.own : (referenceInputs ?? branches).map(b => refs.describe(b, opts.resolveMeasureRef, { ...baseEnv, ...overlay }, refArrays));
  const reference = plan ? plan.reference : refs.common(own);
  if (repeated && !plan) repeat.selection = { branches, own, reference };
  else if (plain && !plan && !reference.crossing && !refs.hasAtoms(reference)) {
    const fixed = branches.map(fixedLine);
    if (fixed.every(Boolean) && !refs.common(fixed).crossing) {
      lineSums.set(ir.branches, { branches, own: fixed, reference: refs.line });
    }
  }
  const mask = (scores: Float64Array, k:number) => {
    // Scalar factors consume the first coordinate of the remaining point.
    if (opts.diffuseCells?.has(restSize(value)) && reference.atoms?.length && !reference.parts) {
      if (refs.atomic(own[k])) scores.fill(-Infinity);
      return;
    }
    maskReference(scores,value,own[k],reference,opts.pointsBatched);
  };
  const index = (sel: number) => K === 2 && ir.selectorBase == null ? (sel ? 0 : 1)
    : Math.max(0, Math.min(K - 1, (sel | 0) - (ir.selectorBase ?? 1)));
  let selected: ArrayLike<number> | undefined;
  if (ir.selectorName) {
    // A reified law can read its own inputs and retained joint fields.
    // Another likelihood's prior point can carry the same name by chance.
    const sel = ir.selector ? atomScalarColumn(ir.selector, refArrays, N, baseEnv, overlay)
      : supplied(ir.selectorName) ? overlay[ir.selectorName]
      : !ir.selectorInputs ? baseEnv?.[ir.selectorName] : undefined;
    if (sel !== undefined && (typeof sel !== 'object' || N === 1)) {
      const k = index(typeof sel === 'object' ? sel[0] : sel);
      // No `logweight` added in retain mode: the selector's
      // probability mass is paid by the joint's own selector field
      // (e.g. the Bernoulli/Categorical field that observed `c`).
      // Adding logw_k here would double-count the selector prior.
      // In marginalize mode (the fall-through below), logw_k IS the
      // selector prior — the anonymous-selector case has no separate
      // field to bill it to.
      const rest = walkAcc(branches[k], value, refArrays, N, opts, acc,
        baseEnv, overlay);
      mask(acc,k);
      return rest;
    }
    selected = sel;
  }

  const bacc = new Array(K);
  let rest0; let haveRest = false;
  for (let k = 0; k < K; k++) {
    const a = new Float64Array(N);
    const rk = walkAcc(branches[k], value, refArrays, N, opts, a, baseEnv, overlay);
    mask(a,k);
    bacc[k] = a;
    if (!haveRest) { rest0 = rk; haveRest = true; }
    else if (restSize(rk) !== restSize(rest0)) {
      throw new Error('density: select branches consumed different '
        + 'observation footprints — components must share one variate '
        + 'space (spec §06)');
    }
  }
  if (selected) {
    for (let i = 0; i < N; i++) acc[i] += bacc[index(selected[i])][i];
    return rest0;
  }
  // Per-branch log-weights (constant in the observation point; may
  // depend on params/per-atom refs). null ⇒ raw superpose (all 0).
  if (ir.logweights != null) {
    const lw = ir.logweights;
    if (!Array.isArray(lw) || lw.length !== K) {
      throw new Error('density: select logweights length must equal branches');
    }
    for (let k = 0; k < K; k++) {
      // Zero branch mass annihilates even an infinite branch density.
      applyAtomScalar(lw[k], refArrays, N, baseEnv, overlay, bacc[k], addRaw);
    }
  }
  // Stable per-atom logsumexp over the K weighted branch log-densities.
  for (let i = 0; i < N; i++) {
    let m = -Infinity;
    for (let k = 0; k < K; k++) {
      const t = bacc[k][i];
      if (t > m) m = t;
    }
    if (m === -Infinity) { acc[i] += -Infinity; continue; }
    if (m === Infinity)  { acc[i] += Infinity;  continue; }
    let s = 0;
    if (reference.crossing) {
      s = refs.crossingSum(reference, (k:number) => Math.exp(bacc[k][i] - m));
    } else {
      for (let k = 0; k < K; k++) s += Math.exp(bacc[k][i] - m);
    }
    acc[i] += m + Math.log(s);
  }
  return rest0;
}

// Minimal select-shaped node used by walkSuperpose to reuse the walkSelect path.
interface SuperposeAsSelect { branches: IRNode[]; logweights: null }

function walkSuperpose(ir: IRNode, value: any, refArrays: any, N: any, opts: any, acc: any, baseEnv: any, overlay: any) {
  if (ir.args?.length === 0) {
    for (let i = 0; i < N; i++) acc[i] = -Infinity;
    if (opts.pointsBatched) return null;
    const domain = (ir as any).zeroDomain;
    if (domain?.kind === 'scalar') return consumeScalar(value).rest;
    if (domain?.kind === 'array' && domain.shape.every((n: any) => typeof n === 'number')) {
      return flattenNestedVariate(value, domain.shape).rest;
    }
    if (domain?.kind === 'record') {
      let rest = value;
      for (const field of Object.keys(domain.fields)) rest = consumeField(rest, field).rest;
      return rest;
    }
    return null;
  }
  // superpose(M1, M2, ...) is measure addition (spec §06): density =
  // Σ_k density(M_k, x). The HS3 mixture lowering wraps each component in
  // weighted(c_k, M_k), so each component's density already carries log c_k
  // (walkWeighted); logsumexp across components yields logsumexp_k(log c_k +
  // logdensity(M_k, x)) — the mixture density. Identical to walkSelect's
  // logweights:null marginalising path (each component self-carries its
  // weight). Named superpose bindings are canonicalised to `select` by
  // _expandByName; this arm is the path the DUMB WORKER takes for an inline
  // superpose inside an iid-likelihood body (which never runs _expandByName).
  const asSelect: SuperposeAsSelect = { branches: ir.args as IRNode[], logweights: null };
  return walkSelect(
    asSelect as unknown as IRNode,
    value, refArrays, N, opts, acc, baseEnv, overlay);
}

const OP_HANDLERS = {
  weighted:    walkWeighted,
  logweighted: walkLogWeighted,
  bayesupdate: walkBayesupdate,
  truncate:    walkTruncate,
  normalize:   walkNormalize,
  tilt:        walkTilt,
  Lebesgue:    walkLebesgue,
  joint:       walkJointFieldsOrPositional,
  record:      walkJointFieldsOrPositional,
  iid:         walkIid,
  jointchain:  walkJointchainStub,
  pushfwd:     walkPushfwd,
  locscale:    walkLocscale,
  mcmarginal:  walkMcMarginal,
  select:      walkSelect,
  superpose:   walkSuperpose,
  broadcast:   walkBroadcast,
  // Multivariate leaves all route through the generic walker that
  // dispatches into `density-prims.builtinLogdensityof`. Per-kernel
  // density math lives in density-prims's MV_DENSITY_FNS — the walker
  // here only handles structural concerns (variate consume/rest,
  // per-atom vs atom-indep kwarg resolution).
  //
  // `walkMultivariate` + `MV_DENSITY_FNS` are SHARED across all 8
  // multivariate kernels below — only MvNormal has a §22 pushfwd-of-iid
  // lowering; the other 7 (Dirichlet, Multinomial, BinnedPoissonProcess,
  // Wishart, InverseWishart, LKJ, LKJCholesky) have no lowering and this
  // is their sole density path. 5h-A ADJUDICATION (the lift gate now
  // lowers every binding-level MvNormal; matMvNormal is a thin refusal):
  // the MvNormal entries here still CANNOT retire —
  //   (a) MV_DENSITY_FNS.MvNormal backs builtin_logdensityof('MvNormal',…),
  //       the spec §07 FlatPDL ABI ("an engine must implement
  //       builtin_logdensityof … for every built-in measure kernel");
  //   (b) this OP_HANDLERS walker entry scores raw MvNormal nodes inside
  //       composite kernel bodies (per-atom mu/cov — the formal-carrying
  //       shapes the lift gate deliberately skips; pinned by the
  //       walkMultivariate per-atom tests). Retiring (b) is 5h-B scope
  //       (teach the composite recognizers the lowered pushfwd form).
  MvNormal:             walkMultivariate,
  ...Object.fromEntries([...require('./regression.ts').NAMES].map((name: string) => [name, walkMultivariate])),
  Dirichlet:            walkMultivariate,
  Multinomial:          walkMultivariate,
  BinnedPoissonProcess: walkBinnedPoissonProcess,
  // PoissonProcess is RAGGED (variable-length point sets), not a fixed-shape
  // vector atom — dedicated walker, not the MV_DENSITY_FNS path.
  PoissonProcess:       walkPoissonProcess,
  Wishart:              walkMultivariate,
  InverseWishart:       walkMultivariate,
  LKJ:                  walkMultivariate,
  LKJCholesky:          walkMultivariate,
};

function walkBinnedPoissonProcess(ir: IRNode, value: any, refArrays: any, N: any, opts: any, acc: any, baseEnv: any, overlay: any) {
  const { resolveBinnedRates } = require('./binned-poisson.ts');
  const refs = refArrays ? Object.keys(refArrays) : [];
  const perAtom = refs.length > 0;
  const env = Object.assign({}, baseEnv, overlay);
  const setAtom = (i: number) => {
    for (const name of refs) {
      const v = refArrays[name];
      env[name] = valueLib.isValue(v) ? _atomSlice(v, i) : v[i];
    }
    Object.assign(env, overlay);
  };
  if (perAtom) setAtom(0);
  let rates = resolveBinnedRates(ir, env);
  if (rates.shape.length > 1) {
    const v = valueLib.asValue(value);
    if (v.shape.length !== rates.shape.length || v.shape.some((n: number, j: number) => n !== rates.shape[j])) {
      throw new Error('BinnedPoissonProcess: observation shape must match bin dimensions');
    }
    value = v.data;
  }
  const { head, rest } = consumeVector(value, rates.data.length);
  let lp = densityPrims.builtinLogdensityof('BinnedPoissonProcess', { rates: rates.data }, head);
  for (let i = 0; i < N; i++) {
    if (perAtom && i > 0) {
      setAtom(i);
      rates = resolveBinnedRates(ir, env);
      lp = densityPrims.builtinLogdensityof('BinnedPoissonProcess', { rates: rates.data }, head);
    }
    acc[i] += lp;
  }
  return rest;
}

// =====================================================================
// Generic multivariate walker (FlatPDL leaf dispatch, engine-concepts §13.6)
// =====================================================================
//
// Replaces the per-kernel walkMvNormal / walkDirichlet / walkMultinomial /
// walkWishart / walkInverseWishart / walkLKJ /
// walkLKJCholesky handlers. The structural work is identical across
// these kernels: consume a leading vector/matrix block off `value`,
// resolve kernel kwargs, call the FlatPDL primitive
// `builtinLogdensityof(name, kwRecord, x)`, broadcast into `acc`.
// The per-kernel density math lives entirely in
// `density-prims.MV_DENSITY_FNS`; this walker is kernel-agnostic.
//
// Per-atom params are supported automatically: when a kwarg expr
// references a per-atom name from refArrays (or an env-threaded
// overlay value), kwargs resolve per atom and the primitive is called
// in a tight loop. This unlocks hierarchical priors over multivariate
// kernels (e.g. `Sigma ~ Wishart(...); X ~ MvNormal(0, Sigma)`) that
// the per-kernel walkers couldn't represent.
const glmCoefficientPrograms = new WeakMap<object, any>();

/** Compile indexed reductions in live GLM coefficients. Keep only the
 *  program between scoring calls. */
function evaluateGlmCoefficient(expression: any, env: any): any {
  if (expression.kind !== 'call' || typeof env.__bodyEval === 'function') {
    return samplerLib.evaluateExpr(expression, env);
  }
  let program = glmCoefficientPrograms.get(expression);
  if (program === undefined) {
    let hasReduction = false;
    require('./ir-walk.ts').walkIR(expression, (node: any) => {
      hasReduction ||= node.op === 'aggregate' || node.op === 'metricsum';
    });
    program = hasReduction ? require('./sampler-eval-batched.ts')._profileProgramFor(expression) : null;
    glmCoefficientPrograms.set(expression, program);
  }
  if (program === null) return samplerLib.evaluateExpr(expression, env);
  const scope = Object.assign({}, env, { __bodyEval: program.bodyEval });
  program.nextPoint();
  try {
    return program.evalPoint(scope);
  } finally {
    program.clearMemo();
  }
}

function walkMultivariate(ir: IRNode, value: any, refArrays: any, N: any, opts: any, acc: any, baseEnv: any, overlay: any) {
  const kernelName: string = (ir as any).op;
  const shapeDescr = densityPrims.multivariateShape(kernelName);
  if (!shapeDescr) {
    throw new Error('density: walkMultivariate called with non-multivariate kernel '
      + kernelName);
  }
  const kwargsIR = densityPrims.bindMultivariateParams(kernelName, (ir as any).args, (ir as any).kwargs);
  const refNames = refArrays ? Object.keys(refArrays) : [];
  const overlayKeys = overlay ? Object.keys(overlay) : null;
  // Only a batch needs the free-ref walk to separate shared arguments from
  // per-atom arguments. A single point can resolve everything together.
  const kwNames = Object.keys(kwargsIR);
  const perAtomKwKeys = refNames.length === 0 ? []
    : N === 1 ? kwNames : kwNames.filter(k => _exprUsesAny(kwargsIR[k], refNames));
  const kwargs: Record<string, any> = {};
  if (perAtomKwKeys.length !== kwNames.length) {
    const atomIndepEnv = Object.assign({}, baseEnv, overlay);
    for (const k of kwNames) {
      if (!perAtomKwKeys.includes(k)) kwargs[k] = samplerLib.evaluateExpr(kwargsIR[k], atomIndepEnv);
    }
  }
  // For per-atom kwargs we still need ENOUGH to derive `n`. Evaluate
  // the per-atom kwargs against atom 0's env into a shape-probe record.
  if (perAtomKwKeys.length) {
    // Precedence overlay > refArrays > baseEnv, as in the per-atom loop:
    // an observed field threaded through the overlay wins over the prior
    // draw of the same name.
    const probeEnv = Object.assign({}, baseEnv);
    for (let j = 0; j < refNames.length; j++) {
      const v = refArrays[refNames[j]];
      probeEnv[refNames[j]] = valueLib.isValue(v) ? _atomSlice(v, 0) : v[0];
    }
    if (overlayKeys) {
      for (let j = 0; j < overlayKeys.length; j++) {
        probeEnv[overlayKeys[j]] = overlay[overlayKeys[j]];
      }
    }
    for (let j = 0; j < perAtomKwKeys.length; j++) {
      const k = perAtomKwKeys[j];
      kwargs[k] = k === 'beta' && N === 1 && opts[FIXED_OBSERVATIONS]
        && !opts.pointsBatched && regression.NAMES.has(kernelName)
        && getOptimization('density.glmAggregateParameters')
        ? evaluateGlmCoefficient(kwargsIR[k], probeEnv)
        : samplerLib.evaluateExpr(kwargsIR[k], probeEnv);
    }
  }
  const n = shapeDescr.sizeFrom(kwargs);
  const { head, rest } = (shapeDescr.kind === 'vector')
    ? consumeVector(value, n) : consumeMatrix(value, n);
  // §09 BernoulliLogitGLM reads rows through the same X * beta predictor
  // as the scalar broadcast. Keep its native link score and full footprint.
  const reduction = kernelName === 'BernoulliLogitGLM' && !opts.pointsBatched
    && getOptimization('density.fixedLikelihood') ? opts[FIXED_OBSERVATIONS] : null;
  const plan: PredictorRows | null | undefined = reduction?.groupRows(ir, value,
    () => [{ kind: 'call', op: 'mul', args: [kwargsIR.x, kwargsIR.beta] }]);
  const grouped = plan && predictorRows.matches(plan, refArrays, N, baseEnv, overlay) ? plan : null;
  const score = grouped
    ? (kw: any) => regression.prepare(kernelName, kw).score(grouped.observations, grouped.multiplicities)
    : (kw: any) => densityPrims.builtinLogdensityof(kernelName, kw, head);
  // The compact parameter remains a multiplication of the selected matrix and beta.
  if (grouped) kwargs.x = grouped.parameters[0].args[0].value;
  const first = score(kwargs);
  if (!perAtomKwKeys.length) {
    for (let i = 0; i < N; i++) acc[i] += first;
    return rest;
  }
  acc[0] += first;
  if (N === 1) return rest;
  // Per-atom path.
  const callEnv = Object.assign({}, baseEnv);
  for (let i = 1; i < N; i++) {
    for (let j = 0; j < refNames.length; j++) {
      const v = refArrays[refNames[j]];
      callEnv[refNames[j]] = valueLib.isValue(v) ? _atomSlice(v, i) : v[i];
    }
    if (overlayKeys) {
      for (let j = 0; j < overlayKeys.length; j++) {
        callEnv[overlayKeys[j]] = overlay[overlayKeys[j]];
      }
    }
    for (let j = 0; j < perAtomKwKeys.length; j++) {
      const k = perAtomKwKeys[j];
      kwargs[k] = samplerLib.evaluateExpr(kwargsIR[k], callEnv);
    }
    acc[i] += score(kwargs);
  }
  return rest;
}

// =====================================================================
// walkPoissonProcess — RAGGED point-process density (spec §06, §2.3)
// =====================================================================
//
// Scores ONE shared observed point set {t_1..t_k} against N parameter atoms
// (the θ samples threaded through refArrays/baseEnv). For a general intensity
// `superpose(weighted(w_1, s_1), …)` the rate is λ(t) = Σ_i w_i·s_i_pdf(t),
// and (spec §08):
//
//   logp_i = Σ_j log λ(t_j; θ_i) − M_i,   M_i = Σ_i w_i(θ_i)
//          = Σ_j logsumexp_c( log w_c(θ_i) + s_c_logpdf(t_j; θ_i) ) − M_i
//
// A single `weighted(M, s)` is the one-component case (logsumexp of one term =
// log M + s_logpdf). The per-point `s_logpdf` is the SAME FlatPDL primitive the
// scalar leaf path uses (`builtinLogdensityofPositional`); weights and shape
// params resolve per atom exactly as walkLeaf / walkMultivariate do — so the
// spec's flagship example (a draw-dependent `resolution` inside a shape) scores
// correctly here even though generative SAMPLING of it is a follow-up. This is
// the per-θ density axis; the per-MC-atom self-density over a ragged measure is
// `mat-poisson.poissonProcessLogDensity`.
//
// Consumes the WHOLE observation as the point set (a terminal whole-vector
// consume → rest=null). A PoissonProcess with a non-empty rest (a sibling
// field after it in a joint, or a per-atom ragged batched observation) is the
// documented ragged-boundary follow-up.
function walkPoissonProcess(ir: IRNode, value: any, refArrays: any, N: any, opts: any, acc: any, baseEnv: any, overlay: any) {
  const matPoisson = require('./mat-poisson.ts');
  let intensityIR = ((ir as any).kwargs && (ir as any).kwargs.intensity)
    || ((ir as any).args && (ir as any).args[0]);
  if (!intensityIR) {
    throw new Error('density(PoissonProcess): requires an intensity argument');
  }
  // Production pre-expands the intensity (derivations._expandStructural); the
  // resolveMeasureRef opt is the escape hatch for an un-expanded top-level ref.
  if (intensityIR.kind === 'ref' && typeof opts.resolveMeasureRef === 'function') {
    intensityIR = opts.resolveMeasureRef(intensityIR.name) || intensityIR;
  }
  const comps = matPoisson.parseIntensityComponents(intensityIR);
  if (!comps) {
    throw new Error('density(PoissonProcess): intensity must be weighted(<expected '
      + 'count>, <scalar distribution>) or a superpose of such components (spec §08)');
  }
  // Validate + cache each component's leaf entry.
  const entries = comps.map((c: any) => {
    const kn = c.shapeLeafIR && c.shapeLeafIR.op;
    if (kn === 'Lebesgue') return { ...c, kernelName: kn, entry: null };
    if (!samplerLib.isKnownDistribution(kn)) {
      throw new Error("density(PoissonProcess): a shape must be a scalar distribution, got '"
        + kn + "'");
    }
    return { ...c, kernelName: kn, entry: samplerLib.lookupDistribution(c.shapeLeafIR) };
  });

  const own = entries.map((e: any) => refs.describe(e.shapeLeafIR, opts.resolveMeasureRef));
  const reference = refs.common(own);
  const pts = _consumeAllPoints(value);
  const k = pts.length;
  const blp = densityPrims.builtinLogdensityofPositional;
  const refNames = refArrays ? Object.keys(refArrays) : [];
  const overlayKeys = overlay ? Object.keys(overlay) : null;
  const anyPerAtom = entries.some((e: any) =>
    e.weights.some((f: any) => _exprUsesAny(f.ir, refNames))
    || _exprUsesAny(e.shapeLeafIR, refNames) || _exprUsesAny(e.setIR, refNames));

  // The atom's logp for the shared point set, given a resolved env:
  //   Σ_j logsumexp_c( log w_c + s_c_logpdf(t_j) ) − Σ_c w_c.
  // A component truncated to [lo, hi] has rate 0 outside it and expected count
  // w_c·P_c([lo, hi]); a normalized one divides its rate by P_c([lo, hi])
  // (mat-poisson `_parseComponent`).
  const atomLogp = (env: any): number => {
    const C = entries.length;
    const logw = new Array(C);
    const params = new Array(C);
    const bounds = new Array(C);
    let M = 0;
    const evaluate = (ir: any) => samplerLib.evaluateExpr(ir, env);
    for (let c = 0; c < C; c++) {
      const e = entries[c];
      logw[c] = matPoisson.componentLogWeight(e, evaluate);
      bounds[c] = matPoisson.componentBounds(e, evaluate);
      // A Lebesgue shape has density 1 on its support, so the bounds become
      // [lo, hi] ∩ support and the mass is their length.
      const support = matPoisson.lebesgueSupport(e.shapeLeafIR, evaluate);
      if (support) {
        const [lo, hi] = bounds[c] || [-Infinity, Infinity];
        bounds[c] = [Math.max(lo, support[0]), Math.min(hi, support[1])];
        if (!Number.isFinite(bounds[c][1] - bounds[c][0])) {
          throw new Error('density(PoissonProcess): a Lebesgue intensity must be truncated to a '
            + 'bounded set to have finite mass (spec §08)');
        }
      } else {
        params[c] = samplerLib.resolveParams(e.shapeLeafIR, e.entry, env);
      }
      const logMass = support
        ? matPoisson.logLebesgueMass(support, bounds[c][0], bounds[c][1])
        : bounds[c] ? matPoisson.logIntervalMass(e.kernelName, params[c], bounds[c][0], bounds[c][1]) : 0;
      if (e.normalized) logw[c] -= logMass;
      M += Math.exp(logw[c] + logMass);
    }
    let S = 0;
    for (let j = 0; j < k; j++) {
      // logλ(t_j) = logsumexp_c( logw_c + s_c_logpdf(t_j) ), numerically stable.
      let mx = -Infinity;
      const terms = new Array(C);
      for (let c = 0; c < C; c++) {
        const b = bounds[c];
        const t = !refs.contributes(own[c], reference, pts[j]) || (b && !(pts[j] >= b[0] && pts[j] <= b[1])) ? -Infinity
          : logw[c] + (params[c] ? blp(entries[c].kernelName, params[c], pts[j]) : 0);
        terms[c] = t;
        if (t > mx) mx = t;
      }
      if (mx === -Infinity) { S += -Infinity; continue; }
      let sm = 0;
      if (reference.crossing) sm = refs.crossingSum(reference, (c:number) => Math.exp(terms[c] - mx));
      else for (let c = 0; c < C; c++) sm += Math.exp(terms[c] - mx);
      S += mx + Math.log(sm);
    }
    return S - M;
  };

  // Hot path: every weight & shape atom-independent ⇒ one evaluation, broadcast.
  if (!anyPerAtom) {
    const env = Object.assign({}, baseEnv);
    if (overlayKeys) for (let j = 0; j < overlayKeys.length; j++) env[overlayKeys[j]] = overlay[overlayKeys[j]];
    const lp = atomLogp(env);
    for (let i = 0; i < N; i++) acc[i] += lp;
    return null;
  }
  // Per-atom path: rebuild the env per θ-atom.
  const callEnv = Object.assign({}, baseEnv);
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < refNames.length; j++) {
      const v = refArrays[refNames[j]];
      callEnv[refNames[j]] = valueLib.isValue(v) ? _atomSlice(v, i) : v[i];
    }
    if (overlayKeys) for (let j = 0; j < overlayKeys.length; j++) callEnv[overlayKeys[j]] = overlay[overlayKeys[j]];
    acc[i] += atomLogp(callEnv);
  }
  return null;
}

// Consume an entire observation as a flat point set (PoissonProcess is a
// terminal whole-vector consumer). Accepts a Value, a typed/plain array, or
// a bare scalar (a one-point set). Returns a flat indexable of the points.
function _consumeAllPoints(value: any): any {
  if (value == null) return [];
  if (typeof value === 'number') return [value];
  if (valueLib.isValue(value)) return value.data;
  return value;   // Float64Array or plain Array
}

// Per-atom slice of a Value: rank-1 yields a scalar number, rank≥2
// yields a Value of one rank lower (data shares storage).
function _atomSlice(v: any, i: number): any {
  if (v.shape.length === 1) return v.data[i];
  const tail = v.shape.slice(1);
  const tailLen = tail.reduce((a: number, b: number) => a * b, 1);
  return { shape: tail, data: v.data.subarray(i * tailLen, (i + 1) * tailLen) };
}

// Cheap structural walk: does `ir` (a kwarg expression) reference any
// name in `nameSet`? Used to decide whether the multivariate walker
// can stay on the atom-indep hot path.
function _exprUsesAny(ir: any, names: string[]): boolean {
  if (!ir || typeof ir !== 'object') return false;
  if (ir.kind === 'ref' && names.indexOf(ir.name) >= 0) return true;
  // A `let` name shadows a like-named outer name for the assigns after it
  // and for the body.
  if (ir.kind === 'call' && ir.op === 'let') {
    let free = names;
    for (const a of ir.assigns || []) {
      if (_exprUsesAny(a.value, free)) return true;
      free = free.filter((name: string) => name !== a.name);
    }
    return _exprUsesAny(ir.body, free);
  }
  if (ir.body) {
    const captured = ir.op === 'functionof' && Array.isArray(ir.params)
      ? names.filter(name => !ir.params.includes(name)) : names;
    if (_exprUsesAny(ir.body, captured)) return true;
  }
  if (Array.isArray(ir.args)) {
    for (const a of ir.args) if (_exprUsesAny(a, names)) return true;
  }
  if (ir.kwargs) {
    for (const k in ir.kwargs) if (_exprUsesAny(ir.kwargs[k], names)) return true;
  }
  if (Array.isArray(ir.fields)) {
    for (const f of ir.fields) if (_exprUsesAny(f.value, names)) return true;
  }
  return false;
}

const DEPENDENCY_QUERIES = Symbol('dependencyQueries');

// Prepared scorers own stable IR. Cache only the scoped dependency predicate,
// including the effective names after observed fields replace live inputs.
function _preparedExprUsesAny(ir: any, names: string[], opts: any): boolean {
  if (names.length === 0) return false;
  if (ir?.kind !== 'call') return _exprUsesAny(ir, names);
  const cache = opts?.[DEPENDENCY_QUERIES];
  if (!cache || !ir || typeof ir !== 'object') return _exprUsesAny(ir, names);
  const previous = cache.get(ir);
  if (previous && previous.names.length === names.length
      && previous.names.every((name: string, i: number) => name === names[i])) return previous.result;
  const result = _exprUsesAny(ir, names);
  cache.set(ir, { names: names.slice(), result });
  return result;
}

function _anyKwUsesPerAtom(kwargsIR: Record<string, any>, refNames: string[]): boolean {
  for (const k in kwargsIR) {
    if (Object.prototype.hasOwnProperty.call(kwargsIR, k)
        && _exprUsesAny(kwargsIR[k], refNames)) return true;
  }
  return false;
}

// ---- Per-atom scalar contribution helpers ---------------------------

// Evaluate `wIR` once over the whole atom batch via sampler.evaluateExprN,
// then accumulate via `combine(acc, i, value)`. The single batched call
// replaces what used to be N scalar evaluateExpr loops — same env-
// precedence (overlay > refArrays > baseEnv) but enforced inside
// evaluateExprN.
// =====================================================================
// Per-kernel multivariate density walkers have moved to density-prims.ts;
// dispatch happens through `walkMultivariate` above, which calls into
// `density-prims.builtinLogdensityof`. See engine-concepts §13.6.
// =====================================================================

// The per-atom value of a scalar expression: one number when it is the same for
// every atom (so a hot loop can compare against it directly), else a column of
// N values.
function atomScalarColumn(wIR: any, refArrays: any, N: any, baseEnv: any, overlay: any): number | ArrayLike<number> {
  const result = samplerLib.evaluateExprN(
    wIR, refArrays || null, N, baseEnv,
    overlay ? { overlay } : undefined);
  if (typeof result === 'number' || typeof result === 'boolean') return +result;
  // A weight expression touching complex arithmetic (e.g. `abs2(<complex
  // expr>)`, #307's particle-physics resonance amplitude) routes through
  // the shape-tagged Value evaluator instead of the plain-numeric
  // ARITH_OPS_N fast path — `evaluateExprN` returns a Value
  // (`{shape, data: Float64Array, …}`), not a bare number or Float64Array.
  // Reading it as a plain indexable array below (`result[i]`) silently
  // yields `undefined` → `+undefined` = NaN → every atom collapses to
  // -Infinity (a scalar weight must never look zero/negative because we
  // misread its container). abs2 always discards the imaginary part, so
  // the weight is real-scalar-per-atom regardless of this Value's shape
  // convention: `.data` is exactly the per-atom flat array.
  if (valueLib.isValue(result)) {
    const data = result.data;
    if (data.length === N) return data;
    if (data.length === 1) {
      // A weight expression with no per-atom-varying ref (e.g. every
      // variate occurrence was substituted with the SAME consumed
      // literal — scoring one fixed point broadcast across N atoms,
      // #307) collapses to a single Value with no batch axis at all;
      // broadcast it, matching the plain-number branch above.
      return +data[0];
    }
    throw new Error('applyAtomScalar: weight expression evaluated to a '
      + data.length + '-element Value for ' + N + ' atom(s) — '
      + 'a weighted()/logweighted() weight must be scalar per atom');
  }
  // Float64Array(N) or generic Array(N).
  return result;
}

function applyAtomScalar(wIR: any, refArrays: any, N: any, baseEnv: any, overlay: any, acc: any, combine: any) {
  const column = atomScalarColumn(wIR, refArrays, N, baseEnv, overlay);
  if (typeof column === 'number') {
    for (let i = 0; i < N; i++) combine(acc, i, column);
    return;
  }
  for (let i = 0; i < N; i++) combine(acc, i, +column[i]);
}

// §06 applies the same non-negative weight rule to constants and callbacks.
function addLogW(acc: any, i: any, w: number) {
  shared.checkWeight(w);
  if (w === 0) acc[i] = -Infinity;
  else acc[i] += Math.log(w);
}

function addRaw(acc: any, i: any, v: any) {
  if (Number.isNaN(v)) throw new Error('logweighted: the weight evaluated to NaN');
  // A zero weight annihilates even an infinite density. Fixed ordinary
  // weights also arrive here as their logarithms.
  if (v === -Infinity) acc[i] = -Infinity;
  else if (acc[i] !== -Infinity) acc[i] += v;
}
// The `-log Z` shift a resolved `normalize` carries — `mat-density.ts` AND
// `mcmc-density.ts` both set `fromNormalize` when they rewrite the node, and
// both must: the two routes resolve the same normalize independently, so a
// mark on only one makes the IS path refuse while the MCMC path scores NaN.
// §06 `normalize`: "If Z = 0 or Z = ∞, the result is undefined" — both show up
// here as a non-finite shift, and adding one to the inner log-density silently
// returns NaN. Refuse instead, saying which end it hit.
function addNormalizeShift(acc: any, i: any, v: any) {
  if (!Number.isFinite(v)) {
    // Both invalid weights in an integral and mass arithmetic can give NaN.
    const which = Number.isNaN(v)
      ? 'a normalizer that is NOT A NUMBER (-log Z is NaN, check for '
        + 'negative or NaN weights and invalid mass arithmetic)'
      : v === Infinity ? 'ZERO total mass' : 'INFINITE total mass';
    const err: any = new Error('normalize: the measure has ' + which
      + ', so normalize(...) is undefined and its density cannot '
      + 'be scored (spec §06: "If Z = 0 or Z = infinity, the result is '
      + 'undefined"). For an all-zero-weight mixture the UNNORMALIZED '
      + 'log-density is defined, and is -Infinity everywhere.');
    // Tagged so the MCMC scorer can tell this apart from the throws it
    // legitimately swallows to −∞. Its `likWith` turns any density error into a
    // rejected proposal, which is right for a point outside support and wrong
    // for a measure §06 leaves undefined — that is a property of the MODEL, not
    // of the proposal, and MH otherwise reports a constant chain with no
    // diagnostic while the IS route refuses the same model.
    err.undefinedNormalize = true;
    throw err;
  }
  acc[i] += v;
}

// =====================================================================
// Public wrappers
// =====================================================================

/**
 * Strict batched API: runs `logDensityConsumeN` and asserts every atom
 * consumed the value fully. Returns just `logps` — the form most
 * callers want, and the same shape as the worker.logDensityN message
 * reply.
 */
function logDensityN(ir: any, value: any, refArrays: any, count: any, opts: any) {
  const { logps, rest } = logDensityConsumeN(ir, value, refArrays, count, opts);
  if (!isEmptyRest(rest)) {
    throw new Error('logDensityN: value has unconsumed leftover after walking IR'
      + ' (op=' + (ir && ir.op) + ')');
  }
  return logps;
}

/** Internal §04/§06 likelihood setup: capture observations once, while each
 * invocation still resolves its current parameters and owns its environment.
 * A custom pipeline stage may inspect or mutate values, so pass those hooks a
 * disposable copy without cache access; the retained snapshot stays private. */
function _prepareFixedDensityN(ir: any, observed: any, fixedEnv: any) {
  let dependencies = new WeakMap();
  const prepared = fixedLikelihood.prepareObservations(observed, (leaf: any) => {
    const nIR = leaf.kwargs?.n ?? leaf.args?.[0];
    try {
      const n = samplerLib.evaluateExpr(nIR, fixedEnv);
      return typeof n === 'number' && Number.isSafeInteger(n) && n >= 0 ? n : null;
    } catch (_) { return null; }
  }, (parameter: any) => samplerLib.evaluateExpr(parameter, fixedEnv), fixedEnv);
  return (refArrays: any, count: number, opts: any) => {
    if (_DENSITY_PIPELINE.length) {
      dependencies = new WeakMap();
      return logDensityN(ir, fixedLikelihood.copyObservations(prepared.snapshot), refArrays, count, opts);
    }
    return logDensityN(ir, prepared.snapshot, refArrays, count,
      { ...opts, [FIXED_OBSERVATIONS]: prepared, [DEPENDENCY_QUERIES]: dependencies });
  };
}

/**
 * Single-point consume — count=1 wrapper. Returns { logp, rest } in
 * the same shape as the original logDensityConsume API.
 */
function logDensityConsume(ir: any, value: any, env: any, opts: any) {
  const callOpts = env ? Object.assign({}, opts || {}, { baseEnv: env }) : opts;
  const { logps, rest } = logDensityConsumeN(ir, value, null, 1, callOpts);
  return { logp: logps[0], rest };
}

/**
 * Single-point strict — count=1 wrapper over logDensityN. The
 * Float64Array(1) allocation is the only single-point overhead vs the
 * batched form.
 */
function logDensity(ir: any, value: any, env: any, opts: any) {
  const callOpts = env ? Object.assign({}, opts || {}, { baseEnv: env }) : opts;
  return logDensityN(ir, value, null, 1, callOpts)[0];
}

// =====================================================================
// Local helpers — set-membership for truncate, scalar back-inference.
// =====================================================================

// The first `n` coordinates of the value a base measure just consumed — the
// vector counterpart of inferConsumedScalar, for an N-D box variate. null when
// the value cannot supply n coordinates (the caller refuses rather than
// padding, since a short read would score a different function).
// Box dimension of a base measure IR, 0 when it is not a box at all. A ONE-axis
// box returns 1 and a bare scalar `Lebesgue(interval(...))` returns 0: the two
// carry different variates (a length-1 vector versus a scalar, spec §03/§07 on
// `cartprod` and `cat`), so a caller that binds the variate must tell them
// apart. The base of a `weighted`/`logweighted` may be wrapped (another
// reweighting, a truncate), so descend through the measure-op chain to the
// Lebesgue node carrying `boxAxes`.
function _baseBoxDim(baseIR: any): number {
  if (!baseIR || baseIR.kind !== 'call') return 0;
  if (baseIR.op === 'Lebesgue') {
    const axes = baseIR.boxAxes;
    return Array.isArray(axes) ? axes.length : 0;
  }
  if (BASE_WRAPPING_OPS.has(baseIR.op) && Array.isArray(baseIR.args)) {
    // The base sits last for the reweightings and first for truncate; both
    // are covered by scanning for the single measure-shaped argument.
    for (const a of baseIR.args) {
      const k = _baseBoxDim(a);
      if (k > 0) return k;
    }
  }
  return 0;
}

const BASE_WRAPPING_OPS = new Set(['weighted', 'logweighted', 'truncate', 'normalize']);

function inferConsumedVector(value: any, n: number): number[] | null {
  if (n <= 0) return null;
  let src: any = null;
  if (valueLib.isValue(value) && value.shape.length === 1) src = value.data;
  else if (value && value.BYTES_PER_ELEMENT) src = value;
  else if (Array.isArray(value)) src = value;
  if (src == null || src.length < n) return null;
  const out: number[] = [];
  for (let i = 0; i < n; i++) out.push(+src[i]);
  return out;
}

// Scalar count of a walker value / rest slot. `null` (fully consumed) is 0
// and a bare number is 1, so the difference of two of these is how many
// coordinates a base measure consumed.
function _valueLen(v: any): number {
  if (v == null) return 0;
  if (typeof v === 'number') return 1;
  // Preserved vector observations participate in weights and positional
  // threading. Higher-rank Values have no flat scalar footprint here.
  if (valueLib.isValue(v)) {
    return v.shape.length === 1 ? v.shape[0] : 0;
  }
  if (v.BYTES_PER_ELEMENT !== undefined || Array.isArray(v)) return v.length;
  /* c8 ignore next */
  return 0;
}

// Coordinates a just-walked base consumed, from the value it was handed and
// the rest it returned.
function _consumedLen(value: any, rest: any): number {
  return _valueLen(value) - _valueLen(rest);
}

function inferConsumedScalar(value: any, rest: any) {
  // For truncate(M, S) where M is scalar-leaf-like: the head consumed
  // by the recursive call is value[0]. We recover it cheaply rather
  // than threading it through the return shape.
  if (typeof value === 'number') return value;
  if (valueLib.isValue(value) && value.shape.length <= 1) return value.data[0];
  if (value && value.BYTES_PER_ELEMENT) return +value[0];
  if (Array.isArray(value) && value.length > 0) return +value[0];
  return null;
}

function inSet(x: any, setDescr: any) {
  // No null-allow: walkTruncate throws on an unresolved set BEFORE this is
  // reached; an unknown descriptor kind is an engine drift (a new set kind
  // wired into parseSetIR but not here) — silently treating it as "inside"
  // would score the un-truncated density, so fail loud (audit Phase 6).
  if (!setDescr) {
    throw new Error('density: inSet called with no set descriptor');
  }
  switch (setDescr.kind) {
    case 'interval':    return x >= +setDescr.lo && x <= +setDescr.hi;
    case 'reals':       return Number.isFinite(x) || x === -Infinity || x === Infinity;
    case 'posreals':    return x > 0;
    case 'nonnegreals': return x >= 0;
    case 'unitinterval':return x >= 0 && x <= 1;
    // Discrete sets (previously fell to the silent-allow default — a
    // non-integer point got the un-truncated density instead of −inf).
    case 'integers':       return Number.isInteger(x);
    case 'posintegers':    return Number.isInteger(x) && x >= 1;
    case 'nonnegintegers': return Number.isInteger(x) && x >= 0;
    case 'booleans':       return x === 0 || x === 1;
    default:
      throw new Error('density: unknown set descriptor kind \''
        + setDescr.kind + '\' in truncate support check');
  }
}

module.exports = {
  hasScalarDensityFootprint,
  pushfwdLogVolume,
  inlineMeasureRefs,
  hoistNormalizers,
  // Foundation (batched, returns rest)
  logDensityConsumeN,
  // Strict batched
  logDensityN,
  _prepareFixedDensityN,
  // Single-point conveniences (count=1 of the foundation)
  logDensityConsume,
  logDensity,
  // P3b — density-walker pipeline (engine-concepts §18.2 /
  // §20.10). Stages compose around `densityCoreStage`
  // (the terminal acc+walkAcc dispatch). Caching, tracing,
  // shape-validation, and custom inference hooks all land as
  // additional stages without touching per-op-handler code.
  registerDensityStage,
  _resetDensityPipeline,
  densityCoreStage,
  makeDensityTracingStage,
  _runDensityPipeline,
  // Test/debug surface — exposes the shape helpers in case callers
  // outside the dispatch want to compose their own consumers.
  _internal: { consumeScalar, consumeField, consumeVector, isEmptyRest, inSet, flattenNestedVariate },
};
