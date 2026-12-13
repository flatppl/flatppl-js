'use strict';

import type { PredictorRows } from './fixed-predictor-rows.ts';

// §04 fixed observations / §06 IID / §08 normalized scalar densities.
// Only a prepared scorer's private snapshot owns these summaries. Arbitrary
// caller arrays and values generated while walking a measure never enter the
// cache. Parameters and environments are resolved anew by density.ts.

const valueLib = require('./value.ts');
const predictorRows = require('./fixed-predictor-rows.ts');
const gammaln = require('@stdlib/math-base-special-gammaln');
const betaln = require('@stdlib/math-base-special-betaln');
const binomcoefln = require('@stdlib/math-base-special-binomcoefln');
const ln = require('@stdlib/math-base-special-ln');
const log1p = require('@stdlib/math-base-special-log1p');

/** §08 cell scores for a fixed vector of counts or trial sizes and a shared
 * probability. Preserve the registry's evaluation order and endpoint rules. */
function fixedBinomialScores(length: number, trials: unknown, counts: unknown,
    ordinary: (x: number, n: number, p: number) => number) {
  const ns = typeof trials === 'number' ? [trials] : trials;
  const ks = typeof counts === 'number' ? [counts] : counts;
  if (!Array.isArray(ns) || !Array.isArray(ks) ||
      !ns.every(n => Number.isInteger(n) && n > 0) || !ks.every(Number.isFinite)) return null;
  const choose = new Float64Array(length);
  for (let i = 0; i < length; i++) {
    const n = ns[ns.length === 1 ? 0 : i], k = ks[ks.length === 1 ? 0 : i];
    choose[i] = Number.isInteger(k) && k >= 0 && k <= n ? binomcoefln(n, k) : -Infinity;
  }
  return (out: Float64Array, start: number, p: number) => {
    const interior = p > 0 && p < 1;
    const success = interior ? ln(p) : 0, failure = interior ? log1p(-p) : 0;
    for (let i = 0; i < length; i++) {
      const n = ns[ns.length === 1 ? 0 : i], k = ks[ks.length === 1 ? 0 : i];
      if (!interior) out[start + i] = ordinary(k, n, p);
      else if (choose[i] === -Infinity) out[start + i] = -Infinity;
      else out[start + i] = choose[i] + (k * success + (n - k) * failure);
    }
  };
}

type Summary = { sum?: number; logs?: number; failures?: number; constant?: number;
  center?: number; offset?: number; squares?: number };
type Reduction = (params: number[]) => number | null;

/** Copy observation structure without exposing storage shared with the host.
 * Preserve Value metadata, tables and nested arrays for the general walker. */
function copyObservations(value: any, own?: (value: any) => void, seen = new Map<any, any>()): any {
  if (value == null || typeof value !== 'object') return value;
  if (seen.has(value)) return seen.get(value);
  if (ArrayBuffer.isView(value) && !(value instanceof DataView)) {
    const copied = new (value.constructor as any)(value);
    seen.set(value, copied);
    own?.(copied);
    return copied;
  }
  const copied: any = Array.isArray(value) ? [] : {};
  seen.set(value, copied);
  // Shape is metadata: copy it without treating it as observable storage.
  for (const key of Object.keys(value)) copied[key] = valueLib.isValue(value) && key === 'shape'
    ? value.shape.slice() : copyObservations(value[key], own, seen);
  if (Array.isArray(copied)) own?.(copied);
  return copied;
}

/** Compensated sums keep setup error independent of observation ordering.
 * A non-finite term invalidates the summary and keeps the ordinary scorer. */
function sumTerms(length: number, term: (i: number) => number): number {
  let sum = 0, correction = 0;
  for (let i = 0; i < length; i++) {
    const x = term(i);
    if (!Number.isFinite(x)) return NaN;
    const next = sum + x;
    correction += Math.abs(sum) >= Math.abs(x) ? (sum - next) + x : (x - next) + sum;
    sum = next;
  }
  return sum + correction;
}

/** Summarize a proved-owned region once, including support and normalization.
 * Gamma/Beta endpoints and Loader-scale Poisson counts deliberately fall back.
 * Normal's centered second pass avoids subtracting raw sums of squares. */
function summarize(kernel: string, data: any, length: number, n: number | null): Summary | null {
  const at = (i: number) => typeof data[i] === 'boolean' ? +data[i] : data[i];
  for (let i = 0; i < length; i++) {
    const x = at(i);
    if (typeof x !== 'number' || !Number.isFinite(x)) return null;
    if ((kernel === 'Gamma' && x <= 0) || (kernel === 'Beta' && !(x > 0 && x < 1))
        || (kernel === 'Exponential' && x < 0)
        || (kernel === 'Poisson' && (!Number.isInteger(x) || x < 0 || x >= 64))
        || (kernel === 'Bernoulli' && x !== 0 && x !== 1)
        || (kernel === 'Geometric' && (!Number.isInteger(x) || x < 0))
        || (kernel === 'Binomial' && (!Number.isInteger(x) || x < 0 || x > n!))) return null;
  }
  let s: Summary;
  if (kernel === 'Normal') {
    const center = at(0);
    const offset = sumTerms(length, i => at(i) - center) / length;
    s = { center, offset, squares: sumTerms(length, i => {
      const residual = (at(i) - center) - offset;
      const square = residual * residual;
      return square === 0 && residual !== 0 ? NaN : square;
    }) };
  } else if (kernel === 'Beta') {
    s = { logs: sumTerms(length, i => Math.log(at(i))), failures: sumTerms(length, i => Math.log1p(-at(i))) };
  } else {
    s = { sum: sumTerms(length, at) };
    // Each geometric observation counts failures before one success.
    if (kernel === 'Geometric') s = { sum: length, failures: s.sum };
    if (kernel === 'Bernoulli') s.failures = length - s.sum!;
    if (kernel === 'Gamma') s.logs = sumTerms(length, i => Math.log(at(i)));
    if (kernel === 'Poisson') s.constant = sumTerms(length, i => gammaln(at(i) + 1));
    if (kernel === 'Binomial') {
      s.failures = sumTerms(length, i => n! - at(i));
      s.constant = sumTerms(length, i => binomcoefln(n, at(i)));
    }
  }
  return Object.values(s).every(Number.isFinite) ? s : null;
}

/** Evaluate the full §08 score; invalid parameters retain registry semantics.
 * Finite arithmetic only: overflow/cancellation beyond the summary's range
 * returns null rather than manufacturing a different support decision. */
function score(kernel: string, s: Summary, length: number, params: number[]): number | null {
  if (!params.every(x => typeof x === 'number' && Number.isFinite(x))) return null;
  const [a, b] = params;
  let result: number;
  switch (kernel) {
    case 'Normal': {
      if (!(b > 0)) return null;
      const delta = ((s.center! - a) + s.offset!) / b;
      result = -length * (Math.log(b) + .5 * Math.log(2 * Math.PI))
        - .5 * (s.squares! / b / b + length * delta * delta);
      break;
    }
    case 'Gamma': {
      if (!(a > 0 && b > 0)) return null;
      const constant = length * (a * Math.log(b) - gammaln(a));
      const logarithmic = (a - 1) * s.logs!, linear = b * s.sum!;
      result = constant + logarithmic - linear;
      // Concentrated Gamma laws have a cancellation-safe registry scorer.
      // Keep it when roundoff in these competing terms can dominate the score.
      if ((Math.abs(constant) + Math.abs(logarithmic) + Math.abs(linear)) * Number.EPSILON
          > 1e-12 * Math.max(1, Math.abs(result))) return null;
      break;
    }
    case 'Beta':
      if (!(a > 0 && b > 0)) return null;
      result = (a - 1) * s.logs! + (b - 1) * s.failures! - length * betaln(a, b);
      break;
    case 'Poisson':
      if (a < 0) return null;
      if (a === 0) return s.sum === 0 ? 0 : -Infinity;
      result = s.sum! * Math.log(a) - length * a - s.constant!;
      break;
    case 'Bernoulli':
    case 'Geometric':
    case 'Binomial': {
      const p = kernel === 'Binomial' ? b : a;
      if (p < 0 || p > 1 || (kernel === 'Geometric' && p === 0)) return null;
      if (p === 0) return s.sum === 0 ? 0 : -Infinity;
      if (p === 1) return s.failures === 0 ? 0 : -Infinity;
      result = (s.constant ?? 0) + s.sum! * Math.log(p) + s.failures! * Math.log1p(-p);
      break;
    }
    case 'Exponential':
      if (!(a > 0)) return null;
      result = length * Math.log(a) - a * s.sum!;
      break;
    default: return null;
  }
  return Number.isFinite(result) ? result : null;
}

/** Build a private observation snapshot and its region cache. Typed subarrays
 * retain ownership through their copied buffer; offset and consumed length
 * distinguish suffixes and prefixes. Plain array copies made by the walker
 * are unowned and fall back. A Binomial node owns at most one fixed n. */
function prepareObservations(observed: any, fixedTrialCount: (ir: any) => number | null,
  resolveFixedParameter: (ir: any) => any, fixedEnv: any) {
  const storage = new WeakMap<object, Map<string, Reduction | null>>();
  const ownedArrays = new WeakSet<object>();
  const own = (v: any) => {
    storage.set(v instanceof Float64Array ? v.buffer : v, new Map());
    ownedArrays.add(v);
  };
  const snapshot = copyObservations(observed, own);
  const trials = new WeakMap<object, number | null>();
  const parameters = new WeakMap<object, { value: any; scalar?: number; refs: string[] } | null>();
  const groups = new WeakMap<object, WeakMap<object, PredictorRows | null>>();

  /** Group only complete, owned vector fields. Subviews and walker-created
   * arrays keep their existing consume/rest semantics. */
  function groupRows(ir: object, value: any, paramIRs: any[] | (() => any[])): PredictorRows | null {
    if (valueLib.isValue(value)) {
      if (value.shape.length !== 1 || value.shape[0] !== value.data.length || value.im
          || valueLib.isTransposeView(value) || !valueLib.isDenseStruct(value)) return null;
      value = value.data;
    }
    if (!(value instanceof Float64Array || Array.isArray(value)) || value.length < 2 || !ownedArrays.has(value)) return null;
    let byVector = groups.get(ir);
    if (!byVector) groups.set(ir, byVector = new WeakMap());
    const cached = byVector.get(value);
    if (cached !== undefined) return cached;
    const plan = predictorRows.prepare(typeof paramIRs === 'function' ? paramIRs() : paramIRs,
      value, fixedEnv, resolveFixedParameter);
    byVector.set(value, plan);
    return plan;
  }
  // §04 broadcast: fixed homogeneous vectors are shared parameters too. Prove
  // this once from copied fixed values; runtime vectors never get scanned.
  function fixedParameter(ir: any): { value: any; scalar?: number; refs: string[] } | null {
    if (!ir || typeof ir !== 'object') return null;
    if (!parameters.has(ir)) {
      let prepared = null;
      try {
        const value = copyObservations(resolveFixedParameter(ir));
        const vector = valueLib.isValue(value)
          ? value.shape.length === 1 && !value.im && !valueLib.isTransposeView(value) ? value.data : null
          : Array.isArray(value) || value instanceof Float64Array ? value : null;
        const first = vector?.[0];
        const scalar = typeof value === 'number' ? value : typeof first === 'number'
          && vector.every((x: any) => x === first) ? first : undefined;
        const refs = new Set<string>();
        const collect = (node: any) => {
          if (!node || typeof node !== 'object') return;
          if (node.kind === 'ref') refs.add(node.name);
          for (const key of Object.keys(node)) collect(node[key]);
        };
        collect(ir);
        prepared = { value, scalar, refs: Array.from(refs) };
      } catch (_) { /* Runtime parameters retain ordinary per-call evaluation. */ }
      parameters.set(ir, prepared);
    }
    return parameters.get(ir)!;
  }
  function prepareReduction(ir: any, value: any, length: number, kernel = ir.op): Reduction | null {
    if (!['Normal', 'Gamma', 'Beta', 'Poisson', 'Binomial', 'Bernoulli', 'Geometric', 'Exponential'].includes(kernel)) return null;
    if (valueLib.isValue(value)) {
      if (value.shape.length !== 1 || value.im || valueLib.isTransposeView(value)) return null;
      value = value.data;
    }
    const typed = value instanceof Float64Array;
    const cache = value && storage.get(typed ? value.buffer : value);
    if (!cache || value.length < length) return null;
    let n = null;
    if (kernel === 'Binomial') {
      if (!trials.has(ir)) {
        const fixed = ir.op === 'broadcast'
          ? fixedParameter(ir.kwargs?.n ?? ir.args?.[1])?.scalar : fixedTrialCount(ir);
        trials.set(ir, typeof fixed === 'number' && Number.isSafeInteger(fixed) && fixed >= 0 ? fixed : null);
      }
      n = trials.get(ir)!;
      if (n === null) return null;
    }
    const key = `${kernel}:${typed ? value.byteOffset : 0}:${length}:${n}`;
    if (!cache.has(key)) {
      const summary = summarize(kernel, value, length, n);
      // Capture only owned-data statistics and fixed metadata. Every score
      // still reads its current parameters, including the fixed-n proof.
      cache.set(key, summary ? (params: number[]) => kernel === 'Binomial' && params[0] !== n
        ? null : score(kernel, summary, length, params) : null);
    }
    return cache.get(key)!;
  }
  function reduce(ir: any, value: any, length: number, params: number[], kernel = ir.op): number | null {
    const reduction = prepareReduction(ir, value, length, kernel);
    return reduction ? reduction(params) : null;
  }
  return { snapshot, reduce, prepareReduction, fixedParameter, groupRows };
}

module.exports = { prepareObservations, copyObservations, fixedBinomialScores };
