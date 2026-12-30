'use strict';

// Per-binding measure materialisation.
//
// Given a binding name and a context bundle (derivations, bindings,
// fixedValues, a recursive getMeasure callback, a worker handle, the
// global sample count, and a root seed for per-binding RNG streams),
// materialiseMeasure(name, ctx) returns a Promise<Measure> describing
// the binding's empirical distribution.
//
// EmpiricalMeasure (engine-types.d.ts) shape:
//
//   { samples:      Float64Array,             // per-atom values (scalar-leaf view)
//     value?:       Value,                    // shape-explicit view
//     logWeights:   Float64Array | null,      // null = uniform 1/N
//     logTotalmass: number | null,            // absent = 0 (= totalmass 1);
//                                             //   null = UNCERTIFIED, i.e.
//                                             //   unknown. Never read null as
//                                             //   0 — propagate it (`massOf` /
//                                             //   `addMass`) or refuse. Only a
//                                             //   `totalmass` query raises.
//     n_eff:        number,                   // default = samples.length
//     fields?:      { name → Measure },       // record/joint shape
//     elems?:       Measure[],                // tuple shape
//     shape?:       'record' | 'tuple' | 'array',  // kind discriminator (string)
//     dims?:        number[],                 // intrinsic-dim suffix for
//                                             //   vector-atom measures (matIid)
//     ... }
//
// The materialiser was split (module map in ARCHITECTURE.md) across:
//   - materialiser-shared.ts — shape builders, refArrays plumbing,
//     fixedValueToMeasure, RNG helpers, setBoundsForMat.
//   - mat-multivariate.ts — 8 multivariate distribution handlers.
//   - mat-broadcast.ts — matKernelBroadcast (array-product measure).
//   - mat-density.ts — matBayesupdate / matLogdensityof /
//     matBroadcastLogdensity / matTotalmass / matJointchain +
//     runtime-weight selector resolution.
//   - mat-transformations.ts — matPushfwd, matTruncate.
//
// This file keeps the basic / algebra handlers (sample, alias,
// evaluate, array, weighted, normalize, iid, tuple, record,
// superpose, select), the KIND_HANDLERS dispatch, the
// materialiseMeasure entry point, and the facade re-exports.

import type {
  DerivationAlias,
  DerivationArray,
  DerivationEvaluate,
  DerivationIid,
  DerivationNormalize,
  DerivationRecord,
  DerivationSample,
  DerivationSelect,
  DerivationSuperpose,
  DerivationTuple,
  DerivationWeighted,
  EmpiricalMeasure,
} from './engine-types';

const empirical    = require('./empirical.ts');
const lineage      = require('./weight-lineage.ts');
const valueLib     = require('./value.ts');
const { fixedFailureError } = require('./fixed-values.ts');
const orchestrator = require('./orchestrator.ts');
const rng          = require('./rng.ts');
const shared       = require('./materialiser-shared.ts');
const multivariate = require('./mat-multivariate.ts');
const matPoisson   = require('./mat-poisson.ts');
const broadcast    = require('./mat-broadcast.ts');
const density      = require('./mat-density.ts');
const transforms   = require('./mat-transformations.ts');
const samplerReg   = require('./sampler-registry.ts');
const { MEASURE_PRODUCING } = require('./builtins.ts');
const { engineLimitation } = require('./limitations.ts');

const {
  nameSeed,
  makeMainThreadPrng,
  collectRefArrays,
  prepareDensityRefs,
  classifyProfileSelfRefs,
  pushFixedEnv,
  pushModuleRegistry,
  fixedValueToMeasure,
  inlineCallableRefs,
  tileMeasureAtomMajor,
  measureFromValue,
  measureFromReply,
  scalarMeasureN,
  valueOf,
  isFunctionLikeBinding,
  isCallableLayerBinding,
  massOf,
  addMass,
} = shared;

// =====================================================================
// Per-kind handlers — basic + algebra
// =====================================================================

// Sample a distribution at its per-atom parameters.
//
// **Parameter weights propagate (§06).** The measure monad's bind is
// $(\nu \mathbin{>>=} \kappa)(B) = \int_X \kappa(x)(B)\, d\nu(x)$, and `theta ~ M;
// y ~ K(theta)` is that bind (§06 `kchain` / `jointchain`, "equivalence with
// stochastic nodes"). When the parameter measure $\nu$ represents its law by
// REWEIGHTING proposal positions — `normalize(weighted(f, Q))`, whose atoms sit
// at Q's positions and carry $f/Z$ in `logWeights` — the integral is against
// $\nu$, not against Q. Drawing one kernel sample per parameter atom and
// handing the result back UNWEIGHTED integrates against Q instead, i.e. returns
// a draw from a different measure: with `theta ~ normalize(weighted(x -> exp(x),
// Normal(0, 1)))` (exactly Normal(1, 1) by conjugacy) and `y ~ Normal(mu =
// theta, sigma = 1)`, y's own ensemble measured E[y] = 0.058 where the oracle
// is 1 — Normal(0, 1)'s mean, a full sigma low.
//
// So the parents' weights join the draw's own via `propagateLogWeights`, the
// same joint-IS combination `matEvaluate` uses: the kernel draw at atom i is
// conditionally independent given the parameters, so it introduces no weighting
// event of its own and the atom's weight is the parameters' joint IS weight.
// Reference-identity dedupe counts a stream shared by two parameters once.
function matSample(name: string, d: DerivationSample, ctx: any) {
  const parents: any[] = [];
  return collectRefArrays(d.distIR, ctx, parents)
    .then((refArrays: any) => ctx.sendWorker({
      type: 'sampleN',
      ir: d.distIR,
      count: ctx.sampleCount,
      refArrays: refArrays,
      seed: nameSeed(name, ctx.rootKey),
    }))
    .then((reply: any) => {
      // Surface a worker-side sampling failure loudly instead of
      // dereferencing a missing `samples`, which masked every such error
      // as a cryptic "Cannot read properties of undefined (reading
      // 'length')" — including a plain missing/surplus distribution
      // parameter. Same guard mat-density's applyReduce already carries.
      if (reply && reply.type === 'error') {
        throw new Error('sample: worker failed sampling \'' + name + '\': '
          + (reply.message || 'unknown worker error'));
      }
      const lw = empirical.propagateLogWeights(
        [{ logWeights: reply.logWeights || null }].concat(parents));
      // Default 0 for probability measures; explicit overrides for
      // unnormalised reference measures (Lebesgue / future Counting-
      // over-finite-support) attach via the derivation's
      // `logTotalmass` field. Cf. engine-types.d.ts DerivationSample.
      // Otherwise the mass follows the resulting weights, as matEvaluate's
      // does — `normalize` leaves them summing to one, so a kernel draw at a
      // normalized parameter ensemble still reports mass 0 in log space.
      // A CERTIFIED event states its share exactly and supersedes the atoms'
      // sum: a draw at a certified parameter ensemble inherits the certificate,
      // so one product cannot end up contributing the certificate through one
      // factor and the estimate through its descendant.
      const certifiedLw = _massFromEvents(lw);
      const logTotalmass = (typeof d.logTotalmass === 'number')
        ? d.logTotalmass
        : (certifiedLw != null ? certifiedLw : (lw ? empirical.logSumExp(lw) : 0));
      // A weighted parameter ensemble caps the draw's own quality: the atoms
      // downweighted at theta stay downweighted at y.
      let n_eff = reply.samples.length;
      for (const p of parents) {
        if (typeof p.n_eff === 'number') n_eff = Math.min(n_eff, p.n_eff);
      }
      return measureFromReply(reply, ctx.sampleCount, {
        logWeights: lw,
        logTotalmass,
        n_eff,
      });
    });
}

// Lebesgue over an N-D box (`kind:'lebesguebox'`, derivations.ts
// classifyLebesgueBox). Spec §06: the measure on a product support is the
// product of the per-axis Lebesgue measures, so the atoms are independent
// uniform draws per axis and the total mass is the box volume.
//
// Atom layout is the engine's standard vector-atom storage (materialiser-
// shared.ts `valueOf`): a flat [N·k] buffer in atom-major order with
// `dims = [k]`, so atom i occupies samples[i·k … i·k+k−1]. `_boxAxisColumns`
// hands the per-axis columns back out for matWeighted's parameter binding.
//
// Each axis draws from its OWN seeded stream (`<name>#axis<i>`), so the axes
// are independent rather than sharing one stream's consecutive draws.
function matLebesgueBox(name: string, d: any, ctx: any) {
  const k = d.axes.length;
  const N = ctx.sampleCount;
  const columns: Float64Array[] = [];
  let chain: Promise<any> = Promise.resolve();
  for (let i = 0; i < k; i++) {
    const axis = d.axes[i];
    chain = chain.then(() => ctx.sendWorker({
      type: 'sampleN',
      ir: {
        kind: 'call', op: 'Uniform',
        kwargs: {
          support: {
            kind: 'call', op: 'interval',
            args: [{ kind: 'lit', value: axis.lo }, { kind: 'lit', value: axis.hi }],
          },
        },
      },
      count: N,
      refArrays: {},
      seed: nameSeed(name + '#axis' + i, ctx.rootKey),
    })).then((reply: any) => {
      /* c8 ignore start */
      // The axis IR is built here from literal bounds the classifier already
      // validated as finite, so the worker has nothing to reject. Mirrors
      // matSample's own guard: without it a worker error surfaces as a
      // "cannot read properties of undefined" on `reply.samples`.
      if (reply && reply.type === 'error') {
        throw new Error("lebesguebox: worker failed sampling axis " + i + " of '"
          + name + "': " + (reply.message || 'unknown worker error'));
      }
      /* c8 ignore stop */
      columns.push(reply.samples);
    });
  }
  return chain.then(() => {
    const data = new Float64Array(N * k);
    for (let i = 0; i < k; i++) {
      const col = columns[i];
      for (let n = 0; n < N; n++) data[n * k + i] = col[n];
    }
    // `batchedVector` (not `batchedScalar` + a `dims` patch): the [N, k] Value
    // is what makes `measureFromValue` tag `shape = 'array'` and populate the
    // `[N, k]` `.value` view. A bare `dims` leaves `shape` unset, and every
    // consumer keyed on `shape === 'array'` (the viewer's corner grid /
    // listScalarAxes, `_keepAtomShape`) then reads the box as N·k SCALAR atoms:
    // the plot silently drops the weights and offers one unnamed axis.
    const m: any = measureFromValue(valueLib.batchedVector(data, k), {
      logWeights: null,
      logTotalmass: d.logTotalmass,
      n_eff: N,
    });
    m._boxAxisColumns = columns;
    return m;
  });
}

// A zero measure can still contribute to a sum or a mass query. It has
// no draws, even when a restriction stores uniformly weighted placeholders.
function requireNonzeroMass(m: any, source: any) {
  if (massOf(m) === -Infinity) {
    const bounds = source?.kind === 'truncate' && shared.setBoundsForMat(source.setDescr);
    const why = bounds && bounds.hi < bounds.lo ? 'truncate: degenerate set bounds, zero mass'
      : source?.kind === 'superpose' ? 'superpose: every component has zero mass' : 'zero mass';
    throw new Error(why + ' (spec §06: zero measure, sampling undefined)');
  }
  return m;
}

function matAlias(name: string, d: DerivationAlias, ctx: any) {
  const binding = ctx.bindings && ctx.bindings.get(name);
  if (binding && binding.type === 'lawof') {
    return ctx.getMeasure(d.from).then(shared.materialiseFixedAtoms);
  }
  // Renaming and reifying a value preserve its trace. A draw instead owns a
  // new coordinate (§04): copy the measure and any reified ancestors, while
  // retaining external constructor parameters in the parent atom.
  if (!binding || binding.type !== 'draw') return ctx.getMeasure(d.from);
  const reified = _reifiedVariatesUnder(d.from, ctx.derivations, ctx.bindings, false);
  // Lift creates a unique synthetic measure for each inline constructor.
  // Its stream is already draw-local unless it reaches a reified trace.
  const base = ctx.bindings.get(d.from);
  const checked = (m: any) => requireNonzeroMass(m, ctx.derivations[d.from]);
  if (base && base.synthetic && reified.size === 0) return ctx.getMeasure(d.from).then(checked);
  const cache = new Map();
  const child: any = Object.assign({}, ctx, {
    rootKey: nameSeed(name + ':draw', ctx.rootKey),
  });
  child.getMeasure = function (nn: string) {
    if (!_isJointMeasure(nn, child) && !reified.has(nn)) return ctx.getMeasure(nn);
    if (cache.has(nn)) return cache.get(nn);
    const p = materialiseMeasure(nn, child);
    cache.set(nn, p);
    return p;
  };
  return child.getMeasure(d.from).then(checked);
}

function matEvaluate(name: string, d: DerivationEvaluate, ctx: any) {
  // Deterministic transform of variates. Per-atom: c_i = f(parents_i).
  // logWeights propagate via joint IS (sum independent events, dedupe
  // shared via reference identity). logTotalmass follows from the
  // resulting logWeights; n_eff is min(parents') as a fast bound.
  //
  // Inline callable refs before the worker hand-off. The worker's
  // session env doesn't carry `__resolveFnBody`, so a bare `self`-ref
  // to a user-defined `functionof` (e.g. `Y = polyeval.([C], X)`
  // where polyeval is a user fn) would fail `_resolveFn` at the
  // broadcast dispatcher. Splicing the inline `functionof` IR in
  // place lets `_resolveFn`'s inline branch resolve directly. The
  // refs walk below also skips function-like bindings (the inlined
  // body's `%local` placeholder refs aren't `self`-refs, so they
  // don't enter the perAtomNames / fixedEnv pre-fetch).
  const inlinedIR = require('./derivations.ts').inlineDensityMeasures(
    inlineCallableRefs(d.ir, ctx.bindings), ctx.derivations, new Set(), ctx.bindings, ctx);
  return prepareDensityRefs(inlinedIR, ctx, 'matEvaluate').then((prep: any) => {
    const { refArrays, fixedEnv, perAtomNames } = prep;
    const binding = ctx.bindings?.get(name);
    if (binding?.phase === 'fixed' && binding.inferredType?.kind === 'array'
        && Object.keys(refArrays).length === 0) {
      // Fixed arrays retain their intrinsic shape, without a sample axis.
      return pushFixedEnv(ctx, fixedEnv)
        .then(() => ctx.sendWorker({ type: 'evaluate', ir: inlinedIR }))
        .then((reply: any) => fixedValueToMeasure(reply.value, ctx.sampleCount));
    }
    return Promise.all(perAtomNames.map(ctx.getMeasure)).then((parentMeasures: any[]) => {
      return pushFixedEnv(ctx, fixedEnv).then(() => ctx.sendWorker({
        type: 'evaluateN',
        ir: inlinedIR,
        count: ctx.sampleCount,
        refArrays: refArrays,
      })).then((reply: any) => {
        const lw = empirical.propagateLogWeights(parentMeasures);
        let n_eff = ctx.sampleCount;
        for (const p of parentMeasures) {
          if (typeof p.n_eff === 'number') n_eff = Math.min(n_eff, p.n_eff);
        }
        const logTotalmass = lw ? empirical.logSumExp(lw) : 0;
        return measureFromReply(reply, ctx.sampleCount, {
          logWeights: lw,
          logTotalmass: logTotalmass,
          n_eff: n_eff,
        });
      });
    });
  });
}

function matArray(d: DerivationArray) {
  // Static array literal — values verbatim, no sampling, no worker
  // round-trip. Length equals the array's literal length, NOT the
  // sample count; downstream plot dispatches by mode for this kind.
  const samples = Float64Array.from(d.values);
  return Promise.resolve(scalarMeasureN(samples, {
    logWeights: null,
    logTotalmass: 0,
    n_eff: samples.length,
  }));
}

// Cells per atom of an ARRAY-atom base, when the base's per-sample log-weight
// array (`N` long) counts one entry per CELL rather than one per atom. 1 when
// the base is scalar-atom or its weights are already per-atom, so the caller's
// scalar path is unchanged.
function _weightAtomStride(parent: any, N: number): number {
  if (!parent || parent.shape !== 'array' || !Array.isArray(parent.dims)) return 1;
  const perAtom = parent.dims.reduce((p: number, n: number) => p * n, 1);
  if (!(perAtom > 1) || N !== parent.samples.length) return 1;
  return perAtom;
}

// Repeat each atom's weight across that atom's `perAtom` cells.
function _spreadOverAtomCells(
  atomWeights: any, perAtom: number, N: number,
): Float64Array {
  const out = new Float64Array(N);
  for (let i = 0; i < N; i++) out[i] = atomWeights[Math.floor(i / perAtom)];
  return out;
}

// The baseline weights a reweighting operation accumulates onto, together with
// the weighting events they already sum (weight-lineage.ts). An
// implicit-uniform parent contributes ONE constant -log(N) event, the same
// representation `empirical.materialiseUniform` registers.
function _baseWeightEvents(parent: any, N: number) {
  if (parent && parent.logWeights) {
    return {
      base: parent.logWeights as Float64Array,
      events: lineage.lineageOf(parent.logWeights).events as readonly any[],
    };
  }
  const c = N > 0 ? -Math.log(N) : 0;
  const base = new Float64Array(N);
  for (let i = 0; i < N; i++) base[i] = c;
  const events = [lineage.newEvent(null, c, true)];
  lineage.register(base, events);
  return { base, events: events as readonly any[] };
}

// §06 reweighting changes mass by E_M[w], with M normalized for this ratio.
// Explicit parent weights may already contain its mass, whereas an implicit
// uniform representation leaves that mass only in logTotalmass.
function _reweightedLogMass(parent: any, base: Float64Array, weights: Float64Array) {
  const mass = massOf(parent);
  if (mass === null) return null;
  const weighted = empirical.logSumExp(weights);
  return weighted === -Infinity ? -Infinity
    : mass + weighted - empirical.logSumExp(base);
}

// Register a reweighted array as its parent's events plus this operation's own
// correction, so a later merge that meets both this array and one of its
// constituents counts the shared events once (F05: `record` over a draw and
// the latents it was drawn from doubled every inherited weight).
function _registerReweighted(
  out: Float64Array, baseEvents: readonly any[],
  values: Float64Array | null, offset: number,
): Float64Array {
  return lineage.register(out, baseEvents.concat([lineage.newEvent(values, offset)]));
}

// A weighting event ADDS its contribution, so a divisor becomes an event only
// once negated. A fresh array, because the caller's is a divisor other code
// still reads.
function _negated(v: Float64Array | null): Float64Array | null {
  if (!v) return null;
  const out = new Float64Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = -v[i];
  return out;
}

/**
 * Fill `w[i] = baseLW[i] + log(weights[i])`, and the same log correction into
 * `delta` for the caller to register as this operation's weighting event.
 *
 * `delta` is a separate buffer rather than `weights` converted in place. The
 * worker hands back a REF ARRAY it does not own for a bare-ref weight — a
 * `weighted(theta, …)` reply IS theta's samples buffer — so writing through it
 * rewrites the latent's own draws, and a registered event's values must anyway
 * stay immutable for as long as the array they explain lives.
 */
function _weightDelta(
  w: Float64Array, baseLW: Float64Array, weights: Float64Array, N: number,
  isLog: boolean,
): Float64Array {
  const delta = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    // A discarded slice has no variate. Its placeholder contributes no
    // new weighting event, even when evaluating the callback yielded NaN.
    if (baseLW[i] === -Infinity) { w[i] = -Infinity; continue; }
    const v = weights[i];
    if (!isLog) shared.checkWeight(v);
    delta[i] = isLog ? v : Math.log(v);
    w[i] = delta[i] === -Infinity ? -Infinity : baseLW[i] + delta[i];
  }
  return delta;
}

// Do a measure's per-atom log weights carry a variate-INDEPENDENT per-atom MASS
// factor and nothing else? §06 `weighted` admits both weight kinds — "f is a
// non-negative weight (a constant or a function of the variate x of M)" — and
// the two are not interchangeable for a consumer that needs POSITIONS:
//
//   - a weight that moves with the VARIATE is an importance weight. The atom
//     positions do not yet represent the law, so matSuperpose's lift must
//     SIR-resample to bake the density into them.
//   - a weight that moves only with a LATENT is atom i's slice MASS. The
//     positions already represent that slice's law, and the number belongs to
//     atom i alone — pooling it across atoms is what decoupled a latent mixing
//     weight from the variate.
//
// Absence of the marker means UNKNOWN, which keeps every other weight producer
// on the SIR path it already had.
function _weightsAreAtomMassOnly(m: any): boolean {
  if (m && m._atomMassWeights === true) return true;
  const lw = m && m.logWeights;
  if (!lw || lw.length === 0) return true;
  let mn = Infinity;
  let mx = -Infinity;
  for (let i = 0; i < lw.length; i++) {
    if (lw[i] < mn) mn = lw[i];
    if (lw[i] > mx) mx = lw[i];
  }
  return mx - mn < 1e-9;
}

function matWeighted(d: DerivationWeighted, ctx: any) {
  // Validate the callback on its support before the point evaluator
  // replaces signed factors with log magnitudes and sign tests.
  const supportOp = d.isLog ? 'logweighted' : 'weighted';
  let supportWeight = d.weightIR;
  // A density callback holds its measure fixed across draws. Supply the
  // worker with the same measure IR used for scores and quadrature.
  if (d.isVariateWeight && d.weightIR) {
    const weight = require('./derivations.ts').inlineDensityMeasures(
      d.weightIR, ctx.derivations, new Set(), ctx.bindings);
    supportWeight = weight;
    // §06. Keep an exponential weight in log space through normalization.
    // The original expression still supplies bounds for the mass integral.
    const { reduceWeight, exponentialWeight, stableWeight } = require('./weight-breakpoints.ts');
    const exponent = !d.isLog && exponentialWeight(weight,undefined,d.from);
    d = { ...d, isLog: !!exponent || d.isLog,
      weightIR: stableWeight(exponent || (d.isLog ? weight : reduceWeight(weight,d.from)), d.from) };
  }
  if (supportWeight && (supportOp === 'weighted' || supportWeight.op === 'log')) {
    const refs = orchestrator.collectSelfRefs(supportWeight);
    refs.delete(d.from);
    if ([...refs].some(n => !ctx.fixedValues?.has(n))) {
      const { samplingLaw, checkSamplingWeights } = require('./normalize-mass.ts');
      const base = samplingLaw(d.from, ctx);
      const fn = d.isVariateWeight ? { op: 'functionof', params: [d.from], body: supportWeight } : supportWeight;
      checkSamplingWeights({ op: supportOp, args: [fn, base] }, ctx);
    }
  }
  // weighted(w, base) / logweighted(lw, base): shift each parent
  // atom's logWeight by log(w_i) (or lw_i directly). totalmass scales
  // by the average weight; the empirical log-total-mass is
  // logSumExp(resulting logWeights).
  //
  // Record-typed parent: a record measure has no top-level .samples,
  // just per-field sub-measures (with their own samples + logWeights)
  // and a top-level logWeights array joining the per-field weights.
  // Weighting a record measure shifts the top-level logWeights — the
  // per-field samples and weights stay untouched (the weight is a
  // function of the variate, not of any one field). The constant-
  // shift fast path also leaves the field structure intact and only
  // adjusts the top-level logWeights / logTotalmass. Used by the
  // complement-route restrict expansion `logweighted(logdensityof(
  // marginal, x), kernel(x))`, where `kernel(x)` materialises as a
  // record measure (the kernel body) and the per-atom log-weight is
  // a single scalar from `logdensityof(marginal, x)`.
  return ctx.getMeasure(d.from).then((parent: any) => {
    // §06 Integrating over the zero measure gives zero. An empty cut
    // carries its mass separately and has no draws to pass to a callback.
    if (d.isVariateWeight && massOf(parent) === -Infinity) return parent;
    // A latent-only weight over a parent that carries no variate-dependent
    // spread leaves the atom positions representing their own slice's law, so
    // the result's weight spread is pure per-atom mass.
    const massOnly = !d.isVariateWeight && _weightsAreAtomMassOnly(parent);
    // Vector-atom base: the generic path below assumes one scalar per atom,
    // so it would read N·k "atoms" and drop `dims`. Handled separately,
    // before any of that. A Lebesgue box arrives with its axis columns
    // already split out; any other k-element-array variate (`iid(M, k)`)
    // gets the same storage metadata here. The callback still receives one
    // whole vector per atom.
    if (parent && Array.isArray(parent._boxAxisColumns)) {
      return _matWeightedOverBox(d, parent, ctx, massOnly);
    }
    // Only a VARIATE weight needs the vector path: the generic path below
    // has one scalar per atom to offer. A constant weight has nothing to bind,
    // so it keeps the generic path — routing it here would additionally tag
    // the result with `_boxAxisColumns`, and downstream box logic would then
    // read a plain vector-variate measure (an MvNormal mixture component) as
    // a Lebesgue box.
    const vectorAtomK = d.isVariateWeight ? _vectorAtomWidth(parent) : 0;
    if (vectorAtomK > 1) {
      return _matWeightedOverBox(
        d, Object.assign({}, parent,
          { _boxAxisColumns: _splitAtomColumns(parent.samples, vectorAtomK) }),
        ctx, massOnly);
    }
    const isRecord = parent && parent.shape === 'record' && parent.fields;
    const isTuple  = parent && parent.shape === 'tuple'  && parent.elems;
    if (isRecord || isTuple) {
      const N = ctx.sampleCount;
      const { base: baseLW, events: baseEvents } = _baseWeightEvents(parent, N);
      const w = new Float64Array(N);
      const finalise = (logTotalmass: number | null, weights: Float64Array) => {
        const out = isRecord
          ? Object.assign(empirical.recordMeasure(parent.fields, weights),
              { logTotalmass, n_eff: (typeof parent.n_eff === 'number' ? parent.n_eff : N) })
          : Object.assign(empirical.tupleMeasure(parent.elems, weights),
              { logTotalmass, n_eff: (typeof parent.n_eff === 'number' ? parent.n_eff : N) });
        if (massOnly) out._atomMassWeights = true;
        return out;
      };
      if (d.weightIR) {
        // Function-of-variate weight over a RECORD base (audit M6(2)):
        // the substituted weight body refs the base binding — the WHOLE
        // structured variate. A record measure has no scalar column for
        // collectRefArrays' measureToRefValue (it used to throw "neither
        // .value nor .samples"); pre-bind the base as the per-atom-record
        // array get_field consumes — the same contract feedInputs uses
        // for whole-record kernel params — via the _extraRefArrays
        // overlay. (Tuple bases stay a loud refusal: there is no
        // per-atom-tuple feed contract yet.)
        let refCtx = ctx;
        if (isRecord) {
          const overlay = Object.assign({}, ctx._extraRefArrays);
          overlay[d.from] = shared.measureToPerAtomRecords(parent, d.from, 'matWeighted');
          refCtx = Object.assign({}, ctx, { _extraRefArrays: overlay });
        }
        const parameterMeasures: any[] = [];
        return collectRefArrays(d.weightIR, refCtx, parameterMeasures).then((refArrays: any) =>
          ctx.sendWorker({
            type: 'evaluateN',
            ir: d.weightIR,
            count: N,
            refArrays: refArrays,
          })
        ).then((reply: any) => {
          const jointParent = shared.withParameterWeights(parent, parameterMeasures);
          const combined = _baseWeightEvents(jointParent, N);
          const delta = _weightDelta(w, combined.base, reply.samples, N, !!d.isLog);
          _registerReweighted(w, combined.events, delta, 0);
          // §06 ∫ f dM: the ratio of new and old weight sums changes
          // the parent's mass once, whether stored in weights or metadata.
          return finalise(_reweightedLogMass(jointParent, combined.base, w), w);
        });
      }
      // Constant shift fast path. Reached only when the orchestrator
      // pre-computed the shift, so it is a number here.
      const shift = d.logShift as number;
      for (let i = 0; i < N; i++) w[i] = baseLW[i] + shift;
      _registerReweighted(w, baseEvents, null, shift);
      return finalise(addMass(massOf(parent), shift), w);
    }
    const lifted = empirical.materialiseUniform(parent);
    const N = lifted.logWeights.length;
    const baseEvents = lineage.lineageOf(lifted.logWeights).events;
    const w = new Float64Array(N);
    if (d.weightIR) {
      // An ARRAY-atom base (`MvNormal`, `iid`) holds one atom per `dims` cell,
      // so its uniform log-weights run per SAMPLE while the weight — §06's
      // `w`, which does not depend on the coordinate within an atom — is one
      // value per ATOM. Ask for the atom count and spread each weight across
      // its own atom's coordinates. Reached by a §06 multivariate mixture,
      // whose per-component weight is `w[i]` rather than a folded constant.
      const perAtom = _weightAtomStride(parent, N);
      const parameterMeasures: any[] = [];
      // The local support check evaluates coefficients with the same
      // fixed arrays the worker receives, including aggregate inputs.
      const baseEnv = {};
      return collectRefArrays(d.weightIR, ctx, parameterMeasures, baseEnv).then((refArrays: any) => {
        // A draw may miss a negative part of the weight. Apply the same
        // support check as scoring, with the parameters of each draw.
        if (d.isVariateWeight && perAtom === 1 && Object.keys(refArrays).some(name => name !== d.from)) {
          const base = orchestrator.expandMeasure(d.from, ctx);
          if (base) {
            const fn = { op: 'functionof', params: [d.from], body: supportWeight };
            const law = { op: supportOp, args: [fn, base] };
            require('./normalize-mass.ts').checkWeightSupport(law, ctx.fixedValues, { refArrays, N, baseEnv });
          }
        }
        return ctx.sendWorker({
          type: 'evaluateN',
          ir: d.weightIR,
          count: perAtom > 1 ? Math.floor(N / perAtom) : ctx.sampleCount,
          refArrays: refArrays,
        });
      }).then((reply: any) => {
        const weights = perAtom > 1
          ? _spreadOverAtomCells(reply.samples, perAtom, N)
          : reply.samples;
        const jointParent = shared.withParameterWeights(parent, parameterMeasures);
        const combined = _baseWeightEvents(jointParent, N);
        // The worker may return an input column by reference. Keep it
        // immutable when correcting cancellation at integer atoms.
        let corrected = weights;
        if (d.isVariateWeight && perAtom === 1) {
          const { countWeight, decimalAtomWeight, fixedWeightBody } = require('./weight-breakpoints.ts');
          const base = ctx.derivations[d.from]?.kind === 'pushfwd'
            && require('./derivations.ts').expandMeasureIR(d.from, ctx.derivations, undefined, ctx.bindings);
          const count = base && countWeight(base, d.weightIR, d.from, ctx.fixedValues);
          const body = count ? count.body : fixedWeightBody(d.weightIR, d.from, ctx.fixedValues);
          const cache = new Map<number, number | null>();
          for (let i = 0; i < N; i++) {
            if (combined.base[i] === -Infinity) continue;
            const x = lifted.samples[i];
            if (!count && !Number.isSafeInteger(x)) continue;
            if (!cache.has(x)) cache.set(x, decimalAtomWeight(body, d.from, count ? count.countAt(x) : x));
            const value = cache.get(x);
            if (value == null) continue;
            if (corrected === weights) corrected = weights.slice();
            corrected[i] = value;
          }
        }
        const delta = _weightDelta(w, combined.base, corrected, N, !!d.isLog);
        _registerReweighted(w, combined.events, delta, 0);
        // Compare weight sums so a mass already in the parent is not squared.
        const lTM = _reweightedLogMass(jointParent, combined.base, w);
        const nEff = empirical.effectiveSampleSize({ samples: lifted.samples, logWeights: w });
        const out: any = scalarMeasureN(lifted.samples,
          { logWeights: w, logTotalmass: lTM, n_eff: nEff });
        _keepAtomShape(out, parent);
        if (massOnly) out._atomMassWeights = true;
        return out;
      });
    }
    // Constant fast path: orchestrator pre-computed d.logShift (a
    // uniform per-atom additive shift). totalmass simply scales.
    const shift = d.logShift as number;
    for (let i = 0; i < N; i++) w[i] = lifted.logWeights[i] + shift;
    _registerReweighted(w, baseEvents, null, shift);
    const out: any = scalarMeasureN(lifted.samples, {
      logWeights: w,
      logTotalmass: addMass(massOf(parent), shift),
      n_eff: (typeof parent.n_eff === 'number') ? parent.n_eff : N,
    });
    _keepAtomShape(out, parent);
    if (massOnly) out._atomMassWeights = true;
    return out;
  });
}

// Carry an ARRAY-atom base's per-atom shape onto a reweighted measure: §06
// `weighted` and `normalize` change a measure's weights, never its variate
// shape, and a downstream `superpose` needs the shape to select a component
// per ATOM rather than per cell. The log-weights stay per CELL, which is what
// the parent's own uniform weights are.
//
// Both `dims` AND `shape` — the pair is the vector-atom tag. `dims` alone
// leaves consumers keyed on `shape === 'array'` reading N·k scalar atoms.
// Per-atom vector width of a measure whose atoms are rank-1 arrays, else 0.
function _vectorAtomWidth(m: any): number {
  if (!m || m.shape !== 'array' || !Array.isArray(m.dims) || m.dims.length !== 1) return 0;
  if (!m.samples || m.samples.BYTES_PER_ELEMENT === undefined) return 0;
  const k = m.dims[0] | 0;
  return k > 1 ? k : 0;
}

// Split an atom-major [N·k] buffer into k per-coordinate columns, the layout
// vector-weight path retains for downstream box consumers.
function _splitAtomColumns(samples: any, k: number): Float64Array[] {
  const N = Math.floor(samples.length / k);
  const columns: Float64Array[] = [];
  for (let i = 0; i < k; i++) {
    const col = new Float64Array(N);
    for (let n = 0; n < N; n++) col[n] = samples[n * k + i];
    columns.push(col);
  }
  return columns;
}

function _keepAtomShape(out: any, parent: any): void {
  if (!parent || parent.shape !== 'array' || !Array.isArray(parent.dims)) return;
  out.dims = parent.dims;
  out.shape = 'array';
  const perAtom = parent.dims.reduce((p: number, n: number) => p * n, 1);
  if (perAtom > 0 && out.samples && out.samples.BYTES_PER_ELEMENT !== undefined) {
    out.value = {
      shape: [Math.floor(out.samples.length / perAtom)].concat(parent.dims),
      data: out.samples,
    };
  }
}

// `weighted(w, Lebesgue(box))` / `logweighted(…)` over a vector-atom box
// base. Spec §06: dν = w · dM, and totalmass(ν) = ∫ w dM — which over a box
// is volume · E_Uniform[w], so the box's own logTotalmass carries the volume
// factor and the empirical logSumExp carries the mean.
//
// The callback receives the whole array variate through the base reference.
//
// The atom buffer and `dims` pass through untouched: reweighting changes the
// measure's weights, never its variate shape.
function _matWeightedOverBox(d: any, parent: any, ctx: any, massOnly: boolean) {
  const columns: Float64Array[] = parent._boxAxisColumns;
  const k = columns.length;
  const N = ctx.sampleCount;
  const parentLTM = massOf(parent);
  const { base: baseLW, events: baseEvents } = _baseWeightEvents(parent, N);
  const w = new Float64Array(N);
  const emit = (logTotalmass: number | null) => {
    const m: any = scalarMeasureN(parent.samples, {
      logWeights: w,
      logTotalmass,
      n_eff: empirical.effectiveSampleSize({ samples: parent.samples, logWeights: w }),
    });
    _keepAtomShape(m, parent);
    m._boxAxisColumns = columns;
    if (massOnly) m._atomMassWeights = true;
    return m;
  };

  if (!d.weightIR) {
    for (let i = 0; i < N; i++) w[i] = baseLW[i] + d.logShift;
    _registerReweighted(w, baseEvents, null, d.logShift);
    return Promise.resolve(emit(addMass(parentLTM, d.logShift)));
  }

  const evalIR = d.weightIR;
  // Preserve the per-atom vector shape instead of treating N*k coordinates
  // as scalar atoms when feeding the callback's whole variate.
  const overlay = Object.assign({}, ctx._extraRefArrays);
  overlay[d.from] = valueLib.batchOf({ shape: [N, k], data: parent.samples }, []);
  const evalCtx = Object.assign({}, ctx, { _extraRefArrays: overlay });

  const parameterMeasures: any[] = [];
  return collectRefArrays(evalIR, evalCtx, parameterMeasures).then((refArrays: any) => ctx.sendWorker({
    type: 'evaluateN', ir: evalIR, count: N, refArrays,
  })).then((reply: any) => {
    const jointParent = shared.withParameterWeights(parent, parameterMeasures);
    const combined = _baseWeightEvents(jointParent, N);
    const delta = _weightDelta(w, combined.base, reply.samples, N, !!d.isLog);
    _registerReweighted(w, combined.events, delta, 0);
    return emit(_reweightedLogMass(jointParent, combined.base, w));
  });
}

// Is the weight slot of a `weighted`/`logweighted` node a function of a LATENT
// (rather than of the variate alone, a constant, or a called function)? Reuses
// crn-normalize's test verbatim, so the two mass routes cannot drift on what
// "θ-dependent" means — in particular on a REIFIED weight, whose boundary
// binding names live in `self` and look latent until the parameters come out.
function _weightIsThetaDependent(inner: any, ctx: any): boolean {
  const { crnWeightIsThetaDependent } = require('./crn-normalize.ts');
  const w = inner.args[0];
  const isFn = w.kind === 'call' && w.op === 'functionof' && Array.isArray(w.params);
  return crnWeightIsThetaDependent(
    { weightParams: isFn ? w.params : [], weightBody: isFn ? w.body : w, axes: [] }, ctx);
}

// IR expression for the per-atom log mass log Z(θ_i), or null when the
// pooled divisor is already right for the shape. THROWS when the mass moves
// with a latent and no expression is available — see the refusal below.
//
// Three expression sources, all shared with the density routes so the sampler
// divides by the number `logdensityof` subtracts:
//   • crn-normalize's box integral log Z(θ) for `weighted(f, Lebesgue(box))`.
//   • leaf-mass-quad's log Z(θ) for `weighted(f, B)` with a
//     continuous scalar probability leaf `B`.
//   • normalize-mass's `logTotalMassExpr` for scalar factors, without
//     exponentiating a logweight before taking its logarithm again.
function _perAtomLogMassExpr(name: string, ctx: any): any | null {
  const { crnNormalizeLogMassExpr, crnRecognize, crnWeightIsThetaDependent } = require('./crn-normalize.ts');
  const { logTotalMassExpr } = require('./normalize-mass.ts');
  const { expandMeasureIR } = require('./derivations.ts');
  const ir = expandMeasureIR(name, ctx.derivations, new Set(), ctx.bindings);
  const shape = crnRecognize(ir);
  if (shape && crnWeightIsThetaDependent(shape, ctx)) {
    // Over the node budget this THROWS rather than returning null: the pooled
    // divisor is the wrong number under a θ-dependent weight, and it is the one
    // the caller would fall back to.
    return crnNormalizeLogMassExpr(ir);
  }
  // The same for a continuous scalar probability LEAF base — the shape this
  // route used to REFUSE while the density route baked a constant. Both now
  // divide by the same expression (leaf-mass-quad.ts).
  const { leafLogMassExpr } = require('./leaf-mass-quad.ts');
  const leafExpr = leafLogMassExpr(ir, ctx);
  if (leafExpr != null) return leafExpr;
  if (!ir || ir.kind !== 'call' || ir.op !== 'normalize'
      || !Array.isArray(ir.args) || ir.args.length !== 1) return null;
  const inner = ir.args[0];
  /* c8 ignore start -- defensive: `expandMeasureIR` of a one-argument
     `normalize` always yields a call node for the inner measure */
  if (!inner || inner.kind !== 'call') return null;
  /* c8 ignore stop */
  const isW = (inner.op === 'weighted' || inner.op === 'logweighted')
    && Array.isArray(inner.args) && inner.args.length === 2;
  // §06 normalize's own recommended mixture spelling puts the θ-dependent
  // weights INSIDE the superpose — "To build a normalized mixture distribution,
  // use normalize(superpose(weighted(w1, M1), weighted(w2, M2)))" — and §06
  // superpose makes its mass "ν(A) = M₁(A) + M₂(A) + …", i.e. Σ_i w_i over
  // probability components, which is normalize-mass's superpose arm. matSuperpose
  // now emits atom i's own slice mass, so the divisor has to come from here.
  // A superpose reaches here as the `select{branches}` lowering with no
  // logweights and no selector, or as a bare `superpose{args}` — the same two
  // forms normalize-mass's own arm recognises. A select carrying explicit
  // logweights or a selectorName is not a raw additive superposition.
  let supComps: any = null;
  if (inner.op === 'select'
      && inner.logweights == null && inner.selectorName == null) {
    supComps = inner.branches;
  /* c8 ignore start -- `expandMeasureIR` gives a superpose derivation the
     `select` form, so the bare `superpose{args}` node never reaches this call
     site; the arm is kept because normalize-mass's own recogniser accepts it
     and the two must not drift on what a superposition looks like */
  } else if (inner.op === 'superpose') {
    supComps = inner.args;
  }
  /* c8 ignore stop */
  const isSup = Array.isArray(supComps) && supComps.length > 0;
  if (!isW && !isSup) return null;
  const wComps = (isW ? [inner] : supComps).filter((c: any) =>
    c && c.kind === 'call' && (c.op === 'weighted' || c.op === 'logweighted')
    && Array.isArray(c.args) && c.args.length === 2);
  if (!wComps.some((c: any) => _weightIsThetaDependent(c, ctx))) return null;
  const expr = logTotalMassExpr(inner);
  if (expr != null) return expr;
  // A superpose with a component `totalMassExpr` cannot express — a nested
  // `normalize`, a `truncate`, an `iid` — has no closed-form Σ_i w_i. (A `lawof`
  // component does NOT land here: `expandMeasureIR` inlines it to its leaf.)
  // Return null rather than refuse: null is the POOLED divisor, which is what
  // this shape already had, and it is the RIGHT number wherever the component
  // weights sum to a constant — a mixing weight and its complement, every such
  // spelling in the corpus. Refusing would reject shapes that sample correctly.
  // Where the sum genuinely moves with a latent the pooled divisor leaves the
  // usual residue; that is the open shape recorded in
  // flatppl-dev/TODO-flatppl-js.md, now narrowed to non-leaf components.
  if (isSup) return null;
  // A θ-dependent mass with no expression to divide by. The pooled divisor
  // would return a measure whose θ-marginal is the prior TILTED by Z(θ), and
  // spec §06 `normalize`: "given a measure M with finite total mass
  // Z = totalmass(M) > 0, returns the probability measure M / Z … On a
  // non-nullary kernel, normalizes the output measures" — each θ-slice is a
  // probability measure, so the θ-marginal of the sampled joint is the prior
  // unchanged. Refuse rather than hand back the tilt: the caller can see a
  // refusal, and cannot see a wrong ensemble.
  throw new Error('normalize(' + name + '): the total mass of the inner measure moves '
    + 'with a latent, and this engine has no per-θ expression for it (its mass is '
    + 'not a scalar factor over a probability measure, an integral over a Lebesgue '
    + 'box, or an integral over a continuous scalar probability leaf). Sampling it '
    + 'against the POOLED mass would return the prior '
    + 'tilted by Z(θ); spec §06 normalize makes each θ-slice a probability measure, '
    + 'so refusing instead. Rewrite the measure so its mass is closed-form in the '
    + 'latent, or score it with logdensityof rather than sampling it.');
}

// Per-atom `log Z(θ_i)` for a `normalize` whose inner measure's mass moves with
// a latent, or null when the pooled divisor is already right for the shape.
//
// WHY THE SAMPLER NEEDS IT. `matNormalize` divides the parent's weights by
// their POOLED sum, which is the parent's mass averaged over the atom
// ensemble. When the weight references a latent, the parent's mass is Z(θ_i) —
// a DIFFERENT number per atom — and a pooled divisor leaves the residue
// Z(θ_i)/E[Z] on atom i. Spec §06 makes `normalize(M)` a probability measure
// for each θ, so the θ-marginal of the sampled joint must be the prior
// untouched; the residue tilts it towards large-Z θ instead. Two measured
// witnesses, each against a closed-form prior mean:
//   • `f = exp(theta * x)` over [0,1], θ ~ Uniform(0, 4): E[θ] was 2.809
//     against the prior's 2.0, matching the Z-tilted quadrature 2.8073.
//   • `weighted(theta, Normal(0, 1))`, θ ~ Uniform(1, 5): E[θ] was 3.4464
//     against the prior's 3.0, matching the Z-tilted E[θ²]/E[θ] = 3.4444.
//
// The expressions come from `crn-normalize.ts`, `leaf-mass-quad.ts` and
// `normalize-mass.ts`, the same builders the density routes use — so the
// divisor here is the one
// `logdensityof` subtracts, which is what makes the two routes score one
// measure.
// NOTHING is caught here. A null means the pooled divisor is right for the
// shape — a θ-INDEPENDENT weight, whose mass is one constant. Every path where
// it would be wrong throws instead: an `expandMeasureIR` failure, a θ-dependent
// mass with no expression (the refusal in `_perAtomLogMassExpr`), and a θ-dependent
// weight body over crn-normalize's node budget. Catching any of them would
// reinstate the pooled divisor, the wrong number this path exists to remove.
function _perAtomLogMass(name: string, ctx: any, N: number, expr?: any): Promise<Float64Array | null> {
  try {
    if (expr === undefined) expr = _perAtomLogMassExpr(name, ctx);
  } catch (e) {
    return Promise.reject(e);
  }
  if (expr == null) return Promise.resolve(null);
  return collectRefArrays(expr, ctx)
    .then((refArrays: any) => ctx.sendWorker({ type: 'evaluateN', ir: expr, count: N, refArrays }))
    .then((reply: any) => {
      const out = new Float64Array(N);
      for (let i = 0; i < N; i++) {
        const logZ = reply.samples[i];
        if (!Number.isFinite(logZ)) {
          throw new Error('normalize(' + name + '): the estimated total mass of the inner '
            + 'measure is ' + Math.exp(logZ) + ' at atom ' + i
            + '; spec §06 leaves normalize undefined when Z is zero or infinite');
        }
        out[i] = logZ;
      }
      return out;
    });
}

function matNormalize(d: DerivationNormalize, ctx: any, name: string) {
  let shifted: any, logMass: any;
  let sourceName = d.from;
  let source = ctx.derivations[sourceName];
  const seen = new Set<string>();
  while (source && source.kind === 'alias' && !seen.has(source.from)) {
    seen.add(source.from);
    sourceName = source.from;
    source = ctx.derivations[sourceName];
  }
  if (source?.kind === 'weighted' && source.isVariateWeight) {
    const ir = orchestrator.expandMeasure(sourceName, ctx);
    if (ir) {
      const { checkWeightSupport, scalarInterval } = require('./normalize-mass.ts');
      checkWeightSupport(ir, ctx.fixedValues);
      // A finite sample cannot certify integrability on an unbounded
      // interval. Use the same fixed integral as the density walker.
      const support = scalarInterval(ir.args[1], ctx.fixedValues);
      // Remove the same common scale from the sampled log weight and
      // the per-draw divisor. Keep the unnormalized parent unchanged.
      if (!source.isLog && ir.op === 'weighted') {
        const leaf = require('./leaf-mass-quad.ts').leafNormalization({kind:'call',op:'normalize',args:[ir]},ctx);
        if (leaf) logMass = leaf.logMass;
        if (logMass?.offset) {
          const fn = leaf.inner.args[0];
          const weightIR = require('./ir-walk.ts').mapIR(fn.body, (n:any) =>
            n.kind === 'ref' && n.name === fn.params[0] ? {kind:'ref',ns:'self',name:source.from} : n);
          shifted = { ...source, weightIR, isLog:true };
        }
      }
      if (support && !Number.isFinite(support.hi - support.lo)
          && [...orchestrator.collectSelfRefs(ir)].every(n => ctx.fixedValues?.has(n))) {
        const mass = density.fixedComponentLogMass(ir, ctx);
        if (mass != null && !Number.isFinite(mass)) {
          throw new Error('normalize: total mass must be positive and finite (spec §06)');
        }
      }
    }
  }
  if (source && source.kind === 'truncate') {
    const ir = orchestrator.expandMeasure(source.from, ctx);
    if (ir && ir.kind === 'call' && require('./forward-cdf.ts').hasCdf(ir.op)) {
      return transforms.matTruncate(source, ctx, true);
    }
  }
  // normalize(base): shift weights so they sum to 1 (logTotalmass = 0).
  // Record/tuple-typed parents: same logic as matWeighted's record
  // branch — the top-level logWeights array carries the joint
  // weighting; per-field samples and weights stay untouched.
  // Used by `normalize(restrict(M, x))` (complement route emits a
  // record-shaped kernel application; selector route emits a
  // bayesupdate of a record-shaped prior).
  const samples = shifted ? matWeighted(shifted,ctx) : ctx.getMeasure(d.from);
  return samples.then((parent: any) => {
    // A finite sample can hide a divergent tail or miss all positive
    // atoms. Apply the same count sum used by totalmass before drawing.
    if (source?.kind === 'weighted' && source.isVariateWeight) {
      const ir = orchestrator.expandMeasure(sourceName, ctx);
      let base = ir;
      while (['weighted', 'logweighted', 'pushfwd'].includes(base?.op)) base = base.args[1];
      if (require('./discrete-product.ts').discreteInterval(base, ctx.fixedValues)
          && [...orchestrator.collectSelfRefs(ir)].every(n => ctx.fixedValues?.has(n))) {
        parent = _fixedComponent(sourceName, parent, ctx);
      }
    }
    const isRecord = parent && parent.shape === 'record' && parent.fields;
    const isTuple  = parent && parent.shape === 'tuple'  && parent.elems;
    if (isRecord || isTuple) {
      // Retained chains keep the sampler's row count through normalization.
      const N = parent.diagnostics?.retained ? parent.diagnostics.nSamples : ctx.sampleCount;
      const { base: baseLW, events: baseEvents } = _baseWeightEvents(parent, N);
      // The structured branch takes the same per-atom divisor as the scalar
      // one: a record variate does not make the parent's mass constant, and
      // `weighted(theta, joint(a = …, b = …))` tilted E[θ] to the identical
      // 3.4464 the scalar witness produced.
      return _perAtomLogMass(name, ctx, N).then((perAtomLogZ: Float64Array | null) => {
        requireNonzeroMass(parent, source);
        const w = new Float64Array(N);
        for (let i = 0; i < N; i++) {
          w[i] = perAtomLogZ ? baseLW[i] - perAtomLogZ[i] : baseLW[i];
        }
        const lse = empirical.logSumExp(w);
        if (!Number.isFinite(lse)) {
          throw new Error('normalize(' + name + '): total mass must be positive and finite (spec §06)');
        }
        for (let i = 0; i < N; i++) w[i] -= lse;
        // §06 "Normalization and mass" divides by the total mass, which is the
        // per-atom divisor plus the pooled shift — ONE weighting event on top
        // of the parent's, kept as a stored correction rather than re-derived
        // by subtracting arrays (a mask's -Infinity would give NaN).
        _registerReweighted(w, baseEvents, _negated(perAtomLogZ), -lse);
        // From the OUTPUT weights, as the scalar branch does: the per-atom
        // divisor changes them, so the parent's own n_eff no longer describes
        // this ensemble.
        const nEff = empirical.effectiveSampleSize({ logWeights: w });
        const out: any = isRecord
          ? Object.assign(empirical.recordMeasure(parent.fields, w),
              { logTotalmass: 0, n_eff: nEff })
          : Object.assign(empirical.tupleMeasure(parent.elems, w),
              { logTotalmass: 0, n_eff: nEff });
        // A pooled shift does not introduce variate dependence, so the parent's
        // classification carries through.
        if (parent.diagnostics) out.diagnostics = parent.diagnostics;
        if (parent._atomMassWeights) out._atomMassWeights = true;
        return out;
      });
    }
    const lifted = empirical.materialiseUniform(parent);
    const N = lifted.logWeights.length;
    const baseEvents = lineage.lineageOf(lifted.logWeights).events;
    return _perAtomLogMass(name, ctx, N, logMass).then((perAtomLogZ: Float64Array | null) => {
      requireNonzeroMass(parent, source);
      const w = new Float64Array(N);
      // Divide by the per-atom mass FIRST when there is one, then renormalise:
      // the remaining pooled shift is the θ-independent constant that turns the
      // importance-weighted ensemble into a probability measure.
      if (perAtomLogZ) {
        for (let i = 0; i < N; i++) w[i] = lifted.logWeights[i] - perAtomLogZ[i];
      } else {
        for (let i = 0; i < N; i++) w[i] = lifted.logWeights[i];
      }
      const lse = empirical.logSumExp(w);
      if (!Number.isFinite(lse)) {
        throw new Error('normalize(' + name + '): total mass must be positive and finite (spec §06)');
      }
      for (let i = 0; i < N; i++) w[i] -= lse;
      // One weighting event over the parent's: the per-atom divisor and the
      // pooled shift (§06 "Normalization and mass").
      _registerReweighted(w, baseEvents, _negated(perAtomLogZ), -lse);
      const nEff = empirical.effectiveSampleSize({ samples: lifted.samples, logWeights: w });
      const out: any = scalarMeasureN(lifted.samples,
        { logWeights: w, logTotalmass: 0, n_eff: nEff });
      // A vector-atom parent (a Lebesgue box) stays vector-atom: normalize
      // changes weights, never the variate shape. Without this the 2-D box's
      // `dims` is dropped and every consumer reads N·k scalar atoms.
      _keepAtomShape(out, parent);
      if (parent._boxAxisColumns) out._boxAxisColumns = parent._boxAxisColumns;
      // A pooled shift does not introduce variate dependence, so the parent's
      // classification carries through.
      if (parent.diagnostics) out.diagnostics = parent.diagnostics;
      if (parent._atomMassWeights) out._atomMassWeights = true;
      return out;
    });
  });
}

// Fold the composite fallback's per-POSITION importance weights (one per
// inflated N·k atom) onto the N-atom axis `iid`'s output lives on.
//
// §06 `iid` is "the product measure $M^{\otimes N}$", and §06 `normalize` makes
// each factor "the probability measure $M / Z$". So when the inflated
// materialisation of `M` represents its law by REWEIGHTING uniform positions —
// `normalize(weighted(f, Q))`, whose atoms sit at Q's positions and carry
// $f/Z$ in `logWeights` — the joint proposal for atom b is its k positions
// drawn from Q, and the target/proposal ratio for the product is the PRODUCT of
// the k per-coordinate ratios, i.e. the SUM of the k log weights. Dropping them
// (an `arrayMeasure(samples, dims, null)` rebuild) hands back a draw from the
// UNNORMALIZED base instead: `iid(normalize(weighted(x -> exp(x),
// Normal(0, 1))), 3)` is exactly Normal(1, 1)^⊗3 by conjugacy, and every
// coordinate came out at Normal(0, 1)'s mean, a full sigma low.
//
// Returns null when the positions already represent the law on their own (no
// weights, or weights that are exactly equal, as every equal-weight fallback
// shape produces). Null keeps the output's `logWeights` absent rather than an
// all-equal array, which preserves `propagateLogWeights`'s reference-identity
// dedupe for the shapes that were already right.
//
// Shared value-draw weights are removed by the repeat-axis context before this
// fold. The remaining weights belong to each coordinate, even when a slice
// mass depends only on their common parameter and is equal within a block.
//
// The result is renormalised to sum to one in log space. Absolute mass is
// separate metadata: matIid preserves it when the algebra certifies a fixed
// inner mass, rather than trying to recover it from these relative weights.
function _foldIidBlockLogWeights(
  innerM: any, N: number, k: number, fromName: string,
): Float64Array | null {
  const lw = innerM && innerM.logWeights;
  if (!lw) return null;
  // An EXACTLY equal array is the fallback's equal-weight case (a resampled
  // superpose, a θ-independent normalize whose divisor cancelled): the positions
  // already represent the law and there is nothing to fold. A zero- or
  // one-length array lands here too, which is why the fold below needs no
  // separate empty-axis guard.
  let allEqual = true;
  for (let i = 1; i < lw.length; i++) {
    if (lw[i] !== lw[0]) { allEqual = false; break; }
  }
  if (allEqual) return null;
  /* c8 ignore start */
  // The weight axis must be the inflated N·k axis: the inner measure is
  // materialised at `sampleCount = N * k`, so a different length means some
  // handler returned an ensemble off the repeat axis and the k-block fold would
  // mix atoms.
  if (lw.length !== N * k) {
    throw new Error('iid: the inner measure "' + fromName + '" returned '
      + lw.length + ' importance weights for ' + N + ' atoms × ' + k
      + ' inner draws; the fallback cannot fold a weight axis it cannot align '
      + 'with the repeat axis');
  }
  /* c8 ignore stop */
  const out = new Float64Array(N);
  for (let b = 0; b < N; b++) {
    let s = 0;
    for (let j = 0; j < k; j++) s += lw[b * k + j];
    out[b] = s;
  }
  const lse = empirical.logSumExp(out);
  /* c8 ignore start */
  // Every atom weightless or infinite. Unreachable from a `normalize` parent,
  // whose own weights already sum to one over the inflated axis, and from a
  // `weighted` parent, whose all-underflowed weights would be equal and return
  // null above. Guarded because `out[b] -= lse` would otherwise write NaN.
  if (!Number.isFinite(lse)) {
    throw new Error('iid: the inner measure "' + fromName + '" gives every atom '
      + 'total weight ' + Math.exp(lse) + '; spec §06 leaves normalize undefined '
      + 'when Z is zero or infinite');
  }
  /* c8 ignore stop */
  for (let b = 0; b < N; b++) out[b] -= lse;
  return _registerAtomWeightEvent(out);
}

// Combine the k-block coordinate product with the weight streams the repeat
// axis SHARES across an atom's k inner draws.
//
// A tiled value draw (`tileMeasureAtomMajor`) is ONE draw held constant across
// the block, so its importance weight is ONE weighting event for the atom and
// enters the atom's weight ONCE — unlike a per-coordinate weight, which enters
// k times (§06 `iid`, the product measure M^⊗N: the coordinates are
// independent GIVEN the shared parameters, so only the coordinates multiply).
// Summing a shared stream over the block would raise it to the power k: with
// `theta ~ normalize(weighted(x -> exp(0.5 x), Normal(0, 1)))` (exactly
// Normal(0.5, 1)) feeding `iid(normalize(weighted(x -> exp(0.1 x),
// Normal(mu = theta, sigma = 1))), 2)`, a doubled theta weight tilts E[theta]
// to 1.0 and E[y] to 1.1 where the oracle is 0.5 and 0.6.
//
// That is why the shared streams are kept OFF the inflated per-position axis
// (matIid strips them from the tiled measure) rather than summed and then
// decomposed: `blockLW`'s sum cannot be un-summed afterwards.
//
// Renormalised to sum to one in log space, like `_foldIidBlockLogWeights`.
// A certified fixed inner mass is carried separately by matIid.
// Returns null when there is nothing to carry, keeping `logWeights` absent
// rather than an all-equal array (`propagateLogWeights`'s dedupe contract).
function _combineIidAtomWeights(
  blockLW: Float64Array | null, sharedLW: Float64Array[], N: number,
): Float64Array | null {
  if (!sharedLW.length) return blockLW;
  for (const w of sharedLW) {
    /* c8 ignore start */
    // A shared stream is the PARENT-N measure matIid tiled, so its axis is N by
    // construction. A mismatch means some handler returned an ensemble off the
    // atom axis, and adding it would mix atoms.
    if (w.length !== N) {
      throw new Error('iid: a per-atom weight stream shared across the repeat '
        + 'axis has ' + w.length + ' weights for ' + N + ' atoms; the fold '
        + 'cannot align a weight axis with the atom axis');
    }
    /* c8 ignore stop */
  }
  const joined = empirical.propagateLogWeights(
    (blockLW ? [blockLW] : []).concat(sharedLW).map(logWeights => ({ logWeights })));
  const lse = empirical.logSumExp(joined);
  /* c8 ignore start */
  // Same guard as the block fold's: a non-finite joint normalizer would make
  // the subtraction below produce NaN. Unreachable from a `normalize` parent, whose
  // weights already sum to one.
  if (!Number.isFinite(lse)) {
    throw new Error('iid: the weight streams shared across the repeat axis give '
      + 'every atom total weight ' + Math.exp(lse) + '; spec §06 leaves '
      + 'normalize undefined when Z is zero or infinite');
  }
  /* c8 ignore stop */
  if (lse === 0) return joined;
  const out = Float64Array.from(joined, (w: number) => w - lse);
  return lineage.derive(out, joined, [lineage.newEvent(null, -lse)]);
}

// The weight-carrying fields a RESOLVED-LEAF `iid` inherits from the parameter
// measures its leaf draw conditions on.
//
// §06 `iid` is "the product measure $M^{\otimes N}$", and §06 bind is
// $(\nu \mathbin{>>=} \kappa)(B) = \int_X \kappa(x)(B)\, d\nu(x)$, which §06
// `kchain`'s "equivalence with stochastic nodes" gives as `theta ~ M;
// y ~ K(theta)`. So `iid(Normal(mu = theta, sigma = 1), k)` integrates each
// coordinate against theta's MEASURE. When theta represents its law by
// reweighting proposal positions — `normalize(weighted(f, Q))`, whose atoms sit
// at Q's positions with $f/Z$ in `logWeights` — an `arrayMeasure(samples, dims,
// null)` rebuild integrates against Q instead: `theta ~ normalize(weighted(x ->
// exp(x), Normal(0, 1)))` is exactly Normal(1, 1) by conjugacy, and every
// coordinate of `iid(Normal(mu = theta, sigma = 1), 3)` read Normal(0, 1)'s
// mean (0.006 / 0.023 / 0.036 against the oracle 1), a full sigma low, with
// `logWeights` absent.
//
// **Once only, not per coordinate.** The parameters are pinned PER ATOM —
// `collectRefArrays` runs at the parent's N and the worker takes `repeat = k`
// against length-N param columns, so one parameter draw serves an atom's k
// inner positions. It is therefore ONE weighting event for the atom and enters
// the atom's weight ONCE. `_foldIidBlockLogWeights`'s k-block product is for a
// PER-POSITION weight axis, which this path has none of (`sampleN` and
// `truncateSampleN` both reply `logWeights: null`, so the draw introduces no
// event of its own); summing over the block here would raise the shared event
// to the power k. `propagateLogWeights` is that once-only fold, and it keeps
// the dedupe contract the rest of the engine relies on: a stream two parameters
// share counts once, and a single-stream parent is passed forward BY REFERENCE
// rather than cloned, which is how the independence dedupe recognises it
// downstream. Same combination `matSample` uses for a non-iid draw.
function _iidLeafParentOverlay(parents: any[], N: number) {
  const lw = empirical.propagateLogWeights(parents);
  return {
    logWeights: lw,
    // The parameters' own total mass, to add to whatever the leaf contributes.
    // `normalize` leaves its weights summing to one, so a draw at a normalized
    // parameter ensemble still reports mass 0 in log space.
    logMass: lw ? empirical.logSumExp(lw) : 0,
    // Read off the resulting weights: a weighted parameter ensemble leaves far
    // fewer effective atoms than N, so the draw must not report a confident N.
    n_eff: lw ? empirical.effectiveSampleSize({ logWeights: lw }) : N,
  };
}

// A conditional inner law with a fixed mass Z has product mass Z^k even
// when its normalized shape depends on a shared stochastic parameter. A
// materialised inner mass may instead be pooled over that parameter, and
// (E[Z])^k is not E[Z^k], so it is never a substitute for this certificate.
// Unknown/unsupported algebra keeps the existing fallback metadata; generic
// variate weights and latent-dependent masses remain outside this repair.
function _iidFixedLogTotalmass(from: string, k: number, ctx: any): number | null {
  const { expandMeasureIR, closedFormLogTotalmass } = require('./derivations.ts');
  // Expansion of a marginal chain can contain only the last kernel's density
  // fragment; its prior mass is supplied separately by the density pipeline.
  // Certify only derivations whose expansion carries the complete mass algebra.
  const complete = new Map<string, boolean>();
  const hasCompleteMassAlgebra = (name: string): boolean => {
    if (complete.has(name)) return complete.get(name)!;
    complete.set(name, false);
    const d = ctx.derivations[name];
    if (!d) return false;
    let ok = false;
    if (d.kind === 'normalize') {
      ok = true;
    } else if (_isLeafDistributionDeriv(d)) {
      ok = d.logTotalmass == null || Number.isFinite(d.logTotalmass);
    } else if (['alias', 'weighted', 'iid', 'pushfwd', 'truncate'].includes(d.kind)) {
      ok = hasCompleteMassAlgebra(d.from);
    } else if (d.kind === 'superpose') {
      ok = d.fromNames.every(hasCompleteMassAlgebra);
    } else if (d.kind === 'record') {
      ok = Object.values(d.fields).every(n => hasCompleteMassAlgebra(n as string));
    } else if (d.kind === 'tuple') {
      ok = d.elems.every(hasCompleteMassAlgebra);
    }
    complete.set(name, ok);
    return ok;
  };
  if (!hasCompleteMassAlgebra(from)) return null;
  // NOT wrapped in a catch. A measure with no expanded density IR makes
  // `expandMeasure` RETURN null rather than throw, and
  // `closedFormLogTotalmass(null)` then declines, which is the uncertified
  // answer this function already gives. So a catch here could only ever hide
  // a real fault. The one throw reachable from this call is `jointchain`'s
  // duplicate-label refusal, a MODEL error that must reach the user instead of
  // degrading into an uncertified mass. Removing the former catch changed no
  // test in the engine suite.
  const ir = expandMeasureIR(from, ctx.derivations, new Set(), ctx.bindings);
  const inner = closedFormLogTotalmass(ir, ctx.bindings) ?? density.fixedComponentLogMass(ir, ctx);
  return typeof inner === 'number' && Number.isFinite(inner) ? k * inner : null;
}

/** Preserve the inferred column schema without sampling an empty product (§06
 * iid). Lifted anonymous measures can borrow the type of their draw alias. */
function _emptyRecordIid(name: string, ctx: any) {
  let tableType: any = null;
  for (const [bindingName, binding] of ctx.bindings) {
    let type = binding.inferredType;
    if (type && type.kind === 'measure') type = type.domain;
    if (!type || type.kind !== 'table') continue;
    let current = bindingName;
    const seen = new Set<string>();
    while (current !== name && !seen.has(current)) {
      seen.add(current);
      const deriv = ctx.derivations[current];
      if (!deriv || deriv.kind !== 'alias') break;
      current = deriv.from;
    }
    if (current === name) { tableType = type; break; }
  }
  if (!tableType) throw engineLimitation('iid', 'empty record product',
    'the inferred column schema is unavailable');
  const emptyColumn = (type: any): any => {
    if (type.kind === 'table' || type.kind === 'record') {
      const columns: Record<string, any> = {};
      for (const [key, value] of Object.entries(type.columns || type.fields)) {
        columns[key] = emptyColumn(value);
      }
      return { __table__: true, columns, nrows: 0 };
    }
    const shape = [0];
    let elem = type;
    for (; elem && elem.kind === 'array'; elem = elem.elem) shape.push(...elem.shape);
    const value: any = valueLib.batchOf({ shape, data: new Float64Array(0) }, shape.length > 1 ? [] : null);
    if (elem?.prim === 'complex') {
      value.dtype = 'complex';
      value.im = new Float64Array(0);
    }
    return value;
  };
  const table = emptyColumn(tableType);
  return { shape: 'table', ...table, value: table, logTotalmass: 0, n_eff: 1 };
}

// iid over a record law held in importance weights (matIid): the SIR pool
// grows until its effective sample size is this many times the row count,
// and stops at this many candidate rows.
const IID_SIR_ESS_PER_ROW = 10;
const IID_SIR_MAX_ROWS = 1 << 20;
// Is `name` a measure over records? (Its inferred domain.)
function _isRecordLaw(name: string, ctx: any): boolean {
  const t = ctx && ctx.bindings && ctx.bindings.get ? ctx.bindings.get(name)?.inferredType : null;
  return !!(t && t.kind === 'measure' && t.domain && t.domain.kind === 'record');
}

// Is `name` an iid over a record law, whose one draw is a k-row table (a
// dataset)? A viewer materialises it at one atom, the only count it has.
function isRecordIidDataset(name: string, ctx: any): boolean {
  let n = name;
  const seen = new Set<string>();
  while (ctx.derivations && ctx.derivations[n] && ctx.derivations[n].kind === 'alias' && !seen.has(n)) {
    seen.add(n);
    n = ctx.derivations[n].from;
  }
  const d = ctx.derivations && ctx.derivations[n];
  return !!(d && d.kind === 'iid' && _isRecordLaw(d.from, ctx));
}

const IID_RECORD_ENSEMBLE = 'iid: sampling iid over a record measure at >1 atoms (an ensemble '
  + 'of tables) is not supported; sample a single dataset (1 atom)';

function matIid(name: string, d: DerivationIid, ctx: any) {
  // iid(M, n, …): N atoms × k inner draws, atom-major packed into
  // one Float64Array. Worker's sampleN takes an optional repeat=k.
  // Parameters are pinned per atom (refArrays), so iid samples within
  // atom i share atom-i's parameter context.
  //
  // totalmass: M^k (in log: k · M.logTotalmass).
  // n_eff: inherits M's n_eff.
  //
  // §06 permits a derived-zero record product, with its column schema intact.
  const _k0 = d.dims.reduce((p: any, n: any) => p * n, 1);
  if (_k0 === 0
      && require('./derivations.ts')._isRecordValuedMeasureBase(d.from, ctx.bindings)) {
    return Promise.resolve(_emptyRecordIid(name, ctx));
  }
  // Resolution: peel through alias / normalize (both sample-
  // preserving — normalize just adjusts logTotalmass, samples
  // unchanged) to reach the underlying sample / truncate derivation,
  // then dispatch to sampleN (vanilla) or truncateSampleN (truncated)
  // with `count = N * k` so iid blocks are produced in one worker
  // round-trip.
  const reifiedVariates = _reifiedVariatesUnder(
    d.from, ctx.derivations, ctx.bindings);
  // A captured draw's parameters belong to its copied trace. The leaf path
  // pins parameters per atom, so only an uncaptured constructor can use it.
  const resolved = reifiedVariates.size === 0
    ? _resolveIidLeaf(d.from, ctx.derivations) : null;
  // Fixed count cuts use the occupied atom sum in the ordinary truncate
  // handler. Rejection can miss every atom in a narrow tail interval.
  if (!resolved || resolved.kind === 'truncate' && resolved.setDescr
      && require('./discrete-product.ts').discreteInterval(resolved.distIR, ctx.fixedValues)) {
    // Composite-inner fallback: when the iid's inner measure is a
    // composite (superpose / select / pushfwd / bayesupdate / nested
    // iid / …), there's no single worker primitive to batch the
    // whole `iid(M, k)` at — we re-enter the kind-dispatch pipeline
    // for M with an inflated sample count = N × k and reshape the
    // resulting flat samples to [N, …dims]. The kind-specific
    // handler (matSuperpose / matSelect / matPushfwd / …) then runs
    // at the inflated count, picking up per-atom-weight resolution,
    // per-atom branch selection, etc., that the materialiseMeasureIR
    // fast paths can't do.
    //
    // Uses a child ctx with a FRESH cache + inflated sampleCount
    // so the inflated-count materialisation doesn't pollute the
    // parent ctx's cache for the same name at N atoms.
    //
    // **Repeat axis (spec §06 within-atom conditional independence).**
    // The `iid` axis of size k recorded on this binding's axisStack
    // (`dissolver.propagateAxisStack`; engine-concepts §22.4) is a
    // REPEAT axis: with stochastic upstream params in M (e.g.
    // `psi ~ Beta(1,1); zib = superpose(weighted(psi,…),…);
    // y ~ iid(zib, k)`), spec §06 is "draw psi_i per atom, then k iid
    // draws from M *at that psi_i*". A naive inflate-to-N×k would draw
    // N×k INDEPENDENT psi — correct marginal, wrong joint (the k inner
    // draws wouldn't share atom-i's psi_i). The child `getMeasure`
    // below splits the dependency graph along measure-vs-value: M's
    // iid-replicated MEASURE subtree (branch selection, leaf draws)
    // redraws freshly at N×k, while the atom-level VALUE draws it
    // conditions on are materialised once at parent-N and TILED ×k
    // (atom-major, via `tileMeasureAtomMajor`) so atom i's k inner
    // positions all see psi_i. Classification is by inferred type
    // (non-measure ⇒ value draw); an unknown type defaults to fresh
    // (the pre-repeat-axis behaviour), so tiling only ever engages for
    // a positively-identified value — it can never mis-share a measure.
    // Tiling also makes y's psi the SAME canonical draw every other
    // consumer of psi sees (the old redraw used a separate seed stream).
    //
    // **Reified-law variates are exempt from the tiling** (§06 `iid`: "When
    // `M` is a reified law, each of the $N$ copies carries its own copy of
    // the reified sub-DAG"). `lawof(u)`'s variate `u` is value-TYPED, so
    // classification by type alone tiled it and every coordinate of
    // `iid(weighted(2.0, lawof(u)), 3)` was the SAME draw — var = cov, a
    // singular diagonal where §06 defines a product measure. The variate is
    // reached in MEASURE position (`_reifiedVariatesUnder`), so a node reached
    // ONLY as a parameter is never exempt: `iid(Normal(mu = u, …), n)` and the
    // repeat axis share exactly as before.
    //
    // A stochastic node in BOTH positions asks to be fresh per coordinate and
    // shared across coordinates at once. The trace walk refuses that as an
    // invalid model instead of using one cached value for both meanings.
    if (!ctx.derivations || !ctx.derivations[d.from]) {
      return Promise.reject(new Error('iid: cannot resolve leaf sample IR for ' + d.from));
    }
    const k = d.dims.reduce((p: any, n: any) => p * n, 1);
    const N = ctx.sampleCount;
    // iid over a record law is one k-row table: an ensemble of N tables has
    // no single value (see the record arm below). Refuse it before drawing
    // the N·k rows a viewer-sized N would otherwise materialise first.
    if (N !== 1 && _isRecordLaw(d.from, ctx)) return Promise.reject(new Error(IID_RECORD_ENSEMBLE));
    // Weight streams a tiled value draw brings in — ONE weighting event per
    // atom, shared by its k inner draws, so they are held OFF the inflated
    // per-position axis and folded into the atom weight once
    // (`_combineIidAtomWeights`). Repeated arrays are collected once here;
    // the final fold also de-duplicates events shared by distinct arrays.
    const sharedAtomLW: Float64Array[] = [];
    const sharedSeen = new Set<Float64Array>();
    // An inflated context drawing `count` inner positions: one block of k per
    // atom for the product measure, or K·k candidate rows for the SIR pool of
    // a record law held in importance weights (below).
    const inflate = (count: number, tag: string) => {
      const inflatedCache = new Map();
      const inflatedCtx: any = Object.assign({}, ctx, {
        sampleCount: count,
        // Repeat axis: the inflated batch is N blocks of k contiguous
        // inner draws ([N, k] row-major). Resampling handlers (matSuperpose)
        // read this to resample WITHIN each k-block, so atom b's k inner
        // draws stay conditioned on atom b's params (within-atom conditional
        // independence, spec §06) instead of mixing across atoms.
        repeatBlock: count / N,
        // Domain-separated child rootKey: the ':iid_fallback' tag keeps
        // this child's seed stream distinct from any sample-step seed
        // derived at this same `name` higher up the call stack (e.g.
        // matSample at line 92 / line 497 / line 1349). xxhash32-derived
        // tags + foldIn give us the full 96 bits of separation between
        // (parent rootKey + name vs. parent rootKey + name+':iid_fallback').
        rootKey: nameSeed(name + tag, ctx.rootKey),
      });
      inflatedCtx.getMeasure = function(nn: string) {
        if (inflatedCache.has(nn)) return inflatedCache.get(nn);
        // Repeat-axis split (see the block comment above). A binding is
        // an atom-level VALUE draw iff its inferred type is non-measure AND
        // it is not a reified law's variate; those are held constant across
        // the k inner draws by tiling the parent's N-atom draw ×k. Everything
        // else — M itself, its sub-measures, and the variates of the reified
        // laws inside it — redraws freshly at the inflated N×k count.
        const bdef = (ctx.bindings && ctx.bindings.get)
          ? ctx.bindings.get(nn) : null;
        const bt = bdef && bdef.inferredType;
        const isValueDraw = !!(bt && bt.kind && bt.kind !== 'measure')
          && !reifiedVariates.has(nn);
        let p: any;
        if (isValueDraw) {
          p = Promise.resolve(ctx.getMeasure(nn)).then((m: any) => {
            const tiled = tileMeasureAtomMajor(m, N, k);
            // The draw is held constant across the block, so its weight is the
            // atom's, not the position's: record it for the once-only fold and
            // keep it off the inflated axis, where the k-block product would
            // raise it to the power k. At k = 1 there is no block and no tiling —
            // the weights stay on the (N·1) axis, where the fold already counts
            // each exactly once.
            if (tiled !== m && m && m.logWeights) {
              if (!sharedSeen.has(m.logWeights)) {
                sharedSeen.add(m.logWeights);
                sharedAtomLW.push(m.logWeights);
              }
              tiled.logWeights = null;
            }
            return tiled;
          });
        } else {
          p = materialiseMeasure(nn, inflatedCtx);
        }
        inflatedCache.set(nn, p);
        return p;
      };
      return inflatedCtx;
    };
    const inflatedCtx = inflate(N * k, ':iid_fallback');
    return inflatedCtx.getMeasure(d.from).then((innerM: any) => {
      // An empty product factor contributes no mass to an enclosing sum.
      // Keep the zero measure until an actual draw or normalization.
      const empty = k > 0 && massOf(innerM) === -Infinity;
      if (empty && density.fixedComponentLogMass(orchestrator.expandMeasure(d.from, ctx), ctx) !== -Infinity) {
        requireNonzeroMass(innerM, ctx.derivations[d.from]);
      }
      // §06 makes an iid product measure's mass Z^k. When the algebra cannot
      // certify Z, this measure's mass is UNKNOWN, and recording 0 would claim
      // totalmass exactly 1 — a silent WRONG answer rather than a missing one.
      // `null` IS that unknown, and every mass reader must propagate it or
      // refuse (`massOf` / `addMass` in `materialiser-shared.ts`); only a
      // `totalmass` query raises. Sampling and density read the samples, not
      // this field, so the refusal costs the query, not the whole measure.
      const logTotalmass: number | null = empty ? -Infinity : _iidFixedLogTotalmass(d.from, k, ctx);
      // §06 `iid` is a product measure, so the k inner positions' importance
      // weights multiply into ONE weight per atom, and a weight stream shared
      // across the block joins it once. Folded before either branch below
      // rebuilds the measure, so neither can drop them silently.
      const foldedLW = _combineIidAtomWeights(
        _foldIidBlockLogWeights(innerM, N, k, d.from), sharedAtomLW, N);
      // G1 (spec §03/§06): a record-valued inner measure (a joint/record
      // materialises to `.fields`, not `.samples`) — the k iid record draws
      // form a TABLE (an array of records is a table). Assemble the per-field
      // ensembles into a `__table__` value column-wise, the shape the density
      // path's walkIid table branch scores — so sampling and density stay in
      // agreement (scar zone).
      if (innerM.fields) {
        if (d.dims.length !== 1) {
          return Promise.reject(new Error(
            'iid: multi-axis iid over a record measure is out of scope (G1); '
            + 'a table has one row axis (spec §03)'));
        }
        if (N !== 1) {
          // An N-atom ENSEMBLE of record-iid draws is N separate k-row tables;
          // no single {__table__, columns, nrows} value represents it without
          // lying about nrows (columns would hold N·k entries while a table's
          // nrows is k), and tableRow/table-indexing would then mis-extract.
          // Refuse rather than emit an ambiguous table (refuse-don't-mislower;
          // a measure-algebra scar zone). N=1 — a single sampled dataset,
          // the real use — is produced below.
          return Promise.reject(new Error(IID_RECORD_ENSEMBLE));
        }
        // The k rows of the one table: row r is row `rows[r]` of the draws
        // `chunks` hold end to end (all rows of the one chunk in order when
        // `rows` is null).
        const tableOf = (chunks: any[], rows: Int32Array | null, extra: any) => {
          const offsets: number[] = [];
          let total = 0;
          for (const c of chunks) { offsets.push(total); total += c.rows; }
          const locate = (g: number) => {
            let j = chunks.length - 1;
            while (offsets[j] > g) j--;
            return [j, g - offsets[j]];
          };
          const columns: Record<string, any> = {};
          for (const fk of Object.keys(chunks[0].m.fields)) {
            const fvs = chunks.map((c: any) => c.m.fields[fk]);
            const fv = fvs[0];
            const datas = fvs.map((f: any) => (f.value && f.value.data) || f.samples);
            if (datas.some((x: any) => !x)) throw new Error('iid: record field "' + fk + '" produced no samples');
            if (Array.isArray(fv.value)) {
              columns[fk] = rows ? Array.from(rows, (g) => { const [j, r] = locate(g); return fvs[j].value[r]; }) : fv.value;
              continue;
            }
            // A field's per-row value may itself be a vector (nested iid,
            // kernel-broadcast, MvNormal): its inner element dims follow the
            // row axis. Read them from the field Value's trailing shape; a
            // scalar field has none.
            const innerElemShape = (fv.value && Array.isArray(fv.value.shape)
              && fv.value.shape.length > 1) ? fv.value.shape.slice(1) : [];
            const width = innerElemShape.reduce((p: number, n: number) => p * n, 1);
            const pick = (srcs: any[]) => {
              if (!rows) return srcs[0];
              const out = new Float64Array(k * width);
              for (let r = 0; r < k; r++) {
                const [j, i] = locate(rows[r]);
                out.set(srcs[j].subarray(i * width, (i + 1) * width), r * width);
              }
              return out;
            };
            columns[fk] = { shape: [k].concat(innerElemShape), data: pick(datas) };
            if (valueLib.isComplexValue(fv.value)) {
              columns[fk].im = pick(fvs.map((f: any) => f.value.im));
              columns[fk].dtype = 'complex';
            }
          }
          const table: any = { __table__: true, columns, nrows: k };
          return Object.assign({
            shape: 'table', __table__: true, columns, nrows: k,
            value: table, logTotalmass, n_eff: 1,
          }, extra);
        };
        if (!foldedLW) {
          try { return tableOf([{ m: innerM, rows: k }], null, {}); } catch (e) { return Promise.reject(e); }
        }
        // §06 `normalize` holds this law as importance weights on each row,
        // and iid asks for k independent rows of the normalized law. Draw a
        // pool of weighted rows of the measure under `normalize`, doubling it
        // until its effective sample size reaches IID_SIR_ESS_PER_ROW · k, and
        // pick k rows with replacement in proportion to their weights
        // (sampling importance resampling): the pick normalizes the pool once,
        // which is the `normalize` itself. A chunk's weights represent its
        // empirical measure, whose uniform part is 1/(rows); adding
        // log(rows) puts every chunk on one scale, so the pool grows by the
        // missing rows instead of being redrawn. The pool stops at a row cap
        // with a warning naming its ESS. A weight shared by the whole block
        // (a weighted parameter ancestor) is one weight for the one atom; no
        // row resampling can carry it.
        const refuseShared = () => Promise.reject(new Error(
          'iid: the record measure "' + d.from + '" carries an importance weight '
          + 'shared by its whole block (a weighted parameter ancestor), and iid '
          + 'over it samples one k-row table whose single atom cannot carry it '
          + '(spec §06 normalize, §06 iid). Sampling this shape is not '
          + 'implemented; the density path can still score it via '
          + 'logdensityof/totalmass'));
        if (sharedAtomLW.length > 0 || !innerM.logWeights) return refuseShared();
        // The `normalize` the row weights come from: the law itself, or one
        // reached through steps that keep each row and its weight (an alias,
        // a pushforward, a relabel). The weighted measure under it holds the
        // same rows with their raw weights.
        let normName = d.from;
        const walked = new Set<string>();
        while (['alias', 'pushfwd', 'relabel'].includes(ctx.derivations[normName]?.kind) && !walked.has(normName)) {
          walked.add(normName);
          normName = ctx.derivations[normName].from;
        }
        const normD = ctx.derivations[normName];
        const notNormalize = () => Promise.reject(new Error('iid: the record measure "' + d.from
          + '" holds its law in importance weights that no normalize of a weighted measure, '
          + 'row for row, carries, so its rows have no raw weight to resample by '
          + '(spec §06 normalize, §06 iid)'));
        if (!normD || normD.kind !== 'normalize') return notNormalize();
        const chunkOf = (poolCtx: any, rows: number) => Promise.all([
          poolCtx.getMeasure(d.from),
          poolCtx.getMeasure(normName),
          poolCtx.getMeasure(normD.from),
          _perAtomLogMass(normName, poolCtx, rows),
        ]).then(([law, norm, weighted, perRowLogZ]: any[]) => {
          if (sharedAtomLW.length > 0) throw new Error('shared');
          if (!law || !law.fields) {
            throw new Error('iid: the record measure "' + d.from + '" produced no record rows');
          }
          // The law's weights are the normalize's, row for row.
          const a = law.logWeights, b = norm && norm.logWeights;
          let aligned = !!(a && b && a.length === rows && b.length === rows);
          for (let i = 0; aligned && i < rows; i++) if (a[i] !== b[i]) aligned = false;
          if (!aligned) throw new Error('unaligned');
          const raw = new Float64Array(rows);
          const lw = weighted && weighted.logWeights;
          for (let i = 0; i < rows; i++) {
            raw[i] = (lw ? lw[i] : -Math.log(rows)) + Math.log(rows) - (perRowLogZ ? perRowLogZ[i] : 0);
          }
          return { m: law, rows, raw };
        });
        const target = IID_SIR_ESS_PER_ROW * k;
        const maxRows = ctx.iidSirMaxRows ?? IID_SIR_MAX_ROWS;
        const grow = (chunks: any[]): any => {
          const total = chunks.reduce((t: number, c: any) => t + c.rows, 0);
          const raw = new Float64Array(total);
          let off = 0;
          for (const c of chunks) { raw.set(c.raw, off); off += c.rows; }
          const ess = empirical.effectiveSampleSize({ logWeights: raw });
          if (!(ess > 0)) {
            throw new Error('iid: every weighted draw of "' + d.from + '" has zero weight, '
              + 'so its normalized law has no rows to resample (spec §06 normalize)');
          }
          const K = total / k;
          if (ess >= target || 2 * total > maxRows) {
            if (ess < target) {
              // eslint-disable-next-line no-console
              console.warn('iid: "' + name + '" resamples ' + k + ' rows of "' + d.from
                + '" from a pool of ' + total + ' weighted draws (K = ' + K + ') whose '
                + 'effective sample size is ' + ess.toFixed(1) + ', below ' + target
                + ' (' + IID_SIR_ESS_PER_ROW + ' per row); the row cap ' + maxRows
                + ' stops the pool, so rows may repeat');
            }
            const rows = empirical.multinomialResample(raw, k,
              makeMainThreadPrng(nameSeed(name + ':iid_sir', ctx.rootKey)));
            return tableOf(chunks, rows, { n_eff: ess, sir: { K, poolRows: total, ess } });
          }
          return chunkOf(inflate(total, ':iid_sir:' + (2 * K)), total)
            .then((next: any) => grow(chunks.concat([next])));
        };
        return chunkOf(inflatedCtx, k).then((first: any) => grow([first]))
          .catch((e: any) => (e && e.message === 'shared' ? refuseShared()
            : e && e.message === 'unaligned' ? notNormalize() : Promise.reject(e)));
      }
      // §06: positional products concatenate their numeric components.
      // Assemble that vector for each atom before restoring the iid axes.
      if (innerM.shape === 'tuple' && innerM.elems) {
        innerM = { ...innerM, value: shared.measureToParamValue(innerM, d.from, 'iid') };
      }
      const samples = innerM.samples
        || (innerM.value && innerM.value.data);
      if (!samples) {
        return Promise.reject(new Error(
          'iid: inner measure for ' + d.from + ' produced no samples'));
      }
      if (Array.isArray(samples)) {
        // Non-numeric atoms keep the iid array shape as nested values.
        const nest = (start: number, dims: number[]): any[] => {
          if (dims.length === 1) return samples.slice(start, start + dims[0]);
          const stride = dims.slice(1).reduce((a, b) => a * b, 1);
          return Array.from({ length: dims[0] }, (_, i) => nest(start + i * stride, dims.slice(1)));
        };
        return shared.measureFromAtoms(
          Array.from({ length: N }, (_, i) => nest(i * k, d.dims)),
          { logWeights: foldedLW, logTotalmass, n_eff: foldedLW
            ? empirical.effectiveSampleSize({ logWeights: foldedLW }) : N });
      }
      // outerRank=1: the [N, ...d.dims] Value is a nested vector —
      // N outer atoms × inner-of-shape-d.dims SAMPLES from the inner
      // measure. Per locked decision (TODO P3, 2026-05-30): iid output
      // carries `outerRank=1` so downstream consumers (density walker,
      // pushfwd, kernel-broadcast) distinguish iid's sample axis from
      // a "per-atom k-vector" (where outerRank would be absent or 0).
      //
      // When the inner measure is itself VECTOR-valued (e.g. a kernel-
      // broadcast `Normal.(mu, sigma)` over a D-vector → `iid(…, L)` is an
      // [L, D] matrix latent), the per-atom shape is d.dims FOLLOWED BY the
      // inner element's own dims, not d.dims alone — otherwise the recorded
      // shape ([N, L]) disagrees with the data length (N·L·D) and the density
      // walker's flattenNestedVariate mis-counts the inner axis. The inner
      // element dims are innerM.value.shape after its leading count axis;
      // for a scalar inner this is [] and the shape is unchanged.
      const innerElemShape = (innerM.value && Array.isArray(innerM.value.shape)
        && innerM.value.shape.length > 1) ? innerM.value.shape.slice(1) : [];
      const perAtomDims = d.dims.concat(innerElemShape);
      const value: any = { shape: [N | 0].concat(perAtomDims), data: samples };
      // §03: iid of an array-valued measure is an array OF those arrays, not
      // one bigger array, so its own axes form a nesting level above the
      // element's levels. A scalar element leaves the atom axis alone.
      valueLib.batchOf(value, innerElemShape.length > 0
        ? [d.dims.length, ...valueLib.levelsAfterSlice(innerM.value)]
        : []);
      if (valueLib.isComplexValue(innerM.value)) {
        value.im = innerM.value.im;
        value.dtype = 'complex';
      }
      return measureFromValue(value, {
        logWeights: foldedLW, logTotalmass,
        // k importance-weighted coordinates may leave fewer effective atoms.
        n_eff: foldedLW
          ? empirical.effectiveSampleSize({ logWeights: foldedLW }) : N,
      });
    });
  }
  const k = d.dims.reduce((p: any, n: any) => p * n, 1);
  const N = ctx.sampleCount;

  // The parameter measures the leaf draw conditions on, for
  // `_iidLeafParentOverlay`. `measureToRefValue` keeps only their per-atom
  // positions, so without this collector the weights are unreachable here.
  const leafParents: any[] = [];

  if (resolved.kind === 'truncate') {
    // Truncated leaf: route to truncateSampleN with count = N*k.
    // Output is shape=[N, ...dims] atom-major; the worker returns
    // a flat N*k Float64Array which we wrap directly.
    const measureIR = resolved.setIR
      ? { kind: 'call', op: 'truncate', args: [resolved.distIR, resolved.setIR] } : resolved.distIR;
    return collectRefArrays(measureIR, ctx, leafParents)
      .then((refArrays: any) => ctx.sendWorker({
        type: 'truncateSampleN',
        ir: resolved.distIR,
        setDescr: resolved.setDescr,
        setIR: resolved.setIR,
        // count = N outer atoms, repeat = k iid replicates per atom (atom-major
        // output of length N*k). Passing repeat (not an inflated count=N*k)
        // keeps per-atom param columns length-N so the worker indexes them by
        // atom — over-requesting count=N*k against a length-N column read
        // undefined params past index N and produced NaN samples.
        count: N,
        repeat: k,
        mode: 'rejection',
        budget: ctx.rejectionBudget != null ? ctx.rejectionBudget : 1000,
        refArrays: refArrays,
        seed: nameSeed(name, ctx.rootKey),
        normalized: resolved.normalized,
      }))
      .then((reply: any) => {
        const value = valueLib.batchOf({ shape: [N | 0].concat(d.dims), data: reply.samples }, []);
        const pw = _iidLeafParentOverlay(leafParents, N);
        return shared.withSliceMasses(Object.assign(
          empirical.arrayMeasure(reply.samples, d.dims, pw.logWeights),
          // logTotalmass scales by k (independent product of k iid
          // truncated draws — each contributes the same logShift), plus the
          // parameter measures' own mass.
          {
            value: value,
            logTotalmass: (resolved.normalized ? 0 : k * (reply.logShift || 0)) + pw.logMass,
            n_eff: pw.n_eff,
          },
        ), reply.logMasses);
      });
  }

  // Standard sample leaf — sampleN with repeat=k.
  return collectRefArrays(resolved.distIR, ctx, leafParents)
    .then((refArrays: any) => ctx.sendWorker({
      type: 'sampleN', ir: resolved.distIR, count: N, repeat: k,
      refArrays: refArrays,
      seed: nameSeed(name, ctx.rootKey),
    }))
    .then((reply: any) => {
      const pw = _iidLeafParentOverlay(leafParents, N);
      const shape = [N | 0, ...d.dims];
      // The worker returns a Value per vector or matrix event. Pack the
      // complete cells before another iid layer reads this batch.
      if (valueLib.isValue(reply.samples[0])) {
        const cells = require('./broadcast-shape.ts').tryStackBroadcastCells(reply.samples, shape);
        if (!cells) throw new Error('iid: inconsistent event shapes for ' + name);
        return measureFromValue(cells, { logWeights: pw.logWeights, logTotalmass: pw.logMass, n_eff: pw.n_eff });
      }
      const value = valueLib.batchOf({ shape, data: reply.samples }, []);
      return Object.assign(empirical.arrayMeasure(reply.samples, d.dims, pw.logWeights),
        { value, logTotalmass: pw.logMass, n_eff: pw.n_eff });
    });
}

// Derivation kinds that are SAMPLE-PRESERVING when wrapped by iid:
// peeling them changes nothing about the produced atoms (only the
// trailing mass / metadata bookkeeping that iid itself overwrites).
// Adding a new sample-preserving wrapper = one entry here, no
// per-call hand-wiring at consumers.
//
//   alias     — pure rename; samples identical.
//   normalize — divides total mass by Z; sample identities unchanged.
//
// Truncate is NOT sample-preserving (it rejection-redraws), so it's
// recognised as its own leaf shape below — it has a worker primitive
// (`truncateSampleN`) that takes the inflated count directly.
const IID_LEAF_PRESERVING_KINDS = new Set(['alias', 'normalize']);

// Derivation fields that hold the name of a SUB-MEASURE. A name reached
// along one of these is a measure the walk may keep descending through;
// distribution parameters and weight functions never appear here — they
// live in `distIR` / `weightIR` / `ir`. The walk enters value IR only
// after crossing a reification boundary.
const MEASURE_CHILD_NAME_FIELDS = ['from'];
const MEASURE_CHILD_LIST_FIELDS = ['fromNames', 'elems'];
const MEASURE_CHILD_MAP_FIELDS = ['fields'];

/**
 * The sub-measure names a `kind:'jointchain'` derivation (the whole
 * `kchain`/`jointchain` family) reaches in MEASURE position: the base
 * measure of the chain, held in `steps[0].ref`.
 *
 * Only the base step qualifies. A kernel step's variate is step-local
 * randomness the chain already redraws at every output position — §06's
 * equivalence writes `b ~ K2(a)` inside the replicated body — and its `ref`
 * names a `kernelof`/`fn` binding that is not the chain's replicated sub-DAG.
 * Following it would freshen a node §06 says nothing about, which is the
 * false-positive direction this walk must avoid.
 *
 * The `role === 'base'` half of the test carries that exclusion on its own, and
 * `!s.kernel` is NOT redundant with it: `classifyJointchain` sets `kernel` only
 * on step 0 (derivations.ts), so a kernel step at index >= 1 has no `kernel`
 * property and `!s.kernel` alone would admit it. Kernel-first chains then need
 * the `!s.kernel` half, because their step 0 IS a kernel and carries
 * `kernel: true`. Both halves are load-bearing; neither implies the other.
 *
 * A step carrying `measureIR` (an inline base, or the substituted body of an
 * applied chain) holds IR rather than a name and is unreachable, like `distIR`
 * — the same deliberate under-approximation the doc comment below describes.
 */
function _chainStepMeasureRefs(d: any): string[] {
  if (!d || d.kind !== 'jointchain' || !Array.isArray(d.steps)) return [];
  const out: string[] = [];
  for (const s of d.steps) {
    if (s && s.role === 'base' && !s.kernel && typeof s.ref === 'string') {
      out.push(s.ref);
    }
  }
  return out;
}

/**
 * The bindings inside the captured trace of a reified law in the measure
 * `name` denotes — the nodes §06 `iid` copies per coordinate:
 * "When `M` is a reified law, each of the $N$ copies carries its own copy
 * of the reified sub-DAG, stochastic ancestors included; `iid` never shares
 * nodes between copies."
 *
 * `lawof(u)` lowers to a measure-position alias whose `from` is the variate
 * `u`, so a NON-measure-typed binding reached along these edges is a
 * reification boundary. A node reached ONLY as a distribution parameter is
 * never reached, which is what keeps `iid(Normal(mu = u, …), n)`'s `u` shared —
 * §06's own example `iid(Normal(mu = a, sigma = b), 100)` reads one `a` and
 * one `b`. A stochastic node in both the external and captured closures is
 * refused as an invalid model (`IID_REIFIED_EXTERNAL_OVERLAP`), because §06
 * asks the same node to be fresh per coordinate and shared across them.
 *
 * Once a value is captured, follow all scoped self references in its IR.
 * This includes deterministic transforms and the parameters of stochastic
 * ancestors. Before that boundary, follow only the measure edges: ordinary
 * constructor parameters still belong to the parent atom.
 * A single draw uses the same walk, but retains the external ancestor
 * closure rather than applying iid's captured/external overlap rejection.
 *
 * The BASE MEASURE of a `kchain`/`jointchain` is reached the same way, through
 * `_chainStepMeasureRefs` — the chain records its components as an explicit
 * step list rather than a `from`, so the plain field list stopped at the chain
 * and every coordinate of `iid(kchain(lawof(z), K), n)` shared one `z` draw
 * (cross-coordinate covariance 10 where §06's product measure requires 0).
 *
 * A name can occur first in measure position and later inside a captured
 * trace. Track the modes separately so the first visit cannot hide ancestors.
 */
function _reifiedVariatesUnder(
  name: string, derivations: any, bindings: any, independentCopies = true,
): Set<string> {
  const out = new Set<string>();
  if (!derivations || !bindings || !bindings.get) return out;
  const seenMeasure = new Set<string>();
  const seenCaptured = new Set<string>();
  const { walkIRScoped } = require('./ir-walk.ts');
  const externalRefs: Array<[string, Set<string>]> = [];
  const visit = (nn: string, captured = false, inputs?: Set<string>) => {
    if (!nn || inputs?.has(nn)) return;
    const b = bindings.get(nn);
    // The outermost captured law determines which values stay external.
    // Its empty boundary still absorbs arguments of nested kernels.
    inputs ??= b?.lawInputs ?? (captured ? new Set<string>() : undefined);
    const bt = b && b.inferredType;
    const isValue = !!(bt && bt.kind && bt.kind !== 'measure');
    captured = captured || isValue;
    const seen = captured ? seenCaptured : seenMeasure;
    if (seen.has(nn)) return;
    seen.add(nn);
    if (captured) out.add(nn);
    if (captured && b && b.ir) {
      for (const ref of orchestrator.collectSelfRefs(b.ir)) visit(ref, true, inputs);
    }
    const d = derivations[nn];
    if (!d) return;
    const children = new Set<string>();
    for (const f of MEASURE_CHILD_NAME_FIELDS) {
      if (typeof d[f] === 'string') children.add(d[f]);
    }
    for (const f of MEASURE_CHILD_LIST_FIELDS) {
      if (Array.isArray(d[f])) for (const c of d[f]) if (typeof c === 'string') children.add(c);
    }
    for (const f of MEASURE_CHILD_MAP_FIELDS) {
      const m = d[f];
      if (m && typeof m === 'object' && !Array.isArray(m)) {
        for (const k in m) if (typeof m[k] === 'string') children.add(m[k]);
      }
    }
    for (const r of _chainStepMeasureRefs(d)) children.add(r);
    if (!captured && b && b.ir) {
      walkIRScoped(b.ir, (node: any, shadowed: Set<string>) => {
        if (node.kind === 'ref' && node.ns === 'self'
            && !shadowed.has(node.name) && !children.has(node.name)) {
          externalRefs.push([node.name, shadowed]);
        }
      });
    }
    // Lifted expressions can lack inferred types. An explicit lawof edge
    // still enters the captured trace, including anonymous transforms.
    const reifies = b && b.ir && b.ir.kind === 'call' && b.ir.op === 'lawof';
    for (const child of children) visit(child, captured || reifies, inputs);
  };
  visit(name);
  // A captured copy and an external parent value make incompatible demands of
  // one node, so the overlap is an invalid model rather than a missing feature.
  // Callable inlining can expose ancestors of an external value, so check its
  // full closure rather than only the names written at the call site.
  const seenExternal = new Map<string, Set<string>>();
  const checkExternal = (nn: string, shadowed: Set<string>) => {
    if (shadowed.has(nn)) return;
    const scopeKey = [...shadowed].sort().join('\0');
    let seenScopes = seenExternal.get(nn);
    if (!seenScopes) seenExternal.set(nn, seenScopes = new Set());
    if (seenScopes.has(scopeKey)) return;
    seenScopes.add(scopeKey);
    const b = bindings.get(nn);
    if (!b) return;
    // A single draw retains external ancestors of a stochastic measure.
    // Only iid demands both a shared parent and independent copies, which
    // makes that overlap invalid. Continue through the external closure so
    // all shared ancestors stay in the parent context for a single draw.
    if (!independentCopies) out.delete(nn);
    if (out.has(nn) && b.phase === 'stochastic') {
      // A MODEL error, deliberately NOT an `ENGINE_LIMITATION`: §06 replicates
      // a captured node per coordinate and shares a constructor parameter
      // across them, so the two roles demand contradictory things of one node
      // and no engine can honour both. Waiting for a better materialiser would
      // never resolve it — the source has to say which role it means.
      const err: any = new Error('iid: binding "' + nn + '" is both captured by a '
        + 'reified law and used as an external constructor parameter of the same '
        + 'inner measure. §06 replicates the captured copy per coordinate and '
        + 'shares the constructor parameter across them, so one node cannot carry '
        + 'both roles: this model is invalid, not merely unsupported. Bind the two '
        + 'roles to separate names to say which one you mean.');
      err.code = 'IID_REIFIED_EXTERNAL_OVERLAP';
      throw err;
    }
    walkIRScoped(b.ir, (node: any, inner: Set<string>) => {
      if (node.kind === 'ref' && node.ns === 'self') checkExternal(node.name, inner);
    }, shadowed);
  };
  if (out.size > 0) for (const [ref, shadowed] of externalRefs) checkExternal(ref, shadowed);
  return out;
}

// Walk the derivation graph to find a leaf shape iid can route to a
// SINGLE worker round-trip:
//   - 'sample'   → sampleN(<distIR>, count = N*k)
//   - 'truncate' → truncateSampleN(<distIR>, set, count = N*k)
// Peels through sample-preserving wrappers (alias / normalize / …)
// uniformly. Returns null when the chain bottoms out at a composite
// (superpose / select / iid / record / pushfwd / bayesupdate / …) —
// composites can't be batched at the worker as one call; matIid's
// composite fallback then re-enters the kind-dispatch pipeline with
// an inflated sample count.
function _resolveIidLeaf(
  name: string, derivations: any, visited?: Set<string>,
): { kind: 'sample' | 'truncate'; distIR: any; setDescr?: any; setIR?: any; normalized?: boolean } | null {
  visited = visited || new Set();
  if (visited.has(name)) return null;
  visited.add(name);
  const d = derivations[name];
  if (!d) return null;
  if (IID_LEAF_PRESERVING_KINDS.has(d.kind)) {
    const inner = _resolveIidLeaf(d.from, derivations, visited);
    return inner && d.kind === 'normalize' ? { ...inner, normalized: true } : inner;
  }
  if (d.kind === 'sample') {
    // A point atom may be a record or array. The composite path preserves
    // its shape before adding iid's axes; this fast path assumes scalar cells.
    if (d.distIR.op === 'Dirac') return null;
    return { kind: 'sample', distIR: d.distIR };
  }
  if (d.kind === 'truncate') {
    // Truncate's parent must reduce to a sample leaf — we need the
    // underlying dist IR + the set descriptor.
    const parentLeaf = _resolveIidLeaf(d.from, derivations, visited);
    if (!parentLeaf || parentLeaf.kind !== 'sample') return null;
    return { kind: 'truncate', distIR: parentLeaf.distIR, setDescr: d.setDescr, setIR: d.setIR };
  }
  return null;
}

// Resolve a `rand` state-arg IR to its rng state object {key, counter}.
// The common shape is a `self`-ref to a fixed-phase `rnginit` binding
// (in fixedValues) — return it verbatim (no valueToPlain, which would
// flatten the opaque state). Fall back to resolveIRToValue for inline /
// chained forms.
function _resolveRandState(ir: any, ctx: any): any {
  if (ir && ir.kind === 'ref' && ir.ns === 'self'
      && ctx.fixedValues && ctx.fixedValues.has(ir.name)) {
    return ctx.fixedValues.get(ir.name);
  }
  return orchestrator.resolveIRToValue(ir, ctx.bindings, ctx.fixedValues);
}

// True only when `d` is a leaf-distribution derivation — every kind that
// wraps one directly ('sample', and the dedicated multivariate kinds
// 'mvnormal' / 'dirichlet' / 'wishart' / ... ) stashes the distribution
// call IR at `.distIR`, so checking that field structurally covers all of
// them (present and future) without hardcoding the kind-name list. Every
// leaf distribution constructor is normalized (spec §08), so this is the
// materialiser-level twin of sampler.ts's `_isProvablyNormalized` leaf case.
function _isLeafDistributionDeriv(d: any): boolean {
  return !!(d && d.distIR && d.distIR.kind === 'call'
    && (samplerReg.isKnownDistribution(d.distIR.op)
      || require('./regression.ts').NAMES.has(d.distIR.op)));
}

// The composite sampler materialises its source as empirical atoms. A
// bayesupdate supplies weighted or correlated particles, including when a
// lawof, kernel or field projection hides the original posterior draw.
function usesPosteriorDraws(name: string, ctx: any): boolean {
  const { forEachIRChild } = require('./ir-walk.ts');

  function binding(source: string, seen: Set<string>): boolean {
    if (seen.has(source)) return false;
    seen.add(source);
    if (ctx.derivations?.[source]?.kind === 'bayesupdate') return true;
    return visit(ctx.bindings?.get(source)?.ir, seen);
  }

  function visit(ir: any, seen: Set<string>): boolean {
    if (!ir) return false;
    if (ir.kind === 'ref') return ir.ns === 'self' && binding(ir.name, seen);
    if (ir.op === 'bayesupdate') return true;
    // These queries consume a measure as a value. Only a stochastic
    // evaluation point can supply a draw to the surrounding expression.
    if (['totalmass', 'logtotalmass', 'densityof', 'logdensityof'].includes(ir.op)) {
      return (ir.args || []).slice(1).some((arg: any) => visit(arg, seen));
    }
    if (ir.paramSources && ir.body) {
      const local = new Set(seen);
      for (const p of ir.paramSources) if (p.kind === 'binding') local.add(p.name);
      return visit(ir.body, local);
    }
    if (ir.target?.ns === 'self' && binding(ir.target.name, seen)) return true;
    let found = false;
    forEachIRChild(ir, (child: any) => { if (!found) found = visit(child, seen); });
    return found;
  }

  return binding(name, new Set());
}

function matRandSample(name: string, d: any, ctx: any) {
  // Demand-driven composite `rand` draw (engine-concepts §11 (demand-driven composite rand);
  // classifier: derivations.classifyRandSample). `samples, _ =
  // rand(iid(M, count), state)` for a COMPOSITE M: produce `count`
  // independent iid draws by materialising M in a CHILD ctx at
  // sampleCount = count — each atom IS one iid draw (the materialiser
  // draws M's whole ancestor DAG fresh per atom). The result is a fixed
  // value (deterministic given `state`): the same [count, …variate]
  // array regardless of the session's display N.
  //
  // Seeding (the composite-rand lane contract, engine-concepts §11): one
  // randSplitLanes(state.key) gives { drawKey, succKey }. The child ctx's
  // rootKey is seeded from drawKey (split lane 0), so the draws are
  // (a) reproducible from `state` and (b) domain-separated from the
  // session's own draws of M's ancestors (which use the session rootKey).
  // The successor (split lane 1) is the chaining state — now consumed by
  // the value-domain `rand_succ` op via the SAME shared helper, so the
  // draw and successor lanes can never desync. NB the split-seeded child
  // draws differ in exact values from a per-draw walker threading the rand
  // state sequentially; distributions are preserved (calibration tests
  // check distributions, not specific draws) — composite succession chains
  // by SPLIT key-derivation, orthogonal to leaf succession (counter-advance).
  //
  // FRESH cache: the inflated-count materialisation must not pollute
  // the parent ctx's cache for these binding names at the session N
  // (mirrors matIid's composite-fallback child ctx).
  //
  // weighted / logweighted refusal (spec §07 sec:random, §13): `d.from`
  // is always a named binding (classifyRandTuple, lift.ts, requires a
  // ref) whose own derivation carries the ORIGINAL kind — a `weighted`
  // measure classifies `kind:'weighted'` whether reached bare
  // (`rand(w, state)`) or via `iid(w, n)` (same `d.from`, engine-concepts
  // §11's iid-of-composite folds through this same field). This is the
  // named-binding twin of sampler.ts's `walkWeightedRefuse`: that walker
  // only ever sees an INLINE `weighted(...)` call (composite escape-hatch
  // dispatch on `ir.op`), so it can't see this route — a named weighted
  // binding sampled via `rand`/`randsample` never reaches `sampler.walk`
  // at all (matRandSample resolves `d.from` through `ctx.getMeasure`,
  // which dispatches on the BINDING's derivation kind instead). Without
  // this check, `childCtx.getMeasure(d.from)` below resolves to `matWeighted`
  // (which correctly builds non-uniform `logWeights`) and the array-measure
  // rebuild a few lines down silently drops them — the same silent
  // wrong-answer defect `walkWeightedRefuse` closes, one binding shape away.
  const fromDeriv = ctx.derivations && ctx.derivations[d.from];
  if (usesPosteriorDraws(d.from, ctx)) {
    throw new Error("rand: 'bayesupdate' needs an exact normalized posterior sampler");
  }
  if (fromDeriv && fromDeriv.kind === 'weighted') {
    // A constant-weight `weighted`/`logweighted` collapses to the same
    // `{kind:'weighted', logShift}` derivation with no `isLog` field
    // (classifyWeighted/classifyLogWeighted, derivations.ts:981/1068) —
    // the surface spelling is genuinely not recoverable there, so name
    // both rather than guessing. A function-weight derivation always
    // carries an explicit `isLog` boolean, so that case names the exact
    // op the user wrote.
    const op = typeof fromDeriv.isLog === 'boolean'
      ? (fromDeriv.isLog ? 'logweighted' : 'weighted')
      : 'weighted/logweighted';
    throw new Error(
      `rand: '${op}' cannot be sampled (spec §07 sec:random) — a weighted `
      + `measure is not a probability measure unless renormalized. Wrap it `
      + `in normalize(...) first, or sample its base measure explicitly if `
      + `discarding the weight is intended.`
    );
  }
  // normalize(...) named binding (spec §06 normalize, §07 sec:random): a
  // NAMED `nw = normalize(w); rand(nw, state)` never reaches sampler.ts's
  // walkNormalizeRefuse (that walker only ever sees an INLINE `normalize(...)`
  // call) — it resolves here via `d.from`'s own 'normalize' derivation kind
  // instead, dispatching (via ctx.getMeasure → matNormalize) to whatever
  // materialises the wrapped base. When that base is `weighted`/`logweighted`,
  // matNormalize legitimately builds a self-normalized-importance-sampling
  // empirical measure (non-uniform logWeights summing to one in log-space) —
  // correct for density/plotting, but the array-measure rebuild below
  // (`empirical.arrayMeasure(data, variateDims, null)`) discards logWeights
  // entirely, which would silently hand back a plain unweighted draw from
  // the UNNORMALIZED base — the identical weight-dropping defect the
  // `kind === 'weighted'` check above closes for a bare weighted binding,
  // one `normalize(...)` wrapper away. Peel through any 'alias'/'normalize'
  // chain to the terminal derivation: only refuse ourselves when normalize's
  // total mass is genuinely known-but-not-samplable (its base is not
  // provably already a probability measure) — an identity `normalize(M)`
  // over an already-normalized `M` (terminal is a leaf distribution) has
  // Z = 1 and matNormalize's uniform-weight rebuild is exact, so that case
  // falls through unrefused.
  if (fromDeriv && fromDeriv.kind === 'normalize') {
    const { terminal } = shared.peelAliasNormalize(d.from, ctx.derivations);
    if (!_isLeafDistributionDeriv(terminal)) {
      throw new Error(
        `rand: 'normalize' cannot be sampled (spec §06 normalize, §07 ` +
        `sec:random) — the total mass is known in closed form, but ` +
        `sampling the normalized measure in general requires reweighting ` +
        `(importance or rejection sampling) this engine does not ` +
        `implement. Known normalization is not the same as samplable — ` +
        `the density path can still score this measure via ` +
        `logdensityof/totalmass.`
      );
    }
  }
  const state = _resolveRandState(d.stateIR, ctx);
  if (!state || !state.key) {
    return Promise.reject(new Error(
      "rand: could not resolve the rng state for '" + name + "'"));
  }
  const { drawKey } = rng.randSplitLanes(state.key);
  const count = d.count | 0;
  const childCache = new Map();
  const childCtx: any = Object.assign({}, ctx, {
    sampleCount: count,
    rootKey: drawKey,
  });
  childCtx.getMeasure = function (nn: string) {
    if (childCache.has(nn)) return childCache.get(nn);
    const p = materialiseMeasure(nn, childCtx);
    childCache.set(nn, p);
    return p;
  };
  return childCtx.getMeasure(d.from).then(function (innerM: any) {
    if (count > 0) requireNonzeroMass(innerM, ctx.derivations[d.from]);
    // §06/§03: an iid of a record-valued measure is a table with one row per
    // draw, the value the sampler's iid walk builds for the fixed path.
    if (innerM.fields) {
      const rows = Array.from({ length: count }, (_, i) => _recordAtom(innerM, i));
      const table = require('./broadcast-shape.ts').tryCollectTableRows(rows, [count]);
      return fixedValueToMeasure(table, ctx.sampleCount);
    }
    const data = (innerM.value && innerM.value.data) || innerM.samples;
    if (!data) {
      return Promise.reject(new Error(
        "rand: composite inner measure '" + d.from + "' produced no samples"));
    }
    // The inner measure's leading axis IS the iid/sample axis (count
    // atoms = count draws); its trailing axes are the per-draw variate
    // shape. outerRank=1 marks the leading axis as the sample axis for
    // downstream consumers (matIid's iid-output contract, §22.4) — only
    // meaningful when the draw has sub-structure (a vector variate).
    const innerShape = (innerM.value && innerM.value.shape) || [count];
    const variateDims = innerShape.slice(1);
    const value: any = { shape: [count].concat(variateDims), data: data };
    // The draw keeps the inner measure's own nesting below the sample axis.
    if (variateDims.length > 0) valueLib.batchOf(value, valueLib.levelsAfterSlice(valueLib.withBatchLevel(innerM.value)));
    return Object.assign(
      empirical.arrayMeasure(data, variateDims, null),
      { value: value, logTotalmass: 0, n_eff: count });
  });
}

// Atom i of a record measure as a record value: each field's atom, a scalar,
// an array cell or a nested record.
function _recordAtom(m: any, i: number): any {
  if (m.fields) {
    const out: Record<string, any> = {};
    for (const k of Object.keys(m.fields)) out[k] = _recordAtom(m.fields[k], i);
    return out;
  }
  if (m.value && valueLib.isValue(m.value) && m.value.shape.length > 1) {
    return valueLib._sliceRow(valueLib._logicalDense(m.value), i);
  }
  return m.samples[i];
}

// A joint owns measure-valued descendants, but never a draw/value binding.
// In particular lawof(x) reaches the shared x, while Normal(mu=x,...) reads
// that same x as a parameter. Lifted anonymous constructors lack inferred
// types, so use the existing measure-head catalogue and follow pure aliases.
function _isJointMeasure(name: string, ctx: any, seen?: Set<string>): boolean {
  const b = ctx.bindings && ctx.bindings.get(name);
  if (!b || b.type === 'draw') return false;
  if (b.inferredType && b.inferredType.kind !== 'deferred') {
    return b.inferredType.kind === 'measure';
  }
  if (b.synthetic && b.ir && b.ir.kind === 'call' && MEASURE_PRODUCING.has(b.ir.op)) return true;
  const d = ctx.derivations[name];
  if (!d || d.kind !== 'alias') return false;
  seen = seen || new Set<string>();
  if (seen.has(name)) return false;
  seen.add(name);
  return _isJointMeasure(d.from, ctx, seen);
}

// §06 "Joint composition": every constructor component contributes a fresh
// coordinate, including nested and wrapped measures. Each component therefore
// owns a measure-only cache. Value bindings delegate to the parent cache,
// retaining shared stochastic ancestors and reified nodes. Freshening only a
// repeated direct name misses both nested collisions and joint(lawof(x), q)
// when x was drawn from q. The enclosing binding and component index key each
// stream, so separate joints differ and evaluation order does not affect replay.
// Record/tuple value assembly keeps its existing cache behavior. Reused weighted
// factors retain the existing explicit refusal pending complete weight lineage.
function _materialiseFactorsIndependent(deps: any[], ctx: any, name: string): Promise<any[]> {
  const binding = ctx.bindings && ctx.bindings.get(name);
  const joint = binding && binding.ir && binding.ir.op === 'joint';
  const firstByName = new Map<any, Promise<any>>();
  return Promise.all(deps.map((dep: any, i: number) => {
    const firstPromise = firstByName.get(dep);
    const fresh = joint && _isJointMeasure(dep, ctx);
    const result = !fresh ? Promise.resolve(ctx.getMeasure(dep))
      : Promise.resolve(firstPromise).then((first: any) => {
      if (first && first.logWeights) {
        return Promise.reject(new Error(
          'joint/record: measure "' + dep + '" is reused as ≥ 2 independent '
          + 'factors but carries importance weights; the independent re-seed '
          + 'would make the sample-side outer weight (w1+w2) disagree with the '
          + 'density (which reads outer-only weights) — a silent IS-weight '
          + 'asymmetry. Reused WEIGHTED/posterior factors are refused; use '
          + 'distinct bindings for independent draws (combining the weight '
          + 'streams is a future enhancement).'));
      }
      const childCache = new Map();
      const child: any = Object.assign({}, ctx, {
        rootKey: nameSeed('__jointfactor$' + (joint ? name + '$' : '') + dep + '$' + i, ctx.rootKey),
      });
      child.getMeasure = function (nn: string) {
        if (joint ? !_isJointMeasure(nn, child) : nn !== dep) return ctx.getMeasure(nn);
        if (childCache.has(nn)) return childCache.get(nn);
        const p = materialiseMeasure(nn, child);
        childCache.set(nn, p);
        return p;
      };
      return child.getMeasure(dep);
    });
    if (!firstPromise) firstByName.set(dep, result);
    return result;
  }));
}

// CLM sample-side consumer (measure-lowering unification Phase 4). A clm node
// from lowerMeasure carries the canonical `body` + the declared boundary
// `inputs`. On the sample side a boundary is fed as a MEASURE: bind each
// boundary name (and its localAlias) to the materialised `from` measure (or
// its record field) in a child ctx, then walk `body` through the UNCHANGED
// materialiser — the body's draws resolve their boundary refs via the child
// getMeasure to the fed measure (the prior-feeding role the retired
// matJointchain.bindLeaf used to play), driven by the shared clm.inputs
// descriptor density also reads.
// `shared` / `fixed` inputs need no override (the parent ctx already resolves
// them via getMeasure / fixedValues). Empty boundary set ⇒ today's path.
// Carry the FED parents' importance weights onto a CLM body's output.
//
// `clm.feedInputs` binds each boundary / shared parent into `refArrays` as a
// per-atom POSITION column (`measureToRefValue`), and `collectRefArrays`
// consults that overlay BEFORE `getMeasure` — so the body's own draws never see
// the parent measures and `matSample`'s parameter-weight fold has nothing to
// fold. A parent that represents its law by REWEIGHTING proposal positions —
// `normalize(weighted(f, Q))`, whose atoms sit at Q's positions with $f/Z$ in
// `logWeights` — therefore had the rest of its law dropped at the feed.
//
// §06 `kchain`'s "Equivalence with stochastic nodes" reads `y = kchain(M, K)`
// as `theta ~ M; y ~ K(theta)`, which §06 "The measure monad" gives as bind,
// $(\nu \mathbin{\texttt{>>=}} \kappa)(B) = \int_X \kappa(x)(B)\, d\nu(x)$: the
// kernel integrates against the prior MEASURE, not against the proposal its
// atoms were drawn from. With `theta ~ normalize(weighted(x -> exp(x),
// Normal(0, 1)))` (exactly Normal(1, 1) by conjugacy) as the base of
// `kchain(theta, functionof(Normal(mu = mu, sigma = 1), mu = mu))`, the output
// measured E[y] = -0.001 against the oracle 1 at 2e5 atoms — Normal(0, 1)'s
// mean, a full sigma low — with `logWeights` absent and n_eff reporting a
// confident 200000 where theta's own was 74164.
//
// **Once only.** The feed pins one parent draw per atom and the body's kernel
// is conditionally independent given it, so the parent is ONE weighting event
// entering the atom's weight ONCE. `propagateLogWeights` is that fold, over the
// body's own output as well as the parents: it dedupes by reference identity,
// so a stream two fed inputs share — the usual case, a boundary and the shared
// latent behind it — counts once, and a single stream is passed forward BY
// REFERENCE rather than cloned, which is how the dedupe recognises it
// downstream.
//
// The RETAIN branch needs none of this: it walks `ir.body` through the
// unchanged materialiser with NO feed, so its output IS the body's own measure
// and the joint walk's `propagateLogWeights` has already folded the fields'
// weights. Nothing is rebuilt there, so nothing can be dropped.
function _clmFedParentOverlay(out: any, parents: any[]) {
  // Nothing fed carries weights: hand the body's own measure back untouched,
  // so an unweighted chain keeps `logWeights` ABSENT rather than gaining an
  // all-equal array — the shape the dedupe relies on.
  if (!empirical.propagateLogWeights(parents)) return out;
  const lw = empirical.propagateLogWeights([out].concat(parents));
  // A shallow copy, not a mutation: the body's measure is the value the walk
  // handed back and may be cached against its own name.
  const certifiedFed = _massFromEvents(lw);
  return Object.assign({}, out, {
    logWeights: lw,
    // Read off the resulting weights, so the mass follows them however many
    // streams joined — unless an event CERTIFIES its share, which supersedes
    // the atoms. `normalize` leaves its weights summing to one, so a kernel
    // draw at a normalized prior still reports mass 0 in log space.
    logTotalmass: certifiedFed != null ? certifiedFed : empirical.logSumExp(lw),
    // A weighted prior leaves far fewer effective atoms than N, so the output
    // must not report a confident N.
    n_eff: empirical.effectiveSampleSize({ logWeights: lw }),
  });
}

function matClm(ir: any, ctx: any): Promise<any> {
  const clm = require('./clm.ts');
  const marginal = !!(ir.reduce && ir.reduce.kind === 'marginal');
  // The MC marginal form only scores a density; walking it would return a
  // measure with no draws.
  if (ir.mc) {
    return Promise.reject(new Error('matClm: a Monte Carlo marginal is a density form with no '
      + 'sampler; sample the measure by name instead'));
  }

  // RETAIN (reduce=null, no history): the body is a self-contained dependent
  // joint — the base measure is materialised INLINE as a field and threaded to
  // dependent kernels by materialiseMeasureIR's joint walk. No external
  // boundary feed; walk it directly (the kchain/jointchain retain output).
  if (!marginal && !ir.marginalHistoryBody && !ir.fed) {
    return materialiseMeasureIR(ir.body, ctx);
  }

  // MARGINAL (kchain): the body is the FINAL kernel only, referencing the prior
  // EXTERNALLY — a `self`-ref to base.ref (scalar prior) or `%local` NAMED
  // params (a record-base kernel keeps `ref(%local, t1)`). Feed those columns
  // via the ONE feeding contract (clm.feedInputs, shared with the density
  // side), plus the reconstructed N-ary retained history (s_i). collectSelfRefs
  // can't see `%local` refs and the synthetic s_i aren't bindings, so feeding
  // through `ctx._extraRefArrays` (consulted by collectRefArrays before
  // getMeasure) is what reaches them. Sampling the kernel conditioned on the
  // fed prior atoms IS an ancestral draw of the marginal — reduce is a no-op on
  // the sample side (the prior columns aren't part of the output). Mirrors
  // matLogdensityof's feedInputs + extraRefArrays history feed exactly.
  return clm.feedInputs(ir, ctx).then((fed: any) => {
    // The fed parents whose importance weights the body's output must carry
    // (see `_clmFedParentOverlay`). The history joint counts once as a whole:
    // its own `logWeights` already fold its components' via `propagateLogWeights`.
    const weightParents: any[] = fed.parents.slice();
    const histP = ir.marginalHistoryBody
      ? materialiseMeasureIR(ir.marginalHistoryBody, ctx).then((histM: any) => {
          const comps = histM.elems
            || (histM.fields ? Object.keys(histM.fields).map((k) => histM.fields[k]) : null);
          if (!comps) {
            throw new Error('matClm: N-ary kchain history did not materialise '
              + 'to a joint (tuple/record) measure');
          }
          weightParents.push(histM);
          const ex: Record<string, any> = {};
          for (let i = 0; i < comps.length; i++) {
            ex['s' + i] = shared.measureToRefValue(comps[i], 's' + i, 'matClm');
          }
          return ex;
        })
      : Promise.resolve({});
    return histP.then((histExtra: any) => {
      const extra = Object.assign({}, fed.refArrays, histExtra);
      // Phase-4 safety net (audit §3 #3): declare the FED boundary names
      // on the child ctx so the module-graph resolution sites
      // (collectRefArrays / prepareDensityRefs) THROW if a boundary ref
      // ever reaches getMeasure uncovered — a feed gap must be loud, not
      // a silent re-materialisation of the like-named module binding.
      const boundaryNames = new Set<string>();
      for (const inp of ir.inputs || []) {
        const k = inp.source && inp.source.kind;
        if (k === 'boundary' || k === 'explicit') {
          boundaryNames.add(inp.name);
          if (inp.source.localAlias) boundaryNames.add(inp.source.localAlias);
        }
      }
      const child: any = Object.assign({}, ctx, {
        _extraRefArrays: extra, _boundaryNames: boundaryNames,
      });
      return shared.pushFixedEnv(child, fed.fixedEnv)
        .then(() => materialiseMeasureIR(ir.body, child))
        .then((out: any) => _clmFedParentOverlay(out, weightParents));
    });
  });
}

// The total log mass of a product of atom-aligned factors, or null when a
// factor's own mass is uncertified.
//
// The factors are NOT independent in general. A `jointchain` kernel step, and a
// field of a shared-ancestor record law, are materialised with their ancestors'
// atoms as parameters, so their measures INHERIT those ancestors' weighting
// events. Summing the factors' `logTotalmass` therefore counted a weighted
// ancestor once per descendant: both
// `jointchain(aa = weighted(3.0, Normal(0,1)), bb = fn(Normal(_, 1.0)))` and
// `lawof(record(t = theta, xx = x))` over `theta ~ weighted(3.0, Normal(0,1))`
// reported totalmass 9 against the exact 3 (the double integral of
// 3 p(a) p(b|a)). The per-atom WEIGHTS were right throughout, because
// `propagateLogWeights` de-duplicates on the weighting events; only the mass
// read past them.
//
// So read the same events, and credit each one to the FIRST factor that
// carries it: a factor contributes its own `logTotalmass` MINUS whatever an
// ancestor already contributed through the events the two share. What is left
// over is the factor's own — the weighting it introduced, plus the residue its
// weights do not carry, which is where `truncate` records its accept rate and a
// `Lebesgue(interval(a, b))` its volume (§06 `truncate`: "Does not normalize
// automatically"). The `-log(N)` empirical baselines are excluded throughout:
// one covers the product's whole atom axis, and a factor's own `logTotalmass`
// excludes its own anyway.
//
// Crediting by SUBTRACTION is what makes an OPAQUE event — a per-atom array
// from a superposition or a resample, which has no scalar offset of its own —
// attributable. Its share is whatever mass the factor that introduced it had
// left after its own shared events, so a descendant inheriting it subtracts a
// known number rather than double-counting the whole. Before this, a
// superposition latent under `lawof(record(t = theta, xx = x))` reported
// totalmass 9 against the exact 3, and 25 against 5 at asymmetric weights.
//
// Where a factor introduces SEVERAL events that cannot be split — at least one
// of them opaque — each is credited UNKNOWN, and a later factor sharing one
// makes the whole product uncertified rather than answering. Refusing beats a
// confident wrong number.
function _productLogTotalmass(subs: any[]): number | null {
  const lineage = require('./weight-lineage.ts');
  // Event id → the log mass already credited to it, or null when this product
  // could not tell how much of a factor's mass belonged to that event.
  const credited = new Map<number, number | null>();
  let lTM: number | null = 0;
  for (const s of subs) {
    const m = massOf(s);
    if (m === null) return null;
    const w = s && s.logWeights;
    const events: any[] = w ? (lineage.lineageOf(w).events as any[]) : [];
    const model = events.filter((e: any) => !e.baseline);
    let shared = 0;
    const fresh: any[] = [];
    for (const e of model) {
      if (!credited.has(e.id)) { fresh.push(e); continue; }
      const c = credited.get(e.id);
      if (c == null) return null;
      shared += c;
    }
    lTM = addMass(lTM, m - shared);
    // ACCOUNTED versus RESIDUE, stated rather than inferred. A factor's events
    // account for part of its mass; whatever is left over is an atom-derived
    // residue, which belongs to the factor and not to any event, so a
    // descendant must never subtract it.
    //
    // Which part is "accounted" depends on whether an event CERTIFIES its own
    // share. A certified event states an exact closed form (a selector
    // mixture's Σ pᵢ Zᵢ), and the recorded mass then IS that certificate, so
    // there is no residue at all — reading the gap between the recorded mass
    // and the atoms' `logSumExp` would invent one out of the estimator's error
    // and double-count it in every dependent product. Without a certificate the
    // atoms' own sum is what the events account for, and the gap is the genuine
    // residue: a `truncate`'s accept rate, a `Lebesgue(interval(a,b))`'s volume.
    const atomMass = w ? empirical.logSumExp(w) : 0;
    const certified = fresh.filter((e: any) => e.mass != null);
    const accounted = certified.length > 0 ? m : atomMass;
    const residue = m - accounted;          // exactly 0 in the certified case
    // A certified event takes its stated share; the rest split what the events
    // account for beyond it, less what an ancestor already contributed.
    let rest = accounted - shared;
    for (const e of certified) {
      credited.set(e.id, e.mass);
      rest -= e.mass;
    }
    const opaque = fresh.filter((e: any) => e.values && e.mass == null);
    if (opaque.length > 1) {
      // Two uncertified opaque arrays introduced together cannot be told apart
      // by this rule. Credit both unknown; a later factor sharing one of them
      // makes the product uncertified rather than answering.
      for (const e of fresh) if (e.mass == null) credited.set(e.id, null);
    } else {
      // A constant event carries its own offset, so the split is exact, and
      // whatever is left over is the lone opaque event's share.
      for (const e of fresh) {
        if (e.values || e.mass != null) continue;
        credited.set(e.id, e.offset);
        rest -= e.offset;
      }
      if (opaque.length === 1) credited.set(opaque[0].id, rest);
    }
    // The contribution above is `accounted - shared + residue`, which is
    // `m - shared` either way; naming both terms is what keeps the credit
    // above honest about which of them an event may claim.
    void residue;
  }
  return lTM;
}

function matTuple(d: DerivationTuple, ctx: any, name: string) {
  // Materialise whole positional components before assembling their variate.
  // Top-level logWeights is the join of the components' weighting events.
  return _materialiseFactorsIndependent(d.elems, ctx, name).then((subs: any[]) => {
    const lw = empirical.propagateLogWeights(subs);
    const lTM = _productLogTotalmass(subs);
    let nEff = ctx.sampleCount;
    for (const s of subs) {
      if (typeof s.n_eff === 'number') nEff = Math.min(nEff, s.n_eff);
    }
    const binding = ctx.bindings?.get(name), t = binding?.inferredType;
    // §06 joint combines record variates by cat, merging their fields. A
    // conditional component (jointchain, for example) cannot be flattened
    // into independent field bindings by the classifier: retain its coupled
    // atoms and merge the materialised records instead.
    const merged = binding?.ir?.op === 'joint' && subs.every(s => s.fields)
      ? empirical.recordMeasure(Object.fromEntries(subs.flatMap(s => Object.entries(s.fields))), lw)
      : empirical.tupleMeasure(subs, lw);
    const result = Object.assign(
      merged,
      { logTotalmass: lTM, n_eff: nEff },
    );
    if (binding?.ir?.op === 'vector' && binding.phase === 'stochastic'
        && t?.kind === 'array' && t.rank === 1 && t.elem?.kind === 'scalar'
        && ['boolean', 'integer', 'real'].includes(t.elem.prim)) {
      // Keep component measures for joint-law expansion and plotting, and use
      // the existing scalar-column bridge for deterministic value consumers.
      result.value = shared.measureToParamValue(result, name, 'matTuple');
      result.samples = result.value.data;
    }
    return result;
  });
}

function matRecord(d: DerivationRecord, ctx: any, name: string) {
  // Multivariate (record / joint): each field's source binding gets
  // materialised; assembled into a record-shaped Measure (SoA — one
  // sub-measure per field). Top-level logWeights is the join across
  // fields; logTotalmass is the sum of fields' (independent product
  // measures multiply masses).
  const fieldNames = Object.keys(d.fields);
  const fieldDeps  = fieldNames.map((k) => d.fields[k]);
  return _materialiseFactorsIndependent(fieldDeps, ctx, name).then((subs: any[]) => {
    const fields: any = {};
    let nEff = ctx.sampleCount;
    for (let i = 0; i < fieldNames.length; i++) {
      fields[fieldNames[i]] = subs[i];
      if (typeof subs[i].n_eff === 'number') nEff = Math.min(nEff, subs[i].n_eff);
    }
    const lw = empirical.propagateLogWeights(subs);
    const lTM = _productLogTotalmass(subs);
    return Object.assign(
      empirical.recordMeasure(fields, lw),
      { logTotalmass: lTM, n_eff: nEff },
    );
  });
}

// A component's per-atom `logWeights` carry only the weighting events
// introduced along its OWN chain. Mass a handler recorded on `logTotalmass`
// alone never reaches them: `truncate` keeps uniform weights and puts the
// accept rate Z_t there (§06 `truncate`: "Does not normalize automatically"),
// and a `Lebesgue(interval(a,b))` base carries its volume the same way.
//
// §06 `superpose` makes the superposition "ν(A) = M₁(A) + M₂(A) + …", so
// component i must enter at its FULL mass — mixing proportion and enclosing
// normalize divisor alike. Shift its weights by the part of `logTotalmass` the
// weights do not already carry, so every consumer below (the per-index
// selection, `totalLogMass`, the per-atom slice mass) reads absolute masses.
//
// Dropping Z_i mixed
// `superpose(weighted(0.3, truncate(Normal(0,1), interval(-1,1))),
//            weighted(0.7, Normal(10,1)))`
// at 0.3 : 0.7 rather than 0.3·Z_t : 0.7 — E[y] = 6.9970 against the oracle
// 7.7364578067 — and handed the enclosing `normalize` a divisor of 1 instead
// of 0.3·Z_t + 0.7 = 0.9048068476, scoring every point log Z = 0.1000337861
// low.
//
// A zero-offset component keeps its own array, so every equal-mass
// superposition in the corpus is bit-for-bit unchanged.
function _superposeComponentWeights(p: any) {
  const u = empirical.materialiseUniform(p);
  // Unlike the mass sums above, this offset feeds the SAMPLE weights, so an
  // uncertified component cannot be carried as unknown and cannot default to
  // zero either: `null - x` is `-x` in JavaScript, a finite and wrong offset.
  // §06 fixes these mixture weights from the component masses, so without one
  // the superposition is not computable here at all.
  if (massOf(p) === null) {
    throw engineLimitation('superpose over a component with an uncertified mass',
      'sampling', 'the mixture weights of §06 need that component\'s total mass');
  }
  const off = p.logTotalmass - empirical.logSumExp(u.logWeights);
  if (!Number.isFinite(off) || Math.abs(off) < 1e-12) return u;
  const lw = new Float64Array(u.logWeights.length);
  for (let i = 0; i < lw.length; i++) lw[i] = u.logWeights[i] + off;
  return Object.assign({}, u, { logWeights: lw });
}

// Cells per atom shared by every superpose component, or 1 when the components
// are scalar-atom (or do not agree on one stride, which keeps the pooled
// fallback). `sc` is the output atom count, so a component of `m · sc` samples
// holds `m` values per atom.
function _isStructuredMeasure(m: any): boolean {
  return !!m && m.samples == null && (m.fields != null || Array.isArray(m.elems));
}

// A stand-in for a structured component: its "sample" at atom i encodes
// (component, atom) as pi·n + i, and it carries the component's weights and
// mass, so the selection and weight code below treats it like a scalar one.
function _superposeIndexProxy(m: any, pi: number, n: number): any {
  const samples = new Float64Array(n);
  for (let i = 0; i < n; i++) samples[i] = pi * n + i;
  const proxy: any = { samples, logWeights: m.logWeights || null };
  if (m.logTotalmass !== undefined) proxy.logTotalmass = m.logTotalmass;
  if (m.n_eff !== undefined) proxy.n_eff = m.n_eff;
  if (m._atomMassWeights) proxy._atomMassWeights = m._atomMassWeights;
  return proxy;
}

// Rebuild a structured measure from the selected (component, atom) codes:
// every leaf of component c contributes its atom-a block.
function _gatherStructured(components: any[], codes: Float64Array, n: number, name: string): any {
  const pick = (k: number) => [Math.floor(codes[k] / n), codes[k] % n];
  const leaf = (ms: any[], path: string): any => {
    // §06 positional joints concatenate their coordinates. Different
    // partitions of one vector, including a flat vector, can share a sum.
    if (ms.some(m => m.elems)) {
      ms = ms.map(m => m.elems
        ? measureFromValue(shared.measureToParamValue(m, name, 'superpose'), {}) : m);
    }
    const m0 = ms[0];
    if (m0.fields) {
      const keys = Object.keys(m0.fields);
      const fields: any = {};
      for (const k of keys) {
        if (!ms.every((m: any) => m.fields && m.fields[k])) {
          throw new Error("superpose '" + name + "': the record components do not share field '"
            + path + k + "' (spec §06: one variate space)");
        }
        fields[k] = leaf(ms.map((m: any) => m.fields[k]), path + k + '.');
      }
      return empirical.recordMeasure(fields, null);
    }
    const v0 = m0.value;
    if (v0 && Array.isArray(v0.shape) && v0.shape[0] === n && !v0.im) {
      if (!ms.every(m => m.value?.shape.length === v0.shape.length
          && v0.shape.every((d: number, i: number) => m.value.shape[i] === d))) {
        throw new Error("superpose '" + name + "': the components must share one variate space (spec §06)");
      }
      const block = v0.data.length / n;
      const data = new Float64Array(n * block);
      for (let k = 0; k < n; k++) {
        const [c, a] = pick(k);
        const src = ms[c].value.data;
        for (let j = 0; j < block; j++) data[k * block + j] = src[a * block + j];
      }
      const out = Object.assign({}, v0, { data });
      return measureFromValue(out, {});
    }
    if (m0.samples && m0.samples.length === n) {
      const data = new Float64Array(n);
      for (let k = 0; k < n; k++) { const [c, a] = pick(k); data[k] = ms[c].samples[a]; }
      return scalarMeasureN(data, {});
    }
    throw new Error("superpose '" + name + "': field '" + path.replace(/\.$/, '')
      + "' of a record component has a layout this engine cannot superpose yet");
  };
  return leaf(components, '');
}

function _superposeCellsPerAtom(lifted: any[], sc: number): number {
  if (!(sc > 0) || lifted.length === 0) return 1;
  const m = lifted[0].samples.length / sc;
  if (!Number.isInteger(m) || m <= 1) return 1;
  return lifted.every((l: any) => l.samples.length === m * sc) ? m : 1;
}

// Captured value nodes retain their atom identity across component traces.
// Walk the bindings before measure expansion: Dirac(theta) and lawof(theta)
// both classify as aliases, while expanding them loses that shared identity.
function _superposeCapturedParents(names: string[], ctx: any): Promise<any[][]> {
  if (!ctx.bindings) return Promise.resolve(names.map(() => []));
  const { walkIRScoped } = require('./ir-walk.ts');
  return Promise.all(names.map(name => {
    const captures = new Set<string>();
    const visited = new Map<string, Set<string>>();
    const visit = (nn: string, shadowed: Set<string>) => {
      if (shadowed.has(nn) || ctx._extraRefArrays?.[nn] != null) return;
      const key = [...shadowed].sort().join('\0');
      let scopes = visited.get(nn);
      if (!scopes) visited.set(nn, scopes = new Set());
      if (scopes.has(key)) return;
      scopes.add(key);
      const b = ctx.bindings.get(nn);
      if (!b || (b.phase === 'fixed' && !isFunctionLikeBinding(b))) return;
      if (b.phase === 'stochastic' && !isFunctionLikeBinding(b)
          && ((b.inferredType && b.inferredType.kind !== 'measure') || b.type === 'draw')) {
        captures.add(nn);
        return;
      }
      walkIRScoped({ kind: 'call', args: [b.ir], bijection: b.bijection },
        (node: any, inner: Set<string>) => {
          if (node.kind === 'ref' && node.ns === 'self') visit(node.name, inner);
          if (node.kind === 'call' && node.target?.ns === 'self') visit(node.target.name, inner);
        }, shadowed);
    };
    visit(name, new Set());
    return Promise.all([...captures].map(ctx.getMeasure));
  }));
}

function drawCounts(name: string, values: number[], weights: number[], logTotalmass: number, ctx: any) {
  const rng = makeMainThreadPrng(nameSeed(name, ctx.rootKey));
  const indices = empirical.multinomialResample(weights, ctx.sampleCount, rng);
  return scalarMeasureN(Float64Array.from(indices, (i: number) => values[i]), {
    logWeights: null, logTotalmass, n_eff: ctx.sampleCount });
}

// Keep the conditional proposal weights, but use the fixed integral for
// branch selection. Missing all positive atoms does not prove a zero sum.
function _fixedComponent(name: string, m: any, ctx: any): any {
  const d = ctx.derivations[name];
  const missed = massOf(m) === -Infinity;
  if (!missed && d?.kind !== 'weighted' && d?.kind !== 'truncate') return m;
  if (d?.kind === 'weighted' && (d.logShift === -Infinity ||
      !missed && d.logShift != null && ctx.derivations[d.from]?.kind === 'sample')) return m;
  // A scalar weight on the supplied inputs is the conditional mass
  // multiplier itself. Do not integrate it over an unrelated variate.
  if (missed && d?.kind === 'weighted' && d.weightIR && !d.isVariateWeight) {
    const refs = [...orchestrator.collectSelfRefs(d.weightIR)];
    if (refs.some(n => ctx._boundaryNames?.has(n))
        && refs.every(n => ctx._boundaryNames.has(n) || ctx.fixedValues.has(n))) return m;
  }
  const ir = orchestrator.expandMeasure(name, ctx);
  const values: number[] = [], weights: number[] = [];
  const visit = missed
    ? (k: number, lw: number) => { values.push(k); weights.push(lw); } : undefined;
  const logTotalmass = density.fixedComponentLogMass(ir, ctx, visit);
  if (missed && logTotalmass !== -Infinity) {
    if (weights.length && Number.isFinite(logTotalmass)) {
      return drawCounts(name, values, weights, logTotalmass, ctx);
    }
    throw engineLimitation('drawing a superpose component', 'sampling',
      'all sampled weights were zero, but §06 requires the mass of the entire component');
  }
  return logTotalmass == null ? m : { ...m, logTotalmass };
}

function matSuperpose(name: string, d: DerivationSuperpose, ctx: any) {
  if (d.fromNames.length === 0) {
    throw new Error('superpose: the empty superposition is the zero measure; sampling is undefined (spec §06)');
  }
  // Add component measures by selecting a branch for each output atom.
  // Independent importance components can first be resampled; captured and
  // repeated components keep their local correction on the output weights.
  // The total mass remains the sum of the component masses.
  //
  // **Repeat axis (spec §06).** Under an `iid(superpose(…), k)`
  // composite fallback, matIid sets `ctx.repeatBlock = k` (the iid
  // axis recorded on the binding's axisStack). §06's `iid` entry makes
  // the k inner draws of atom b a product measure — "the product
  // measure M^⊗N … `iid` never shares nodes between copies" — so each
  // must INDEPENDENTLY select a component, while still sharing atom b's
  // per-atom params (weights / component params, tiled into the
  // inflated batch by `tileMeasureAtomMajor`). Both properties come
  // from selecting per OUTPUT INDEX rather than per block: index i
  // picks among the components' own index-i draws, which are atom b's,
  // and consumes its own prng draw. A pool-resample across the whole
  // block instead pinned a component per slot (see the selection loop
  // below).
  return Promise.all([
    Promise.all(d.fromNames.map(ctx.getMeasure)),
    _superposeCapturedParents(d.fromNames, ctx),
  ]).then(([parentMeasures, captured]: [any[], any[][]]) => {
    // Record- and tuple-valued components (`superpose(prior, prior)` over a
    // `lawof(record(…))`) have no flat `samples`. Select over per-component
    // atom INDICES with the same weights, then gather every field leaf by the
    // chosen (component, atom) pairs, so a record atom moves as a whole.
    const structured = parentMeasures.some(_isStructuredMeasure);
    if (parentMeasures.some(m => m.fields) && !parentMeasures.every(m => m.fields)) {
      throw new Error("superpose '" + name + "': the components must share one variate space "
        + '(spec §06), but some are record measures and some are not');
    }
    parentMeasures = parentMeasures.map((m, i) => {
      // Retain conditional weights on their own parameter axis. A missed
      // variate-dependent component still needs a proof of zero mass.
      const source = ctx.derivations[d.fromNames[i]];
      if (captured[i].length && (massOf(m) !== -Infinity ||
          source?.kind === 'weighted' && !source.isVariateWeight)) return m;
      return _fixedComponent(d.fromNames[i], m, ctx);
    });
    // §06 adds masses. Empty cuts can have uniform placeholder weights.
    // Keep an all-zero sum for enclosing sums and mass queries.
    if (parentMeasures.some(m => massOf(m) === -Infinity)) {
      captured = captured.filter((_, i) => massOf(parentMeasures[i]) !== -Infinity);
      const live = parentMeasures.filter(m => massOf(m) !== -Infinity);
      if (!live.length) return parentMeasures[0];
      parentMeasures = live;
    }
    const parents = structured ? parentMeasures.map((m: any, pi: number) => _superposeIndexProxy(m, pi, ctx.sampleCount)) : parentMeasures;
    let totalN = 0;
    for (const p of parents) totalN += p.samples.length;
    if (totalN === 0) {
      return measureFromValue(
        { shape: [0], data: new Float64Array(0) },
        { logWeights: null, logTotalmass: -Infinity, n_eff: 0 });
    }
    const sc = ctx.sampleCount;
    const parameterEvents = lineage.unionEvents(captured.flat()
      .filter(p => p.logWeights).map(p => p.logWeights));
    const parameterIds = new Set(parameterEvents.map((e: any) => e.id));
    const hasCaptures = captured.some(ps => ps.length > 0);
    // Preserve the existing independent-component SIR path: its positions
    // represent the component's law while its total mass is unchanged.
    // Captured parameters cannot be permuted independently of their values.
    // A repeat axis also keeps proposal positions: systematic resampling can
    // correlate adjacent coordinates. Both paths retain the per-index local
    // importance correction below instead of baking it into positions.
    const K = (typeof ctx.repeatBlock === 'number' && ctx.repeatBlock > 1)
      ? ctx.repeatBlock : 1;
    const liftPrng = makeMainThreadPrng(nameSeed(name + ':superpose-lift', ctx.rootKey));
    const lifted = parents.map((p: any, pi: number) => {
      let u = _superposeComponentWeights(p);
      if (hasCaptures) {
        // Read contributions from their events, never output-minus-parent:
        // support masks can contain -Infinity in both arrays.
        const original = empirical.materialiseUniform(p).logWeights;
        const local = lineage.lineageOf(original).events
          .filter((e: any) => !e.baseline && !parameterIds.has(e.id));
        const residue = massOf(p) - empirical.logSumExp(original);
        const baseline = -Math.log(sc);
        if (Number.isFinite(residue) && residue !== 0) local.push(lineage.newEvent(null, residue));
        const weights = lineage.sumEvents(local.concat([
          lineage.newEvent(null, baseline, true),
        ]), sc);
        u = { samples: p.samples, logWeights: weights };
      }
      const lw = u.logWeights;
      let mn = Infinity, mx = -Infinity;
      for (let i = 0; i < lw.length; i++) { if (lw[i] < mn) mn = lw[i]; if (lw[i] > mx) mx = lw[i]; }
      // Keep captured nodes and repeated coordinates on their original axis.
      if (mx - mn < 1e-9 || K !== 1 || captured[pi].length > 0 || u.samples.length !== sc) return u;
      // A parent whose spread is a variate-INDEPENDENT per-atom MASS is atom
      // i's own slice mass, not an importance weight: its positions already
      // represent that slice's law, and §06's recommended mixture spelling —
      // "To build a normalized mixture distribution, use
      // normalize(superpose(weighted(w1, M1), weighted(w2, M2)))" — puts the
      // per-atom MIXING PROPORTION there. Baking it into positions replaces
      // w(θ_i) with the pooled E[w], so the selection below mixes every atom at
      // E[w] and the latent decouples from the variate: Beta(2,5) mixing
      // N(0,1) with N(10,1) measured cov(p, y) ≈ 0 against the closed-form
      // −10·Var(p) = −0.2551020408. Leave those weights on the atom and let the
      // per-index selection read them.
      // The flag alone, not `_weightsAreAtomMassOnly`: the uniform case already
      // returned above.
      if (p && p._atomMassWeights === true) return u;
      const idx = empirical.systematicResample(lw, sc, liftPrng);
      const rs = new Float64Array(sc);
      for (let i = 0; i < sc; i++) rs[i] = u.samples[idx[i]];
      const tm = empirical.logSumExp(lw);            // this parent's total mass
      const ew = new Float64Array(sc);
      ew.fill(tm - Math.log(sc));
      return { samples: rs, logWeights: ew };
    });
    const combinedLogWeights = new Float64Array(lifted.reduce(
      (count: number, l: any) => count + l.logWeights.length, 0));
    let weightOffset = 0;
    for (const l of lifted) {
      combinedLogWeights.set(l.logWeights, weightOffset);
      weightOffset += l.logWeights.length;
    }
    const totalLogMass = hasCaptures
      ? empirical.logSumExp(parents.map(massOf))
      : empirical.logSumExp(combinedLogWeights);
    if (!(totalLogMass > -Infinity)) {
      throw new Error("superpose '" + name + "': every component has zero mass, "
        + 'so the superposition is the zero measure and there is nothing to '
        + 'draw from (spec §06: "when every weight is zero it is the zero '
        + 'measure … sampling undefined"). Its log-density is still defined, '
        + 'and is −∞ everywhere.');
    }
    // ARRAY-ATOM components (a vector or matrix variate: `MvNormal`, and the
    // §06 multivariate `ksuperpose` mixture that expands to a superposition of
    // them) hold `cells` values per atom. The selection is per ATOM — one
    // component choice for a whole vector — so the whole cell block moves
    // together; choosing per cell would mix coordinates from different
    // components, which gave a K = 2, d = 2 mixture both coordinates at the
    // pooled mean and a covariance neither component has.
    const cells = _superposeCellsPerAtom(lifted, sc);
    const prng = makeMainThreadPrng(nameSeed(name, ctx.rootKey));
    const out = new Float64Array(sc * cells);

    // Per-INDEX component selection is the GENERAL case, not just the
    // repeat axis: output index i selects among the P components' OWN
    // index-i draws, so a per-atom-parametric superpose (weights or
    // component params depending on a per-atom draw) keeps its
    // correspondence, and under `iid(superpose, k)` each of the k slots
    // in a block is its own iid coordinate and selects INDEPENDENTLY.
    // One `systematicResample` over P weights with n = 1 is a single
    // multinomial draw (one prng call, one position u, the first
    // cumulative bucket at or past it). Falls back to a global resample
    // only when the parents aren't all the output length (e.g. pooling
    // populations of different sizes).
    //
    // THE DEFECT this replaced. A single `systematicResample` over the
    // P×K block pool with n = K pinned a component per slot: systematic
    // resampling spreads its K positions evenly over the cumulative
    // weights ((j + u)/K for j = 0…K−1) and the pool was ordered by
    // parent, so position j fell inside parent-stratum j. With two
    // equal-weight branches and k = 3, slot 0 always took branch 0 and
    // slot 2 always branch 1 — per-coordinate means −3 / 0 / +3 where
    // §06's product of three mixtures is mean 0 in every coordinate.
    // K = 1 is unaffected: the pool is the same P weights and the same
    // single prng call, so that stream is unchanged.
    const perIndex = lifted.every((l: any) => l.samples.length === sc * cells);
    if (hasCaptures && !perIndex) {
      throw new Error('superpose: captured parameter atoms require aligned component sample counts');
    }
    if (perIndex) {
      const P = lifted.length;
      const slotLW = new Float64Array(P);
      const scratch = { cumulative: new Float64Array(P), indices: new Int32Array(1) };
      for (let i = 0; i < sc; i++) {
        // One weight selects the component for the whole vector atom.
        for (let p = 0; p < P; p++) slotLW[p] = lifted[p].logWeights[i];
        // A zero conditional slice contributes no mass. Its stored value is
        // immaterial, while other parameter atoms can still have positive mass.
        const pick = slotLW.every((w: number) => w === -Infinity) ? 0
          : empirical.systematicResample(slotLW, 1, prng, scratch)[0];
        for (let c = 0; c < cells; c++) {
          out[i * cells + c] = lifted[pick].samples[i * cells + c];
        }
      }
    } else {
      const combinedSamples = new Float64Array(totalN);
      let sampleOffset = 0;
      for (const l of lifted) {
        combinedSamples.set(l.samples, sampleOffset);
        sampleOffset += l.samples.length;
      }
      const idx = empirical.systematicResample(combinedLogWeights, sc, prng);
      for (let i = 0; i < sc; i++) out[i] = combinedSamples[idx[i]];
    }

    // Total mass = sum of parents' masses (unchanged by which atoms the
    // resampling keeps).
    let outW = new Float64Array(sc);
    if (perIndex) {
      // Atom i's own slice mass Σ_p M_p(θ_i), from §06 `superpose`'s
      // "ν(A) = M₁(A) + M₂(A) + …" applied at atom i. Pooling it instead —
      // totalLogMass − log(sc), the ensemble AVERAGE — is the same number
      // whenever the parents are equally weighted (logsumexp of P constants),
      // so this is bit-for-bit unchanged on every equal-weight and SIR-lifted
      // parent; it differs exactly where a parent keeps a per-atom mass, and
      // there the average is the pooled-divisor residue a downstream
      // `normalize` needs to divide out.
      // The repeat axis keeps this correction for every coordinate; pooling
      // it would discard the product's local importance ratios.
      const P = lifted.length;
      const slot = new Float64Array(P);
      for (let i = 0; i < sc; i++) {
        for (let p = 0; p < P; p++) slot[p] = lifted[p].logWeights[i];
        const lw = empirical.logSumExp(slot);
        outW[i] = lw;
      }
    } else {
      outW.fill(totalLogMass - Math.log(sc));
    }
    if (hasCaptures || K > 1) {
      // Choosing from local importance ratios a_j and retaining their sum S
      // gives E[S*f(X_selected)|theta] = sum_j integral f dM_j. Parameter
      // events multiply this mixture once and keep their identities for joins.
      const local = outW;
      const logN = Math.log(sc);
      for (let i = 0; i < sc; i++) local[i] += logN;
      const events = [lineage.newEvent(null, -logN, true),
        ...parameterEvents.filter((e: any) => !e.baseline), lineage.newEvent(local)];
      outW = lineage.sumEvents(events, sc);
    }
    let wMin = Infinity;
    let wMax = -Infinity;
    for (let i = 0; i < outW.length; i++) {
      if (outW[i] < wMin) wMin = outW[i];
      if (outW[i] > wMax) wMax = outW[i];
    }
    const nEff = (wMax - wMin < 1e-12)
      // Equal atom weights → n_eff = N exactly, not the estimator's N(1 + ε).
      ? sc
      : empirical.effectiveSampleSize({ samples: out, logWeights: outW });
    if (structured) {
      const m: any = _gatherStructured(parentMeasures, out, ctx.sampleCount, name);
      m.logWeights = outW;
      m.logTotalmass = totalLogMass;
      m.n_eff = nEff;
      return m;
    }
    if (cells > 1) {
      // Keep the variate's per-atom shape: the components share it (§06 makes
      // every component of a superposition live on one variate space), so it
      // is the superposition's own.
      const m: any = empirical.arrayMeasure(out, _superposeAtomDims(parents, cells), outW);
      m.logTotalmass = totalLogMass;
      m.n_eff = nEff;
      return m;
    }
    return scalarMeasureN(out, {
      logWeights: outW,
      logTotalmass: totalLogMass,
      n_eff: nEff,
    });
  });
}

// The per-atom shape shared by the superpose components. Read off the first
// component that kept it; `[cells]` is the flat fallback for a component chain
// that dropped `dims` on the way (a vector variate, which is the shape every
// such chain in the corpus carries).
function _superposeAtomDims(parents: any[], cells: number): number[] {
  for (const p of parents) {
    if (p && p.shape === 'array' && Array.isArray(p.dims) && p.dims.length > 0
        && p.dims.reduce((a: number, b: number) => a * b, 1) === cells) {
      return p.dims.slice();
    }
  }
  return [cells];
}

// Synthesize the discrete-selector samples from CONSTANT branch weights
// (engine-concepts §12). A no-external-selector mixture / superpose realises
// its selector as Bernoulli(p₀) (K=2) or Categorical(p) (K≥3, 1-based per
// engine convention) over the normalised weights, sampled once over N atoms.
// Lifted verbatim from the former `materialiseSelectIR` so the constant-weight
// case shares matSelect's single gather path rather than duplicating it.
function _synthSelectorSamples(
    name: string, weights: number[], N: number, ctx: any): Promise<any> {
  const K = weights.length;
  let wSum = 0;
  for (const w of weights) wSum += w;
  if (!(wSum > 0)) {
    return Promise.reject(new Error('matSelect: branch weights sum to non-positive'));
  }
  const probs = weights.map((w) => w / wSum);
  // K=2 → Bernoulli (1 → branch 0, 0 → branch 1, matching the sel?0:1 gather).
  // K≥3 → Categorical (1-based; the gather subtracts selectorBase).
  let selectorIR: any;
  if (K === 2) {
    selectorIR = { kind: 'call', op: 'Bernoulli',
      kwargs: { p: { kind: 'lit', value: probs[0], numType: 'real' } } };
  } else {
    selectorIR = { kind: 'call', op: 'Categorical',
      kwargs: { p: { kind: 'call', op: 'vector',
        args: probs.map((pp) => ({ kind: 'lit', value: pp, numType: 'real' })) } } };
  }
  return ctx.sendWorker({
    type: 'sampleN', ir: selectorIR, count: N,
    seed: nameSeed(name + ':selector', ctx.rootKey),
  }).then((reply: any) => reply.samples);
}

// The weight-carrying fields a select's gather inherits from its selector and
// its branches.
//
// §07 sec:functions makes `ifelse(cond, a, b)` return "`a` if `cond` is true,
// `b` otherwise", so `c ~ Bernoulli(p); y ~ ifelse(c, a, b)` is §06's bind
// $(\nu \mathbin{\texttt{>>=}} \kappa)(B) = \int_X \kappa(x)(B)\, d\nu(x)$ over
// the selector measure. When the selector or a branch represents its law by
// REWEIGHTING proposal positions — `normalize(weighted(f, Q))`, whose atoms sit
// at Q's positions with $f/Z$ in `logWeights` — a `logWeights: null` gather
// integrates against Q instead: with `theta ~ normalize(weighted(x -> exp(x),
// Normal(0, 1)))` (exactly Normal(1, 1) by conjugacy) and `y ~ ifelse(c,
// Normal(mu = theta, sigma = 1), Normal(mu = theta + 10, sigma = 1))`, y's own
// ensemble measured E[y] = 4.99 against the oracle 6 at 2e5 atoms, with
// `logWeights` absent and n_eff reporting a confident 200000 where theta's own
// was 74164.
//
// **Every branch, not just the selected one.** The unselected branches are not
// dead weight to skip: a branch's `logWeights` is an IMPORTANCE correction on
// the atom's PARAMETER draws, and those same parameters were drawn once per
// atom and feed every branch. The target reweights the joint over all of them,
// so the atom's weight is their joint IS weight — the sum over the INDEPENDENT
// streams, which is what a gather of only the selected branch's weight would
// under-count. Summing is also scale-safe: a per-branch gather would rescale
// the branch masses against each other whenever the streams carry different
// normalising constants.
//
// The branch WEIGHTS are a separate channel and are not double counted here.
// `_synthSelectorSamples` realises the selector FROM them, and the IR bridge
// strips the `weighted` / `logweighted` wrapper before materialising a branch,
// so a component's selection probability never enters its `logWeights`.
//
// `propagateLogWeights` is the once-only fold, and it keeps the dedupe
// contract: the usual case — every branch parameterised by the SAME weighted
// measure — is one stream, passed forward BY REFERENCE rather than cloned,
// which is how the independence dedupe recognises it downstream.
// The log mass a weight ARRAY states, preferring a CERTIFIED event's closed form
// over the atoms' own `logSumExp`, or null when the events cannot say.
//
// A certified event carries the exact mass it contributes (a selector mixture's
// Σ pᵢ Zᵢ), and the atoms are only an importance estimate of the same number.
// Reading the atoms where a certificate exists makes two accountings of one
// event disagree — measured, the dependent product over a certified select then
// lands on 2.7467956542971845 instead of 2.75, because one factor contributes
// the certificate while its descendant contributes the estimate and the credit
// cannot match both.
//
// Returns null when nothing is certified (the caller keeps the atom sum, which
// is the only thing available) and when an UNCERTIFIED per-atom event is mixed
// in, since then the events cannot account for the array on their own.
function _massFromEvents(lw: any): number | null {
  if (!lw) return null;
  const lineage = require('./weight-lineage.ts');
  const events: any[] = lineage.lineageOf(lw).events as any[];
  if (!events.some((e: any) => e.mass != null)) return null;
  let acc = 0;
  for (const e of events) {
    if (e.baseline) continue;
    if (e.mass != null) { acc += e.mass; continue; }
    if (e.values) return null;
    acc += e.offset;
  }
  return acc;
}

function _selectParentOverlay(parents: any[], N: number) {
  const lw = empirical.propagateLogWeights(parents);
  const certified = _massFromEvents(lw);
  return {
    logWeights: lw,
    // `normalize` leaves its weights summing to one, so a mixture over a
    // normalized parent still reports mass 0 in log space. A CERTIFIED event
    // states its share exactly and supersedes the atoms' sum.
    logTotalmass: certified != null ? certified : (lw ? empirical.logSumExp(lw) : 0),
    // A weighted parent leaves far fewer effective atoms than N, so the gather
    // must not report a confident N.
    n_eff: lw ? empirical.effectiveSampleSize({ logWeights: lw }) : N,
  };
}

// Register a newly gathered or coordinate-folded array as one empirical
// baseline and one local atom event. Its old branch/coordinate events no
// longer live on this atom axis. Shared parameter events are joined separately.
//
// `certified` is the mixture's closed-form log mass when there is one. Carrying
// it ON THE EVENT is what lets a dependent product credit this factor its exact
// share instead of inferring one from the gap between the recorded mass and the
// atoms' own sum — see `_productLogTotalmass`.
function _registerAtomWeightEvent(
  lw: Float64Array, certified?: number | null,
): Float64Array {
  const lineage = require('./weight-lineage.ts');
  const N = lw.length;
  const c = N > 0 ? -Math.log(N) : 0;
  const delta = new Float64Array(N);
  for (let i = 0; i < N; i++) delta[i] = lw[i] - c;
  return lineage.register(lw, [lineage.newEvent(null, c, true),
    lineage.newEvent(delta, 0, false,
      certified == null ? undefined : certified)]);
}

// The mixture's exact log mass `log Σᵢ pᵢ Zᵢ`, or null when the branch
// probabilities are not closed form here.
//
// The probabilities come from the derivation's own per-branch weights —
// `logweightIRs` for an `ifelse` over a closed-form selector, `synthWeights`
// for a constant-weight mixture. A selector whose branch probabilities are NOT
// closed form (`classifyIfelse`'s per-atom indicator arm, e.g. `u > 0`) has
// none to read, and the atom-derived estimate stands.
function _selectClosedFormMass(d: any, masses: any[], ctx: any): number | null {
  if (masses.some((x: any) => x === null)) return null;
  // No per-branch weights to read, or not one per branch: nothing to certify.
  if (!Array.isArray(d.logweightIRs)
      || d.logweightIRs.length !== masses.length) return null;
  const irShared = require('./ir-shared.ts');
  const logps: number[] = [];
  for (const ir of d.logweightIRs) {
    // The classifier emits each of these as a `log(p)` call and
    // `resolveConstant` folds arithmetic but no transcendental, so peel the
    // `log` and take it here; `p` itself is what has to be constant. Any other
    // shape, and a `p` that does not resolve — `classifyIfelse`'s per-atom
    // indicator arm for a non-closed-form condition such as `u > 0` — declines,
    // and the atom-derived estimate stands.
    if (!ir || ir.kind !== 'call' || ir.op !== 'log'
        || !Array.isArray(ir.args) || ir.args.length !== 1) return null;
    const pv = irShared.resolveConstant(ir.args[0], ctx.bindings, new Set(),
      ctx.fixedValues);
    if (pv == null || !(pv > 0) || !Number.isFinite(pv)) return null;
    logps.push(Math.log(pv));
  }
  const terms = logps.map((lp: number, i: number) => lp + masses[i]);
  let mx = -Infinity;
  for (const t of terms) if (t > mx) mx = t;
  if (!Number.isFinite(mx)) return null;
  let acc = 0;
  for (const t of terms) acc += Math.exp(t - mx);
  return mx + Math.log(acc);
}

// The per-atom gather of matSelect, one function per index rule so each loop
// compiles on its own with no rule test in the body. A selector value outside
// the branch range goes to the nearest branch.
function _gatherBoolSelector(sel: any, out: Float64Array, branches: any[], lifted: any[],
                             perBranch: Float64Array | null, N: number): void {
  for (let i = 0; i < N; i++) {
    const k = sel[i] ? 0 : 1;
    out[i] = branches[k][i];
    if (perBranch) perBranch[i] = lifted[k].logWeights[i];
  }
}

// A two-value Categorical: its base picks branch 0, anything above picks branch 1.
function _gatherTwoWayCategorical(sel: any, out: Float64Array, branches: any[], lifted: any[],
                                  perBranch: Float64Array | null, N: number, base: number): void {
  for (let i = 0; i < N; i++) {
    const k = (sel[i] | 0) > base ? 1 : 0;
    out[i] = branches[k][i];
    if (perBranch) perBranch[i] = lifted[k].logWeights[i];
  }
}

function _gatherCategorical(sel: any, out: Float64Array, branches: any[], lifted: any[],
                            perBranch: Float64Array | null, N: number, K: number, base: number): void {
  for (let i = 0; i < N; i++) {
    let k = (sel[i] | 0) - base;
    if (k < 0) k = 0; else if (k >= K) k = K - 1;
    out[i] = branches[k][i];
    if (perBranch) perBranch[i] = lifted[k].logWeights[i];
  }
}

function matSelect(name: string, d: DerivationSelect, ctx: any) {
  // Discrete-selector mixture generation (engine-concepts §12): the SAMPLING
  // half of the ONE select sampler (density is walkSelect). Eval-all-branches-
  // then-gather — draw every branch's full N-atom batch AND the per-atom
  // selector, then pick per atom:
  //
  //   out[i] = branch_{idx(selector[i])}.samples[i]
  //
  // Drawing all branches for every atom (even unpicked ones) keeps the
  // per-atom RNG threading consistent (the same property matIid / the worker
  // sampleN rely on); the gather itself is deterministic. `marginalize` is a
  // DENSITY-only concept — for sampling the selector is always realised.
  //
  // The selector has TWO sources, unified here (engine-concepts §12, "matSelect
  // generalises matSuperpose; one node, thin policies"):
  //   - **named** (`d.selectorRef`): a materialisable {0,1}/category condition
  //     binding (ifelse / xs[i~Categorical]); read its realised per-atom value.
  //   - **synthesized** (`d.synthWeights`): CONSTANT branch weights (a
  //     superpose / constant mixture with no external selector) → realise the
  //     selector from the weights (`_synthSelectorSamples`). This folds in the
  //     former IR-direct `materialiseSelectIR` so there is ONE select sampler,
  //     not a parallel reimplementation (Smell A).
  // The gather is IDENTICAL for both sources; only the selector origin differs.
  const branchEntries = d.branches || [];
  if (branchEntries.length === 0) {
    return Promise.reject(new Error('matSelect: select has no branches'));
  }
  const hasSynth = Array.isArray(d.synthWeights)
    && d.synthWeights.length === branchEntries.length;
  if (!d.selectorRef && !hasSynth) {
    return Promise.reject(new Error(
      'matSelect: sampling a select/ifelse needs a materialisable selector '
      + '(a named Bernoulli/Categorical condition) or constant branch weights. '
      + 'Its density is tractable, but this binding cannot be sampled in the '
      + 'current scope (inline / non-closed-form selector, no constant weights).'));
  }
  const branchP = branchEntries.map((b: any, bi: any) => {
    if (b && b.ref != null) return ctx.getMeasure(b.ref);
    // A COMPOSITE inline branch — anything but a sampleable leaf, so a
    // `logweighted` wrapper carrying the branch's own mass — goes through the
    // measure path, which knows how to apply it. The worker below samples leaf
    // kernels only and reported `'logweighted' is not a known distribution`.
    // Keeping such a branch whole is what lets its MASS reach the gather: the
    // bridge used to peel the weight off into `synthWeights`, which an external
    // selector then ignored, and the branch arrived massless.
    const irShared2 = require('./ir-shared.ts');
    if (b && b.ir && b.ir.kind === 'call'
        && !(irShared2.SAMPLEABLE_DISTRIBUTIONS
             && irShared2.SAMPLEABLE_DISTRIBUTIONS.has(b.ir.op))) {
      return materialiseMeasureIR(b.ir, ctx);
    }
    // An INLINE leaf branch draws through the worker, which replies about the
    // draw alone: a parameter measure carrying importance weights reaches it
    // only as per-atom POSITIONS through `collectRefArrays`. So collect the
    // parameter MEASURES the branch resolved and fold their weights in, exactly
    // as `matSample` does for a binding-graph leaf draw.
    const parents: any[] = [];
    return collectRefArrays(b.ir, ctx, parents)
      .then((refArrays: any) => ctx.sendWorker({
        type: 'sampleN', ir: b.ir, count: ctx.sampleCount,
        refArrays: refArrays, seed: nameSeed(name + ':b' + bi, ctx.rootKey),
      }))
      .then((reply: any) => {
        const lw = empirical.propagateLogWeights(
          [{ logWeights: reply.logWeights || null }].concat(parents));
        let nEff = reply.samples.length;
        for (const p of parents) {
          if (typeof p.n_eff === 'number') nEff = Math.min(nEff, p.n_eff);
        }
        return scalarMeasureN(reply.samples, {
          logWeights: lw, logTotalmass: 0, n_eff: nEff });
      });
  });
  // Selector samples: realise the named condition, or synthesize from the
  // constant weights (engine-concepts §12). The named selector's MEASURE is
  // kept, not just its samples: a selector parameterised by a weighted measure
  // (`c ~ Bernoulli(p = invlogit(theta))`) carries theta's weights, and the
  // mixture integrates against the selector's measure like any other bind.
  const selP: Promise<any> = d.selectorRef
    ? ctx.getMeasure(d.selectorRef)
    : _synthSelectorSamples(name, d.synthWeights as number[], ctx.sampleCount, ctx)
      .then((samples: any) => ({ samples, logWeights: null }));
  return Promise.all(([selP] as any[]).concat(branchP)).then((results: any[]) => {
    const selM = results[0];
    const sel = empirical.materialiseUniform(selM).samples;
    const branchMs = results.slice(1);
    const lifted = branchMs.map((m: any) => empirical.materialiseUniform(m));
    const branches = lifted.map((m: any) => m.samples);
    const K = branches.length;
    const N = ctx.sampleCount;
    const out = new Float64Array(N);
    // The gather only has to touch the weights when the branches' MASSES
    // differ. That is the narrow case the old accounting got wrong, and tying
    // the switch to the masses rather than to the weight ARRAYS matters: two
    // branches can be mass 1 apiece and still carry different streams (one a
    // reweighted representation, one directly sampled), and there the old path
    // is exact — every branch contributes the same constant, so the mixture's
    // mass stays exactly 1 — while a per-atom gather would turn it into an
    // importance estimate. Equal masses keep the exact path.
    const masses = branchMs.map((m: any) => massOf(m));
    const uneven = masses.some((x: any) => x === null)
      ? false
      : masses.some((x: any) => Math.abs(x - masses[0]) > 1e-12);
    const perBranch = uneven ? new Float64Array(N) : null;
    // No selectorBase ⇒ a boolean selector (Bernoulli / ifelse condition /
    // the synthesised K=2 selector): truthy → branch 0. A Categorical selector
    // carries its base (1 for Categorical, 0 for Categorical0), also at K=2.
    // This mirrors walkSelect's index, so sampling and density pick one branch.
    const boolSelector = K === 2 && d.selectorBase == null;
    const base = (d.selectorBase != null) ? d.selectorBase : 1;
    if (boolSelector) _gatherBoolSelector(sel, out, branches, lifted, perBranch, N);
    else if (K === 2) _gatherTwoWayCategorical(sel, out, branches, lifted, perBranch, N, base);
    else _gatherCategorical(sel, out, branches, lifted, perBranch, N, K, base);
    if (!perBranch) {
      // Equal branch masses: the parents' own array passes through, keeping the
      // reference identity the downstream event dedupe and the independence
      // tests rely on, and keeping a probability mixture's mass exactly 1.
      return scalarMeasureN(out, _selectParentOverlay([selM].concat(branchMs), N));
    }
    // Branches with DIFFERENT masses: atom i came from ONE branch, so its
    // weight is THAT branch's, gathered by the same index as the sample.
    // Reading the branches as parents of one PRODUCT instead multiplied every
    // branch's weight into every atom: for
    // `ifelse(c, weighted(2, N(0,1)), weighted(3, N(5,1)))` under a
    // Bernoulli(0.25) selector that made every atom's weight the constant
    // log 6, so `totalmass` read 6 against the exact 0.25·2 + 0.75·3 = 2.75,
    // and a constant weight cannot re-weight anything, so the weighted mean
    // collapsed to the UNWEIGHTED gather mean — 3.74338 against 4.09091.
    const selLW = selM && selM.logWeights;
    if (selLW) for (let i = 0; i < N; i++) perBranch[i] += selLW[i] + Math.log(N);
    // §06 makes the selector mixture the marginal over the selector, so its mass
    // is Σᵢ pᵢ Zᵢ — a CLOSED FORM whenever the branch probabilities resolve to
    // constants, which they do for an `ifelse` over a Bernoulli and for a
    // constant-weight mixture. Record that, not the atoms' `logSumExp`: the
    // gather realises the selector, so the atom sum is only an importance
    // estimate of the same number (2.7467956542971845 against 2.75 at
    // N = 32768). The per-atom weights are untouched either way.
    const certified = _selectClosedFormMass(d, masses, ctx);
    const gathered = _registerAtomWeightEvent(perBranch, certified);
    return scalarMeasureN(out, {
      logWeights: gathered,
      logTotalmass: certified != null ? certified : empirical.logSumExp(gathered),
      n_eff: empirical.effectiveSampleSize({ logWeights: gathered }),
    });
  });
}

// =====================================================================
// Top-level dispatch
// =====================================================================

function matLikelihoodAtPoint(name: string, d: any, ctx: any) {
  // A stochastic point supplies one record per atom. Use the usual evaluation
  // path so the score inherits the point's weights and dependencies.
  const refs = orchestrator.collectSelfRefs(d.pointIR);
  if ([...refs].some(ref => ctx.bindings.get(ref)?.phase === 'stochastic')) {
    const ir = require('./clm.ts').nestedLikelihoodScore(d, ctx);
    if (ir) return matEvaluate(name, { kind: 'evaluate', ir }, ctx);
  }
  return d.kind === 'likelihood_density'
    ? density.matLikelihoodDensity(d, ctx) : density.matJointLikelihoodDensity(d, ctx);
}

// A product restricted to a box is the product of the scalar
// restrictions. Sample those directly instead of filtering whole rows.
function matProductCut(name: string, d: any, ctx: any) {
  const { productBoxLogMass, fixedLogFactor } = require('./normalize-mass.ts');
  const ir = orchestrator.expandMeasure(name, ctx);
  if (ir?.op !== 'truncate') return null;
  let [base, cut] = ir.args;
  while (fixedLogFactor(base, ctx.fixedValues, true) != null) base = base.args[1];
  const orderedBox = cut.op === 'cartpow' && base.op === 'truncate' && base.args[1]?.op === 'ordered'
    && base.args[0]?.op === 'iid';
  if (cut.op === 'ordered' || orderedBox) {
    const n = orderedBox ? require('./normalize-mass.ts').iidCount(base.args[0]) : d.setDescr.n;
    const draw = { lo: 0, inclusion: [] as Float64Array[], rates: undefined as number[] | undefined,
      locations: undefined as number[] | undefined, continuous: undefined as any,
      map: undefined as ((k: number) => number) | undefined };
    const logTotalmass = productBoxLogMass(ir, ctx, draw);
    if (!Number.isFinite(logTotalmass)) return null;
    if (!draw.rates && !draw.inclusion.length && !draw.continuous) {
      return ctx.getMeasure(d.from).then((m: any) =>
        ({ ...sortedIid(m, n, ctx.sampleCount), logTotalmass }));
    }
    const random = makeMainThreadPrng(nameSeed(name, ctx.rootKey));
    // Draw the continuous part independently. Conditional inclusion of a
    // fixed atom replaces one continuous coordinate before sorting.
    const source = draw.continuous ? materialiseMeasureIR({ kind: 'call', op: 'iid',
      args: [draw.continuous, { kind: 'lit', value: n }] }, { ...ctx, rootKey: nameSeed(name, ctx.rootKey) })
      : Promise.resolve(null);
    return source.then(m => {
      const data = m ? Float64Array.from(m.value.data) : new Float64Array(ctx.sampleCount * n);
      for (let i = 0; i < ctx.sampleCount; i++) {
        if (draw.rates) {
          let t = 0;
          for (let j = 0; j < n; j++) {
            t -= Math.log1p(-random()) / draw.rates[j];
            data[i * n + j] = t;
          }
        } else {
          // Read prefix sums backwards. Conditional on j remaining
          // positions, select the last atom with its inclusion probability.
          let j = n;
          for (let k = draw.inclusion.length - 1; k >= 0 && j > 0; k--) {
            if (random() < draw.inclusion[k][j]) {
              const x = draw.lo + k;
              data[i * n + --j] = draw.locations?.[k] ?? draw.map?.(x) ?? x;
            }
          }
          if (draw.locations || draw.map || draw.continuous) data.subarray(i*n, (i+1)*n).sort();
        }
      }
      return { ...empirical.arrayMeasure(data, [n], m?.logWeights ?? null), logTotalmass, n_eff: m?.n_eff ?? ctx.sampleCount };
    });
  }
  // Distinct interval cuts turn a vector iid into independent, generally
  // different laws. Draw each coordinate as for a broadcast and retain
  // the array shape, even when a whole row would almost never be accepted.
  const iidBox = base.op === 'iid' && cut.op === 'cartprod' && cut.args?.length > 0
    && base.args[1]?.value === cut.args.length;
  const array = base.op === 'broadcast' || iidBox;
  if (array) {
    const factors = iidBox ? cut.args.map(() => base.args[0])
      : require('./normalize-mass.ts').broadcastFactors(base, ctx);
    if (!factors) return null;
    base = { kind: 'call', op: 'joint', args: factors };
  }
  if (base.op !== 'joint' && base.op !== 'iid' || base.fields?.length) return null;
  if (cut.op !== 'cartpow' && (cut.op !== 'cartprod' || base.op !== 'joint')) return null;
  const logTotalmass = productBoxLogMass(ir, ctx);
  if (!Number.isFinite(logTotalmass)) return null;
  const restrict = (law: any, i: number) => require('./normalize-mass.ts').intersectCuts({ kind: 'call', op: 'truncate',
    args: [law, cut.args[cut.op === 'cartpow' ? 0 : i]] }, ctx);
  const args = base.op === 'iid' ? [restrict(base.args[0], 0), base.args[1]] : base.args.map(restrict);
  return materialiseMeasureIR({ ...base, args }, { ...ctx, rootKey: nameSeed(name, ctx.rootKey) })
    .then(m => {
      if (!array) return { ...m, logTotalmass };
      const data = shared.measureToParamValue(m, name, 'truncate').data;
      return { ...empirical.arrayMeasure(data, [args.length], m.logWeights), logTotalmass, n_eff: m.n_eff };
    });
}

const KIND_HANDLERS = {
  tilt: (name: any, d: any, ctx: any) => matTilt(orchestrator.expandMeasure(name, ctx), ctx, name),
  // basic
  alias:        (name: any, d: any, ctx: any) => matAlias(name, d, ctx),
  sample:       (name: any, d: any, ctx: any) => matSample(name, d, ctx),
  lebesguebox:  (name: any, d: any, ctx: any) => matLebesgueBox(name, d, ctx),
  lebesgue: (name: string) => Promise.reject(new Error(
    `Lebesgue measure '${name}' has no prior sampler for this support; use posterior MCMC or a normalized finite measure`)),
  lebesguevecset: (name: any, d: any) => Promise.reject(new Error(
    "Lebesgue(support = " + (d.set === 'cartpow' ? 'cartpow(…, ' + d.n + ')' : d.set + '(' + d.n + ')')
    + ") in '" + name + "' has no draws: this engine scores its density but does not sample it")),
  evaluate:     (name: any, d: any, ctx: any) => matEvaluate(name, d, ctx),
  array:        (name: any, d: any) =>      matArray(d),
  // algebra
  weighted:     (name: any, d: any, ctx: any) => matWeighted(d, ctx),
  normalize:    (name: any, d: any, ctx: any) => matNormalize(d, ctx, name),
  iid:          (name: any, d: any, ctx: any) => matIid(name, d, ctx),
  markovchain:  (name: any, d: any, ctx: any) =>
    require('./markovchain.ts').matMarkovchain(name, d, ctx),
  kscan:        (name: any, d: any, ctx: any) =>
    require('./markovchain.ts').matMarkovchain(name, d, ctx),
  randsample:   (name: any, d: any, ctx: any) => matRandSample(name, d, ctx),
  tuple:        (name: any, d: any, ctx: any) => matTuple(d, ctx, name),
  record:       (name: any, d: any, ctx: any) => matRecord(d, ctx, name),
  superpose:    (name: any, d: any, ctx: any) => matSuperpose(name, d, ctx),
  select:       (name: any, d: any, ctx: any) => matSelect(name, d, ctx),
  // broadcast (mat-broadcast.ts)
  kernelbroadcast: (name: any, d: any, ctx: any) => broadcast.matKernelBroadcast(name, d, ctx),
  // density-related (mat-density.ts)
  bayesupdate:  (name: any, d: any, ctx: any) => density.matBayesupdate(d, ctx),
  logdensityof: (name: any, d: any, ctx: any) => density.matLogdensityof(d, ctx),
  likelihood_density: matLikelihoodAtPoint,
  joint_likelihood_density: matLikelihoodAtPoint,
  posterior_density: (name: any, d: any, ctx: any) => density.matPosteriorDensity(d, ctx),
  posterior_density_tree: (name: any, d: any, ctx: any) => density.matPosteriorDensityTree(d, ctx),
  broadcast_logdensity: (name: any, d: any, ctx: any) => density.matBroadcastLogdensity(d, ctx),
  totalmass:    (name: any, d: any, ctx: any) => density.matTotalmass(d, ctx),
  // jointchain/kchain: SOLE path is clmRerouteStage → lowerMeasure → matClm
  // (matJointchain retired). No KIND_HANDLERS entry — the reroute stage
  // intercepts the kind before kindDispatch; reaching here would be a bug.
  // transformations (mat-transformations.ts)
  truncate:     (name: any, d: any, ctx: any) => {
    if (ctx.derivations[d.from]?.kind === 'truncate') {
      const ir = orchestrator.expandMeasure(name, ctx);
      const merged = ir && require('./normalize-mass.ts').intersectCuts(ir, ctx);
      if (merged !== ir) return materialiseMeasureIR(merged, { ...ctx, rootKey: nameSeed(name, ctx.rootKey) });
    }
    if (d.setDescr?.set === 'ordered') {
      const tilt = require('./tilt.ts');
      const ordered = tilt.orderedTruncation(orchestrator.expandMeasure(name, ctx));
      if (ordered) return matTilt(ordered, ctx, name).then(m =>
        ({ ...m, logTotalmass: -tilt.logFactorial(ordered.tiltLaw.n) }));
    }
    if (['cartpow', 'cartprod', 'ordered'].includes(d.supportIR?.op)) {
      const product = matProductCut(name, d, ctx);
      if (product) return product;
    }
    if (ctx.derivations[d.from]?.kind === 'sample' && shared.setBoundsForMat(d.setDescr)) {
      const ir = orchestrator.expandMeasure(name, ctx);
      const counts = require('./discrete-product.ts');
      const atoms = ir && counts.discreteInterval(ir, ctx.fixedValues);
      if (atoms && atoms.hi >= atoms.lo) {
        const values: number[] = [], weights: number[] = [];
        const logMass = counts.discreteProductLogZ([atoms], true,
          (k: number, lp: number) => { values.push(k); weights.push(lp); });
        if (Number.isFinite(logMass)) return Promise.resolve(drawCounts(name, values, weights, logMass, ctx));
      }
    }
    // Restrict each independent component before selecting among them.
    // A removed atom then has no chance of entering a draw.
    if (ctx.derivations[d.from]?.kind === 'superpose' && shared.setBoundsForMat(d.setDescr)) {
      const ir = require('./normalize-mass.ts').massForm(orchestrator.expandMeasure(name, ctx), ctx.fixedValues);
      if (ir?.op === 'superpose' && !orchestrator.collectSelfRefs(ir).size) {
        return materialiseMeasureIR(ir, { ...ctx, rootKey: nameSeed(name, ctx.rootKey) });
      }
    }
    // Restrict the proposal before weighting. Filtering a weighted
    // ensemble can discard an entire tail even when it carries most mass.
    if (ctx.derivations[d.from]?.kind === 'weighted' && shared.setBoundsForMat(d.setDescr)) {
      const weights = [];
      let from = d.from;
      while (ctx.derivations[from]?.kind === 'weighted') {
        weights.push(ctx.derivations[from]);
        from = ctx.derivations[from].from;
      }
      if (ctx.derivations[from]?.kind === 'sample') {
        let result = transforms.matTruncate({ ...d, from }, ctx);
        for (const weight of weights.reverse()) {
          const base = result;
          result = matWeighted(weight, { ...ctx,
            getMeasure: (n: string) => n === weight.from ? base : ctx.getMeasure(n) });
        }
        return result;
      }
    }
    return transforms.matTruncate(d, ctx);
  },
  pushfwd:      (name: any, d: any, ctx: any) => transforms.matPushfwd(name, d, ctx),
  relabel:      (name: any, d: any, ctx: any) => ctx.getMeasure(d.from)
    .then((m: any) => transforms.relabelMeasure(m, d.names)),
  // multivariate distributions (mat-multivariate.ts)
  mvnormal:     (name: any, d: any, ctx: any) => multivariate.matMvNormal(name, d, ctx),
  regression:   (name: any, d: any, ctx: any) => require('./mat-regression.ts').materialise(name, d, ctx),
  dirichlet:    (name: any, d: any, ctx: any) => multivariate.matDirichlet(name, d, ctx),
  multinomial:  (name: any, d: any, ctx: any) => multivariate.matMultinomial(name, d, ctx),
  wishart:           (name: any, d: any, ctx: any) => multivariate.matWishart(name, d, ctx),
  inversewishart:    (name: any, d: any, ctx: any) => multivariate.matInverseWishart(name, d, ctx),
  lkjcholesky:       (name: any, d: any, ctx: any) => multivariate.matLKJCholesky(name, d, ctx),
  lkj:               (name: any, d: any, ctx: any) => multivariate.matLKJ(name, d, ctx),
  binnedpoissonprocess: (name: any, d: any, ctx: any) => multivariate.matBinnedPoissonProcess(name, d, ctx),
  // PoissonProcess — ragged per-atom point sets (mat-poisson.ts, §2.3)
  poissonprocess:       (name: any, d: any, ctx: any) => matPoisson.matPoissonProcess(name, d, ctx),
};

/**
 * Entry point. ctx = {
 *   derivations:  Object,     // name → derivation
 *   bindings:     Map,        // name → binding (lifted)
 *   fixedValues:  Map,        // name → pre-evaluated value
 *   getMeasure:   (name) => Promise<Measure>,    // recursive callback
 *   sendWorker:   (msg)  => Promise<reply>,      // worker handle
 *   sampleCount:  number,                        // global N
 *   rootSeed:     number,                        // user-facing seed (legacy field)
 *   rootKey:      PhiloxKey,                     // [k0,k1] base for nameSeed/foldIn
 * }
 *
 * Returns Promise<Measure>. The caller (typically a viewer cache) is
 * responsible for memoising — this function performs no caching of
 * its own, so the recursion through ctx.getMeasure must short-circuit
 * already-computed measures.
 */
// ---------------------------------------------------------------------
// Materialiser pipeline (P3b; engine-concepts §18.2 / §20.10)
// ---------------------------------------------------------------------
//
// `materialiseMeasure(name, ctx)` runs through a pipeline of stages.
// Each stage has signature `(name, ctx, next) => Promise<Measure>`
// where `next(name, ctx)` invokes the rest of the pipeline. Stages
// compose via direct function nesting (middleware / MLIR-pass
// pattern). Default pipeline is `[kindDispatchStage]`; orthogonal
// concerns (tracing, MCMC handlers, gradient capture, etc.) get
// added as additional stages without touching per-kind code.
//
// Today's `KIND_HANDLERS` dispatch lives in `kindDispatchStage` —
// the final stage. Earlier stages can wrap, short-circuit, or
// instrument the dispatch. The pipeline is intentionally append-
// extensible via `registerMaterialiserStage(stage)`; the default
// pipeline ships with only the kindDispatch stage so backward
// compat is exact.
//
// Engine-concepts §18.2 / §20.10: this is the "not-
// Messenger" version of the effect-handler pattern — a static
// pipeline over IR-walking requests, not a runtime handler stack
// over message dicts.

interface MaterialiserStage {
  (name: string, ctx: any, next: (name: string, ctx: any) => Promise<EmpiricalMeasure>):
    Promise<EmpiricalMeasure>;
  // Optional label for debug / instrumentation.
  label?: string;
}

// Default pipeline. New stages get prepended via
// `registerMaterialiserStage(stage)` so they wrap the existing
// dispatch (caller-side first, dispatch-side last). The terminal
// stage (kindDispatchStage) runs the actual KIND_HANDLERS lookup.
const _MATERIALISER_PIPELINE: MaterialiserStage[] = [];

function registerMaterialiserStage(stage: MaterialiserStage): void {
  if (typeof stage !== 'function') {
    throw new Error('registerMaterialiserStage: stage must be a function');
  }
  _MATERIALISER_PIPELINE.push(stage);
}

// Reset to default state — clears stages then reinstalls the
// default pre-dispatch guards (callable-layer rejection + fixed-
// phase short-circuit). Used in tests that register transient
// stages and want to restore working production state.
function _resetMaterialiserPipeline(): void {
  _MATERIALISER_PIPELINE.length = 0;
  // Defaults are installed once at module load by
  // _installDefaultMaterialiserStages; re-install them here so
  // post-reset state is operational, not bare.
  if (typeof _installDefaultMaterialiserStages === 'function') {
    _installDefaultMaterialiserStages();
  }
}

// Clear ALL stages, including the default pre-dispatch guards.
// Tests that want a truly empty pipeline (and will manually drive
// `_runPipeline` with their own terminal stage) use this. Production
// code should never call this.
function _clearMaterialiserPipeline(): void {
  _MATERIALISER_PIPELINE.length = 0;
}

// The `external(...)` input, in source spelling, that leaves `name` without a
// derivation: the binding itself or one it reads. Linking writes a module
// member `m.c` as `m$c`.
function _unsuppliedExternal(name: string, ctx: any): string | null {
  const seen = new Set<string>();
  const pending = [name];
  while (pending.length) {
    const current = pending.pop()!;
    if (seen.has(current)) continue;
    seen.add(current);
    const binding = ctx.bindings?.get(current);
    if (!binding) continue;
    if (binding.ir?.op === 'external' && !ctx.derivations[current]) return current.split('$').join('.');
    pending.push(...(binding.deps || []), ...(binding.callDeps || []));
  }
  return null;
}

// The failure of a fixed-phase binding that `name` reads, transitively. A
// classifier that needs that value (an `iid` size, a kernel argument)
// declines, so `name` has no derivation for that reason.
function _failedFixedDependency(name: string, ctx: any): string | null {
  const failure = ctx.fixedValues?.failure;
  if (!failure) return null;
  const seen = new Set<string>();
  const pending = [name];
  while (pending.length) {
    const current = pending.pop()!;
    if (seen.has(current)) continue;
    seen.add(current);
    const binding = ctx.bindings?.get(current);
    if (!binding) continue;
    if (current !== name && binding.phase === 'fixed') {
      const f = failure.call(ctx.fixedValues, current);
      if (f) return f;
    }
    pending.push(...(binding.deps || []), ...(binding.callDeps || []));
  }
  return null;
}

// The terminal stage: existing KIND_HANDLERS dispatch. Receives
// `next` for symmetry but never calls it — it IS the final step.
const kindDispatchStage: MaterialiserStage = function (name, ctx, _next) {
  const d = ctx.derivations[name];
  if (!d && ctx.bindings?.get(name)?.type === 'data') {
    return Promise.reject(new Error(`load_data '${name}' cannot be accessed: supply an explicit valueset instead of anything and prefetch the source in the module bundle`));
  }
  if (!d) {
    const external = _unsuppliedExternal(name, ctx);
    if (external) {
      return Promise.reject(new Error(`'${external}': an external input supplied by the host is not supported by this engine`));
    }
    const failed = _failedFixedDependency(name, ctx);
    if (failed) return Promise.reject(fixedFailureError(failed));
    const limitation = require('./derivations.ts').likelihoodScoreLimitation(
      ctx.bindings?.get(name)?.ir, ctx.bindings, ctx.derivations);
    if (limitation) return Promise.reject(limitation);
    return Promise.reject(new Error("no derivation for '" + name + "'"));
  }
  try {
    orchestrator.assertProjectionMassCertified(name, d);
  } catch (e) {
    return Promise.reject(e);
  }
  const handler = (KIND_HANDLERS as any)[d.kind];
  if (!handler) {
    return Promise.reject(new Error('unknown derivation kind: ' + d.kind));
  }
  return handler(name, d, ctx);
};
kindDispatchStage.label = 'kindDispatch';

// Pre-dispatch stages live in _MATERIALISER_PIPELINE; the terminal
// is kindDispatchStage. Compose them right-to-left so the pipeline
// reads outer-to-inner: stage[0] wraps stage[1] wraps … wraps
// kindDispatch.
function _runPipeline(name: string, ctx: any): Promise<EmpiricalMeasure> {
  let chain: (n: string, c: any) => Promise<EmpiricalMeasure> =
    (n, c) => kindDispatchStage(n, c, () => {
      throw new Error('materialiser: terminal stage cannot call next');
    });
  // Build the chain inside-out: start from kindDispatch (terminal),
  // wrap each registered stage AROUND it.
  for (let i = _MATERIALISER_PIPELINE.length - 1; i >= 0; i--) {
    const stage = _MATERIALISER_PIPELINE[i];
    const inner = chain;
    chain = (n, c) => stage(n, c, inner);
  }
  return chain(name, ctx);
}

// Callable-layer rejection stage (engine-concepts §19).
// Bindings in the function or kernel layer (functionof / kernelof /
// fn / bijection / fchain — and, when its inferredType is
// kernelType, a kernel-first jointchain/kchain) are not
// materialisable as a closed measure. They're consulted by name at
// density / sample dispatch. The gate consolidates what used to be
// per-handler defensive throws into one diagnostic at the pipeline
// front.
const callableGuardStage: MaterialiserStage = function (name, ctx, next) {
  const binding = ctx.bindings && ctx.bindings.get(name);
  const isCallableByTag = binding && isFunctionLikeBinding(binding);
  const isCallableByType = binding && isCallableLayerBinding(binding);
  if (isCallableByTag || isCallableByType) {
    return Promise.reject(new Error(
      "callable-layer binding '" + name + "'"
      + (binding && binding.type ? " (type '" + binding.type + "')" : '')
      + " is not materialisable as a closed measure (engine-concepts §19); "
      + "it is consulted by name at density / sample dispatch."));
  }
  return next(name, ctx);
};
callableGuardStage.label = 'callableGuard';

// Fixed-phase short-circuit stage. The orchestrator's pre-eval may
// have computed a value (a scalar from a deterministic expression,
// an array from rand, a record from a literal). Synthesise the
// measure record directly; the worker never has to see fixed-phase
// values. Opaque fixed values (rngstate) fall through to the next
// stage — if the binding has no derivation either, the kindDispatch
// stage rejects cleanly. A fixed value whose evaluation threw rejects with
// that cause, instead of a later stage's "no derivation".
const fixedPhaseStage: MaterialiserStage = function (name, ctx, next) {
  let nan = false;
  if (ctx.fixedValues && ctx.fixedValues.has(name)) {
    const value = ctx.fixedValues.get(name);
    const fxm = fixedValueToMeasure(value, ctx.sampleCount);
    if (fxm) return Promise.resolve(fxm);
    nan = _isNaNScalar(value);
  }
  // A plain Map (test contexts) carries no failure record.
  const failure = ctx.fixedValues?.failure?.(name);
  if (failure) return Promise.reject(fixedFailureError(failure));
  // A NaN fixed value defers to a derivation that may compute the binding
  // properly. When none exists, name the NaN rather than a missing derivation.
  if (!nan) return next(name, ctx);
  return next(name, ctx).catch((e: any) => {
    if (!/no derivation/.test(String(e && e.message))) throw e;
    throw new Error(`fixed binding '${name}' evaluated to NaN, and no derivation computes it`);
  });
};

function _isNaNScalar(v: any): boolean {
  if (typeof v === 'number') return Number.isNaN(v);
  return valueLib.isValue(v) && v.shape.length === 0 && Number.isNaN(v.data[0]);
}
fixedPhaseStage.label = 'fixedPhaseShortCircuit';

// A rejection names the innermost user binding that failed, so a reader of a
// dependent still learns where the failure is. A synthetic binding (a lift
// anon) is not the user's, so the binding that reads it is named instead. The
// message is rewritten in place to keep the error's class and its tags.
function _nameFailure(err: any, name: string, ctx: any): any {
  const binding = ctx.bindings?.get(name);
  if (!binding || binding.synthetic) return err;
  const e: any = err instanceof Error ? err : new Error(String(err));
  if (e.flatpplBinding != null || e.flatpplFixedFailure) return e;
  e.flatpplBinding = name;
  const shown = name.split('$').join('.');
  if (!e.message.includes(`'${shown}'`)) e.message = `Binding '${shown}' failed to evaluate: ${e.message}`;
  return e;
}

const bindingNameStage: MaterialiserStage = function (name, ctx, next) {
  let result: Promise<EmpiricalMeasure>;
  try {
    result = next(name, ctx);
  } catch (err) {
    return Promise.reject(_nameFailure(err, name, ctx));
  }
  return result.catch((err: any) => { throw _nameFailure(err, name, ctx); });
};
bindingNameStage.label = 'bindingName';

// CLM reroute stage (measure-lowering unification Phase 4 — live reroute).
// A binding whose derivation kind is one CLM canonicalises (`jointchain` — the
// whole kchain/jointchain family, incl. nested + applied chains) is lowered to
// its canonical clm node and materialised by `matClm`, so SAMPLE and DENSITY
// consume ONE lowering (the structural sample≡density guarantee). This is now
// the SOLE path for these kinds — `matJointchain` + `bindLeaf` are retired and
// the flag is gone (the reroute was full-suite green, zero-fallback verified).
const CLM_REROUTED_KINDS = new Set<string>(['jointchain']);
const clmRerouteStage: MaterialiserStage = function (name, ctx, next) {
  const clm = require('./clm.ts');
  const d = ctx.derivations && ctx.derivations[name];
  if (!d || !CLM_REROUTED_KINDS.has(d.kind)) return next(name, ctx);
  // CLM is the SOLE jointchain/kchain materialisation path (matJointchain
  // retired). lowerMeasure → matClm; a lowering failure or null is surfaced
  // as a clear error — there is no legacy fallback handler to defer to.
  let node: any;
  try {
    node = clm.lowerMeasure(name, ctx, { derivation: d });
  } catch (e) {
    return Promise.reject(e);
  }
  if (!node) {
    return Promise.reject(new Error(
      "cannot lower " + d.kind + " '" + name + "' to a canonical measure "
      + '(e.g. a marginal applied-chain with an inline base — unimplemented)'));
  }
  return matClm(node, ctx);
};
clmRerouteStage.label = 'clmReroute';

// Default pipeline ships with the pre-dispatch stages above, in
// callable-guard → fixed-phase → clm-reroute → kindDispatch order. The
// clm-reroute stage is unconditional — CLM is the sole jointchain/kchain
// path (the FLATPPL_CLM toggle and the matJointchain fallback are retired).
// Tests that need a clean slate call `_resetMaterialiserPipeline()` first, then
// re-register if they want the defaults back via
// `_installDefaultMaterialiserStages()`.
// The evaluator would give some statically invalid calls a value: its
// elementwise primitives evaluate `sqrt(v)`, although spec §07 makes a
// non-scalar operand of a scalar-only function a static error, and its
// real-only kernels evaluate `det(M)` of a complex M from the real part.
// Refuse a binding that carries such an error (`refusesEvaluation`), or
// depends on one.
// Every transitive dependency counts, not only those whose type failed: a
// record holding `sqrt(v)` types fine, and its field still reads the value.
// Memoised per binding graph, since the stage runs on every materialise call.
const _refusalMemo = new WeakMap<any, Map<string, any>>();
function _staticRefusal(name: string, bindings: any, visiting: Set<string>): any {
  let memo = _refusalMemo.get(bindings);
  if (!memo) { memo = new Map(); _refusalMemo.set(bindings, memo); }
  if (memo.has(name)) return memo.get(name);
  if (visiting.has(name)) return null;
  visiting.add(name);
  const binding = bindings.get(name);
  let found = (binding?.diagnostics || []).find((d: any) => d.severity === 'error' && d.refusesEvaluation) || null;
  for (const dep of (found ? [] : binding?.deps || [])) {
    found = _staticRefusal(dep, bindings, visiting);
    if (found) break;
  }
  visiting.delete(name);
  memo.set(name, found);
  return found;
}
const staticRefusalStage: MaterialiserStage = function (name, ctx, next) {
  const d = ctx.bindings ? _staticRefusal(name, ctx.bindings, new Set()) : null;
  if (d) {
    const at = d.loc?.start ? ' at ' + (d.loc.start.line + 1) + ':' + (d.loc.start.col + 1) : '';
    const err: any = new Error("'" + name + "' is statically invalid" + at + ': ' + d.message);
    err.modelRefusal = true;
    return Promise.reject(err);
  }
  return next(name, ctx);
};
staticRefusalStage.label = 'staticRefusal';

function _installDefaultMaterialiserStages(): void {
  registerMaterialiserStage(bindingNameStage);
  registerMaterialiserStage(staticRefusalStage);
  registerMaterialiserStage(callableGuardStage);
  registerMaterialiserStage(fixedPhaseStage);
  registerMaterialiserStage(clmRerouteStage);
}
_installDefaultMaterialiserStages();

// ---------------------------------------------------------------------
// Tracing stage example (P3b observability use case)
// ---------------------------------------------------------------------
//
// `makeTracingStage(opts?)` returns a pipeline stage that records
// per-binding materialise timings into a buffer (or a user-supplied
// callback). Useful for performance profiling: how long does each
// derivation kind take, which bindings are bottlenecks. The stage
// forwards transparently — adding it to the pipeline doesn't change
// any materialise result, only adds an observation side-channel.
//
// Usage:
//   const buffer: TraceEntry[] = [];
//   const stage = makeTracingStage({ buffer });
//   registerMaterialiserStage(stage);
//   // ... drive materialise calls ...
//   console.log(buffer);   // [{name, durationMs, kind?, ok}, …]
//
// Or for streaming:
//   const stage = makeTracingStage({
//     onEvent: (e) => myMetricsBackend.emit(e),
//   });
//
// The stage is added OUTSIDE the default guards so it observes the
// guards' decisions too (a callable-layer rejection produces a
// trace entry with `ok: false`).

interface TraceEntry {
  name: string;
  durationMs: number;
  kind?: string;       // derivation kind, when known
  ok: boolean;         // true on resolved measure; false on reject
  error?: string;      // error message when ok=false
}

interface TracingStageOpts {
  // Optional buffer to push entries to. Mutated in place.
  buffer?: TraceEntry[];
  // Optional callback invoked per entry. When both buffer and
  // onEvent are set, both fire.
  onEvent?: (entry: TraceEntry) => void;
  // Optional clock; defaults to performance.now() in environments
  // that have it, Date.now() otherwise. Tests pass a deterministic
  // clock to pin timing semantics.
  now?: () => number;
}

function makeTracingStage(opts?: TracingStageOpts): MaterialiserStage {
  const o = opts || {};
  const buf = o.buffer;
  const onEvent = o.onEvent;
  const now = o.now || (typeof performance !== 'undefined' && performance.now
    ? () => performance.now()
    : () => Date.now());
  const stage: MaterialiserStage = function (name, ctx, next) {
    const t0 = now();
    // Derivation kind is helpful for grouping; available pre-dispatch.
    const kind = ctx.derivations && ctx.derivations[name]
      && ctx.derivations[name].kind;
    return next(name, ctx).then(
      (m) => {
        const entry: TraceEntry = {
          name,
          durationMs: now() - t0,
          ok: true,
        };
        if (kind !== undefined) entry.kind = kind;
        if (buf) buf.push(entry);
        if (onEvent) onEvent(entry);
        return m;
      },
      (err) => {
        const entry: TraceEntry = {
          name,
          durationMs: now() - t0,
          ok: false,
          error: err && err.message ? err.message : String(err),
        };
        if (kind !== undefined) entry.kind = kind;
        if (buf) buf.push(entry);
        if (onEvent) onEvent(entry);
        throw err;
      },
    );
  };
  stage.label = 'tracing';
  return stage;
}

// rootKey lazy-init (commit 2, 2026-05-30): hosts pass `rootSeed`
// as a single uint32 at the orchestrator boundary; the engine works
// internally with a two-lane `PhiloxKey` (`[k0, k1]`) so every
// per-binding `nameSeed(name, ctx.rootKey)` derives a fully-mixed
// Philox key via `foldIn(rootKey, xxhash32(name))`. Derive the
// rootKey once per ctx and cache it on the ctx object so recursive
// `getMeasure` calls (and the iid_fallback child ctx, which we
// re-key explicitly) all see the same root.
//
// Called at every public-API materialiser entry — materialiseMeasure,
// materialiseMeasureIR, materialiseKernelBroadcastIR
// — because hosts (viewer plot-plan.ts, tests in kernel-broadcast.test.ts)
// can land at any of those without going through materialiseMeasure
// first. Idempotent and cheap (one assignment after the first call).
// A host that passes `rootKey` as a bare uint32 (the `rootSeed` spelling) is
// normalised here too. `foldIn` indexes its key as `key[0]`/`key[1]`, so a
// number keys every stream from `[NaN, NaN] → [0, 0]`: the seed is discarded
// entirely and EVERY seed produces the identical draw sequence.
function _ensureRootKey(ctx: any): void {
  if (!ctx) return;
  if (ctx.rootKey == null) {
    if (ctx.rootSeed != null) ctx.rootKey = rng.keyFromSeed(ctx.rootSeed | 0);
    return;
  }
  if (!Array.isArray(ctx.rootKey)) ctx.rootKey = rng.keyFromSeed(ctx.rootKey | 0);
}

/** §06: logweighted(w, M) has prior M and log likelihood w at its variate.
 * The conditional measure exp(w) Dirac(0) contributes exactly w at 0. */
function matLogweightedTarget(d: any, domain: any, ctx: any): Promise<any> {
  const wholePrior = domain?.kind !== 'record';
  const labels = wholePrior ? [d.from] : Object.keys(domain.fields);
  let outputSources: Record<string, string> | undefined;
  if (!wholePrior) {
    let b = ctx.bindings.get(d.from);
    while (b?.ir?.kind === 'ref' && b.ir.ns === 'self') b = ctx.bindings.get(b.ir.name);
    const base = ctx.derivations[b?.name];
    if (b?.ir?.op === 'lawof' && base?.kind === 'alias') {
      outputSources = require('./model-spec.ts').priorFieldSources(d, ctx);
    } else if (base?.kind !== 'record' && base?.kind !== 'relabel'
        && !(base?.kind === 'jointchain' && !base.marginalize)) {
      throw new Error('sample logweighted: cannot decompose this record prior into sampler coordinates');
    }
  }
  const names = labels.map(label => outputSources?.[label] || label);
  const ref = (name: string) => ({ kind: 'ref', ns: 'self', name });
  const variate = wholePrior ? ref(d.from) : { kind: 'call', op: 'record',
    fields: labels.map((name, i) => ({ name, value: ref(names[i]) })) };
  const weightIR = d.weightIR ? require('./derivations.ts').inlineDensityMeasures(
    d.weightIR, ctx.derivations, new Set(), ctx.bindings) : { kind: 'lit', value: d.logShift };
  const { walkIR, mapIRScoped } = require('./ir-walk.ts');
  // The scorer revisits this value expression at every proposal. Keep fixed
  // data preparation outside it. A reified fixed input can override its
  // dependents, and nested measure scores may need their normalizer algebra.
  let prepareValues = !names.some(name => ctx.fixedValues?.has(name));
  walkIR(weightIR, (n: any) => {
    if (MEASURE_PRODUCING.has(n.op) || ['densityof', 'logdensityof', 'totalmass'].includes(n.op)) prepareValues = false;
  });
  const logWeight = mapIRScoped(weightIR, (n: any, shadowed: Set<string>) => {
    if (n?.kind === 'ref' && n.ns === 'self' && !shadowed.has(n.name)) {
      if (n.name === d.from) return variate;
      if (prepareValues && shadowed.size === 0 && ctx.fixedValues?.has(n.name)) {
        return { kind: 'lit', value: ctx.fixedValues.get(n.name) };
      }
    }
    // A selected fixed record field can be much smaller than the record.
    if (prepareValues && n?.op === 'get_field' && n.args.every((a: any) => a.kind === 'lit')
        && n.args[0].value !== null && typeof n.args[0].value === 'object') {
      return { kind: 'lit', value: require('./sampler.ts').evaluateExpr(n, {}) };
    }
    return n;
  });
  const zero = { kind: 'lit', value: 0 };
  const bodyIR = { kind: 'call', op: 'logweighted', args: [logWeight, { kind: 'call', op: 'Dirac', args: [zero] }] };
  return density.matBayesupdate({ kind: 'bayesupdate', from: d.from, wholePrior, outputSources, params: names,
    paramKwargs: names, obsIR: zero, bodyIR }, ctx);
}

function materialiseMeasure(name: string, ctx: any, opts?: any): Promise<EmpiricalMeasure> {
  // Pre-dispatch guards (callable-layer rejection, fixed-phase
  // short-circuit) plus the terminal kindDispatch all live in the
  // pipeline now. Each concern composes orthogonally; new concerns
  // (tracing, MCMC handlers, gradient capture) add stages without
  // touching this function.
  _ensureRootKey(ctx);
  // Thread optional inferenceOpts (e.g. { backend:'mh', chains, warmup, draws, seed })
  // onto ctx so matBayesupdate can read ctx.inferenceOpts. A shallow clone is used so
  // the caller's ctx is not mutated when opts is cleared after the call. IS path
  // (no opts) goes through unchanged — no allocation, no behaviour change.
  if (opts && opts.backend) {
    const runCtx = Object.assign({}, ctx, { inferenceOpts: opts });
    // getMeasure closes over the caller's context and may already cache a
    // posterior from a different sampler. Keep the requested backend through
    // aliases and normalization, leaving the prior and other inputs shared.
    const { name: target, terminal, normalized, path } = shared.peelAliasNormalize(name, ctx.derivations);
    if (path.size && terminal?.kind === 'bayesupdate') {
      runCtx.getMeasure = (n: string) => path.has(n) ? _runPipeline(n, runCtx) : ctx.getMeasure(n);
    }
    // Worker-session-env precondition: push module registry once per ctx.
    return pushModuleRegistry(runCtx).then(() => {
      if (!normalized && (opts.backend === 'ram' || opts.backend === 'amis')
          && terminal?.kind === 'weighted' && (terminal.isLog || ctx.bindings.get(target)?.ir?.op === 'logweighted')) {
        return matLogweightedTarget(terminal, ctx.bindings.get(target)?.inferredType?.domain, runCtx);
      }
      return _runPipeline(name, runCtx);
    });
  }
  // Worker-session-env precondition: push the module registry once
  // per ctx so any downstream `evaluateN`/`logDensityN`/`sampleN`
  // call that traverses a `(call target=({ns: <alias>, …}) …)` can
  // resolve through `env.__moduleRegistry`. Idempotent — the helper
  // short-circuits after the first push.
  return pushModuleRegistry(ctx).then(() => _runPipeline(name, ctx));
}

/**
 * Materialise a `broadcast(<Dist>, args…)` IR directly, without a
 * binding-graph derivation. The viewer's kernel-sample path produces
 * such IR after the canonical lowering (clm) or value-baking flatten
 * a kernel body that contained a `~ Dist.(…)` draw — the resulting
 * IR is `record(field = broadcast(<ref Dist>, …))`, and the field
 * value needs an independent-product sample without going through
 * a named binding.
 *
 * The IR shape this accepts matches what `classifyKernelBroadcast`
 * recognises: head is `{kind:'ref', ns:'self', name:<Dist>}` with
 * `<Dist>` in SAMPLEABLE_DISTRIBUTIONS, followed by positional or
 * kwarg parameter sources. Anything else rejects with a clear
 * error.
 *
 * Synthesises a kernelbroadcast derivation from the IR and dispatches
 * to `matKernelBroadcast` — same impl as the binding-graph path, so
 * conformance with `y ~ Normal.(means, sigma)` (when y is a top-
 * level binding) is automatic.
 */
function materialiseKernelBroadcastIR(ir: any, ctx: any) {
  if (!ir || ir.kind !== 'call' || ir.op !== 'broadcast') {
    return Promise.reject(new Error(
      'materialiseKernelBroadcastIR: not a broadcast call'));
  }
  _ensureRootKey(ctx);
  if (!Array.isArray(ir.args) || ir.args.length < 1) {
    return Promise.reject(new Error(
      'materialiseKernelBroadcastIR: broadcast has no head arg'));
  }
  const head = ir.args[0];
  if (!head || head.kind !== 'ref' || head.ns !== 'self') {
    return Promise.reject(new Error(
      'materialiseKernelBroadcastIR: head must be a self-ref to a distribution'));
  }
  const irShared = require('./ir-shared.ts');
  if (!irShared.SAMPLEABLE_DISTRIBUTIONS.has(head.name) && !irShared.VECTOR_SAMPLE_N.has(head.name)) {
    return Promise.reject(new Error(
      "materialiseKernelBroadcastIR: '" + head.name + "' is not a sampleable distribution"));
  }
  const argIRs = ir.args.slice(1);
  const kwargIRs = ir.kwargs ? Object.assign({}, ir.kwargs) : null;
  if (argIRs.length === 0 && (!kwargIRs || Object.keys(kwargIRs).length === 0)) {
    return Promise.reject(new Error(
      'materialiseKernelBroadcastIR: broadcast has no parameter inputs'));
  }
  const d: any = { kind: 'kernelbroadcast', distOp: head.name,
                   argIRs: argIRs, kwargIRs: kwargIRs };
  // Synthetic name for `nameSeed(name, ctx.rootKey)` inside
  // matKernelBroadcast — not used as a binding lookup. Callers
  // that need a stable distinct sample stream can override
  // `ctx.rootKey` (or `ctx.rootSeed`, from which rootKey derives)
  // before calling.
  return broadcast.matKernelBroadcast('%broadcast_ir', d, ctx);
}

/**
 * IR-direct measure materialisation — single engine entry for
 * callers that have a CONCRETE (closed, no-refs) measure IR and
 * need samples back. The viewer's kernel-plot path uses this
 * after substituting placeholder values into a kernel body's
 * IR: the result is a closed measure IR that needs sampling
 * without going through a binding-graph derivation.
 *
 * Dispatches on `ir.op`:
 *   - `lawof(M)`         → peel, recurse on M.
 *   - `iid(M, n…)`       → sampleN with `repeat=k` for leaf-dist
 *                          M, recurse for nested.
 *   - `joint`/`record`   → per-field materialise, combine via
 *                          `empirical.recordMeasure`.
 *   - `broadcast(<Dist>, args…)` → `materialiseKernelBroadcastIR`.
 *   - `select(branches=…)`       → `matSelect` via the bridge.
 *   - leaf distribution → `collectRefArrays` + worker `sampleN`.
 *
 * Single source of truth for IR-direct measure dispatch — viewer
 * helpers like `plot-plan.materialiseConcreteMeasure` delegate
 * here so per-op routing logic lives in the engine, not duplicated
 * across consumers. (Per TODO-flatppl-js: "Refactor
 * `materialiseConcreteMeasure` to delegate to engine KIND_HANDLERS"
 * — this entry IS that delegation point for the IR-direct path.)
 */
// ── Smell A: IR → canonical-handler bridge ───────────────────────────────
// The by-name KIND_HANDLERS recurse through the binding graph
// (ctx.getMeasure / expandMeasure / ctx.derivations[name]) and carry the rich
// machinery (matTruncate rejection sampling, matIid repeat-axis, matWeighted
// IS-weights, …). materialiseMeasureIR walks anonymous sub-IR. The bridge
// makes an inline sub-measure resolvable as a FIRST-CLASS synthetic binding so
// a canonical handler can be REUSED instead of re-implementing per-op sampling
// (engine-concepts §7, "by reuse not reimplementation"). Precedent: the leaf
// fallback (matSample with `{kind:'sample',distIR}`) + materialiseKernelBroadcastIR.
//
// `_bridgeRegister(ctx)` → an overlaid child ctx + a `register(ir, label)→name`
// that installs `ir` as a synthetic binding: its derivation (built recursively
// by `_bridgeDerivation`) lands in childCtx.derivations (so `expandMeasure(name)`
// resolves it), childCtx.bindings carries it, and childCtx.getMeasure(name)
// routes back to materialiseMeasureIR(ir). Copy-on-write — never mutates the
// parent's maps. A childCtx-local counter gives deterministic (reproducible),
// collision-free synthetic names even under nesting; seed independence between
// sibling sub-measures comes from the per-field rootKey foldIn upstream.
function _bridgeRegister(ctx: any) {
  const derivs: any = Object.assign({}, ctx.derivations);
  const binds = new Map(ctx.bindings || []);
  const routes = new Map<string, any>();
  const parentGet = ctx.getMeasure;
  let n = 0;
  const childCtx: any = Object.assign({}, ctx, {
    derivations: derivs,
    bindings: binds,
    getMeasure: (nm: string) =>
      routes.has(nm) ? materialiseMeasureIR(routes.get(nm), childCtx) : parentGet(nm),
  });
  function register(ir: any, label: string): string {
    const name = '%mir:' + label + ':' + (n++);
    routes.set(name, ir);
    binds.set(name, { name, ir, type: 'call', synthetic: true,
      inferredType: (ir && ir.meta && ir.meta.type) || null });
    derivs[name] = _bridgeDerivation(ir, register, childCtx);
    return name;
  }
  return { register, childCtx };
}

// Thin per-op IR → derivation map — the expanded-IR sibling of derivations.ts's
// classifier arm. The real classifiers can't be reused here: classifyTruncate
// et al. read the AST (`resolveMeasureBaseName(ast.args[0])`) and require
// named-ref sub-measures, neither of which an inline, already-expanded measure
// IR has. So map the structural fields by hand (reusing IR-based helpers like
// parseSetIR) and reuse the rich materialisation in the handler. Drift-guarded
// by the agreement harness + per-gap fixtures; grows one op per Smell A stage.
// A sub-measure's `from` name for a bridged derivation. A `self`-ref
// already IS a resolvable binding name, so use it directly — `register`
// would route it back to `materialiseMeasureIR`, which only takes calls.
// Returns null for anything that is neither (the caller then declines the
// arm and the leaf default's diagnostic stands).
function _bridgeMeasureFrom(ir: any, register: any, label: string): string | null {
  if (!ir) return null;
  if (ir.kind === 'ref' && ir.ns === 'self') return ir.name;
  if (ir.kind !== 'call') return null;
  return register(ir, label);
}

function _bridgeDerivation(ir: any, register: any, childCtx: any): any {
  const irShared = require('./ir-shared.ts');
  const op = ir && ir.op;
  // Scoped affine operands have now bound to one broadcast cell. Reuse the
  // same §06 lowering as density and the ordinary pushforward sampler.
  if (op === 'locscale') {
    const lowered = irShared.scalarLocscalePushfwd(ir);
    const fnRef = register(lowered.args[0], 'locscale:fn');
    childCtx.bindings.get(fnRef).type = 'functionof';
    const from = _bridgeMeasureFrom(ir.args[0], register, 'locscale:base');
    return { kind: 'pushfwd', from, fnRef };
  }
  if (op && irShared.SAMPLEABLE_DISTRIBUTIONS && irShared.SAMPLEABLE_DISTRIBUTIONS.has(op)) {
    return { kind: 'sample', distIR: ir };
  }
  // Dirichlet, Multinomial, Wishart, … have their own handlers. The classifier's
  // table names them, so an inline one draws exactly as a named one.
  const leafKind = op && require('./derivations.ts').LEAF_DISTRIBUTION_KINDS[op];
  if (leafKind) return { kind: leafKind, distIR: ir };
  if (op === 'truncate' && Array.isArray(ir.args) && ir.args.length === 2) {
    const from = register(ir.args[0], 'truncate:base');
    const setDescr = irShared.parseSetIR(ir.args[1], childCtx.bindings);
    return { kind: 'truncate', from, setDescr, setIR: setDescr ? undefined : ir.args[1], supportIR: ir.args[1] };
  }
  // Expanded kernels retain callable weights. Bind their variate through the
  // same classifier as named measures before considering scalar mass weights.
  if ((op === 'weighted' || op === 'logweighted') && ir.args?.length === 2) {
    const from = _bridgeMeasureFrom(ir.args[1], register, op + ':base');
    if (!from) return null;
    const callable = require('./derivations.ts')._classifyWeightedByFunction(
      ir.args[0], from, childCtx.bindings, op === 'logweighted');
    if (callable) return callable;
    // Scalar weights shift the base mass. Nonconstant scalars evaluate per atom.
    const value = irShared.resolveConstant(ir.args[0], childCtx.bindings, new Set(),
      childCtx.fixedValues);
    const isLog = op === 'logweighted';
    if (value != null && (isLog ? value === -Infinity || Number.isFinite(value)
        : value >= 0 && Number.isFinite(value))) {
      return { kind: 'weighted', from, logShift: isLog ? value : Math.log(value) };
    }
    return { kind: 'weighted', from, weightIR: ir.args[0], isLog };
  }
  // superpose(M1, M2, …) — §06's measure sum. matSuperpose combines the
  // components' atom batches by per-index selection on their masses, so
  // registering each component is enough. Without this arm an inline
  // superpose fell through to the leaf default and the worker's sampleN
  // reported `superpose` as an unknown kernel.
  if (op === 'superpose' && Array.isArray(ir.args) && ir.args.length >= 1) {
    const fromNames = ir.args.map((a: any, i: number) =>
      _bridgeMeasureFrom(a, register, 'superpose:c' + i));
    if (fromNames.every((n: any) => !!n)) return { kind: 'superpose', fromNames };
  }
  if (op === 'normalize' && Array.isArray(ir.args) && ir.args.length === 1) {
    // normalize(M): renormalise the base's weights (logTotalmass→0). matNormalize
    // just getMeasures the base, so registering it is enough. The base itself may
    // be composite (e.g. normalize(truncate(…))) — register() recurses.
    const from = register(ir.args[0], 'normalize:base');
    return { kind: 'normalize', from };
  }
  // select(branches=…) — inline mixture / superpose / ifelse (the viewer's
  // kernel-plot select, or a CLM-body select). Map to a DerivationSelect for
  // matSelect, the ONE select sampler (engine-concepts §12), instead of the
  // former IR-direct materialiseSelectIR. Selector source: an external named
  // selector (`ir.selectorName`, e.g. an expanded ifelse / xs[i]) → selectorRef;
  // else CONSTANT branch weights (weighted(w, m) branches) → synthWeights (the
  // former materialiseSelectIR synthesis). Each branch becomes matSelect's
  // {ref}|{ir}: the inner measure m (a self-ref → {ref}, else inline {ir}). A
  // non-constant weight with no named selector leaves both unset → matSelect
  // refuses loudly (never a silently-wrong selector).
  if (op === 'select' && Array.isArray(ir.branches) && ir.branches.length >= 1) {
    // A select with NO selector and NO explicit logweights is not a mixture at
    // all: it is §06's measure ADDITION, the shape an expanded `superpose`
    // derivation takes. `normalize-mass.totalMassExpr` already reads exactly
    // this shape as an additive superpose when it computes a mass, so routing
    // it to matSelect made sampling and mass disagree on one node. matSelect
    // synthesises a selector over the NORMALISED branch weights, which divides
    // the superposition's total away: measured, a `jointchain` over
    // `superpose(weighted(1.5, N(0,1)), weighted(1.5, N(5,1)))` reported
    // totalmass 1 against the exact 3, and 1/3 against 1 with the base under a
    // `normalize`. §06's normalized MIXTURE is `normalize(superpose(…))`, whose
    // `normalize` is its own derivation, so the bare shape is additive and the
    // wrapper still divides.
    if (ir.selectorName == null && ir.logweights == null) {
      const fromNames = ir.branches.map((b: any, i: number) =>
        _bridgeMeasureFrom(b, register, 'select:superpose:c' + i));
      if (fromNames.every((n: any) => !!n)) return { kind: 'superpose', fromNames };
    }
    const branches: any[] = [];
    const synthWeights: number[] = [];
    let allConst = true;
    // Peeling a branch's weight is only right when the weight IS the selector,
    // i.e. a constant-weight mixture with nothing external choosing a branch.
    // With an external `selectorName` the peeled weights went into
    // `synthWeights`, which matSelect then ignores in favour of the selector —
    // so each branch's own mass was silently DISCARDED. Measured, the branches
    // of a chain body's select arrived with mass 0 apiece, the gather took its
    // equal-mass path, and `jointchain(aa = ifelse(c, weighted(2, N(0,1)),
    // weighted(3, N(5,1))), bb = fn(Normal(_, 1)))` answered totalmass 1
    // against the exact 0.25·2 + 0.75·3 = 2.75.
    const peelWeights = ir.selectorName == null;
    for (const b of ir.branches) {
      let inner = b;
      let w = 1;
      // A constant-weighted branch: `weighted(w, M)` OR — the canonical
      // lowered form — `logweighted(log w, M)` (`weighted(const, M)` lowers to
      // `logweighted`, so the expanded superpose/select branches carry
      // `logweighted`). Extract the linear weight either way; a non-constant
      // weight flips `allConst` off → matSelect refuses loudly (no synth).
      if (peelWeights && b && b.kind === 'call'
          && (b.op === 'weighted' || b.op === 'logweighted')
          && Array.isArray(b.args) && b.args.length === 2) {
        const wv = irShared.resolveConstant(b.args[0], childCtx.bindings,
          new Set(), childCtx.fixedValues);
        const ww = (wv != null && Number.isFinite(wv))
          ? (b.op === 'logweighted' ? Math.exp(wv) : wv) : null;
        if (ww == null || !Number.isFinite(ww) || !(ww > 0)) allConst = false;
        else w = ww;
        inner = b.args[1];
      }
      synthWeights.push(w);
      branches.push((inner && inner.kind === 'ref' && inner.ns === 'self')
        ? { ref: inner.name } : { ir: inner });
    }
    // Keep a missing base missing: it marks a boolean selector, which matSelect
    // gathers differently from a K=2 Categorical.
    const dSel: any = { kind: 'select', branches,
      selectorBase: (ir.selectorBase != null) ? ir.selectorBase : null };
    if (ir.selectorName) dSel.selectorRef = ir.selectorName;
    else if (allConst) dSel.synthWeights = synthWeights;
    // Carry the inline node's per-branch log-weights so the mixture's mass can
    // be CERTIFIED in closed form, exactly as it is for a by-name select. The
    // by-name derivation calls the same field `logweightIRs`.
    if (Array.isArray(ir.logweights) && ir.logweights.length === branches.length) {
      dSel.logweightIRs = ir.logweights;
    }
    return dSel;
  }
  // Applied unary adapters can expose an inline callable. Register it with
  // the same callable metadata that the named pushforward handler consumes.
  // An inline `bijection(f, f_inv, logvolume)` (a lowered MvNormal in a chain
  // body) carries its resolved metadata on the node, `ir.bijection`, as density
  // reads it. The derivation passes that on, with the forward fn as fnRef.
  if (op === 'pushfwd' && ir.args?.length === 2) {
    const [fIR, mIR] = ir.args;
    let fnRef = fIR?.kind === 'ref' && fIR.ns === 'self' ? fIR.name : null;
    const fwdIR = fIR?.op === 'bijection' ? fIR.args?.[0] : fIR;
    if (!fnRef && fwdIR?.op === 'functionof') {
      fnRef = register(fwdIR, 'pushfwd:fn');
      childCtx.bindings.get(fnRef).type = 'functionof';
    }
    if (fnRef && childCtx.bindings.has(fnRef)) {
      const from = _bridgeMeasureFrom(mIR, register, 'pushfwd:base');
      const d: any = { kind: 'pushfwd', from, fnRef };
      if (fIR?.op === 'bijection' && ir.bijection) d.bijection = ir.bijection;
      return d;
    }
  }
  // iid(M, n…) over a COMPOSITE inner — route to matIid for the REPEAT axis
  // (within-atom conditional independence, §22.4). matIid's composite fallback
  // inflates the ctx to N·k with `repeatBlock=k`, tiles atom-level value draws
  // ×k (atom-major) and redraws M's measure subtree fresh, threading that
  // inflated ctx through the whole sub-materialisation — so atom i's k inner
  // draws all condition on atom i's shared value draws. Register the inner as a
  // synthetic binding (matIid resolves d.from by name). The iid-of-LEAF fast
  // path stays in materialiseMeasureIR (sampleN repeat=k pins per-atom params
  // already), so ONLY composite inners route here. The dims resolve as
  // classifyIid resolves them, or we leave it to the leaf default.
  if (op === 'iid' && Array.isArray(ir.args) && ir.args.length >= 2) {
    const dims = require('./derivations.ts').iidDims(ir, childCtx.bindings, childCtx.fixedValues);
    if (dims) {
      const from = register(ir.args[0], 'iid:inner');
      return { kind: 'iid', from, dims };
    }
  }
  // Default: treat as a leaf sample (the prior leaf-fallback behaviour — the
  // worker's sampleN surfaces a clear diagnostic if the op isn't a kernel).
  return { kind: 'sample', distIR: ir };
}

// Dispatch an inline measure IR node to its canonical KIND_HANDLER through the
// synthetic-binding bridge. Used by the materialiseMeasureIR cases that would
// otherwise dead-end at the leaf fallback (truncate; weighted/normalize/… as
// later stages land).
function _bridgeToHandler(ir: any, ctx: any): Promise<any> {
  const { register, childCtx } = _bridgeRegister(ctx);
  const name = register(ir, ir.op);
  const d = childCtx.derivations[name];
  const handler = (KIND_HANDLERS as any)[d.kind];
  if (!handler) {
    return Promise.reject(new Error(
      'materialiseMeasureIR bridge: no handler for kind ' + d.kind));
  }
  return handler(name, d, childCtx);
}

function sortedIid(measure: any, n: number, count: number) {
  const data = Float64Array.from(measure.value.data);
  const tilt = require('./tilt.ts');
  for (let i = 0; i < count; i++) tilt.transform(data.subarray(i * n, (i + 1) * n), 'ordered');
  return { ...measure, samples: data, value: { ...measure.value, data } };
}

/** Exact §06 tilt sampling uses the existing iid parameter/weight plumbing. */
async function matTilt(ir: any, ctx: any, name = '%materialise_ir:tilt'): Promise<any> {
  const tilt = require('./tilt.ts');
  const spec = ir.tiltLaw || tilt.exactLaw(ir);
  if (!spec) throw new Error('tilt: no exact sampler is implemented for these operands');
  if (spec.kind === 'orderedIid') {
    const measure = await materialiseMeasureIR(spec.source, { ...ctx, rootKey: nameSeed(name, ctx.rootKey) });
    return sortedIid(measure, spec.n, ctx.sampleCount);
  }
  if (spec.kind === 'zeroSumNormals') {
    const params = { kind: 'call', op: 'vector', args: [spec.mu, spec.sigma] };
    const { refArrays, fixedEnv, parents } = await prepareDensityRefs(params, ctx, 'tilt');
    const lawAt = tilt.conditionalLaws(spec, refArrays, ctx.sampleCount, fixedEnv);
    const normal = { kind: 'call', op: 'Normal', args: [
      { kind: 'lit', value: 0 }, { kind: 'lit', value: 1 },
    ] };
    const measure = await materialiseMeasureIR({ kind: 'call', op: 'iid',
      args: [normal, { kind: 'lit', value: spec.n }] },
    { ...ctx, rootKey: nameSeed(name, ctx.rootKey) });
    const data = Float64Array.from(measure.value.data);
    for (let i = 0; i < ctx.sampleCount; i++) {
      tilt.transformConditional(data.subarray(i * spec.n, (i + 1) * spec.n), lawAt(i));
    }
    return { ...measure, samples: data, value: { ...measure.value, data },
      logWeights: empirical.propagateLogWeights([measure, ...parents]) };
  }
  // Resolve the source parameters too: a cancelled mean must still be valid.
  const params = { kind: 'call', op: 'vector', args: [spec.mu, spec.sigma] };
  const parents: any[] = [];
  const refArrays = await collectRefArrays(params, ctx, parents);
  const [mus, sigmas] = await Promise.all([spec.mu, spec.sigma].map((param) =>
    ctx.sendWorker({ type: 'evaluateN', ir: param, count: ctx.sampleCount, refArrays })));
  for (let i = 0; i < ctx.sampleCount; i++) {
    tilt.checkParameters(mus.samples[i], sigmas.samples[i]);
  }
  const normal = { kind: 'call', op: 'Normal', kwargs: {
    mu: spec.set === 'zerosum' ? { kind: 'lit', value: 0 } : spec.mu,
    sigma: spec.sigma,
  } };
  const measure = await materialiseMeasureIR({ kind: 'call', op: 'iid',
    args: [normal, { kind: 'lit', value: spec.n }] },
  { ...ctx, rootKey: nameSeed(name, ctx.rootKey) });
  // Copy because a cached iid source may have other consumers.
  const data = Float64Array.from(measure.value.data);
  for (let i = 0; i < ctx.sampleCount; i++) {
    tilt.transform(data.subarray(i * spec.n, (i + 1) * spec.n), spec.set);
  }
  return { ...measure, samples: data, value: { ...measure.value, data },
    logWeights: empirical.propagateLogWeights([measure, ...parents]) };
}

function materialiseMeasureIR(ir: any, ctx: any): Promise<any> {
  if (!ir) return Promise.reject(new Error('materialiseMeasureIR: null IR'));
  if (ir.kind !== 'call') {
    return Promise.reject(new Error(
      "materialiseMeasureIR: non-call IR (kind '" + ir.kind + "')"));
  }
  _ensureRootKey(ctx);
  if (ir.op === 'tilt') return matTilt(ir, ctx);
  if (ir.op === 'locscale') return _bridgeToHandler(ir, ctx);
  // clm{body, inputs, reduce} — the canonical lowered measure (measure-
  // lowering unification Phase 4, sample half). matClm feeds the boundary
  // inputs via clm.feedInputs, then walks the SAME body the density side
  // scores — so sampling and density consume one lowering. The live sample
  // path reaches this via clmRerouteStage — the SOLE jointchain/kchain path
  // (matJointchain and the FLATPPL_CLM dual-mode toggle are retired).
  if (ir.op === 'clm') {
    return matClm(ir, ctx);
  }
  if (ir.op === 'relabel' && ir.args?.length === 2) {
    const names = require('./derivations.ts').selectorNames(ir.args[1]);
    if (!names) return Promise.reject(new Error('relabel: names must be a fixed list of strings'));
    const { register, childCtx } = _bridgeRegister(ctx);
    const from = _bridgeMeasureFrom(ir.args[0], register, 'relabel:base');
    return childCtx.getMeasure(from).then((m: any) => transforms.relabelMeasure(m, names));
  }
  // lawof(M) → peel, recurse on M.
  if (ir.op === 'lawof' && Array.isArray(ir.args) && ir.args.length === 1) {
    return materialiseMeasureIR(ir.args[0], ctx);
  }
  // draw(M) → peel, recurse on M. `obs ~ M` lowers to a binding
  // `obs = draw(M)`; when that binding is inlined into a MEASURE position
  // (e.g. a reified kernel body's record field — `kernelof(record(obs = obs))`)
  // it denotes the measure M, not a value-position draw. Peeling here lets the
  // measure walk see M instead of dead-ending on a `draw` op the leaf sampler
  // rejects as an unknown distribution. Mirrors the lawof peel and the
  // _expandStructural draw-unwrap; position-correct because materialiseMeasureIR
  // only ever receives measures (a draw NESTED in a value expression, e.g.
  // `delta = (2*draw(Uniform)+1)*a`, never reaches here as a top-level node —
  // it rides the evaluateN value path).
  if (ir.op === 'draw' && Array.isArray(ir.args) && ir.args.length === 1) {
    return materialiseMeasureIR(ir.args[0], ctx);
  }
  // iid(M, n…) — sample-major output [N, ...dims].
  if (ir.op === 'iid' && Array.isArray(ir.args) && ir.args.length >= 2) {
    const inner = ir.args[0];
    const dims = require('./derivations.ts').iidDims(ir, ctx.bindings, ctx.fixedValues);
    if (!dims) {
      return Promise.reject(new Error(
        'materialiseMeasureIR: an iid size must resolve to a non-negative integer or a vector of them'));
    }
    const k = dims.reduce((p: number, n: number) => p * n, 1);
    const SAMPLEABLE = require('./ir-shared.ts').SAMPLEABLE_DISTRIBUTIONS;
    if (inner && inner.kind === 'call' && SAMPLEABLE && SAMPLEABLE.has(inner.op)) {
      return shared.collectRefArrays(inner, ctx).then((refArrays: any) =>
        ctx.sendWorker({
          type: 'sampleN', ir: inner, count: ctx.sampleCount, repeat: k,
          refArrays: refArrays,
          seed: nameSeed('%materialise_ir:iid', ctx.rootKey),
        })
      ).then((reply: any) => {
        const m = empirical.arrayMeasure(reply.samples, dims, null);
        if (m && !m.value) {
          m.value = valueLib.batchOf({ shape: [ctx.sampleCount | 0].concat(dims), data: reply.samples }, []);
        }
        return m;
      });
    }
    // Nested (composite) inner → canonical matIid via the bridge, for the
    // REPEAT axis (within-atom conditional independence, §22.4). The earlier
    // `materialiseMeasureIR(inner, {sampleCount: N·k})` recurse dropped that:
    // it inflated the count but resolved the inner's atom-level value draws at
    // the PARENT's N (no repeatBlock, no tiling), so an inline
    // `iid(<composite conditioning on a per-atom draw>, k)` either mismatched
    // shapes or decoupled the k inner draws from atom i's shared draw (correct
    // marginal, wrong joint). matIid's composite fallback tiles those value
    // draws ×k and redraws the measure subtree at N·k. [Smell A]
    return _bridgeToHandler(ir, ctx);
  }
  // joint / record → DEPENDENT field-wise materialise + combine.
  //
  // This is the sample-side analogue of the density walker's env-threading
  // (engine-concepts §5): each field is materialised in a child ctx whose
  // getMeasure resolves the variates of fields ALREADY produced to their left.
  // So a `jointchain`/`kchain` retain body — `joint(args=[base, K(ref s0), …])`
  // (positional, variate names s0,s1,… by position) or a record/labelled
  // `joint(fields=[…])` — threads each kernel's `ref(sN)` to the prior draw,
  // exactly as matJointchain.bindLeaf did, but driven by the canonical body so
  // sampling consumes the SAME lowering density scores. An INDEPENDENT
  // `joint(M1,M2)` has no cross-field refs, so the threading is a no-op there
  // (the per-field foldIn key preserves the re-seed independence H7 relies on,
  // and shared-ancestor refs still resolve through the parent cache).
  const isPositionalJoint = (ir.op === 'joint' || ir.op === 'record')
    && !Array.isArray(ir.fields) && Array.isArray(ir.args);
  if ((ir.op === 'joint' || ir.op === 'record')
      && (Array.isArray(ir.fields) || isPositionalJoint)) {
    const rawFields: Array<{ name: string; value: any; source: any }> =
      Array.isArray(ir.fields)
        ? ir.fields.map((f: any) => ({ name: f.name, value: f.value, source: f.source }))
        : ir.args.map((v: any, i: number) => ({ name: 's' + i, value: v, source: null }));
    // Threaded child ctx: produced variates resolve from threadCache, every
    // other name delegates to the parent cache (shared ancestors, fixed refs).
    // A produced variate is also a synthetic binding in a copy-on-write map,
    // as `_bridgeRegister` installs its names. Ref collectors that keep only
    // bindings (prepareDensityRefs, a kernel broadcast's parameters) then see
    // the names getMeasure resolves.
    const threadCache = new Map<string, any>();
    const threadBindings = new Map(ctx.bindings || []);
    const childThread: any = Object.assign({}, ctx, { bindings: threadBindings });
    childThread.getMeasure = function (nn: string) {
      if (threadCache.has(nn)) return threadCache.get(nn);
      return ctx.getMeasure(nn);
    };
    const thread = (nn: string, value: any, pm: any) => {
      threadCache.set(nn, pm);
      if (!threadBindings.has(nn)) {
        threadBindings.set(nn, { name: nn, ir: value, type: 'call', synthetic: true,
          inferredType: (value && value.meta && value.meta.type) || null });
      }
    };
    const produced: Array<{ name: string; m: any }> = [];
    let seq: Promise<void> = Promise.resolve();
    rawFields.forEach((f, i) => {
      seq = seq.then(() => {
        const subCtx = Object.assign({}, childThread, {
          rootKey: ctx.rootKey != null ? rng.foldIn(ctx.rootKey, i + 1) : ctx.rootKey,
        });
        return materialiseMeasureIR(f.value, subCtx).then((m: any) => {
          produced.push({ name: f.name, m });
          const pm = Promise.resolve(m);
          thread(f.name, f.value, pm);
          if (f.source != null && f.source !== f.name) thread(f.source, f.value, pm);
        });
      });
    });
    return seq.then(() => {
      const subs = produced.map((p) => p.m);
      // Propagate per-field weights to the outer level; recordMeasure /
      // tupleMeasure strip them at the leaves so the composite-measure
      // invariant holds at every layer (empirical.ts).
      const lw = empirical.propagateLogWeights(subs);
      const lTM = _productLogTotalmass(subs);
      let nEff = ctx.sampleCount;
      for (const s of subs) {
        if (typeof s.n_eff === 'number') nEff = Math.min(nEff, s.n_eff);
      }
      if (isPositionalJoint) {
        return Object.assign(empirical.tupleMeasure(subs, lw),
          { logTotalmass: lTM, n_eff: nEff });
      }
      const fields: Record<string, any> = {};
      for (const p of produced) fields[p.name] = p.m;
      return Object.assign(empirical.recordMeasure(fields, lw),
        { logTotalmass: lTM, n_eff: nEff });
    });
  }
  // broadcast(<Dist>, args…) → engine kernel-broadcast IR-direct entry.
  if (ir.op === 'broadcast' && Array.isArray(ir.args) && ir.args.length >= 1) {
    const head = ir.args[0];
    const SAMPLEABLE = require('./ir-shared.ts').SAMPLEABLE_DISTRIBUTIONS;
    if (head && head.kind === 'ref' && head.ns === 'self'
        && SAMPLEABLE && SAMPLEABLE.has(head.name)) {
      return materialiseKernelBroadcastIR(ir, ctx);
    }
  }
  // select(branches=…) → canonical matSelect via the Smell A bridge (the ONE
  // select sampler, engine-concepts §12). The bridge maps the inline select to
  // a DerivationSelect — branches → {ref}|{ir}, constant branch weights →
  // synthWeights (selector synthesized in matSelect) or a named selectorName →
  // selectorRef — and reuses matSelect's eval-all-branches-then-gather instead
  // of the former IR-direct materialiseSelectIR reimplementation. [Smell A]
  if (ir.op === 'select' && Array.isArray(ir.branches) && ir.branches.length >= 1) {
    return _bridgeToHandler(ir, ctx);
  }
  // truncate(M, S) → canonical matTruncate via the Smell A bridge: register
  // the inline base M as a synthetic binding (resolvable by getMeasure +
  // expandMeasure + derivations) and reuse matTruncate's CDF / rejection
  // sampling, instead of dead-ending at the leaf fallback below (which can't
  // sample a `truncate` op — the worker's sampleN has no such kernel). The
  // base's own refs (a fed prior column `s0`, a `%local` param) still resolve
  // through the inherited _extraRefArrays / parent ctx. [Smell A, Stage 1]
  if (ir.op === 'truncate' && Array.isArray(ir.args) && ir.args.length === 2) {
    return _bridgeToHandler(ir, ctx);
  }
  // weighted / logweighted(const, M) → canonical matWeighted via the bridge
  // (constant weight → log-mass shift). `weighted(const,·)` lowers to
  // `logweighted`, so both ops route here. Same rationale as truncate: the leaf
  // fallback can't sample a weighted/logweighted op. [Smell A, Stage 2]
  if ((ir.op === 'weighted' || ir.op === 'logweighted')
      && Array.isArray(ir.args) && ir.args.length === 2) {
    return _bridgeToHandler(ir, ctx);
  }
  // normalize(M) → canonical matNormalize via the bridge. [Smell A, Stage 3]
  if (ir.op === 'normalize' && Array.isArray(ir.args) && ir.args.length === 1) {
    return _bridgeToHandler(ir, ctx);
  }
  // superpose(M1, M2, …) → canonical matSuperpose via the bridge. Same
  // rationale as truncate / weighted: the leaf fallback has no `superpose`
  // kernel, so an inline measure sum dead-ended there before.
  if (ir.op === 'superpose' && Array.isArray(ir.args) && ir.args.length >= 1) {
    return _bridgeToHandler(ir, ctx);
  }
  // pushfwd(f, M) → canonical matPushfwd via the bridge — variable
  // transformation / projection (spec §06), and the §22 multivariate path
  // (`MvNormal` etc. lower to `pushfwd(affine, iid(Normal, D))`; matPushfwd's
  // bijection-registry affine fast-path samples the vector-atom base). The
  // bridge passes the fn self-ref through as fnRef and registers an inline
  // base. Before this, an inline pushfwd dead-ended at the leaf fallback (the
  // worker has no `pushfwd` kernel). An unresolvable fn (bare builtin / inline)
  // falls through to the leaf fallback's loud diagnostic. [Smell A]
  if (ir.op === 'pushfwd' && Array.isArray(ir.args) && ir.args.length === 2) {
    const fIR = ir.args[0];
    if (fIR && fIR.kind === 'ref' && fIR.ns === 'self'
        && ctx.bindings && typeof ctx.bindings.has === 'function'
        && ctx.bindings.has(fIR.name)) {
      return _bridgeToHandler(ir, ctx);
    }
    // An inline callable: `functionof`, or a `bijection` (a lowered MvNormal
    // in a chain body) whose metadata rides on `ir.bijection`.
    if (fIR && fIR.kind === 'call' && (fIR.op === 'functionof' || fIR.op === 'bijection')) {
      return _bridgeToHandler(ir, ctx);
    }
  }
  // Multivariate and ragged leaves (Dirichlet, Multinomial, …) draw through
  // their own handlers; the worker's sampleN has only scalar kernels.
  if (require('./derivations.ts').LEAF_DISTRIBUTION_KINDS[ir.op]) {
    return _bridgeToHandler(ir, ctx);
  }
  // Generative pushforward: lawof(<value expr>). After the lawof peel
  // (above), a body like transport's `y = (x + δ)³ · exp(x − b)` is a
  // deterministic SCALAR transform of captured draws — the internal
  // `δ = (2·draw(Uniform)+1)·a` survives (post-inline) as an `__anon*`
  // ref to a Uniform draw. It is NOT a distribution to sample; it is a
  // transform to EVALUATE per atom over its sampled draws. So
  // collectRefArrays materialises each captured draw (count fresh
  // samples) and `evaluateN` evaluates the transform — the law of the
  // value is the empirical pushforward of its draws (spec §04 §sec:lawof;
  // engine-concepts §21 for the broadcast analogue). Gate: a scalar
  // value op (in EVALUABLE_OPS) that is NOT a structural collection op —
  // `broadcast`/`broadcasted`/`aggregate` route through their own
  // composite executors (a broadcast of a generative kernel is the §21
  // generative-composite path), and a leaf distribution stays on the
  // sampleN path below.
  const SAMPLEABLE = require('./ir-shared.ts').SAMPLEABLE_DISTRIBUTIONS;
  const EVALUABLE = require('./ir-shared.ts').EVALUABLE_OPS;
  const isLeafDist = !!(SAMPLEABLE && SAMPLEABLE.has(ir.op));
  const isScalarPushforward = !isLeafDist && !!(EVALUABLE && EVALUABLE.has(ir.op))
    && ir.op !== 'broadcast' && ir.op !== 'broadcasted' && ir.op !== 'aggregate';
  if (isScalarPushforward) {
    return shared.collectRefArrays(ir, ctx).then((refArrays: any) =>
      ctx.sendWorker({
        type: 'evaluateN', ir: ir, count: ctx.sampleCount,
        refArrays: refArrays,
        seed: nameSeed('%materialise_ir:pushfwd', ctx.rootKey),
      })
    ).then((reply: any) => measureFromReply(reply, ctx.sampleCount,
      { logWeights: reply.logWeights || null }));
  }
  // Leaf distribution (or any unrecognised call op — the worker's
  // sampleN throws if the op isn't in the sampler REGISTRY, surfacing a
  // clear diagnostic). Smell A (materialiser merge, A1): delegate to the
  // canonical `matSample` via a synthetic `sample` derivation instead of
  // re-implementing the collectRefArrays → sampleN → wrap path — so the
  // CLM-body leaf draw and a binding-graph leaf draw share one handler
  // (and one logTotalmass / n_eff convention). The seed label is unchanged
  // (matSample keys on its name arg).
  return matSample('%materialise_ir:leaf', { kind: 'sample', distIR: ir } as any, ctx);
}

module.exports = {
  // Exported for a direct unit assertion that a mixed event set certifies
  // nothing; no production caller reads it by this name.
  _massFromEventsForTest: _massFromEvents,
  materialiseMeasure,
  isRecordIidDataset,
  materialiseKernelBroadcastIR,
  materialiseMeasureIR,
  // P3b — materialiser pipeline (engine-concepts §18.2 / §20.10
  // item 5). Stages get prepended to the default pipeline via
  // `registerMaterialiserStage(stage)`; they wrap the terminal
  // kindDispatch stage. Stages call `next(name, ctx)` to forward.
  registerMaterialiserStage,
  _resetMaterialiserPipeline,
  _clearMaterialiserPipeline,
  _installDefaultMaterialiserStages,
  kindDispatchStage,
  callableGuardStage,
  fixedPhaseStage,
  makeTracingStage,
  _runPipeline,
  // Helpers exposed for the viewer's plot-plan fallbacks (which
  // sometimes need to compose the same primitives outside the kind-
  // dispatch path — e.g., to render a kernel-applied measure that
  // doesn't have a binding-graph derivation).
  fixedValueToMeasure,
  collectRefArrays,
  classifyProfileSelfRefs,
  // Callable-layer predicates (engine-concepts §19). Exposed for
  // viewer-side filters that need to skip function-like / kernel-
  // typed source bindings before pulling samples[0] (the same array-
  // collapse failure mode fixed in render-profile.ts; flatppl-js
  // commit e9984f3).
  isFunctionLikeBinding,
  isCallableLayerBinding,
  nameSeed,
  makeMainThreadPrng,
  // Value ↔ Measure bridges.
  valueOf,
  measureFromValue,
  // The kind→handler dispatch table. Exposed so the catalog-coverage
  // invariant (test/invariants.test.ts) can assert every classified
  // derivation kind has a materialiser handler (or is reroute-exempt).
  KIND_HANDLERS,
};
