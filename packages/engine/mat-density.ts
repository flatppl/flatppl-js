'use strict';

// Density-related materialiser handlers: matScore (the ONE CLM density
// consumer), matBayesupdate, matLogdensityof, matBroadcastLogdensity,
// matLikelihoodDensity, matTotalmass. Plus the normalize-mass
// resolve-then-literalise pass (audit M3) every scoring path runs
// before density evaluation.
//
// jointchain/kchain sampling AND density both flow through the canonical
// CLM lowering now (lowerMeasure → matClm / matScore); the former bespoke
// `matJointchain` handler is retired. The N-ary kchain retained history is
// reconstructed from `node.marginalHistoryBody` (the same structure matClm
// samples), materialised via materialiser.materialiseMeasureIR.

import type {
  DerivationBayesupdate,
  DerivationBroadcastLogdensity,
  DerivationLogdensityof,
  DerivationTotalmass,
} from './engine-types';

const empirical    = require('./empirical.ts');
const lineage      = require('./weight-lineage.ts');
const orchestrator = require('./orchestrator.ts');
const shared       = require('./materialiser-shared.ts');
const mcRecipe     = require('./mc-recipe.ts');
const clm          = require('./clm.ts');
const densityPrims = require('./density-prims.ts');
const { isValue, complexValue } = require('./value.ts');
const { productBoxLogMass, productLogMass, logTotalMassExpr, positiveCountLogMassExpr, assertFixedMassFallback, canDeferTruncateNormalizer } = require('./normalize-mass.ts');
const { engineLimitation } = require('./limitations.ts');
const { crnNormalizeDensity, crnRecognize, crnWeightIsThetaDependent } = require('./crn-normalize.ts');
const { leafNormalization } = require('./leaf-mass-quad.ts');

const {
  nameSeed,
  isFunctionLikeBinding,
  collectRefArrays,
  prepareDensityRefs,
  pushFixedEnv,
  pushModuleRegistry,
  measureFromValue,
  measureFromReply,
  measureToRefValue,
  measureToPerAtomRecords,
  inlineBoundaryDerivations,
  measureN,
  scalarMeasureN,
  resolveFnBody,
} = shared;

// Density-path recognition of a generative-composite measure (spec §06
// case-3 opt-in; engine-concepts §6): re-express it as the canonical
// `iid(mcmarginal{…}, n)` MC form (mc-recipe.buildMcMarginalForm) so the
// density walker scores it via walkMcMarginal. Returns null when the
// measure isn't that shape — the caller keeps its closed-form / refusal
// path. DENSITY-path only; sampling is untouched (the dissolver-side
// unification that feeds the same form to sampling is a later step).
function mcDensityForm(measureIR: any, ctx: any): any {
  try {
    return mcRecipe.buildMcMarginalForm(measureIR, ctx.bindings,
      (name: string) => orchestrator.expandMeasure(name,
        { derivations: ctx.derivations, bindings: ctx.bindings })) || null;
  } catch (_) { return null; }
}

// Marginalisation count + a stable MC seed for the worker's logDensityN
// (a profile sweep reuses common random numbers → a smooth curve). Pure
// closed-form density paths never see these.
function mcDensityOpts(ctx: any): any {
  return {
    mcMarginalizationCount: (ctx.marginalizationCount | 0)
      || (ctx.MARGINALIZATION_COUNT | 0) || 100,
    mcSeed: nameSeed('%mcdensity', ctx.rootKey),
  };
}

// =====================================================================
// matScore — the ONE CLM density consumer (engine-concepts §4 / the
// measure-lowering unification Phase 2-3). Feed a clm node's inputs
// (clm.feedInputs), score its body via the worker's logDensityN, and
// apply the marginal reduce when the node declares one. Collapses the
// bespoke refArrays plumbing that matBayesupdate / matLogdensityof /
// matBroadcastLogdensity each carried (and drifted). Returns the raw
// worker reply (per-atom log-densities in reply.samples) for reduce=null;
// callers that need the reduced scalar pass through `applyReduce`.
// =====================================================================

// Shared-ancestor marginal (spec §06 "Density of composed measures", verbatim
// from flatppl-design 52df5de: "A `joint` with shared ancestry reduces as its
// equivalent record law; a singular joint has no density and the query is
// refused"). The same section's rule for evaluating a marginal integral — "an
// engine evaluates it in closed form, or by enumeration of a discrete latent,
// and otherwise reports a static error" — is stated there of `kchain`, and
// reaches this construct only as an analogy.
//
// Nothing normative forces exact-or-refuse here: flatppl-design#72 was closed
// unmerged and the owner's 2026-08-06 call leaves the evaluation method unruled
// for now (flatppl-dev/decisions-log.md), so an MC marginal would be conformant.
// A shared scalar can also use deterministic integration of the conditional
// product against its prior, just like evidence for the same observations. The
// outcomes clm's lowering declares are answered HERE rather than by asking the
// worker for per-atom scores: an `analytic-gaussian` reduce is evaluated in closed
// form at the observed point, an `analytic-mixture` reduce logsumexps the
// mass-weighted blocks of an enumerated finite discrete ancestor (deterministic,
// not MC), and a `refuse` reduce throws.
//
// The rest of the path is untouched by this: §06's structural-reduction
// contract ("`logdensityof` reduces structurally to the densities of its
// operands, terminating at the per-kernel primitive `builtin_logdensityof`")
// is what keeps bayesupdate / weighted / logweighted scoring a pure sum, so
// neither this function nor `applyReduce` may interpose on a node without a
// marginal reduce.
function _analyticMarginalReply(node: any, ctx: any, opts: any): any {
  if (node.densityRefusal) throw new Error('density: ' + node.densityRefusal);
  const r = node.reduce;
  if (!r || r.kind !== 'marginal') return null;
  if (r.method === 'refuse') {
    if (r.chain) throw new Error('density: kchain requires a closed form or finite '
      + 'discrete enumeration (spec §06); ' + r.reason);
    throw new Error('density: the measure marginalises the stochastic ancestor(s) '
      + r.marginalize.join(', ') + ', and this engine has no exact answer for it '
      + 'here: ' + r.reason);
  }
  if (r.checks) {
    const sampler = require('./sampler.ts');
    const env = Object.fromEntries(ctx.fixedValues);
    for (const { name, source } of node.inputs) {
      if (source.kind !== 'explicit') continue;
      env[name] = source.value;
      if (source.localAlias) env[source.localAlias] = source.value;
    }
    for (const check of r.checks) sampler.evaluateExpr(check, env);
  }
  const reply = (logp: number) => ({
    samples: new Float64Array((ctx.sampleCount | 0) || 1).fill(logp + (r.logShift || 0)),
  });
  if (r.method === 'scalar-predictive') {
    const point = require('./ir-shared.ts').valueToPlain(opts.observed);
    const logp = scalarLogPredictive(r.marginalize[0], r.prior, ctx, r.law, point);
    if (logp == null) throw engineLimitation('a scalar marginal integral', 'logdensityof', r.law.op);
    return reply(logp);
  }
  if (r.method === 'analytic-enumeration') {
    const density = require('./density.ts');
    const scores = Float64Array.from(r.terms, (term: any) => term.logw
      + density.logDensity(r.body, opts.observed, { ...r.fixed, ...term.env }));
    return reply(empirical.logSumExp(scores));
  }
  if (r.method !== 'analytic-gaussian' && r.method !== 'analytic-mixture'
      && r.method !== 'analytic-exponential-variance') return null;
  const lg = require('./linear-gaussian.ts');
  const logp = r.method === 'analytic-exponential-variance'
    ? lg.scoreExponentialVariance(r.variance, opts.observed) : lg.scoreGaussianMarginal(r.gaussian, opts.observed);
  return reply(logp);
}

function matScore(node: any, ctx: any, opts?: any): Promise<any> {
  opts = opts || {};
  if (node.repeated) {
    // Each iid coordinate integrates its own law. Integrating the whole
    // product would turn independent ancestors into one shared ancestor.
    const { dims, node: inner } = node.repeated;
    const count = dims.reduce((a: number, b: number) => a * b, 1);
    const values = require('./value.ts');
    let point = opts.observed;
    const shape = point?.__table__ ? [point.nrows]
      : isValue(point) ? point.shape : [point?.length];
    if (dims.some((extent: number, axis: number) => shape[axis] !== extent)) {
      return Promise.reject(new Error('density: iid observation shape does not match its size'));
    }
    if (isValue(point) && dims.length > 1) {
      const dense = values._logicalDense(point);
      point = values.batchOf({ ...dense, shape: [count, ...dense.shape.slice(dims.length)] }, []);
    }
    return Promise.all(Array.from({ length: count }, (_, i) => {
      const observed = point?.__table__ ? values.tableRow(point, i)
        : isValue(point) ? values._sliceRow(point, i) : point[i];
      return matScore(inner, ctx, { ...opts, observed })
        .then(reply => applyReduce(reply, inner).samples);
    })).then(columns => {
      const samples = new Float64Array((ctx.sampleCount | 0) || 1);
      for (const column of columns) {
        for (let i = 0; i < samples.length; i++) samples[i] += column[i];
      }
      return { samples };
    });
  }
  if (node.factors) {
    const point = isValue(opts.observed)
      ? require('./value.ts')._logicalDense(opts.observed).data : opts.observed;
    const scores = node.factors.map((factor: any) => {
      const s = factor.selection;
      const observed = s.field !== undefined ? point[s.field]
        : s.scalar ? point[s.offset] : point.slice(s.offset, s.offset + s.size);
      return matScore(factor.node, ctx, { ...opts, observed })
        .then(reply => applyReduce(reply, factor.node).samples);
    });
    return Promise.all(scores).then(columns => {
      const samples = new Float64Array((ctx.sampleCount | 0) || 1);
      for (const column of columns) {
        for (let i = 0; i < samples.length; i++) samples[i] += column[i];
      }
      return { samples };
    });
  }
  let analytic: any = null;
  try { analytic = _analyticMarginalReply(node, ctx, opts); }
  catch (e) { return Promise.reject(e); }
  if (analytic) return Promise.resolve(analytic);
  // Normalize-mass specs (audit M3) resolve on every matScore path
  // including bayesupdate: the resolution is a pure correctness fix
  // (−log Z literalised from the inner measure's tracked logTotalmass),
  // and walkNormalize refuses an unresolved spec loudly. node.body is
  // freshly built per lowerMeasure call (no cache), so the in-place
  // resolution is safe (mutation hazard — plan critique).
  // A measure body may call standard-module functions (e.g. the
  // `hepphys.interp_*` systematics in a HistFactory expected-rate); the
  // worker resolves `(call target={ns,…})` through `env.__moduleRegistry`,
  // so thread it (idempotent) before scoring.
  const bodyP = pushModuleRegistry(ctx).then(() => resolveNormalizeMasses(node.body, ctx));
  return bodyP.then((body: any) =>
    clm.feedInputs(node, ctx).then((fed: any) => {
      // extraRefArrays carries columns the declared inputs can't source via a
      // plain getMeasure — the N-ary kchain retained-history variates s_i,
      // materialised from node.marginalHistoryBody (matLogdensityof). They
      // override the fed entries.
      const refArrays = opts.extraRefArrays
        ? Object.assign({}, fed.refArrays, opts.extraRefArrays)
        : fed.refArrays;
      // Phase-6 unfed-boundary throw (plan critique F): the worker cannot
      // distinguish a shared ref from an unfed boundary, so verify HERE —
      // after the overlay merge — that every body-referenced boundary input
      // has a fed column. Without this, a feed gap either dies cryptically
      // in the worker or silently reads the stale session env (audit H4).
      clm.assertFedCoverage(node, refArrays, 'matScore');
      return pushFixedEnv(ctx, fed.fixedEnv).then(() => ctx.sendWorker({
        type: 'logDensityN',
        ir: body,
        count: ctx.sampleCount,
        refArrays,
        observed: opts.observed,
        tally: 'clamped',
        // body carries an mcmarginal recipe ⇒ thread the MC marginalisation
        // count + common-random-number seed.
        ...(node.mc ? mcDensityOpts(ctx) : {}),
      }));
    }));
}

// Apply a clm node's marginal reduction to the worker's per-atom log-densities:
// logsumexp_i − log N (engine-concepts §6). Broadcasts the scalar marginal back
// across N so the result is a plain scalar measure. reduce=null ⇒ pass through.
function applyReduce(reply: any, node: any): any {
  // Surface a worker-side density failure loudly instead of dereferencing a
  // missing `samples` (which masked the real error as a cryptic
  // "Cannot read properties of undefined (reading 'length')").
  if (reply && reply.type === 'error') {
    throw new Error('density: worker failed scoring likelihood body: '
      + (reply.message || 'unknown worker error'));
  }
  const perAtom = reply.samples;
  if (!node.reduce || node.reduce.kind !== 'marginal') {
    return scalarMeasureN(perAtom, {
      logWeights: null, logTotalmass: 0, n_eff: perAtom.length,
    });
  }
  // An analytic marginal (the shared-ancestor closed form) already carries the
  // reduced scalar in every atom — there is nothing to average, and averaging
  // it would be the MC estimator this reduce exists to avoid.
  if (node.reduce.method !== 'logsumexp-logN') {
    return scalarMeasureN(perAtom, { logWeights: null, logTotalmass: 0, n_eff: 1 });
  }
  const margLogp = empirical.logSumExp(perAtom) - Math.log(perAtom.length);
  const out = new Float64Array(perAtom.length);
  out.fill(margLogp);
  return scalarMeasureN(out, { logWeights: null, logTotalmass: 0, n_eff: 1 });
}

// Derive runNested's {useRegion, region} from the viewer's single-field
// regionMetric contract ('off' | 'whitened' | 'identity' | 'cluster' — see
// types.d.ts Ctx.inferenceOpts and mlfriends.ts's header comment for the
// per-metric tradeoffs). 'off' (region-free) is the default. Back-compat: if
// o.regionMetric is undefined (a direct runNested caller / older saved state
// that predates this field), fall back to the raw o.useRegion/o.region pair
// that mat-density.ts passed straight through before this field existed.
function deriveRegionOpts(o: any): { useRegion: boolean; region: any } {
  if (o && o.regionMetric != null) {
    const metric = o.regionMetric;
    return {
      useRegion: metric !== 'off',
      region: metric === 'off' ? undefined : { metric },
    };
  }
  return { useRegion: !!(o && o.useRegion === true), region: o ? o.region : undefined };
}

// =====================================================================
// Bayesupdate — reweight prior atoms by per-atom log-likelihood
// =====================================================================

function matBayesupdate(d: DerivationBayesupdate, ctx: any): Promise<any> {
  const backend = (ctx.inferenceOpts && ctx.inferenceOpts.backend) || 'is';
  if (require('./gradient-inference.ts').GRADIENT_METHODS.includes(backend)) {
    return Promise.reject(new Error(`Backend '${backend}' requires a prepared continuous inference target.`));
  }
  if (backend === 'mh' || backend === 'ram' || backend === 'slice' || backend === 'emcee' || backend === 'amis' || backend === 'smc' || backend === 'elliptical-slice-sampler' || backend === 'nested' || backend === 'demcz') {
    const adapted = require('./relabel-prior.ts').adaptRelabelledPrior(d, ctx);
    if (adapted) {
      const result = matBayesupdate(adapted.derivation, adapted.ctx);
      return ctx.serveScores ? result : result.then(adapted.restore);
    }
    const MV              = require('./model-view.ts');
    const driver          = require('./mcmc-driver.ts');
    const { mhKernel }         = require('./mh-kernel.ts');
    const { makeEmceeKernel }  = require('./emcee-kernel.ts');
    const { makeEllipticalSliceKernel } = require('./elliptical-slice-kernel.ts');
    const { makeRamKernel } = require('./ram-kernel.ts');
    const { makeSliceKernel } = require('./slice-kernel.ts');
    const { makeDemczKernel } = require('./demcz-kernel.ts');
    // Use the new async vector-aware ModelView (wires mcmc-density.ts scorer).
    return MV.buildModelViewFromCtx(ctx, d).then(async (mv: any) => {
      if (ctx.serveScores) return ctx.serveScores(mv);
      const o = ctx.inferenceOpts || {};
      if (ctx.scoreBatch && (backend === 'amis' || backend === 'smc')) {
        const local = mv.logPriorLikBatch;
        mv.logPriorLikBatch = (points: Float64Array[], reject?: (err: unknown) => void) =>
          ctx.scoreBatch(points, (xs: Float64Array[]) => local(xs, reject));
      }

      // post: { drawsByName (per-coord, length nDraws), diagnostics }. MCMC
      // backends collect equal-weight chains; AMIS produces weighted IS samples
      // re-expressed as the same per-coordinate constrained draws so the output
      // reshape below is shared. Runs keep the sampler's original row
      // order and weights. The usual materialiser still requests a fixed
      // count for downstream operations with aligned sample axes.
      let post: any, nDraws: number, idx: Int32Array;
      let logWeights: Float64Array | null = null;
      const total0 = o.retainDraws ? 0 : (ctx.sampleCount | 0);
      function weightedIndices(lw: Float64Array, weights: Float64Array) {
        if (o.retainDraws) {
          logWeights = lw;
          return Int32Array.from({ length: nDraws }, (_, i) => i);
        }
        const total = total0 > 0 ? total0 : nDraws;
        const indices = new Int32Array(total);
        let c = weights[0], j = 0;
        for (let i = 0; i < total; i++) {
          const u = (i + 0.5) / total;
          while (u > c && j < nDraws - 1) { j++; c += weights[j]; }
          indices[i] = j;
        }
        return indices;
      }

      const onProgress = typeof ctx.onProgress === 'function' ? ctx.onProgress : null;
      const conditional = mv.hasDiscrete ? require('./mixed-posterior.ts').conditionalRandom(o.seed ?? 0) : undefined;
      if (backend === 'amis') {
        const { amisSample } = require('./amis-sample.ts');
        const res = await amisSample(mv, Object.assign({}, o, { onProgress }));
        nDraws = res.samples.length;
        // Per-coordinate constrained draws from the unconstrained samples.
        const drawsByName: Record<string, Float64Array> = {};
        for (let d2 = 0; d2 < mv.names.length; d2++) drawsByName[mv.names[d2]] = new Float64Array(nDraws);
        for (let a = 0; a < nDraws; a++) {
          const flat = mv.constrainAll(res.samples[a], conditional, res.logW[a] === -Infinity);
          for (let d2 = 0; d2 < mv.names.length; d2++) drawsByName[mv.names[d2]][a] = flat[mv.names[d2]];
        }
        // Self-normalised weights + Kish ESS = (Σw)² / Σw² = 1 / Σ w̄².
        const lw = res.logW; let mx = -Infinity;
        for (let i = 0; i < nDraws; i++) if (lw[i] > mx) mx = lw[i];
        let sw = 0; for (let i = 0; i < nDraws; i++) sw += Math.exp(lw[i] - mx);
        const wbar = new Float64Array(nDraws); let sumSq = 0;
        for (let i = 0; i < nDraws; i++) { wbar[i] = Math.exp(lw[i] - mx) / sw; sumSq += wbar[i] * wbar[i]; }
        const ess = sumSq > 0 ? 1 / sumSq : 0;
        idx = weightedIndices(lw, wbar);
        const perParam: Record<string, any> = {};
        for (let d2 = 0; d2 < mv.names.length; d2++) perParam[mv.names[d2]] = { rHat: NaN, essBulk: ess };
        // Log-evidence: AMIS's logW = logπ̃(x) − log q_mix(x) are RAW importance
        // weights. Report the log of their arithmetic mean for the evidence
        // readout; neither taking logs nor adaptive reuse guarantees unbiasedness.
        const amisLogZ = empirical.logSumExp(lw) - Math.log(nDraws);
        post = { drawsByName, diagnostics: { method: 'amis', ess, essFrac: ess / nDraws, K: res.K, nSamples: nDraws, logZ: amisLogZ, perParam } };
        if (res.parameterRejections) post.diagnostics.parameterRejections = res.parameterRejections;
      } else if (backend === 'smc') {
        const { smcSample } = require('./smc-sample.ts');
        const res = await smcSample(mv, Object.assign({}, o, { onProgress }));
        nDraws = res.samples.length;
        // SMC's final particles are EQUAL weight (already resampled), so build
        // per-coordinate draws and resample uniformly (like MH/emcee).
        const drawsByName: Record<string, Float64Array> = {};
        for (let d2 = 0; d2 < mv.names.length; d2++) drawsByName[mv.names[d2]] = new Float64Array(nDraws);
        for (let a = 0; a < nDraws; a++) {
          const flat = mv.constrainAll(res.samples[a], conditional);
          for (let d2 = 0; d2 < mv.names.length; d2++) drawsByName[mv.names[d2]][a] = flat[mv.names[d2]];
        }
        const total = total0 > 0 ? total0 : nDraws;
        idx = new Int32Array(total);
        for (let i = 0; i < total; i++) idx[i] = Math.floor((i * nDraws) / total) % nDraws;
        post = { drawsByName, diagnostics: { method: 'smc', logZ: res.logZ, rungs: res.rungs, acceptRate: res.acceptRate, nSamples: nDraws } };
      } else if (backend === 'nested') {
        const { buildPriorTransform } = require('./prior-transform.ts');
        const { runNested } = require('./nested-sample.ts');
        const pt = buildPriorTransform(ctx, d, !!mv.restoreNested);
        // seeded LCG so a run is reproducible (matches AMIS/SMC determinism expectations)
        let sState = ((o.seed ?? 1) >>> 0) || 1;
        const prng = () => { sState = (1103515245 * sState + 12345) >>> 0; return sState / 4294967296; };
        // Default sliceSweeps 2 (nested-sample.ts's own internal default is 5):
        // region-free slice is the default replacement step now (region is
        // opt-in), and 2 sweeps roughly halves the per-replacement eval cost
        // while the closed-form Gaussian evidence test still passes.
        // useRegion/region: opt-in region-based constrained draws (mlfriends.ts),
        // derived from the single-field regionMetric contract the viewer's gear
        // panel exposes ('off' = region-free default) — see deriveRegionOpts.
        const { useRegion, region } = deriveRegionOpts(o);
        const res = runNested(pt.transform, pt.dim, mv.likOf,
          { nLive: o.nLive || 400, dlogz: o.dlogz ?? 0.5, sliceSweeps: o.sliceSweeps != null ? o.sliceSweeps : 2, prng, onProgress,
            useRegion, region, rebuild: o.rebuild, regionTries: o.regionTries });
        nDraws = res.samples.length;
        // θ-space scorer records → per-coordinate draws (nested samples are already
        // CONSTRAINED, so read fields directly — no mv.constrainAll).
        const drawsByName: Record<string, Float64Array> = {};
        for (let li = 0; li < mv.latentNames.length; li++) {
          const nm = mv.latentNames[li], shp = mv.latentShapes[li];
          if (shp.kind === 'scalar') drawsByName[nm] = new Float64Array(nDraws);
          else for (let j = 0; j < shp.dims[0]; j++) drawsByName[`${nm}[${j}]`] = new Float64Array(nDraws);
        }
        for (let a = 0; a < nDraws; a++) {
          const rec = mv.restoreNested
            ? mv.restoreNested(res.samples[a], conditional, res.logWeights[a] === -Infinity)
            : res.samples[a];
          for (let li = 0; li < mv.latentNames.length; li++) {
            const nm = mv.latentNames[li], shp = mv.latentShapes[li];
            if (shp.kind === 'scalar') { drawsByName[nm][a] = +rec[nm]; }
            else { const v: any = rec[nm]; for (let j = 0; j < shp.dims[0]; j++) drawsByName[`${nm}[${j}]`][a] = +v[j]; }
          }
        }
        // Weighted systematic resample over normalized exp(logWeights) (AMIS pattern).
        const lw = res.logWeights; let mx = -Infinity;
        for (let i = 0; i < nDraws; i++) if (lw[i] > mx) mx = lw[i];
        let sw = 0; for (let i = 0; i < nDraws; i++) sw += Math.exp(lw[i] - mx);
        const wbar = new Float64Array(nDraws); let sumSq = 0;
        for (let i = 0; i < nDraws; i++) { wbar[i] = Math.exp(lw[i] - mx) / sw; sumSq += wbar[i] * wbar[i]; }
        const ess = sumSq > 0 ? 1 / sumSq : 0;
        idx = weightedIndices(lw, wbar);
        const perParam: Record<string, any> = {};
        for (let d2 = 0; d2 < mv.names.length; d2++) perParam[mv.names[d2]] = { rHat: NaN, essBulk: ess };
        post = { drawsByName, diagnostics: { method: 'nested', logZ: res.logZ, logZerr: res.logZerr, nLive: res.nLive, efficiency: res.efficiency, ess, nSamples: nDraws, perParam } };
      } else {
        const isEss = backend === 'elliptical-slice-sampler';
        const kernel = backend === 'emcee' ? makeEmceeKernel(o.a)
          : backend === 'demcz' ? makeDemczKernel(o)
          : backend === 'ram' ? makeRamKernel()
          : backend === 'slice' ? makeSliceKernel()
          : isEss ? makeEllipticalSliceKernel() : mhKernel;
        // The viewer keeps chains=4 while walkers=null explicitly selects
        // automatic ensemble sizing. Only absent walkers uses the chains alias.
        const nWalkers = backend === 'emcee' || backend === 'demcz'
          ? (o.walkers === null ? undefined : o.walkers ?? o.chains)
          : o.walkers ?? o.chains ?? 4;
        post = await driver.runMcmc(mv, kernel, {
          scoreBatch: ctx.scoreBatch,
          nWalkers, warmup: o.warmup ?? 1000, draws: o.draws ?? 1000, seed: (o.seed ?? 0), a: o.a, essMaxShrink: o.essMaxShrink, onProgress,
          ...(isEss && { essMean: o.essMean, essCovariance: o.essCovariance }),
          ...((backend === 'mh' || backend === 'ram') && { proposalScale: o.proposalScale,
            proposalAcceptance: o.proposalAcceptance, proposalCovariance: o.proposalCovariance }),
          // Freeze-then-parallel (mh across a worker pool): `initAdapt` (a frozen
          // {L,scale} from a single warmup worker) + `initPositions` (that chain's
          // warmed start) make this a fixed-proposal sampling run — no re-adaptation
          // — so full-length independent chains run on separate workers. Undefined
          // on a normal single-phase run, leaving behaviour unchanged.
          initPositions: o.initPositions, initAdapt: o.initAdapt,
          deferDiagnostics: ctx.poolChainDiagnostics,
        });
        // Warmup phase of a freeze-then-parallel run: surface the adapted proposal
        // ({L,scale}, from this ONE worker's full sequential warmup — the exact old
        // proposal, not a pooled one) and the warmed end positions, so the sampling
        // phase can distribute the chains under that frozen proposal. The measure
        // itself is discarded in this phase.
        if (o.mcmcPhase === 'warmup') {
          const a = post.adaptState || {};
          const frozen = isEss
            ? { mu_ref: a.mu_ref, L_ref: a.L_ref, logDet: a.logDet, mode: a.mode }
            : { L: a.L, scale: a.scale };
          post.diagnostics.warmup = { ...frozen, endPositions: post.endPositions };
        }
        // post.diagnostics is { acceptRate, perParam:{name:{rHat,essBulk}} } — attach as-is.
        nDraws = post.drawsByName[mv.names[0]].length;
        // Record the TRUE draw count so the viewer shows it rather than the
        // sampleCount the output is resampled to for plotting.
        post.diagnostics.nSamples = nDraws;
        const exact = mv.hasDiscrete && !mv.dim;
        if (exact) {
          post.diagnostics.method = 'enumeration';
          delete post.diagnostics.acceptRate;
        } else if (backend === 'ram') post.diagnostics.method = 'ram';
        // Sampling phase distributes full-length chains across the pool; ship the
        // raw per-chain draws so split-R̂ / bulk-ESS are computed ONCE over ALL
        // chains globally (a worker holding a subset can't pool them itself). The
        // ensemble backend (emcee) pools independent ensembles and doesn't need it.
        if (backend !== 'emcee' && backend !== 'demcz') post.diagnostics.rawChains = post.walkers;
        const total = total0 > 0 ? total0 : nDraws;
        idx = new Int32Array(total);
        for (let i = 0; i < total; i++) idx[i] = Math.floor((i * nDraws) / total) % nDraws;
        if (isEss && !exact) {
          // Elliptical slice is near-rejection-free; the driver's acceptRate is
          // really (sweeps·N)/(shrink evals) = 1/mean-shrinks-per-step. Re-tag.
          const ar = post.diagnostics.acceptRate;
          post.diagnostics.method = 'ess-slice';
          post.diagnostics.mode = post.adaptState.mode;
          post.diagnostics.meanShrinks = (ar > 0) ? 1 / ar : NaN;
        }
        if (backend === 'slice' && !exact) post.diagnostics.method = 'slice';
      }
      const total = idx.length;
      if (o.retainDraws) {
        post.diagnostics.retained = true;
        if (post.walkers) post.diagnostics.chainCount = post.walkers[mv.names[0]].length;
      }

      // Reconstruct the draw scorer-point at atom `a` (group vector coords).
      const drawPtAt = (a: number) => {
        const pt: any = {};
        for (let li = 0; li < mv.latentNames.length; li++) {
          const nm = mv.latentNames[li], shp = mv.latentShapes[li];
          if (shp.complex) {
            pt[nm] = mv.complexScorerValue(nm, (name: string) => post.drawsByName[name][a]);
          } else if (shp.kind === 'scalar') {
            pt[nm] = post.drawsByName[nm][a];
          } else {
            const dd = shp.dims[0]; const v = new Float64Array(dd);
            for (let j = 0; j < dd; j++) v[j] = post.drawsByName[`${nm}[${j}]`][a];
            pt[nm] = v;
          }
        }
        return mv.restoreRecords(pt);
      };

      // Output = the PRIOR RECORD's fields, evaluated from the sampled draws —
      // identical field names/shapes to the IS posterior (drop-in). The fields
      // may be draws (alpha, beta, mu, tau, theta) OR deterministic transforms
      // of draws (sigma = sqrt(sigma2)); evaluateDerivedBindings yields all of
      // them in one env per atom. Read field names from the prior's type: an
      // improper prior has a schema even though it has no prior samples.
      const mcmcDensity = require('./mcmc-density.ts');
      const domain = ctx.bindings.get(d.from)?.inferredType?.domain;
      const structure = domain
        ? Promise.resolve(domain.kind === 'record' ? { fields: domain.fields } : null)
        : ctx.getMeasure(d.from);
      return Promise.resolve(structure).then((parent: any) => {
        const buildScalar = (stream: Float64Array) => {
          const out = new Float64Array(total);
          for (let i = 0; i < total; i++) out[i] = stream[idx[i]];
          return scalarMeasureN(out, { logWeights: null, logTotalmass: 0, n_eff: nDraws });
        };
        const buildArray = (flat: Float64Array, dlen: number, dims = [dlen]) => {
          const s = new Float64Array(total * dlen);
          for (let i = 0; i < total; i++) {
            const a = idx[i];
            for (let j = 0; j < dlen; j++) s[i * dlen + j] = flat[a * dlen + j];
          }
          const am = empirical.arrayMeasure(s, dims, null);
          am.logTotalmass = 0; am.n_eff = nDraws;
          return am;
        };
        const buildComplex = (name: string, shape: any) => {
          const width = shape.kind === 'scalar' ? 1 : shape.dims[0];
          const re = new Float64Array(total * width), im = new Float64Array(total * width);
          for (let j = 0; j < width; j++) {
            const real = post.drawsByName[`${name}[${2 * j}]`];
            const imag = post.drawsByName[`${name}[${2 * j + 1}]`];
            for (let i = 0; i < total; i++) {
              re[i * width + j] = real[idx[i]];
              im[i * width + j] = imag[idx[i]];
            }
          }
          return measureFromValue(complexValue(re, im, [total, ...(shape.atomShape || [])]),
            { logWeights: null, logTotalmass: 0, n_eff: nDraws });
        };

        if (parent && parent.fields) {
          // Build each prior-record field, resampled to `total`. A field that IS
          // a latent (mu, tau, theta) is read DIRECTLY from the sampled draws —
          // no per-atom evaluation. Only genuinely-derived fields (e.g.
          // sigma = sqrt(sigma2)) need the env, and then we evaluate ONLY those,
          // and only over the unique resampled atoms — not all nDraws × every
          // binding (the per-atom buildEnv that made this O(nDraws) interpreted).
          const outputSources: Record<string, string> | undefined =
            d.outputSources ?? require('./model-spec.ts').priorFieldSources(d, ctx);
          const fieldNames = outputSources ? [...new Set(Object.values(outputSources))] : Object.keys(parent.fields);
          const latentShape: Record<string, any> = {};
          for (let li = 0; li < mv.latentNames.length; li++) latentShape[mv.latentNames[li]] = mv.latentShapes[li];
          const fields: any = {};
          const derivedFields: string[] = [];
          function buildField(fn: string): any {
            const labels = mv.recordFields.get(fn);
            if (labels) return empirical.recordMeasure(Object.fromEntries(labels.map((label: string) =>
              [label, buildField(fn + '.' + label)])), null);
            const shp = latentShape[fn];
            if (shp.complex) return buildComplex(fn, shp);
            if (shp.kind === 'scalar') return buildScalar(post.drawsByName[fn]);
            const dlen = shp.dims[0];
            const flat = new Float64Array(nDraws * dlen);
            for (let a = 0; a < nDraws; a++) for (let j = 0; j < dlen; j++) flat[a * dlen + j] = post.drawsByName[`${fn}[${j}]`][a];
            return buildArray(flat, dlen, shp.atomShape);
          }
          for (const fn of fieldNames) {
            if (latentShape[fn] || mv.recordFields.has(fn)) fields[fn] = buildField(fn);
            else derivedFields.push(fn);
          }
          if (derivedFields.length > 0) {
            // Evaluate derived fields only at the atoms the resample actually
            // selects (deduped), then scatter back through `idx`.
            const uniq: number[] = []; const seen = new Int32Array(nDraws).fill(0);
            for (let i = 0; i < total; i++) { const a = idx[i]; if (!seen[a]) { seen[a] = 1; uniq.push(a); } }
            const acc: any = {};
            const evaluate = mcmcDensity.derivedEvaluator(ctx, derivedFields);
            for (const a of uniq) {
              const env = evaluate(drawPtAt(a));
              for (const fn of derivedFields) {
                if (!(fn in env)) throw new Error(mcmcDensity.derivedFieldFailure(env, fn));
                const v = env[fn];
                if (!(fn in acc)) acc[fn] = (typeof v === 'number')
                  ? { scalar: new Float64Array(nDraws) }
                  : { vec: new Float64Array(nDraws * ((v && v.length) || 1)), d: (v && v.length) || 1 };
                const e = acc[fn];
                if (e.scalar) { e.scalar[a] = (typeof v === 'number') ? v : NaN; }
                else { for (let j = 0; j < e.d; j++) e.vec[a * e.d + j] = (v && v[j] != null) ? +v[j] : NaN; }
              }
            }
            for (const fn of derivedFields) {
              const e = acc[fn];
              fields[fn] = e.scalar ? buildScalar(e.scalar) : buildArray(e.vec, e.d);
            }
          }
          // Carry the sampler diagnostics onto BOTH the record measure and each
          // field measure: the viewer renders a single field on its own (e.g.
          // gamma-reparam's derived scalar), and without this the field has no
          // diagnostics.nSamples, so the count label falls back to the resampled
          // atom count (~10^5) instead of the true draw count.
          for (const fn in fields) {
            if (fields[fn] && typeof fields[fn] === 'object') fields[fn].diagnostics = post.diagnostics;
          }
          const publicFields = outputSources ? Object.fromEntries(Object.keys(outputSources)
            .map(label => [label, fields[outputSources[label]]])) : fields;
          // Pooled workers compute diagnostics from the raw chains. Use
          // the same public field names there and on a single worker.
          if (outputSources) {
            const labels = new Map(Object.entries(outputSources).map(([label, source]) => [source, label]));
            for (const key of ['rawChains', 'perParam']) {
              const columns = post.diagnostics[key];
              if (columns) post.diagnostics[key] = Object.fromEntries(Object.entries(columns).map(([name, value]) => {
                const source = name.split('[', 1)[0];
                return [(labels.get(source) ?? source) + name.slice(source.length), value];
              }));
            }
          }
          const recM = empirical.recordMeasure(publicFields, logWeights);
          recM.diagnostics = post.diagnostics;
          if (post.diagnostics && post.diagnostics.method === 'nested') recM.logTotalmass = post.diagnostics.logZ;
          return recM;
        }

        // Non-record (single scalar/array latent) prior: the sole draw is the
        // measure. Scalar → scalar measure; vector → array measure.
        const nm = mv.latentNames[0], shp = mv.latentShapes[0];
        let m: any;
        if (shp.complex) {
          m = buildComplex(nm, shp);
        } else if (shp.kind === 'scalar') {
          m = buildScalar(post.drawsByName[nm]);
        } else {
          const dlen = shp.dims[0];
          const flat = new Float64Array(nDraws * dlen);
          for (let a = 0; a < nDraws; a++) {
            for (let j = 0; j < dlen; j++) flat[a * dlen + j] = post.drawsByName[`${nm}[${j}]`][a];
          }
          m = buildArray(flat, dlen, shp.atomShape);
        }
        m.diagnostics = post.diagnostics;
        if (logWeights) {
          m.logWeights = logWeights;
          m.n_eff = post.diagnostics.ess;
        }
        if (post.diagnostics && post.diagnostics.method === 'nested') m.logTotalmass = post.diagnostics.logZ;
        return m;
      });
    });
  }

  // IS path (default, untouched below).
  // Per spec: posterior = bayesupdate(L, prior), L = likelihoodof(K, obs).
  // For each prior atom θ_i, logw_i = logdensityof(K(θ_i), obs); the atoms
  // are the prior's, logWeights = prior.logWeights + per-i logp.
  //
  // The likelihood body is lowered ONCE to a clm node: lowerMeasure peels +
  // expands, inlines derived value bindings to the boundary inputs (H5/H3) or
  // applies the generative MC form (§06 case-3), and declares the kernel's
  // parametric inputs as boundaries fed from the prior — the spec lowering
  // (bayesupdate(L,prior) makes the prior's variate the kernel's parametric
  // input) instead of re-materialising a like-named binding via getMeasure
  // (the boundary-conflation bug, audit §3 / H1/H6). matScore + clm.feedInputs
  // own the feeding; this function keeps only the reweighting.
  //
  // A `joint_likelihood` L carries its terms in `subs` instead of one body. A
  // joint is the product of independent terms (spec §06 "Combining
  // likelihoods"), so each term lowers and scores on its own and the per-atom
  // log-weight is the SUM. One term is the ordinary case, expressed the same
  // way so there is a single reweighting below.
  // Copy whole terms, so no resolved likelihood field is dropped on the way.
  const terms: any[] = Array.isArray(d.subs) ? d.subs.map((sub: any) => ({ ...sub })) : [d];
  const { samplingLaw, checkSamplingWeights } = require('./normalize-mass.ts');
  const prior = shared.peelAliasNormalize(d.from, ctx.derivations).terminal;
  if (prior?.kind === 'record') {
    for (const field of Object.values(prior.fields) as string[]) {
      const { name, terminal } = shared.peelAliasNormalize(field, ctx.derivations);
      if (terminal?.kind === 'weighted') checkSamplingWeights(orchestrator.expandMeasure(name, ctx), ctx);
    }
  }
  const scores = terms.map((t: any) => {
    const node = clm.lowerMeasure(t.bodyIR || t.bodyName, ctx,
      { derivation: Object.assign({}, d, t), density: true });
    /* c8 ignore start */
    // lowerMeasure returning null is refused earlier by the cascade-prune
    // (derivationRefsValid), so a classified bayesupdate always lowers. Kept
    // as a refuse-don't-mislower guard.
    if (!node) {
      throw new Error('bayesupdate: cannot expand body into measure IR');
    }
    /* c8 ignore stop */
    checkSamplingWeights(node.body, ctx, (name: string) => {
      const source = node.inputs.find((i: any) => i.name === name)?.source;
      if (source?.kind !== 'boundary') return;
      const field = prior?.fields?.[source.field];
      if (field) return samplingLaw(field, ctx);
    });
    const observed = orchestrator.resolveIRToValue(t.obsIR, ctx.bindings, ctx.fixedValues, true);
    return matScore(node, ctx, { observed });
  });
  return Promise.all([
    Promise.resolve(ctx.getMeasure(d.from)),
    Promise.all(scores),
  ]).then(([parent, replies]: any[]) => {
    const N = measureN(parent);
    const existingLW = parent.logWeights;
    const uniformLW = -Math.log(N);
    const newLW = new Float64Array(N);
    // The summed likelihood is kept as its own array so the posterior's weights
    // can be registered as the prior's weighting events PLUS this one (spec §06
    // `bayesupdate(L, prior) = logweighted(fn(logdensityof(L, _)), prior)`).
    // Without it a later `record` over both the posterior and the prior latents
    // behind it counts the prior's tilt twice.
    const logpDelta = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      let logp = 0;
      for (const reply of replies) {
        const s = reply.samples;
        // A term materialised at N=1 broadcasts its single value across atoms.
        logp += s[s.length === 1 ? 0 : i];
      }
      logpDelta[i] = logp;
      const base = existingLW ? existingLW[i] : uniformLW;
      newLW[i] = base + logp;
    }
    lineage.register(newLW, (existingLW
      ? lineage.lineageOf(existingLW).events
      : [lineage.newEvent(null, uniformLW, true)]
    ).concat([lineage.newEvent(logpDelta, 0)]));
    const lTM = empirical.logSumExp(newLW);
    const nEff = empirical.effectiveSampleSize({ samples: parent.samples || new Float64Array(N), logWeights: newLW });
    // IS log-evidence: with prior atoms and logWeights = priorLW + logp, the
    // total mass logsumexp(newLW) IS the log marginal likelihood estimate — the
    // viewer surfaces it via the "total mass" badge (a weighted measure carries
    // its evidence on logTotalmass). No diagnostics object here: the weighted IS
    // measure keeps its PSIS-k̂ / ESS readout, unlike the equal-weight
    // MCMC/AMIS/SMC outputs that report a `diagnostics.method` instead.
    if (parent.fields) {
      return Object.assign(
        empirical.recordMeasure(parent.fields, newLW),
        { logTotalmass: lTM, n_eff: nEff },
      );
    }
    return scalarMeasureN(parent.samples, {
      logWeights: newLW,
      logTotalmass: lTM,
      n_eff: nEff,
    });
  });
}

// =====================================================================
// Standalone likelihood density — pdf(κ(θ), obs) (spec §06, audit H2)
// =====================================================================

function matLikelihoodDensity(d: any, ctx: any) {
  // logdensityof(L, θ) with L = likelihoodof(K, obs): score the kernel at
  // the GIVEN θ against the FIXED obs. The body is lowered ONCE via the
  // same lowerMeasure call matBayesupdate uses (derived value bindings
  // inline down to the kernel's parametric inputs, H5/H3; a generative
  // body takes the MC-marginal form), but the parametric inputs are fed
  // EXPLICITLY from θ (opts.boundaries → feedInputs' explicit path —
  // an atom-independent value broadcast across N) instead of from a
  // prior's atoms. Result is a per-atom scalar (constant across atoms,
  // matching the matTotalmass broadcast convention).
  const theta = orchestrator.resolveIRToValue(d.pointIR, ctx.bindings, ctx.fixedValues, true);
  if (theta == null) {
    return Promise.reject(new Error(
      'logdensityof(L, θ): cannot resolve θ to a concrete value'));
  }
  // Map θ onto the kernel's parametric inputs by field name.
  const kwargs: string[] = d.paramKwargs || [];
  const boundaries: Record<string, any> = {};
  // Tensor storage has a structural discriminant; `shape` and `data` alone
  // remain legal parameter names in a record θ.
  const isRecord = theta !== null && typeof theta === 'object'
    && !Array.isArray(theta) && !ArrayBuffer.isView(theta) && !isValue(theta);
  // Match a kernel input name to a θ record field BY PUBLIC NAME. When the
  // kernel comes from a `load_module` instance the linker prefixes the input
  // node's name with the instance alias (`model$theta1`, spec §11 internal
  // flat-graph naming), but the module's boundary-input INTERFACE — the names
  // θ is fed by (its own `default_pars`, its prior variate labels, and
  // load-time substitution keywords, spec §04 "Module composition" /
  // sec:functionof) — is the bare module-local name (`theta1`). So prefer an
  // exact field, then fall back to the bare suffix after the last `$` when
  // that public name is unambiguous among the inputs. Returns the θ field name
  // to read, or null if none matches. (#360)
  const publicOf = (k: string): string => {
    const i = k.lastIndexOf('$');
    return i < 0 ? k : k.slice(i + 1);
  };
  const matchField = (k: string): string | null => {
    if (!isRecord) return null;
    if (k in (theta as any)) return k;
    const pub = publicOf(k);
    if (pub === k || !(pub in (theta as any))) return null;
    // Only strip when no OTHER input shares this public name (else ambiguous).
    let shared = 0;
    for (const kk of kwargs) if (publicOf(kk) === pub) shared++;
    return shared === 1 ? pub : null;
  };
  // Spec §06 `likelihoodof`: θ is a record with one field per kernel input, bound by name for any
  // number of inputs (a single input `mu` is evaluated at `record(mu = 1.0)`, not at `1.0`).
  if (!isRecord) {
    return Promise.reject(new Error(
      'logdensityof(L, θ): θ must be a record with one field per likelihood input (kernel inputs: '
      + kwargs.join(', ') + ')'));
  }
  for (const k of kwargs) {
    const field = matchField(k);
    if (field === null) {
      const pub = publicOf(k);
      const hint = pub !== k ? '" (public "' + pub + '")' : '"';
      return Promise.reject(new Error(
        'logdensityof(L, θ): θ must be a record with a "' + k
        + hint + ' field (kernel inputs: ' + kwargs.join(', ') + ')'));
    }
    boundaries[k] = (theta as any)[field];
  }
  const node = clm.lowerMeasure(d.bodyIR || d.bodyName, ctx, { derivation: d, boundaries, density: true });
  if (!node) {
    return Promise.reject(new Error(
      'logdensityof(L, θ): cannot expand the likelihood body into measure IR'));
  }
  // §12 shared-variate product_dist: the body is
  // normalize(logweighted(x -> Σ logdensityof(Mᵢ, x), M0)). The normalizer
  // −log Z = −log ∫ ∏ᵢ gᵢ has no massFrom (it isn't a reweighted ensemble),
  // so resolve it HERE — at the fixed point θ — and rewrite the normalize to a
  // constant logweighted shift, before scoring.
  resolveProductNormalizers(node.body, theta, ctx);
  // normalize(truncate(M, S)): the inline support-restriction normalizer. Per
  // spec §06 truncate carries M(S) as its totalmass and normalize divides by
  // it — but an INLINE normalize(truncate(…)) (the kernel-density Path B body,
  // M's params open as the fed θ) reaches the scorer without a massFrom ref the
  // by-name resolveNormalizeMasses can materialise. −log Z = −log M(S) is a
  // function of θ, so resolve it HERE at the fixed point, the same way the §12
  // product normalizer above does, before scoring.
  resolveTruncateNormalizers(node.body, theta, ctx);
  const observed = orchestrator.resolveIRToValue(d.obsIR, ctx.bindings, ctx.fixedValues, true);
  return matScore(node, ctx, { observed })
    .then((reply: any) => applyReduce(reply, node));
}

// Walk a measure IR and rewrite every inline support-restriction normalizer
// `normalize(truncate(M, interval(lo, hi)))` to the constant shift
// `logweighted(−log Z, truncate(M, …))` evaluated at the point θ, where
// Z = M([lo, hi]) is the base measure's mass over the truncation set. The
// truncate node is kept as the inner (its walkTruncate gates out-of-support
// points to −∞); only the missing −log Z normalization factor is supplied.
function resolveTruncateNormalizers(node: any, theta: any, ctx: any, seen?: any) {
  if (!node || typeof node !== 'object') return;
  seen = seen || new Set();
  if (seen.has(node)) return;
  seen.add(node);
  if (Array.isArray(node)) {
    for (const x of node) resolveTruncateNormalizers(x, theta, ctx, seen);
    return;
  }
  // BPP integrates its intensity's normalize/truncate algebra exactly when
  // resolving bin rates; the generic scalar-density normalizer is not used.
  if (node.kind === 'call' && node.op === 'BinnedPoissonProcess') return;
  if (node.kind === 'call' && node.op === 'normalize'
      && (!node.massFrom || weightedBaseWeightFn(node.args?.[0]?.args?.[0]) != null)
      && Array.isArray(node.args) && node.args.length === 1) {
    const inner = node.args[0];
    if (inner && inner.kind === 'call' && inner.op === 'truncate'
        && Array.isArray(inner.args) && inner.args.length === 2) {
      const logMass = positiveCountLogMassExpr(inner);
      if (logMass != null) {
        node.op = 'logweighted';
        node.args = [{ kind: 'call', op: 'neg', args: [logMass] }, inner];
        node.fromNormalize = true;
        return;
      }
      // parseTruncationBox recognises `interval(...)` (1-D) and the
      // POSITIONAL `cartprod(interval, ...)` (N-D, ≤ TRUNCATE_DIM_CAP axes)
      // — it throws above the cap, throws for the record-form (keyword)
      // cartprod spelling (not yet wired to this consumer), and returns null
      // for any other set shape (a dynamic / named set defers to the by-name
      // materialiser, unchanged).
      const axes = parseTruncationBox(inner.args[1]);
      if (axes) {
        const weightFn = weightedBaseWeightFn(inner.args[0]);
        let logZ: number;
        if (axes.length === 1 && weightFn == null) {
          // 1-D scalar reference measure (Normal→CDF closed form / its
          // narrow composite-midpoint quadrature): unchanged fast path.
          const base = asScalarFactor(inner.args[0], theta);
          if (!base) {
            throw new Error('density: normalize(truncate(M, S)) — base measure M '
              + 'is not a recognised scalar reference measure nor a '
              + 'weighted(<weight-fn>, Lebesgue) density, cannot resolve its '
              + 'support-restricted normalizer');
          }
          logZ = truncateLogMass(base, [axes[0].lo, axes[0].hi], ctx);
        } else if (weightFn != null) {
          // A generic_dist (§12) lowers to
          // `normalize(truncate(weighted(w, Lebesgue), S))`: its base is an
          // unnormalized density `w(x)` over the (possibly N-D, ≤3-axis) set
          // S, NOT a scalar reference measure. Array boxes need a proved
          // integral; two agreeing grids can both miss the same narrow peak.
          const arrayVariate = supportIsArrayVariate(inner.args[1]);
          if (axes.length === 1 && !arrayVariate
              && Number.isFinite(axes[0].lo) && Number.isFinite(axes[0].hi)) {
            // One bounded axis: split at the weight's discontinuities, which
            // an unsplit cubature grid can step over (a spike of width 1e-4
            // inside [0, 1] scored as absent).
            logZ = weightedBaseLogMass(weightFn, [axes[0].lo, axes[0].hi], theta, ctx);
            node.op = 'logweighted';
            node.args = [{ kind: 'lit', value: -logZ }, inner];
            delete node.massFrom;
            resolveTruncateNormalizers(inner, theta, ctx, seen);
            return;
          }
          const integral = exactTruncatedBoxIntegral(weightFn, axes, theta, ctx, arrayVariate, inner.args[0].args[1]);
          logZ = integral.logMass;
          if (integral.logWeight) {
            // Cancel only the finite independent offset already included in Z.
            // Keep the centered exponent, rather than evaluating exp first.
            const weighted = inner.args[0];
            inner.args[0] = { ...weighted, op: 'logweighted', args: [
              { ...weighted.args[0], body: integral.logWeight }, weighted.args[1],
            ] };
            logZ = integral.logShift;
          }
        } else {
          throw new Error('density: normalize(truncate(M, cartprod)) — a '
            + 'multi-dimensional truncation requires a weighted(w, Lebesgue) base '
            + '(scalar reference measures are 1-D only)');
        }
        node.op = 'logweighted';
        node.args = [{ kind: 'lit', value: -logZ }, inner];
        delete node.massFrom;
        resolveTruncateNormalizers(inner, theta, ctx, seen);
        return;
      }
    }
  }
  for (const k in node) {
    const v = node[k];
    if (v && typeof v === 'object') resolveTruncateNormalizers(v, theta, ctx, seen);
  }
}

/** §06: a truncated box needs a proved integral, not agreement of sample grids. */
function exactTruncatedBoxIntegral(
  weightFn: { paramNames: string[]; body: any }, axes: TruncAxis[], theta: any, ctx: any,
  arrayVariate: boolean, referenceIR: any,
): { logMass: number; logWeight?: any; logShift: number } {
  const sampler = require('./sampler.ts');
  const { boxLogMass } = require('./box-mass.ts');
  const { CRN_NODE_BUDGET, nodeCount } = require('./crn-normalize.ts');
  const { variesBetweenCuts } = require('./piecewise-mass.ts');
  const env = { ...theta, __moduleRegistry: ctx?.moduleRegistry };
  const param = weightFn.paramNames[0], body = weightFn.body;
  // truncate restricts the base's support: integrate the intersection, even
  // when the declared reference box is narrower than the truncation region.
  const support = require('./reference-support.ts');
  const base = support.resolveSupport(support.supportArg(referenceIR), (n: any) => +sampler.evaluateExpr(n, env));
  const parts = base?.kind === 'product' ? base.parts : base?.kind === 'power' ? Array(base.n).fill(base.elem) : [base];
  const bounds = parts.map((s: any) => require('./ir-shared.ts').scalarSetBounds(s));
  if (bounds.length !== axes.length || bounds.some((b: any) => !b)) {
    throw engineLimitation('the exact truncated-box normalizer', 'density', 'the base support is not a scalar-axis box');
  }
  axes = axes.map((a, i) => ({ ...a, lo: Math.max(a.lo, bounds[i].lo), hi: Math.min(a.hi, bounds[i].hi) }));
  if (axes.some((a) => !(a.lo < a.hi))) throw new Error('normalize: normalizer Z is 0 over the support intersection (spec §06)');
  const finite = axes.every((a) => Number.isFinite(a.lo) && Number.isFinite(a.hi));
  const exact = separableGaussianIntegral(body, param, axes, env, arrayVariate)
    || (finite && boxLogMass(body, param, axes, arrayVariate, CRN_NODE_BUDGET));
  let logZ: number | null = exact ? +sampler.evaluateExpr(exact.logMass, env) : null;
  if (!exact && finite) {
    const points = axisCuts(body, param, axes, env);
    if (variesBetweenCuts(body, param, arrayVariate) !== null) {
      throw engineLimitation('the exact truncated-box normalizer', 'density',
        'the weight is neither a supported polynomial/separable exponential nor constant between axis cuts; '
        + 'agreeing quadrature rules can miss a narrow smooth peak, so Z is unresolved (spec §06)');
    }
    const cuts = axes.map((a, k) => [a.lo, ...points[k], a.hi]);
    if (cuts.reduce((n, c) => n * (c.length - 1), nodeCount(body)) > CRN_NODE_BUDGET) {
      throw engineLimitation('the exact truncated-box normalizer', 'density', 'axis pieces exceed the expression budget');
    }
    const terms: number[] = [], idx = axes.map(() => 0);
    for (;;) {
      const point = idx.map((j, k) => cuts[k][j] + (cuts[k][j + 1] - cuts[k][j]) / 2);
      if (point.some((x, k) => !(x > cuts[k][idx[k]] && x < cuts[k][idx[k] + 1]))) {
        throw engineLimitation('the exact truncated-box normalizer', 'density', 'a piece has no representable interior point');
      }
      // A Value, so an array-domain op in the weight reads the whole point.
      env[param] = arrayVariate ? require('./value.ts').vector(point) : point[0];
      const w = +sampler.evaluateExpr(body, env);
      if (!(w >= 0 && Number.isFinite(w))) throw new Error('normalize: a piece has negative or non-finite weight (spec §06)');
      terms.push(Math.log(w) + idx.reduce((s, j, k) => s + Math.log(cuts[k][j + 1] - cuts[k][j]), 0));
      let k = 0;
      while (k < idx.length && ++idx[k] === cuts[k].length - 1) { idx[k] = 0; k++; }
      if (k === idx.length) break;
    }
    logZ = empirical.logSumExp(terms);
  }
  if (logZ == null) throw engineLimitation('the exact truncated-box normalizer', 'density',
    'this weight on an unbounded region has no proved integral; use a recognized scalar reference law when available');
  if (!Number.isFinite(logZ)) throw new Error('normalize: normalizer Z is 0 or non-finite (spec §06)');
  if (exact?.logWeight) {
    const logShift = +sampler.evaluateExpr(exact.logShift, env);
    if (!Number.isFinite(logShift)) throw new Error('normalize: centered normalizer Z is 0 or non-finite (spec §06)');
    return { logMass: logZ, logWeight: exact.logWeight, logShift };
  }
  return { logMass: logZ, logShift: logZ };
}

/** Integrate exp(c - Σ kᵢ fᵢ(xᵢ)²), kᵢ>0, retaining each source affine fᵢ.
 * The change u=√(2kᵢ)fᵢ(xᵢ) uses its Jacobian and Normal interval mass.
 * No stationary center is expanded or rounded; repeated axes refuse.
 */
function separableGaussianIntegral(body: any, param: string, axes: TruncAxis[], env: any, arrayVariate: boolean): any | null {
  const sampler = require('./sampler.ts');
  const { logIntervalProbability } = require('./forward-cdf.ts');
  const { walkIR } = require('./ir-walk.ts');
  // A shared intermediate is a `let` name (let-view.ts): each match point
  // reads through it, and an expression taken out is closed over its assigns.
  const view = require('./let-view.ts').letView(body);
  const R = view.resolve, C = view.close;
  const mentions = view.mentions((n: any) => {
    let found = false;
    walkIR(n, (x: any) => { if (x.kind === 'ref' && x.name === param) found = true; });
    return found;
  });
  const lit = (value: number) => ({ kind: 'lit', value });
  const call = (op: string, ...args: any[]) => ({ kind: 'call', op, args });
  const scalar = (n: any) => +sampler.evaluateExpr(C(n), env);
  let exponent = R(view.ir), scale = 0;
  while (exponent?.kind === 'call' && ['mul', 'divide'].includes(exponent.op)) {
    const [a, b] = exponent.args;
    const side = !mentions(b) ? b : exponent.op === 'mul' && !mentions(a) ? a : null;
    if (!side) return null;
    const factor = scalar(side);
    if (!(factor > 0 && Number.isFinite(factor))) return null;
    scale += (exponent.op === 'divide' ? -1 : 1) * Math.log(factor);
    exponent = R(side === b ? a : b);
  }
  if (exponent?.op !== 'exp' || exponent.args?.length !== 1) return null;
  const d = axes.length;
  // Exactly one coordinate occurrence excludes cancellation between slope
  // coefficients. Offsets remain in their source order, including x-1e16+1.
  const affine = (n: any): { axis: number; sign: number; logSlope: number } | null => {
    if (!n || !mentions(n)) return null;
    n = R(n);
    const axis = arrayVariate
      ? n?.op === 'get' && n.args?.[0]?.name === param && n.args[1]?.kind === 'lit' ? n.args[1].value - 1 : -1
      : n?.kind === 'ref' && n.name === param ? 0 : -1;
    if (Number.isInteger(axis) && axis >= 0 && axis < d) return { axis, sign: 1, logSlope: 0 };
    if (n.op === 'neg' && n.args?.length === 1) {
      const a = affine(n.args[0]);
      return a && { ...a, sign: -a.sign };
    }
    if (n.args?.length !== 2) return null;
    const [p, q] = n.args, left = mentions(p), right = mentions(q);
    if (left === right || (n.op === 'divide' && right)) return null;
    const a = affine(left ? p : q), k = scalar(left ? q : p);
    if (!a || !Number.isFinite(k)) return null;
    if (n.op === 'add' || n.op === 'sub') return { ...a, sign: n.op === 'sub' && right ? -a.sign : a.sign };
    if (!['mul', 'divide'].includes(n.op) || k === 0) return null;
    return { ...a, sign: a.sign * Math.sign(k), logSlope: a.logSlope + (n.op === 'divide' ? -1 : 1) * Math.log(Math.abs(k)) };
  };
  const leaves = new Map<number, { body: any; k: number; sign: number; logSlope: number }>();
  const split = (n: any, coefficient: number): { body: any; offset: any } | null => {
    if (!n || !Number.isFinite(coefficient)) return null;
    if (!mentions(n)) return { body: lit(0), offset: n };
    n = R(n);
    if (n.op === 'pow' && n.args?.length === 2 && R(n.args[1]).kind === 'lit' && R(n.args[1]).value === 2) {
      const a = affine(n.args[0]);
      if (!a || coefficient >= 0 || leaves.has(a.axis)) return null;
      leaves.set(a.axis, { ...a, body: C(n.args[0]), k: -coefficient });
      return { body: n, offset: lit(0) };
    }
    if (n.op === 'neg' && n.args?.length === 1) {
      const a = split(n.args[0], -coefficient);
      return a && { body: call('neg', a.body), offset: call('neg', a.offset) };
    }
    if (n.args?.length !== 2) return null;
    const [p, q] = n.args;
    if (n.op === 'add' || n.op === 'sub') {
      const a = split(p, coefficient), b = split(q, n.op === 'sub' ? -coefficient : coefficient);
      return a && b && { body: call(n.op, a.body, b.body), offset: call(n.op, a.offset, b.offset) };
    }
    if (n.op === 'mul' || n.op === 'divide') {
      const right = !mentions(q), factor = right ? q : n.op === 'mul' && !mentions(p) ? p : null;
      if (!factor) return null;
      const k = scalar(factor);
      if (!Number.isFinite(k) || k === 0) return null;
      const a = split(right ? p : q, n.op === 'divide' ? coefficient / k : coefficient * k);
      return a && { body: call(n.op, right ? a.body : factor, right ? factor : a.body),
        offset: call(n.op, right ? a.offset : factor, right ? factor : a.offset) };
    }
    return null;
  };
  const centered0 = split(exponent.args[0], 1);
  const centered = centered0 && { body: C(centered0.body), offset: centered0.offset };
  if (!centered || leaves.size === 0) return null;
  const offset = scalar(centered.offset);
  if (!Number.isFinite(offset)) return null;
  let logArea = 0;
  for (let i = 0; i < d; i++) {
    const leaf = leaves.get(i);
    const width = axes[i].hi - axes[i].lo;
    if (!leaf) {
      if (!Number.isFinite(width)) return null;
      logArea += Math.log(width); continue;
    }
    const scale = Math.sqrt(leaf.k) * Math.SQRT2;
    const endpoint = (x: number) => {
      if (!Number.isFinite(x)) return leaf.sign * x;
      const point = new Array(d).fill(0); point[i] = x;
      return scale * +sampler.evaluateExpr(leaf.body,
        { ...env, [param]: arrayVariate ? require('./value.ts').vector(point) : x });
    };
    const ends = [endpoint(axes[i].lo), endpoint(axes[i].hi)].sort((a, b) => a - b);
    const logMass = logIntervalProbability('Normal', { mu: 0, sigma: 1 }, ends[0], ends[1]);
    logArea += logMass + Math.log(2 * Math.PI) / 2 - Math.log(scale) - leaf.logSlope;
  }
  return { logMass: lit(scale + offset + logArea), logShift: lit(logArea), logWeight: centered.body };
}

// Resolve a bound expression to a plain number: a `lit` literal, or a spec
// §03 numeric `const` (`pi`/`e`/`inf`/`-inf`) — `interval(0.0, inf)` lowers
// its `inf` bound to `{kind:'const',name:'inf'}`, NOT a `lit`, so a bound
// resolver that only reads `.value` off a `lit` node silently treats every
// semi-/doubly-infinite interval as "not a literal bound" (defers instead
// of recognising the unbounded axis). null for any other expression shape
// (a bound that needs θ or module context defers to the by-name path).
function numericBoundValue(node: any): number | null {
  if (!node) return null;
  // A shared bound is a `let` (let-view.ts): read it as its value.
  if (node.kind === 'call' && node.op === 'let') return numericBoundValue(require('./let-view.ts').letView(node).expand());
  if (node.kind === 'lit') return +node.value;
  if (node.kind === 'call' && node.op === 'neg' && node.args?.length === 1) {
    const value = numericBoundValue(node.args[0]);
    return value == null ? null : -value;
  }
  if (node.kind === 'const') {
    const samplerLib = require('./sampler.ts');
    const v = samplerLib._internal.resolveConst(node.name);
    return typeof v === 'number' ? v : null;
  }
  return null;
}

// A set with shared bounds is a `let` (let-view.ts): its top node, with each
// operand closed over the assigns it reads.
function _setTop(setIR: any): any {
  return setIR && setIR.kind === 'call' && setIR.op === 'let' ? require('./let-view.ts').letView(setIR).top() : setIR;
}

// Resolve a closed interval (literal bounds or a named finite interval) to [lo, hi];
// null for any other set shape (dynamic / named sets defer to the by-name
// materialiser).
function truncateSetBounds(setIR: any): [number, number] | null {
  setIR = _setTop(setIR);
  const bounds = require('./transforms.ts').regionBounds(setIR, numericBoundValue);
  if (!bounds || bounds[0] == null || bounds[1] == null) return null;
  // Open half-lines cannot use the closed-interval atom test.
  return setIR.kind === 'const' && !bounds.every(Number.isFinite) ? null : bounds;
}

// Does a support set IR denote an ARRAY variate? §03 "Cartesian product" makes
// each member of a positional `cartprod` / `cartpow` the `cat` of one element
// per component, and §07 `cat(x)` is `vector(x)` for a scalar — so even a
// ONE-component cartprod is a set of length-1 VECTORS, while a bare
// `interval(...)` is a set of scalars. `parseTruncationBox` reports one axis
// for both, so a caller that binds the variate to a weight parameter has to ask
// this separately.
function supportIsArrayVariate(setIR: any): boolean {
  setIR = _setTop(setIR);
  return !!setIR && setIR.kind === 'call'
    && (setIR.op === 'cartprod' || setIR.op === 'cartpow');
}

const TRUNCATE_DIM_CAP = 3;

type TruncAxis = { lo: number; hi: number; kind: 'finite' | 'semi-lo' | 'semi-hi' | 'infinite' };

// Relative tolerance for the deterministic normalizer quadratures. Tighter than
// `adaptiveCubature`'s own 1e-8 default because a normalizer enters the density
// as a LEVEL — log Z shifts every scored point by the same amount, so its error
// does not average out across a likelihood the way a per-point error would.
// Measured on `normalize(weighted(fn(exp(_)), Normal(0, 1)))` (Z = e^{1/2}):
// 1e-8 gave log Z off by 3.4e-12 in 2090 evals, 1e-10 by 7.5e-14 in 6730.
const NORMALIZE_QUAD_TOL = 1e-10;

// One interval(lo,hi) set IR → an axis, classifying finiteness; null if not a
// literal-bound interval. Reuses the literal check truncateSetBounds uses.
function axisFromInterval(setIR: any): TruncAxis | null {
  const b = truncateSetBounds(setIR); // [lo,hi] for interval(lit,lit), else null
  if (!b) return null;
  const [lo, hi] = b;
  const loF = Number.isFinite(lo), hiF = Number.isFinite(hi);
  const kind = loF && hiF ? 'finite' : loF ? 'semi-lo' : hiF ? 'semi-hi' : 'infinite';
  return { lo, hi, kind };
}

// Set IR → per-axis truncation box. Recognizes interval(...) (1-D) and the
// POSITIONAL cartprod(interval, ...) (N-D) spelling only. null for any other
// shape (caller defers). Throws above the dimension cap, and throws for the
// §03 record-variate spelling cartprod(a = S1, b = S2, ...) (see below) —
// never returns a truthy empty axis list for either shape.
function parseTruncationBox(setIR: any): TruncAxis[] | null {
  setIR = _setTop(setIR);
  if (!setIR) return null;
  if (setIR.kind === 'const' || setIR.op === 'interval') {
    const a = axisFromInterval(setIR);
    return a ? [a] : null;
  }
  if (setIR.op === 'cartprod') {
    // §03 defines two cartprod spellings with different variate types
    // (flatppl-design/docs/03-value-types.md): positional `cartprod(S1, S2,
    // ...)` (array variate, handled below) and keyword `cartprod(a = S1, b =
    // S2, ...)` (record variate). The keyword form is a FIELD_FORM
    // (lower.ts) — it lowers to a `fields: [{name, value}, ...]` array with
    // NO `args` key at all (also true reading FlatPIR text back in:
    // pir-sexpr.ts deletes an empty `args`), never a truthy empty `args`.
    // It is the spelling §03 makes normative and the one the HS3 converter
    // emits (Lebesgue(support = cartprod(x = ..., y = ...))). It is refused
    // here rather than silently deferred: weightedBaseWeightFn/
    // makeIntegrandND bind an axis to a weight-function parameter BY
    // POSITION (paramNames[i] ↔ axes[i]); a record-form region has no
    // positional order of its own to line up with — correctly wiring it
    // needs the weight function's surface-name ↔ placeholder map
    // (functionof.paramKwargs) too, which is a real feature addition, not a
    // containment fix. Full N-D record-spelling truncation is tracked as a
    // follow-up (flatppl-dev/TODO-flatppl-js.md).
    if (Array.isArray(setIR.fields) && setIR.fields.length > 0) {
      throw new Error('density: normalize(truncate(M, cartprod(a = S1, ...))) — '
        + 'engine gap: the record-form (keyword) cartprod spelling is not yet '
        + 'wired to N-D truncation quadrature; only the positional '
        + 'cartprod(S1, S2, ...) spelling is supported here');
    }
    if (!Array.isArray(setIR.args)) return null;
    if (setIR.args.length > TRUNCATE_DIM_CAP) {
      throw new Error('density: normalize(truncate(M, cartprod)) — region '
        + 'dimension ' + setIR.args.length + ' exceeds the quadrature cap of '
        + TRUNCATE_DIM_CAP + '; higher-dimensional truncation is not supported');
    }
    const axes: TruncAxis[] = [];
    for (const f of setIR.args) {
      const a = axisFromInterval(f);
      if (!a) return null; // a non-interval factor → defer whole set
      axes.push(a);
    }
    // Defensive: an empty axis list is truthy and would integrate a
    // 0-dimensional box (adaptiveCubature(integ, 0)) if it reached the
    // caller — never let that happen even if some future IR shape manages
    // to carry a present-but-empty `args` for a non-empty region.
    return axes.length > 0 ? axes : null;
  }
  return null;
}

// log Z = log ∫_lo^hi f_base(x) dx for a scalar reference-measure base resolved
// at θ. Closed-form via forward-cdf.ts's CDF ladder: an O(1) Φ(hi)−Φ(lo)
// evaluation, NOT a quadrature — critical when `base`'s params are
// θ-dependent, since this whole function reruns from scratch on EVERY
// density call for an inline normalize(truncate(M(θ), S)), e.g. inside a
// kernelof/likelihoodof body scored once per MCMC step; composite-midpoint
// quadrature of the base log-density for any kernel forward-cdf.ts doesn't
// carry (matching numericProductLogZ).
function truncateLogMass(base: any, bounds: [number, number], ctx: any): number {
  // A discrete base is never reached here: an inline normalize(truncate(...))
  // this path handles is the §12 generic_dist form (weighted(w, Lebesgue), a
  // continuous base); a discrete truncate carries a massFrom ref and is
  // resolved (and refused) by resolveNormalizeMasses instead.
  const [lo, hi] = bounds;
  const forwardCdf = require('./forward-cdf.ts');
  if (forwardCdf.hasCdf(base.kernel)) {
    // Φ(hi) − Φ(lo), O(1) regardless of how many evals this runs across (no
    // per-θ caching needed — the closed form IS the fast path). Infinite
    // bounds map to the CDF's limit (0 / 1) rather than evaluating the CDF
    // function at ±Infinity, mirroring forward-cdf.ts's own truncatedQuantile.
    const logZ = forwardCdf.logIntervalProbability(base.kernel, base.input, lo, hi);
    if (!Number.isFinite(logZ)) {
      throw new Error('density: normalize(truncate(' + base.kernel + ', S)) — mass over the '
        + 'truncation set is 0 (Z = 0 is undefined per spec §06)');
    }
    return logZ;
  }
  // The fixed-width midpoint fallback has no change-of-variables, so an
  // unbounded interval gives dx = inf and a silent NaN. Refuse-don't-mislower:
  // this scalar-reference path has no CDF for a kernel forward-cdf.ts doesn't
  // carry (the branch above handles every ladder entry, incl. unbounded
  // supports, via the CDF's 0/1 limits). A generic weighted Lebesgue base
  // instead requires a proved integral on an unbounded region.
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
    throw new Error('density: normalize(truncate(' + base.kernel + ', S)) — '
      + 'unbounded truncation of this reference measure has no deterministic '
      + 'quadrature (no closed-form CDF is registered for this kernel in '
      + 'forward-cdf.ts); refusing rather than emitting NaN');
  }
  const dx = (hi - lo) / QUAD_POINTS;
  const logIntegrand = new Float64Array(QUAD_POINTS);
  for (let j = 0; j < QUAD_POINTS; j++) {
    const x = lo + (j + 0.5) * dx;
    logIntegrand[j] = densityPrims.builtinLogdensityof(base.kernel, base.input, x);
  }
  return empirical.logSumExp(logIntegrand) + Math.log(dx);
}

// Recognise a `weighted(<weight-fn>, Lebesgue(reals|interval))` base — the
// §12 generic_dist lowering — and return its unary weight function;
// null for any other base.
// The Lebesgue density is ≡ 1, so the base density is the weight `w` itself
// and Z = ∫_S w(x) dx. A constant-weight `weighted` (no function, just a
// log-mass shift) is NOT this shape and returns null (it falls through to
// the scalar-reference path, which already handles plain reference bases).
// Its single parameter receives the variate whole on every evaluation path.
function weightedBaseWeightFn(baseIR: any): { paramNames: string[]; body: any } | null {
  if (!baseIR || baseIR.kind !== 'call' || baseIR.op !== 'weighted'
      || !Array.isArray(baseIR.args) || baseIR.args.length !== 2) return null;
  const ref = baseIR.args[1];
  // Reference measure must be Lebesgue (its density ≡ 1, so the weight is
  // the full density). `Lebesgue(reals)` or `Lebesgue(interval(...))`.
  if (!ref || ref.kind !== 'call' || ref.op !== 'Lebesgue') return null;
  const fn = baseIR.args[0];
  if (!fn || fn.kind !== 'call' || fn.op !== 'functionof'
      || !Array.isArray(fn.params) || fn.params.length !== 1 || !fn.body) {
    return null;
  }
  return { paramNames: fn.params.slice(), body: fn.body };
}

// One-axis coordinate + Jacobian from a unit coordinate u ∈ (0,1). Mirrors
// the change-of-variables table for the unbounded TruncAxis kinds:
//   finite [a,b]:    x = a + u·(b-a),        J = (b-a)
//   semi-lo [a,∞):    x = a + u/(1-u),        J = 1/(1-u)²
//   semi-hi (-∞,b]:   x = b - (1-u)/u,        J = 1/u²
//   infinite (-∞,∞):  s = 2u-1, x = atanh(s),  J = 2/(1-s²)
function axisMap(axis: TruncAxis, u: number): { x: number; J: number } {
  switch (axis.kind) {
    case 'finite':  { const h = axis.hi - axis.lo; return { x: axis.lo + u * h, J: h }; }
    case 'semi-lo': { const t = 1 - u;             return { x: axis.lo + u / t, J: 1 / (t * t) }; }
    case 'semi-hi': { return { x: axis.hi - (1 - u) / u, J: 1 / (u * u) }; }
    case 'infinite': { const s = 2 * u - 1; return { x: Math.atanh(s), J: 2 / (1 - s * s) }; }
  }
}

/** §06. Dropping invalid quadrature nodes would normalize a different measure. */
function quadratureWeight(w: number): number {
  shared.checkWeight(w);
  if (!Number.isFinite(w)) throw unresolvedMass('the weight reached infinity during quadrature');
  return w;
}

// A finite density times an exponential can be small even where the
// exponential alone overflows. Distribute the log density over sums
// before evaluating their terms, retaining the sign of each term.
function scaledWeight(n: any, lp: number, env: any): number {
  const { evaluateExpr } = require('./sampler.ts');
  if (n.op === 'add' || n.op === 'sub') {
    const a = scaledWeight(n.args[0], lp, env), b = scaledWeight(n.args[1], lp, env);
    return n.op === 'add' ? a+b : a-b;
  }
  if (n.op === 'mul') {
    const [a,b] = n.args;
    if (a.kind === 'lit' || b.op === 'exp') return +evaluateExpr(a, env) * scaledWeight(b, lp, env);
    if (b.kind === 'lit' || a.op === 'exp') return +evaluateExpr(b, env) * scaledWeight(a, lp, env);
  }
  if (n.op === 'pow' && n.args[0].op === 'expm1' && n.args[1].kind === 'lit') {
    const t = +evaluateExpr(n.args[0].args[0], env);
    if (t > 0) return Math.exp(lp + n.args[1].value * (t + Math.log(-Math.expm1(-t))));
  }
  if ((n.op === 'sin' || n.op === 'cos') && n.args[0].op === 'exp' && Math.exp(lp) === 0) {
    // The phase can overflow even though the entire bounded term is
    // smaller than the least representable positive density.
    return 0;
  }
  if (n.op === 'exp' || n.op === 'expm1' || n.op === 'cosh' || n.op === 'sinh') {
    const t = +evaluateExpr(n.args[0], env);
    if (!Number.isFinite(t)) return NaN;
    if (n.op === 'exp') return Math.exp(lp+t);
    if (n.op === 'expm1') return Math.exp(lp+t) - Math.exp(lp);
    return (Math.exp(lp+t) + (n.op === 'cosh' ? 1 : -1)*Math.exp(lp-t))/2;
  }
  return Math.exp(lp) * +evaluateExpr(n, env);
}

// Non-log integrand w(x(u))·∏Jᵢ on the unit box (u ∈ (0,1)^dims), suitable
// for `adaptiveCubature` (quadrature.ts). The single weight parameter binds
// to the whole coordinate array for an array variate; the density and sampling
// routes bind it the same way, so the normalizer integrates the function they
// score. A bare `interval(...)` support has a scalar variate, and its
// one-parameter weight keeps the single scalar binding
// `weightedBaseLogMass` below uses. theta's own params are
// bound once (θ is fixed across quadrature nodes); ctx.moduleRegistry
// threads through for any standard-module call inside the weight (e.g.
// `poly.chebyshev`), matching weightedBaseLogMass's env construction.
function makeIntegrandND(
  weightBody: any, paramNames: string[], axes: TruncAxis[], theta: any, ctx: any,
  arrayVariate?: boolean,
): (u: number[]) => number {
  const samplerLib = require('./sampler.ts');
  const base: Record<string, any> = {};
  if (ctx && ctx.moduleRegistry) base.__moduleRegistry = ctx.moduleRegistry;
  if (theta && typeof theta === 'object') for (const k in theta) base[k] = theta[k];
  const whole = !!arrayVariate;
  return (u: number[]): number => {
    const env: Record<string, any> = Object.assign({}, base);
    let J = 1;
    const coords: number[] = whole ? new Array(axes.length) : (null as any);
    for (let i = 0; i < axes.length; i++) {
      const m = axisMap(axes[i], u[i]);
      if (whole) coords[i] = m.x; else env[paramNames[0]] = m.x;
      J *= m.J;
    }
    if (whole) env[paramNames[0]] = coords;
    return quadratureWeight(+samplerLib.evaluateExpr(weightBody, env)) * J;
  };
}

// On each side of a cut use the signed displacement x = edge * exp(-s).
// A term x^k |log(cx)+b|^p contributes exp(-(k+1)s) (t+s)^p,
// t = |log(c*edge)+b|. At infinity reverse the sign of s and include
// the power from the base density. A divergent term must be identified
// before adding it to a larger one, even when its coefficient is tiny.
function powerTail(body: any, param: string, edge: number, required = -1) {
  const { fixedAffine } = require('./weight-breakpoints.ts');
  const infinity = required >= 0;
  let power: number | undefined, t: number | undefined, p = 0;
  let offset = 0, degree = 1, logOffset = 0;
  const nested = new Map<number, number>();
  let multiplier: ((r: number) => number) | undefined;
  const linear = (n: any) => {
    const abs = n.op === 'abs';
    const f = fixedAffine(abs ? n.args[0] : n, param);
    if (!f?.scale || f.shift !== 0) return null;
    return abs ? Math.abs(f.scale * edge) : f.scale * edge;
  };
  function read(n: any, sign: number): boolean {
    if (n.kind === 'lit') return Number.isFinite(n.value) && n.value !== 0;
    if (n.op === 'mul' || n.op === 'divide') {
      return read(n.args[0], sign) && read(n.args[1], n.op === 'mul' ? sign : -sign);
    }
    if (n.op === 'sqrt') {
      sign /= 2;
      n = n.args[0];
    }
    if (n.op === 'pow') {
      const [base, exponent] = n.args;
      if (exponent.kind !== 'lit') return false;
      sign *= exponent.value;
      n = base;
    }
    if (power === undefined && linear(n) !== null) {
      power = sign;
      return true;
    }
    if (!infinity && !multiplier && n.op === 'exp') {
      const f = fixedAffine(n.args[0], param);
      if (f) {
        multiplier = r => Math.exp(sign*f.scale*edge*(r-1));
        return true;
      }
    }
    // A positive polynomial multiplier has the order of its leading
    // term at infinity, or its constant term at zero. Retain the other
    // terms as a smooth function of r = exp(-s).
    if (!multiplier && (n.op === 'add' || n.op === 'sub')) {
      const { polynomialCoefficients, decimalWeight } = require('./weight-breakpoints.ts');
      const coeffs = polynomialCoefficients(n, param)?.map((v: any, i: number) =>
        (decimalWeight(v, param, 0) ?? NaN)*edge**i);
      if (coeffs && coeffs.length > 1 && (power === undefined || !infinity)) {
        if (infinity) coeffs.reverse();
        const scale = coeffs.reduce((sum: number, x: number) => sum + x, 0);
        if (coeffs[0] > 0 && scale > 0 && coeffs.every((x: number) => x >= 0 || coeffs.length === 2)) {
          if (infinity) power = (coeffs.length-1)*sign;
          multiplier = r => (coeffs.reduceRight((s: number, c: number) => s*r+c, 0)/scale)**sign;
          return true;
        }
      }
      if (!infinity && sign === -1 && n.op === 'add') {
        const [a,b] = n.args;
        const [constant, term] = a.kind === 'lit' ? [a,b] : [b,a];
        if (constant.kind === 'lit' && constant.value > 0 && term.op === 'pow'
            && term.args[1].kind === 'lit' && term.args[1].value > 0
            && (term.args[0].op === 'abs' || term.args[1].value % 2 === 0)) {
          logOffset = constant.value;
          sign *= term.args[1].value;
          n = term.args[0];
        }
      }
    }
    if (!infinity && n.op === 'log' && n.args[0].op === 'abs') {
      let depth = 1, arg = n.args[0];
      while (arg.op === 'abs' && arg.args[0].op === 'log') {
        depth++;
        arg = arg.args[0].args[0];
      }
      if (depth > 1 && arg.kind === 'ref' && arg.name === param && !nested.has(depth)) {
        nested.set(depth, sign);
        return true;
      }
    }
    if (t !== undefined) return false;
    if (n.op === 'abs') n = n.args[0];
    let shift = 0;
    if (n.op === 'add' || n.op === 'sub') {
      const [a,b] = n.args;
      if (a.kind === 'lit' && n.op === 'add') { shift = a.value; n = b; }
      else if (b.kind === 'lit') { shift = n.op === 'add' ? b.value : -b.value; n = a; }
      else return false;
    }
    if (n.op !== 'log' && !(infinity && n.op === 'log1p')) return false;
    let arg = n.args[0];
    if (n.op === 'log1p') offset = 1;
    else if (infinity && arg.op === 'add') {
      const [a,b] = arg.args;
      if (a.kind === 'lit') { offset = a.value; arg = b; }
      else if (b.kind === 'lit') { offset = b.value; arg = a; }
      if (!(offset >= 0)) return false;
    }
    if (arg.op === 'pow' && arg.args[1].kind === 'lit') {
      degree = arg.args[1].value;
      if (!(degree > 0)) return false;
      arg = arg.args[0];
    }
    const x = linear(arg);
    if (x === null || !(x**degree > 0)) return false;
    const atEdge = offset + x**degree;
    t = (Math.log(atEdge) + shift) / degree;
    offset /= atEdge;
    p = sign;
    return Number.isFinite(t);
  }
  if (!read(body, 1) || power === undefined) return null;
  const rate = infinity ? required-power : power-required;
  // Every additional factor 1/t with t = |log x|, log t, …
  // is the Jacobian for one more logarithmic substitution.
  const levels: number[] = [];
  if (nested.size) {
    if (rate !== 0 || degree !== 1 || logOffset || t !== Math.log(edge)) return null;
    for (let depth = 2; depth <= nested.size+1; depth++) {
      if (p !== -1 || !(Math.abs(t) > 1) || !nested.has(depth)) return null;
      levels.push(Math.abs(t));
      t = -Math.log(Math.abs(t));
      p = nested.get(depth)!;
    }
  }
  if (rate < 0 || (rate === 0 && p >= -1)) return { area: Infinity };
  if (t !== undefined && !(infinity ? t > 0 : t < 0)) return null;
  // Stretch log distance by the remaining power. Integrating on
  // z = rate*s keeps even fractional log moments on an ordinary scale.
  if (rate > 0) {
    if (infinity || logOffset) return null;
    if (!p && !multiplier) return { area: 1/rate };
    const transform = (u: number) => {
      const z = (1-u)/u;
      const r = Math.exp(-z/rate);
      const log = p ? p*Math.log1p(z/(rate*Math.abs(t!))) : 0;
      return { r, ratio: Math.exp(log-z) * (multiplier?.(r) ?? 1) / (u*u) };
    };
    return { area: 1/rate, transform };
  }
  // With the powers cancelled, u = ((start+s)/start)^(1+p) gives
  // a uniform coordinate. A constant inside the logarithm contributes
  // log(1 + offset*(exp(-degree*s)-1))/degree to start+s.
  const start = Math.abs(t!);
  const transform = (u: number) => {
    const s = start * Math.expm1(Math.log(u)/(1+p));
    const distance = levels.reduceRight((d, v) => v*Math.expm1(d), s);
    const r = Math.exp(-distance);
    const correction = offset ? Math.log1p(offset * Math.expm1(-degree*s)) / degree : 0;
    const adjustment = logOffset ? (1 + logOffset*(degree*start)**p)/(1 + logOffset*(degree*(start+s))**p) : 1;
    return { r, ratio: (multiplier?.(r) ?? 1) * adjustment * (1 + correction/(start+s))**p };
  };
  return { area: levels.reduce((area,v) => area*v, start/(-1-p)), transform };
}

// Keep each summand on its own scale. Even when one term needs
// ordinary quadrature, check the rest for a divergent power.
function powerTerms(body: any, param: string, env: any, edge: number, required: number, failure: () => Error) {
  const { evaluateExpr } = require('./sampler.ts');
  env[param] = edge;
  const terms: { mean: number; constant?: boolean; transform?: (u: number) => { r: number; ratio: number } }[] = [];
  function read(expr: any): boolean {
    if (expr.op === 'add') {
      const a = read(expr.args[0]), b = read(expr.args[1]);
      return a && b;
    }
    if (expr.kind === 'lit') {
      terms.push({ mean: expr.value, constant: true });
      return expr.value >= 0;
    }
    const tail = powerTail(expr, param, edge, required);
    if (!tail) return false;
    const w = +evaluateExpr(expr, env);
    if (!(w > 0) || !Number.isFinite(w)) return false;
    if (tail.area === Infinity) throw failure();
    terms.push({ mean: w*tail.area, transform: tail.transform });
    return Number.isFinite(w*tail.area);
  }
  return read(body) ? terms : null;
}

// A linear combination of sines with odd reciprocal phases averages
// to zero under reflection. The sum of absolute amplitudes bounds its
// range, so cancellation is only used for a nonnegative weight.
function symmetricWave(body: any, param: string) {
  let shift = 0, bound = 0;
  const read = (n: any, scale: number): boolean => {
    if (n.kind === 'lit') { shift += scale*n.value; return true; }
    const [a,b] = n.args ?? [];
    if (n.op === 'add' || n.op === 'sub') return read(a, scale) && read(b, n.op === 'add' ? scale : -scale);
    if (n.op === 'mul' && a.kind === 'lit') return read(b, scale*a.value);
    if (n.op === 'mul' && b.kind === 'lit') return read(a, scale*b.value);
    if (n.op !== 'sin' || a.op !== 'divide' || a.args[0].kind !== 'lit') return false;
    const denominator = a.args[1];
    const power = denominator.op === 'pow' ? denominator.args[1].value : 1;
    const x = denominator.op === 'pow' ? denominator.args[0] : denominator;
    const f = require('./weight-breakpoints.ts').fixedAffine(x, param);
    if (!f?.scale || f.shift !== 0 || !Number.isSafeInteger(power) || power % 2 !== 1) return false;
    bound += Math.abs(scale);
    return true;
  };
  return read(body, 1) && shift >= bound && bound > 0 ? shift : null;
}

// On a flat interval t = edge/x has density 1/t² on [1,∞).
// For an exponential X with rate λ, t = exp(k(X-lo)) has density
// β/t^(β+1), β = λ/k. The Laplace integral for the power then gives
// E[exp(i(at+b))] = exp(i(a+b)) E[Y/(Y-ia)], Y ~ Gamma(β,1).
function reciprocalWave(body: any, param: string, edge: number, rate?: number) {
  const name = '%reciprocal';
  const ref = { kind: 'ref', ns: '%local', name };
  const { fixedAffine, affineWave } = require('./weight-breakpoints.ts');
  let found = false, shape = 1;
  const expr = require('./ir-walk.ts').mapIR(body, (n: any) => {
    if (n?.op === 'mul' && (n.args[0].value === 0 || n.args[1].value === 0) && fixedAffine(n, param)) {
      return { kind: 'lit', value: 0 };
    }
    if (rate !== undefined) {
      if (n?.op !== 'exp') return n;
      const f = fixedAffine(n.args[0], param);
      if (!(f?.scale > 0) || found) return n;
      found = true;
      shape = rate/f.scale;
      return { kind: 'call', op: 'mul', args: [{ kind: 'lit', value: Math.exp(f.shift) }, ref] };
    }
    if (n?.op !== 'divide' || n.args[1].kind !== 'ref' || n.args[1].name !== param) return n;
    found = true;
    return { ...n, op: 'mul', args: [n.args[0], ref] };
  });
  if (!found) return null;
  const square = expr.op === 'pow' && expr.args[1]?.value === 2;
  const result = affineWave(square ? expr.args[0] : expr, name);
  if (!result) return null;
  const { phase, factor, wave, minimum } = result;
  if (!square) quadratureWeight(minimum);
  const a = phase.scale / edge**(1/shape);
  const gamma = require('@stdlib/math-base-special-gammaln')(shape);
  const sin = Math.sin(a + phase.shift), cos = Math.cos(a + phase.shift);
  const [v, derivative] = wave.op === 'sin' ? [sin, cos] : [cos, -sin];
  // Unit-circle identity avoids cancellation near a minimum at the edge.
  const atEdge = minimum + Math.abs(factor.scale) * (((v + Math.sign(factor.scale))**2 + derivative**2)/2);
  const density = (u: number) => {
    if (u === 1) return 0;
    const y = shape*u/(1-u), r = Math.hypot(y, a);
    let value = atEdge - factor.scale * (a/r) * ((a/r)*v - (y/r)*derivative);
    if (square) {
      // The second moment includes the second harmonic of the phase.
      const d = Math.hypot(y, 2*a);
      const second = v*v + (2*a/d) * ((a/d)*(1-2*v*v) + (y/d)*v*derivative);
      value = factor.shift * (2*value - factor.shift) + factor.scale**2 * second;
    }
    const pdf = Math.exp((shape-1)*Math.log(y) - y - gamma);
    return value * shape * pdf / ((1-u)*(1-u));
  };
  return { density };
}

// log Z = log ∫_lo^hi w(x) dx for a `weighted(w, Lebesgue)` base, where `w`
// is the (non-log) density, evaluated at the fixed point θ (the variate param
// bound to each node, θ's params bound to their values). The weight is the
// density, NOT a log-density, so it is integrated directly.
//
// The integral is split at the weight's own discontinuities and each piece is
// integrated adaptively. A fixed rule cannot see a narrow feature: the former
// 8192-node midpoint rule scored the spike `100 · [x ∈ (0.5, 0.5001)]` over
// [0, 1] at 0.0122 instead of 0.01, because one node of width 1/8192 landed in
// it (22% off in Z's spike term, -0.012133 against log-density -0.009950). The
// breakpoints are the bounds of every `x in interval(a, b)` and of every
// comparison of `x` with a value fixed at θ; between them an indicator weight
// is smooth, so the adaptive rule converges to its tolerance.
function weightedBaseLogMass(
  weightFn: { paramNames: string[]; body: any }, bounds: [number, number], theta: any,
  ctx: any, piece?: (lo: number, hi: number) => { mass: number; point(u: number): number },
  allowZero = false, boundary?: (x: number) => any,
): number {
  const samplerLib = require('./sampler.ts');
  const { endpointIntegral } = require('./scalar-quadrature.ts');
  const [lo, hi] = bounds;
  // env binds θ's free params (e.g. `alpha`) plus the variate param to the
  // current quadrature node; evaluateExpr resolves refs by name (ns-agnostic).
  // The weight `w(x)` may call a standard-module function (e.g. the converter's
  // `poly.chebyshev(k, t)` for a generic_dist chebychev density). evaluateExpr
  // resolves `(call target={ns:<alias>,…})` through `env.__moduleRegistry`, so
  // thread it from the ctx — this is a LOCAL quadrature env, not the worker
  // session, so pushModuleRegistry (worker setEnv) doesn't cover it.
  const env: Record<string, any> = {};
  if (ctx && ctx.moduleRegistry) env.__moduleRegistry = ctx.moduleRegistry;
  if (theta && typeof theta === 'object') {
    for (const k in theta) env[k] = theta[k];
  }
  const param = weightFn.paramNames[0];
  const { centerWeight, translatedWeight, reduceWeight } = require('./weight-breakpoints.ts');
  const body = centerWeight(reduceWeight(weightFn.body,param), param, env);
  const failure = () => unresolvedMass('adaptive quadrature did not converge at a cut', allowZero);
  if (!piece && lo <= 0 && hi >= 0) {
    // The reciprocal transform integrates all cycles at once. Splitting
    // at a finite subset of their zeros would leave unresolved cycles.
    const wave = reciprocalWave(body, param, lo || hi);
    if (wave) {
      const area = (f: any, edge: number) => Math.abs(edge)*endpointIntegral(f.density, NORMALIZE_QUAD_TOL, true, failure);
      let z = area(wave, lo || hi);
      if (lo < 0 && hi > 0) z += area(reciprocalWave(body, param, hi), hi);
      return Math.log(z);
    }
  }
  const cuts = [lo, ...weightCuts(body, param, env, lo, hi, 'Lebesgue', undefined, false, boundary), hi];
  const constant = require('./piecewise-mass.ts').variesBetweenCuts(body, param, false) === null;
  let Z = 0;
  for (let i = 0; i + 1 < cuts.length; i++) {
    const a = cuts[i], width = cuts[i + 1] - a;
    const part = piece?.(a, cuts[i + 1]);
    const value = (expression: any, x: number) => {
      env[param] = x;
      const w = +samplerLib.evaluateExpr(expression, env);
      if (w >= 0) return quadratureWeight(w);
      // Grading can round an interior node onto a zero at the boundary.
      // Use the same arithmetic as a direct score before rejecting it.
      const { decimalWeight, fixedWeightBody } = require('./weight-breakpoints.ts');
      const fixed = fixedWeightBody(expression, param, ctx?.fixedValues);
      return quadratureWeight(decimalWeight(fixed, param, x) ?? w);
    };
    const factor = part?.mass ?? width;
    if (constant) Z += value(body, part ? part.point(0.5) : a + width/2) * factor;
    else {
      for (const upper of [false, true]) {
        const end = upper ? cuts[i + 1] : a;
        const translated = !part && translatedWeight(body, param, end, boundary?.(end));
        if (!part && (translated || end === 0)) {
          const edge = (upper ? -width : width)/2;
          const terms = powerTerms(translated || body, param, env, edge, -1, failure);
          if (terms) {
            const { integral } = require('./scalar-quadrature.ts');
            for (const { mean, transform } of terms) {
              const factor = transform
                ? integral((u: number) => transform(u).ratio, 0, 1, 1, NORMALIZE_QUAD_TOL/4, 0, failure) : 1;
              Z += mean * Math.abs(edge) * factor;
            }
            continue;
          }
        }
        const half = (u: number) => {
          if (part) return value(body, part.point(upper ? 1 - u/2 : u/2));
          const dx = (upper ? -width : width) * u/2;
          return translated ? value(translated, dx) : value(body, end + dx);
        };
        Z += endpointIntegral(half, NORMALIZE_QUAD_TOL, true, failure, 2*Z/factor, !part && end === 0) * factor/2;
      }
    }
  }
  if (allowZero && Z === 0) return -Infinity;
  if (!(Z > 0)) throw new Error('density: normalizer Z = ∫ w dM is 0 (spec §06)');
  return Math.log(Z);
}

// The points in (lo, hi) where `w` may jump, at θ. A jump this cannot solve
// for throws (weight-breakpoints.ts), since the quadrature would then score a
// window narrower than its node spacing as absent.
const MAX_WEIGHT_STEPS = 4096;
function weightCuts(body: any, param: string, env: Record<string, any>, lo: number, hi: number, base = 'Lebesgue',
  point?: (u: number) => number, inLogSpace = false, boundary?: (x: number) => any): number[] {
  const { weightDiscontinuities, affineWave, fixedAffine } = require('./weight-breakpoints.ts');
  const isX = (n: any) => !!n && n.kind === 'ref' && n.name === param;
  const mentions = (n: any): boolean => {
    if (!n || typeof n !== 'object') return false;
    if (Array.isArray(n)) return n.some(mentions);
    if (isX(n)) return true;
    for (const k in n) if (k !== 'loc' && k !== 'meta' && mentions(n[k])) return true;
    return false;
  };
  const d = weightDiscontinuities(body, isX, mentions, true, env);
  const cuts = evaluateCuts(d, env, lo, hi, base);
  // A polynomial exponent can have multiple modes without a sign
  // change. Include its turning points independent of the width.
  if (inLogSpace) {
    const turns = require('./weight-breakpoints.ts').polynomialTurns(body, param, undefined, 'maxima');
    if (turns?.length > 1) for (const x of turns) if (lo < x && x < hi) cuts.push(x);
  }
  if (inLogSpace) require('./ir-walk.ts').walkIR(body, (n: any) => {
    const x = require('./weight-breakpoints.ts').logAffineTurn(n, param);
    if (x != null && lo < x && x < hi) cuts.push(x);
  });
  const logWave = inLogSpace && affineWave(body, param);
  if (!d.crossings.length && !logWave) return [...new Set(cuts)].sort((a,b) => a-b);

  // §06. Bracket changes of sign in the argument, independently of the
  // width of the resulting feature. Grading the probabilities reaches both
  // tails up to the precision of the conditional quantile.
  const { gradedUnitCells } = require('./quadrature.ts');
  const { evaluateExpr } = require('./sampler.ts');
  const coordinate = point ?? ((u: number) => lo + (hi - lo) * u);
  const grid = gradedUnitCells(-Math.log2(Number.EPSILON))
    .flatMap(({ us }: { us: number[] }) => us.map(coordinate)).filter(Number.isFinite);
  // A nonlinear function of a periodic argument can hide an entire
  // sequence of peaks. Sample the turning points of each affine phase
  // so consecutive zeros cannot both fall in a single search interval.
  const phases = new Set<number>();
  const low = Number.isFinite(lo) ? lo : Math.min(...grid);
  const high = Number.isFinite(hi) ? hi : Math.max(...grid);
  const found = new Set<number>(cuts);
  const phasePoints = (wave: any, f: any, target: Set<number>, period = Math.PI, offset = 0) => {
    const step = period / Math.abs(f.scale);
    const shift = ((wave.op === 'sin' ? Math.PI/2 : 0) + offset - f.shift) / f.scale;
    const first = Math.ceil((low-shift) / step), last = Math.floor((high-shift) / step);
    if (!Number.isSafeInteger(first) || !Number.isSafeInteger(last) || last-first >= MAX_WEIGHT_STEPS) {
      throw engineLimitation('weight quadrature', 'density', 'too many periodic extrema to resolve');
    }
    for (let k = first; k <= last; k++) target.add(shift + k*step);
  };
  if (logWave) {
    phasePoints(logWave.wave, logWave.phase, found, 2*Math.PI, logWave.factor.scale > 0 ? 0 : Math.PI);
  }
  // Large powers concentrate at both extrema. Absolute values have
  // corners at the zeros instead. Use the exact phases in either case.
  const resolved = new Set<any>();
  require('./ir-walk.ts').walkIR(body, (n: any) => {
    if (n?.op !== 'abs' && !(n?.op === 'pow' && n.args[1]?.value > 2)) return;
    const wave = n.args[0];
    if (wave?.op !== 'sin' && wave?.op !== 'cos') return;
    const f = fixedAffine(wave.args[0], param);
    if (!f?.scale) return;
    const offset = n.op === 'abs' ? -Math.PI/2 : 0;
    phasePoints(wave, f, found, 2*Math.PI, offset);
    phasePoints(wave, f, found, 2*Math.PI, offset+Math.PI);
    resolved.add(wave);
  });
  const crossings = d.crossings.filter((arg: any) => !resolved.has(arg));
  for (const arg of crossings) {
    require('./ir-walk.ts').walkIR(arg, (n: any) => {
      if (n === arg || !(n?.op === 'sin' || n?.op === 'cos')) return;
      const f = fixedAffine(n.args[0], param);
      if (f?.scale) phasePoints(n, f, phases);
    });
  }
  for (const x of phases) grid.push(x);
  for (const arg of crossings) {
    const value = (x: number) => {
      env[param] = x;
      return +evaluateExpr(arg, env);
    };
    // Include unbounded endpoints: a crossing can lie beyond the last
    // representable conditional quantile even when its weight matters.
    const turns = require('./weight-breakpoints.ts').polynomialTurns(arg, param) ?? [];
    const xs = [lo, ...found, ...grid, ...turns.filter((x: number) => lo < x && x < hi), hi].sort((a, b) => a - b);
    // A rounded endpoint can turn a boundary zero into a spurious
    // interior crossing and leave a panel outside the real support.
    const ys = xs.map(x => {
      const edge = x === lo || x === hi ? boundary?.(x) : undefined;
      return (edge && require('./weight-breakpoints.ts').boundaryWeight(arg, isX, edge)) ?? value(x);
    });
    const bracket = (a: number, fa: number, b: number, fb: number) => {
      if (fa < 0 && fb > 0 || fa > 0 && fb < 0) {
        let l = Math.max(a, -Number.MAX_VALUE), h = Math.min(b, Number.MAX_VALUE);
        while (true) {
          const m = l / 2 + h / 2;
          if (!(l < m && m < h)) break;
          const fm = value(m);
          if (fm === 0) { l = h = m; break; }
          if ((fm < 0) === (fa < 0)) l = m;
          else h = m;
        }
        // A jump at an existing cut may also flip the sign. Do not
        // manufacture another panel one ulp short of that boundary.
        if (!found.has(h)) found.add(l);
      } else if (fb === 0 && fa !== 0 && Number.isFinite(fa)) found.add(b);
    };
    for (let i = 1; i < xs.length; i++) {
      bracket(xs[i-1], ys[i-1], xs[i], ys[i]);
      // A turn towards zero can hide a pair of crossings or a tangency.
      // Refine on both sides of the best point until the sign changes
      // or there is no representable interior point left.
      let l = xs[i-1], m = xs[i], h = xs[i+1], fm = ys[i];
      const sign = Math.sign(fm);
      if (!Number.isFinite(l) || !Number.isFinite(h) || found.has(m)
          || !(sign * ys[i-1] > Math.abs(fm) && sign * ys[i+1] > Math.abs(fm))) continue;
      while (sign * fm > 0) {
        const a = l/2 + m/2, b = m/2 + h/2;
        if (!(l < a && a < m && m < b && b < h)) break;
        const fa = value(a), fb = value(b);
        if (sign * fa < sign * fm) { h = m; m = a; fm = fa; }
        else if (sign * fb < sign * fm) { l = m; m = b; fm = fb; }
        else { l = a; h = b; }
      }
      if (sign * fm < 0) {
        bracket(xs[i-1], ys[i-1], m, fm);
        bracket(m, fm, xs[i+1], ys[i+1]);
      } else found.add(m);
    }
  }
  return [...found].filter(v => lo < v && v < hi).sort((a, b) => a - b);
}

// The cuts of `d` in (lo, hi) at θ, sorted. `base` names the reference in the
// refusal.
function evaluateCuts(d: any, env: Record<string, any>, lo: number, hi: number, base: string): number[] {
  const samplerLib = require('./sampler.ts');
  const refuse = (why: string) => new Error('Cannot integrate this expression over ' + base + '. The integrand has '
    + why + '. Quadrature could miss a narrow region of positive mass (§06).');
  if (d.refuse) throw refuse(d.refuse);
  const value = (n: any): number => +samplerLib.evaluateExpr(n, env);
  const found = new Set<number>();
  for (const c of d.cuts) found.add(value(c));
  for (const st of d.steps) {
    const a = value(st.a), b = value(st.b);
    if (!(a !== 0 && Number.isFinite(a) && Number.isFinite(b))) continue;
    const ends = [a * lo + b, a * hi + b];
    const shift = st.op === 'round' ? 0.5 : 0;
    const k0 = Math.ceil(Math.min(...ends) - shift), k1 = Math.floor(Math.max(...ends) - shift);
    if (!Number.isSafeInteger(k0) || !Number.isSafeInteger(k1)) {
      throw engineLimitation('exact step boundaries', 'density', 'the step indices are not representable safe integers');
    }
    if (k1 - k0 + 1 > MAX_WEIGHT_STEPS) {
      throw refuse('`' + st.op + '` of the variate with ' + (k1 - k0 + 1) + ' steps over the support (more than '
        + MAX_WEIGHT_STEPS + ')');
    }
    for (let k = k0; k <= k1; k++) {
      if ((k + shift) - k !== shift) {
        throw engineLimitation('exact step boundaries', 'density', 'a half-integer boundary is not representable');
      }
      found.add((k + shift - b) / a);
    }
  }
  return [...found].filter((v) => Number.isFinite(v) && v > lo && v < hi).sort((x, y) => x - y);
}

// #322: for a `weighted(w, Lebesgue(interval(a,b)))` base whose weight `w` is
// θ-INDEPENDENT — it references only the variate, module-level FIXED constants,
// and function bindings (e.g. `poly.chebyshev`) — the normalizer Z = ∫_a^b w dx
// is a single constant computable by the deterministic quadrature above.
// Return the {name: value} env of the weight's fixed constant refs, or null if
// the weight references any LATENT / fed param (Z is then per-θ and must be
// resolved by the Monte-Carlo materialise path instead). Mirrors the
// fixed-vs-latent ref split matLogdensityof's batchable check uses.
function weightedFixedWeightEnv(
  weightFn: { paramNames: string[]; body: any }, ctx: any,
): Record<string, any> | null {
  const env: Record<string, any> = {};
  for (const n of orchestrator.collectSelfRefs(weightFn.body)) {
    const b = ctx && ctx.bindings && ctx.bindings.get(n);
    if (isFunctionLikeBinding(b)) continue;                      // a called fn / module member
    if (ctx && ctx.fixedValues && ctx.fixedValues.has(n)) {      // a resolved constant
      env[n] = ctx.fixedValues.get(n); continue;
    }
    return null;                                                 // latent / fed / unknown → per-θ, use MC
  }
  return env;
}

// Push a scalar statistic of a vector down to its law before applying
// the weight. This avoids integrating in the full dimension for a
// coordinate projection or a sum of independent normals.
function projectedWeight(ir: any, ctx: any): number | null {
  const [fn, base] = ir.args;
  const { gaussianImage, iidCount, broadcastFactors } = require('./normalize-mass.ts');
  const score = fn.body.op === 'logdensityof' && fn.body.args[0]?.op === 'Normal'
    && fn.body.args[0].args?.length === 2 && fn.body.args[0].args[1].kind === 'lit' && fn.body.args[1].kind === 'lit';
  const op = score ? fn.body.args[0].args[0]
    : fn.body.op === 'pow' && fn.body.args[1].value === 2 ? fn.body.args[0] : fn.body;
  if (op === fn.body && ir.op === 'weighted' && ['add', 'mul'].includes(op.op)
      && op.args.length === 2 && op.args.every((x: any) => ['get','get_field'].includes(x.op)
        && x.args[0]?.name === fn.params[0] && x.args[1]?.kind === 'lit')) {
    const [a,b] = op.args;
    const project = (body: any) => projectedWeight({ ...ir, args: [{ ...fn,body },base] },ctx);
    if (op.op === 'mul' && a.args[1].value === b.args[1].value) {
      return project({ kind: 'call', op: 'pow', args: [a,{ kind: 'lit', value: 2 }] });
    }
    const x = project(a), y = project(b);
    if (x == null || y == null) return null;
    if (op.op === 'add') return empirical.logSumExp([x,y]);
    if (base.op === 'Dirichlet') {
      const alpha = require('./normalize-mass.ts').simplexParams(base,ctx);
      const total = alpha.reduce((s: number,p: number) => s+p,0);
      return x+y-Math.log1p(1/total);
    }
    if (!['joint','iid','broadcast'].includes(base.op) || base.selfThreaded) return null;
    // Projection integrals both include the full base mass. Count it once.
    const mass = base.op === 'broadcast' ? 0 : fixedComponentLogMass(base,ctx);
    return mass != null && Number.isFinite(mass) ? x+y-mass : null;
  }
  if (!['get', 'get_field', 'sum'].includes(op?.op) || op.args[0]?.kind !== 'ref'
      || op.args[0].name !== fn.params[0]) return null;
  const sum = op.op === 'sum', key = op.args[1]?.value;
  const ref = op.args[0];
  const body = score ? { ...fn.body, args: [{ ...fn.body.args[0], args: [ref,fn.body.args[0].args[1]] },fn.body.args[1]] }
    : op === fn.body ? ref : { ...fn.body, args: [ref,fn.body.args[1]] };
  const integrate = (law: any) => fixedComponentLogMass({ ...ir, args: [{ ...fn, body },law] }, ctx);
  const lit = (value: number) => ({ kind: 'lit', value });
  const call = (op: string, ...args: any[]) => ({ kind: 'call', op, args });
  if (!sum && ['Dirichlet', 'Multinomial'].includes(base.op)) {
    const p = require('./normalize-mass.ts').simplexParams(base, ctx);
    if (!p || !Number.isInteger(key) || key < 1 || key > p.length) return null;
    if (base.op === 'Multinomial') return integrate(call('Binomial',base.kwargs?.n ?? base.args[0],lit(p[key-1])));
    if (p.length === 1) return null;
    const rest = p.reduce((s: number,x: number,i: number) => i === key-1 ? s : s+x, 0);
    return integrate(call('Beta',lit(p[key-1]),lit(rest)));
  }
  const g = gaussianImage(base, ctx);
  if (g && (sum || Number.isInteger(key) && key >= 1 && key <= g.n)) {
    const row = new Float64Array(g.n);
    let mean = 0;
    for (let i = 0; i < g.n; i++) if (sum || i === key-1) {
      mean += g.mean[i];
      for (let j = 0; j < g.n; j++) row[j] += g.L[i*g.n+j];
    }
    return integrate(call('Normal', lit(mean), lit(row.reduce((s,v) => Math.hypot(s,v), 0))));
  }
  if (base.op === 'iid') {
    const n = iidCount(base);
    if (!n || base.args[1].kind !== 'lit') return null;
    const law = base.args[0], mass = fixedComponentLogMass(law, ctx);
    if (mass !== 0) return null;
    if (!sum) return Number.isInteger(key) && key >= 1 && key <= n ? integrate(law) : null;
    if (law.op === 'Normal') {
      const p = asScalarFactor(law, null, ctx.fixedValues);
      return p && integrate(call('Normal',lit(n*p.input.mu),lit(Math.sqrt(n)*p.input.sigma)));
    }
    if (op === fn.body && ir.op === 'weighted') {
      const value = integrate(law);
      return value == null ? null : value + Math.log(n);
    }
  }
  const laws = base.op === 'broadcast' ? broadcastFactors(base, ctx)
    : base.op === 'joint' ? base.fields?.map((f: any) => f.value) ?? base.args : null;
  if (laws?.length && !base.selfThreaded) {
    const masses = laws.map((law: any) => fixedComponentLogMass(law,ctx));
    if (!masses.every(Number.isFinite)) return null;
    const total = masses.reduce((x: number,y: number) => x+y,0);
    const coordinate = (i: number) => {
      const value = laws[i] && integrate(laws[i]);
      return value == null ? null : value + total - masses[i];
    };
    if (!sum) return coordinate(base.fields ? base.fields.findIndex((f: any) => f.name === key) : key-1);
    if (op === fn.body && ir.op === 'weighted') {
      const values = laws.map((_: any,i: number) => coordinate(i));
      if (!values.includes(null)) return empirical.logSumExp(values);
    }
  }
  return null;
}

// A fixed leaf contributes its probability mass, even below a scalar
// factor. Validate it as on the sampling path before using that identity.
function fixedComponentLogMass(ir: any, ctx: any, visit?: (k: number, logMass: number) => void): number | null {
  if (ir?.op === 'truncate') {
    const tilt = require('./tilt.ts');
    const ordered = tilt.orderedTruncation(ir);
    const leaf = ordered && require('./leaf-params.ts').leafParamIRs(ir.args[0].args[0]);
    if (leaf) {
      // §06. The permutation argument needs an actual continuous law.
      // Validate before the factorial shortcut erases its parameters.
      const { collectSelfRefs, resolveIRToValue } = require('./ir-shared.ts');
      leaf.paramIRs.forEach((param: any, i: number) => {
        if ([...collectSelfRefs(param)].some(name => !ctx?.fixedValues?.has(name))) return;
        const value = resolveIRToValue(param, ctx?.bindings, ctx?.fixedValues);
        require('./param-domains.ts').checkParam(leaf.kernel, leaf.entry.params[i], value);
        if (leaf.kernel === 'Normal' && !Number.isFinite(value)) {
          throw new Error(`totalmass: ordered Normal requires finite ${leaf.entry.params[i]} (spec §06)`);
        }
      });
      return -tilt.logFactorial(ordered.tiltLaw.n);
    }
    const box = productBoxLogMass(ir, ctx);
    if (box != null) return box;
    const counts = require('./discrete-product.ts');
    const atoms = counts.discreteInterval(ir, ctx?.fixedValues);
    if (atoms) return atoms.logFactor + counts.discreteProductLogZ([atoms], true, visit);
    // The scalar sampler also supplies CDFs outside the forward table.
    // Use their interval masses here so joint and iid compose them directly.
    const [law, set] = ir.args;
    const cdf = require('./forward-cdf.ts');
    const entry = require('./sampler-registry.ts').REGISTRY[law.op];
    if (entry && !entry.discrete && !entry.densityOnly && law.op !== 'Dirac' && !cdf.hasCdf(law.op)) {
      const { parseSetIR, scalarSetBounds } = require('./ir-shared.ts');
      const bounds = scalarSetBounds(parseSetIR(set, ctx?.bindings, ctx?.fixedValues));
      const leaf = asScalarFactor(law, null, ctx?.fixedValues);
      if (bounds && leaf) {
        const dist = new entry.Ctor(...entry.params.map((p: string) => leaf.input[p]));
        return bounds.integer ? -Infinity : Math.log(cdf.constructorInterval(law.op, dist, bounds.lo, bounds.hi).mass);
      }
    }
  }
  if (ir?.op === 'normalize') {
    const divisor = fixedComponentLogMass(ir.args[0], ctx);
    if (divisor == null) return null;
    if (!Number.isFinite(divisor)) throw new Error('normalize: total mass must be positive and finite (spec §06)');
    return 0;
  }
  if (ir?.op === 'Uniform' || ir?.op === 'Lebesgue') {
    const region = require('./normalize-mass.ts').scalarInterval(ir, ctx?.fixedValues);
    if (!region || !(region.hi > region.lo) || !Number.isFinite(region.hi - region.lo)) return null;
    return ir.op === 'Uniform' ? 0 : Math.log(region.hi - region.lo);
  }
  const node = { args: [ir] };
  const mass = weightedLebesgueQuadLogZ(node, ctx, true, visit) ?? weightedLeafQuadLogZ(node, ctx, true);
  if (mass != null) return mass;
  const leaf = asScalarFactor(ir, null, ctx?.fixedValues);
  if (!leaf) return null;
  require('./param-domains.ts').checkParams(leaf.kernel, Object.keys(leaf.input), leaf.input);
  return 0;
}

function weightedLebesgueQuadLogZ(node: any, ctx: any, allowZero = false,
  visit?: (k: number, logMass: number) => void): number | null {
  const { scalarInterval, fixedLogFactor, additiveTerms, emptyRestriction, massForm,
    checkWeightSupport } = require('./normalize-mass.ts');
  const truncated = massForm(node.args?.[0], ctx?.fixedValues, ctx?.bindings);
  // A pulled-back weight visits source atoms, not their output locations.
  if (node.args?.[0]?.args?.[1]?.op === 'pushfwd') visit = undefined;
  // A weight or a restriction on normalize(M) divides the new integral
  // by the original mass of M. Validate that divisor even on an empty cut.
  const baseIndex = truncated?.op === 'truncate' ? 0
    : ['weighted', 'logweighted'].includes(truncated?.op) ? 1 : -1;
  if (baseIndex >= 0 && truncated.args[baseIndex]?.op === 'normalize') {
    const args = truncated.args.slice();
    args[baseIndex] = args[baseIndex].args[0];
    const divisor = fixedComponentLogMass(args[baseIndex], ctx);
    if (divisor == null) return null;
    if (!Number.isFinite(divisor)) throw new Error('normalize: total mass must be positive and finite (spec §06)');
    const mass = fixedComponentLogMass({ ...truncated, args }, ctx,
      visit && ((k, lp) => visit(k, lp - divisor)));
    if (mass == null) return null;
    if (!allowZero && mass === -Infinity) throw new Error('normalize: zero mass (spec §06)');
    return mass - divisor;
  }
  // Image measures retain mass, and independent products multiply it.
  // A fixed integral inside either must not fall back to sampled weights.
  if (truncated?.op === 'pushfwd') {
    const fn = truncated.args[0];
    const map = truncated.bijection?.fForward ?? (fn?.op === 'functionof' && fn.params.length === 1
      && { body: fn.body, paramName: fn.params[0] });
    if (!map || require('./typeinfer.ts').mapDomainError(
      { op: 'functionof', params: [map.paramName], body: map.body }, truncated.args[1],
      (name: string) => ctx?.bindings?.get(name)?.ir, {forwardOnly:true})) return null;
    return fixedComponentLogMass(truncated.args[1], ctx);
  }
  if (truncated?.op === 'locscale' || truncated?.op === 'relabel') {
    return fixedComponentLogMass(truncated.args[0], ctx);
  }
  if (truncated?.op === 'joint' || truncated?.op === 'iid') {
    const iid = truncated.op === 'iid';
    const count = iid ? require('./normalize-mass.ts').iidCount(truncated) : 1;
    if (count == null) return null;
    if (count === 0) return 0;
    const factors = iid ? [truncated.args[0]] : truncated.fields?.map((f: any) => f.value) ?? truncated.args;
    let total = 0;
    for (const factor of factors) {
      const mass = fixedComponentLogMass(factor, ctx);
      if (mass == null) return null;
      total = productLogMass(total, mass);
    }
    if (!allowZero && !Number.isFinite(total)) throw new Error('normalize: total mass must be positive and finite (spec §06)');
    return total * count;
  }
  const terms = additiveTerms(truncated);
  if (terms) {
    const masses: number[] = [];
    for (const term of terms) {
      const mass = fixedComponentLogMass(term, ctx);
      if (mass == null) return null;
      masses.push(mass);
    }
    const total = empirical.logSumExp(masses);
    if (!allowZero && !Number.isFinite(total)) throw new Error('normalize: total mass must be positive and finite (spec §06)');
    return total;
  }
  if (truncated !== node.args?.[0]) {
    const child = { args: [truncated] };
    return weightedLebesgueQuadLogZ(child, ctx, allowZero, visit) ?? weightedLeafQuadLogZ(child, ctx, allowZero);
  }
  const weight = truncated?.op === 'weighted' || truncated?.op === 'logweighted';
  if (weight) checkWeightSupport(truncated, ctx?.fixedValues);
  const shift = fixedLogFactor(truncated, ctx?.fixedValues, true);
  if (shift === -Infinity || emptyRestriction(weight ? truncated.args[1] : truncated, ctx?.fixedValues)) {
    if (!allowZero) throw new Error('normalize: zero mass (spec §06)');
    return -Infinity;
  }
  if (shift != null) {
    const mass = fixedComponentLogMass(truncated.args[1], ctx, visit);
    if (mass == null) return null;
    if (!allowZero && mass === -Infinity) throw new Error('normalize: zero mass (spec §06)');
    return mass + shift;
  }
  const cut = weight ? truncated.args[1] : truncated;
  if (cut?.op === 'truncate') {
    const kept = require('./normalize-mass.ts').retainedPoint(cut.args[0], cut.args[1], ctx);
    if (kept === false) {
      if (!allowZero) throw new Error('normalize: zero mass (spec §06)');
      return -Infinity;
    }
    if (kept && !weight) return 0;
  }
  if (truncated?.op === 'truncate') {
    const weightFn = weightedBaseWeightFn(truncated.args?.[0]);
    if (!weightFn) {
      // §06. Restricting a constant multiple retains the multiplier.
      // A lifted IID restriction can still refer to named bounds or
      // parameters. Fold fixed numeric refs before the literal CDF pass.
      const fixed = require('./weight-breakpoints.ts').fixedWeightBody(truncated, '', ctx?.fixedValues);
      return require('./derivations.ts').closedFormLogTotalmass(fixed, ctx?.bindings, { truncate: true });
    }
    const env = weightedFixedWeightEnv(weightFn, ctx);
    if (env == null) return null;
    const resolved = { kind: 'call', op: 'normalize', args: [truncated] };
    resolveTruncateNormalizers(resolved, env, ctx);
    return resolved.op === 'logweighted' ? -resolved.args[0].value : null;
  }
  const inner = node.args && node.args[0];
  if (!inner || inner.kind !== 'call' || !['weighted', 'logweighted'].includes(inner.op)
      || !Array.isArray(inner.args) || inner.args.length !== 2) return null;
  const fn = inner.args[0];
  if (!fn || fn.kind !== 'call' || fn.op !== 'functionof'
      || !Array.isArray(fn.params) || fn.params.length !== 1 || !fn.body) return null;
  // Quadrature computes ∫ w dx. The normalizer needs ∫ w dM, including
  // the constant density of M and any scalar multiplier on that measure.
  let ref = inner.args[1];
  if (['iid', 'joint', 'pushfwd', 'broadcast', 'Dirichlet', 'Multinomial'].includes(ref?.op)) {
    const projected = projectedWeight(inner, ctx);
    if (projected != null) return projected;
  }
  let logDensity = 0;

  const weightFn = { paramNames: [fn.params[0]], body: fn.body };
  // Reducing the only axis of a vector literal applies the reducer
  // directly. Its name is not a free stochastic input to quadrature.
  if (fn.body.op === 'aggregate') {
    const [reducer, axes, item] = fn.body.args;
    if (reducer.kind === 'ref' && orchestrator.EVALUABLE_OPS.has(reducer.name)
        && axes.op === 'vector' && !axes.args.length && item.op === 'get' && item.args.length === 2
        && item.args[0].op === 'vector' && item.args[1].kind === 'axis') {
      weightFn.body = { kind: 'call', op: reducer.name, args: [item.args[0]] };
    }
  }
  const env = weightedFixedWeightEnv(weightFn, ctx);
  if (!env) return null;
  const counts = require('./discrete-product.ts');
  const { countWeight, decimalAtomWeight } = require('./weight-breakpoints.ts');
  const count = countWeight(ref, fn.body, fn.params[0], ctx?.fixedValues);
  if (count) {
    const { atoms } = count;
    // exp(log(w)) has the same zeros and tail bound as w on the lattice.
    const loggedWeight = inner.op === 'logweighted' && count.body.op === 'log';
    const body = loggedWeight ? count.body.args[0] : count.body;
    const log = inner.op === 'logweighted' && !loggedWeight;
    // A mapped count needs the forward image for each sampled value.
    const fold = ref.op !== 'pushfwd' && sharedVariateProductFold(inner);
    if (fold) {
      const factors = fold.factors.slice(1).map((m: any) => productFactor(m, null, ctx));
      if (factors.every(Boolean)) return counts.discreteProductLogZ([atoms, ...factors], allowZero, visit) + atoms.logFactor;
    }
    const mass = counts.weightedCountLogMass(atoms, (k: number, expr = body) => {
      env[fn.params[0]] = k;
      const value = decimalAtomWeight(expr, fn.params[0], k) ?? +require('./sampler.ts').evaluateExpr(expr, env);
      if (log && Number.isNaN(value)) throw new Error('logweighted: the weight evaluated to NaN');
      return log ? value : Math.log(quadratureWeight(value));
    }, { body, param: fn.params[0], log, visit: ref.op === 'pushfwd' ? undefined : visit });
    if (!allowZero && mass === -Infinity) throw new Error('normalize density: weighted mass is zero');
    if (mass == null) throw engineLimitation('a count weight with no implemented tail bound', 'totalmass', atoms.kernel);
    return mass + atoms.logFactor;
  }
  // Use the same exact product integral for totalmass and normalize.
  const fold = sharedVariateProductFold(inner);
  if (fold && fold.factors.every((m: any) => m.op === 'Normal')) {
    return productLogZ(fold.factors, fold.variate, null, ctx);
  }
  if (inner.op === 'logweighted') {
    if (fn.body.op !== 'logdensityof') return null;
    weightFn.body = { kind: 'call', op: 'exp', args: [fn.body] };
  }
  const interval = scalarInterval(ref, ctx?.fixedValues);
  if (interval && interval.lo < interval.hi) {
    const { leaf, forward, inverse, lo, hi } = interval;
    logDensity += interval.logFactor;
    // Probability cuts need both inverse tails too. A clipped quantile
    // turns a pole at a cut into a finite plateau.
    if (leaf.op !== 'Uniform' && leaf.op !== 'Lebesgue') return null;
    if (!Number.isFinite(inverse(hi) - inverse(lo))) return null;
    if (leaf.op === 'Uniform') {
      const original = scalarInterval(leaf, ctx?.fixedValues);
      logDensity -= Math.log(original.hi - original.lo);
    }
    // Integrate in the original coordinates, including the probability of
    // each retained piece. A reflection swaps the preimage endpoints.
    return logDensity + weightedBaseLogMass(weightFn, [lo, hi], env, ctx, forward === inverse ? undefined : (a, b) => {
      const x = inverse(a), y = inverse(b);
      const l = Math.min(x, y), h = Math.max(x, y);
      return { mass: h - l, point: u => forward(l + u * (h - l)) };
    }, allowZero, interval.boundary);
  }
  while (ref?.op === 'logweighted' || ref?.op === 'weighted') {
    const factor = fixedLogFactor(ref, ctx?.fixedValues);
    if (factor == null) return null;
    logDensity += factor;
    ref = ref.args[1];
  }
  if (!ref || ref.kind !== 'call' || (ref.op !== 'Lebesgue' && ref.op !== 'Uniform')) return null;
  const support = require('./reference-support.ts');
  const supp = support.supportArg(ref);
  const set = support.resolveSupport(supp, numericBoundValue);
  if (!set) return null;
  if (ref.op === 'Uniform') logDensity -= support.uniformLogVolume(set);
  const bounds = truncateSetBounds(supp);
  if (!bounds) {
    // A positional box of finite intervals: an ARRAY variate of up to three
    // axes. Without this arm its Z came from the materialise fallback, an
    // importance-sampling estimate over the sampled atoms — `v[1] + v[2]` over
    // [0, 1]² scored log-density 0.402 / 0.604 / 0.583 at N = 1 / 100 / 4000
    // against log 1.8 = 0.588.
    if (!supportIsArrayVariate(supp)) return null;
    const axes = set.kind === 'power' && set.rank === 1 && set.elem.kind === 'interval'
      && Number.isFinite(set.elem.lo) && Number.isFinite(set.elem.hi)
      && set.n > 0 && set.n <= TRUNCATE_DIM_CAP
      ? Array(set.n).fill({ lo: set.elem.lo, hi: set.elem.hi, kind: 'finite' })
      : parseTruncationBox(supp);
    if (!axes || axes.some((a) => a.kind !== 'finite')) return null;
    return logDensity + weightedBoxLogMass(weightFn, axes, env, ctx);
  }
  return allowZero ? null : logDensity + weightedBaseLogMass(weightFn, bounds, env, ctx);
}

const BOX_SEED: Record<number, number> = { 1: 8192, 2: 64, 3: 16 };

// log Z = log ∫_box w(v) dv for a θ-independent weight over a finite box of an
// ARRAY variate `v`. As in one dimension, the box is split at the weight's
// discontinuities and each cell integrated adaptively. Only an AXIS-ALIGNED
// discontinuity can be split at, one that depends on a single coordinate
// (`abs(2·v[1] - 1) < c`, `floor(4·v[2])`), so a weight that jumps along
// anything else (`v[1] + v[2] < 1`, `v in S`) is refused: the cubature's seeded
// grid steps over a narrow feature of that kind and returns a wrong Z with a
// small error estimate.
function weightedBoxLogMass(
  weightFn: { paramNames: string[]; body: any }, axes: TruncAxis[], theta: any, ctx: any,
): number {
  const { adaptiveCubature } = require('./quadrature.ts');
  const d = axes.length;
  const param = weightFn.paramNames[0];
  const env: Record<string, any> = {};
  if (theta && typeof theta === 'object') for (const k in theta) env[k] = theta[k];
  const points = axisCuts(weightFn.body, param, axes, env);
  const cuts = axes.map((a, k) => [a.lo, ...points[k], a.hi]);
  // Seed about 4096 cells over the whole box, BOX_SEED[d] per axis, so that a
  // narrow smooth feature is sampled before the error estimate is trusted. A
  // cell between cuts takes its share.
  const seedPerAxis = BOX_SEED[d] ?? 8;
  const perCell = Math.pow(3, d) + Math.pow(2, d);
  let Z = 0, err = 0;
  const idx = new Array(d).fill(0);
  for (;;) {
    const cellAxes: TruncAxis[] = idx.map((i, k) => ({ lo: cuts[k][i], hi: cuts[k][i + 1], kind: 'finite' }));
    const share = Math.max(...cellAxes.map((c, k) => (c.hi - c.lo) / (axes[k].hi - axes[k].lo)));
    const minDiv = Math.max(8, Math.ceil(seedPerAxis * share));
    const res = adaptiveCubature(makeIntegrandND(weightFn.body, weightFn.paramNames, cellAxes, theta, ctx, true),
      d, { tol: NORMALIZE_QUAD_TOL, minDiv, maxEvals: 200000 + Math.pow(minDiv, d) * perCell });
    Z += res.Z; err += res.err;
    let k = 0;
    while (k < d && ++idx[k] >= cuts[k].length - 1) { idx[k] = 0; k++; }
    if (k === d) break;
  }
  if (!(Z > 0)) {
    throw new Error('density: normalize(weighted(w, Lebesgue(box))) — normalizer Z = ∫ w dv is 0 '
      + '(an everywhere-zero weight over the box has no normalized density per spec §06)');
  }
  const relErr = err / Z;
  if (relErr > 1e-6) {
    throw new Error('density: normalize(weighted(w, Lebesgue(box))) — adaptive quadrature did not '
      + 'converge (rel-err ' + relErr.toExponential(2) + '), so Z = ∫ w dv is unresolved (spec §06)');
  }
  return Math.log(Z);
}

// Per-axis cuts of a weight over an array variate `v` on the box `axes`, at θ.
// A jump of one coordinate `v[k]` is solved as in one dimension
// (weight-breakpoints.ts). A jump that couples coordinates (`v[1] + v[2] < 1`)
// or tests the whole variate (`v in S`) is not axis-aligned, so the box cannot
// be split at it, and it refuses.
function axisCuts(body: any, param: string, axes: TruncAxis[], env: Record<string, any>): number[][] {
  const { weightDiscontinuities } = require('./weight-breakpoints.ts');
  const indexOf = (n: any): number => (n && n.kind === 'call' && n.op === 'get' && n.args?.length === 2
    && n.args[0]?.kind === 'ref' && n.args[0].name === param && n.args[1]?.kind === 'lit'
    && Number.isInteger(n.args[1].value) ? n.args[1].value : 0);
  // Does `n` read coordinate k (1-based), or the variate as a whole (k = 0
  // for any coordinate)?
  const reads = (n: any, k: number): boolean => {
    if (!n || typeof n !== 'object') return false;
    if (Array.isArray(n)) return n.some((c) => reads(c, k));
    const j = indexOf(n);
    if (j > 0) return k === 0 || j === k;
    if (n.kind === 'ref' && n.name === param) return true;
    for (const key in n) if (key !== 'loc' && key !== 'meta' && reads(n[key], k)) return true;
    return false;
  };
  return axes.map((axis, i) => {
    const k = i + 1;
    const d = weightDiscontinuities(body, (n: any) => indexOf(n) === k, (n: any) => reads(n, k));
    const coupled = [...d.cuts, ...d.steps.flatMap((st: any) => [st.a, st.b])].some((e) => reads(e, 0));
    if (!d.refuse && coupled) {
      d.refuse = 'a jump that couples coordinates of the variate, which is not axis-aligned';
    }
    return evaluateCuts(d, env, axis.lo, axis.hi, 'Lebesgue(box)');
  });
}

/** §06. A numerical limit cannot distinguish divergence from a slow tail. */
function unresolvedMass(reason: string, total = true) {
  return new Error(reason + '. A finite mass is unresolved'
    + (total ? '' : ' and normalize requires 0 < Z < ∞') + ' (spec §06)');
}

/** §06. Split each probability interval at its median. Finite endpoints
 * use ordinary distance; for an unbounded half use reciprocal distance
 * in units of its interquartile scale. Both put the tail at zero. */
function weightedLeafQuadLogZ(node: any, ctx: any, allowZero = false): number | null {
  const inner = node.args?.[0];
  if (!['weighted', 'logweighted'].includes(inner?.op) || inner.args?.length !== 2) return null;
  const [fn, ref] = inner.args;
  if (fn?.op !== 'functionof' || fn.params?.length !== 1 || !fn.body) return null;
  const interval = require('./normalize-mass.ts').scalarInterval(ref, ctx?.fixedValues);
  if (!interval || !(interval.lo < interval.hi)) return null;
  const { lo, hi, forward, inverse, leaf, logFactor } = interval;
  // A bounded flat reference can use the same log-scale quadrature as
  // other probability laws. Lebesgue measure retains the interval volume.
  const flat = leaf.op === 'Uniform' || leaf.op === 'Lebesgue'
    ? require('./normalize-mass.ts').scalarInterval(leaf, ctx?.fixedValues) : null;
  const base = flat && Number.isFinite(flat.hi - flat.lo)
    ? { kernel: 'Uniform', input: { lo: flat.lo, hi: flat.hi, support: [flat.lo, flat.hi] } } : asScalarFactor(leaf, null, ctx?.fixedValues);
  const cdf = require('./forward-cdf.ts');
  const { QUANTILE } = require('./inverse-cdf.ts');
  if (!base) return null;
  const { kernel, input } = base;
  let probability = (l: number, h: number) => cdf.intervalProbability(kernel, input, l, h);
  let quantile = (u: number, l: number, h: number) => cdf.truncatedQuantile(kernel, u, input, l, h);
  if (!cdf.hasCdf(kernel) || !QUANTILE[kernel]) {
    // These symmetric laws supply CDFs through the scalar sampler.
    // Reflect right tails to avoid subtracting nearly equal unit CDFs.
    if (!['GeneralizedNormal', 'VonMises'].includes(kernel)) return null;
    const entry = require('./sampler-registry.ts').REGISTRY[kernel];
    const dist = new entry.Ctor(...entry.params.map((p: string) => input[p]));
    probability = (l,h) => cdf.constructorInterval(kernel, dist, l, h).mass;
    quantile = (u,l,h) => cdf.constructorInterval(kernel, dist, l, h).quantile(u);
  }
  const param = fn.params[0];
  const env = weightedFixedWeightEnv({ paramNames: [param], body: fn.body }, ctx);
  if (!env) return null;
  if (ctx?.moduleRegistry) env.__moduleRegistry = ctx.moduleRegistry;
  const { evaluateExpr } = require('./sampler.ts');
  const { endpointIntegral, integral, logPeak } = require('./scalar-quadrature.ts');
  const log = inner.op === 'logweighted';
  const { centerWeight, translatedWeight, exponentialWeight, reduceWeight } = require('./weight-breakpoints.ts');
  const reduced = log ? fn.body : reduceWeight(fn.body,param);
  const weight = reduced.weightGuard ? reduced.args[evaluateExpr(reduced.args[0],env)?1:2] : reduced;
  const exponent = !log && exponentialWeight(weight, param);
  let exponential = !!exponent;
  let body = centerWeight(exponent || weight, param, env);
  const raw = (x: number) => {
    env[param] = forward(x);
    return +evaluateExpr(body, env);
  };
  const x = inverse(lo), y = inverse(hi);
  if (forward === inverse && !log && !exponential) {
    if (kernel === 'Exponential' && hi === Infinity) {
      const edge = Math.exp(-input.rate * lo);
      const wave = reciprocalWave(body, param, edge, input.rate);
      if (wave) {
        const failure = () => unresolvedMass('adaptive quadrature did not converge on an unbounded interval', allowZero);
        return logFactor + Math.log(edge) + Math.log(endpointIntegral(wave.density, NORMALIZE_QUAD_TOL, true, failure));
      }
    }
  }
  if (!log && !exponential && forward === inverse && lo === -hi
      && (kernel === 'Normal' && input.mu === 0
        || ['Cauchy', 'Laplace', 'Logistic'].includes(kernel) && input.location === 0 || kernel === 'StudentT')) {
    const even = symmetricWave(body, param);
    if (even != null) return logFactor + Math.log(even) + Math.log(probability(Math.min(x,y), Math.max(x,y)));
  }
  const cuts = [lo, ...weightCuts(body, param, env, lo, hi, kernel,
    u => forward(quantile(u, Math.min(x,y), Math.max(x,y))), log || exponential), hi];
  // The left and right quantiles of a two-sided exponential meet
  // at the location. Keep their changes of curvature on separate panels.
  if (kernel === 'Laplace') {
    const split = forward(input.location);
    if (lo < split && split < hi && !cuts.includes(split)) {
      cuts.splice(cuts.findIndex(c => c > split), 0, split);
    }
  }
  const constant = require('./piecewise-mass.ts').variesBetweenCuts(body, param, false) === null;
  // Discover cuts on the original weight. Evaluate the pieces with
  // the same log differences as the point score, even for close edges.
  const masses = cuts.slice(1).map((c,i) => {
    const a = inverse(cuts[i]), b = inverse(c);
    return probability(Math.min(a,b), Math.max(a,b));
  });
  const remote = forward === inverse && cdf.hasCdf(kernel)
    && masses.some(p => p < 2 ** -1022);
  // Even a single piece can lie entirely in the tail of a weight.
  // Convert after finding its cuts, before sampling any of its values.
  if (!log && !exponential) {
    const stable = exponentialWeight(body);
    if (stable) {
      body = stable;
      exponential = true;
    }
  }
  // If a panel probability loses precision, scale the product of
  // weight and density before exponentiating either factor.
  const level = (x: number) => raw(x) + (remote ? densityPrims.builtinLogdensityof(kernel, input, x) : 0);
  // Keep exponential factors in the log domain until the base density
  // has been included. A finite integrand can have an overflowing weight.
  const powers: { exponent: any; sign: number }[] = [];
  function residual(node: any, sign: number): any {
    // At a positive endpoint distance, powers may underflow before
    // division. Combine them with the log density before exponentiating.
    if (lo >= 0 && node.op === 'pow' && node.args[0].kind === 'ref'
        && node.args[0].name === param && node.args[1].kind === 'lit' && Number.isFinite(node.args[1].value)) {
      powers.push({ exponent: { kind: 'call', op: 'log', args: [node.args[0]] }, sign: sign * node.args[1].value });
      return { kind: 'lit', value: 1 };
    }
    if (node.op === 'exp') {
      powers.push({ exponent: node.args[0], sign });
      return { kind: 'lit', value: 1 };
    }
    if (node.op !== 'mul' && node.op !== 'divide') return node;
    return { ...node, args: [residual(node.args[0], sign),
      residual(node.args[1], node.op === 'mul' ? sign : -sign)] };
  }
  const factor = !log && !exponential && residual(body, 1);
  const parts: number[] = [];
  const tailBounds: number[] = [];
  // Resolve bounded pieces before either outer tail. Their mass gives
  // a scale for the absolute error on negligible oscillating tails.
  const order = cuts.slice(1).map((_, i) => i+1);
  // A likelihood parameter may lie on an excluded boundary. These
  // optional scale probes carry no probability. Interior nodes still
  // check every parameter.
  const edgeLevel = (point: number) => {
    if (Number.isFinite(point)) {
      try {
        const w = level(point);
        if (Number.isFinite(w)) return w;
      } catch (error) {
        if (!require('./param-domains.ts').isParameterDomainError(error)) throw error;
      }
    }
    return -Infinity;
  };
  const scales = (log || exponential) ? cuts.map(edge => edgeLevel(inverse(edge))) : null;
  if (scales) {
    const priority = (i: number) => Number.isFinite(inverse(cuts[i-1])) && Number.isFinite(inverse(cuts[i]))
      ? Math.max(scales[i-1], scales[i]) : -Infinity;
    order.sort((a,b) => priority(b) - priority(a));
  } else if (!Number.isFinite(inverse(cuts[0]))) order.push(order.shift()!);
  for (const i of order) {
    const a = inverse(cuts[i - 1]), b = inverse(cuts[i]);
    const l = Math.min(a, b), h = Math.max(a, b);
    const mass = masses[i-1];
    if (mass === 0 && !log && !exponential && forward === inverse && cdf.hasCdf(kernel)) {
      // A cut may be beyond the last representable quantile. Bound its
      // entire contribution before dropping it from the resolved mass.
      const logP = cdf.logIntervalProbability(kernel, input, l, h);
      const range = require('./weight-breakpoints.ts').weightRange(body, param, l, h);
      if (Number.isFinite(logP) && range && range[0] >= 0 && range[1] > 0 && Number.isFinite(range[1])) {
        tailBounds.push(logP + Math.log(range[1]));
        continue;
      }
    }
    if (mass === 0 && (log || exponential) && forward === inverse && parts.length) {
      // A remote mode may lie beyond the last representable quantile.
      // All polynomial maxima are cuts, so the endpoint maximum bounds
      // the entire piece (the unbounded end must tend to minus infinity).
      const { polynomialCoefficients, decimalWeight } = require('./weight-breakpoints.ts');
      const p = polynomialCoefficients(body, param);
      if (p && p.length >= 3) {
        const leading = decimalWeight(p[p.length-1], param, 0);
        const bound = (x: number) => Number.isFinite(x) ? raw(x) : leading * x**(p.length-1);
        if (Math.max(bound(l), bound(h)) < empirical.logSumExp(parts) + Math.log(NORMALIZE_QUAD_TOL)) continue;
      }
    }
    const ordered = (a: number, m: number, b: number) => l < a && a < m && m < b && b < h;
    // An explicit boundary and a weight cut can be adjacent floats.
    // Integrate in displacement from the cut while the base density
    // is flat to quadrature accuracy. Keep the full width in log space.
    // The CDF difference can itself round to zero on such a panel.
    const q1 = l + (h-l)/4, mid = l + (h-l)/2, q3 = h - (h-l)/4;
    if ((log || exponential) && forward === inverse && Number.isFinite(h-l) && h > l && !ordered(q1, mid, q3)) {
      const start = i === 1 ? h : l, width = i === 1 ? l-h : h-l;
      const translated = translatedWeight(body, param, start);
      const levels = [l, q1, mid, q3, h].map(x => densityPrims.builtinLogdensityof(kernel, input, x));
      const low = Math.min(...levels), high = Math.max(...levels);
      // Use the same log-scale rounding allowance as endpointIntegral.
      const tol = Math.max(NORMALIZE_QUAD_TOL, 8 * Number.EPSILON * Math.abs(low));
      const shift = Math.max(raw(l), raw(h));
      if (translated && Number.isFinite(tol) && high - low <= tol && Number.isFinite(shift)) {
        const area = integral((u: number) => {
          env[param] = width*u;
          return Math.exp(evaluateExpr(translated, env) - shift);
        }, 0, 1, 1, NORMALIZE_QUAD_TOL, 0, () => unresolvedMass('adaptive quadrature did not converge at a cut', allowZero));
        if (Number.isFinite(area) && area > 0) {
          parts.push(Math.log(h-l) + (low/2 + high/2) + shift + Math.log(area));
          continue;
        }
      }
    }
    const logMass = remote && (log || exponential) ? cdf.logIntervalProbability(kernel, input, l, h) : Math.log(mass);
    if (!Number.isFinite(logMass)) throw engineLimitation('weight quadrature', allowZero ? 'totalmass' : 'density',
      'the probability of a cut interval is outside the resolved floating-point range');
    const point = (u: number) => quantile(u, l, h);
    let center = point(0.5);
    let lower = point(0.25), upper = point(0.75);
    // Quartiles only set the integration coordinates. If the CDF
    // rounds them together, split a finite panel in x instead. The
    // integrand still includes the full density and Jacobian.
    if (!ordered(lower, center, upper) && (log || exponential) && Number.isFinite(h-l)) {
      center = mid;
      lower = q1;
      upper = q3;
    }
    if (!ordered(lower, center, upper)) {
      throw unresolvedMass('the conditional quartiles are indistinguishable', allowZero);
    }
    // Offset before exponentiation. Include the cuts themselves: a smooth
    // peak may have already underflowed at every interior seed.
    let shift = 0;
    if (log || exponential) {
      const mid = level(center);
      // Carry the largest resolved peak across pieces. Rescaling a
      // negligible flank in isolation can magnify its roundoff.
      const low = level(lower), high = level(upper);
      const values = [mid, low, high, scales![i-1], scales![i], parts[0]];
      // The weighted mode can lie far between a remote cut and all
      // three base quartiles. Include its log scale before integrating.
      if (remote && !constant) {
        const left = Number.isFinite(l), right = Number.isFinite(h);
        const peak = logPeak(level, left ? l : lower, right ? h : upper,
          left ? scales![i-1] : low, right ? scales![i] : high);
        values.push(peak.h);
        // A panel centred on the base median can miss a displaced
        // peak. Anchor both halves at the mode and choose steps
        // where the density retains at least half the peak height.
        // A bracket touching a cut can round its maximum one float
        // inside that cut. Only re-centre on a resolved interior mode.
        if (l < peak.low && peak.high < h && l < peak.mid && peak.mid < h
            && (peak.mid < lower || peak.mid > upper)
            && peak.h > Math.max(low, mid, high)) {
          const nearPeak = (end: number, step: number) => {
            if (Number.isFinite(end)) step = end / 2 - peak.mid / 2;
            while (Number.isFinite(step) && peak.mid + step !== peak.mid
                && level(peak.mid + step) < peak.h - Math.LN2) step /= 2;
            return peak.mid + step;
          };
          // A midpoint between adjacent floats rounds to an endpoint.
          // Keep the original panel if either new half loses its interior
          // point. The peak still contributes to the log scale above.
          const before = nearPeak(l, lower - center);
          const after = nearPeak(h, upper - center);
          if (ordered(before, peak.mid, after)) {
            lower = before;
            center = peak.mid;
            upper = after;
          }
        }
      }
      shift = Math.max(...values.filter(Number.isFinite));
      if (!Number.isFinite(shift)) {
        if (!allowZero && cuts.length === 2) throw engineLimitation('logweight quadrature', 'density',
          'cannot find a finite scale, so this normalizer is unresolved (spec §06)');
        shift = 0;
      }
    }
    if (constant) {
      const w = raw(center);
      parts.push(logMass + (log || exponential ? w : Math.log(quadratureWeight(w))));
      continue;
    }
    const tailError = () => unresolvedMass('adaptive quadrature did not converge on an unbounded interval', allowZero);
    const logpdfOffset = require('./sampler-registry.ts').REGISTRY[kernel]?.logpdfOffset;
    const value = (x: number, translated?: any, offset?: number, dx = 0) => {
      const lp = dx && logpdfOffset ? logpdfOffset(x, dx, input) : densityPrims.builtinLogdensityof(kernel, input, x);
      if (powers.length && !translated) {
        env[param] = forward(x);
        const terms = powers.map(p => p.sign * evaluateExpr(p.exponent, env));
        // Sum the large terms before the small ones. In particular keep
        // a Normal's log constant separate from its quadratic tail.
        if (kernel === 'Normal') {
          const z = ((x - input.mu) + dx) / input.sigma;
          terms.push(-0.5 * z * z, densityPrims.builtinLogdensityof(kernel, input, input.mu));
        } else terms.push(lp);
        terms.sort((a, b) => Math.abs(b) - Math.abs(a));
        const w = quadratureWeight(+evaluateExpr(factor, env));
        return Math.exp(terms.reduce((a,b) => a+b) + Math.log(w));
      }
      if (translated) env[param] = offset;
      const v = translated ? +evaluateExpr(translated, env) : raw(x);
      if (log || exponential) {
        const w = Math.exp(lp + v - shift);
        if (!Number.isFinite(w)) {
          if (log) throw engineLimitation('logweight quadrature', 'density',
            'exceeded its numeric range, so a finite normalizer cannot be resolved (spec §06)');
          throw tailError();
        }
        return w;
      }
      if (!Number.isFinite(v) && Number.isFinite(x)) {
        const scaled = scaledWeight(translated || body, lp, env);
        if (Number.isFinite(scaled)) return quadratureWeight(scaled);
      }
      return Math.exp(lp) * quadratureWeight(v);
    };
    const half = (end: number, quartile: number) => {
      // In either tail a Cauchy density is x^-2 times a smooth factor
      // of 1/x. A Pareto density has no residual after removing its power.
      if (forward === inverse && !log && !exponential) {
        const far = !Number.isFinite(end) && end * center > 0;
        const cauchy = kernel === 'Cauchy' || kernel === 'HalfCauchy';
        const near = end === 0 && Number.isFinite(densityPrims.builtinLogdensityof(kernel, input, 0));
        // The moment of order k exists only below the tail index.
        // Screen each summand even when the median is at zero and the
        // reciprocal map is used for the numerical integral.
        const index = cauchy ? 1 : kernel === 'StudentT' ? input.nu
          : kernel === 'Pareto' || kernel === 'InverseGamma' ? input.shape : null;
        if (index && !Number.isFinite(end) && !(far && (kernel === 'Pareto' || cauchy))) {
          powerTerms(body, param, env, quartile, index, tailError);
        }
        if (near || far && (kernel === 'Pareto' || cauchy)) {
          const failure = far ? tailError : () => unresolvedMass('adaptive quadrature did not converge at a cut', allowZero);
          const terms = powerTerms(body, param, env, center, near ? -1 : cauchy ? 1 : input.shape, failure);
          if (terms?.every(t => t.transform || t.constant)) {
            const density = (x: number) => Math.exp(densityPrims.builtinLogdensityof(kernel, input, x));
            const denominator = (r: number) => (center - (input.location ?? 0)*r)**2 + (input.scale*r)**2;
            return (u: number) => terms.reduce((sum, { mean, transform }) => {
              if (!transform) return sum + mean * mass/2;
              const { r, ratio } = transform(u);
              const base = near ? density(center*r) : density(center) * (cauchy ? denominator(1)/denominator(r) : 1);
              return sum + Math.abs(center) * mean * ratio * base;
            }, 0);
          }
        }
      }
      const scale = quartile - center;
      if (!Number.isFinite(end)) {
        return (u: number) => value(center + scale * (1/u - 1)) * Math.abs(scale) / (u*u);
      }
      // A wide cut can hide the bulk of the base next to the median.
      // Place the quartile at u = 1/2 when it is on the median's side,
      // and form displacements from whichever endpoint is closer.
      const width = center - end;
      const r = Math.min(1, Math.abs(scale / (quartile - end)));
      const translated = forward === inverse && translatedWeight(body, param, end);
      return (u: number) => {
        const v = (1 - u) * r, d = u + v;
        const jac = Math.abs(width) * r / (d*d);
        // Keep the rounding residual of the quadrature point. On a
        // short interval the rounded x alone discretizes a steep density.
        const origin = u <= v ? end : center;
        const step = u <= v ? width * u/d : -width * v/d;
        const x = origin + step;
        const dx = Math.abs(origin) >= Math.abs(step) ? step - (x - origin) : origin - (x - step);
        return value(x, translated, width * u/d, dx) * jac;
      };
    };
    const low = half(l, lower), high = half(h, upper);
    let sum = 0;
    if (!Number.isFinite(l) && !Number.isFinite(h)) {
      sum = endpointIntegral((u: number) => low(u) + high(u), NORMALIZE_QUAD_TOL, false, tailError, 0, false, shift);
    } else {
      // Resolve the finite cut before requiring relative accuracy on
      // a possibly negligible tail of the same piece.
      const halves = [[low, l], [high, h]] as const;
      const previous = !Number.isFinite(l) || !Number.isFinite(h) ? Math.exp(empirical.logSumExp(parts) - shift) : 0;
      for (const [f, end] of Number.isFinite(l) ? halves : [halves[1], halves[0]]) {
        const finite = Number.isFinite(end);
        const failure = finite ? () => unresolvedMass('adaptive quadrature did not converge at a cut', allowZero) : tailError;
        const regular = finite && Number.isFinite(scales?.[end === a ? i-1 : i] ?? edgeLevel(end))
          && Number.isFinite(densityPrims.builtinLogdensityof(kernel, input, end));
        sum += endpointIntegral(f, NORMALIZE_QUAD_TOL, finite, failure, Math.max(sum, previous), end === 0, shift, regular);
      }
    }
    parts.push(Math.log(sum) + shift);
  }
  const total = empirical.logSumExp(parts);
  if (tailBounds.length && !(empirical.logSumExp(tailBounds) < total + Math.log(NORMALIZE_QUAD_TOL)))
    throw unresolvedMass('the unresolved tail may contribute to the mass', allowZero);
  if (total === -Infinity) {
    const affine = require('./weight-breakpoints.ts').fixedAffine(body, param);
    if (log || exponential || !affine || affine.scale !== 0 || affine.shift !== 0) {
      throw engineLimitation('weight quadrature', 'density', 'no positive mass resolved at the quadrature nodes');
    }
    if (!allowZero) throw new Error('density: normalizer Z = ∫ w dB is 0');
  }
  return total + logFactor + (leaf.op === 'Lebesgue' ? Math.log(flat.hi - flat.lo) : 0);
}

// =====================================================================
// Shared-variate product_dist normalizer (§12)
// =====================================================================

// Walk a measure IR and rewrite every shared-variate product_dist normalizer
// `normalize(logweighted(functionof(Σ logdensityof(Mᵢ, x)), M0))` to the
// constant shift `logweighted(−logZ, <inner>)` evaluated at the point `theta`.
// −logZ is closed-form when every factor is a Normal over the shared variate
// (the product of Gaussians is Gaussian); counting bases use support sums,
// and other recognised continuous measures use quadrature. An unrecognised mix throws (not a
// silently-unnormalized density).
function resolveProductNormalizers(node: any, theta: any, ctx: any, seen?: any) {
  if (!node || typeof node !== 'object') return;
  seen = seen || new Set();
  if (seen.has(node)) return;
  seen.add(node);
  if (Array.isArray(node)) {
    for (const x of node) resolveProductNormalizers(x, theta, ctx, seen);
    return;
  }
  if (node.kind === 'call' && node.op === 'normalize'
      && Array.isArray(node.args) && node.args.length === 1) {
    const inner = node.args[0];
    const fold = sharedVariateProductFold(inner);
    // A fixed continuous weight has the same support and cuts as in
    // totalmass. Integrate there when the product has no closed form.
    const quadrature = fold && !theta && node.massFrom
      && fold.factors.some((m: any) => m.op !== 'Normal')
      && fold.factors.every((m: any) => ['select', 'superpose', 'logweighted', 'weighted'].includes(m.op)
        || require('./normalize-mass.ts').scalarInterval(m, ctx.fixedValues));
    if (fold && !quadrature) {
      const negLogZ = -productLogZ(fold.factors, fold.variate, theta, ctx);
      // The worker cannot resolve named measure values inside a weight. Keep
      // its numerator on the same expanded factors used for the support sum.
      inner.args[1] = orchestrator.expandMeasure(inner.args[1], ctx) || inner.args[1];
      for (const term of fold.terms) {
        term.args[0] = orchestrator.expandMeasure(term.args[0], ctx) || term.args[0];
      }
      // Rewrite IN PLACE: normalize(inner) → logweighted(−logZ, inner).
      node.op = 'logweighted';
      node.args = [{ kind: 'lit', value: negLogZ }, inner];
      delete node.massFrom;
      resolveProductNormalizers(inner, theta, ctx, seen);
      return;
    }
  }
  for (const k in node) {
    const v = node[k];
    if (v && typeof v === 'object') resolveProductNormalizers(v, theta, ctx, seen);
  }
}

// Recognise `logweighted(functionof(Σ logdensityof(Mᵢ, x)), M0)` and return the
// ordered factor measure IRs [M0, M1, …] plus the shared variate name; null if
// it isn't that shape.
function sharedVariateProductFold(inner: any): any {
  if (!inner || inner.kind !== 'call' || !['weighted', 'logweighted'].includes(inner.op)
      || !Array.isArray(inner.args) || inner.args.length !== 2) return null;
  const fn = inner.args[0];
  if (!fn || fn.kind !== 'call' || fn.op !== 'functionof' || !fn.body) return null;
  if (!Array.isArray(fn.params) || fn.params.length !== 1) return null;
  const variate = fn.paramKwargs?.[0] || fn.params[0];
  const factors = [inner.args[1]];
  const terms: any[] = [];
  const collect = (n: any): boolean => {
    if (n && n.kind === 'call' && n.op === 'add'
        && Array.isArray(n.args) && n.args.length === 2) {
      return collect(n.args[0]) && collect(n.args[1]);
    }
    if (n && n.kind === 'call' && n.op === 'logdensityof'
        && Array.isArray(n.args) && n.args.length === 2) {
      const point = n.args[1];
      if (point?.kind !== 'ref' || (point.name !== fn.params[0] && point.name !== variate)) return false;
      factors.push(n.args[0]);
      terms.push(n);
      return true;
    }
    return false;
  };
  const log = inner.op === 'logweighted' ? fn.body : fn.body.op === 'exp' && fn.body.args[0];
  return collect(log) ? { factors, variate, terms } : null;
}

// log Z for a shared-variate product of reference measures, at point `theta`.
// Closed form when every factor is a Normal (the product of Gaussians is
// Gaussian). Counting bases use support sums independently of plotting domains.
// Other continuous products retain the existing declared-domain quadrature.
function productLogZ(factorIRs: any[], variate: any, theta: any, ctx: any): number {
  const kernels = factorIRs.map((m) => productFactor(m, theta, ctx));
  if (kernels.some((k) => k == null)) {
    throw new Error('density: shared-variate product_dist factor is not a '
      + 'recognised scalar reference measure — cannot resolve its normalizer');
  }
  // §06 `tilt(M, B)` over a point mass B is that point mass, normalized by M's
  // density at the atom. An engine unable to evaluate the normalizer must
  // refuse the query (§06 `tilt`), and neither the support sum nor quadrature
  // here takes a point-mass base.
  if (kernels[0].kernel === 'Dirac') {
    throw new Error('density: refused a tilt onto a point mass: this engine does not evaluate '
      + 'the normalizer over a point mass (§06 `tilt`: an engine unable to evaluate the '
      + 'normalizer must refuse the query)');
  }
  // Reweighting retains the base reference measure (§06). A counting
  // measure needs a support sum, not midpoint integration of its PMF.
  // The declared plotting/domain interval does not truncate that support.
  const { lookupDistribution } = require('./sampler-registry.ts');
  const discrete = kernels.map((k: any) => lookupDistribution({ kind: 'call', op: k.kernel }).discrete);
  if (discrete[0]) {
    return require('./discrete-product.ts').discreteProductLogZ(kernels);
  }
  if (discrete.some(Boolean)) {
    throw new Error('normalize density: discrete PMF weight has zero mass on a continuous base');
  }
  if (kernels.every((k: any) => k.kernel === 'Normal')) {
    // Each pair contributes N(μ₁; μ₂, σ₁²+σ₂²) and leaves a normalized
    // Gaussian. Taking differences first avoids cancellation for narrow laws.
    let { mu, sigma } = kernels[0].input;
    let logZ = 0;
    for (const { input } of kernels.slice(1)) {
      const scale = Math.hypot(sigma, input.sigma);
      const delta = input.mu - mu;
      logZ -= Math.log(scale) + (Math.log(2 * Math.PI) + (delta / scale) ** 2) / 2;
      if (sigma < input.sigma) mu += delta * (sigma / scale) ** 2;
      else mu = input.mu - delta * (input.sigma / scale) ** 2;
      sigma *= input.sigma / scale;
    }
    return logZ;
  }
  return numericProductLogZ(kernels, variate, ctx);
}

// Product factors may remain named inside a weighting function. Resolve the
// measure first, then bind parameters at theta; never materialize random draws
// to guess a normalizer. Categorical has a scalar variate but a vector input.
function productFactor(m: any, theta: any, ctx: any): any {
  let k = orchestrator.expandMeasure(m, ctx) || m;
  while (k?.kind === 'call' && (k.op === 'relabel' || k.op === 'record')) {
    if (k.op === 'relabel') k = k.args?.[0];
    else if (k.fields?.length === 1) k = k.fields[0].value;
    else return null;
  }
  const bound = require('./leaf-params.ts').leafParamIRs(k);
  if (!bound) return null;
  const values = {
    has: (name: string) => Object.prototype.hasOwnProperty.call(theta || {}, name) || !!ctx.fixedValues?.has(name),
    get: (name: string) => Object.prototype.hasOwnProperty.call(theta || {}, name) ? theta[name] : ctx.fixedValues?.get(name),
  };
  const input: Record<string, any> = {};
  for (let i = 0; i < bound.paramIRs.length; i++) {
    const ir = bound.paramIRs[i];
    let value = resolveScalarAtPoint(ir, theta);
    if (!Number.isFinite(value)) {
      for (const ref of orchestrator.collectSelfRefs(ir)) {
        if (!values.has(ref) && ctx.bindings?.get(ref)?.phase === 'stochastic') {
          throw engineLimitation('a product normalizer depending on a live draw', 'density', ref);
        }
      }
      value = orchestrator.resolveIRToValue(ir, ctx.bindings, values);
    }
    if ((bound.kernel === 'Categorical' || bound.kernel === 'Categorical0') && i === 0) {
      const arr = Array.isArray(value) ? value : (value as any)?.data;
      if (!arr || !Array.from(arr).every(Number.isFinite)) return null;
      input.p = Array.from(arr);
    } else {
      if (typeof value !== 'number' || !Number.isFinite(value)) return null;
      input[bound.entry.params[i]] = value;
    }
  }
  return { kernel: bound.kernel, input };
}

// Numeric log ∫ ∏ᵢ gᵢ(x) dx over the variate's declared domain [lo, hi], by
// composite-midpoint quadrature of the (log-summed) integrand. The declared
// domain (HS3 `domains`) is the same bounded support ROOT integrates over.
const QUAD_POINTS = 8192;
function numericProductLogZ(kernels: any[], variate: any, ctx: any): number {
  const dom = resolveVariateInterval(ctx, variate);
  if (!dom) {
    throw new Error('density: numeric shared-variate product_dist normalizer '
      + 'needs the variate `' + variate + '` declared domain (an interval in a '
      + 'cartprod), which is not present in the model');
  }
  const [lo, hi] = dom;
  const dx = (hi - lo) / QUAD_POINTS;
  const logIntegrand = new Float64Array(QUAD_POINTS);
  for (let j = 0; j < QUAD_POINTS; j++) {
    const x = lo + (j + 0.5) * dx;
    let s = 0;
    for (const k of kernels as any[]) {
      s += densityPrims.builtinLogdensityof(k.kernel, k.input, x);
    }
    logIntegrand[j] = s;
  }
  // log ∫ ≈ log( Σ exp(logf_j) · dx ) = logsumexp(logf) + log(dx).
  return empirical.logSumExp(logIntegrand) + Math.log(dx);
}

// If `m` (a factor measure IR) is a scalar reference-measure kernel over the
// shared variate, return { kernel, input } where `input` is the kernel-input
// record resolved at `theta` (a plain {param: value} map), keyed by the leaf's
// DECLARED parameter names. Peels the record/relabel wrapper the §12 lowering
// may put around a variate-keyed factor. Returns null for an unrecognised /
// multivariate factor.
//
// Parameters bind through `leaf-params.leafParamIRs`, so the POSITIONAL spelling
// `Normal(0.0, 1.0)` and the keyword `Normal(mu = 0.0, sigma = 1.0)` reach the
// same route — §04 makes them one call. Reading `kwargs` alone declined the
// positional spelling and every consumer here then either refused the model or
// kept a wrong mass; see that module's header for the four measured rows.
function asScalarFactor(m: any, theta: any, fixedValues?: any): any {
  let k = m;
  while (k && k.kind === 'call' && (k.op === 'relabel' || k.op === 'record')) {
    if (k.op === 'relabel') { k = k.args && k.args[0]; continue; }
    if (Array.isArray(k.fields) && k.fields.length === 1) { k = k.fields[0].value; continue; }
    return null;
  }
  const { leafParamIRs } = require('./leaf-params.ts');
  const bound = leafParamIRs(k);
  if (!bound) return null;
  const input: Record<string, number> = {};
  for (let i = 0; i < bound.entry.params.length; i++) {
    let v = resolveScalarAtPoint(bound.paramIRs[i], theta);
    if (!Number.isFinite(v) && fixedValues) v = require('./ir-shared.ts').resolveConstant(bound.paramIRs[i], new Map(), new Set(), fixedValues);
    if (!Number.isFinite(v)) return null;
    input[bound.entry.params[i]] = v;
  }
  return { kernel: bound.kernel, input };
}

// Resolve the variate's declared domain [lo, hi] from a `cartprod` binding
// whose field for `variate` is an `interval(lo, hi)` (HS3 `domains`). Returns
// null if no such interval is declared.
function resolveVariateInterval(ctx: any, variate: any): [number, number] | null {
  if (!ctx || !ctx.bindings || typeof ctx.bindings.forEach !== 'function' || variate == null) {
    return null;
  }
  let found: [number, number] | null = null;
  ctx.bindings.forEach((binding: any) => {
    if (found) return;
    const ir = binding && (binding.ir || binding.rhs || binding.value);
    if (!ir || ir.kind !== 'call' || ir.op !== 'cartprod' || !Array.isArray(ir.fields)) return;
    for (const f of ir.fields) {
      if (f.name === variate && f.value && f.value.op === 'interval'
          && Array.isArray(f.value.args) && f.value.args.length === 2) {
        const lo = f.value.args[0], hi = f.value.args[1];
        if (lo && lo.kind === 'lit' && hi && hi.kind === 'lit') {
          found = [+lo.value, +hi.value];
          return;
        }
      }
    }
  });
  return found;
}

// Resolve a scalar kwarg IR (a literal or a parameter ref) against the fixed
// point θ (a record of the kernel's free parameters).
function resolveScalarAtPoint(ir: any, theta: any): number {
  if (!ir) return NaN;
  if (ir.kind === 'lit') return +ir.value;
  if (ir.kind === 'ref' && theta && typeof theta === 'object'
      && Object.prototype.hasOwnProperty.call(theta, ir.name)) {
    return +theta[ir.name];
  }
  return NaN;
}

function matJointLikelihoodDensity(d: any, ctx: any) {
  // logdensityof(joint_likelihood(L1, …, Lk), θ): a joint likelihood is the
  // product of independent terms, so its log-density at θ is the SUM of the
  // per-term log-densities (spec §06). Each sub is scored by the standalone
  // likelihood-density path; θ is projected onto each sub's own params
  // inside matLikelihoodDensity (a sub may declare fewer params than θ
  // carries — e.g. an auxiliary constraint touching one nuisance).
  const N = ctx.sampleCount;
  return Promise.all((d.subs || []).map((sub: any) =>
    matLikelihoodDensity({ ...sub, kind: 'likelihood_density', pointIR: d.pointIR }, ctx)
  )).then((measures: any[]) => {
    const out = new Float64Array(N);
    for (const m of measures) {
      const s = m.samples;
      for (let i = 0; i < N; i++) out[i] += s[i];
    }
    return scalarMeasureN(out, { logWeights: null, logTotalmass: 0, n_eff: N });
  });
}

async function matPosteriorDensity(d: any, ctx: any) {
  // logdensityof(bayesupdate(L, prior), θ) (#309). Per spec §06
  // `bayesupdate(L, prior) ≡ logweighted(fn(logdensityof(L, _)), prior)`, so the
  // posterior's log-density at θ is `logdensityof(L, θ) + logdensityof(prior, θ)`.
  // Score the two independently — the likelihood via the standalone likelihood-
  // density path (feeds the kernel's params EXPLICITLY from θ), the prior via the
  // generic logdensityof path (scores the prior measure's density at θ) — and sum
  // the per-atom scalars. Both produce a broadcast-constant per-atom scalar; the
  // sum is the posterior density. This is exactly what the determiniser-then-eval
  // route (det-js) computes, applied natively.
  //
  // A `joint_likelihood` L carries per-term resolutions in `subs` instead of
  // one body; each term scores through the same standalone path and the sum
  // extends over all of them (spec §06 "Combining likelihoods"), so a
  // multi-instrument posterior scores like a single-term one.
  const N = ctx.sampleCount;
  const terms: any[] = (Array.isArray(d.subs) ? d.subs : [d]).map((term: any) =>
    ({ ...term, kind: 'likelihood_density', pointIR: d.pointIR }));
  const prior = d.imagePrior ?? await matLogdensityof({
    kind: 'logdensityof', measureName: d.priorName, obsIR: d.pointIR,
  } as any, ctx);
  // The likelihood kernel only needs to be defined on the prior's support.
  if (prior.samples[0] === -Infinity && prior.samples.every((x: number) => x === -Infinity)) {
    return scalarMeasureN(new Float64Array(N).fill(-Infinity), { logWeights: null, logTotalmass: 0, n_eff: N });
  }
  const measures = await Promise.all(terms.map((t: any) => matLikelihoodDensity(t, ctx)));
  const out = new Float64Array(N);
  for (const m of [...measures, prior]) {
    const s = m.samples;
    // A term materialised at N=1 broadcasts its value across all atoms.
    for (let i = 0; i < N; i++) out[i] += s[s.length === 1 ? 0 : i];
  }
  return scalarMeasureN(out, { logWeights: null, logTotalmass: 0, n_eff: N });
}

// logdensityof(M, θ) for M a weighted / logweighted / superpose tree over named
// posteriors. Spec §06: weighted(w, M) has density w·p_M, logweighted(g, M)
// has density exp(g)·p_M, superpose(M₁, …) has density Σ p_Mᵢ. Posterior
// leaves score through matPosteriorDensity, other leaves through the generic
// logdensityof path, and the tree combines their per-atom log-densities.
function matPosteriorDensityTree(d: any, ctx: any) {
  const N = ctx.sampleCount;
  const column = (m: any) => {
    const s = m.samples, out = new Float64Array(N);
    for (let i = 0; i < N; i++) out[i] = s[s.length === 1 ? 0 : i];
    return out;
  };
  const scalarAt = (ir: any, what: string): number => {
    const v = orchestrator.resolveIRToValue(ir, ctx.bindings, ctx.fixedValues, true);
    const x = typeof v === 'number' ? v : (isValue(v) && v.data.length === 1 ? v.data[0] : null);
    if (x == null || !Number.isFinite(x)) {
      throw new Error('logdensityof over a posterior: the ' + what + ' must be a fixed number here; '
        + 'a weight that depends on the variate or on a parameter is an engine limitation');
    }
    return x;
  };
  const refs = require('./measure-reference.ts');
  const env = Object.fromEntries(ctx.fixedValues);
  const reference = (node: any): any => {
    if (node.op === 'pushfwd') return refs.fieldMap(reference(node.inner),node.map,env).reference;
    if (node.inner) return reference(node.inner);
    if (node.parts) return refs.common(node.parts.map(reference));
    return refs.describe(orchestrator.expandMeasure(node.priorName ?? node.name, ctx),
      (name:string) => ctx.bindings.get(name)?.ir, env);
  };
  const score = (node: any, pointIR = d.pointIR): Promise<Float64Array> => {
    if (node.op === 'pushfwd') {
      // Invert independent field maps, retaining the prior's coordinate blocks.
      const ref = reference(node.inner);
      const observed = orchestrator.resolveIRToValue(pointIR, ctx.bindings, ctx.fixedValues, true);
      const fields = [];
      let volume = 0;
      const { entries,hole } = refs.fieldMap(ref,node.map,env);
      const mixed = entries.some((e:any)=>refs.hasAtoms(e.from));
      for (const entry of entries) {
        const y = observed[entry.name];
        const { fInv, logVolume } = entry.bijection;
        const index = entry.to.atoms?.findIndex((a:any)=>refs.matches(y,a)) ?? -1;
        const x = index >= 0 ? entry.from.atoms[index]
          : require('./sampler.ts').evaluateExpr(fInv.body,{ ...env, [hole]: y });
        if (!mixed) volume += require('./density.ts').pushfwdLogVolume(logVolume,x,env,entry.from);
        fields.push({ name:entry.key,value:{ kind:'lit',value:x } });
      }
      const preimage = { kind: 'call', op: 'record', fields };
      if (mixed) {
        // Score the prior in the image and the likelihood at its preimage.
        // Two different output floats may invert to the same point.
        const name = node.inner.priorName ?? node.inner.name;
        const prior = name && orchestrator.expandMeasure(name,ctx);
        if (prior?.op !== 'joint' || !prior.fields) throw new Error('density: unsupported image of a coupled mixed prior');
        const image = { ...prior, fields:entries.map((e:any) => {
          const law = prior.fields.find((p:any)=>p.name===e.key).value;
          return { name:e.name, value:{ kind:'call', op:'pushfwd', args:[e.bijection.fForward,law], bijection:e.bijection } };
        }) };
        return matLogdensityof({ kind:'logdensityof',measureName:name,obsIR:pointIR } as any,ctx,image)
          .then((imagePrior:any) => node.inner.op === 'posterior'
            ? matPosteriorDensity({ ...node.inner,pointIR:preimage,imagePrior },ctx) : imagePrior)
          .then(column);
      }
      return score(node.inner, preimage).then(col => col.map(v => v - volume));
    }
    if (node.op === 'posterior') {
      return matPosteriorDensity({ ...node, pointIR: pointIR }, ctx).then(column);
    }
    if (node.op === 'measure') {
      return matLogdensityof({ kind: 'logdensityof', measureName: node.name, obsIR: pointIR } as any, ctx).then(column);
    }
    if (node.op === 'weighted' || node.op === 'logweighted') {
      let shift: number;
      try {
        const w = scalarAt(node.weightIR, node.op === 'weighted' ? 'weight' : 'log-weight');
        shift = node.op === 'weighted' ? Math.log(w) : w;
      } catch (err) { return Promise.reject(err); }
      return score(node.inner, pointIR).then((c) => { for (let i = 0; i < N; i++) c[i] += shift; return c; });
    }
    // superpose: log Σ exp(column), per atom.
    const own = node.parts.map(reference);
    const common = refs.common(own);
    const point = orchestrator.resolveIRToValue(pointIR, ctx.bindings, ctx.fixedValues, true);
    return Promise.all(node.parts.map((part: any) => score(part, pointIR))).then((cols: Float64Array[]) => {
      for (let i = 0; i < cols.length; i++) {
        if (!refs.contributes(own[i], common, point)) cols[i].fill(-Infinity);
      }
      const out = new Float64Array(N);
      for (let i = 0; i < N; i++) {
        let mx = -Infinity;
        for (const c of cols) if (c[i] > mx) mx = c[i];
        if (mx === -Infinity) { out[i] = -Infinity; continue; }
        let s = 0;
        if (common.crossing) s = refs.crossingSum(common, (k:number) => Math.exp(cols[k][i] - mx));
        else for (const c of cols) s += Math.exp(c[i] - mx);
        out[i] = mx + Math.log(s);
      }
      return out;
    });
  };
  return score(d.tree).then((out) => scalarMeasureN(out, { logWeights: null, logTotalmass: 0, n_eff: N }));
}

// =====================================================================
// Totalmass — surface the tracked logTotalmass as a per-atom value
// =====================================================================

// §06. Conditional observations in successive updates multiply on the
// same prior. Keep that draw identity when marginalizing the joint law.
function logEvidence(ir: any, name: string, ctx: any): number | null {
  const { fixedLogFactor } = require('./normalize-mass.ts');
  let shift = 0;
  const observations: any[] = [];
  for (;;) {
    let d = ctx.derivations[name];
    while (d?.kind === 'alias') d = ctx.derivations[d.from];
    const factor = fixedLogFactor(ir, ctx.fixedValues, true);
    if (factor != null && d?.kind === 'weighted') {
      shift += factor;
      ir = ir.args[1];
    } else if (ir?.op === 'bayesupdate' && d?.kind === 'bayesupdate') {
      for (const part of d.subs ?? [d]) {
        const update = { ...d, ...part, subs: undefined };
        const node = clm.lowerMeasure(part.bodyIR || part.bodyName, ctx, { derivation: update, density: true });
        if (!node) return null;
        let obs = orchestrator.resolveIRToValue(part.obsIR, ctx.bindings, ctx.fixedValues);
        // Naming one observation preserves its density (§06). Peel matching
        // labels together, including nested arrays held in a fixed record.
        let body = node.body;
        while ((body.op === 'record' || body.op === 'joint') && body.fields?.length === 1) {
          const field = body.fields[0];
          const labels = Object.keys(obs ?? {});
          if (labels.length !== 1 || labels[0] !== field.name) return null;
          obs = require('./ir-shared.ts').valueToPlain(obs[field.name]);
          body = field.value;
        }
        observations.push({ node: { ...node, body }, obs, update });
      }
      ir = ir.args[1];
    } else break;
    name = d.from;
  }
  if (!observations.length || ir?.op !== 'joint' || !ir.fields) return null;
  const { node, obs, update } = observations[0];
  const fields = ir.fields.map((f: any) => f.name);
  // Only reuse the model DAG if the supplied prior is precisely the
  // named draws. An inline replacement prior has its own distribution.
  if (ir.fields.every((f: any) => f.source === f.name)
      && observations.every(o => o.node.inputs.every((i: any) => i.source.kind === 'fixed'
        || i.source.kind === 'boundary' && i.source.field === i.name && fields.includes(i.name)))) {
    let body = node.body, point = obs;
    if (observations.length > 1) {
      body = { kind: 'call', op: 'joint', args: observations.map(o => o.node.body) };
      point = observations.map(o => o.obs);
    }
    const lg = require('./linear-gaussian.ts');
    const marginal = lg.normalMarginal(body, fields, ctx, new Set(), {
      keyOf: (x: string) => x, componentKeys: body.op === 'joint' ? body.args?.map((_: any, i: number) => '%obs:' + i) : null,
    });
    if (marginal.gaussian) return shift + lg.scoreGaussianMarginal(marginal.gaussian, point);
  }
  if (observations.length === 1 && fields.length === 2 && node.body.op === 'Normal' && Number.isFinite(obs)) {
    // Y | X,T ~ N(a(T)X+b(T),s(T)). Integrate an independent Normal
    // coordinate X analytically, leaving one scalar integral over T.
    const [mu,sigma] = require('./leaf-params.ts').leafParamIRs(node.body).paramIRs;
    const lit = (value: number) => ({ kind: 'lit', value });
    const call = (op: string, ...args: any[]) => ({ kind: 'call', op, args });
    const square = (x: any) => call('pow', x, lit(2));
    for (const i of [0,1]) {
      const x = ir.fields[i], t = ir.fields[1-i];
      if (x.value.op !== 'Normal' || orchestrator.collectSelfRefs(t.value).has(x.name)) continue;
      const p = asScalarFactor(x.value, null, ctx.fixedValues);
      const line = require('./weight-breakpoints.ts').affineParts(mu,x.name);
      if (!p || !line || !(p.input.sigma > 0)) continue;
      const support = require('./normalize-mass.ts').scalarInterval(t.value,ctx.fixedValues);
      if (!(sigma.kind === 'lit' && sigma.value > 0)
          && !(sigma.kind === 'ref' && sigma.name === t.name && support?.lo >= 0)) continue;
      const mean = call('add',line.shift,call('mul',line.scale,lit(p.input.mu)));
      const variance = call('add',square(sigma),square(call('mul',line.scale,lit(p.input.sigma))));
      const distance = call('divide', square(call('sub',lit(obs),mean)),variance);
      const score = call('mul',lit(-0.5),call('add',distance,call('log',call('mul',lit(2*Math.PI),variance))));
      const body = require('./ir-walk.ts').mapIRScoped(score, (n: any, bound: Set<string>) =>
        n.kind === 'ref' && n.name === t.name && !bound.has(n.name) ? { ...n,ns: '%local' } : n);
      const fn = { kind: 'call', op: 'functionof', params: [t.name], body };
      const value = fixedComponentLogMass(call('logweighted', fn,t.value),ctx);
      if (value != null) return shift + value;
    }
  }
  if (observations.length !== 1) return null;
  const evidence = scalarLogEvidence(update, ir, ctx, node, obs);
  return evidence == null ? null : shift + evidence;
}

// §06. Lower one fixed parameter likelihood to the same log weight
// used by IS, then integrate over the supplied prior field.
function scalarLogEvidence(update: any, prior: any, ctx: any, node: any, obs: any): number | null {
  if (update?.kind !== 'bayesupdate' || update.subs || update.params?.length !== 1) return null;
  const input = node?.inputs.filter((i: any) => i.source?.kind === 'boundary');
  if (input?.length !== 1 || input[0].source.from !== update.from) return null;
  const { source } = input[0];
  const name = source.localAlias ?? input[0].name;
  if (prior?.op !== 'joint' || prior.fields?.length !== 1 || prior.fields[0].name !== source.field) return null;
  return scalarLogPredictive(name, prior.fields[0].value, ctx, node.body, obs);
}

/** §06. The same integral gives posterior evidence and the marginal density
 * of an observation with one hidden parent. Integrate all cells together. */
function scalarLogPredictive(name: string, prior: any, ctx: any, law: any, obs: any): number | null {
  const { fixedLogFactor, additiveTerms, simplexParams } = require('./normalize-mass.ts');
  const recurse = (body: any, y = obs) => scalarLogPredictive(name, prior, ctx, body, y);
  const factor = fixedLogFactor(law,ctx.fixedValues,true);
  if (factor != null) {
    const value = recurse(law.args[1]);
    return value == null ? null : value + factor;
  }
  const terms = additiveTerms(law);
  if (terms && terms.every((m: any) => m.op === 'Normal' || m.args?.[1]?.op === 'Normal')) {
    const masses = terms.map((m: any) => recurse(m));
    return masses.includes(null) ? null : empirical.logSumExp(masses);
  }
  const map = law.bijection?.fForward;
  if (law.op === 'pushfwd' && map?.body.op === 'exp' && map.body.args[0]?.name === map.paramName
      && law.args[1].op === 'Normal' && obs > 0) {
    const value = recurse(law.args[1], Math.log(obs));
    return value == null ? null : value - Math.log(obs);
  }
  // For a truncated Normal location likelihood, first combine the
  // uncut likelihood and prior. Integrate the reciprocal acceptance
  // probability over that posterior, with the two tails kept separate.
  if (prior.op === 'Normal' && law.op === 'normalize' && law.args[0]?.op === 'truncate'
      && law.args[0].args[0].op === 'Normal' && Number.isFinite(obs)) {
    const [normal,set] = law.args[0].args;
    const shared = require('./ir-shared.ts');
    const range = shared.scalarSetBounds(shared.parseSetIR(set,ctx.bindings,ctx.fixedValues));
    const [mu,sigma] = require('./leaf-params.ts').leafParamIRs(normal).paramIRs;
    const s = shared.resolveConstant(sigma,ctx.bindings,new Set(),ctx.fixedValues);
    const line = require('./weight-breakpoints.ts').fixedAffine(mu,name);
    const p = asScalarFactor(prior,null,ctx.fixedValues);
    if (!p || !(p.input.sigma > 0) || !line?.scale || !(s > 0) || !range || range.integer
        || !(range.lo < range.hi)) return null;
    if (!shared.inSetBounds(obs,range)) return -Infinity;
    const m = line.shift + line.scale*p.input.mu;
    const sd = Math.abs(line.scale)*p.input.sigma, width = Math.hypot(sd,s);
    const location = m + (obs-m)*(sd/width)**2, scale = s*(sd/width);
    const { QUANTILE } = require('./inverse-cdf.ts');
    const { logIntervalProbability } = require('./forward-cdf.ts');
    const inverse = (x: number) => Math.exp(-logIntervalProbability('Normal',
      { mu: x, sigma: s }, range.lo, range.hi));
    const correction = require('./scalar-quadrature.ts').endpointIntegral((u: number) => {
      const delta = QUANTILE.Normal(u/2, { mu: 0, sigma: scale });
      return (inverse(location+delta) + inverse(location-delta))/2;
    },1e-12,false,() => engineLimitation('totalmass','truncated Normal likelihood'),0,true);
    return Math.log(correction) + densityPrims.builtinLogdensityof('Normal',{ mu: m,sigma: width },obs);
  }
  // The predictive covariance for Y = a X + b + L Z adds a
  // rank-one term from the scalar Normal prior on X.
  const offsets = law.bijection?.paramIRs?.b;
  if (prior.op === 'Normal' && offsets?.op === 'vector' && Array.isArray(obs)) {
    const p = asScalarFactor(prior, null, ctx.fixedValues);
    const lines = offsets.args.map((x: any) => require('./weight-breakpoints.ts').fixedAffine(x,name));
    if (!p || !(p.input.sigma > 0) || lines.some((x: any) => !x)) return null;
    const b = { ...offsets, args: lines.map((x: any) => ({ kind: 'lit', value: x.shift + x.scale*p.input.mu })) };
    const bijection = { ...law.bijection, paramIRs: { ...law.bijection.paramIRs, b } };
    const g = require('./normalize-mass.ts').gaussianImage({ ...law, bijection },ctx);
    if (!g || g.n !== obs.length) return null;
    const cov = lines.map((x: any,i: number) => lines.map((y: any,j: number) => {
      let v = x.scale*y.scale*p.input.sigma**2;
      for (let k = 0; k < g.n; k++) v += g.L[i*g.n+k]*g.L[j*g.n+k];
      return v;
    }));
    return require('./linear-gaussian.ts').scoreGaussianMarginal({ mean: Array.from(g.mean), cov },obs);
  }
  if (prior.op === 'Dirichlet' && ['Categorical', 'Categorical0', 'Multinomial'].includes(law.op)) {
    const multi = law.op === 'Multinomial';
    const p = law.kwargs?.p ?? law.args[multi ? 1 : 0];
    const alpha = simplexParams(prior,ctx);
    if (!alpha || p?.kind !== 'ref' || p.name !== name) return null;
    const total = alpha.reduce((s: number,x: number) => s+x, 0);
    if (!multi) return Math.log((alpha[obs - Number(law.op === 'Categorical')] ?? 0)/total);
    // Multinomial coefficient times B(α + counts)/B(α).
    const n = require('./ir-shared.ts').resolveConstant(law.kwargs?.n ?? law.args[0],ctx.bindings,new Set(),ctx.fixedValues);
    if (!Number.isSafeInteger(n) || n <= 0 || !Array.isArray(obs) || obs.length !== alpha.length) return null;
    if (obs.some(x => !Number.isSafeInteger(x) || x < 0) || obs.reduce((a,b) => a+b,0) !== n) return -Infinity;
    const lg = require('@stdlib/math-base-special-gammaln');
    return obs.reduce((s,x,i) => s + lg(alpha[i]+x) - lg(alpha[i]) - lg(x+1), lg(total) - lg(total+n) + lg(n+1));
  }
  const iid = law.op === 'iid', broadcast = law.op === 'broadcast';
  const data = ((iid || broadcast) && Array.isArray(obs) ? obs : [obs]).map(x => typeof x === 'boolean' ? Number(x) : x);
  const { iidCount } = require('./normalize-mass.ts');
  if (!data.length || !data.every(Number.isFinite) || iid && data.length !== iidCount(law)) return null;
  // With no collection operands, broadcast is one scalar call (§04).
  const axis = prior.op === 'iid' ? iidCount(prior) : Array.isArray(obs) ? undefined : 1;
  const laws = broadcast ? clm.broadcastFactors(law, ctx, axis)
    : data.map(() => iid ? law.args[0] : law);
  if (laws?.length !== data.length) return null;
  const leaf = require('./leaf-params.ts').leafParamIRs(laws[0]);
  if (!leaf) return null;
  // Outside parameter-independent support the integrand is identically
  // zero. Numerical integration cannot locate a finite log-density there.
  if (leaf.entry.discrete && data.some(y => !Number.isInteger(y) || y < 0
      || leaf.kernel === 'Bernoulli' && y > 1)) return -Infinity;
  const support = require('./transforms.ts').SUPPORT_BY_DIST[leaf.kernel]?.();
  if (support?.kind === 'positive' && data.some(y => y < 0)) return -Infinity;
  if (support?.kind === 'interval' && data.some(y => y < support.a || y > support.b)) return -Infinity;

  // N(y; a*x+b, s) = N(x; (y-b)/a, s/|a|) / |a|. Reuse the
  // Gaussian product integral or the counting-reference support sum.
  const lit = (value: number) => ({ kind: 'lit', value });
  if (!broadcast && leaf.kernel === 'Normal' && (prior.op === 'Normal' || orchestrator.DISCRETE_DISTRIBUTIONS.has(prior.op))) {
    const { fixedWeightBody, fixedAffine } = require('./weight-breakpoints.ts');
    const [mu, scale] = leaf.paramIRs;
    const line = fixedAffine(fixedWeightBody(mu, name, ctx.fixedValues), name);
    const sigma = require('./ir-shared.ts').resolveConstant(scale, ctx.bindings, new Set(), ctx.fixedValues);
    if (line?.scale && sigma > 0) {
      const kernel = productFactor(prior, null, ctx);
      if (!kernel) return null;
      require('./param-domains.ts').checkParams(kernel.kernel, Object.keys(kernel.input), kernel.input);
      const width = sigma / Math.abs(line.scale);
      const centers = data.map(y => (y - line.shift) / line.scale);
      if (!(width > 0) || !Number.isFinite(width) || !centers.every(Number.isFinite)) return null;
      const factors = centers.map(x => ({ kind: 'call', op: 'Normal', args: [lit(x), lit(width)] }));
      return productLogZ([prior, ...factors], name, null, ctx) - data.length * Math.log(Math.abs(line.scale));
    }
  }
  const point = { kind: 'ref', ns: '%local', name };
  const scores = data.map((y,i) => {
    const measure = require('./ir-walk.ts').mapIRScoped(laws[i], (n: any, bound: Set<string>) =>
      n.kind === 'ref' && n.name === name && !bound.has(name) ? point : n);
    return { kind: 'call', op: 'logdensityof', args: [measure, lit(y)] };
  });
  if (broadcast && prior.op === 'iid' && iidCount(prior) === data.length
      && law.args.slice(1).some((a: any) => a.kind === 'ref' && a.name === name)
      && law.args.slice(1).every((a: any) => a.kind === 'lit' || a.kind === 'ref')) {
    let mass = 0;
    for (const body of scores) {
      const fn = { kind: 'call', op: 'functionof', params: [name], body };
      const part = fixedComponentLogMass({ kind: 'call', op: 'logweighted', args: [fn, prior.args[0]] }, ctx);
      if (part == null) return null;
      mass += part;
    }
    return mass;
  }
  const body = scores
    .reduce((a: any, b: any) => ({ kind: 'call', op: 'add', args: [a, b] }));
  const fn = { kind: 'call', op: 'functionof', params: [name], body };
  return fixedComponentLogMass({ kind: 'call', op: 'logweighted', args: [fn, prior] }, ctx);
}

// A weight or restriction on lawof(y) acts on the marginal of y.
// Eliminate hidden parameters before integrating the scalar observation.
function marginalMassForm(ir: any, ctx: any, name: string) {
  const index = ir?.op === 'truncate' ? 0 : ['weighted', 'logweighted'].includes(ir?.op) ? 1 : -1;
  if (index < 0) return ir;
  const law = ir.args[index];
  const lit = (value: number) => ({ kind: 'lit', value });
  const call = (op: string, ...args: any[]) => ({ kind: 'call', op, args });
  const replace = (m: any) => ({ ...ir, args: index ? [ir.args[0],m] : [m,ir.args[1]] });
  const chainName = ctx.derivations[name]?.from;
  const chain = ctx.derivations[chainName];
  // Repeating a draw in a value does not create independent factors.
  // Only collapse aliases of the same stochastic binding. In joint(M,M)
  // the two calls to the measure M are independent.
  if (law?.op === 'joint') {
    let source = chain;
    while (source?.kind === 'alias') source = ctx.derivations[source.from];
    const names: string[] = source?.elems ?? Object.values(source?.fields ?? {});
    const draws = names.filter(n => ctx.bindings.get(n)?.phase === 'stochastic');
    if (new Set(draws).size < draws.length) {
      if (!index && ir.args[1].op === 'ordered') return call('superpose');
      if (new Set(names).size !== 1) throw engineLimitation('totalmass','partly shared coordinates');
      const atom = law.fields?.[0]?.value ?? law.args[0];
      if (!index) {
        const cut = ir.args[1];
        if (cut.op === 'cartpow') return call('truncate',atom,cut.args[0]);
        if (cut.op === 'cartprod') {
          const parts = cut.fields?.map((f: any) => f.value) ?? cut.args;
          return parts.reduce((m: any,set: any) => call('truncate',m,set),atom);
        }
      } else if (ir.args[0].op === 'functionof') {
        const fn = ir.args[0];
        const ref = { kind: 'ref', ns: '%local', name: fn.params[0] };
        const copies = law.fields ? { kind: 'call', op: 'record', fields: law.fields.map((f: any) => ({ name: f.name, value: ref })) }
          : call('vector', ...names.map(() => ref));
        const body = require('./ir-walk.ts').mapIRScoped(fn.body,(n: any,bound: Set<string>) => {
          if (n?.kind === 'ref' && n.name === ref.name && !bound.has(n.name)) return copies;
          if (n?.args?.[0] === copies && n.args[1]?.kind === 'lit' && ['get','get_field'].includes(n.op)) return ref;
          return n;
        });
        return call(ir.op, { ...fn,body }, atom);
      }
      throw engineLimitation('totalmass','shared coordinates');
    }
  }
  if (chain?.kind === 'jointchain') {
    // A weight on the last coordinate uses the same marginal as
    // kchain. Let CLM preserve the identities of the previous draws.
    let fn = ir.args[0];
    if (!chain.marginalize) {
      if (!index || fn?.op !== 'functionof' || chain.labels) return ir;
      const stat = fn.body.op === 'pow' ? fn.body.args[0] : fn.body;
      if (stat.op !== 'get' || stat.args[0]?.name !== fn.params[0]
          || stat.args[1]?.value !== chain.steps.length) return ir;
      fn = { ...fn, body: stat === fn.body ? stat.args[0] : call('pow', stat.args[0], fn.body.args[1]) };
    }
    const derivations = { ...ctx.derivations, [chainName]: { ...chain, marginalize: true } };
    const reduce = clm.lowerMeasure(chainName, { ...ctx, derivations }, { density: true })?.reduce;
    const g = reduce?.gaussian;
    if (reduce?.logShift !== 0 || !g || g.mixture || g.mean.length !== 1 || !(g.cov[0][0] > 0)) return ir;
    const result = replace(call('Normal', lit(g.mean[0]), lit(Math.sqrt(g.cov[0][0]))));
    if (index) result.args[0] = fn;
    return result;
  }
  if (!['Normal', 'Poisson'].includes(law?.op)) return ir;
  const refs = [...orchestrator.collectSelfRefs(law)].filter(n => ctx.bindings.get(n)?.phase === 'stochastic');
  if (!refs.length || refs.some(n => ctx._boundaryNames?.has(n))) return ir;
  if (law.op === 'Normal') {
    const lg = require('./linear-gaussian.ts');
    const g = lg.normalMarginal(law, refs, ctx, new Set(), { keyOf: (name: string) => name }).gaussian;
    if (g && !g.mixture && g.mean.length === 1 && g.cov[0][0] > 0) {
      return replace(call('Normal', lit(g.mean[0]), lit(Math.sqrt(g.cov[0][0]))));
    }
  }
  if (refs.length !== 1) return ir;
  const source = orchestrator.expandMeasure(refs[0], ctx);
  const params = require('./leaf-params.ts').leafParamIRs(law)?.paramIRs;
  if (params?.[0]?.kind !== 'ref' || params[0].name !== refs[0]) return ir;
  // Conditional second moment E[Y²|X] = X² + σ².
  const fn = ir.args[0];
  if (law.op === 'Normal' && ir.op === 'weighted' && fn?.body?.op === 'pow'
      && fn.body.args[0].name === fn.params[0] && fn.body.args[1]?.value === 2) {
    const sigma = require('./ir-shared.ts').resolveConstant(params[1],ctx.bindings,new Set(),ctx.fixedValues);
    if (sigma > 0 && Number.isFinite(sigma)) {
      return { ...ir, args: [{ ...fn, body: call('add',fn.body,lit(sigma*sigma)) }, source] };
    }
  }
  if (law.op === 'Poisson' && source?.op === 'Gamma') {
    const gamma = require('./leaf-params.ts').leafParamIRs(source);
    if (gamma) return replace(call('NegativeBinomial', ...gamma.paramIRs));
  }
  return ir;
}

/** §06. A positive order probability must not become a zero mass. */
function totalMassValue(ir: any, logMass: number) {
  const mass = Math.exp(logMass);
  if (ir?.op === 'truncate' && ir.args[1]?.op === 'ordered' && Number.isFinite(logMass) && mass === 0) {
    throw engineLimitation('totalmass', 'ordered IID', 'the positive mass is below floating-point range');
  }
  return mass;
}

function matTotalmass(d: DerivationTotalmass, ctx: any) {
  // Neither reference volume nor an IID permutation mass requires samples.
  const { expandMeasureIR, closedFormLogTotalmass } = require('./derivations.ts');
  const ir = marginalMassForm(expandMeasureIR(d.measureName, ctx.derivations, undefined, ctx.bindings), ctx, d.measureName);
  if (['weighted', 'logweighted', 'superpose', 'select', 'joint', 'iid', 'pushfwd', 'locscale', 'relabel'].includes(ir?.op)
      || ir?.op === 'truncate' && ['weighted', 'logweighted', 'superpose', 'select', 'Dirac', 'pushfwd', 'truncate', 'normalize'].includes(ir.args[0]?.op)) {
    const logMass = weightedLebesgueQuadLogZ({ args: [ir] }, ctx, true)
      ?? weightedLeafQuadLogZ({ args: [ir] }, ctx, true);
    if (logMass != null) return Promise.resolve(scalarMeasureN(new Float64Array(ctx.sampleCount).fill(Math.exp(logMass)),
      { logWeights: null, logTotalmass: 0, n_eff: ctx.sampleCount }));
  }
  const evidence = ['bayesupdate', 'weighted', 'logweighted'].includes(ir?.op)
    ? logEvidence(ir, d.measureName, ctx) : null;
  const exact = evidence ?? (ir?.op === 'truncate' ? fixedComponentLogMass(ir, ctx) : null)
      ?? closedFormLogTotalmass(ir, ctx.bindings, { truncate: ir?.op === 'truncate' });
  let hasReference = false;
  require('./ir-walk.ts').walkIR(ir, (n: any) => { if (n.op === 'Lebesgue') hasReference = true; });
  if (evidence != null || exact === Infinity || exact === -Infinity || ((hasReference || ir?.op === 'truncate') && exact != null)) {
    const mass = totalMassValue(ir, exact);
    return Promise.resolve(scalarMeasureN(new Float64Array(ctx.sampleCount).fill(mass),
      { logWeights: null, logTotalmass: 0, n_eff: ctx.sampleCount }));
  }
  // The ensemble's retained fraction or mean weight is a random
  // estimate. It is not the scalar integral requested by totalmass.
  if (exact == null) {
    const unresolved = (node: any): boolean => {
      if (!node || node.op === 'normalize') return false;
      if (node.op === 'bayesupdate') return true;
      if (node.op === 'truncate') {
        // The primitive sampler also supplies registered CDFs which
        // are not in the forward differentiation table.
        const leaf = require('./leaf-params.ts').leafParamIRs(node.args[0]);
        if (leaf && !leaf.entry.discrete && !orchestrator.collectSelfRefs(node).size
            && require('./ir-shared.ts').scalarSetBounds(require('./ir-shared.ts').parseSetIR(node.args[1],ctx.bindings))) return false;
        // Restrict the base before checking a callable weight. In particular,
        // a cut on a point is deterministic on either side of the weight.
        const form = require('./normalize-mass.ts').massForm(node, ctx.fixedValues, ctx.bindings);
        return form.op === 'truncate' ? fixedComponentLogMass(form, ctx) == null : unresolved(form);
      }
      if (['weighted', 'logweighted'].includes(node.op) && node.args[0]?.op === 'functionof') {
        let random = false;
        require('./ir-walk.ts').walkIR(node.args[1], (n: any) => {
          if (n.op !== 'Dirac' && (require('./leaf-params.ts').leafParamIRs(n)
              || ['Lebesgue', 'MvNormal', 'Dirichlet', 'Multinomial', 'broadcast'].includes(n.op))) random = true;
        });
        if (random) return true;
      }
      // §06. Each summand needs a mass, including the branches of a
      // lowered select. An ensemble's accepted fraction cannot certify it.
      let missing = false;
      require('./ir-walk.ts').forEachIRChild(node, (child: any) => {
        if (!missing) missing = unresolved(child);
      });
      return missing;
    };
    if (unresolved(ir)) {
      const route = ir.op === 'bayesupdate' ? 'posterior evidence integral'
        : ir.op === 'select' && !ir.selectorName ? 'superpose' : ir.op === 'iid' ? 'composite iid' : ir.op;
      throw engineLimitation('totalmass', route, 'the measure carries an uncertified mass');
    }
  }
  return ctx.getMeasure(d.measureName).then((m: any) => {
    // `null` is an UNCERTIFIED mass, not 0. Exponentiating it answered a
    // confident 1 for every composite iid whose product mass the algebra could
    // not certify. §06 gives that mass a value, so the gap is this engine's:
    // an ENGINE LIMITATION, not a model error. Every other reader propagates
    // the null (`massOf` / `addMass`); this query is where it surfaces.
    if (shared.massOf(m) === null) {
      throw engineLimitation('totalmass', 'composite iid',
        'measure "' + d.measureName + '" carries an uncertified mass, and '
        + 'answering 1 would be a wrong scalar rather than a missing one');
    }
    const N = ctx.sampleCount;
    const tm = Math.exp(typeof m.logTotalmass === 'number' ? m.logTotalmass : 0);
    const samples = new Float64Array(N);
    samples.fill(tm);
    return scalarMeasureN(samples, {
      logWeights: null,
      logTotalmass: 0,
      n_eff: N,
    });
  });
}

// =====================================================================
// Resolve-then-literalise specs (audit M3)
// =====================================================================
//
// (The former select runtime-weight resolver — a POOLED P̂(true)
// frequency estimated once from the selector ensemble — is retired:
// a deterministic-given-θ selector now carries EXACT per-atom
// indicator logweight IRs straight from classifyIfelse, audit M2.)

// normalize(M) nodes whose −log Z is NOT closed-form carry a massFrom
// spec ({ref: <inner binding>}) — see expandMeasure's normalize case
// (audit M3).
function collectNormalizeMassNodes(node: any, out: any, seen: any) {
  if (!node || typeof node !== 'object') return;
  if (seen.has(node)) return;
  seen.add(node);
  if (Array.isArray(node)) {
    for (const x of node) collectNormalizeMassNodes(x, out, seen);
    return;
  }
  // BPP owns exact intensity normalization, including named massFrom nodes.
  if (node.kind === 'call' && node.op === 'BinnedPoissonProcess') return;
  if (node.kind === 'call' && node.op === 'normalize' && node.massFrom) {
    out.push(node);
  }
  for (const k in node) {
    const v = node[k];
    if (v && typeof v === 'object') collectNormalizeMassNodes(v, out, seen);
  }
}

// Resolve each massFrom-carrying normalize node by materialising its
// inner measure ONCE and reading the TRACKED logTotalmass (truncate's
// accept-rate estimate, weighted's algebraic shift, …), then rewrite the
// node IN PLACE to the same logweighted(−logZ, inner) form the
// closed-form expansion emits — one downstream representation, the
// worker never sees a mass-carrying normalize. The in-place mutation is
// safe because the body is freshly built per lowerMeasure call (no
// cache; the CLM mutation-hazard rule).
// The in-place rewrite below is only sound while each node it touches is
// PRIVATE to `measureIR` — reachable from no persistent binding IR, and by
// exactly one path within the body. Both hold because a mass-carrying
// `normalize` node is minted by `expandMeasure` per call rather than spliced
// from a binding, so `inlineBoundaryDerivations` (which shares structure with
// its input wherever it can) never aliases one.
//
// That is an invariant of two modules acting together, so it is checkable
// rather than obvious. Opt in with `ctx.auditRewriteTargets` and it is
// verified before the first mutation; the check is off by default and costs
// nothing when off. `test/normalize-rewrite-privacy.test.ts` turns it on.
function assertRewriteTargetsPrivate(nodes: any[], measureIR: any, ctx: any) {
  const irWalk = require('./ir-walk.ts');
  const bindingNodes = new Set<any>();
  if (ctx && ctx.bindings && typeof ctx.bindings.forEach === 'function') {
    ctx.bindings.forEach((b: any) => {
      if (!b || !b.ir) return;
      (function go(n: any) {
        if (!n || typeof n !== 'object' || bindingNodes.has(n)) return;
        bindingNodes.add(n);
        irWalk.forEachIRChild(n, go);
      })(b.ir);
    });
  }
  const paths = new Map<any, number>();
  (function go(n: any) {
    if (!n || typeof n !== 'object') return;
    paths.set(n, (paths.get(n) || 0) + 1);
    irWalk.forEachIRChild(n, go);
  })(measureIR);
  for (const node of nodes) {
    if (bindingNodes.has(node)) {
      throw new Error('density: refusing to rewrite normalize(' + node.op
        + ') in place — the node is reachable from a persistent binding IR, so '
        + 'the rewrite would corrupt the binding');
    }
    const n = paths.get(node) || 0;
    if (n > 1) {
      throw new Error('density: refusing to rewrite normalize(' + node.op
        + ') in place — the node is reachable by ' + n + ' paths in the body, '
        + 'so rewriting one position would silently change the others');
    }
  }
}

function resolveNormalizeMasses(measureIR: any, ctx: any): Promise<any> {
  // Fixed products use this direct-density route rather than likelihood theta
  // substitution. Resolve their support sums before the empirical mass fallback.
  resolveProductNormalizers(measureIR, null, ctx);
  const nodes: any[] = [];
  collectNormalizeMassNodes(measureIR, nodes, new Set());
  if (nodes.length === 0) return Promise.resolve(measureIR);
  if (ctx && ctx.auditRewriteTargets) {
    assertRewriteTargetsPrivate(nodes, measureIR, ctx);
  }
  // First pass: per-θ normalizer when the inner is a recognised
  // superpose-of-weighted probability measures (Z depends on the latent
  // weights); rewrite to logweighted(−log Z(θ), inner) without materialising.
  // Only un-recognised nodes reach the materialise/constant-bake fallback.
  const needMaterialise: any[] = [];
  const samplerLib = require('./sampler.ts');
  for (const node of nodes) {
    const boxMass = productBoxLogMass(node.args[0], ctx);
    const logMassExpr = boxMass == null ? logTotalMassExpr(node.args[0]) : { kind: 'lit', value: boxMass };
    // Per-θ normalizer when the inner is a recognised superpose-of-weighted
    // probability measures (Z depends on the latent weights); else materialise.
    if (logMassExpr != null) {
      node.op = 'logweighted';
      node.args = [{ kind: 'call', op: 'neg', args: [logMassExpr] }, node.args[0]];
      delete node.massFrom;
      // The shift is `-log Z`, so §06's "If Z = 0 or Z = ∞, the result is
      // undefined" shows up as a non-finite shift. Mark the node so the
      // density walker refuses it there rather than adding ±∞ to the inner
      // log-density and returning NaN — the materialise path below already
      // has its own loud error for the same condition.
      node.fromNormalize = true;
      continue;   // do NOT add this node to the materialise list
    }
    if (canDeferTruncateNormalizer(node.args[0])) {
      delete node.massFrom;
      continue;
    }
    // #322: normalize(weighted(w, Lebesgue(interval))) with a θ-independent
    // weight → deterministic quadrature Z (∫ w over the interval), instead of
    // the seeded Monte-Carlo materialise below.
    const quadLogZ = weightedLebesgueQuadLogZ(node, ctx);
    if (quadLogZ != null) {
      node.op = 'logweighted';
      node.args = [{ kind: 'lit', value: -quadLogZ }, node.args[0]];
      delete node.massFrom;
      continue;
    }
    // Resolve the same per-θ box integral as sampling and MCMC. Gate on
    // θ-dependence explicitly: the fixed-weight route can also decline boxes.
    const crnShape = crnRecognize(node);
    // Over the node budget this THROWS rather than returning null: the constant
    // bake below is the pooled mass, which is wrong at every θ but one.
    const box = (crnShape && crnWeightIsThetaDependent(crnShape, ctx))
      ? crnNormalizeDensity(node)
      : null;
    if (box != null) {
      node.op = 'logweighted';
      node.args = [{ kind: 'call', op: 'neg', args: [box.logMass] }, box.inner];
      delete node.massFrom;
      // Same mark the closed-form mass rewrite carries: Z = 0 makes the shift
      // +∞ and §06 leaves normalize undefined there, so the walker must refuse
      // rather than add ±∞ to the inner log-density.
      node.fromNormalize = true;
      continue;
    }
    const leaf = leafNormalization(node, ctx);
    if (leaf != null) {
      node.op = 'logweighted';
      node.args = [{ kind: 'call', op: 'neg', args: [leaf.logMass] }, leaf.inner];
      delete node.massFrom;
      node.fromNormalize = true;
      continue;
    }
    // A θ-INDEPENDENT weight over a continuous scalar probability LEAF (not a
    // Lebesgue box): Z = ∫ w dB is one deterministic quadrature, so take it
    // instead of the seeded importance-sampling estimate the materialise
    // fallback below reads off the ensemble's tracked logTotalmass.
    const leafLogZ = weightedLeafQuadLogZ(node, ctx);
    if (leafLogZ != null) {
      node.op = 'logweighted';
      node.args = [{ kind: 'lit', value: -leafLogZ }, node.args[0]];
      delete node.massFrom;
      continue;
    }
    assertFixedMassFallback(node.args[0], ctx, 'density');
    needMaterialise.push(node);
  }
  if (needMaterialise.length === 0) return Promise.resolve(measureIR);
  const { massFromMeasures } = require('./normalize-mass.ts');
  return massFromMeasures(needMaterialise, ctx)
    .then((measures: any[]) => {
      for (const [i, node] of needMaterialise.entries()) {
        const M = measures[i];
        const logZ = M && typeof M.logTotalmass === 'number' ? M.logTotalmass : null;
        if (logZ == null || !Number.isFinite(logZ)) {
          throw new Error('normalize density: unsupported normalization: cannot determine a finite positive mass');
        }
        const inner = node.args[0];
        node.op = 'logweighted';
        node.args = [{ kind: 'lit', value: -logZ }, inner];
        delete node.massFrom;
      }
      return measureIR;
    });
}

// =====================================================================
// matLogdensityof — broadcast logdensityof over prior atoms
// =====================================================================

// A check on an observed draw is a predicate on the supplied point.
// Preserve the original draw identities for marginalization. In particular,
// a predicate cannot obtain a hidden parent from the caller's sample cloud.
function checkedObservation(name: string, ctx: any) {
  const { bindings, derivations } = ctx;
  const law = bindings?.get(name)?.ir;
  if (law?.op !== 'lawof' || law.args?.[0]?.ns !== 'self') return;
  const output = law.args[0].name;
  const record = derivations[output]?.kind === 'record' ? derivations[output] : null;
  const checks: any[] = [];
  const observed = new Map<string, string | undefined>();
  function original(id: string, field?: string) {
    while (!observed.has(id)) {
      observed.set(id, field);
      let ir = bindings.get(id)?.ir;
      while (ir?.op === 'checked') {
        checks.push(ir.kwargs?.condition ?? ir.args[1]);
        ir = ir.kwargs?.value ?? ir.args[0];
      }
      if (ir?.ns !== 'self') break;
      id = ir.name;
    }
    return id;
  }
  const fields: Record<string, string> = {};
  if (record) {
    for (const key of Object.keys(record.fields)) fields[key] = original(record.fields[key], key);
  }
  const from = original(output);
  if (!checks.length) return;
  const stripped = new Map(bindings);
  const defs = { ...derivations };
  if (record) {
    defs[output] = { ...record, fields };
    const b = bindings.get(output);
    stripped.set(output, { ...b, ir: { ...b.ir, fields: b.ir.fields.map((f: any) =>
      ({ ...f, value: { ...f.value, name: fields[f.name] } })) } });
  }
  defs[name] = { ...defs[name], from };
  stripped.set(name, { ...bindings.get(name), ir: { ...law, args: [{ ...law.args[0], name: from }] } });
  return {
    ctx: { ...ctx, derivations: defs, bindings: stripped },
    check(point: any) {
      const values = new Map(ctx.fixedValues);
      for (const [id, field] of observed) values.set(id, field === undefined ? point : point[field]);
      for (const predicate of checks) {
        const test = inlineBoundaryDerivations(predicate, new Set(observed.keys()), ctx);
        for (const ref of orchestrator.collectSelfRefs(test)) {
          if (!observed.has(ref) && bindings.get(ref)?.phase === 'stochastic') {
            throw engineLimitation('a check on an integrated draw', 'density',
              'cannot establish the condition over its support');
          }
        }
        orchestrator.resolveIRToValue({ kind: 'call', op: 'checked',
          args: [{ kind: 'lit', value: 0 }, test] }, bindings, values);
      }
    },
  };
}

function matLogdensityof(d: DerivationLogdensityof, ctx: any, image?: any) {
  const checked = !image && checkedObservation(d.measureName, ctx);
  if (checked) {
    checked.check(orchestrator.resolveIRToValue(d.obsIR, ctx.bindings, ctx.fixedValues, true));
    ctx = checked.ctx;
  }
  const target = image ? null : shared.peelAliasNormalize(d.measureName, ctx.derivations);
  if (target?.normalized && target.terminal?.kind === 'bayesupdate') {
    const { name, terminal: posterior } = target;
    const z = logEvidence(orchestrator.expandMeasure(name,ctx),name,ctx);
    if (z == null) {
      throw engineLimitation('this posterior evidence integral', 'density',
        'normalize requires the total mass of "' + name + '"');
    }
    if (!Number.isFinite(z)) throw new Error('normalize: total mass must be positive and finite (spec §06)');
    return matPosteriorDensity({ ...posterior, priorName: posterior.from, pointIR: d.obsIR },ctx)
      .then(m => scalarMeasureN(m.samples.map((x: number) => x-z),
        { logWeights: null, logTotalmass: 0, n_eff: ctx.sampleCount }));
  }
  // Per spec §sec:posterior. For each atom i of M, evaluate
  // logp(obs | M_i). Produces a per-i value (a scalar binding) — no
  // logWeights, no totalmass mutation.
  //
  // Kchain's marginal is evaluated exactly or refused by its CLM reduction;
  // no prior/history draws are needed for an exact density query (§06).
  // Lower the measure ONCE to its canonical form (lowerMeasure): peel/expand,
  // inline derived value bindings down to the boundary inputs OR apply the
  // generative MC marginalising-pushforward form (§06 case-3), declare the
  // prior / integration-variable boundary inputs (the M1/H1 fix — the kernel's
  // NAMED params score against the FED prior, not the like-named draw), and
  // carry reduce={marginal} for a kchain. The marginal reduction is now a
  // property of the node (applyReduce), not a re-derived isChain/naryKchain
  // flag scattered through this function.
  const node = clm.lowerMeasure(image ?? d.measureName, ctx, { density: true });
  if (!node) {
    return Promise.reject(new Error('logdensityof: cannot expand measure "'
      + d.measureName + '" into a self-contained IR'));
  }
  // N-ary kchain (engine-concepts §6 chain-associativity): the retained
  // (n−1)-joint history's variate columns s_i can't be sourced by a plain
  // getMeasure, so materialise them ONCE and pass as extraRefArrays (the last
  // kernel's hole-rewired cat over s_i consumes them, overriding the boundary
  // feeds feedInputs anchors to base.ref). lowerMeasure attaches the retained
  // history body (node.marginalHistoryBody) — the SAME structure matClm
  // samples on the sample side — so density and sample reconstruct the history
  // through ONE mechanism (the dependent-threaded retain joint), not two.
  const innerJointP = node.marginalHistoryBody && node.reduce?.method === 'logsumexp-logN'
    ? require('./materialiser.ts').materialiseMeasureIR(node.marginalHistoryBody, ctx)
    : Promise.resolve(null);
  const observed = orchestrator.resolveIRToValue(
    d.obsIR, ctx.bindings, ctx.fixedValues, true);
  return innerJointP.then((innerJoint: any) => {
    const extraRefArrays: Record<string, any> = {};
    if (innerJoint) {
      const comps = innerJoint.elems
        || (innerJoint.fields
          ? Object.keys(innerJoint.fields).map((k) => innerJoint.fields[k])
          : null);
      if (!comps) {
        throw new Error('logdensityof: N-ary kchain prior history did '
          + 'not materialise to a joint (tuple/record) measure');
      }
      for (let i = 0; i < comps.length; i++) {
        const cs = comps[i] && comps[i].samples;
        if (!cs || !cs.BYTES_PER_ELEMENT) {
          throw new Error('logdensityof: N-ary kchain history component '
            + i + ' did not materialise to a scalar ensemble');
        }
        extraRefArrays['s' + i] = cs;
      }
    }
    return matScore(node, ctx, { observed, extraRefArrays })
      .then((reply: any) => applyReduce(reply, node));
  });
}

// =====================================================================
// matBroadcastLogdensity — broadcast(logdensityof, M, pts)
// =====================================================================

function matBroadcastLogdensity(d: DerivationBroadcastLogdensity, ctx: any) {
  // broadcast(logdensityof, M, pts) = [logdensityof(M, p) ∀ p ∈ pts].
  //
  // FAST PATH (engine-concepts §11/§12; flatppl-js is the EAGER
  // engine): when M is a self-contained tractable measure — no
  // per-atom prior refs, not a kchain MC-marginal — its log-density
  // is a closed-form function of the point, so evaluate it at ALL
  // points in ONE batched, sampling-free pass: the density spine's
  // N-axis indexes the evaluation points (`pointsBatched`). This
  // reuses walkSelect / walkWeighted / walkNormalize / walkLeaf
  // verbatim and is bit-identical to the per-point reference (same
  // logpdf catalogue + params). Otherwise (kchain marginal, or M with
  // per-atom prior refs where the points axis would collide with the
  // prior-atom axis) fall back to the per-point reference route
  // (correctness over speed). Result is a value array (length =
  // #points), same shape as a static `array` binding.
  const ptsVal = orchestrator.resolveIRToValue(
    d.pointsIR, ctx.bindings, ctx.fixedValues);
  const pts = Array.isArray(ptsVal) ? ptsVal
    : (ptsVal && ptsVal.data ? Array.from(ptsVal.data) : null);
  if (!pts || pts.length === 0) {
    return Promise.reject(new Error(
      'broadcast(logdensityof, M, pts): points must resolve to a '
      + 'non-empty array (got ' + JSON.stringify(ptsVal) + ')'));
  }

  const checked = checkedObservation(d.measureName, ctx);
  if (checked) {
    for (const point of pts) checked.check(point);
    ctx = checked.ctx;
  }
  // Eligibility for the batched closed-form pass: expand M and
  // classify its self-refs exactly as matLogdensityof does.
  const measureDeriv = ctx.derivations[d.measureName];
  const isChain = !!(measureDeriv
    && measureDeriv.kind === 'jointchain' && measureDeriv.marginalize);
  const measureIR0 = orchestrator.expandMeasure(d.measureName,
    { derivations: ctx.derivations, bindings: ctx.bindings });
  // The batched fast path sends its own worker message (not via matScore),
  // so it must resolve normalize-mass specs (audit M3) here as well.
  return resolveNormalizeMasses(measureIR0, ctx)
    .then((measureIR) => {
  // The points axis is the walker's only N-axis, and its leaf/truncate/Dirac
  // arms read one scalar per atom; an array point (an iid plate, a joint) has
  // no such layout and would be consumed as copies instead of as points.
  let batchable = !!measureIR && !isChain && pts.every((p: any) => typeof p === 'number');
  const fixedRefs: any[] = [];
  if (batchable) {
    for (const n of orchestrator.collectSelfRefs(measureIR)) {
      if (isFunctionLikeBinding(ctx.bindings && ctx.bindings.get(n))) continue;
      if (!(ctx.bindings && ctx.bindings.has(n))
          && !(ctx.fixedValues && ctx.fixedValues.has(n))) continue;
      if (ctx.fixedValues && ctx.fixedValues.has(n)) { fixedRefs.push(n); continue; }
      // A per-atom prior ref: the points axis would collide with the
      // prior-atom axis ⇒ not closed-form-batchable here.
      batchable = false;
      break;
    }
  }

  if (batchable) {
    let setEnvP = Promise.resolve();
    if (fixedRefs.length > 0) {
      const fixedEnv: Record<string, any> = {};
      for (const n of fixedRefs) fixedEnv[n] = ctx.fixedValues.get(n);
      setEnvP = ctx.sendWorker({ type: 'setEnv', env: fixedEnv, merge: true });
    }
    return setEnvP.then(() => ctx.sendWorker({
      type: 'logDensityN',
      ir: measureIR,
      count: pts.length,
      refArrays: {},
      observed: pts,
      pointsBatched: true,
    })).then((reply) => {
      const s = reply.samples;
      return scalarMeasureN(
        s instanceof Float64Array ? s : Float64Array.from(s),
        { logWeights: null, logTotalmass: 0, n_eff: pts.length });
    });
  }

  // Fallback: per-point reference route (kchain marginal / per-atom-
  // ref measures). Correct, non-batched, sequential.
  const out = new Float64Array(pts.length);
  let chain = Promise.resolve();
  for (let k = 0; k < pts.length; k++) {
    const kk = k;
    chain = chain
      .then(() => matLogdensityof({
        kind: 'logdensityof',
        measureName: d.measureName,
        obsIR: { kind: 'lit', value: pts[kk] },
      }, ctx))
      .then((m) => { out[kk] = m.samples[0]; });
  }
  return chain.then(() => scalarMeasureN(out, {
    logWeights: null, logTotalmass: 0, n_eff: out.length,
  }));
  });
}

module.exports = {
  matBayesupdate,
  matLogdensityof,
  matLikelihoodDensity,
  matJointLikelihoodDensity,
  matPosteriorDensity,
  matPosteriorDensityTree,
  matBroadcastLogdensity,
  matTotalmass,
  totalMassValue,
  parseTruncationBox,
  supportIsArrayVariate,
  makeIntegrandND,
  weightedBaseWeightFn,
  resolveTruncateNormalizers,
  deriveRegionOpts,
  fixedComponentLogMass,
  weightedLebesgueQuadLogZ,
  weightedLeafQuadLogZ,
  // Shared with leaf-mass-quad.ts, so the θ-dependent and θ-independent leaf
  // arms accept exactly the same set of base measures.
  asScalarFactor,
  // Exported for its own unit test — the guard has to be shown to fire, not
  // only to pass. See test/normalize-rewrite-privacy.test.ts.
  assertRewriteTargetsPrivate,
};
