'use strict';

// mcmc-density.ts — SYNCHRONOUS posterior-numerator log-density for MCMC.
//
// Provides buildLogPi(ctx, d) → { logPi, priorOf, likOf }, where all three
// returned functions are SYNCHRONOUS.  The async SETUP resolves everything
// that would otherwise block an MCMC inner loop:
//
//   • Prior IR:     expandMeasure + resolveNormalizeMasses (handles
//                   normalize(truncate(Cauchy,...)) as in eight-schools tau)
//   • Likelihood IR: clm.lowerMeasure (same call as matBayesupdate IS path)
//   • Observed:     orchestrator.resolveIRToValue
//
// SCORE (sync, per call):
//   priorOf(pt) = density.logDensityN(priorIR, pt, refArrays+derivedEnv, 1, opts)
//   likOf(pt)   = Σ_term density.logDensityN(body, obs, refArrays+derivedEnv, 1, opts)
//   logPi(pt)   = priorOf(pt) + likOf(pt)
//
// opts carries parseSet (required by walkTruncate) and resolveMeasureRef.
// Both are rebuilt each call with the current point's derived env.

const orchestrator  = require('./orchestrator.ts');
const clm           = require('./clm.ts');
const density       = require('./density.ts');
const irShared      = require('./ir-shared.ts');
const sampler       = require('./sampler.ts');
const valueLib      = require('./value.ts');
const { _isComplex } = require('./sampler-complex.ts');
const { getOptimization } = require('./perf-config.ts');
const { logTotalMassExpr, assertFixedMassFallback, canDeferTruncateNormalizer } = require('./normalize-mass.ts');
const { crnNormalizeDensity, crnRecognize, CRN_NODE_BUDGET } = require('./crn-normalize.ts');
const { leafNormalization } = require('./leaf-mass-quad.ts');
const { isEngineLimitation } = require('./limitations.ts');
const { recordDerivedFailure, derivedFailureOf, derivedFieldFailure } = require('./derived-failures.ts');

import type { DerivationBayesupdate } from './engine-types.d.ts';

// ---------------------------------------------------------------------------
// parseSet — mirrors worker.ts makeParseSet (worker.ts:112-126).
// ---------------------------------------------------------------------------
function makeParseSet(env: Record<string, any>) {
  return (setIR: any) => {
    setIR = require('./let-view.ts').topOf(setIR);
    const d = irShared.parseSetIR(setIR, null);
    if (d) return d;
    if (setIR && setIR.kind === 'call' && setIR.op === 'interval'
        && Array.isArray(setIR.args) && setIR.args.length === 2) {
      try {
        const lo = +sampler.evaluateExpr(setIR.args[0], env);
        const hi = +sampler.evaluateExpr(setIR.args[1], env);
        if (Number.isFinite(lo) || Number.isFinite(hi)) return { kind: 'interval', lo, hi };
      } catch (_) { /* fall through */ }
    }
    return null;
  };
}

// ---------------------------------------------------------------------------
// resolveNormalizeMasses — inline version of the unexported function in
// mat-density.ts (mat-density.ts:730).
//
// Walk measureIR and collect normalize nodes with a massFrom spec, plus bare
// weighted truncations whose conditional box mass can be proved as live IR.
// Materialise the inner measure via ctx.getMeasure (cached in ctx), read the
// tracked logTotalmass, and rewrite the node in-place to
// logweighted(-logZ, inner) — the form the density walker expects
// (mat-density.ts:730-754).
// ---------------------------------------------------------------------------
function collectNormalizeMassNodes(node: any, out: any[], seen: Set<any>) {
  if (!node || typeof node !== 'object') return;
  if (seen.has(node)) return;
  seen.add(node);
  if (Array.isArray(node)) {
    for (const x of node) collectNormalizeMassNodes(x, out, seen);
    return;
  }
  if (node.kind === 'call' && node.op === 'normalize' && (node.massFrom
      || node.args?.[0]?.op === 'truncate' && node.args[0].args?.[0]?.op === 'weighted')) out.push(node);
  for (const k in node) {
    const v = node[k];
    if (v && typeof v === 'object') collectNormalizeMassNodes(v, out, seen);
  }
}


// Does `ir` reference any name in `atomDep` (a draw, or a value derived from
// one)? Used to decide whether a normalize(truncate(...)) node's mass is
// θ-dependent (must defer, see canDeferTruncateNormalizer) or θ-independent
// (safe to materialise/bake once, the pre-existing fast path).
function referencesAtomDep(ir: any, atomDep: Set<string>): boolean {
  const refs = new Set<string>();
  collectRefNames(ir, refs);
  for (const r of refs) { if (atomDep.has(r)) return true; }
  return false;
}

async function resolveNormalizeMasses(measureIR: any, ctx: any, atomDep?: Set<string>): Promise<any> {
  const nodes: any[] = [];
  collectNormalizeMassNodes(measureIR, nodes, new Set());
  if (nodes.length === 0) return measureIR;
  // First pass: rewrite every node whose inner mass we can express as a
  // θ-dependent expression (the closed-form superpose-mixture mass). These need
  // NO materialisation and are correct at every θ.
  const needMaterialise: any[] = [];
  for (const node of nodes) {
    const inner = node.args[0];
    const box = truncatedBoxDensity(node);
    if (box) {
      node.op = 'logweighted';
      node.args = [{ kind: 'call', op: 'neg', args: [box.logMass] }, box.inner];
      delete node.massFrom;
      node.fromNormalize = true;
      continue;
    }
    const logMassExpr = logTotalMassExpr(inner);
    if (logMassExpr != null) {
      // normalize(inner) → logweighted(−log Z(θ), inner). walkLogWeighted
      // evaluates the (non-functionof) weight per atom against θ.
      node.op = 'logweighted';
      node.args = [{ kind: 'call', op: 'neg', args: [logMassExpr] }, inner];
      delete node.massFrom;
      // Same mark as mat-density.ts's copy of this rewrite: Z = 0 makes the
      // shift +∞ and §06 leaves normalize undefined, so the density walker
      // must refuse rather than add ±∞ to the inner log-density. Without it
      // the MCMC route scored NaN and MH rejected every proposal, returning a
      // CONSTANT chain with no diagnostic — the IS route refused correctly, so
      // the two disagreed on the same model. The other `logweighted` rewrites
      // need no mark: `:176` here and `resolveNormalizeMasses`' materialise
      // fallback both throw on a non-finite `logZ` first, and the #322
      // quadrature literal cannot reach Z = 0. `resolveTruncateNormalizers` /
      // `resolveProductNormalizers` bake a literal for other constructs
      // (see TODO-flatppl-js.md).
      node.fromNormalize = true;
      continue;
    }
    // A θ-dependent normalize(truncate(D(θ), S)) defers to
    // density.ts's per-call dynamic resolution instead of baking a stale
    // constant. Strip massFrom and leave the node as a bare
    // normalize(truncate(...)); walkNormalize resolves −log Z(θ) fresh on
    // every logDensityN call from the point's own env.
    if (atomDep && atomDep.size > 0 && referencesAtomDep(inner, atomDep)
        && canDeferTruncateNormalizer(inner)) {
      delete node.massFrom;
      continue;
    }
    // Resolve the box integral at each θ. Sampling and both density routes
    // share this expression; an unresolved weight refuses before inference.
    if (atomDep && atomDep.size > 0 && referencesAtomDep(inner, atomDep)) {
      // Over the node budget this THROWS rather than returning null: the
      // constant −log Z baked below is the pooled mass, wrong wherever Z moves.
      const box = crnNormalizeDensity(node);
      if (box != null) {
        node.op = 'logweighted';
        node.args = [{ kind: 'call', op: 'neg', args: [box.logMass] }, box.inner];
        delete node.massFrom;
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
    }
    // Fixed reference and scalar leaf measures use the same quadrature as
    // standalone density queries. Preserve weight/logweight equivalence and
    // avoid making this constant depend on the prior's sampling seed or count.
    const density = require('./mat-density.ts');
    const leafLogZ = density.weightedLebesgueQuadLogZ(node, ctx)
      ?? density.weightedLeafQuadLogZ(node, ctx);
    if (leafLogZ != null) {
      node.op = 'logweighted';
      node.args = [{ kind: 'lit', value: -leafLogZ }, inner];
      delete node.massFrom;
      continue;
    }
    // Bare inline normalizers have no ensemble to materialize. The density
    // walker must either resolve the current atom or report a limitation.
    if (!node.massFrom) continue;
    assertFixedMassFallback(inner, ctx, 'MCMC');
    needMaterialise.push(node);
  }
  if (needMaterialise.length === 0) return measureIR;
  // Fallback: a normalize whose mass we can't express symbolically. Materialise
  // the inner measure once and bake the constant −log Z (the pre-existing
  // approximation; correct only when Z is θ-independent).
  const measures = await require('./normalize-mass.ts').massFromMeasures(needMaterialise, ctx);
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
}

/** §06: emit the existing proved finite-box integral as an expression in θ.
 * Inline truncate nodes can have no massFrom; they still divide by their own
 * conditional mass. Both boxes are fixed here, while weight parameters stay live.
 */
function truncatedBoxDensity(node: any): any | null {
  const inner = node.args?.[0];
  if (inner?.op !== 'truncate' || inner.args?.length !== 2) return null;
  // The proof integrates against density one. A shifted Uniform reference
  // can have another constant density even when its geometry is the same.
  if (inner.args[0]?.op !== 'weighted' || inner.args[0].args?.[1]?.op !== 'Lebesgue') return null;
  const shape = crnRecognize({ ...node, args: [inner.args[0]] });
  if (!shape) return null;
  const { parseTruncationBox, supportIsArrayVariate } = require('./mat-density.ts');
  const region = parseTruncationBox(inner.args[1]);
  if (!region || region.length !== shape.axes.length || region.some((a: any) => a.kind !== 'finite')
      || supportIsArrayVariate(inner.args[1]) !== shape.arrayVariate) return null;
  const axes = region.map((a: any, i: number) => ({ lo: Math.max(a.lo, shape.axes[i].lo),
    hi: Math.min(a.hi, shape.axes[i].hi) }));
  if (axes.some((a: any) => !(a.lo < a.hi))) throw new Error('normalize: normalizer Z is 0 over the support intersection (spec §06)');
  const integral = require('./box-mass.ts').boxLogMass(shape.weightBody,
    shape.weightParams[0], axes, shape.arrayVariate, CRN_NODE_BUDGET);
  if (!integral) return null;
  const weighted = inner.args[0];
  const centered = integral.logWeight ? { ...weighted, op: 'logweighted', args: [
    { ...weighted.args[0], body: integral.logWeight }, weighted.args[1],
  ] } : weighted;
  return { logMass: integral.logWeight ? integral.logShift : integral.logMass,
    inner: { ...inner, args: [centered, inner.args[1]] } };
}

function isTaggedRefusal(err: any): boolean {
  return !!(err?.undefinedNormalize || err?.modelRefusal || isEngineLimitation(err));
}

// A refused row has no numeric score. Keep the error by index, distinct
// from -Infinity for a valid point of zero density. Samplers supply their
// own policy and must explicitly accept a rejected proposal or throw.
type RejectProposal = (err: unknown, index: number) => void;
type BatchStatus = { refusals?: Map<number, unknown> };

function refusedScore(batch: BatchStatus & (Float64Array | { lik: Float64Array }),
  i: number, error: any, reject?: RejectProposal): number {
  if (reject) {
    reject(error, i);
    return -Infinity;
  }
  if (!isTaggedRefusal(error) && !error?.flatpplParameterDomain && !error?.flatpplScorerFailure) throw error;
  (batch.refusals ??= new Map()).set(i, error);
  // Keep the original error for a wholly unscorable batch.
  const length = batch instanceof Float64Array ? batch.length : batch.lik.length;
  if (batch.refusals.size === length) throw batch.refusals.get(0);
  return NaN;
}

function scorerFailure(what: string, cause: string): Error {
  const err: any = new Error(`${what} failed to evaluate: ${cause}`);
  err.flatpplScorerFailure = true;
  return err;
}

// A scoring throw is not a zero density, so it is never -Infinity.
function scoringError(err: any, env: any, what: string): Error {
  if (isTaggedRefusal(err) || err?.flatpplScorerFailure) return err;
  const failure: any = scorerFailure(what, derivedFailureOf(err, env) ?? (err?.message ?? String(err)));
  // The MCMC driver rejects a proposal that puts a parameter outside its set.
  if (err?.flatpplParameterDomain) failure.flatpplParameterDomain = true;
  return failure;
}

// ---------------------------------------------------------------------------
// evaluateDerivedBindings — resolve all non-stochastic bindings in the
// model at the given point.
//
// Evaluate each derived binding's lowered expression with its dependencies
// and the sampled point in scope. A binding that fails stays out of the env,
// and `derivedFailureOf` keeps the cause for a reader.
// ---------------------------------------------------------------------------
function evaluateDerivedBindings(
  ctx: any,
  pt: Record<string, any>,
): Record<string, any> {
  return derivedEvaluator(ctx)(pt);
}

/** Prepare just the requested output fields and their dependencies once.
 * Each retained point still gets its own values and failure provenance. */
function derivedEvaluator(ctx: any, fields?: string[]) {
  const fixed = Object.fromEntries(ctx.fixedValues ?? []);
  const resolveFnBody = irShared.fnBodyResolver(ctx.bindings);
  const failures: [string, unknown][] = [];
  const derived = irShared.orderedDerivedBindings(ctx,
    (name: string, err: unknown) => failures.push([name, err]), fields);
  return (pt: Record<string, any>) => {
    const env: Record<string, any> = { ...fixed, __resolveFnBody: resolveFnBody };
    // Seed with the point values (stochastic latents).
    // Convert Float64Array to plain Array so evaluateExpr index operations work.
    for (const [k, v] of Object.entries(pt)) {
      // Keep reconstructed records available for field projections.
      env[k] = v instanceof Float64Array ? Array.from(v) : v;
    }
    for (const [name, err] of failures) recordDerivedFailure(env, name, err);
    for (const { name, ir } of derived) {
      if (name in env) continue;
      if (ir.op === 'functionof') continue;
      try { env[name] = sampler.evaluateExpr(ir, env); } catch (err) { recordDerivedFailure(env, name, err); }
    }
    delete env.__resolveFnBody;
    return env;
  };
}

// ---------------------------------------------------------------------------
// Value → refArrays suitable for density.logDensityN(count=1).
//
// Scalar latents go into refArrays as Float64Array([v]) — the density walker
// does refArrays[k][i] at atom i=0 and puts it in callEnv[k].
//
// Vector latents (Float64Array or Array, of any length) CANNOT go into
// refArrays: the walker would do refArrays[k][0] and get a single scalar,
// losing the vector.  Instead they are injected directly into baseEnv
// (additionalEnv) by buildEnv so the walker finds the full array for indexing
// operations like `a[group_data]` or `theta[person]`. This adapter only adds
// the scalar-per-atom entries; it does not copy the vectors already in env.
// ---------------------------------------------------------------------------
function pointToRefArrays(
  pt: Record<string, any>,
): { refArrays: Record<string, Float64Array> } {
  const refArrays: Record<string, Float64Array> = {};
  for (const [k, v] of Object.entries(pt)) {
    if (typeof v === 'number') {
      refArrays[k] = new Float64Array([v]);
    } else if (v && typeof v === 'object') {
      // Arrays, records and complex values stay whole in the scoring
      // environment. A scalar column would drop shape and field names.
      continue;
    } else {
      refArrays[k] = new Float64Array([+(v as any)]);
    }
  }
  return { refArrays };
}

// Collect the names of all `{kind:'ref'}` nodes in an IR (free identifiers the
// density walker will resolve from callEnv). Used to partition atom-dependent
// from atom-independent bindings for the batched scorer.
function collectRefNames(node: any, out: Set<string>, seen = new Set<object>()): void {
  if (!node || typeof node !== 'object' || seen.has(node)) return;
  seen.add(node);
  if (Array.isArray(node)) { for (const x of node) collectRefNames(x, out, seen); return; }
  if (node.kind === 'ref' && typeof node.name === 'string') out.add(node.name);
  // A projected callable is an environment value, even in function position.
  if (node.kind === 'call' && node.target?.ns === 'self') out.add(node.target.name);
  for (const k in node) { const v = node[k]; if (v && typeof v === 'object') collectRefNames(v, out, seen); }
}

// ---------------------------------------------------------------------------
// PUBLIC: buildLogPi
//
// async setup → sync logPi / priorOf / likOf.
//
// ctx  — materialiser context (as built by ctxFor in regression-baseline.test.ts)
// d    — the bayesupdate derivation (ctx.derivations[posteriorName])
// ---------------------------------------------------------------------------
async function buildLogPi(
  ctx: any,
  d: any,
): Promise<{
  logPi:         (pt: Record<string, any>) => number;
  logPiBatch:    (pts: Array<Record<string, any>>, reject?: RejectProposal) => Float64Array & BatchStatus;
  priorLikBatch: (pts: Array<Record<string, any>>, rejectProposal?: RejectProposal) => { prior: Float64Array; lik: Float64Array } & BatchStatus;
  priorOf:       (pt: Record<string, any>) => number;
  likOf:         (pt: Record<string, any>) => number;
  probePrior:    (pt: Record<string, any>) => void;
  probeLik:      (pt: Record<string, any>) => void;
}> {
  if (!d || d.kind !== 'bayesupdate') {
    throw new Error('buildLogPi: derivation must be kind=bayesupdate');
  }

  // ── SETUP: per-draw prior measures ────────────────────────────────────────
  // Parameterise the prior by its stochastic draws and score each draw's OWN
  // measure: logπ_prior(θ) = Σ_draw logdensityof(draw_i's measure | env). This
  // equals logdensityof(prior_record) for an all-stochastic record (the joint
  // factorises — the regression-baseline oracle notes ARE these per-draw sums),
  // AND it handles a prior record that contains a DERIVED field (e.g.
  // sigma=sqrt(sigma2)): we never densify the record (the walker can't walk
  // `sqrt` as a measure op) — we score sigma2's InverseGamma directly and feed
  // the derived sigma through the env. Each draw's measure has its normalize
  // masses resolved once (e.g. tau's normalize(truncate(Cauchy,…))).
  const terms: DerivationBayesupdate[] = d.subs?.map((term: any) => ({ ...d, ...term })) ?? [d];
  const priorName = d.from as string;
  // The prior's free variates as { latentName, measureName } pairs (model-spec):
  // identity on the canonical draw path, but for a joint-of-distributions prior
  // (`prior = joint(theta1 = Normal(...), …)`, variates supplied as `elementof`
  // boundary inputs — 06-measure-algebra.md §joint) the latent is the field
  // LABEL and its measure is the distribution binding the label points at.
  const modelSpec = require('./model-spec.ts');
  const sources: Array<{ latentName: string; measureName: string; measureIR?: any }> = modelSpec.priorLatentSources(d, ctx);
  const priorFields = d.outputSources ? undefined : modelSpec.priorFieldSources(d, ctx);
  if (sources.length === 0) {
    // A prior whose variate is not a record is the static error `bayesupdate` reports (spec §06
    // `likelihoodof`: the parameter point is a record, even for a kernel with one input), so say so
    // here too when the model reaches the sampler without its diagnostics.
    const variate = ctx.bindings.get(priorName)?.inferredType?.domain;
    if (variate && variate.kind !== 'record') {
      const input = d.paramKwargs?.[0] ?? 'theta';
      throw new Error(`buildLogPi: the prior's variate is ${require('./types.ts').show(variate)}, but the `
        + 'parameter point of a likelihood is a record with one field per input '
        + `(${(d.paramKwargs || []).map((k: string) => '"' + k + '"').join(', ')}), bound by name for any number of inputs `
        + `(spec §06 \`likelihoodof\`); even a kernel with one input is evaluated at record(${input} = ..). `
        + `Write the prior over a record, such as \`joint(${input} = ...)\`.`);
    }
    throw new Error(`buildLogPi: prior '${priorName}' has no stochastic draws to sample`);
  }
  // drawNames are the point-record keys (latent names); measureOf maps each to
  // the binding to expand/recognize for its prior measure.
  const drawNames: string[] = sources.map((s) => s.latentName);
  const measureOf: Record<string, string> = {};
  for (const s of sources) measureOf[s.latentName] = s.measureName;
  const conditionalIR = new Map(sources.filter(s => s.measureIR).map(s => [s.latentName, s.measureIR]));
  // A draw whose measure is a kernel-broadcast over a user function returning
  // an iid block (e.g. p ~ beta_row_K.(a,b)) cannot be scored by expandMeasure's
  // IR directly (its head is a user function, not a built-in distribution). For
  // those we score the inner built-in as a flat independent product with the
  // per-row params expanded across the inner iid axis. compositeDesc[nm] holds
  // { distOp, D, paramNames, sub } when nm is such a draw, else is absent.
  const { recognizeCompositeIidDraw } = require('./composite-prior.ts');
  const compositeDesc: Record<string, any> = {};
  const drawMeasures: Record<string, any> = {};
  for (const nm of drawNames) {
    const msrc = measureOf[nm];   // measure-source binding (= nm on the draw path)
    const comp = recognizeCompositeIidDraw(msrc, ctx);
    if (comp) { compositeDesc[nm] = comp; continue; }
    const raw = conditionalIR.get(nm) || orchestrator.expandMeasure(
      msrc, { derivations: ctx.derivations, bindings: ctx.bindings, fixedValues: ctx.fixedValues },
    );
    if (!raw) throw new Error(`buildLogPi: cannot expand draw measure '${msrc}'`);
    drawMeasures[nm] = raw;
  }

  // §06 "Combining likelihoods": lower under each term’s own boundary cut
  // and score its own observation before adding the log densities.
  function bindLikelihoodTerm(term: DerivationBayesupdate) {
    // clm.lowerMeasure: same call as mat-density.ts:210 (IS path in matBayesupdate)
    const likInput = term.bodyIR || term.bodyName;
    const likNode = clm.lowerMeasure(likInput, ctx, { derivation: term });
    if (!likNode) {
      throw new Error('buildLogPi: cannot expand the likelihood body into measure IR');
    }
    // Map kernel boundaries through public labels to prior coordinates.
    // The synthetic logweighted kernel already uses the coordinate names.
    const boundaryNames = new Map(term.params?.map((name, i) => {
      const label = term.paramKwargs![i];
      return [name, priorFields?.[label] ?? label] as const;
    }));
    const { mapIRScoped } = require('./ir-walk.ts');
    function bindPoint(n: any, shadowed: Set<string>): any {
      if (n?.kind === 'ref' && (n.ns === 'self' || n.ns === '%local')
          && !shadowed.has(n.name) && boundaryNames.has(n.name)) {
        const name = boundaryNames.get(n.name);
        return n.name === name && n.ns === 'self' ? n : { ...n, name, ns: 'self' };
      }
      // The generic mapper leaves bijection metadata untouched. Its captured
      // parameters need the same point binding as the surrounding likelihood.
      if (n?.bijection) {
        const bijection = { ...n.bijection };
        if (bijection.paramIRs) {
          bijection.paramIRs = Object.fromEntries(Object.entries(bijection.paramIRs)
            .map(([key, value]) => [key, mapIRScoped(value, bindPoint, shadowed)]));
        }
        for (const key of ['fForward', 'fInv', 'logVolume']) {
          const fn = bijection[key];
          if (!fn?.body) continue;
          const inner = new Set(shadowed);
          if (fn.paramName) inner.add(fn.paramName);
          bijection[key] = { ...fn, body: mapIRScoped(fn.body, bindPoint, inner) };
        }
        return { ...n, bijection };
      }
      return n;
    }
    const likelihood = mapIRScoped(likNode.body, bindPoint);
    return { term, likelihood, boundaryNames, likInput, bindCheck: (ir: any) => mapIRScoped(ir, bindPoint) };
  }

  // Follow only references left after §04 boundary substitution. Inlined
  // intermediates and unrelated module outputs need no environment entries.
  // Include both sides before classifying parameter-dependent normalizers.
  const likelihoods = terms.map(bindLikelihoodTerm);
  if (ctx.inferenceOpts?.backend) {
    const { checkSamplingWeights } = require('./normalize-mass.ts');
    const source = (name: string) => drawMeasures[name];
    for (const law of Object.values(drawMeasures)) checkSamplingWeights(law, ctx, source);
    for (const { likelihood } of likelihoods) checkSamplingWeights(likelihood, ctx, source);
  }
  const needed = new Set<string>();
  for (const nm of drawNames) collectRefNames(compositeDesc[nm]?.sub ?? drawMeasures[nm], needed);
  for (const { likelihood } of likelihoods) collectRefNames(likelihood, needed);
  const fixedEnvObj: Record<string, any> = {};
  const loweringFailures: Array<[string, any]> = [];
  const derivedBindings = irShared.orderedDerivedBindings(ctx,
    (name: string, err: unknown) => loweringFailures.push([name, err]), needed);
  if (derivedBindings.some((b: any) => b.ir.op === 'functionof')) {
    fixedEnvObj.__resolveFnBody = irShared.fnBodyResolver(ctx.bindings);
  }
  const recordLoweringFailures = (env: any) => {
    for (const [k, err] of loweringFailures) recordDerivedFailure(env, k, err);
  };
  const moduleReg = ctx.moduleRegistry;
  const NULL_REF = (_n: string) => null as any;
  // Atom-dependent derived = transitive closure of bindings whose lowered RHS
  // references a draw or another atom-dependent name.
  // Adapter closures retain the likelihood's local boundary names until the
  // body is bound. They vary with the point too, so do not try to
  // evaluate their dependent bindings as constants during preparation.
  const atomDep = new Set([...drawNames, ...terms.flatMap(term => term.params ?? [])]);
  // orderedDerivedBindings visits dependencies before their readers.
  for (const db of derivedBindings) {
    const refs = new Set<string>();
    collectRefNames(db.ir, refs);
    for (const r of refs) {
      needed.add(r);
      if (atomDep.has(r)) atomDep.add(db.name);
    }
  }
  for (const name of needed) {
    if (ctx.fixedValues?.has(name)) fixedEnvObj[name] = ctx.fixedValues.get(name);
  }
  for (const nm of drawNames) {
    if (!compositeDesc[nm]) drawMeasures[nm] = await resolveNormalizeMasses(drawMeasures[nm], ctx, atomDep);
  }

  // ── SETUP: hot-path precompute ────────────────────────────────────────────
  // The per-step cost is dominated by (a) re-lowering every derived binding's
  // RHS on every call and (b) rebuilding the env twice per logπ. Hoist both:
  // lower each derived (non-draw value) binding's IR ONCE here; per call only
  // evaluateExpr them into a fresh env, built ONCE per logπ and shared by the
  // prior and likelihood terms.

  // Build the scoring env at a point: fixed + draws + derived (eval only, no
  // lowering). Vector draws land as plain arrays so index ops resolve.
  function buildEnv(pt: Record<string, any>, bindings = derivedBindings): Record<string, any> {
    // Use the batch scorer's existing proof: both terms need only draws
    // and fixed values. Composite/derived-dependent priors keep this walk.
    if (likPerAtomAllDraws && !priorNeedsDerived && getOptimization('mcmc.scalarEnv')) {
      return leanEnvOf(pt);
    }
    const env: Record<string, any> = Object.assign({}, fixedEnvObj);
    for (const k in pt) {
      const v = pt[k];
      env[k] = (v instanceof Float64Array) ? Array.from(v) : v;
    }
    recordLoweringFailures(env);
    for (const db of bindings) {
      if (db.ir.op === 'functionof' || db.name in env) continue;
      try { env[db.name] = sampler.evaluateExpr(db.ir, env); } catch (err) { recordDerivedFailure(env, db.name, err); }
    }
    if (moduleReg) env.__moduleRegistry = moduleReg;
    return env;
  }

  // ── BATCH setup: partition bindings into atom-dependent vs -independent ───
  // The likelihood term is the costly one (it walks every observation). It is
  // batchable exactly like the IS path: the observed value is atom-independent,
  // and per-atom variation enters only through the latents (and any derived
  // binding that depends on them). So score N points in ONE logDensityN(count=N)
  // pass per term instead of N scalar calls. The prior term stays scalar.
  // CLM inlines derived dependencies, so each term usually reads only draws.
  // (atomDep — the transitive atom-dependent-name closure — was already
  // computed above, ahead of the per-draw prior measures, for the
  // θ-dependent-truncate-normalizer classification; reused here unchanged.)
  // Atom-independent base env: fixed values + derived that depend only on them,
  // evaluated ONCE. (Atom-dependent values are supplied per call via refArrays.)
  const baseEnvConst: Record<string, any> = Object.assign({}, fixedEnvObj);
  recordLoweringFailures(baseEnvConst);
  for (const db of derivedBindings) {
    if (db.ir.op === 'functionof' || atomDep.has(db.name) || db.name in baseEnvConst) continue;
    try { baseEnvConst[db.name] = sampler.evaluateExpr(db.ir, baseEnvConst); } catch (err) { recordDerivedFailure(baseEnvConst, db.name, err); }
  }
  if (moduleReg) baseEnvConst.__moduleRegistry = moduleReg;

  async function prepareLikelihoodTerm(bound: ReturnType<typeof bindLikelihoodTerm>) {
    const { term, likelihood, boundaryNames, likInput } = bound;
    const likBodyIR = await resolveNormalizeMasses(likelihood, ctx, atomDep);
    // The likelihood body may only read the point's latents, fixed values and
    // derived bindings. A draw inside the kernel that the prior does not carry is
    // a latent the likelihood integrates out (spec §06 "Density of composed
    // measures"). The density walker has no value for it: it is unbound in the
    // scoring env, and every point fails. So the marginal is taken in closed form
    // (a linear-Gaussian sub-DAG, mean affine in the point), or the build refuses.
    let marginal: { g: any; shift: number; checks?: any[]; source: Record<string, string> } | null = null;
    const likRefSet = new Set<string>();
    collectRefNames(likBodyIR, likRefSet);
    {
      // A draw that is itself a field of the kernel's record is an observed
      // variate: the density walker threads its observed value, nothing to integrate.
      const exposed = new Set<string>();
      for (const f of (likBodyIR.fields || [])) {
        for (const key of [f.source, f.threadAs]) if (key != null) exposed.add(key);
      }
      const latents = [...likRefSet].filter(nm => !drawNames.includes(nm) && !exposed.has(nm)
        && !(nm in fixedEnvObj) && ctx.bindings?.get(nm)?.type === 'draw');
      if (latents.length > 0) {
        // The prior latents the marginal is conditioned on, by the name each is
        // read under in the kernel: the point's own name or the kernel's boundary name.
        const isScalar = (t: any) => t?.kind === 'scalar';
        const scalarNames = drawNames.filter(nm => isScalar(ctx.bindings.get(nm)?.inferredType));
        const source: Record<string, string> = {};
        const inputMarginal: { scalars: string[]; fields: Record<string, string[]> } =
          { scalars: [...scalarNames], fields: {} };
        for (const nm of scalarNames) source[nm] = nm;
        for (const [p, kwarg] of boundaryNames) {
          if (scalarNames.includes(kwarg)) {
            inputMarginal.scalars.push(p);
            source[p] = kwarg;
          }
        }
        const marginalNode = clm.lowerMeasure(likInput, ctx, { derivation: term, inputMarginal });
        const r = marginalNode.reduce;
        if (r && (r.method === 'analytic-gaussian' || r.method === 'analytic-mixture')) {
          const checks = r.checks?.map(bound.bindCheck);
          marginal = { g: r.gaussian, shift: r.logShift || 0, source, checks };
        } else {
          // A draw written inline has a lift-made name, which says nothing to the user.
          const describe = (nm: string): string => {
            const name = ctx.bindings.get(nm).closureOf || nm;
            return name.startsWith('__anon') ? 'an unnamed draw' : name;
          };
          /* c8 ignore start -- `r` is always a refusal here: given `inputMarginal`, clm
             reduces every kernel body, which is a `lawof` and so absorbs its latents */
          const why = r?.method === 'refuse' ? ': ' + r.reason : '';
          /* c8 ignore stop */
          const err: any = new Error(`buildLogPi: the likelihood marginalises the `
            + `stochastic ancestor(s) ${latents.map(describe).join(', ')}, `
            + 'which the posterior does not carry as parameters, and the MCMC scorer has no exact '
            + 'marginal for them' + why
            + ' (spec §06 "Density of composed measures": a closed form, or '
            + 'enumeration of a finite discrete latent). Add the latent to the prior, or score the '
            + 'likelihood with logdensityof.');
          err.modelRefusal = true;
          throw err;
        }
      }
    }

    // ── SETUP: observed ───────────────────────────────────────────────────────
    const observed = orchestrator.resolveIRToValue(term.obsIR, ctx.bindings, ctx.fixedValues, true);
    if (observed == null) {
      throw new Error('buildLogPi: cannot resolve observed value from obsIR');
    }

    // Fixed §04 data belongs to this scorer. Repeated scalar and batch calls
    // share private observation summaries, never the caller's mutable storage.
    let scoreLikelihood = density._prepareFixedDensityN(likBodyIR, observed, baseEnvConst);
    // Which atom-dependent names the likelihood body actually references — only
    // those need a per-atom refArray (avoids replicating unused intermediates).
    if (marginal) {
      // The closed-form marginal reads the point's latents through its inputs.
      // Its mean is affine in them, evaluated per atom; the covariance is fixed.
      const lg = require('./linear-gaussian.ts');
      const { g, shift, source, checks } = marginal;
      const keys: string[] = lg.inputKeysOf(g);
      // Every input key was registered from `source` above, so each has a latent.
      for (const key of keys) likRefSet.add(source[key]);
      scoreLikelihood = (refArrays: any, N: number): Float64Array => {
        const out = new Float64Array(N);
        const values: Record<string, number> = {};
        for (let i = 0; i < N; i++) {
          for (const key of keys) values[key] = refArrays[source[key]][i];
          if (checks) {
            const env = Object.create(baseEnvConst);
            for (const name of likRefSet) if (refArrays[name]) env[name] = refArrays[name][i];
            for (const check of checks) sampler.evaluateExpr(check, env);
          }
          out[i] = lg.scoreGaussianMarginal(g, observed, values) + shift;
        }
        return out;
      };
    }
    return { score: scoreLikelihood, refs: likRefSet };
  }
  const preparedTerms = await Promise.all(likelihoods.map(prepareLikelihoodTerm));
  const likPerAtom = Array.from(new Set(preparedTerms.flatMap(term => [...term.refs])))
    .filter(name => atomDep.has(name));

  function scoreLikelihood(refArrays: any, count: number, opts: any): Float64Array {
    if (preparedTerms.length === 1) return preparedTerms[0].score(refArrays, count, opts);
    const total = new Float64Array(count);
    for (const term of preparedTerms) {
      const scores = term.score(refArrays, count, opts);
      for (let i = 0; i < count; i++) total[i] += scores[i];
    }
    return total;
  }
  const constParseSet = makeParseSet(baseEnvConst);

  // Fast-batch eligibility (lets the batched scorer skip per-atom buildEnv —
  // the interpreted re-evaluation of every derived binding, N times, which the
  // breakdown showed dominates BOTH the prior and likelihood terms):
  //   • likPerAtomAllDraws — the likelihood references only draws (derived are
  //     inlined by clm), so its refArrays can be packed straight from the
  //     points, no env.
  //   • priorNeedsDerived — some prior draw measure (or any composite draw)
  //     references an atom-dependent derived value, so the prior needs the full
  //     env; otherwise a lean env (fixed + const-derived + draws) suffices.
  const drawSet = new Set<string>(drawNames);
  const likPerAtomAllDraws = likPerAtom.every((n) => drawSet.has(n));
  let priorNeedsDerived = false;
  for (const nm of drawNames) {
    if (compositeDesc[nm]) { priorNeedsDerived = true; break; }   // scoreComposite needs derived params
    const refs = new Set<string>(); collectRefNames(drawMeasures[nm], refs);
    for (const r of refs) { if (atomDep.has(r) && !drawSet.has(r)) { priorNeedsDerived = true; break; } }
    if (priorNeedsDerived) break;
  }
  // Lean per-atom env: fixed + atom-independent derived + this point's draws,
  // skipping the (expensive) atom-dependent derived evaluation.
  function leanEnvOf(pt: Record<string, any>): Record<string, any> {
    const env: Record<string, any> = Object.assign({}, baseEnvConst);
    for (const k in pt) {
      const v = pt[k];
      if (v instanceof Float64Array) {
        env[k] = Array.from(v);
      } else if (valueLib.isComplexValue(v)
          || (v && v.data instanceof Float64Array && Array.isArray(v.shape) && v.shape.length > 1)) {
        // Multi-axis (matrix) latent: keep the Value so the likelihood broadcast
        // sees its full rank. Flattening to v.data would collapse [G,M] to 1 axis.
        env[k] = v;
      } else if (v && v.data instanceof Float64Array) {
        env[k] = Array.from(v.data);   // rank-1 vector Value → plain array
      } else {
        env[k] = v;
      }
    }
    return env;
  }

  // ── SYNC closures ─────────────────────────────────────────────────────────

  // Score a composite-iid draw (a [G,N] block of `distOp` whose per-row params
  // are the broadcast args): logp = Σ_{g,j} logpdf_distOp(val[g·N+j]; params_g).
  // Expand each per-row param across the inner iid axis to a flat length-K
  // vector, then reuse the built-in `broadcast` density path.
  // Unwrap a Value {shape,data} | Float64Array | Array → a flat numeric array.
  function flatData(v: any): any {
    if (v instanceof Float64Array) return v;
    if (v && v.data instanceof Float64Array) return v.data;   // Value
    if (Array.isArray(v)) return v;
    return null;
  }

  // A shape mismatch or a throw is a scorer failure, not a zero density.
  function scoreComposite(nm: string, desc: any, val: any, env: any): number {
    const what = `prior draw '${nm}'`;
    const arr = flatData(val);
    if (!arr) throw scorerFailure(what, 'the value is not an array');
    const K = arr.length, D = desc.D | 0;
    if (!(D > 0) || K % D !== 0) {
      throw scorerFailure(what, `length ${K} is not a multiple of the row length ${D}`);
    }
    const G = K / D;
    const benv: Record<string, any> = {};
    const kwargs: Record<string, any> = {};
    for (const pn of desc.paramNames) {
      if (!(pn in desc.sub)) throw scorerFailure(what, `no value for parameter '${pn}'`);
      let pvRaw: any;
      try { pvRaw = sampler.evaluateExpr(desc.sub[pn], env); } catch (err) { throw scoringError(err, env, what); }
      const pv = (typeof pvRaw === 'number') ? pvRaw : flatData(pvRaw);
      const flat = new Float64Array(K);
      if (typeof pv === 'number') { flat.fill(pv); }
      else if (pv && pv.length === G) { for (let g = 0; g < G; g++) { const x = +pv[g]; for (let j = 0; j < D; j++) flat[g * D + j] = x; } }
      else if (pv && pv.length === K) { for (let k = 0; k < K; k++) flat[k] = +pv[k]; }
      else if (pv && pv.length === D) { for (let g = 0; g < G; g++) for (let j = 0; j < D; j++) flat[g * D + j] = +pv[j]; }
      else {
        throw scorerFailure(what, `parameter '${pn}' has length ${pv ? pv.length : 'none'}, `
          + `expected 1, ${G}, ${D} or ${K}`);
      }
      benv['__cb_' + pn] = { shape: [K], data: flat };
      kwargs[pn] = { kind: 'ref', ns: 'self', name: '__cb_' + pn };
    }
    if (moduleReg) benv.__moduleRegistry = moduleReg;
    const ir = { kind: 'call', op: 'broadcast', args: [{ kind: 'ref', ns: 'self', name: desc.distOp }], kwargs };
    const opts = { parseSet: makeParseSet(benv), resolveMeasureRef: NULL_REF, baseEnv: benv };
    let r: any;
    try { r = density.logDensityN(ir, arr, {}, 1, opts); } catch (err) { throw scoringError(err, env, what); }
    const v = r[0];
    return Number.isFinite(v) ? v : -Infinity;
  }

  // A draw whose density throws makes the prior an error, unless another
  // draw is outside its support: the product is then zero whatever the
  // throwing factor is. A hierarchical child throws at a parent value
  // outside the parent's support, and `drawNames` need not list the parent
  // first.
  function priorWith(env: any, pt: Record<string, any>): number {
    const { refArrays } = pointToRefArrays(pt);
    const opts = { parseSet: makeParseSet(env), resolveMeasureRef: NULL_REF, baseEnv: env };
    let total = 0;
    let failure: Error | null = null;
    for (const nm of drawNames) {
      const val = pt[nm];
      if (val === undefined) throw scorerFailure(`prior draw '${nm}'`, 'the point has no value for it');
      let v: number;
      try {
        v = compositeDesc[nm]
          ? scoreComposite(nm, compositeDesc[nm], val, env)
          : density.logDensityN(drawMeasures[nm], val, refArrays, 1, opts)[0];
      } catch (err: any) {
        if (isTaggedRefusal(err)) throw err;
        failure = failure ?? scoringError(err, env, `prior draw '${nm}'`);
        continue;
      }
      if (!Number.isFinite(v)) return -Infinity;
      total += v;
    }
    if (failure) throw failure;
    return total;
  }

  // A prior or a nested update can be materialised in the same context.
  // Only the requested posterior owns the prepared likelihood.
  let numericLikelihood: ((point: Record<string, any>) => number) | null = null;
  if (ctx.likelihoodTarget && ctx.likelihoodDerivation === d) {
    try {
      numericLikelihood = require('./gradient-inference.ts').compileLikelihood(ctx.likelihoodTarget, drawNames);
    } catch { /* The density walker handles models outside the numerical subset. */ }
  }

  // Walk back from the scores once. Evaluating the entire module at each
  // proposal would also try to evaluate laws and kernels as scalar values.
  // A compiled likelihood already computes its own predictors.
  let scoreBindings = derivedBindings;
  if (priorNeedsDerived || !likPerAtomAllDraws) {
    const needed = new Set<string>();
    if (!numericLikelihood) {
      for (const term of preparedTerms) for (const name of term.refs) needed.add(name);
    }
    for (const name of drawNames) collectRefNames(compositeDesc[name]?.sub ?? drawMeasures[name], needed);
    for (let i = derivedBindings.length - 1; i >= 0; i--) {
      const { name, ir } = derivedBindings[i];
      if (needed.has(name)) collectRefNames(ir, needed);
    }
    scoreBindings = derivedBindings.filter((binding: { name: string }) => needed.has(binding.name));
  }

  function likWith(env: any, pt: Record<string, any>): number {
    if (numericLikelihood) {
      const score = numericLikelihood(pt);
      return Number.isFinite(score) ? score : -Infinity;
    }
    const { refArrays } = pointToRefArrays(pt);
    const opts = { parseSet: makeParseSet(env), resolveMeasureRef: NULL_REF, baseEnv: env };
    let logps: any;
    try {
      logps = scoreLikelihood(refArrays, 1, opts);
    } catch (err: any) {
      throw scoringError(err, env, 'the likelihood');
    }
    const v = logps[0];
    return Number.isFinite(v) ? v : -Infinity;
  }

  // One-time tractability probe at an in-support point. A prior whose density
  // is a static error (e.g. an unannotated pushfwd, spec §06) makes MCMC/AMIS
  // impossible, so the backend refuses at setup with the reason, before any
  // chain starts.
  function probePrior(pt: Record<string, any>): void {
    const env = buildEnv(pt);
    const { refArrays } = pointToRefArrays(pt);
    const opts = { parseSet: makeParseSet(env), resolveMeasureRef: NULL_REF, baseEnv: env };
    for (const nm of drawNames) {
      if (compositeDesc[nm]) continue;          // composite-iid is scorable
      const val = pt[nm];
      if (val === undefined) continue;
      try {
        density.logDensityN(drawMeasures[nm], val, refArrays, 1, opts);
      } catch (err: any) {
        if (isEngineLimitation(err)) throw err;
        throw new Error(`prior draw '${nm}' has no tractable density: ${err && err.message ? err.message : String(err)}`);
      }
    }
  }

  // The likelihood companion to `probePrior`: a likelihood whose density is a
  // STATIC refusal is refused at setup. `normalize` of a zero-mass mixture is
  // that case (spec §06 leaves it undefined), and the IS route refuses it too.
  // A legitimately −∞ likelihood is a normal in-support answer and stays one.
  function probeLik(pt: Record<string, any>): void {
    const env = buildEnv(pt);
    const { refArrays } = pointToRefArrays(pt);
    const opts = { parseSet: makeParseSet(env), resolveMeasureRef: NULL_REF, baseEnv: env };
    for (const term of preparedTerms) {
      try {
        term.score(refArrays, 1, opts);
      } catch (err: any) {
        if (isEngineLimitation(err)) throw err;
        // ONLY the tagged §06-undefined-normalize refusal is a verdict on the
        // model. Everything else is swallowed on purpose: the probe point is
        // assembled from per-latent PRIOR pool atoms, which need not have the
        // axis structure the likelihood body expects, so an unrelated throw here
        // (a broadcast axis mismatch, say) is a probe artifact and NOT evidence
        // that the likelihood is intractable. Treating every throw as a verdict
        // reddened six legitimate models.
        // `modelRefusal` is the same contract for a §06 violation the walker
        // reports at the weight (a negative or NaN `weighted` weight).
        if (err && (err.undefinedNormalize || err.modelRefusal)) {
          throw new Error('the likelihood has no tractable density: '
            + (err.message ? err.message : String(err)));
        }
      }
    }
  }

  function priorOf(pt: Record<string, any>): number { return priorWith(buildEnv(pt, scoreBindings), pt); }
  function likOf(pt: Record<string, any>): number { return likWith(buildEnv(pt, scoreBindings), pt); }

  function logPi(pt: Record<string, any>): number {
    const env = buildEnv(pt, scoreBindings);
    const prior = priorWith(env, pt);
    if (!Number.isFinite(prior)) return -Infinity;
    const lik = likWith(env, pt);
    const lp = prior + lik;
    return Number.isFinite(lp) ? lp : -Infinity;
  }

  // Batched likelihood over N points: when the body references only draws (the
  // common case — clm inlines derived), pack its refArrays straight from the
  // points and score all N in ONE logDensityN(count=N) pass with NO per-atom
  // buildEnv. Returns null when the body needs a derived value (caller falls
  // back to the scalar likWith).
  function batchLik(pts: Array<Record<string, any>>): Float64Array | null {
    const N = pts.length;
    if (!likPerAtomAllDraws) return null;
    const refArrays: Record<string, any> = {};
    for (const nm of likPerAtom) {
      const v0 = pts[0][nm];
      if (typeof v0 === 'number') {
        const a = new Float64Array(N);
        for (let i = 0; i < N; i++) a[i] = +pts[i][nm];
        refArrays[nm] = a;
      } else if (_isComplex(v0) || valueLib.isComplexValue(v0)) {
        const cells = pts.map(pt => valueLib._logicalDense(valueLib.asValue(pt[nm])));
        const packed = valueLib.packUniformCells(cells);
        if (!packed?.im) return null;
        const batch = valueLib.complexValue(packed.data, packed.im, [N, ...packed.innerShape]);
        refArrays[nm] = valueLib.withAtomAxis(batch, cells[0]);
      } else {
        const d0 = flatData(v0);
        if (!d0) return null;
        const D = d0.length | 0;
        // Per-atom rank: a matrix latent carries shape (e.g. [G,M]); preserve it
        // so the batched value is [N, ...atomShape], not a collapsed [N, D].
        const atomShape = (v0 && Array.isArray(v0.shape) && v0.shape.length > 0) ? v0.shape.slice() : [D];
        const data = new Float64Array(N * D);
        for (let i = 0; i < N; i++) {
          const vi = flatData(pts[i][nm]);
          if (!vi || vi.length !== D) return null;
          for (let j = 0; j < D; j++) data[i * D + j] = +vi[j];
        }
        refArrays[nm] = valueLib.withAtomAxis({ shape: [N, ...atomShape], data }, v0);
      }
    }
    try {
      const opts = { parseSet: constParseSet, resolveMeasureRef: NULL_REF, baseEnv: baseEnvConst };
      const r = scoreLikelihood(refArrays, N, opts);
      // If any per-atom result is NaN the density walker hit an unresolvable shape
      // conflict (e.g. atom-batched vs atom-indep ambiguity in an atom-indep param)
      // — fall back to the scalar path rather than propagating NaN as −∞.
      if (!r || r.length !== N) return null;
      for (let i = 0; i < N; i++) { if (r[i] !== r[i]) return null; }  // NaN check
      return r as Float64Array;
    } catch (_err) { return null; }
  }

  // Batched prior + likelihood over N points, as SEPARATE per-atom arrays (no
  // Jacobian). Tempering — π_β = prior + β·lik — needs the two terms apart so a
  // population can be re-tempered to a new β by arithmetic on cached `lik`, with
  // no re-evaluation (SMC). Same batched-likelihood / lean-prior path as
  // logPiBatch. Refusals affect only the row that raised them.
  function priorLikBatch(pts: Array<Record<string, any>>, rejectProposal?: RejectProposal) {
    const N = pts.length;
    const prior = new Float64Array(N);
    const lik = new Float64Array(N);
    const result: { prior: Float64Array; lik: Float64Array } & BatchStatus = { prior, lik };
    if (N === 0) return result;
    const logL = numericLikelihood ? null : batchLik(pts);
    for (let i = 0; i < N; i++) {
      let hasPrior = false;
      try {
        const env = (logL === null || priorNeedsDerived) ? buildEnv(pts[i], scoreBindings) : leanEnvOf(pts[i]);
        const pr = priorWith(env, pts[i]);
        prior[i] = Number.isFinite(pr) ? pr : -Infinity;
        // Outside the prior support even the conditional law may be undefined.
        if (!Number.isFinite(pr)) { lik[i] = -Infinity; continue; }
        hasPrior = true;
        const lk = logL !== null ? logL[i] : likWith(env, pts[i]);
        lik[i] = Number.isFinite(lk) ? lk : -Infinity;
      } catch (error) {
        lik[i] = refusedScore(result, i, error, rejectProposal);
        if (!hasPrior) prior[i] = lik[i];
      }
    }
    return result;
  }

  function logPiBatch(pts: Array<Record<string, any>>, rejectProposal?: RejectProposal) {
    const { prior, lik, refusals } = priorLikBatch(pts, rejectProposal);
    const out: Float64Array & BatchStatus = new Float64Array(prior.length);
    for (let i = 0; i < out.length; i++) {
      const lp = prior[i] + lik[i];
      out[i] = Number.isFinite(lp) ? lp : -Infinity;
    }
    if (refusals) {
      out.refusals = refusals;
      for (const i of refusals.keys()) out[i] = NaN;
    }
    return out;
  }

  return { logPi, logPiBatch, priorLikBatch, priorOf, likOf, probePrior, probeLik };
}

module.exports = { buildLogPi, refusedScore, derivedEvaluator, evaluateDerivedBindings, derivedFieldFailure };
