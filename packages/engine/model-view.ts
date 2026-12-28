'use strict';
const T = require('./transforms.ts');
const values = require('./value.ts');

// Closed-form prior log-densities for the continuous dists we transform.
// (Mirrors density-prims; kept local so ModelView's prior term is independent
// of the observation-consuming density walker.)
const LN_2PI = Math.log(2 * Math.PI);
const PRIOR_LOGPDF: Record<string, (x: number, p: any) => number> = {
  Normal:      (x, p) => -0.5 * LN_2PI - Math.log(p.sigma) - 0.5 * ((x - p.mu) / p.sigma) ** 2,
  Exponential: (x, p) => Math.log(p.rate) - p.rate * x,
  HalfCauchy:  (x, p) => Math.log(2) - Math.log(Math.PI * p.scale) - Math.log1p((x / p.scale) ** 2),
  HalfNormal:  (x, p) => 0.5 * Math.log(2 / Math.PI) - Math.log(p.sigma) - 0.5 * (x / p.sigma) ** 2,
  // extend as dists are added; absence => throw in buildModelView
};

function priorLogpdf(distOp: string, x: number, params: any): number {
  const f = PRIOR_LOGPDF[distOp];
  if (!f) throw new Error(`model-view: no prior log-density for '${distOp}'`);
  return f(x, params);
}

// ─── Legacy sync ModelView (OLD path, used by model-view.test.ts and the
//     mh-backend.test.ts single-latent path via mat-density.ts).
// ─────────────────────────────────────────────────────────────────────────
function buildModelView(spec: any) {
  const latents = spec.latents;
  const names = latents.map((l: any) => l.name);
  const transforms = latents.map((l: any) => T.transformFor(l.support));
  const hasDiscrete = latents.some((l: any) => l.discrete);
  const dim = latents.length;

  function constrainAll(y: Float64Array) {
    const theta: any = {};
    for (let i = 0; i < dim; i++) theta[names[i]] = transforms[i].constrain(y[i]);
    return theta;
  }
  function unconstrainAll(theta: any) {
    const y = new Float64Array(dim);
    for (let i = 0; i < dim; i++) y[i] = transforms[i].unconstrain(theta[names[i]]);
    return y;
  }
  function logPosteriorConstrained(theta: any) {
    let lp = 0;
    for (let i = 0; i < dim; i++) lp += priorLogpdf(latents[i].distOp, theta[names[i]], latents[i].params);
    lp += spec.logLikelihood(theta);
    return lp;
  }
  function logPosterior(y: Float64Array) {
    const theta = constrainAll(y);
    let lp = logPosteriorConstrained(theta);
    for (let i = 0; i < dim; i++) lp += transforms[i].logDetJ(y[i]);   // change of variables
    return lp;
  }
  return { dim, names, hasDiscrete, constrainAll, unconstrainAll, logPosterior, logPosteriorConstrained };
}

// ─── New async vector-aware ModelView (wires mcmc-density.ts scorer) ─────
//
// Contract:
//   constrainAll(y: Float64Array, random) → FLAT record. The random
//   stream restores discrete coordinates summed out of the free score.
//     scalars:  { mu: 0.5, tau: 1.2 }
//     vectors:  { 'theta[0]': 1.0, 'theta[1]': 2.0, … }
//   This flat layout satisfies the driver's  `theta[mv.names[d]]`  indexing.
//
//   logPosteriorConstrained(scorerPt) accepts the SCORER format (with
//     Float64Array vectors), calls logPi(scorerPt) directly.
//
//   logPosterior(y) sums the joint over enumerated states before adding
//   the chart Jacobian. Scoring never draws a discrete value.
//
//   unconstrainAll(scorerPt) accepts scorer format, returns Float64Array(dim).
//
//   latentNames   — unique latent names in declaration order.
//   latentShapes  — { kind: 'scalar' | 'vector', dims?: [d] } per latent.
// ─────────────────────────────────────────────────────────────────────────
async function buildModelViewFromCtx(ctx: any, posteriorDeriv: any): Promise<any> {
  const { buildLogPi, refusedScore } = require('./mcmc-density.ts');
  const modelSpec = require('./model-spec.ts');
  const empirical = require('./empirical.ts');

  // 1. Enumerate latents in declaration order.
  const latents = modelSpec.enumerateLatents(posteriorDeriv, ctx);
  // A record has one coordinate block per leaf, but the prior and the
  // likelihood both consume the original record at each sampled point.
  const recordFields = new Map<string, string[]>();
  const leafLatents: any[] = [];
  function addLeaf(l: any, path: string[]) {
    const name = path.join('.');
    if (l.shape.kind !== 'record') {
      leafLatents.push({ ...l, name, path });
      return;
    }
    recordFields.set(name, l.shape.fields.map((f: any) => f.name));
    for (const f of l.shape.fields) addLeaf(f, [...path, f.name]);
  }
  for (const l of latents) addLeaf(l, [l.name]);

  function restoreRecords(point: Record<string, any>) {
    if (!recordFields.size) return point;
    const value = (name: string): any => {
      const fields = recordFields.get(name);
      return fields ? Object.fromEntries(fields.map(f => [f, value(name + '.' + f)])) : point[name];
    };
    return Object.fromEntries(latents.map((l: any) => [l.name, value(l.name)]));
  }

  // 2. Reject unsupported charts before drawing from the prior.
  for (const l of leafLatents) {
    if (l.support.kind === 'unsupported') {
      const source = ctx.bindings.get(l.measureName)?.closureOf;
      const label = source ? `hidden draw from '${source}'` : `latent '${l.name}'`;
      throw new Error(
        `backend '${ctx.inferenceOpts?.backend || 'mh'}': ${label} (${l.support.distOp}) has no `
        + `unconstraining transform in this engine; use backend 'is' to sample from the prior`);
    }
  }

  // Check the sampling domain before constructing the initialization pool.
  const scorer = await buildLogPi(ctx, posteriorDeriv);

  // 3a. Prior-draw pools per latent (forward samples). These serve two jobs:
  //     (a) the per-atom shape is read from the pool's value.shape — the ground
  //     truth for scalar / vector / MATRIX latents alike (a matrix latent such
  //     as p ~ beta_row_K.(a,b) has a [G,N] per-atom shape that the derivation
  //     walk can't infer statically; the materialised measure carries it); and
  //     (b) one JOINT atom supplies all latents for sampler initialization.
  // Draw bindings share the context's atom axis: matSample reads its parents'
  // atom-i values for its own atom i. Constructor-joint fields instead belong
  // to the joint's independently seeded factor scopes, so read those actual
  // fields rather than looking up their distribution bindings individually.
  const drawPrior = latents.every((l: any) => l.measureName === l.name
    && ctx.bindings.get(l.name)?.type === 'draw');
  // A prior with no forward sampler (an improper reference measure) still
  // has a density, so MH-type setup goes on without the pool. The cause is
  // kept for the readers that need a pool.
  let priorMeasure: any = null;
  let priorError: any = null;
  try { priorMeasure = await ctx.getMeasure(posteriorDeriv.from); } catch (err) { priorError = err; }
  const priorPools: any[] = [];   // per latent: { samples, stride, n } or null
  const poolErrors: any[] = [];
  const weightParents: any[] = priorMeasure ? [priorMeasure] : [];
  for (const l of leafLatents) {
    let pool: any = null;
    try {
      // Draws use the shared context cache. A constructor joint's free inputs
      // instead read its materialized fields, including independent factors.
      let m: any = posteriorDeriv.wholePrior ? priorMeasure
        : drawPrior ? await ctx.getMeasure(l.path[0]) : priorMeasure?.fields?.[l.path[0]];
      for (let i = 1; i < l.path.length; i++) m = m?.fields?.[l.path[i]];
      // A vector field materialised as a tuple of scalar components (a joint
      // of distributions, `joint(Normal(3, 1), Normal(10, 1))`) has no flat
      // samples; read it as the [N, D] value its components form.
      if (m && !m.samples && !m.value && Array.isArray(m.elems) && m.elems.length > 0) {
        m = Object.assign({}, m, { value: require('./materialiser-shared.ts').measureToParamValue(m, l.name, 'model-view') });
      }
      const s = m && (m.samples || (m.value && m.value.data));
      if (s && s.length > 0) {
        // Per-atom size = product of all but the leading (atom) axis.
        let stride = 1;
        if (m.value && Array.isArray(m.value.shape) && m.value.shape.length > 1) {
          for (let k = 1; k < m.value.shape.length; k++) stride *= m.value.shape[k];
        } else if (l.shape.kind === 'vector' && l.shape.dims[0] > 0) {
          stride = l.shape.dims[0];
        }
        pool = { samples: s, imag: m.value?.im ?? m.imag, stride, n: Math.floor(s.length / stride) };
        if (drawPrior) weightParents.push(m);
        // Reconcile the latent's shape with the pool: a >1 per-atom size is a
        // vector latent of that width (fixes matrix/pool-sized latents that the
        // static walk left as scalar or dims:[0]). `atomShape` keeps the FULL
        // per-atom shape (e.g. [2,16] for a matrix) so the scorer can rebuild a
        // correctly-shaped value for indexing — flattening alone would break a
        // likelihood that indexes p[g][j].
        const atomShape = (m.value && Array.isArray(m.value.shape) && m.value.shape.length > 1)
          ? m.value.shape.slice(1) : (stride > 1 ? [stride] : null);
        // A scalar broadcast and a length-one vector may both produce a
        // [N, 1] pool. Use the inferred scalar type to distinguish them.
        const scalar = stride === 1 && ctx.bindings.get(l.measureName)?.inferredType?.kind === 'scalar';
        if (atomShape && !scalar) l.shape = { ...l.shape, kind: 'vector', dims: [stride], atomShape };
        else if (l.shape.kind === 'vector' && l.support?.n == null) l.shape = { kind: 'scalar' };
      }
    } catch (err) { poolErrors[priorPools.length] = err; }
    // A joint with an improper prior has no sample pool. Recover the
    // dimensions of a broadcast real draw from its inferred array type.
    if (!pool && l.shape.kind === 'scalar' && (l.support.kind === 'real' || l.support.kind === 'integer')) {
      const binding = ctx.bindings.get(l.measureName);
      const type = binding?.inferredType;
      const atomShape = binding?.type === 'draw' && type?.kind === 'array' ? type.shape : null;
      if (atomShape?.length && atomShape.every(Number.isInteger)) {
        l.shape = { kind: 'vector', dims: [values.numel(atomShape)], atomShape };
      }
    }
    priorPools.push(pool);
  }
  const poolCause = (li: number): string => {
    const err = poolErrors[li] ?? priorError;
    return err ? `: ${err.message ?? String(err)}` : '';
  };

  // 3. Build the transform BLOCKS, using the reconciled shapes.
  //
  // A block owns one contiguous slice of the unconstrained vector `y` and the
  // bijection onto its constrained coordinates. Most latents give one scalar
  // block per element, so the unconstrained dimension equals the constrained
  // one. Whole-vector supports use ONE block: ordered(K) has K free
  // coordinates, while stdsimplex(K) and zerosum(K) have K−1. Each transform's
  // Jacobian uses that set's reference measure (spec §03).
  //
  // Consequence for consumers: `dim` (unconstrained, what the kernels move in)
  // and `names.length` (constrained output coordinates, what `constrainAll`
  // returns and `drawsByName` keys on) are no longer the same number.
  const blocks: any[]         = [];   // { kind, latent, name?, elem?, K?, yDim?, y0, t }
  const coordNames: string[]  = [];   // e.g. ['mu','tau','p[0]','p[1]','p[2]']
  const latentNames: string[] = [];   // unique latent names
  const latentShapes: any[]   = [];   // { kind:'scalar'|'vector', dims?:[d] }
  const complexCharts = new Map<string, ReturnType<typeof T.complexTransform>>();
  const mixed = require('./mixed-posterior.ts');
  const counting = mixed.countingPlan(leafLatents);
  const integerOffsets: number[] = [];
  let ydim = 0;

  for (const l of leafLatents) {
    latentNames.push(l.name);
    const kind = l.support && l.support.kind;
    latentShapes.push(kind === 'complex' ? { ...l.shape, complex: true } : l.shape);
    const width = l.shape.kind === 'scalar' ? 1 : l.shape.dims[0];
    if (kind === 'integer') {
      const importance = ctx.inferenceOpts?.backend === 'amis';
      const t = mixed.integerTransform(l.support, importance);
      for (let i = 0; i < width; i++) {
        const name = l.shape.kind === 'scalar' ? l.name : `${l.name}[${i}]`;
        coordNames.push(name);
        if (counting.atoms.length) continue;
        if (!importance) integerOffsets.push(ydim);
        blocks.push({ kind: 'scalar', name, latent: l.name, elem: l.shape.kind === 'scalar' ? null : i,
          y0: ydim++, t });
      }
      continue;
    }
    if (kind === 'complex') {
      const t = T.complexTransform(l.shape.atomShape ?? []);
      complexCharts.set(l.name, t);
      blocks.push({ kind, latent: l.name, yDim: 2 * width, y0: ydim, t });
      for (let i = 0; i < 2 * width; i++) coordNames.push(`${l.name}[${i}]`);
      ydim += 2 * width;
      continue;
    }
    const scalar = l.shape.kind === 'scalar';
    for (let i = 0; i < width; i++) coordNames.push(scalar ? l.name : `${l.name}[${i}]`);
    let offset = 0;
    const parts = kind === 'product' && l.shape.outerRank
      ? Array(width / l.support.n).fill(l.support.elements).flat()
      : kind === 'product' ? l.support.elements : [l.support];
    for (const part of parts) {
      const size = kind === 'product' ? part.n ?? 1 : width;
      if (part.kind === 'simplex' || part.kind === 'ordered' || part.kind === 'zerosum') {
        const minWidth = part.kind === 'simplex' ? 2 : 1;
        const k = part.n ?? (l.shape.outerRank ? l.shape.atomShape?.at(-1) : size);
        if (scalar || !(k >= minWidth) || size % k !== 0) {
          throw new Error(`model-view: ${part.kind} latent '${l.name}' needs a vector shape of width ≥ ${minWidth}; got ${JSON.stringify(l.shape)}`);
        }
        const t = part.kind === 'simplex' ? T.simplexTransform(k)
          : part.kind === 'ordered' ? T.orderedTransform(k) : T.zerosumTransform(k);
        const yDim = part.kind === 'ordered' ? k : k - 1;
        for (let i = 0; i < size; i += k) {
          blocks.push({ kind: 'vector', latent: l.name, K: k, offset, yDim, y0: ydim, t });
          offset += k;
          ydim += yDim;
        }
      } else {
        const t = T.transformFor(part);
        for (let i = 0; i < size; i++, offset++) {
          const name = scalar ? l.name : `${l.name}[${offset}]`;
          blocks.push({ kind: 'scalar', latent: l.name, name, elem: scalar ? null : offset, y0: ydim++, t });
        }
      }
    }
    if (offset !== width) throw new Error(`model-view: chart width mismatch for '${l.name}'`);
  }

  const dim = ydim;
  const hasBlockTransform = blocks.some((b: any) => b.kind !== 'scalar');

  // Per-coordinate (μ,σ) of the unconstrained prior IFF it is exactly an
  // independent Gaussian with constant params (every latent Normal-literal,
  // real support) — the elliptical slice sampler's EXACT reference. null ⇒
  // non-Gaussian prior ⇒ that sampler fits a Gaussian reference instead.
  let gaussianPrior: { mu: Float64Array; sigma: Float64Array } | null = null;
  if (!hasBlockTransform) {
    const det = modelSpec.detectGaussianPrior(posteriorDeriv, ctx);
    if (det) {
      const mu = new Float64Array(dim), sigma = new Float64Array(dim);
      let i = 0, ok = true;
      for (let li = 0; li < leafLatents.length && ok; li++) {
        const l = leafLatents[li]; const g = det[l.name];
        if (!g) { ok = false; break; }
        const w = l.shape.kind === 'scalar' ? 1 : l.shape.dims[0];
        for (let j = 0; j < w; j++) { mu[i] = g.mu; sigma[i] = g.sigma; i++; }
      }
      if (ok && i === dim) gaussianPrior = { mu, sigma };
    }
  }

  const { logPi, logPiBatch, priorLikBatch, probePrior, probeLik, likOf } = scorer;
  const collapsed = counting?.atoms.length
    ? mixed.collapsedPosterior(counting.atoms, flatToScorerPt, scorer, dim) : null;
  const integers = integerOffsets.length ? mixed.integerMove(counting.sites, integerOffsets) : null;

  function poolValueAt(l: any, pool: any, atom: number): any {
    if (l.shape.kind === 'scalar') {
      return pool.imag ? { re: pool.samples[atom], im: pool.imag[atom] } : pool.samples[atom];
    }
    const start = atom * pool.stride, end = start + pool.stride;
    const sample = pool.samples.slice(start, end);
    return pool.imag ? values.complexValue(sample, pool.imag.slice(start, end), l.shape.atomShape) : sample;
  }

  // Warmup may have only one atom. If truncation rejects the whole pool,
  // use the sampler's free-coordinate start instead of probing a rejected atom.
  const atom = priorMeasure?.logWeights?.findIndex(Number.isFinite) ?? 0;
  // 4a. A truncated prior can give its first atom zero weight. Probe one
  //     common atom inside the support. Latents without a pool are skipped but
  //     MUST NOT suppress the probe of their pooled siblings. probePrior iterates
  //     ALL draw names and continues when pt[nm] === undefined, so passing all
  //     pooled latents in one combined point is sufficient: it scores each pooled
  //     latent's measure (providing its upstream deps in the env via buildEnv)
  //     while silently skipping the pool-less ones. A static-error prior
  //     (unannotated non-bijection pushfwd) then refuses loudly instead of running
  //     stuck chains on a silent −∞.
  if (atom >= 0) {
    const probePt: Record<string, any> = {};
    let anyPool = false;
    for (let li = 0; li < leafLatents.length; li++) {
      const l = leafLatents[li], pool = priorPools[li];
      if (!pool) continue;
      anyPool = true;
      probePt[l.name] = poolValueAt(l, pool, atom);
    }
    if (anyPool) {
      const point = restoreRecords(probePt);
      try {
        probePrior(point);
      } catch (err: any) {
        const backend = (ctx.inferenceOpts && ctx.inferenceOpts.backend) || 'mh';
        const msg = err && err.message ? err.message : String(err);
        throw new Error(
          `backend '${backend}': ${msg}. MCMC/AMIS must score the prior; use `
          + `backend 'is' (which forward-samples the prior rather than scoring it), `
          + `or annotate the offending transform with bijection(f, f_inv, logvolume).`);
      }
      // 4b. LIKELIHOOD-tractability probe, for the same reason as 4a: a
      //     STATIC refusal is reported at setup. `normalize` of a zero-mass
      //     mixture is that case (spec §06 leaves it undefined), and the IS
      //     route refuses it too. A legitimately −∞ likelihood does not throw
      //     and so does not trip this.
      try {
        probeLik(point);
      } catch (err: any) {
        const backend = (ctx.inferenceOpts && ctx.inferenceOpts.backend) || 'mh';
        const msg = err && err.message ? err.message : String(err);
        throw new Error(`backend '${backend}': ${msg}`);
      }
    }
  }

  // Only a prior draw gives a composite latent its width. This runs after the
  // probes, so a refusal of the model itself is reported first.
  for (let li = 0; li < leafLatents.length; li++) {
    const l = leafLatents[li];
    if (l.shape.fromPool && !priorPools[li]) {
      throw new Error(`model-view: latent '${l.name}' takes its shape from a prior draw, `
        + `and the prior could not be drawn${poolCause(li)}`);
    }
  }

  // Build `nWalkers` initial unconstrained positions from prior draws.
  function initFromPrior(nWalkers: number, prng: () => number): Float64Array[] {
    // §04 reified ancestry and §06 joint composition: select the whole row,
    // retaining shared weighting events once. Zero fallback positions are not
    // draws from a missing prior and must never enter SMC at equal weight.
    const caller = ctx.inferenceOpts?.backend ? `backend '${ctx.inferenceOpts.backend}'` : 'model-view';
    const N = priorPools[0]?.n;
    if (!priorMeasure || !(N > 0) || priorPools.some((p: any) => !p || p.n !== N)
        || N !== ctx.sampleCount) {
      const missing = priorPools.findIndex((p: any) => !p);
      const cause = missing >= 0 ? poolCause(missing) : (priorError ? `: ${priorError.message ?? String(priorError)}` : '');
      throw new Error(`${caller}: prior initialization requires complete, aligned atoms from a sampleable joint prior. `
        + `For density-only priors, use MH, RAM, slice, emcee, DEMCz or ESS.${cause ? ` The prior draw failed${cause}` : ''}`);
    }
    const weights = empirical.propagateLogWeights(weightParents);
    if (weights && weights.length !== N) {
      throw new Error(`${caller}: prior initialization requires one weight per joint atom`);
    }
    const indices = weights ? empirical.multinomialResample(weights, nWalkers, prng) : null;
    const out: Float64Array[] = [];
    for (let w = 0; w < nWalkers; w++) {
      const a = indices ? indices[w] : Math.min(N - 1, Math.floor(prng() * N));
      const scorerPt: Record<string, any> = {};
      for (let li = 0; li < leafLatents.length; li++) {
        const l = leafLatents[li], pool = priorPools[li];
        scorerPt[l.name] = poolValueAt(l, pool, a);
      }
      out.push(unconstrainLeaves(scorerPt, prng));
    }
    return out;
  }

  function complexScorerValue(name: string, at: (coordinate: string) => number): any {
    return complexCharts.get(name)!.constrain((i: number) => at(`${name}[${i}]`));
  }

  // Restore each latent's constrained value from its output streams.
  function flatToScorerPt(flatPt: Record<string, number>): Record<string, any> {
    const rec: Record<string, any> = {};
    for (let li = 0; li < latentNames.length; li++) {
      const nm  = latentNames[li];
      const shp = latentShapes[li];
      if (shp.complex) {
        rec[nm] = complexScorerValue(nm, name => flatPt[name]);
      } else if (shp.kind === 'scalar') {
        rec[nm] = flatPt[nm];
      } else {
        const d = shp.dims[0];
        const vec = new Float64Array(d);
        for (let j = 0; j < d; j++) vec[j] = flatPt[`${nm}[${j}]`];
        // Preserve a matrix's axes.
        rec[nm] = (shp.atomShape && shp.atomShape.length > 1)
          ? { shape: shp.atomShape.slice(), data: vec, outerRank: shp.outerRank }
          : vec;
      }
    }
    return restoreRecords(rec);
  }

  // Read element `j` of a latent's value in either scorer form (Float64Array /
  // shaped Value) or plain-array form.
  function elemOf(v: any, j: number): number {
    if (v instanceof Float64Array) return v[j];
    if (Array.isArray(v)) return +v[j];
    if (v && v.data) return v.data[j];
    /* c8 ignore start -- elemOf is only reached for a latent the shape walk
       already classified as a vector, so a non-indexable value here is an
       internal inconsistency. Coercing it would give every coordinate the same
       number, the silent-wrong outcome this file exists to stop, so throw. */
    throw new Error(
      `model-view: expected an indexable value for a vector latent, got ${typeof v}`);
    /* c8 ignore stop */
  }

  // 5. Driver-compatible constrainAll: Float64Array(dim) → flat record keyed by
  //    the CONSTRAINED coordinate names (`names`, which for a simplex or
  //    zero-sum latent is one key wider than that latent's slice of `y`).
  function constrainAll(y: Float64Array): Record<string, any> {
    const flat: Record<string, any> = {};
    for (let bi = 0; bi < blocks.length; bi++) {
      const b = blocks[bi];
      if (b.kind === 'complex') {
        for (let i = 0; i < b.yDim; i++) flat[`${b.latent}[${i}]`] = y[b.y0 + i];
      } else if (b.kind === 'vector') {
        const p = b.t.constrain(y.subarray(b.y0, b.y0 + b.yDim));
        for (let i = 0; i < b.K; i++) flat[`${b.latent}[${b.offset + i}]`] = p[i];
      } else {
        flat[b.name] = b.t.constrain(y[b.y0]);
      }
    }
    return flat;
  }

  // 6. unconstrainAll: scorer-format record → Float64Array(dim).
  function unconstrainAll(scorerPt: Record<string, any>, random?: () => number): Float64Array {
    if (recordFields.size) {
      scorerPt = Object.fromEntries(leafLatents.map(l =>
        [l.name, l.path.reduce((v: any, key: string) => v[key], scorerPt)]));
    }
    return unconstrainLeaves(scorerPt, random);
  }

  function unconstrainLeaves(scorerPt: Record<string, any>, random?: () => number): Float64Array {
    const y = new Float64Array(dim);
    for (let bi = 0; bi < blocks.length; bi++) {
      const b = blocks[bi];
      if (b.kind === 'complex') {
        y.set(b.t.unconstrain(scorerPt[b.latent]), b.y0);
      } else if (b.kind === 'vector') {
        const src = scorerPt[b.latent];
        const p = new Float64Array(b.K);
        for (let i = 0; i < b.K; i++) p[i] = elemOf(src, b.offset + i);
        const yv = b.t.unconstrain(p);
        for (let k = 0; k < b.yDim; k++) y[b.y0 + k] = yv[k];
      } else {
        const src = scorerPt[b.latent];
        const v = b.elem == null
          ? (typeof src === 'number' ? src : +src)
          : elemOf(src, b.elem);
        y[b.y0] = b.t.unconstrain(v, random);
      }
    }
    return y;
  }

  // Total change-of-variables term Σ log|dθ/dy| over the blocks.
  function logDetJTotal(y: Float64Array): number {
    let j = 0;
    for (let bi = 0; bi < blocks.length; bi++) {
      const b = blocks[bi];
      if (b.kind === 'complex') continue;  // paired Cartesian coordinates have unit Jacobian
      j += b.kind === 'vector'
        ? b.t.logDetJ(y.subarray(b.y0, b.y0 + b.yDim))
        : b.t.logDetJ(y[b.y0]);
    }
    return j;
  }

  // 7. logPosteriorConstrained: scorer-format record → scalar (no Jacobian).
  function logPosteriorConstrained(scorerPt: Record<string, any>): number {
    return logPi(scorerPt);
  }

  // 8. logPosterior: unconstrained Float64Array → scalar (includes Jacobian).
  function logPosterior(y: Float64Array): number {
    if (integers && !integers.inside(y)) return -Infinity;
    const flatPt = constrainAll(y);
    if (collapsed) return collapsed.score(flatPt, false).logMass + logDetJTotal(y);
    const scorerPt = flatToScorerPt(flatPt);
    let lp = logPi(scorerPt);
    lp += logDetJTotal(y);
    return lp;
  }

  // 8b. logPosteriorBatch: N unconstrained vectors → Float64Array(N). Batches
  // the likelihood through one logDensityN(count=N) pass (see mcmc-density
  // logPiBatch); the change-of-variables Jacobian is added per atom.
  function logPosteriorBatch(ys: Float64Array[], rejectProposal?: (err: unknown, index: number) => void) {
    if (counting) {
      const result = new Float64Array(ys.length);
      for (let i = 0; i < ys.length; i++) {
        try { result[i] = logPosterior(ys[i]); }
        catch (error) { result[i] = refusedScore(result, i, error, rejectProposal); }
      }
      return result;
    }
    const N = ys.length;
    const pts = new Array(N);
    const jac = new Float64Array(N);
    for (let a = 0; a < N; a++) {
      const y = ys[a];
      pts[a] = flatToScorerPt(constrainAll(y));
      jac[a] = logDetJTotal(y);
    }
    const lp = logPiBatch(pts, rejectProposal);
    for (let a = 0; a < N; a++) if (Number.isFinite(lp[a])) lp[a] += jac[a];
    return lp;
  }

  // Nested sampling works in the prior cube. Read its constrained values
  // directly, without a lossy inverse transform near support boundaries.
  function continuousColumns(point: Record<string, any>) {
    const flat: Record<string, number> = {};
    for (const l of leafLatents) {
      if (l.support.kind === 'integer') continue;
      const x = point[l.name];
      if (l.shape.kind === 'scalar') flat[l.name] = x;
      else for (let j = 0; j < l.shape.dims[0]; j++) flat[`${l.name}[${j}]`] = elemOf(x, j);
    }
    return flat;
  }

  // 8c. logPriorLikBatch: N unconstrained vectors → { prior, lik } per atom,
  // where prior INCLUDES the change-of-variables Jacobian (so a tempered target
  // log π_β = prior + β·lik is correct for any β, and at β=1 reproduces
  // logPosteriorBatch). Used by the SMC sampler to re-temper a population by
  // arithmetic on cached `lik` with no re-evaluation.
  function logPriorLikBatch(ys: Float64Array[], rejectProposal?: (err: unknown, index: number) => void) {
    const N = ys.length;
    if (counting) {
      const prior = new Float64Array(N).fill(-Infinity);
      const lik = new Float64Array(N).fill(-Infinity);
      const result = { prior, lik };
      for (let a = 0; a < N; a++) {
        const y = ys[a];
        if (integers && !integers.inside(y)) continue;
        const flat = constrainAll(y);
        try {
          if (collapsed) {
            const { logPrior, logMass } = collapsed.score(flat, true);
            if (!Number.isFinite(logPrior)) continue;
            prior[a] = logPrior + logDetJTotal(y);
            lik[a] = logMass - logPrior;
          } else {
            const point = flatToScorerPt(flat);
            prior[a] = scorer.priorOf(point) + logDetJTotal(y);
            if (Number.isFinite(prior[a])) lik[a] = likOf(point);
          }
        } catch (error) {
          lik[a] = refusedScore(result, a, error, rejectProposal);
          if (!Number.isFinite(prior[a])) prior[a] = lik[a];
        }
      }
      return result;
    }
    const pts = new Array(N);
    const jac = new Float64Array(N);
    for (let a = 0; a < N; a++) {
      const y = ys[a];
      pts[a] = flatToScorerPt(constrainAll(y));
      jac[a] = logDetJTotal(y);
    }
    const result = priorLikBatch(pts, rejectProposal);
    for (let a = 0; a < N; a++) if (Number.isFinite(result.prior[a])) result.prior[a] += jac[a];
    return result;
  }

  return {
    dim,
    // CONSTRAINED output coordinate names. `names.length` is the number of
    // output coordinates and `dim` the unconstrained dimension the kernels move
    // in; they differ for simplex and zero-sum block transforms,
    // so a consumer building `drawsByName` must iterate `names.length`.
    names: coordNames,
    hasDiscrete: !!counting,
    integerProposal: integers?.propose,
    constrainAll: collapsed
      ? (y: Float64Array, random: () => number, zeroWeight?: boolean) => collapsed.draw(constrainAll(y), random, zeroWeight)
      : constrainAll,
    unconstrainAll,
    complexScorerValue,
    logPosterior,
    logPosteriorBatch,
    logPriorLikBatch,
    logPosteriorConstrained,
    likOf: collapsed ? (point: Record<string, any>) => {
      const { logMass, logPrior } = collapsed.score(continuousColumns(point), true);
      return Number.isFinite(logPrior) ? logMass - logPrior : -Infinity;
    } : likOf,
    restoreNested: collapsed ? (point: Record<string, any>, random: () => number, zeroWeight: boolean) =>
      flatToScorerPt(collapsed.draw(continuousColumns(point), random, zeroWeight)) : undefined,
    // Availability only: malformed atom/weight axes must still fail inside
    // initFromPrior. Density-only MCMC can initialize without prior samples.
    hasPriorSamples: atom >= 0 && priorPools.every(p => p !== null),
    initFromPrior,
    gaussianPrior,
    latentNames,
    latentShapes,
    recordFields,
    restoreRecords,
  };
}

module.exports = { buildModelView, buildModelViewFromCtx, priorLogpdf };
