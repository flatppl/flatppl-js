// packages/engine/mcmc-driver.ts
'use strict';
const rng = require('./rng.ts');
const sampler = require('./sampler.ts');
const diagnostics = require('./diagnostics.ts');
const { isParameterDomainError } = require('./param-domains.ts');

// Box-Muller gaussian noise from a U(0,1) prng. Shared proposal primitive
// (proposal noise need not match the engine's inverse-CDF sampler).
function gaussianNoise(prng: () => number): number {
  const u1 = Math.max(prng(), 1e-300), u2 = prng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

// Fixed-proposal batched Metropolis step. Each walker proposes
// y' = y + scale·L·z (z ~ N(0,I), L lower-triangular Cholesky factor), the whole
// sweep is scored in ONE logPosteriorBatch, then each walker accepts independently.
// RNG is drawn per walker in the scalar-path order (proposal noise, then the
// accept-uniform) so the prng stream is bit-identical to a per-walker scalar loop —
// one batched likelihood eval instead of nWalkers scalar ones. Shared by the mh
// (sample-phase) and RAM kernels; both run FIXED-proposal chains outside warmup.
function fixedProposalBatchStep(ensemble: Float64Array[], logp: Float64Array, mv: any, prng: () => number, L: Float64Array, scale: number, dim: number, z: Float64Array) {
  const nWalkers = ensemble.length;
  const props: Float64Array[] = new Array(nWalkers);
  const us = new Float64Array(nWalkers);
  for (let w = 0; w < nWalkers; w++) {
    const y = ensemble[w];
    for (let d = 0; d < dim; d++) z[d] = gaussianNoise(prng);
    const yProp = Float64Array.from(y);
    for (let i = 0; i < dim; i++) {
      let acc = 0;
      for (let k = 0; k <= i; k++) acc += L[i * dim + k] * z[k];
      yProp[i] = y[i] + scale * acc;
    }
    props[w] = yProp; us[w] = prng();
  }
  const lps = mv.logPosteriorBatch(props);
  let accepts = 0, proposals = 0;
  for (let w = 0; w < nWalkers; w++) {
    proposals++;
    if (Math.log(us[w] + 1e-300) < (lps[w] - logp[w])) {
      ensemble[w] = props[w]; logp[w] = lps[w]; accepts++;
    }
  }
  return { accepts, proposals };
}

/** Kernels yield at independent score batches, never within an update.
 * Keep the synchronous engine API for local scores. A worker can await a
 * remote batch without changing the order of proposals or random draws. */
function batched<T extends unknown[], R>(steps: (...args: T) => Generator<any, R, any>) {
  return (...args: T) => {
    const work = steps(...args);
    function resume(value?: any): R | Promise<R> {
      let next = work.next(value);
      while (!next.done) {
        if (next.value instanceof Promise) return next.value.then(resume);
        next = work.next(next.value);
      }
      return next.value;
    }
    return resume();
  };
}

// Ensemble MCMC driver shared by every kernel. Holds nWalkers positions in
// unconstrained ℝⁿ; each iteration delegates the move to kernel.step.
const runMcmc = batched(function* (mv: any, kernel: any, opts: any) {
  const dim = mv.dim;                       // unconstrained: what the kernels move in
  const outDim = mv.names.length;           // constrained output coordinates
  const nWalkers = opts.nWalkers ?? kernel.defaultWalkers?.(dim) ?? 4;
  const warmup = opts.warmup ?? 1000;
  const draws = opts.draws ?? 1000;
  const seed = opts.seed ?? 0;
  const initSpread = opts.initSpread ?? 1;
  if (opts.proposalScale != null && !(opts.proposalScale > 0 && Number.isFinite(opts.proposalScale))) {
    throw new Error('Proposal scale must be finite and positive');
  }
  if (opts.proposalAcceptance != null && !(opts.proposalAcceptance > 0 && opts.proposalAcceptance < 1)) {
    throw new Error('Proposal acceptance target must lie between zero and one');
  }

  const baseKey = rng.keyFromSeed(seed);
  const prng = sampler.makePhiloxPrngAdapter(rng.stateFromKey(baseKey[0], baseKey[1]));

  // Explicit free-coordinate positions take precedence. Otherwise use aligned
  // prior atoms when available. Missing prior samples or a non-finite posterior
  // at an automatic start use a bounded free-coordinate box. Retrying the prior
  // pool alone cannot recover when warmup has only one atom. These fallback
  // points are MCMC starts, never prior draws.
  const freeInit = !opts.initPositions && mv.hasPriorSamples === false;
  const init: Float64Array[] | null = opts.initPositions
    || (!freeInit && typeof mv.initFromPrior === 'function' ? mv.initFromPrior(nWalkers, prng) : null);
  const ensemble = new Array(nWalkers);
  const logp = new Float64Array(nWalkers);
  for (let w = 0; w < nWalkers; w++) {
    let y: Float64Array;
    if (freeInit) {
      y = new Float64Array(dim);
    } else if (init && init[w]) {
      y = Float64Array.from(init[w]);
    } else {
      y = new Float64Array(dim);
      for (let d = 0; d < dim; d++) y[d] = initSpread * gaussianNoise(prng);
    }
    if (!freeInit) logp[w] = mv.logPosterior(y);
    if (freeInit || (!opts.initPositions && !Number.isFinite(logp[w]))) {
      for (let attempt = 0; attempt < 100; attempt++) {
        for (let d = 0; d < dim; d++) y[d] = 4 * prng() - 2;
        logp[w] = mv.logPosterior(y);
        if (Number.isFinite(logp[w])) break;
      }
      if (!Number.isFinite(logp[w])) {
        throw new Error(`sampler: could not find a finite log-posterior for walker ${w + 1} `
          + 'after 100 initial positions in [-2,2] free coordinates. '
          + 'The chain cannot move. '
          + 'Supply finite initPositions inside the posterior support.');
      }
    }
    ensemble[w] = y;
  }

  // Explicit positions are left unchanged. Refuse an entirely non-finite
  // ensemble instead of risking frozen positions being presented as draws.
  {
    let anyFinite = false;
    for (let w = 0; w < nWalkers; w++) if (Number.isFinite(logp[w])) { anyFinite = true; break; }
    if (!anyFinite) {
      throw new Error(
        `sampler: log-posterior is not finite at ANY of the ${nWalkers} initial positions, `
        + 'so no proposal can be accepted and the chains cannot move. Check that the '
        + 'likelihood scores finitely at a prior draw (a mis-parameterised or '
        + 'unresolvable density scores -Infinity everywhere), or supply initPositions '
        + 'inside the support.');
    }
  }

  // A proposal that puts a distribution parameter outside its declared value
  // set (§08) is rejected, counted and reported, as Stan rejects a domain error
  // in a proposal. At an initial position above, the same error is fatal. Any
  // other error still aborts the run.
  const rejected = { count: 0, first: null as string | null };
  const reject = (err: any): number => {
    if (!isParameterDomainError(err)) throw err;
    rejected.count++;
    rejected.first ??= err.message;
    return -Infinity;
  };
  const scoreProposal = (y: Float64Array): number => {
    try { return mv.logPosterior(y); } catch (err) { return reject(err); }
  };
  const proposals = Object.create(mv);
  proposals.logPosterior = scoreProposal;
  if (typeof mv.logPosteriorBatch === 'function') {
    proposals.logPosteriorBatch = (ys: Float64Array[]): Float64Array => {
      try { return mv.logPosteriorBatch(ys, reject); } catch (err) {
        reject(err);
        rejected.count--;
        return Float64Array.from(ys, scoreProposal);
      }
    };
  }

  if (opts.scoreBatch) {
    const local = proposals.logPosteriorBatch;
    proposals.logPosteriorBatch = (points: Float64Array[]) => opts.scoreBatch(points, local);
  }

  const exact = dim === 0 && mv.hasDiscrete;
  const adaptState = !exact && kernel.init ? kernel.init(nWalkers, dim, opts, mv) : {};
  if (opts.proposalCovariance && !opts.initAdapt) {
    const { covarianceFactor } = require('./sampler-whitening.ts');
    adaptState.L = covarianceFactor(opts.proposalCovariance, dim);
    adaptState.scale = opts.proposalScale ?? 1;
  }
  // Frozen proposal from a prior warmup phase ({L, scale}). Running with warmup=0
  // then makes every step a fixed-proposal sampling step (no re-adaptation), so
  // independent chains can be distributed across workers after adaptation stops.
  if (opts.initAdapt) {
    if (opts.initAdapt.L) adaptState.L = opts.initAdapt.L;
    if (typeof opts.initAdapt.scale === 'number') adaptState.scale = opts.initAdapt.scale;
  }
  // Write into the final per-coordinate columns in chain order. Diagnostics
  // can read each chain as a view, without a second copy or a row per draw.
  const columns = Array.from({ length: outDim }, () => new Float64Array(nWalkers * draws));
  let acceptTotal = 0, proposalTotal = 0;

  const onProgress = typeof opts.onProgress === 'function' ? opts.onProgress : null;
  const total = warmup + draws;
  const progStep = Math.max(1, Math.floor(total / 50));   // ~2% granularity
  for (let it = 0; it < total; it++) {
    const phase = it < warmup ? 'warmup' : 'sample';
    if (!exact) {
      const step = kernel.step(ensemble, logp, proposals, prng, adaptState, phase);
      const r = step instanceof Promise ? yield step : step;
      acceptTotal += r.accepts; proposalTotal += r.proposals;
    }
    // A second transition targets the integer sites directly. Keep the
    // selected kernel's own acceptance and adaptation statistics separate.
    if (mv.integerProposal) {
      const candidates = ensemble.map(y => mv.integerProposal(y, prng));
      const scores = yield proposals.logPosteriorBatch(candidates);
      for (let w = 0; w < nWalkers; w++) {
        if (Number.isFinite(scores[w]) && Math.log(prng()) < scores[w] - logp[w]) {
          ensemble[w] = candidates[w];
          logp[w] = scores[w];
        }
      }
    }
    if (onProgress && (it % progStep === 0 || it === total - 1)) onProgress((it + 1) / total, phase);
    if (it >= warmup) {
      for (let w = 0; w < nWalkers; w++) {
        const theta = mv.constrainAll(ensemble[w], prng);
        const index = w * draws + (it - warmup);
        for (let d = 0; d < outDim; d++) columns[d][index] = theta[mv.names[d]];
      }
    }
  }

  const drawsByName: Record<string, Float64Array> = {}, walkersByName: Record<string, Float64Array[]> = {}, perParam: Record<string, any> = {};
  for (let d = 0; d < outDim; d++) {
    const name = mv.names[d];
    const flat = columns[d];
    const perWalker = Array.from({ length: nWalkers }, (_, w) => flat.subarray(w * draws, (w + 1) * draws));
    drawsByName[name] = flat;
    walkersByName[name] = perWalker;
    if (!opts.deferDiagnostics) {
      perParam[name] = { rHat: diagnostics.splitRHat(perWalker), essBulk: diagnostics.essBulk(perWalker) };
    }
  }
  const acceptRate = proposalTotal > 0 ? acceptTotal / proposalTotal : 0;
  // endPositions = final unconstrained ensemble; a warmup-only run (draws=0)
  // returns it (with the tuned adaptState) so a later sampling phase on another
  // worker can resume the warmed chains under the frozen proposal.
  const endPositions = ensemble.map((y: Float64Array) => Float64Array.from(y));
  return mcmcResult(drawsByName, walkersByName, acceptRate, adaptState, endPositions, perParam,
    rejected.count ? { count: rejected.count, first: rejected.first } : null);
});

// Maglev OSR miscompile, nodejs/node#66457, fixed in V8 15.2.
function mcmcResult(drawsByName: any, walkers: any, acceptRate: number, adaptState: any, endPositions: any, perParam: any, parameterRejections: any) {
  const diagnostics: any = { acceptRate, perParam };
  // Proposals rejected because a parameter left its declared value set.
  if (parameterRejections) diagnostics.parameterRejections = parameterRejections;
  return { drawsByName, walkers, acceptRate, adaptState, endPositions, diagnostics };
}

module.exports = { batched, runMcmc, gaussianNoise, fixedProposalBatchStep };
