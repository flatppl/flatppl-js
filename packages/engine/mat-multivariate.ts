'use strict';

// Per-kind materialiser handlers for multivariate distributions.
//
// Spec §08: MvNormal / Dirichlet / Multinomial / Wishart /
// InverseWishart / LKJ / LKJCholesky / BinnedPoissonProcess. Each
// produces a vector- or matrix-atom EmpiricalMeasure (Value
// shape=[N, ...intrinsic-dims], atom-major). Except Multinomial and BinnedPoissonProcess,
// these require atom-independent parameters — per-atom params (kernel-body
// hierarchies over a multivariate distribution) are a documented
// follow-up (TODO §08).
//
// Each handler returns a Promise<EmpiricalMeasure>. The shared
// plumbing (measureFromValue / nameSeed / collectRefArrays /
// prepareDensityRefs) lives in `./materialiser-shared.ts`.

import type {
  DerivationBinnedPoissonProcess,
  DerivationDirichlet,
  DerivationInverseWishart,
  DerivationLKJ,
  DerivationLKJCholesky,
  DerivationMultinomial,
  DerivationMvNormal,
  DerivationWishart,
  EmpiricalMeasure,
} from './engine-types';

const orchestrator = require('./orchestrator.ts');
const valueLib     = require('./value.ts');
const paramDomains = require('./param-domains.ts');
const shared       = require('./materialiser-shared.ts');
const draws        = require('./multivariate-draws.ts');

const { nameSeed, measureFromValue } = shared;

// =====================================================================
// matMvNormal — atom-batched n-vector draws
// =====================================================================

function matMvNormal(name: string, d: DerivationMvNormal, ctx: any) {
  // THIN REFUSAL (5h-A retired the terminal materialiser). Every
  // lowerable MvNormal is rewritten at lift time to the canonical §22
  // decomposition `pushfwd(affine(chol(cov), mu), iid(Normal(0,1), D))`
  // — static D, dynamic D (lengthof count), positional form, dynamic /
  // hoisted-inline shapes all included (lift.inlineMvNormalLift). An
  // MvNormal IR node that still reaches classification is one the gate
  // POSITIVELY refused, and it could not have materialised on the old
  // affine machinery either:
  //   - a matrix-form mean (spec §08: mu is a VECTOR — the [1,1]
  //     rowstack mean is invalid input, formerly "worked" by accident);
  //   - mu/cov carrying reification formals OUTSIDE a recognized
  //     composite-body shape (the §21 recognizers own those);
  //   - a malformed call (missing mu/cov).
  // Refusing here keeps the error channel clean and per-binding instead
  // of a vague "no derivation".
  const distIR: any = d.distIR || {};
  const hasMu = !!(distIR.kwargs && distIR.kwargs.mu);
  const hasCov = !!(distIR.kwargs && distIR.kwargs.cov);
  const why = (!hasMu || !hasCov)
    ? 'mu and cov are required (spec §08)'
    : 'mu must be a rank-1 VECTOR and cov a SQUARE matrix matching '
      + "mu's length (spec §08) — a matrix-form mean, mismatched mu/cov "
      + 'dims, or a formal-carrying argument outside a recognized '
      + 'kernel-composite shape does not lower to the §22 '
      + 'pushfwd-of-iid decomposition';
  return Promise.reject(new Error(
    "MvNormal '" + name + "': not lowerable to pushfwd(affine, iid) — " + why));
}

// =====================================================================
// matDirichlet — atom-batched probability-simplex draws
// =====================================================================
//
// Spec §08: Dirichlet(alpha = [a_1, ..., a_K]). Atom is a length-K
// probability vector summing to 1. Per-coord rep: g_k ~ Gamma(a_k, 1)
// independently across coords, then x = g / sum(g) (l1-normalize).
//
// Implementation: K worker calls (one per coord) each drawing N gamma
// variates; combine into atom-major shape=[N, K] + l1-normalize per
// atom.
//
// alpha must be atom-independent (literal vector or fixed-phase
// binding). Per-atom alpha (a vector that varies across N atoms) is
// deferred — it requires per-atom Gamma parameters, which the worker's
// sampleN doesn't broadcast through.
function matDirichlet(name: string, d: DerivationDirichlet, ctx: any): Promise<EmpiricalMeasure> {
  const distIR = d.distIR as any;
  const alphaIR = (distIR.kwargs && distIR.kwargs.alpha)
    || (distIR.args && distIR.args[0]);
  if (!alphaIR) {
    return Promise.reject(new Error('Dirichlet: requires alpha argument'));
  }
  const alphaVal = orchestrator.resolveIRToValue(alphaIR, ctx.bindings, ctx.fixedValues);
  if (alphaVal == null) {
    return Promise.reject(new Error('Dirichlet: cannot resolve alpha (per-atom alpha deferred)'));
  }
  const alphaValue = valueLib.asValue(alphaVal);
  if (alphaValue.shape.length !== 1) {
    return Promise.reject(new Error(
      'Dirichlet: alpha must be a vector, got shape=' + JSON.stringify(alphaValue.shape)));
  }
  const K = alphaValue.shape[0];
  if (K === 0) {
    return Promise.reject(new Error('Dirichlet: alpha must be non-empty'));
  }
  for (let k = 0; k < K; k++) {
    if (!(alphaValue.data[k] > 0)) {
      return Promise.reject(new Error(
        'Dirichlet: alpha[' + k + '] = ' + alphaValue.data[k] + ' must be positive'));
    }
  }
  const N = ctx.sampleCount;
  const promises: Promise<any>[] = [];
  for (let k = 0; k < K; k++) {
    const gammaIR = {
      kind: 'call', op: 'Gamma',
      kwargs: {
        shape: { kind: 'lit', value: alphaValue.data[k] },
        rate:  { kind: 'lit', value: 1 },
      },
    };
    promises.push(ctx.sendWorker({
      type: 'sampleN', ir: gammaIR, count: N,
      refArrays: {},
      seed: nameSeed(name + '|' + k, ctx.rootKey),
    }));
  }
  return Promise.all(promises).then((replies: any[]) => {
    const data = new Float64Array(N * K);
    for (let i = 0; i < N; i++) {
      let sum = 0;
      for (let k = 0; k < K; k++) {
        const v = replies[k].samples[i];
        data[i * K + k] = v;
        sum += v;
      }
      const inv = sum > 0 ? 1 / sum : 0;
      for (let k = 0; k < K; k++) data[i * K + k] *= inv;
    }
    const result: any = { shape: [N, K], data };
    return measureFromValue(result, {
      logWeights: null,
      logTotalmass: 0,
      n_eff: N,
    });
  });
}

// =====================================================================
// matMultinomial — atom-batched K-vector count draws
// =====================================================================
//
// Spec §08: Multinomial(n, p) — n iid Categorical(p) draws aggregated
// into a length-K count vector. Atom is shape=[K] non-negative integers
// summing to n. A conditional law needs its own probabilities per atom.
function matMultinomial(name: string, d: DerivationMultinomial, ctx: any): Promise<EmpiricalMeasure> {
  const distIR = d.distIR as any;
  const nIR = (distIR.kwargs && distIR.kwargs.n)
    || (distIR.args && distIR.args[0]);
  const pIR = (distIR.kwargs && distIR.kwargs.p)
    || (distIR.args && distIR.args[1]);
  if (!nIR || !pIR) {
    return Promise.reject(new Error('Multinomial: requires n and p arguments'));
  }
  const refs = orchestrator.collectSelfRefs(distIR);
  if ([...refs].some(key => ctx.bindings.get(key)?.phase !== 'fixed')) {
    const ir = shared.inlineCallableRefs(require('./derivations.ts').inlineUserCalls(distIR, ctx.bindings), ctx.bindings);
    const parents: any[] = [];
    return shared.collectRefArrays(ir, ctx, parents).then((refArrays: any) => ctx.sendWorker({
      type: 'sampleN', ir, count: ctx.sampleCount, refArrays, seed: nameSeed(name, ctx.rootKey),
    })).then((reply: any) => shared.measureFromReply(reply, ctx.sampleCount, {
      logWeights: require('./empirical.ts').propagateLogWeights(parents),
    }));
  }
  const nVal = orchestrator.resolveIRToValue(nIR, ctx.bindings, ctx.fixedValues);
  const pVal = orchestrator.resolveIRToValue(pIR, ctx.bindings, ctx.fixedValues);
  if (typeof nVal !== 'number' || !Number.isInteger(nVal) || nVal < 0) {
    return Promise.reject(new Error('Multinomial: n must be a non-negative integer'));
  }
  const pValue = valueLib.asValue(pVal);
  if (pValue.shape.length !== 1) {
    return Promise.reject(new Error(
      'Multinomial: p must be a vector, got shape=' + JSON.stringify(pValue.shape)));
  }
  const K = pValue.shape[0];
  if (K === 0) {
    return Promise.reject(new Error('Multinomial: p must be non-empty'));
  }
  let pSum = 0;
  for (let k = 0; k < K; k++) {
    if (!(pValue.data[k] >= 0)) {
      return Promise.reject(new Error(
        'Multinomial: p[' + k + '] = ' + pValue.data[k] + ' must be non-negative'));
    }
    pSum += pValue.data[k];
  }
  if (!(pSum > 0)) {
    return Promise.reject(new Error('Multinomial: p must sum to > 0'));
  }
  try {
    paramDomains.checkParam('Multinomial', 'p', pValue);
  } catch (error) {
    return Promise.reject(error);
  }
  const N = ctx.sampleCount;
  const n = nVal | 0;
  const catIR: any = {
    kind: 'call', op: 'Categorical',
    kwargs: {
      p: {
        kind: 'call', op: 'vector',
        args: Array.from(pValue.data, (v) => ({ kind: 'lit', value: v })),
      },
    },
  };
  if (n === 0) {
    const data = new Float64Array(N * K);
    const result: any = { shape: [N, K], data };
    return Promise.resolve(measureFromValue(result, {
      logWeights: null,
      logTotalmass: 0,
      n_eff: N,
    }));
  }
  return ctx.sendWorker({
    type: 'sampleN', ir: catIR, count: N * n,
    refArrays: {},
    seed: nameSeed(name, ctx.rootKey),
  }).then((reply: any) => {
    const draws = reply.samples; // Float64Array(N*n), each in 1..K
    const data = new Float64Array(N * K);
    for (let i = 0; i < N; i++) {
      const base = i * n;
      for (let j = 0; j < n; j++) {
        const cat = (draws[base + j] | 0) - 1;  // 1-indexed → 0-indexed
        if (cat >= 0 && cat < K) data[i * K + cat] += 1;
      }
    }
    const result: any = { shape: [N, K], data };
    return measureFromValue(result, {
      logWeights: null,
      logTotalmass: 0,
      n_eff: N,
    });
  });
}

// =====================================================================
// matWishart / matInverseWishart — atom-batched n×n SPD matrix draws
// via Bartlett decomposition
// =====================================================================
//
// Spec §08: Wishart(nu, scale) with scale ∈ SPD(n) and nu > n - 1.
// Bartlett decomposition: A is n×n lower-triangular with
//   A[i,i] ~ sqrt(Chi²_{nu - i})   (for 0-indexed slot i)
//   A[i,j] ~ Normal(0, 1)  for i > j
//   A[i,j] = 0             for i < j
// L = lower_cholesky(scale); W = (L A)(L A)^T.

function matWishart(name: string, d: DerivationWishart, ctx: any): Promise<EmpiricalMeasure> {
  return wishartCore(name, d.distIR, ctx, /*invert=*/false);
}

function matInverseWishart(name: string, d: DerivationInverseWishart, ctx: any): Promise<EmpiricalMeasure> {
  return wishartCore(name, d.distIR, ctx, /*invert=*/true);
}

function wishartCore(name: string, distIR: any, ctx: any, invert: boolean): Promise<EmpiricalMeasure> {
  const valueOps = require('./value-ops.ts');
  const sampler  = require('./sampler.ts');
  const opLabel = invert ? 'InverseWishart' : 'Wishart';
  const nuIR = (distIR.kwargs && distIR.kwargs.nu)
    || (distIR.args && distIR.args[0]);
  const scaleIR = (distIR.kwargs && distIR.kwargs.scale)
    || (distIR.args && distIR.args[1]);
  if (!nuIR || !scaleIR) {
    return Promise.reject(new Error(`${opLabel}: requires nu and scale arguments`));
  }
  const nuVal = orchestrator.resolveIRToValue(nuIR, ctx.bindings, ctx.fixedValues);
  if (typeof nuVal !== 'number') {
    return Promise.reject(new Error(`${opLabel}: nu must be a number`));
  }
  const scaleVal = orchestrator.resolveIRToValue(scaleIR, ctx.bindings, ctx.fixedValues);
  if (scaleVal == null) {
    return Promise.reject(new Error(`${opLabel}: cannot resolve scale (per-atom scale deferred)`));
  }
  const scaleValue = Array.isArray(scaleVal) && scaleVal.length > 0 && Array.isArray(scaleVal[0])
    ? valueOps._nestedToValue(scaleVal)
    : valueLib.asValue(scaleVal);
  if (scaleValue.shape.length !== 2 || scaleValue.shape[0] !== scaleValue.shape[1]) {
    return Promise.reject(new Error(
      `${opLabel}: scale must be a square matrix, got shape=` + JSON.stringify(scaleValue.shape)));
  }
  const n = scaleValue.shape[0];
  if (!(nuVal > n - 1)) {
    return Promise.reject(new Error(
      `${opLabel}: nu (${nuVal}) must be > n - 1 = ${n - 1}`));
  }
  try {
    paramDomains.checkParam(opLabel, 'scale', scaleValue);
  } catch (error) {
    return Promise.reject(error);
  }
  let scaleForBartlett: any;
  let LS: any;
  try {
    if (invert) {
      scaleForBartlett = sampler._internal.ARITH_OPS.inv(scaleValue);
      LS = sampler._internal.ARITH_OPS.lower_cholesky(scaleForBartlett);
    } else {
      scaleForBartlett = scaleValue;
      LS = sampler._internal.ARITH_OPS.lower_cholesky(scaleValue);
    }
  } catch (err) {
    return Promise.reject(new Error(`${opLabel}: ` + (err as any).message));
  }
  const N = ctx.sampleCount;
  const diagPromises: Promise<any>[] = [];
  for (let i = 0; i < n; i++) {
    const gammaIR = {
      kind: 'call', op: 'Gamma',
      kwargs: {
        shape: { kind: 'lit', value: (nuVal - i) / 2 },
        rate:  { kind: 'lit', value: 0.5 },
      },
    };
    diagPromises.push(ctx.sendWorker({
      type: 'sampleN', ir: gammaIR, count: N,
      refArrays: {},
      seed: nameSeed(name + '|diag|' + i, ctx.rootKey),
    }));
  }
  const offDiagPerAtom = n * (n - 1) / 2;
  const offDiagP = offDiagPerAtom > 0 ? ctx.sendWorker({
    type: 'sampleN',
    ir: { kind: 'call', op: 'Normal',
          kwargs: { mu: { kind: 'lit', value: 0 }, sigma: { kind: 'lit', value: 1 } } },
    count: N * offDiagPerAtom,
    refArrays: {},
    seed: nameSeed(name + '|offdiag', ctx.rootKey),
  }) : Promise.resolve({ samples: new Float64Array(0) });
  return Promise.all([Promise.all(diagPromises), offDiagP]).then(([diagReplies, offDiagReply]: any[]) => {
    const data = new Float64Array(N * n * n);
    const chi2 = new Float64Array(n);
    const LSdata = valueLib.densify(LS).data;
    for (let atom = 0; atom < N; atom++) {
      for (let i = 0; i < n; i++) chi2[i] = diagReplies[i].samples[atom];
      const normals = offDiagReply.samples.subarray(atom * offDiagPerAtom, (atom + 1) * offDiagPerAtom);
      draws.bartlettAtom(LSdata, n, chi2, normals, invert, data, atom * n * n);
    }
    const result: any = { shape: [N, n, n], data };
    return measureFromValue(result, {
      logWeights: null,
      logTotalmass: 0,
      n_eff: N,
    });
  });
}

// =====================================================================
// matLKJCholesky — atom-batched n×n lower-triangular Cholesky factor
// =====================================================================
//
// Spec §08: LKJCholesky(n, eta) — onion-procedure sampler.
function matLKJCholesky(name: string, d: DerivationLKJCholesky, ctx: any): Promise<EmpiricalMeasure> {
  const distIR = d.distIR as any;
  const nIR   = (distIR.kwargs && distIR.kwargs.n)   || (distIR.args && distIR.args[0]);
  const etaIR = (distIR.kwargs && distIR.kwargs.eta) || (distIR.args && distIR.args[1]);
  if (!nIR || !etaIR) {
    return Promise.reject(new Error('LKJCholesky: requires n and eta arguments'));
  }
  const nVal   = orchestrator.resolveIRToValue(nIR,   ctx.bindings, ctx.fixedValues);
  const etaVal = orchestrator.resolveIRToValue(etaIR, ctx.bindings, ctx.fixedValues);
  if (typeof nVal !== 'number' || !Number.isInteger(nVal) || nVal < 1) {
    return Promise.reject(new Error('LKJCholesky: n must be a positive integer'));
  }
  if (typeof etaVal !== 'number' || !(etaVal > 0)) {
    return Promise.reject(new Error('LKJCholesky: eta must be a positive number'));
  }
  const n   = nVal | 0;
  const eta = etaVal;
  const N   = ctx.sampleCount;
  if (n === 1) {
    const data = new Float64Array(N);
    for (let i = 0; i < N; i++) data[i] = 1;
    return Promise.resolve(measureFromValue(
      { shape: [N, 1, 1], data } as any,
      { logWeights: null, logTotalmass: 0, n_eff: N }));
  }
  const betaPromises: Promise<any>[] = [];
  for (let i = 1; i < n; i++) {
    const { alpha: a, beta: b } = draws.onionBetaParams(n, eta, i);
    const betaIR = {
      kind: 'call', op: 'Beta',
      kwargs: { alpha: { kind: 'lit', value: a },
                beta:  { kind: 'lit', value: b } },
    };
    betaPromises.push(ctx.sendWorker({
      type: 'sampleN', ir: betaIR, count: N,
      refArrays: {},
      seed: nameSeed(name + '|beta|' + i, ctx.rootKey),
    }));
  }
  const totalNormals = N * (n * (n - 1) / 2);
  const normalP = ctx.sendWorker({
    type: 'sampleN',
    ir: { kind: 'call', op: 'Normal',
          kwargs: { mu: { kind: 'lit', value: 0 }, sigma: { kind: 'lit', value: 1 } } },
    count: totalNormals,
    refArrays: {},
    seed: nameSeed(name + '|norm', ctx.rootKey),
  });
  return Promise.all([Promise.all(betaPromises), normalP]).then(([betaReplies, normalReply]: any[]) => {
    const data = new Float64Array(N * n * n);
    const perAtom = n * (n - 1) / 2;
    const betas = new Float64Array(n - 1);
    for (let atom = 0; atom < N; atom++) {
      for (let i = 1; i < n; i++) betas[i - 1] = betaReplies[i - 1].samples[atom];
      const normals = normalReply.samples.subarray(atom * perAtom, (atom + 1) * perAtom);
      draws.onionCholeskyAtom(n, betas, normals, data, atom * n * n);
    }
    return measureFromValue(
      { shape: [N, n, n], data } as any,
      { logWeights: null, logTotalmass: 0, n_eff: N });
  });
}

// =====================================================================
// matLKJ — atom-batched n×n correlation matrix (LKJCholesky · ^T)
// =====================================================================
function matLKJ(name: string, d: DerivationLKJ, ctx: any): Promise<EmpiricalMeasure> {
  const choleskyD: DerivationLKJCholesky = { kind: 'lkjcholesky', distIR: d.distIR };
  return matLKJCholesky(name, choleskyD, ctx).then((Lmeasure: any) => {
    const dims = Lmeasure.dims;
    if (!dims || dims.length !== 2 || dims[0] !== dims[1]) {
      return Promise.reject(new Error('LKJ: unexpected LKJCholesky output shape'));
    }
    const n = dims[0];
    const N = Lmeasure.samples.length / (n * n);
    const data = new Float64Array(N * n * n);
    const L = Lmeasure.samples;
    for (let atom = 0; atom < N; atom++) draws.rowGramAtom(L, atom * n * n, n, data, atom * n * n);
    return measureFromValue(
      { shape: [N, n, n], data } as any,
      { logWeights: null, logTotalmass: 0, n_eff: N });
  });
}

// =====================================================================
// matBinnedPoissonProcess — atom-batched K-vector of independent
// Poisson counts
// =====================================================================
async function matBinnedPoissonProcess(name: string, d: DerivationBinnedPoissonProcess, ctx: any): Promise<EmpiricalMeasure> {
  const distIR = orchestrator.expandMeasure(d.distIR, ctx);
  const { fixedEnv, refArrays, parents } = await shared.prepareDensityRefs(distIR, ctx, 'BinnedPoissonProcess');
  const refs = Object.keys(refArrays);
  const env = { ...fixedEnv };
  const resolveRates = require('./binned-poisson.ts').resolveBinnedRates;
  const setAtom = (i: number) => {
    for (const ref of refs) {
      const v = refArrays[ref];
      if (!valueLib.isValue(v)) { env[ref] = v[i]; continue; }
      const size = v.data.length / v.shape[0];
      env[ref] = v.shape.length === 1 ? v.data[i]
        : { shape: v.shape.slice(1), data: v.data.subarray(i * size, (i + 1) * size) };
    }
  };
  setAtom(0);
  const initial = resolveRates(distIR, env);
  const K = initial.data.length, N = ctx.sampleCount;
  const rates = Array.from({ length: K }, (_, k) => new Float64Array(N).fill(initial.data[k]));
  if (refs.length > 0) for (let i = 1; i < N; i++) {
    setAtom(i);
    const current = resolveRates(distIR, env);
    if (current.shape.length !== initial.shape.length || current.shape.some((n: number, j: number) => n !== initial.shape[j])) {
      throw new Error('BinnedPoissonProcess: bin shape must be fixed across atoms');
    }
    for (let k = 0; k < K; k++) rates[k][i] = current.data[k];
  }
  const replies = await Promise.all(rates.map((column, k) => {
    if (column.every(rate => rate === 0)) return { samples: new Float64Array(N) };
    return ctx.sendWorker({
      type: 'sampleN', ir: { kind: 'call', op: 'Poisson',
        kwargs: { rate: { kind: 'ref', ns: 'self', name: '__binRate' } } },
      count: N, refArrays: { __binRate: column },
      seed: nameSeed(name + '|bin|' + k, ctx.rootKey),
    });
  }));
  const data = new Float64Array(N * K);
  for (let k = 0; k < K; k++) {
    if (replies[k].type === 'error') throw new Error(replies[k].message);
    for (let i = 0; i < N; i++) data[i * K + k] = replies[k].samples[i];
  }
  const empirical = require('./empirical.ts');
  const logWeights = empirical.propagateLogWeights(parents);
  return measureFromValue({ shape: [N, ...initial.shape], data }, {
    logWeights, logTotalmass: logWeights ? empirical.logSumExp(logWeights) : 0,
    n_eff: parents.reduce((n: number, p: any) => Math.min(n, p.n_eff ?? N), N),
  });
}

module.exports = {
  matMvNormal,
  matDirichlet,
  matMultinomial,
  matWishart,
  matInverseWishart,
  matLKJCholesky,
  matLKJ,
  matBinnedPoissonProcess,
};
