'use strict';

// Measure-transformation materialiser handlers: matPushfwd (variable
// transformation) and matTruncate (support restriction). Both produce
// a transformed scalar measure from a parent measure.
//
// matPushfwd: per spec §06, samples are { f(x) : x ~ M }. Runs one
// batched evaluateN over f's body with refArrays binding f's param
// name to M's samples. For density, density.walkPushfwd consults the
// `bijection(f, f_inv, logvolume)` annotation on f.
//
// matTruncate: per spec §06, restricts the parent's support to a set
// S. Three paths chosen at materialise time — CDF-inverse,
// rejection-redraw, filter-only fallback. See the inline doc.

import type {
  DerivationPushfwd,
  DerivationTruncate,
} from './engine-types';

const empirical    = require('./empirical.ts');
const orchestrator = require('./orchestrator.ts');
const shared       = require('./materialiser-shared.ts');

const {
  nameSeed,
  collectRefArrays,
  scalarMeasureN,
  measureFromReply,
  measureFromValue,
  setBoundsForMat,
  resolveFnBody,
  inlineBoundaryDerivations,
  measureN,
} = shared;
// Bijection-registry handle (Phase 5.1 Session 5d): when the bijection
// binding carries `registryName` + `paramIRs`, matPushfwd short-
// circuits the AST evaluateN path and calls the registry's atom-
// batched forward directly — same hot path matMvNormal consumes.
const bijRegistry = require('./bijection-registry.ts');
const sampler = require('./sampler.ts');
const derivations = require('./derivations.ts');

function relabelMeasure(M: any, names: string[]) {
  let components = M.fields ? Object.values(M.fields) : M.elems;
  if (!components) {
    const valueLib = require('./value.ts');
    const v = valueLib._logicalDense(shared.measureToRefValue(M, 'base', 'relabel'));
    if (v.shape.length === 1) components = [M];
    else {
      const [N, count] = v.shape;
      const tail = v.shape.slice(2);
      const stride = tail.reduce((a: number, b: number) => a * b, 1);
      components = Array.from({ length: count }, (_, j) => {
        const out: any = { shape: [N, ...tail], data: new v.data.constructor(N * stride) };
        if (v.im) out.im = new v.im.constructor(N * stride);
        if (v.dtype) out.dtype = v.dtype;
        for (let i = 0; i < N; i++) {
          const start = (i * count + j) * stride;
          out.data.set(v.data.subarray(start, start + stride), i * stride);
          if (v.im) out.im.set(v.im.subarray(start, start + stride), i * stride);
        }
        return measureFromValue(out, {});
      });
    }
  }
  if (components.length !== names.length) {
    throw new Error('relabel: give one name per array element or record field '
      + '(spec §04 "Interface adaptation")');
  }
  // Rename one already-sampled atom. Splitting the law into independent draws
  // would discard correlations, and repeating its weights would change its mass.
  const fields = Object.fromEntries(names.map((name, i) => [name, components[i]]));
  return Object.assign(empirical.recordMeasure(fields, M.logWeights), {
    logTotalmass: shared.massOf(M), n_eff: M.n_eff,
  });
}

function matPushfwd(name: string, d: DerivationPushfwd, ctx: any) {
  // pushfwd(f, M): the pushforward of M through function f. Per spec
  // §06, samples are { f(x) : x ~ M }.
  //
  // Two paths:
  //   (1) **Registry fast path (Phase 5.1 Session 5d).** When f is a
  //       bijection binding carrying `registryName` + `paramIRs` AND
  //       the base measure is vector-atom (M.value with outerRank===1,
  //       i.e. an iid(scalar, D) shape), short-circuit through the
  //       bijection-registry's atomBatchedForward. Same hot code path
  //       matMvNormal consumes for the scalar-broadcast case — now
  //       generalised across multivariate dists once their lowering
  //       (Session 5e+) lands.
  //   (2) **Scalar AST path (pre-§22 baseline).** Run one batched
  //       evaluateN over f's body with refArrays binding f's param
  //       name to M's samples. Mass / logWeights / n_eff propagate
  //       through unchanged.
  //
  // For density evaluation, density.walkPushfwd's registry fast path
  // (Session 5d commit 3) mirrors path (1); the legacy AST f_inv path
  // mirrors path (2).
  const fBinding = ctx.bindings && ctx.bindings.get(d.fnRef);
  if (!fBinding) {
    return Promise.reject(new Error(`pushfwd: function binding '${d.fnRef}' not found`));
  }
  const fnInfo = resolveFnBody(fBinding, ctx.bindings);
  if (!fnInfo) {
    return Promise.reject(new Error(`pushfwd: function binding '${d.fnRef}' has no callable body`
      + ` (type=${fBinding.type})`));
  }
  // Resolve the bijection-binding's metadata once (registryName /
  // paramIRs). resolveBijectionMeta also validates fInv / logVolume
  // remain present per the additive invariant; failure returns null,
  // and we fall through to the scalar path which still works for
  // pre-§22 bindings (no registryName).
  // An inline bijection hands its resolved metadata on the derivation; a stub
  // forward shows there as a registry entry with no fForward.
  const bijMeta = d.bijection || ((fBinding.bijection)
    ? derivations.resolveBijectionMeta(fBinding.bijection, ctx.bindings)
    : null);
  const stubForward = d.bijection
    ? !!(d.bijection.registryName && !d.bijection.fForward)
    : !!(fBinding.bijection && fBinding.bijection.stubForward);
  return ctx.getMeasure(d.from).then((M: any) => {
    const parameterMeasures: any[] = [];
    // Registry path for any vector-atom base, M.value of shape [N, D].
    // A Dirichlet or Multinomial base has no iid outerRank marker. The
    // lifted MvNormal and affine bijections have a placeholder fn(_)
    // forward, so the AST path below must never apply it.
    const vectorBase = !!M.value && Array.isArray(M.value.shape) && M.value.shape.length === 2;
    if (stubForward && !vectorBase) {
      return Promise.reject(new Error(
        `pushfwd: bijection binding '${d.fnRef}' (registry '${bijMeta && bijMeta.registryName}') `
        + `needs a vector-valued base, but '${d.from}' has no [N, D] atoms`));
    }
    if (bijMeta && bijMeta.registryName && vectorBase) {
      if (!bijMeta.paramIRs) {
        return Promise.reject(new Error(
          `pushfwd: bijection binding '${d.fnRef}' has registryName=`
          + `'${bijMeta.registryName}' set without paramIRs `
          + `(additive-invariant violation — producer bug)`));
      }
      const entry = bijRegistry.getBijection(bijMeta.registryName);
      if (!entry) {
        return Promise.reject(new Error(
          `pushfwd: bijection binding '${d.fnRef}' has registryName=`
          + `'${bijMeta.registryName}' which is not found in `
          + `bijection-registry`));
      }
      if (!entry.atomBatchedForward) {
        return Promise.reject(new Error(
          `pushfwd: bijection binding '${d.fnRef}' uses registry entry `
          + `'${bijMeta.registryName}' which has no atomBatchedForward `
          + `(sample-side not yet implemented)`));
      }
      const N = M.value.shape[0];
      const valueLib = require('./value.ts');
      const valueOps = require('./value-ops.ts');
      // Resolve each paramIR to a Value at materialise-time scope.
      //   - Atom-INDEPENDENT / fixed-phase params (literal IRs, refs to
      //     fixed bindings, `lower_cholesky(<fixed cov>)`, …) resolve via
      //     resolveIRToValue — the fast, synchronous path.
      //   - Atom-DEPENDENT params (5f-2): a paramIR that is a direct ref
      //     to a per-atom (stochastic / parametric) binding can't
      //     resolve that way — resolveIRToValue is fixed-phase only and
      //     THROWS on a `draw`. We instead materialise that binding's
      //     measure and use its per-atom `[N, …]` samples as an
      //     atom-batched param (the registry's affine entry consumes
      //     b=[N,D] / L=[N,D,D] per Session 5f-2). The reparameterisation
      //     X_n = b_n + L·z_n draws (b_n, z_n) independently at atom n —
      //     a valid sample from the hierarchical marginal of X.
      const paramKeys = Object.keys(bijMeta.paramIRs);
      const paramFetches = paramKeys.map((k: string) => {
        const pir = bijMeta.paramIRs[k];
        // Decide the resolution path by INSPECTING the paramIR's
        // self-refs against fixed-phase — NOT by catching resolve
        // errors. A paramIR all of whose self-refs are fixed-phase (or
        // which has none — inline literals) is resolvable synchronously
        // via resolveIRToValue, and any error it raises (non-PD
        // Cholesky, singular matrix, …) is a GENUINE fixed-phase failure
        // that must propagate, not be misread as "atom-dependent". A
        // paramIR with a non-fixed self-ref is atom-dependent.
        const refs = orchestrator.collectSelfRefs(pir);
        let allFixed = true;
        for (const r of refs) {
          if (ctx.bindings?.get(r)?.phase === 'fixed' || ctx.fixedValues?.has(r)) continue;
          allFixed = false;
          break;
        }
        if (allFixed) {
          const v = orchestrator.resolveIRToValue(pir, ctx.bindings, ctx.fixedValues);
          if (v == null) {
            return Promise.reject(new Error(
              `pushfwd: bijection binding '${d.fnRef}' cannot resolve `
              + `fixed-phase paramIRs.${k} for registryName='${bijMeta.registryName}'`));
          }
          // Wrap arrays/matrices into Value form. Nested arrays go
          // through valueOps._nestedToValue; rank-1 arrays use asValue.
          const wrapped = (Array.isArray(v) && v.length > 0 && Array.isArray(v[0]))
            ? valueOps._nestedToValue(v)
            : valueLib.asValue(v);
          return Promise.resolve({ k, value: wrapped });
        }
        // Atom-dependent param (5f-2): a direct ref or an expression over
        // per-atom refs, such as `lower_cholesky(diagmat([1.0, s]))`. Evaluate
        // it over the atom batch, as density evaluates the same paramIR per
        // point, giving b = [N, D] / L = [N, D, D] for the affine entry.
        const label = `pushfwd param '${k}' for '${d.fnRef}'`;
        return shared.prepareDensityRefs(pir, ctx, label).then((prep: any) => {
          for (const pm of prep.parents) parameterMeasures.push(pm);
          const v = sampler.evaluateExprN(pir, prep.refArrays, N, prep.fixedEnv, undefined);
          if (!v || !Array.isArray(v.shape) || v.shape[0] !== N) {
            throw new Error(`${label}: expected an atom-batched [${N}, …] value`);
          }
          return { k, value: v };
        });
      });
      return Promise.all(paramFetches).then((entries: any[]) => {
        const params: any = {};
        for (const e of entries) params[e.k] = e.value;
        // Hand off to the registry. atomBatchedForward returns a Value
        // of the bijection's output shape (per its shapeContract). For
        // 'affine' the contract is [D]→[D], so result is shape [N, D]
        // atom-major mirroring the base.
        const z = M.value;
        let result;
        try {
          result = entry.atomBatchedForward(z, params, N);
        } catch (err) {
          return Promise.reject(new Error(
            `pushfwd: bijection binding '${d.fnRef}' registry call to '`
            + `${bijMeta.registryName}'.atomBatchedForward failed: `
            + (err as any).message));
        }
        // The result is a batch of D-vectors, as the base is; measureFromValue
        // gives it the atom level.
        // Mass / weights propagate through unchanged — pushfwd preserves
        // total mass regardless of the bijection.
        return shared.withParameterWeights(measureFromValue(result, {
          logWeights:   M.logWeights || null,
          logTotalmass: shared.massOf(M),
          n_eff:        (typeof M.n_eff === 'number') ? M.n_eff : N,
        }), parameterMeasures);
      });
    }
    // Spec §06 case-2, sampling side: a pure field projection of a
    // RECORD-valued base. `classifyPushfwd` rewrites a projection of an
    // explicit named product to the projected product, so those shapes never
    // reach matPushfwd. It cannot rewrite a base whose product structure is
    // not readable in the IR — a `joint` behind a `normalize`, a joint over
    // shared stochastic ancestors — and such a base lands here, where the
    // generic path evaluates f per atom and fails: `get` of a record returns
    // a record, and the batched evaluator is scalar-per-atom.
    //
    // Projecting an already-materialised record measure needs no evaluator.
    // The base is N weighted atoms of a record, and the pushforward under a
    // coordinate projection is those same atoms with the un-selected fields
    // dropped and every weight unchanged.
    //
    // The projected measure carries the BASE's total mass, not the selected
    // fields': §06 `pushfwd` is `(f_*M)(Y) = M(f^{-1}(Y))`, and the whole
    // space pulls back to the whole space, so a dropped component's mass
    // stays in the marginal. The base's top-level `logWeights` is the join
    // over every field's weighting events, so carrying it is what keeps that
    // mass on the atoms — a dropped field's importance weight belongs in the
    // marginal, and taking the selected field's own weights instead would
    // silently divide it out.
    const projSel = derivations.fieldProjectionSelector(fBinding.ir);
    // Descend the nested-path prefix (`fn(_.a.x)`) before selecting.
    let projBase = projSel ? M : null;
    if (projSel) {
      for (const nm of projSel.prefix) {
        projBase = (projBase && projBase.fields) ? projBase.fields[nm] : null;
      }
    }
    if (projSel && projBase && projBase.fields
        && projSel.names.every((nm: string) => !!projBase.fields[nm])) {
      const carried = {
        logWeights:   M.logWeights || null,
        logTotalmass: shared.massOf(M),
        n_eff:        (typeof M.n_eff === 'number') ? M.n_eff : measureN(M),
      };
      // §07 `get`: a single NAME selector is element access, so the variate
      // is the field's own value; an ARRAY selector is subset selection and
      // stays record-shaped, one field included.
      if (projSel.bare) {
        return shared.materialiseFixedAtoms(Object.assign({}, projBase.fields[projSel.names[0]], carried));
      }
      const projFields: any = {};
      for (const nm of projSel.names) projFields[nm] = projBase.fields[nm];
      return Object.assign(
        empirical.recordMeasure(projFields, carried.logWeights), carried,
      );
    }
    // AST path (pre-§22 baseline).
    //
    // H5 (transitive boundary substitution): f's body may reach its
    // parameter THROUGH derived value bindings (`b = 2 * x;
    // f = functionof(exp(b), x = x)`). Inline those down to the param
    // set FIRST — otherwise collectRefArrays resolves `b` via
    // getMeasure to the like-named MODULE-graph value (computed from
    // the module's decoupled `x` draw), silently transforming the
    // wrong atoms (the audit-§3 boundary-conflation, on pushfwd's
    // sample side).
    // The worker has no function bindings, so user calls in the body are
    // bound in place as `let`s, as a weight body's are.
    const paramSet = new Set<string>(fnInfo.params);
    const body = derivations.inlineUserCalls(
      inlineBoundaryDerivations(fnInfo.body, paramSet, ctx, { letForm: true }), ctx.bindings);
    // Bind the param(s) to the base variate per spec §04 application:
    //   - single param, scalar base   → the sample column;
    //   - single param, record base   → per-atom records (the same
    //     whole-record contract feedInputs uses; get_field consumes);
    //   - multi param, record base    → auto-splat by field name;
    //   - multi param, scalar base    → loud error (no splat source).
    const N = measureN(M);
    const paramBind: Record<string, any> = {};
    // A VECTOR-atom base (iid(scalar, D), an MvNormal, a pushfwd of either)
    // must ride as its shape-tagged `[N, D]` Value. Its flat `.samples`
    // buffer has lost the atom axis, so a shape-sensitive body op sees one
    // rank-1 `[N*D]` operand where spec §06 wants f applied to each atom —
    // `L * x` then fails as a `[D,D] × [N*D]` product instead of N
    // matrix-vector products, and an elementwise op silently reads the
    // buffer as N scalars and returns NaN past the first N entries.
    const baseVal = M.value;
    const vectorAtom = !!baseVal && Array.isArray(baseVal.shape)
      && baseVal.shape.length >= 2 && baseVal.shape[0] === N;
    if (require('./types.ts').acceptsPositional(fnInfo, 1)) {
      const p0 = fnInfo.params[0];
      paramBind[p0] = shared.measureToRefValue(M, p0, 'pushfwd');
    } else {
      if (!M.fields) {
        return Promise.reject(new Error(`pushfwd: function '${d.fnRef}' takes `
          + fnInfo.params.length + ` inputs but base measure '${d.from}' is `
          + `not record-shaped (auto-splat needs named fields, spec §04)`));
      }
      for (const [i, p] of fnInfo.params.entries()) {
        const fm = M.fields[fnInfo.paramKwargs?.[i] || p];
        if (!fm) {
          return Promise.reject(new Error(`pushfwd: function input '${p}' has `
            + `no matching field in the record variate of '${d.from}' `
            + `(fields: ${Object.keys(M.fields).join(', ')})`));
        }
        paramBind[p] = shared.measureToRefValue(fm, p, 'pushfwd');
      }
    }
    // The body may also reference values BEYOND f's parameters — e.g.
    // `pushfwd(fn(_ + mu), base)` where `mu` is a per-atom draw or a
    // fixed binding. Collect those external self-refs (fixed refs are
    // auto-pushed to the worker session env by collectRefArrays). The
    // params ride the `_extraRefArrays` overlay so the collector never
    // resolves them via getMeasure — a body param ref names the BOUND
    // input (spec §04 boundary substitution), not the like-named module
    // binding; resolving it would re-materialise the module draw (the
    // audit-§3 conflation) or throw for a free `elementof` boundary.
    // Under an iid composite fallback ctx the external refs are the
    // tiled per-atom values (the repeat axis), so f's body sees atom
    // i's shared `mu` across the k inner draws.
    const fedCtx = Object.assign({}, ctx, {
      _extraRefArrays: Object.assign({}, ctx._extraRefArrays, paramBind),
      // Phase-4 safety net: a param ref reaching getMeasure uncovered is
      // a feed gap — throw rather than conflate (audit §3).
      _boundaryNames: new Set([
        ...(ctx._boundaryNames || []), ...fnInfo.params,
      ]),
    });
    // A record-valued body, under its leading `let`s, replies one result per
    // field from a single evaluation: the lets are evaluated once and every
    // field reads them.
    let root = body;
    while (root && root.kind === 'call' && root.op === 'let') root = root.body;
    if (root && root.kind === 'call' && root.op === 'record' && root.fields) {
      return collectRefArrays(body, fedCtx, parameterMeasures).then((refs: any) => ctx.sendWorker({
        type: 'evaluateN', ir: body, count: N, refArrays: Object.assign({}, refs, paramBind),
      })).then((reply: any) => {
        const fields: any = {};
        for (const name of Object.keys(reply.fields)) {
          fields[name] = measureFromReply(reply.fields[name], N, {
            logWeights: M.logWeights, logTotalmass: M.logTotalmass, n_eff: M.n_eff,
          });
        }
        return shared.withParameterWeights(Object.assign(
          empirical.recordMeasure(fields, M.logWeights),
          { logTotalmass: shared.massOf(M), n_eff: M.n_eff },
        ), parameterMeasures);
      });
    }
    return collectRefArrays(body, fedCtx, parameterMeasures).then((bodyRefs: any) => ctx.sendWorker({
      type: 'evaluateN',
      ir: body,
      count: N,
      refArrays: Object.assign({}, bodyRefs, paramBind),
    })).catch((err: any) => {
      // Over a vector-atom base the batched evaluator covers elementwise
      // scalar primitives (broadcastN maps them over each atom's cell) and
      // the shape-aware ops value-ops has kernels for — matrix-vector
      // products, scalar scaling, atom-broadcast add / sub. An operand
      // combination outside those, `x * x` over two vector atoms say,
      // fails with a shape complaint from deep inside. Name the situation
      // instead of letting the inner message stand alone.
      if (!vectorAtom) return Promise.reject(err);
      return Promise.reject(new Error(`pushfwd: function '${d.fnRef}' over the `
        + `vector-valued variate of '${d.from}' (${N} atoms of `
        + `${baseVal.shape.slice(1).join('×')}) is not supported by this `
        + `engine's batched evaluator: ${err.message}. Elementwise scalar `
        + `primitives and scalar / matrix-vector affine maps over a vector `
        + `variate do work; a product of two vector atoms does not.`));
    }).then((reply: any) => {
      return shared.withParameterWeights(measureFromReply(reply, N, {
        logWeights: M.logWeights,
        logTotalmass: M.logTotalmass,
        n_eff: M.n_eff,
      }), parameterMeasures);
    });
  });
}

/**
 * truncate(M, S) — restrict M's support to S per spec §06.
 *
 * Three paths, chosen at materialise time:
 *
 *   (A) CDF-inverse — when the parent expands to a self-contained
 *       call IR for a known stdlib distribution with static params
 *       (no value-refs in kwargs) and the set descriptor maps to
 *       numeric [lo, hi] bounds. Worker computes Q(F(lo)+u·ΔF) per
 *       atom. Exact; no NaNs; uniform weights. logTotalmass shifts
 *       by log(ΔF).
 *
 *   (B) Rejection-redraw — when the parent expands to a sampleable
 *       IR but isn't (or isn't suitable as) a built-in CDF target.
 *       Worker draws from the expanded IR up to ctx.rejectionBudget
 *       times per atom; budget-exhausted atoms become NaN. n_eff
 *       drops to the count of valid atoms.
 *
 *   (C) Filter-only fallback — when expandMeasure returns null (the
 *       parent's derivation chain hits a kind we can't lift to a
 *       self-contained IR, e.g. a chain through `normalize` or
 *       `superpose`). We keep the parent's atoms that lie in S and
 *       NaN the rest.
 *
 * Per-atom rejection budget reads from ctx.rejectionBudget (defaults
 * to 1000). Configurable per host.
 */
// §06 truncate(M, S): ν(A) = M(A ∩ S), not normalized. For a vector variate
// (a joint or array parent, or a vector set such as ordered(n), cartpow(S, n)),
// keep the parent's atoms and give an atom outside S zero mass; the slice
// masses carry M(S) into logTotalmass. Null when the truncation is scalar.
function truncateToVectorSupport(d: DerivationTruncate, parent: any, ctx: any, normalized: boolean): any {
  const refSupport = require('./reference-support.ts');
  const { resolveConstant } = require('./ir-shared.ts');
  const number = (ir: any) => {
    const v = resolveConstant(ir, ctx.bindings, new Set(), ctx.fixedValues);
    return typeof v === 'number' ? v : null;
  };
  const reference = (ir: any) => (ir?.kind === 'ref' && ir.ns === 'self' ? ctx.bindings.get(ir.name)?.ir : null);
  const support = d.supportIR ? refSupport.resolveSupport(d.supportIR, number, reference) : null;
  const vectorSupport = !!support && ['vectorset', 'power', 'product'].includes(support.kind);
  const vectorParent = (Array.isArray(parent.elems) && parent.elems.length > 0)
    || (parent.value && Array.isArray(parent.value.shape) && parent.value.shape.length >= 2);
  if (!vectorSupport && !vectorParent) return null;
  if (!support) {
    return Promise.reject(require('./limitations.ts').engineLimitation(
      'a truncation of a vector-valued measure to this set', 'materialise'));
  }
  const matrix = shared.measureToParamValue(parent, d.from, 'truncate');
  const D = matrix.shape.length >= 2 ? matrix.shape[matrix.shape.length - 1] : 1;
  const N = matrix.shape[0];
  const width = vectorSupport ? refSupport.width(support) : 1;
  if (D !== width) {
    return Promise.reject(new Error('truncate(M, S): the set has ' + width + ' coordinate'
      + (width === 1 ? '' : 's') + ' but the variates of \'' + d.from + '\' have ' + D
      + ' (spec §06: ν(A) = M(A ∩ S))'));
  }
  const logMasses = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const row = Array.from(matrix.data.subarray(i * D, (i + 1) * D));
    logMasses[i] = refSupport.contains(support, vectorSupport ? row : row[0]) ? 0 : -Infinity;
  }
  const out = shared.withSliceMasses(parent, logMasses);
  return Promise.resolve(normalized ? Object.assign({}, out, { logTotalmass: 0 }) : out);
}

function matTruncate(d: DerivationTruncate, ctx: any, normalized = false) {
  if ((d.setIR as any)?.op === 'cartprod' && (d.setIR as any).fields?.length) {
    // Density reads a record set through the Lebesgue support check; drawing
    // from the restriction, or estimating its mass, has no route yet.
    return Promise.reject(require('./limitations.ts').engineLimitation(
      'a truncation to a record set', 'materialise'));
  }
  return ctx.getMeasure(d.from).then((parent: any) => {
    const vector = truncateToVectorSupport(d, parent, ctx, normalized);
    if (vector) return vector;
    const N = ctx.sampleCount;
    const parentLTM = shared.massOf(parent);
    const bounds = setBoundsForMat(d.setDescr);
    if (!normalized && bounds && bounds.lo > bounds.hi) {
      // A reversed interval is empty. Preserve that measure inside sums.
      return shared.withSliceMasses(parent, new Float64Array(N).fill(-Infinity));
    }
    const expanded = shared.inlineCallableRefs(orchestrator.expandMeasure(d.from,
      { derivations: ctx.derivations, bindings: ctx.bindings }), ctx.bindings);
    const kept = require('./normalize-mass.ts').retainedPoint(expanded, d.supportIR, ctx);
    if (kept != null) {
      if (!kept && normalized) throw new Error('normalize(truncate): zero mass');
      return kept ? parent : shared.withSliceMasses(parent, new Float64Array(N).fill(-Infinity));
    }
    if (!bounds && !d.setIR) {
      return Promise.reject(new Error(
        'truncate: unsupported set kind \'' + (d.setDescr && d.setDescr.kind) + '\''));
    }

    const parentUniform = !parent.logWeights;
    const hasCdf = expanded && expanded.kind === 'call'
      && require('./forward-cdf.ts').hasCdf(expanded.op);
    if (expanded && expanded.kind === 'call' && (parentUniform || hasCdf)) {
      const measureIR = d.setIR
        ? { kind: 'call', op: 'truncate', args: [expanded, d.setIR] } : expanded;
      const valueRefs = orchestrator.collectSelfRefs(measureIR);
      const hasRefs = valueRefs.size > 0 || (Array.isArray(valueRefs) && valueRefs.length > 0);
      const cdfEligible = !d.setIR && !hasRefs && orchestrator.SAMPLEABLE_DISTRIBUTIONS
        && orchestrator.SAMPLEABLE_DISTRIBUTIONS.has(expanded.op);
      const seed = nameSeed(d.from + '|truncate', ctx.rootKey);

      if (cdfEligible && !hasCdf) {
        return ctx.sendWorker({
          type: 'truncateSampleN',
          ir: expanded,
          setDescr: d.setDescr,
          count: N,
          mode: 'cdf',
          seed: seed,
        }).then((reply: any) => scalarMeasureN(reply.samples, {
          logWeights: null,
          logTotalmass: shared.addMass(parentLTM, reply.logShift),
          n_eff: reply.n_eff,
        }));
      }

      // Rejection-redraw. Need refArrays for parametric params.
      const parameterParents: any[] = [];
      return collectRefArrays(measureIR, ctx, parameterParents)
        .then((refArrays: any) => ctx.sendWorker({
          type: 'truncateSampleN',
          ir: expanded,
          setDescr: d.setDescr,
          setIR: d.setIR,
          count: N,
          mode: 'rejection',
          budget: ctx.rejectionBudget != null ? ctx.rejectionBudget : 1000,
          refArrays: refArrays,
          seed: seed,
          normalized,
        }))
        .then((reply: any) => {
          const samples = reply.samples;
          if (hasCdf || reply.logMasses) {
            const measure = shared.withParameterWeights(scalarMeasureN(samples, {
              logWeights: parent.logWeights,
              logTotalmass: normalized ? 0 : shared.addMass(parentLTM, reply.logShift || 0),
              n_eff: reply.n_eff,
            }), parameterParents);
            return shared.withSliceMasses(measure, reply.logMasses);
          }
          let anyNaN = false;
          for (let i = 0; i < samples.length; i++) {
            if (Number.isNaN(samples[i])) { anyNaN = true; break; }
          }
          let logWeights: Float64Array | null = null;
          if (anyNaN) {
            logWeights = new Float64Array(samples.length);
            for (let i = 0; i < samples.length; i++) {
              logWeights[i] = Number.isNaN(samples[i]) ? -Infinity : 0;
            }
          }
          return scalarMeasureN(samples, {
            logWeights: logWeights,
            logTotalmass: shared.addMass(parentLTM, reply.logShift),
            n_eff: reply.n_eff,
          });
        });
    }

    // Filter-only fallback.
    if (!bounds) throw new Error('truncate: live interval bounds require a sampleable scalar base');
    const { inSetBounds } = require('./ir-shared.ts');
    const parentSamples = parent.samples;
    const out = new Float64Array(parentSamples.length);
    const logMasses = new Float64Array(parentSamples.length);
    for (let i = 0; i < parentSamples.length; i++) {
      const x = parentSamples[i];
      if (inSetBounds(x, bounds)) out[i] = x;
      else { out[i] = NaN; logMasses[i] = -Infinity; }
    }
    return shared.withSliceMasses(scalarMeasureN(out, {
      logWeights: parent.logWeights,
      logTotalmass: parentLTM,
      n_eff: parent.n_eff,
    }), logMasses);
  });
}

module.exports = {
  relabelMeasure,
  matPushfwd,
  matTruncate,
};
