// @flatppl/viewer — profile-plot renderer family —
//
// renderProfilePlotForCurrent is the entry; buildProfileControls
// + buildProfileBottomRow build the axis-selector and lo/hi inputs;
// renderProfileLine renders the value-line for the swept axis;
// commitSliceX commits user edits to the x-axis bounds back into
// ctx.profileRangeCache.

import { fitButton } from './render-fit.js';
import type { Ctx, ProfilePlan } from './types';
import { tryGetMeasure } from './engine-facade.js';
import { activeDomainRangesFor, activeFixedNamesFor, activeInputDomain, activeInputValues, activePresetFor, computeAutoValues, ensureDomainOverrideFor, ensureOverrideFor, resolveSweepRange, setDomainOverrideFor, setOverrideFor } from './overrides.js';
import { colorForBinding } from './palette.js';
import { buildDomainControl, buildPresetControl } from './render-controls.js';
import { makeGlyphButton, setGlyphButtonEnabled, showPlotMessage } from './render-frame.js';
import { arrayInputLength, defaultRangeForLeafType, defaultValueForLeafType, displayBindingName, esc, formatScalar } from './util.js';
import { sendWorker } from './worker.js';
import { populateModeCache, runFindMaximum } from './optimize-plot.js';
import { runAutoDomain } from './autodomain.js';
import { nameSeed } from './orchestration.js';
import { renderPlotFrame } from './render-frame.js';
import { plotZoomOptions } from './util.js';
import { renderField2D } from './render-field.js';

// Surface-mode grid: GRID_COLS points per sweep, GRID_ROWS sweeps. 4096
// evaluations in GRID_ROWS worker calls, which the closed-form profile path
// carries interactively.
const GRID_COLS = 64;
const GRID_ROWS = 64;

export function renderProfilePlotForCurrent(ctx: Ctx) {
  const planAny = ctx.currentPlotPlan;
  if (!planAny || (planAny.mode !== 'profile' && planAny.mode !== 'profile-grid')) return;
  const plan: ProfilePlan = planAny;
  const sig = plan.signature;
  const axes = plan.axes;
  let sweepAxis: any = null;
  for (let i = 0; i < axes.length; i++) {
    if (axes[i].key === plan.sweepKey) { sweepAxis = axes[i]; break; }
  }
  if (!sweepAxis) {
    showPlotMessage(ctx, 'Profile plot: no axis selected for <strong>'
      + esc(plan.name) + '</strong>.', { hint: true });
    return;
  }
  // Surface mode sweeps sweepAxis once per value of gridAxis: GRID_ROWS
  // profileN calls, the grid axis pinned through the same fixedEnv the 1-D
  // path uses for every non-swept input. A per-slot grid axis is excluded —
  // pinning a single array slot needs the sweep-placeholder machinery, which
  // profileN already spends on the swept axis.
  let gridAxis: any = null;
  if (plan.mode === 'profile-grid') {
    if (plan.gridKey) {
      for (let i = 0; i < axes.length; i++) {
        if (axes[i].key === plan.gridKey) { gridAxis = axes[i]; break; }
      }
    }
    if (!gridAxis || gridAxis.key === sweepAxis.key || gridAxis.path) {
      gridAxis = defaultGridAxis(plan, sweepAxis);
      plan.gridKey = gridAxis ? gridAxis.key : null;
    }
    if (!gridAxis) {
      plan.mode = 'profile';
      showPlotMessage(ctx, 'Surface: <strong>' + esc(plan.name)
        + '</strong> has no second scalar axis to grid over.', { hint: true });
      return;
    }
  }
  const surface = plan.mode === 'profile-grid' && !!gridAxis;
  // Mode dispatch. Kernels are routed to renderKernelSampleForCurrent
  // by buildPlotPlan; profile mode here only sees function /
  // likelihood bindings.
  const mode = sig.kind === 'function' ? 'function' : 'logdensity';
  // Build paramName ↔ kwargName index for env construction.
  const inputByKwarg: Record<string, any> = {};
  for (let k = 0; k < sig.inputs.length; k++) {
    inputByKwarg[sig.inputs[k].kwargName] = sig.inputs[k];
  }
  // Array-typed inputs are supported in TWO roles:
  //   - non-swept: fixedEnv[paramName] = J-element array (atom-0 from
  //     source, or preset value); substituteBoundaryValues bakes it as
  //     vector(lit…).
  //   - swept (per-slot): the swept axis lives on `path = [{idx:[i]}]`.
  //     We inject a synthetic `(ref %local __sweep__)` into slot i;
  //     substituteBoundaryValues then emits `vector(lit,…,ref,…,lit)`.
  //     profileN sweeps over `__sweep__` while the other slots stay fixed.
  // A separate fold-out toolbar UI for nested arrays is a follow-up;
  // for now per-slot axes render flat in the axis dropdown
  // (truncated at 50 entries — see buildProfileControls).
  const SWEEP_VAR = '__sweep__';
  const isPerSlotSweep = !!(sweepAxis.path && sweepAxis.path.length > 0);
  const sweepInput = inputByKwarg[sweepAxis.kwargName];
  if (!sweepInput) {
    showPlotMessage(ctx, 'Profile plot: cannot resolve sweep parameter.', { hint: true });
    return;
  }
  const sweepParamName = sweepInput.paramName;
  // Build fixedEnv with three-tier precedence:
  //   1. Active preset's value for the kwarg (highest) — base
  //      preset values overridden by (modified) overrides.
  //   2. Source binding's samples[0] for binding-source axes
  //      (resolved later, after materialisation).
  //   3. Type-aware default for the leaf type (lowest).
  // The activePreset lookup short-circuits the materialise path
  // for any axis whose kwarg the preset (incl. modified
  // overrides) covers — so when the user picks a preset, we
  // don't even fetch the source binding.
  const active = activePresetFor(ctx, plan);
  const fixedEnv: Record<string, any> = {};
  const nonSweptBindingSources: Array<{ paramName: string; sourceName: string; arrayLen: number | null }> = [];
  // Group axes by kwargName so an array input (one axis per slot)
  // produces one source lookup and one fixedEnv entry.
  const seenKwargs = new Set<string>();
  for (let a2 = 0; a2 < axes.length; a2++) {
    const ax = axes[a2];
    if (seenKwargs.has(ax.kwargName)) continue;
    // Skip ONLY the kwarg whose swept axis is at the top level
    // (scalar input). For an array kwarg with a per-slot swept axis,
    // we still need to populate fixedEnv with the rest of the slots —
    // handled separately below after this loop.
    if (ax.kwargName === sweepAxis.kwargName && !isPerSlotSweep) {
      seenKwargs.add(ax.kwargName);
      continue;
    }
    seenKwargs.add(ax.kwargName);
    const inp = inputByKwarg[ax.kwargName];
    if (!inp) continue;
    const arrayLen = arrayInputLength(inp.type);
    if (active.values && Object.prototype.hasOwnProperty.call(active.values, ax.kwargName)) {
      fixedEnv[inp.paramName] = active.values[ax.kwargName];
      continue;
    }
    if (arrayLen != null) {
      const def = defaultValueForLeafType(ax.leafType);
      fixedEnv[inp.paramName] = new Array(arrayLen).fill(def);
    } else {
      fixedEnv[inp.paramName] = defaultValueForLeafType(ax.leafType);
    }
    if (ax.source && ax.source.kind === 'binding') {
      nonSweptBindingSources.push({
        paramName: inp.paramName,
        sourceName: ax.source.name,
        arrayLen,
      });
    }
  }
  // For per-slot sweep on an array input: the sweep slot's index in
  // the array. `path = [{idx: [N]}]` for a 1-D array — FlatPPL
  // 1-indexed, so subtract 1 for the JS array index.
  let sweepSlotIdx = -1;
  if (isPerSlotSweep) {
    const seg = sweepAxis.path[0];
    if (seg && Array.isArray(seg.idx) && seg.idx.length >= 1) {
      sweepSlotIdx = seg.idx[0] - 1;
    }
  }
  // For kernels / likelihoods we walk the kernel body via the
  // measure walker (sampler.walk) — peel any outer lawof and substitute self-refs to
  // other measure bindings via expandMeasureRefsInIR (the same
  // helper bayesupdate uses). Functions evaluate the body
  // verbatim through evaluateExpr.
  //
  // Joint likelihood: sig.terms holds one {body, obsIR} per term; a
  // plain likelihoodof has no sig.terms and uses sig.body / sig.obsIR
  // directly. The profileTerms list normalises both shapes so the
  // lowering + dispatch loop below is uniform.
  const rawTerms: Array<{ body: any; obsIR: any }> =
    sig.terms ? sig.terms : [{ body: sig.body, obsIR: sig.obsIR }];

  // PRIMARY (CLM Phase 5b): one canonical lowering for BOTH modes.
  // `lowerMeasure` expands measure refs, applies the MC-marginal form
  // when the body is a generative composite (the transport L), and
  // transitively inlines derived value bindings DOWN TO the declared
  // inputs — sweeping `theta1` through `a = c * theta1` reaches the
  // leaf because `a` inlines (H5/H3; previously inlineForProfile's
  // job). The swept axis is declared a FREE input (left unfed — the
  // worker varies it per grid point); the other params are declared
  // boundaries (names only here; their VALUES bake below once the
  // async source lookups land).
  const paramNames = sig.inputs.map(function(inp: any) { return inp.paramName; });
  let isMcForm = false;
  // Lower each term independently.  For a single-term path (the
  // historical case) this is a single pass identical to the old code.
  const loweredTerms: Array<{ ir: any; obsIR: any }> = [];
  {
    const dst = ctx.derivationsState!;
    const lowCtx = {
      derivations: dst.derivations,
      bindings: dst.bindings,
      fixedValues: dst.fixedValues,
    };
    const boundaryNames: Record<string, any> = {};
    for (const pn of paramNames) {
      if (pn !== sweepParamName) boundaryNames[pn] = true;
    }
    for (const term of rawTerms) {
      let termIr = term.body;
      // Multi-output: extract the sub-IR for the currently-selected
      // output leaf.  For scalar outputs (single leaf, empty path)
      // this is a no-op pass-through.
      if (plan.outputs && plan.outputs.length > 1 && plan.outputKey) {
        let selectedOut: any = null;
        for (let oj = 0; oj < plan.outputs.length; oj++) {
          if (plan.outputs[oj].key === plan.outputKey) {
            selectedOut = plan.outputs[oj];
            break;
          }
        }
        if (selectedOut) {
          const extracted = FlatPPLEngine.orchestrator.extractOutputIR(
            termIr, selectedOut.path);
          if (extracted) termIr = extracted;
        }
      }
      let clmNode: any = null;
      let clmErr: any = null;
      try {
        clmNode = FlatPPLEngine.clm.lowerMeasure(termIr, lowCtx, {
          boundaries: boundaryNames, freeInputs: [sweepParamName],
        });
      } catch (e) { clmErr = e; }
      if (!clmNode) {
        // The legacy inline pipeline is retired (CLM Phase 5b, removed
        // after interactive gallery verification) — a body the canonical
        // lowering can't express fails loudly here.
        showPlotMessage(ctx, 'Profile plot failed: cannot lower <strong>'
          + esc(plan.name) + '</strong> to a canonical measure'
          + (clmErr ? ' — ' + esc(clmErr.message || String(clmErr)) : '') + '.');
        return;
      }
      if (clmNode.mc) isMcForm = true;
      loweredTerms.push({ ir: clmNode.body, obsIR: term.obsIR });
    }
  }
  const POINT_COUNT = 200;
  showPlotMessage(ctx, 'Profiling…', { cancellable: true, hint: true });
  const planForCall = plan;
  // The body may reference other bindings via (ref self <name>) —
  // e.g. `f_a = functionof(c * _par_, ...)` where `c` is an outer
  // literal. Pre-materialise those random-phase parents, take their
  // samples[0] as a single fixed value, and merge into fixedEnv.
  // F4b will let the user pick a different atom or override these.
  // For stochastic self refs this picks the first atom, which is
  // arbitrary but deterministic — a "good enough" first cut.
  //
  // The engine's classifyProfileSelfRefs is the single owner of the
  // (function-like / built-in / fixed-phase) filter: function-like
  // bindings consult by name at sample/density dispatch, built-in
  // distribution names (Normal, MvNormal, …) are not bindings, and
  // fixed-phase refs (literal arrays, external inputs, fixed
  // reductions like `means = alpha .+ beta .* x_data`) already live
  // in the worker's session env via `setEnv` on the
  // derivations-state push (see derivations.ts:175-184). Overriding
  // them via samples[0] of a materialised constant-atom measure
  // collapses array literals to a scalar and breaks every downstream
  // broadcast that consumes them.
  // For a joint likelihood, union the stochastic self-refs from all
  // lowered terms so every random-phase parent across all terms is
  // pre-materialised into fixedEnv.  For a single-term path this
  // reduces to the same single call as before.
  const allSelfRefsSet = new Set<string>();
  for (const lt of loweredTerms) {
    const { perAtomNames } = FlatPPLEngine.materialiser.classifyProfileSelfRefs(
      lt.ir,
      ctx.derivationsState!.bindings,
      ctx.derivationsState!.fixedValues);
    for (const n of perAtomNames) allSelfRefsSet.add(n);
  }
  const allSelfRefs: string[] = Array.from(allSelfRefsSet);
  // CRITICAL: never bake the SWEPT parameter. classifyProfileSelfRefs returns
  // every stochastic self-ref in the body — including the very parameter we are
  // sweeping (a latent like `intercept` has a prior, so it looks random-phase).
  // Baking it to samples[0] pins the swept axis at one prior draw (the pivot),
  // so the profile is CONSTANT and the plot is a flat line (the longstanding
  // "likelihood looks flat in basically all models"). The swept param must stay
  // a live ref, driven per-grid-point by profileN's __sweep__ substitution.
  const selfRefs = allSelfRefs.filter((n: any) => n !== sweepParamName);
  // Range resolution per (binding, axis, domain):
  //   1. Active domain has a range for the sweep kwarg (named
  //      source binding, override, or both) → use it.
  //   2. profileRangeCache hit for the auto-fit of this
  //      (binding, axis, domainName) → reuse.
  //   3. Otherwise compute via resolveSweepRange and cache the
  //      auto-fit. The cache stores auto-fits only.
  // Note: presetOverrides are orthogonal — they drive non-swept
  // input values, not x-axis ranges.
  const domainRanges = activeDomainRangesFor(ctx, plan);
  // Range lookup falls back from the sweep-axis KEY (e.g.
  // `theta[3]`) to the input's KWARG NAME (`theta`) — the linked-
  // cartpow domain semantics store the shared interval under the
  // kwarg name so a single edit applies to every slot in the
  // viewer-side render as well as the persisted source.
  const domainRangeForSweep = domainRanges[plan.sweepKey]
    || (sweepAxis.kwargName ? domainRanges[sweepAxis.kwargName] : undefined);
  const cacheKey = plan.name + '|' + plan.sweepKey + '|D=' + (plan.domainName || '');
  // Auto-range uses the prior-width auto-fit (`resolveSweepRange`) — the
  // original, pivot-INDEPENDENT algorithm. A likelihood-curvature framing
  // (mode ± k·sd via `pivotCenteredRange`) was tried to sharpen the
  // "likelihood looks flat" case but is intentionally reverted: the MLE drives
  // the default input POINT (see baseValuesFor), not the plotted range. A user
  // who wants the peak framed uses the [ ] auto-fit-domain button (runAutoDomain).
  let rangePromise;
  if (domainRangeForSweep) {
    rangePromise = Promise.resolve(
      [domainRangeForSweep.lo, domainRangeForSweep.hi]);
  } else {
    const cached = ctx.profileRangeCache.get(cacheKey);
    rangePromise = cached
      ? Promise.resolve([cached.lo, cached.hi])
      : resolveSweepRange(ctx, sweepAxis).then(function(r: any) {
          ctx.profileRangeCache.set(cacheKey, { lo: r[0], hi: r[1], fromAuto: true });
          return r;
        });
  }
  // The grid axis resolves its range the same three ways, so a named
  // plot_domain drives both axes of the surface.
  const gridRangePromise = surface
    ? resolveAxisRange(ctx, plan, gridAxis, domainRanges)
    : Promise.resolve(null);
  const rangeRef = [defaultRangeForLeafType(sweepAxis.leafType)];
  const gridRangeRef = [gridAxis ? defaultRangeForLeafType(gridAxis.leafType) : null];
  Promise.all([
    rangePromise,
    Promise.all(selfRefs.map(function(n: any) { return tryGetMeasure(ctx, n); })),
    Promise.all(nonSweptBindingSources.map(function(s) {
      return tryGetMeasure(ctx, s.sourceName);
    })),
    gridRangePromise,
  ]).then(function(arr) {
    rangeRef[0] = arr[0];
    if (surface) gridRangeRef[0] = arr[3] as any;
    const measures = arr[1];
    for (let i = 0; i < selfRefs.length; i++) {
      const m = measures[i];
      // Don't clobber a value already held for this name. A non-swept plot
      // axis (e.g. the latent `slope` while sweeping `intercept`) has its held
      // value set above from the active preset — which for a likelihood is the
      // MLE (mode). It is also a stochastic self-ref, so without this guard the
      // samples[0] prior draw would overwrite the mode and the slice would pass
      // through an arbitrary prior point, not the maximum. Only bake refs with
      // no held value (true nuisance random parents not on an axis).
      if (Object.prototype.hasOwnProperty.call(fixedEnv, selfRefs[i])) continue;
      if (m && m.samples && m.samples.length > 0) {
        fixedEnv[selfRefs[i]] = m.samples[0];
      }
    }
    const srcMeasures = arr[2];
    for (let k = 0; k < nonSweptBindingSources.length; k++) {
      const lookup = nonSweptBindingSources[k];
      const sm = srcMeasures[k];
      if (!sm || !sm.samples || sm.samples.length === 0) continue;
      if (lookup.arrayLen != null && sm.samples.length >= lookup.arrayLen) {
        fixedEnv[lookup.paramName] = Array.from(sm.samples.slice(0, lookup.arrayLen)) as number[];
      } else {
        fixedEnv[lookup.paramName] = sm.samples[0];
      }
    }
    // Per-slot sweep: inject the sweep placeholder into the array.
    // The user is sweeping `paramName[i]`; we need the rest of the
    // slots populated (from source / preset / defaults) and slot i
    // replaced by a `(ref %local SWEEP_VAR)` IR node. substituteLocals
    // will assemble the final `vector(lit,…, ref,…, lit)` IR.
    if (isPerSlotSweep && sweepSlotIdx >= 0) {
      let arr0 = fixedEnv[sweepParamName];
      if (!Array.isArray(arr0)) {
        // No prior population (no source / no preset / no default
        // loop above): fall back to a J-length array of leaf defaults.
        const J = arrayInputLength(sweepInput.type);
        const def = defaultValueForLeafType(sweepAxis.leafType);
        arr0 = J != null ? new Array(J).fill(def) : [def];
      } else {
        arr0 = arr0.slice();
      }
      if (sweepSlotIdx < arr0.length) {
        arr0[sweepSlotIdx] = { kind: 'ref', ns: '%local', name: SWEEP_VAR };
      }
      fixedEnv[sweepParamName] = arr0;
    }
    // Integer-typed sweep axis (e.g. a count parameter, a
    // Bernoulli k, a Poisson observation): only integer x values
    // are mathematically meaningful. Snap the range to integer
    // bounds and pick a sweep count so profileN's evenly-spaced
    // grid x_i = lo + (hi−lo)·i/(n−1) lands on integers exactly
    // (n = hi−lo+1 with integer lo, hi). Cap at POINT_COUNT for
    // very wide ranges; renderProfileLine then draws a step
    // plot rather than smoothing between integer values.
    let pointCount = surface ? GRID_COLS : POINT_COUNT;
    const isIntegerAxis = sweepAxis.leafType
      && sweepAxis.leafType.kind === 'scalar'
      && sweepAxis.leafType.prim === 'integer';
    if (isIntegerAxis) {
      const ilo = Math.ceil(rangeRef[0][0]);
      const ihi = Math.floor(rangeRef[0][1]);
      if (ihi >= ilo) {
        rangeRef[0] = [ilo, ihi];
        pointCount = Math.min(ihi - ilo + 1, POINT_COUNT);
      }
    }
    // For per-slot sweep on an array input the sweep variable lives
    // INSIDE the vector(...) IR substituteLocals built — its name is
    // SWEEP_VAR (the synthetic local injected above), not the array
    // paramName (which has been substituted away into a
    // `vector(lit,…, (ref %local SWEEP_VAR),…, lit)`). For scalar
    // sweep the body's `(ref %local <paramName>)` survives
    // substituteLocals (no env entry for the swept param), so we
    // sweep the paramName directly.
    const effectiveSweepName = isPerSlotSweep ? SWEEP_VAR : sweepParamName;
    // Demand-driven fixed values (engine-concepts §17.4): fixed-phase
    // `(ref self …)` in the profile body — a `x_data = [...]` array a
    // likelihood consumes, an `external` input, a fixed reduction —
    // used to be resolved from the worker session env via the
    // per-rebuild BULK setEnv push of the whole fixedValues map, which
    // is now removed (it would force-resolve every fixed value).
    // substituteLocals only bakes %local params, so push only THIS
    // body's fixed self-refs (merge:true), scoped and on demand, before
    // the profileN call — chained so the env lands first. The worker
    // resolves `(ref self name)` via env[name], exactly as the bulk push
    // did. Random-phase parents are unaffected (they ride the fixedEnv /
    // substituteLocals path, never the bulk push).
    // For joint likelihoods, union the fixed self-refs from all terms.
    const profileFixedEnv: Record<string, any> = {};
    const fvMap = ctx.derivationsState && ctx.derivationsState.fixedValues;
    if (fvMap) {
      for (const lt of loweredTerms) {
        for (const n of FlatPPLEngine.orchestrator.collectSelfRefs(lt.ir)) {
          if (fvMap.has(n)) profileFixedEnv[n] = fvMap.get(n);
        }
      }
    }
    // MC path (isMcForm): the swept axis must reach the OPAQUE mcmarginal
    // node through the env — it's unreachable via __sweep__/refArrays/
    // substituteLocals (which don't descend the node's recipe fields). For a
    // record-field axis (e.g. pars.mu — a cartprod field, path = ['mu'], a
    // string), send an `mcSweep` descriptor so the worker varies that one
    // field of the record template per sweep point (the rest from the
    // preset/source-populated `fixedEnv[pars]`); a scalar external axis just
    // varies `sweepName` directly in the worker.
    let mcSweep: any = null;
    if (isMcForm && isPerSlotSweep && typeof sweepAxis.path[0] === 'string') {
      const tmpl = fixedEnv[sweepParamName];
      if (tmpl && typeof tmpl === 'object' && !Array.isArray(tmpl)) {
        mcSweep = { recordName: sweepParamName, field: sweepAxis.path[0],
          template: Object.assign({}, tmpl) };
      }
    }
    // Boundary values ALSO ride profileN's fixedEnv (layered over the
    // worker session env): the OPAQUE mcmarginal recipe resolves its
    // externalRefs from env — unreachable by any IR bake (ir-walk does
    // not descend the recipe fields by design). Entries holding an
    // embedded IR node (the per-slot sweep array) stay bake-only —
    // env values must be plain.
    const envForWorker: Record<string, any> = {};
    for (const k in fixedEnv) {
      if (!Object.prototype.hasOwnProperty.call(fixedEnv, k)) continue;
      const v = fixedEnv[k];
      const hasIRNode = Array.isArray(v)
        && v.some(function(x: any) { return x && typeof x === 'object' && x.kind != null; });
      if (!hasIRNode) envForWorker[k] = v;
    }
    // Build and dispatch one profileN per term (for a plain
    // likelihoodof, loweredTerms.length === 1 — identical to the old
    // single-dispatch path). Each term contributes an independent
    // per-point log-density array; we sum them elementwise to form the
    // joint log-density profile. A NaN in any term at any point
    // propagates to the summed value (out-of-support).
    const setupEnv = Object.keys(profileFixedEnv).length > 0
      ? sendWorker(ctx, { type: 'setEnv', env: profileFixedEnv, merge: true })
      : Promise.resolve(undefined);
    // One full sweep of the x axis at the CURRENT contents of fixedEnv /
    // envForWorker. Surface mode calls it once per grid row, rewriting the grid
    // axis's entry in both between calls; the 1-D path calls it once.
    function sweepOnce(): Promise<Float64Array | null> {
      return loweredTerms.reduce(function(acc: Promise<Float64Array | null>, lt) {
        // For likelihood profile plots, resolve each term's obs IR to a JS
        // value at dispatch time.  sig.obsIR (single-term) / term.obsIR
        // (joint) are equivalent — both resolved the same way.
        let observed: any;
        if (lt.obsIR != null) {
          observed = FlatPPLEngine.orchestrator.resolveIRToValue(
            lt.obsIR, ctx.derivationsState!.bindings, ctx.derivationsState!.fixedValues);
        }
        // Bake the boundary values into the body.
        // substituteBoundaryValues is the spec-shaped successor of
        // substituteLocals: boundary refs come in BOTH namespaces
        // (`%local` placeholder formals, plain `self` refs for
        // identifier-form cuts — spec §11), matched by NAME,
        // scope-aware (a nested reified callable that re-declares a
        // name keeps its own inputs). The swept param has no fixedEnv
        // entry (scalar sweep) so its ref survives for profileN;
        // per-slot sweep bakes the array WITH the embedded sweep-ref
        // node.
        const irForWorker = FlatPPLEngine.orchestrator.substituteBoundaryValues(
          lt.ir, fixedEnv);
        const profileMsg: any = {
          type: 'profileN',
          ir: irForWorker,
          sweepName: effectiveSweepName,
          range: rangeRef[0],
          count: pointCount,
          mode: mode,
          fixedEnv: envForWorker,
          observed: observed,
          tally: 'clamped',
        };
        if (isMcForm) {
          // M from the VS Code/web setting; a CONSTANT per-render mcSeed
          // → common random numbers across the sweep → a smooth curve
          // (worker re-keys per point). Closed-form profiles set neither
          // (worker keeps its batched path).
          profileMsg.mcMarginalizationCount = (ctx.MARGINALIZATION_COUNT | 0) || 100;
          profileMsg.mcSeed = nameSeed(ctx, '%mcprofile:' + plan.name);
          if (mcSweep) profileMsg.mcSweep = mcSweep;
        }
        return acc.then(function(summed: Float64Array | null) {
          return sendWorker(ctx, profileMsg).then(function(reply: any) {
            const s: Float64Array = reply && reply.samples;
            if (!summed) return Float64Array.from(s);
            for (let i = 0; i < summed.length; i++) summed[i] += s[i];
            return summed;
          });
        });
      }, Promise.resolve(null as Float64Array | null));
    }
    if (!surface) return setupEnv.then(sweepOnce) as Promise<any>;
    // Grid rows, bottom row first, so row r of the assembled field is the sweep
    // at y = gridValues[r] and renderField2D's row-major z needs no flip.
    const gridInput = inputByKwarg[gridAxis.kwargName];
    const gridParamName = gridInput ? gridInput.paramName : null;
    if (!gridParamName) {
      showPlotMessage(ctx, 'Surface: cannot resolve the grid parameter.', { hint: true });
      return Promise.resolve(null);
    }
    const gridRange: any = gridRangeRef[0];
    const gridValues = new Float64Array(GRID_ROWS);
    for (let r = 0; r < GRID_ROWS; r++) {
      const t = r / (GRID_ROWS - 1);
      gridValues[r] = gridRange[0] + t * (gridRange[1] - gridRange[0]);
    }
    const rows: Array<Float64Array | null> = [];
    return setupEnv.then(function() {
      return gridValues.reduce(function(acc: Promise<any>, gv, r) {
        return acc.then(function() {
          if (ctx.currentPlotPlan !== planForCall) return null;
          fixedEnv[gridParamName] = gv;
          envForWorker[gridParamName] = gv;
          showPlotMessage(ctx, 'Profiling surface… row ' + (r + 1) + ' of '
            + GRID_ROWS, { cancellable: true, hint: true });
          return sweepOnce().then(function(row) { rows.push(row); return null; });
        });
      }, Promise.resolve(null)).then(function(): any {
        return { rows: rows, gridValues: gridValues };
      });
    }) as Promise<any>;
  }).then(function(result: any) {
    if (!result) return;
    if (ctx.currentPlotPlan !== planForCall) return;
    if (result.rows) {
      renderProfileSurface(ctx, result.rows, result.gridValues,
        rangeRef[0], plan, sweepAxis, gridAxis);
      return;
    }
    const summed: Float64Array = result;
    renderProfileLine(ctx, summed, rangeRef[0], plan, sweepAxis);
    // Plot is painted — now kick off the best-effort MLE for the labelled
    // `auto (MLE)` default point (likelihoods only; no-op for functions /
    // already-cached). The worker is FIFO so the visible sweep went first.
    populateModeCache(ctx, plan, function() { renderProfilePlotForCurrent(ctx); });
  }).catch(function(err) {
    if (ctx.currentPlotPlan !== planForCall) return;
    showPlotMessage(ctx, 'Profile plot failed: ' + esc(err && err.message || String(err)));
  });
}

/**
 * Axes that can carry the surface's y direction: a top-level SCALAR input other
 * than the swept one. A per-slot array axis is excluded — see the grid-axis
 * comment in renderProfilePlotForCurrent.
 */
export function gridEligibleAxes(plan: ProfilePlan, sweepKey: string) {
  if (!plan.axes) return [];
  return plan.axes.filter(function(a: any) {
    // 'any' / 'deferred' / 'var' are the unrestricted placeholder boundaries
    // (`fn(_)`); distributeAxes emits one sweepable axis for each, and the
    // profile path treats them as reals. They grid the same way.
    const k = a.leafType && a.leafType.kind;
    const scalarish = k === 'scalar' || k === 'any' || k === 'deferred' || k === 'var';
    return a.key !== sweepKey && a.kwargName
      && !(a.path && a.path.length > 0)
      && scalarish;
  });
}

function defaultGridAxis(plan: ProfilePlan, sweepAxis: any) {
  const eligible = gridEligibleAxes(plan, sweepAxis.key);
  return eligible.length > 0 ? eligible[0] : null;
}

/**
 * The same three-tier range resolution the sweep axis uses — active domain
 * range, cached auto-fit, else `resolveSweepRange` — for any axis.
 */
function resolveAxisRange(ctx: Ctx, plan: ProfilePlan, axis: any, domainRanges: any) {
  const fromDomain = domainRanges[axis.key]
    || (axis.kwargName ? domainRanges[axis.kwargName] : undefined);
  if (fromDomain) return Promise.resolve([fromDomain.lo, fromDomain.hi]);
  const cacheKey = plan.name + '|' + axis.key + '|D=' + (plan.domainName || '');
  const cached = ctx.profileRangeCache.get(cacheKey);
  if (cached) return Promise.resolve([cached.lo, cached.hi]);
  return resolveSweepRange(ctx, axis).then(function(r: any) {
    ctx.profileRangeCache.set(cacheKey, { lo: r[0], hi: r[1], fromAuto: true });
    return r;
  });
}

/**
 * Paint the assembled Gy × Gx field as a value-axis surface.
 *
 * No contours: this is a deterministic evaluation on a grid, not a sample
 * density, so there is no credible region to draw. For a log-density output the
 * same relative cut-off the line plot applies to the y axis drops far-below-peak
 * rows out of the colour ramp — as NaN, which renderField2D leaves transparent
 * rather than painting at the floor.
 */
export function renderProfileSurface(
  ctx: Ctx,
  rows: Array<Float64Array | null>,
  gridValues: Float64Array,
  range: any,
  plan: ProfilePlan,
  sweepAxis: any,
  gridAxis: any,
) {
  const nx = rows.length > 0 && rows[0] ? rows[0]!.length : 0;
  const ny = rows.length;
  if (nx === 0 || ny === 0) {
    showPlotMessage(ctx, 'Surface: the sweep returned no points.');
    return;
  }
  const isLogDensity = plan.signature.kind === 'kernel'
                    || plan.signature.kind === 'likelihood';
  let zMax = -Infinity;
  for (let r = 0; r < ny; r++) {
    const row = rows[r];
    if (!row) continue;
    for (let i = 0; i < nx; i++) {
      if (Number.isFinite(row[i]) && row[i] > zMax) zMax = row[i];
    }
  }
  const floor = (isLogDensity && Number.isFinite(zMax))
    ? zMax - ((plan.yCutoff != null) ? plan.yCutoff : 100)
    : -Infinity;
  const z = new Float64Array(ny * nx);
  for (let r = 0; r < ny; r++) {
    const row = rows[r];
    for (let i = 0; i < nx; i++) {
      const v = row ? row[i] : NaN;
      z[r * nx + i] = (Number.isFinite(v) && v >= floor) ? v : NaN;
    }
  }
  const xs = new Float64Array(nx);
  for (let i = 0; i < nx; i++) {
    const t = nx === 1 ? 0 : i / (nx - 1);
    xs[i] = range[0] + t * (range[1] - range[0]);
  }
  const zLabel = plan.signature.kind === 'function'   ? 'value'
               : plan.signature.kind === 'likelihood' ? 'log-likelihood'
               :                                        'log-density';
  renderPlotFrame(ctx, {
    toolbarControls: buildProfileControls(ctx, plan, range),
    bottomRow:       buildProfileBottomRow(ctx, plan, range),
    chartCallback: function(chartHost: any) {
      renderField2D(chartHost, { xs: xs, ys: gridValues, z: z }, {
        xLabel: sweepAxis.label,
        yLabel: gridAxis.label,
        zLabel: zLabel,
        // A function's value crosses zero as often as not, and the sign is the
        // information. renderField2D falls back to the sequential ramp when the
        // range stays on one side. A log-density's zero carries no such meaning.
        diverging: plan.signature.kind === 'function',
      });
    },
  });
}

/**
 * Build the profile-plot toolbar controls (axis dropdown, preset
 * dropdown, y-cutoff selector, x-range inputs). Returns a
 * DocumentFragment that the caller hands to renderPlotFrame as
 * `toolbarControls`. Logic mirrors the original inline build; only
 * the styling ctx.host moved.
 */
export function buildProfileControls(ctx: Ctx, plan: ProfilePlan, range: any) {
  const frag = document.createDocumentFragment();
  const isLogDensity = plan.signature.kind === 'kernel'
                  || plan.signature.kind === 'likelihood';
  if (plan.signature.kind === 'likelihood') frag.appendChild(fitButton(ctx, true));
  const hasAxes = plan.axes && plan.axes.length > 1;
  // "hasInputs" tells whether the plan has any input axes at all
  // (single or multiple). The input/preset dropdown is shown
  // whenever the callable has inputs, even with no user-declared
  // presets — the "auto" option in buildPresetControl still
  // surfaces the values being used.
  const hasInputs = plan.axes && plan.axes.length > 0;
  const hasMultiOutput = plan.outputs && plan.outputs.length > 1;
  // Two glyph action buttons sit immediately right of the input / domain
  // selectors: 🏔 find-maximum (acts on the POINT) and [ ] auto-fit domain
  // (acts on the RANGE — brackets read as the fitted interval). They're passed
  // into buildPresetControl / buildDomainControl as the `trailing` slot so the
  // reset/save icons stay to the RIGHT of them rather than between selector
  // and glyph.
  function makeFindMaxButton(): HTMLButtonElement {
    const maxBtn = makeGlyphButton('🏔', 'Find maximum, starting at current point');
    maxBtn.style.marginLeft = '0.3em';
    maxBtn.addEventListener('click', function() {
      if (maxBtn.disabled) return;
      setGlyphButtonEnabled(maxBtn, false);
      Promise.resolve(runFindMaximum(ctx, plan, function() {
        renderProfilePlotForCurrent(ctx);
      })).catch(function(err: any) {
        showPlotMessage(ctx, 'Find maximum failed: '
          + esc(err && err.message || String(err)));
      }).then(function() {
        setGlyphButtonEnabled(maxBtn, true);
      });
    });
    return maxBtn;
  }

  function makeAutoDomainButton(): HTMLButtonElement {
    const fitBtn = makeGlyphButton('[ ]', 'Auto-fit domain');
    fitBtn.style.marginLeft = '0.3em';
    fitBtn.addEventListener('click', function() {
      if (fitBtn.disabled) return;
      setGlyphButtonEnabled(fitBtn, false);
      Promise.resolve(runAutoDomain(ctx, plan, function() {
        renderProfilePlotForCurrent(ctx);
      })).catch(function(err: any) {
        showPlotMessage(ctx, 'Auto-fit domain failed: '
          + esc(err && err.message || String(err)));
      }).then(function() {
        setGlyphButtonEnabled(fitBtn, true);
      });
    });
    return fitBtn;
  }
  // Output selector — appears for callables whose specialized
  // output is multi-leaf (record / tuple / array). Single-leaf
  // outputs (scalar functions) skip this control. Picking a
  // leaf rewrites the IR sent to profileN to the matching
  // sub-expression of the body, so the sweep evaluates that
  // specific scalar component along the chosen input axis.
  if (hasMultiOutput) {
    const outLabel = document.createElement('label');
    outLabel.textContent = 'Output:';
    outLabel.style.opacity = '0.6';
    outLabel.style.marginRight = '0.25em';
    const outSelect = document.createElement('select');
    outSelect.style.background = 'var(--vscode-dropdown-background, #3c3c3c)';
    outSelect.style.color = 'var(--vscode-dropdown-foreground, #cccccc)';
    outSelect.style.border = '1px solid var(--vscode-dropdown-border, #555)';
    outSelect.style.padding = '2px 4px';
    outSelect.style.fontSize = '1em';
    for (let oi = 0; oi < plan.outputs.length; oi++) {
      const oOpt = document.createElement('option');
      oOpt.value = plan.outputs[oi].key;
      oOpt.textContent = plan.outputs[oi].label || '<scalar>';
      if (plan.outputs[oi].key === plan.outputKey) oOpt.selected = true;
      outSelect.appendChild(oOpt);
    }
    outSelect.addEventListener('change', function(e) {
      plan.outputKey = (e.target as HTMLSelectElement).value;
      renderProfilePlotForCurrent(ctx);
    });
    frag.appendChild(outLabel);
    frag.appendChild(outSelect);
  }
  // Output-side controls go LEFT of Inputs in the toolbar.
  // Rel. cut-off is a y-axis (output) display filter for
  // log-density / log-likelihood plots, so it belongs with the
  // Output: selector rather than between Inputs: and the
  // x-Axis block. The order ends up reading:
  //   [Output:] [Rel. cut-off:] [Inputs:] [x-Axis: lo ≤ axis ≤ hi]
  // — output-related ←left, input-related→right.
  if (isLogDensity) {
    if (plan.yCutoff == null) plan.yCutoff = 100;
    const cutLabel = document.createElement('label');
    cutLabel.textContent = 'Rel. cut-off:';
    cutLabel.style.opacity = '0.6';
    cutLabel.style.marginRight = '0.25em';
    const cutSel = document.createElement('select');
    cutSel.style.background = 'var(--vscode-dropdown-background, #3c3c3c)';
    cutSel.style.color = 'var(--vscode-dropdown-foreground, #cccccc)';
    cutSel.style.border = '1px solid var(--vscode-dropdown-border, #555)';
    cutSel.style.padding = '2px 4px';
    cutSel.style.fontSize = '1em';
    const cutoffs = [10, 100, 1000, 10000];
    for (let ci = 0; ci < cutoffs.length; ci++) {
      const copt = document.createElement('option');
      copt.value = String(cutoffs[ci]);
      copt.textContent = '−' + cutoffs[ci];
      if (cutoffs[ci] === plan.yCutoff) copt.selected = true;
      cutSel.appendChild(copt);
    }
    cutSel.addEventListener('change', function(e) {
      plan.yCutoff = parseInt((e.target as HTMLSelectElement).value, 10);
      renderProfilePlotForCurrent(ctx);
    });
    frag.appendChild(cutLabel);
    frag.appendChild(cutSel);
  }
  if (hasInputs) {
    // Reuse buildPresetControl so the option text (name + value
    // record) and styling stay consistent with the kernel-sample
    // path. Always shown when there are input axes — the "auto"
    // option carries the default values even without user-
    // declared presets.
    // Find-maximum acts on the POINT → passed as the preset control's
    // trailing slot so it sits right of the selector, left of reset/save.
    frag.appendChild(buildPresetControl(ctx, plan, function() {
      renderProfilePlotForCurrent(ctx);
    }, makeFindMaxButton()));
    // Domain selector — same row, drives x-axis ranges from cartprod(...)
    // bindings. Auto-fit domain acts on the RANGE → its trailing slot.
    frag.appendChild(buildDomainControl(ctx, plan, function() {
      renderProfilePlotForCurrent(ctx);
    }, makeAutoDomainButton()));
  }
  // The lo/hi limit inputs live under the plot now (see
  // buildProfileBottomRow). The toolbar carries only the axis
  // selector (or static label for single-axis), as
  //   x-Axis: <axis selector | static name>
  const xBlock = document.createElement('span');
  xBlock.style.display = 'inline-flex';
  xBlock.style.alignItems = 'center';
  xBlock.style.gap = '0.35em';

  const xLabel = document.createElement('label');
  xLabel.textContent = 'x-Axis:';
  xLabel.style.opacity = '0.6';

  // Hide kwargs the active preset wrapped in `fixed(...)` —
  // spec §03 marks those as "held constant during optimization",
  // so offering them as a sweep axis contradicts the annotation.
  // Edge case: if filtering removes every option (every kwarg was
  // marked fixed), fall back to the unfiltered list so the user
  // can still pick something; the absence of any sweepable axis
  // is a model-authoring decision, not a viewer constraint.
  const fixedNames = activeFixedNamesFor(ctx, plan);
  let visibleAxes = plan.axes;
  if (fixedNames && fixedNames.size > 0) {
    const kept = plan.axes.filter(function(a) {
      return !fixedNames.has(a.key) || a.key === plan.sweepKey;
    });
    if (kept.length > 0) visibleAxes = kept;
  }
  // Truncate at 50 entries to keep the dropdown usable for very wide
  // arrays / records (e.g. iid(Normal,1000)). Always keep the
  // currently-swept axis in the visible set so the selection
  // round-trips. A fold-out / collapsible group control is a v2
  // polish (TODO §06 — viewer kernel affordances).
  const AXIS_LIMIT = 50;
  let axisTruncatedCount = 0;
  if (visibleAxes.length > AXIS_LIMIT) {
    const sweepInList = visibleAxes.find(function(a: any) { return a.key === plan.sweepKey; });
    const head = visibleAxes.slice(0, AXIS_LIMIT);
    if (sweepInList && !head.find(function(a: any) { return a.key === plan.sweepKey; })) {
      head[AXIS_LIMIT - 1] = sweepInList;
    }
    axisTruncatedCount = visibleAxes.length - head.length;
    visibleAxes = head;
  }

  let axisEl;
  if (hasAxes) {
    axisEl = document.createElement('select');
    axisEl.style.background = 'var(--vscode-dropdown-background, #3c3c3c)';
    axisEl.style.color = 'var(--vscode-dropdown-foreground, #cccccc)';
    axisEl.style.border = '1px solid var(--vscode-dropdown-border, #555)';
    axisEl.style.padding = '2px 4px';
    axisEl.style.fontSize = '1em';
    axisEl.title = axisTruncatedCount > 0
      ? 'Axis to sweep (' + axisTruncatedCount + ' more axes not shown)'
      : 'Axis to sweep';
    for (let ai = 0; ai < visibleAxes.length; ai++) {
      const opt = document.createElement('option');
      opt.value = visibleAxes[ai].key;
      opt.textContent = visibleAxes[ai].label;
      if (visibleAxes[ai].key === plan.sweepKey) opt.selected = true;
      axisEl.appendChild(opt);
    }
    if (axisTruncatedCount > 0) {
      const sep = document.createElement('option');
      sep.value = '__truncated__';
      sep.textContent = '… +' + axisTruncatedCount + ' more (not shown)';
      sep.disabled = true;
      axisEl.appendChild(sep);
    }
    axisEl.addEventListener('change', function(e) {
      const v = (e.target as HTMLSelectElement).value;
      if (v === '__truncated__') return;
      plan.sweepKey = v;
      renderProfilePlotForCurrent(ctx);
    });
  } else if (plan.axes && plan.axes.length === 1) {
    axisEl = document.createElement('span');
    axisEl.textContent = plan.axes[0].label;
    axisEl.style.fontFamily = 'var(--vscode-editor-font-family, monospace)';
    axisEl.style.padding = '2px 4px';
    axisEl.style.opacity = '0.85';
  }

  xBlock.appendChild(xLabel);
  if (axisEl) xBlock.appendChild(axisEl);
  frag.appendChild(xBlock);

  // Surface toggle: offered whenever a second scalar axis can carry the y
  // direction. Checked, it flips the plan to 'profile-grid' and the y-axis
  // selector appears beside it.
  const eligible = gridEligibleAxes(plan, plan.sweepKey);
  if (eligible.length > 0) {
    const surfBlock = document.createElement('span');
    surfBlock.style.display = 'inline-flex';
    surfBlock.style.alignItems = 'center';
    surfBlock.style.gap = '0.35em';
    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.checked = plan.mode === 'profile-grid';
    cb.title = 'Sweep a second axis and plot the surface';
    cb.style.marginRight = '0.3em';
    const cbLabel = document.createElement('label');
    cbLabel.style.opacity = '0.6';
    cbLabel.appendChild(cb);
    cbLabel.appendChild(document.createTextNode('Surface'));
    cb.addEventListener('change', function() {
      plan.mode = cb.checked ? 'profile-grid' : 'profile';
      if (cb.checked && !plan.gridKey) plan.gridKey = eligible[0].key;
      renderProfilePlotForCurrent(ctx);
    });
    surfBlock.appendChild(cbLabel);
    if (plan.mode === 'profile-grid') {
      const yLabel = document.createElement('label');
      yLabel.textContent = 'y-Axis:';
      yLabel.style.opacity = '0.6';
      const ySelect = document.createElement('select');
      ySelect.style.background = 'var(--vscode-dropdown-background, #3c3c3c)';
      ySelect.style.color = 'var(--vscode-dropdown-foreground, #cccccc)';
      ySelect.style.border = '1px solid var(--vscode-dropdown-border, #555)';
      ySelect.style.padding = '2px 4px';
      ySelect.style.fontSize = '1em';
      ySelect.title = 'Axis to grid over';
      for (let gi = 0; gi < eligible.length; gi++) {
        const gopt = document.createElement('option');
        gopt.value = eligible[gi].key;
        gopt.textContent = eligible[gi].label;
        if (eligible[gi].key === plan.gridKey) gopt.selected = true;
        ySelect.appendChild(gopt);
      }
      ySelect.addEventListener('change', function(e) {
        plan.gridKey = (e.target as HTMLSelectElement).value;
        renderProfilePlotForCurrent(ctx);
      });
      surfBlock.appendChild(yLabel);
      surfBlock.appendChild(ySelect);
    }
    frag.appendChild(surfBlock);
  }
  return frag;
}

/**
 * Row that sits under the echarts plot in profile mode:
 *
 *   [lo input]    <axis name>    [hi input]
 *
 * Wrapper-edge-aligned (lo pinned left, hi pinned right; axis
 * name centred). The axis name comes from plan.axes[…].label;
 * the (default = V) decoration is added in a later step.
 * Range edits commit to ctx.profileRangeCache keyed by
 * (binding, sweepKey, preset) — same store as before, same
 * effect on the re-render path.
 */
export function buildProfileBottomRow(ctx: Ctx, plan: ProfilePlan, range: any) {
  const fg = getComputedStyle(document.body).color || '#ccc';
  const row = document.createElement('div');
  row.style.display = 'flex';
  row.style.alignItems = 'baseline';
  row.style.gap = '0.6em';
  // Horizontal padding matches the echarts grid insets used by
  // renderProfileLine (grid.left:60, grid.right:25). With this
  // padding the lo input's left edge aligns with the chart's
  // leftmost data extent and the hi input's right edge with the
  // rightmost — so the values read as labels of the extents
  // rather than floating off in the pane margins.
  row.style.padding = '0.2em 25px 0.4em 60px';
  row.style.fontFamily = 'var(--vscode-font-family, sans-serif)';
  row.style.fontSize = '0.92em';

  const xLoInput = document.createElement('input');
  xLoInput.type = 'number'; xLoInput.step = 'any';
  xLoInput.value = formatScalar(range[0]);
  xLoInput.title = 'x-axis lower limit';
  const xHiInput = document.createElement('input');
  xHiInput.type = 'number'; xHiInput.step = 'any';
  xHiInput.value = formatScalar(range[1]);
  xHiInput.title = 'x-axis upper limit';
  [xLoInput, xHiInput].forEach(function(inp) {
    inp.style.background = 'var(--vscode-input-background, #3c3c3c)';
    inp.style.color = 'var(--vscode-input-foreground, #cccccc)';
    inp.style.border = '1px solid var(--vscode-input-border, #555)';
    inp.style.padding = '2px 4px';
    inp.style.fontSize = '1em';
    inp.style.width = '6.5em';
    inp.style.fontFamily = 'var(--vscode-editor-font-family, monospace)';
  });

  // Limit edits commit into the active *domain* override (auto
  // pseudo-domain on plan.domainAutoOverride, named domains in
  // module-wide domainOverrides). Per-kwarg ranges live here
  // because a cartprod(...) source binding spans every input
  // axis; rebuildDerivations reconciles each kwarg independently
  // against the source intervals on the next refresh.
  const commitRange = function() {
    const newLo = parseFloat(xLoInput.value);
    const newHi = parseFloat(xHiInput.value);
    if (!Number.isFinite(newLo) || !Number.isFinite(newHi) || newLo >= newHi) {
      xLoInput.value = formatScalar(range[0]);
      xHiInput.value = formatScalar(range[1]);
      return;
    }
    const key = plan.sweepKey;
    if (!key) return;
    const entry = ensureDomainOverrideFor(ctx, plan);
    entry.ranges = entry.ranges || {};
    // Per-slot sweep on a cartpow-domain kwarg: the engine's
    // effective domain reports `{kind: 'cartpow', base, n}`
    // (linked-cartpow semantics — editing any slot updates the
    // shared interval, propagating to every other slot). Store
    // the override under the KWARG NAME so the persist path
    // and viewer-side range lookups pick it up uniformly. For
    // any other shape (scalar input; non-cartpow array domain)
    // store under the sweep key.
    //
    // The "unlinked per-slot intervals" mode would need spec
    // syntax that doesn't exist today; a v2 toggle is the right
    // UX when there's user demand.
    let lookupKey = key;
    const sweepAx = plan.axes && plan.axes.find(function(a: any) { return a.key === plan.sweepKey; });
    if (sweepAx && sweepAx.path && sweepAx.path.length > 0
        && sweepAx.kwargName) {
      const dom = activeInputDomain(ctx, plan);
      const desc = dom && dom[sweepAx.kwargName];
      if (desc && desc.kind === 'cartpow') {
        lookupKey = sweepAx.kwargName;
      }
    }
    entry.ranges[lookupKey] = { lo: newLo, hi: newHi };
    setDomainOverrideFor(ctx, plan, entry);
    renderProfilePlotForCurrent(ctx);
  };
  xLoInput.addEventListener('change', commitRange);
  xHiInput.addEventListener('change', commitRange);

  // Centred axis name, with a "(default = V)" suffix showing
  // the value this axis is pinned at when another axis is the
  // sweep. V comes from the active preset's user-set values
  // when present (named preset value, or click-set override
  // on a modified entry); otherwise from the same auto
  // computation the dropdown's "auto: …" label uses (type
  // default, or samples[0] from a source binding when cached).
  // Lets the user read the current slice and "navigate" through
  // axes by clicking + switching the sweep direction.
  let axisName = plan.sweepKey;
  let sweepKwarg: string | null = plan.sweepKey;
  let sweepPath: any = null;
  if (plan.axes) {
    for (let i = 0; i < plan.axes.length; i++) {
      if (plan.axes[i].key === plan.sweepKey) {
        axisName = plan.axes[i].label;
        sweepKwarg = plan.axes[i].kwargName;
        sweepPath = plan.axes[i].path;
        break;
      }
    }
  }
  let defaultText = '';
  if (sweepKwarg) {
    const effective = activeInputValues(ctx, plan);
    let v = effective[sweepKwarg];
    // Per-slot sweep on an array-typed input: render the SLOT's
    // value, not the whole array. Without this, the bottom label
    // shows `(default = v1, v2, ..., v8)` — confusing the per-axis
    // display with the array's full state.
    if (sweepPath && sweepPath.length > 0
        && (Array.isArray(v) || (v != null && typeof v === 'object'
            && typeof v.length === 'number'))) {
      const seg = sweepPath[0];
      if (seg && Array.isArray(seg.idx) && seg.idx.length === 1
          && Number.isInteger(seg.idx[0])) {
        const slotIdx = seg.idx[0] - 1;
        if (slotIdx >= 0 && slotIdx < v.length) {
          v = v[slotIdx];
        }
      }
    }
    if (v !== undefined && v !== null) {
      defaultText = '  (default = ' + formatScalar(v) + ')';
    }
  }
  const nameSpan = document.createElement('span');
  nameSpan.textContent = axisName + defaultText;
  nameSpan.style.flex = '1';
  nameSpan.style.textAlign = 'center';
  nameSpan.style.color = fg;
  nameSpan.style.opacity = '0.75';
  nameSpan.style.fontFamily = 'var(--vscode-editor-font-family, monospace)';

  row.appendChild(xLoInput);
  row.appendChild(nameSpan);
  row.appendChild(xHiInput);
  return row;
}

export function renderProfileLine(ctx: Ctx, values: any, range: any, plan: ProfilePlan, sweepAxis: any) {
  const fg = getComputedStyle(document.body).color || '#ccc';
  const color = colorForBinding(ctx, ctx.currentPlotBindingName);
  const n = values.length;
  const lo = range[0], hi = range[1];
  // Integer-typed sweep axis: only integer x values are
  // mathematically meaningful, so render as a step plot
  // (piecewise-constant between adjacent integers) plus a dot at
  // each evaluated point. Echarts' step:'middle' on a line series
  // gives the right shape — the value at integer k extends to
  // (k − 0.5, k + 0.5).
  const isIntegerAxis = sweepAxis.leafType
    && sweepAxis.leafType.kind === 'scalar'
    && sweepAxis.leafType.prim === 'integer';
  // For log-density / log-likelihood, find the maximum finite
  // value across the sweep and clamp the y-axis to
  // [yMax − cutoff, yMax]. Below that we show no-man's-land —
  // values get clamped to the cutoff line so the curve stays
  // visible rather than disappearing under a -∞ singularity.
  let yMax = -Infinity, yMin = Infinity;
  for (let yi = 0; yi < n; yi++) {
    const v = values[yi];
    if (Number.isFinite(v)) {
      if (v > yMax) yMax = v;
      if (v < yMin) yMin = v;
    }
  }
  let yClipMin: number | null = null, yClipMax: number | null = null;
  if ((plan.signature.kind === 'kernel' || plan.signature.kind === 'likelihood')
      && Number.isFinite(yMax)) {
    const cut = (plan.yCutoff != null) ? plan.yCutoff : 100;
    yClipMin = yMax - cut;
    // Add a small upper headroom (~5% of the cutoff) so the peak
    // doesn't sit on the chart's top edge.
    yClipMax = yMax + 0.05 * cut;
  }
  // Build (x, y) pairs. Three cases produce gaps (null) so the
  // line renders as broken segments rather than misleading
  // connections:
  //   1. NaN / ±∞                        — domain-of-definition holes.
  //   2. y < yClipMin (below the cutoff) — same conceptual gap:
  //      "no useful information here". Drawing them at the floor
  //      would suggest the curve sits at the cutoff value there,
  //      which it doesn't. echarts honours { connectNulls: false }
  //      and stops the line at each null.
  const data = new Array(n);
  for (let i = 0; i < n; i++) {
    const t = n === 1 ? 0 : i / (n - 1);
    const x = lo + t * (hi - lo);
    const y = values[i];
    if (!Number.isFinite(y) || (yClipMin != null && y < yClipMin)) {
      data[i] = [x, null];
    } else {
      data[i] = [x, y];
    }
  }
  const titleText = (ctx.currentPlotBindingName ? esc(displayBindingName(ctx.currentPlotBindingName)) : 'profile')
    + ' — ' + esc(sweepAxis.label);
  // Per spec / convention: a kernel with obs fixed (likelihoodof)
  // computes the log-LIKELIHOOD; a bare kernel (or any other
  // measure-bodied callable) computes the log-DENSITY at obs.
  // Functions evaluate to a value.
  const legendLabel = plan.signature.kind === 'function'   ? 'value'
                   : plan.signature.kind === 'likelihood' ? 'log-likelihood'
                   :                                        'log-density';
  // Profile plots evaluate a function/kernel at a grid of points;
  // they aren't sampled empirical measures, so no measure / N+ESS
  // readout. The toolbar carries the controls only.
  renderPlotFrame(ctx, {
    toolbarControls: buildProfileControls(ctx, plan, range),
    bottomRow:       buildProfileBottomRow(ctx, plan, range),
    chartCallback: function(chartHost: any) {
      ctx.plotEchart = echarts.init(chartHost);
      const zoomOpts = plotZoomOptions(fg);
      ctx.plotEchart.setOption({
        animation: false,
        dataZoom: zoomOpts.dataZoom,
        toolbox: zoomOpts.toolbox,
        // The axis-name is rendered by the bottom-row instead of
        // echarts (so the lo/hi limit inputs can sit beside it,
        // wrapper-edge aligned). bottom can shrink because
        // there's no axis-name eating vertical space inside the
        // grid.
        grid: { left: 60, right: 25, top: 40, bottom: 25, containLabel: false },
        title: {
          text: titleText,
          left: 'center', top: 4,
          textStyle: { color: fg, fontSize: 13, fontWeight: 'normal' },
        },
        legend: {
          data: [legendLabel],
          top: 4, right: 12,
          textStyle: { color: fg, fontSize: 11 },
          itemWidth: 14, itemHeight: 8,
        },
        // Vertical-only crosshair on hover. Communicates "click to
        // slice on this x-axis value" — y is irrelevant, so no
        // horizontal indicator. Keep the tooltip text minimal:
        // just the rounded x value, so users can read off the
        // value they're about to commit before clicking.
        tooltip: {
          show: true,
          trigger: 'axis',
          triggerOn: 'mousemove',
          axisPointer: { type: 'line', snap: false, animation: false,
                         label: { show: false } },
          backgroundColor: 'rgba(40, 40, 40, 0.92)',
          borderColor: 'rgba(120, 120, 120, 0.6)',
          borderWidth: 1,
          padding: [3, 6],
          textStyle: { color: fg, fontSize: 11 },
          formatter: function(params: any) {
            if (!params || !params.length) return '';
            const x = params[0].axisValue;
            return esc(sweepAxis.label) + ' = ' + formatScalar(x);
          },
        },
        xAxis: {
          type: 'value',
          name: '',
          min: lo, max: hi,
          axisLine:  { lineStyle: { color: fg, opacity: 0.4 } },
          axisTick:  { lineStyle: { color: fg, opacity: 0.4 } },
          axisLabel: { color: fg, opacity: 0.6, formatter: formatScalar },
          splitLine: { show: false },
        },
        yAxis: Object.assign({
          type: 'value',
          axisLine:  { lineStyle: { color: fg, opacity: 0.4 } },
          axisTick:  { lineStyle: { color: fg, opacity: 0.4 } },
          axisLabel: { color: fg, opacity: 0.6, formatter: formatScalar },
          splitLine: { lineStyle: { color: fg, opacity: 0.15 } },
          // No y-axis pointer — only the x-axis crosshair is
          // meaningful for click-to-slice.
          axisPointer: { show: false },
        }, yClipMin != null ? { min: yClipMin, max: yClipMax } : {}),
        series: [{
          name: legendLabel,
          type: 'line', data: data,
          // Integer-axis profile: piecewise-constant 'middle' step
          // (value at integer k extends to k±0.5) with dots at
          // each evaluated point so the discrete grid is visible.
          // Continuous axis: smooth line, no markers.
          step: isIntegerAxis ? 'middle' : false,
          symbol: isIntegerAxis ? 'circle' : 'none',
          symbolSize: 5,
          lineStyle: { color: color, width: 2 },
          itemStyle: isIntegerAxis ? { color: color } : undefined,
          connectNulls: false,
        }],
      });

      // Click-to-slice. The click lands at some x in the chart's
      // grid; we convert pixel → data, then commit that x as the
      // sweep-axis value in a modified preset (creating one if
      // we were on the base). The plot itself doesn't change
      // (the sweep axis still spans lo..hi) but the user has
      // pinned this axis's value for when they switch the
      // sweep direction to another axis. The under-plot axis
      // name picks up `(default = V)` immediately.
      ctx.plotEchart.getZr().on('click', function(ev: any) {
        const pt = [ev.offsetX, ev.offsetY];
        if (!ctx.plotEchart.containPixel('grid', pt)) return;
        // xAxisIndex finder takes a scalar pixel and returns a
        // scalar data value (echarts API quirk — only the grid/
        // series finders take arrays). Passing the [x,y] array
        // here returns NaN.
        const clickedX = ctx.plotEchart.convertFromPixel({ xAxisIndex: 0 }, ev.offsetX);
        if (!Number.isFinite(clickedX)) return;
        commitSliceX(ctx, plan, clickedX);
        renderProfilePlotForCurrent(ctx);
      });
    },
  });
}

export function commitSliceX(ctx: Ctx, plan: ProfilePlan, x: number) {
  if (!plan || !plan.axes) return;
  let sweepAxis: any = null;
  for (let i = 0; i < plan.axes.length; i++) {
    if (plan.axes[i].key === plan.sweepKey) { sweepAxis = plan.axes[i]; break; }
  }
  if (!sweepAxis || !sweepAxis.kwargName) return;
  const kwarg = sweepAxis.kwargName;
  const entry = ensureOverrideFor(ctx, plan);
  // Per-slot sweep (path = [{idx:[N]}] on an array-typed input):
  // read the current effective value via activeInputValues (the
  // engine-merged auto/base/override record), copy the array,
  // assign at the slot, store back. Scalar sweep keeps the same
  // single-overwrite path.
  if (sweepAxis.path && sweepAxis.path.length > 0) {
    const seg = sweepAxis.path[0];
    if (seg && Array.isArray(seg.idx) && seg.idx.length === 1
        && Number.isInteger(seg.idx[0])) {
      const slotIdx = seg.idx[0] - 1;   // FlatPPL 1-indexed → JS 0-indexed
      const effective = activeInputValues(ctx, plan);
      const current = effective[kwarg];
      let next: any[];
      if (Array.isArray(current)) {
        next = current.slice();
      } else if (current != null && typeof current === 'object'
                 && typeof current.length === 'number') {
        next = Array.from(current);
      } else {
        // Defensive — walkType emitted per-slot axes only for array-
        // typed inputs, so effective[kwarg] should be array-like.
        next = [];
      }
      if (slotIdx >= 0 && slotIdx < next.length) {
        next[slotIdx] = x;
      } else if (slotIdx >= 0) {
        while (next.length < slotIdx) next.push(0);
        next.push(x);
      }
      entry.values[kwarg] = next;
      setOverrideFor(ctx, plan, entry);
      return;
    }
  }
  // Scalar sweep — existing path. The override key is the kwarg
  // name; the persist formatter serialises it as a single number.
  entry.values[kwarg] = x;
  setOverrideFor(ctx, plan, entry);
}
