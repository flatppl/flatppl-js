// @flatppl/viewer — top-of-stack plot dispatchers —
//
// renderPlotForCurrent is the per-binding plot router (samples /
// density / corner / profile / array / kernel-sample), dispatching
// to the appropriate renderer family. updatePlotForBinding is the
// public hook the DAG tap handler + applySourceUpdate call to
// re-target the plot pane.

import { buildPlotPlan, isSetConstructorBinding } from './plot-plan.js';
import { renderFixedRecord, renderFixedTuple, renderKernelSampleForCurrent } from './render-kernel.js';

import { priorResult, priorSettings, samplePrior } from './prior-sampling.js';
import { getMeasure } from './engine-facade.js';
import { prepareOrdinaryExecution } from './worker.js';
import { applyRememberedSelections, rememberPlanSelections } from './overrides.js';
import { showPlotMessage, showPlotDiagnostics, updatePlotProgress } from './render-frame.js';
import { renderProfilePlotForCurrent } from './render-profile.js';
import { renderMathForCurrent } from './render-math.js';
import { buildInferenceControl, GRADIENT_BACKENDS, SAMPLING_BACKENDS } from './render-controls.js';
import { esc, formatCount, isGradientPosterior } from './util.js';
import { errorsForBinding } from './render-frame.js';
import { renderEmpiricalMeasure } from './render-samples.js';
import { adoptPendingMeasures } from './measure-handover.js';
import { libraryReady, loadLibrary } from './libraries.js';
import type { Ctx } from './types';

/**
 * Why a binding has no plot, when the answer is a property of the binding
 * rather than an engine gap. A bare "Not plottable" reads as a defect on a
 * module handle or a free parameter, which are both plot-free by design.
 * Returns '' when nothing specific applies, so the generic message stands.
 */
function unplottableReason(ctx: Ctx, bindingName: string | null): string {
  const b = ctx.currentBindings && bindingName != null
    ? ctx.currentBindings.get(bindingName) : null;
  if (!b) return '';
  if (b.type === 'module') {
    return ' A standard module is a namespace, not a measure —'
      + ' plot one of its members instead.';
  }
  if (b.type === 'input' && b.phase === 'parametric') {
    return ' A free parameter has no measure of its own —'
      + ' plot a binding that uses it.';
  }
  if (isSetConstructorBinding(bindingName, ctx)) {
    return ' A set is a value, not a measure —'
      + ' plot a measure defined over it.';
  }
  return '';
}

function showSamplerControls(ctx: Ctx, posterior = true) {
  const host = document.getElementById('plot-empty');
  if (!host || !ctx.onInferenceChange) return;
  const row = document.createElement('div');
  row.style.marginTop = '0.6em';
  row.style.display = 'flex';
  row.style.justifyContent = 'center';
  row.style.flexWrap = 'wrap';
  row.style.alignItems = 'center';
  row.style.gap = '6px';
  row.appendChild(buildInferenceControl(ctx, ctx.onInferenceChange, posterior));
  host.appendChild(row);
}

function showCancelled(ctx: Ctx, isPosterior: boolean) {
  if (!isPosterior && ctx.onPriorSample && ctx.currentPlotPlan?.mode === 'samples') {
    if (priorResult(ctx)) return renderPlotForCurrent(ctx);
    showPlotMessage(ctx, 'Sampling cancelled.', { hint: true });
    showSamplerControls(ctx, false);
  } else if (isPosterior && ctx.onInferenceChange) {
    showPlotMessage(ctx, 'Sampling cancelled. Pick a sampler and press <strong>Sample</strong> to retry.', { hint: true });
    showSamplerControls(ctx);
  } else {
    const name = ctx.currentPlotBindingName ? esc(ctx.currentPlotBindingName) : 'this binding';
    showPlotMessage(ctx, 'Sampling cancelled. Click <strong>' + name + '</strong> in the graph to retry.', { hint: true });
  }
}

export function renderPlotForCurrent(ctx: Ctx, opts?: { sample?: boolean; append?: boolean }) {
  // Samples handed over from another window (pane breakout) are adopted
  // before anything samples.
  if (ctx.pendingHandover) adoptPendingMeasures(ctx);
  // The plot panel stays mounted whenever plotEnabled is true. When
  // the focused binding isn't plottable (lawof, modules, etc.) we
  // still show *something* — a "Not plottable" message — so the
  // panel doesn't appear/disappear under the user as they click
  // around the DAG.
  //
  // Type errors take priority over EVERYTHING. The orchestrator
  // is structural and may produce a derivation for a binding
  // whose body has a type error — e.g. weighted(exp(pow(M),1), N)
  // where pow(measure) is invalid. The plot pane must short-
  // circuit on errors before sampling, otherwise we'd render a
  // valid-looking empty histogram with NaN samples instead of
  // the actionable diagnostic.
  const name = ctx.currentPlotBindingName ? esc(ctx.currentPlotBindingName) : 'this binding';
  const typeErrors = errorsForBinding(ctx, ctx.currentPlotBindingName, true);
  if (typeErrors && typeErrors.length > 0) {
    showPlotDiagnostics(ctx, typeErrors);
    return;
  }
  if (!ctx.currentPlotPlan) {
    if (!ctx.currentState?.data.nodes?.length) {
      showPlotMessage(ctx, ctx.currentSource == null
        ? 'Open a model, then select a binding in its source or graph.'
        : 'Add a binding to this model, then select it to see a plot.', { hint: true });
      return;
    }
    // A binding selected in module view gets its own reason below.
    if (ctx.currentState && ctx.currentState.targetName === ctx.MODULE_TARGET
        && ctx.currentPlotBindingName == null) {
      showPlotMessage(ctx, 'Click a binding in the graph to plot it.', { hint: true });
      return;
    }
    // Synthetic / internal nodes (anonymous lifted subexpressions,
    // placeholders, holes, lawof / kernelof / draw bridge nodes,
    // disintegration outputs that don't carry a user binding name)
    // fail the binding lookup in updatePlotForBinding, which sets
    // currentPlotBindingName=null. Surface a generic message here
    // — there's nothing user-meaningful to plot, and pointing at
    // a different binding would be guesswork.
    if (ctx.currentPlotBindingName == null) {
      showPlotMessage(ctx, 'Internal nodes are not plottable.', { hint: true });
      return;
    }
    showPlotMessage(ctx, 'Not plottable for <strong>' + name + '</strong>.'
      + unplottableReason(ctx, ctx.currentPlotBindingName), { hint: true });
    return;
  }
  if (!libraryReady('plot')) {
    const plan = ctx.currentPlotPlan;
    showPlotMessage(ctx, 'Loading…', { hint: true });
    loadLibrary('plot').then(function() {
      if (!ctx.disposed && ctx.currentPlotPlan === plan) renderPlotForCurrent(ctx, opts);
    }, function(err: any) {
      if (!ctx.disposed && ctx.currentPlotPlan === plan) {
        showPlotMessage(ctx, 'Could not load the chart library: ' + esc(err && err.message ? err.message : String(err)));
      }
    });
    return;
  }
  const plan = ctx.currentPlotPlan;
  const arrayMode = plan.mode === 'array';
  const matrixMode = plan.mode === 'matrix';
  const sampling = !(arrayMode || matrixMode);
  const isPosterior = isGradientPosterior(ctx, ctx.currentPlotBindingName);
  const effectiveBackend = isPosterior ? ctx.inferenceOpts.backend : 'forward';
  ctx.inferenceError = null;
  if (sampling && isPosterior && !opts?.sample && !ctx.measureCache.has(plan.name)) {
    showPlotMessage(ctx, 'Choose a sampler and press <strong>Sample</strong>, or select <strong>Fit…</strong> for estimates.', { hint: true });
    showSamplerControls(ctx);
    return;
  }
  const pending = GRADIENT_BACKENDS.includes(effectiveBackend) ? undefined : prepareOrdinaryExecution(ctx);
  if (pending) {
    showPlotMessage(ctx, 'Preparing model…', { cancellable: true, hint: true });
    pending.then(() => {
      if (ctx.disposed || ctx.currentPlotPlan !== plan) return;
      if (ctx.optimisedModel) {
        // The plan's signature and density IR must use the same graph as
        // execution, while its binding still comes from the original source.
        rememberPlanSelections(ctx, plan);
        const binding = ctx.currentBindings?.get(plan.name) ?? ctx.currentLinkedBindings?.get(plan.name);
        ctx.currentPlotPlan = buildPlotPlan(ctx, binding);
        applyRememberedSelections(ctx, ctx.currentPlotPlan);
      }
      renderPlotForCurrent(ctx, opts);
    }, error => {
      if (ctx.disposed || ctx.currentPlotPlan !== plan || error.message === 'model changed') return;
      if (error.message === 'cancelled') showCancelled(ctx, isPosterior);
      else showPlotMessage(ctx, 'Could not compute plot: ' + esc(error.message));
    });
    return;
  }
  // Profile mode (function / likelihood bindings) dispatches to
  // its own worker primitive (profileN) and renderer; the rest
  // of this function handles the sample-mode pipeline.
  if (ctx.currentPlotPlan.mode === 'profile'
      || ctx.currentPlotPlan.mode === 'profile-grid') {
    renderProfilePlotForCurrent(ctx);
    return;
  }
  // Kernel-sample mode: kernel binding rendered like any
  // sampled measure, with a preset dropdown selecting the
  // kernel's input parameters before sampling.
  if (ctx.currentPlotPlan.mode === 'kernel-sample') {
    renderKernelSampleForCurrent(ctx);
    return;
  }
  // Phase=fixed value-typed bindings: render the surface form
  // directly (text for scalars/records/tuples; existing step plot
  // for arrays). Scalars whose per-atom samples differ (engine
  // broadcast) fall through to the sample histogram path.
  if (ctx.currentPlotPlan.mode === 'fixed-record') {
    renderFixedRecord(ctx, ctx.currentPlotPlan);
    return;
  }
  // mode='tuple': a fixed tuple of equal-length rank-1 arrays (paired
  // columns) — render record marginals over the materialised elements,
  // same as any other array-of-columns record.
  if (ctx.currentPlotPlan.mode === 'tuple') {
    renderFixedTuple(ctx, ctx.currentPlotPlan);
    return;
  }
  // mode='fixed-scalar' falls through to the sample pipeline
  // below. renderSamplesAndDensity already short-circuits to
  // scalar-text when samplesAreConstant — phase=fixed bindings
  // whose samples are uniform get the text rendering, while
  // engine-broadcast cases (lp_obs, where phase says fixed but
  // each atom's logp differs) keep the histogram.
  // Array-mode loads the cached array synchronously (no worker
  // round-trip), so a Stop button is pointless for it. Sampling
  // mode shows the Stop button so the user can abort long
  // operations (per-i ref chains under huge sample counts).
  const prior = !isPosterior && ctx.onPriorSample && plan.mode === 'samples' && ctx.derivationsState
    && !FlatPPLEngine.materialiser.isRecordIidDataset(plan.name, ctx.derivationsState);
  if (prior && !opts?.sample && !priorResult(ctx, plan.name) && priorSettings(ctx, plan.name).pending) {
    showPlotMessage(ctx, 'Press <strong>Sample</strong> to draw from the saved prior setup.', {hint:true});
    showSamplerControls(ctx, false);
    return;
  }
  const showBar = !!prior || (sampling && SAMPLING_BACKENDS.includes(effectiveBackend));

  showPlotMessage(ctx,
    (arrayMode || matrixMode) ? 'Loading…' : effectiveBackend === 'inla' ? 'Fitting INLA…'
      : effectiveBackend === 'nested-laplace' ? 'Fitting nested Laplace…'
      : effectiveBackend === 'laplace' ? 'Fitting Laplace…' : effectiveBackend === 'pathfinder' ? 'Fitting Pathfinder…' : effectiveBackend === 'geovi' ? 'Fitting geoVI…' : effectiveBackend === 'mgvi' ? 'Fitting MGVI…' : 'Sampling…',
    { cancellable: sampling, hint: true, progress: showBar });
  const progress = (sampling || prior) ? ctx.host?.startRun?.() : undefined;
  if (showBar && !prior) ctx.onSamplingProgress = (frac, phase) => {
    progress?.(frac);
    if (!ctx.disposed && ctx.currentPlotPlan === plan) updatePlotProgress(ctx, frac, phase);
  };
  // Cast to any: the remaining plan modes here (samples / array /
  // fixed-scalar) have differing fields; renderEmpiricalMeasure
  // dispatches on opts.mode inside, so reading `.discrete` /
  // `.analyticalIR` from an ArrayPlan (where they're absent and
  // unused) is benign.
  const planForCall: any = ctx.currentPlotPlan;
  const generation = ctx.samplingGeneration;

  // Cache hit avoids the worker entirely. We still defer through
  // a microtask so the UI flush is uniform and the stale-reply
  // guard pattern stays the same.
  Promise.resolve()
    .then(() => prior
      ? samplePrior(ctx, plan.name, !!opts?.sample, !!opts?.append, (done, count) => {
        progress?.(done / count);
        if (!ctx.disposed && ctx.currentPlotPlan === plan) updatePlotProgress(ctx, done / count, 'prior', formatCount(done) + ' / ' + formatCount(count) + ' draws');
      })
      : getMeasure(ctx, planForCall.name))
    .then(function(measure) {
      if (ctx.disposed || ctx.currentPlotPlan !== planForCall) return null;
      return renderEmpiricalMeasure(ctx, measure, {
        name: planForCall.name,
        mode: planForCall.mode,
        discrete: planForCall.discrete,
        analyticalIR: planForCall.analyticalIR,
        // MatrixPlan carries .shape; benign undefined for other modes.
        shape: planForCall.shape,
        toolbarControls: null,
        staleGuard: function() { return ctx.currentPlotPlan === planForCall; },
      });
    })
    .catch(function(err) {
      if (ctx.disposed || ctx.currentPlotPlan !== planForCall) return;
      const msg = err && err.message ? err.message : String(err);
      if (msg === 'cancelled' || ctx.samplingGeneration !== generation) {
        showCancelled(ctx, isPosterior);
      } else {
        // Real errors are actionable; not italic/dimmed.
        showPlotMessage(ctx, 'Could not compute plot: ' + esc(msg));
        if (GRADIENT_BACKENDS.includes(effectiveBackend)) {
          ctx.inferenceError = { backend: effectiveBackend, message: msg };
        }
        if (isPosterior || prior) showSamplerControls(ctx, isPosterior);
      }
    })
    .finally(() => {
      progress?.(null);
      if (ctx.currentPlotPlan === plan) ctx.onSamplingProgress = null;
    });
}

/** A user gesture (graph tap, math click) selected a binding: plot it and
 *  tell the host, which may show the plot in another window. */
export function selectFromGesture(ctx: Ctx, bindingName: string | null) {
  updatePlotForBinding(ctx, bindingName);
  if (ctx.host && typeof ctx.host.onSelect === 'function') ctx.host.onSelect(ctx.currentPlotBindingName);
}

export function updatePlotForBinding(ctx: Ctx, bindingName: string | null) {
  // Snapshot the outgoing plan first — the user may have
  // mutated it since it was first built (selected a different
  // preset, edited an override value, picked a sweep axis).
  // rememberPlanSelections re-keys on plan.name, so this also
  // captures same-binding edits in time for applyRemembered…
  // to restore them onto the rebuilt plan below.
  rememberPlanSelections(ctx, ctx.currentPlotPlan);
  const binding = ctx.currentBindings && bindingName != null
    ? ctx.currentBindings.get(bindingName)
    : null;
  const plan = buildPlotPlan(ctx, binding);
  // Restore user-driven plan state across rebuilds — both same-
  // binding rebuilds (source edit) and cross-binding navigation
  // (click away and back). pendingPresetName / pendingDomainName
  // (set by auto-save-as) take precedence over remembered
  // selection so a freshly-coined name lands selected.
  applyRememberedSelections(ctx, plan);
  // Preset / domain pending-name routing only applies to plans with
  // matchedPresets / matchedDomains — i.e. 'profile' and 'kernel-sample'.
  // Use any-cast through the union; tightening per-mode lands when
  // each renderer's narrows tighten.
  if (plan && (plan.mode === 'profile' || plan.mode === 'profile-grid'
      || plan.mode === 'kernel-sample')) {
    const p: any = plan;
    if (ctx.pendingPresetName != null) {
      const pn = ctx.pendingPresetName;
      ctx.pendingPresetName = null;
      if (p.matchedPresets
          && p.matchedPresets.some(function(pe: any) { return pe.name === pn; })) {
        p.presetName = pn;
      }
    }
    if (ctx.pendingDomainName != null) {
      const dn = ctx.pendingDomainName;
      ctx.pendingDomainName = null;
      if (p.matchedDomains
          && p.matchedDomains.some(function(d: any) { return d.name === dn; })) {
        p.domainName = dn;
      }
    }
  }
  ctx.currentPlotPlan = plan;
  // Save the freshly-hydrated plan too so a save-as pending name
  // or applyRemembered's filter decisions are reflected in memory
  // before the next mutation. The matching outgoing snapshot at
  // the top of this function captures user edits between calls.
  rememberPlanSelections(ctx, plan);
  // Only surface the clicked name in the plot UI when it actually
  // names a binding. Synthetic nodes (anonymous inline expressions,
  // placeholders, holes) carry IDs like 'prior:target' that aren't
  // useful to the user — fall back to a generic message.
  ctx.currentPlotBindingName = binding ? bindingName : null;
  // Plot pane stays visible whenever plotEnabled is true. When the
  // current binding isn't plottable, renderPlotForCurrent() shows
  // a "Not plottable" message in place of a chart.
  if (ctx.plotEnabled) renderPlotForCurrent(ctx);
  // The math pane follows the same focus (its highlighted row); it only
  // re-renders when the model itself changed (render-math.ts memo).
  if (ctx.mathEnabled) renderMathForCurrent(ctx);
}
