// @ts-check
// @flatppl/viewer — orchestration / source updates / nameSeed —
//
// applySourceUpdate processes a sourceUpdate or showModule message:
// re-parses the source, rebuilds derivations, re-renders the DAG,
// restores the focused binding. resizeAllEchartsInPlot /
// resizeAndFitCy back the host's ResizeObserver. nameSeed mixes the
// per-mount rootSeed with a binding name into a per-binding worker
// seed, deterministic across runs.

import { rebuildDerivations } from './derivations.js';
import { updatePlotForBinding, renderPlotForCurrent } from './render-plot.js';
import { loadWasmApi, renderMathForCurrent } from './render-math.js';
import { sourceErrorsFor } from './diagnostics.js';
import { bundleFilesFromMessage, engineBundle } from './bundle-context.js';
import type { BundleContext } from './bundle-context.js';

/**
 * FNV-1a 32-bit string hash, then XOR the root seed. Used to give
 * each binding its own RNG stream for sampleN(). Independent of
 * arrival order — two independent variables stay independent
 * regardless of which one the user clicked first.
 */
import { enterModuleView, focusNode, fitGraph } from './dag.js';
import type { Ctx } from './types';
export function nameSeed(ctx: Ctx, name: any) {
  let h = 2166136261;
  for (let i = 0; i < name.length; i++) {
    h = h ^ name.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h ^ ctx.rootSeed) >>> 0;
}

/**
 * The module context (resolved `path` + dependency `bundleSources`) a
 * sourceUpdate lowers against. Both are STICKY to the current model: the host
 * signals a model SWITCH by sending `path` (a string, or `null` for a path-less
 * module such as an embedded block), which (re)establishes both path and
 * bundle; a SAME-MODEL update (target navigation, edit) omits `path`, so the
 * tracked context persists.
 *
 * Why sticky: a same-model re-lower that dropped the path would reprocess the
 * source with an empty modulePath, and the engine would resolve relative
 * `load_module` deps against an empty base — so a remote module's
 * `load_module("priors.flatppl")` collapsed to a bare gallery path and the
 * cross-URL drill-down 404'd (engine registry built in pir.ts via
 * `resolveModulePath(modulePath, relPath)`).
 */
export function moduleContextOnUpdate(
  prev: BundleContext,
  msg: any,
): BundleContext {
  if (msg.path !== undefined) {
    return { path: msg.path, bundleSources: msg.bundleSources || null,
      bundleFiles: bundleFilesFromMessage(msg.bundleFiles),
      bundleResolutions: msg.bundleResolutions || null };
  }
  return prev;
}

/** Whether the inputs the engine lowers — the source text, the module's
 *  path and its `load_module` bundle — differ between the model on screen
 *  and an incoming update. Same text with a different context is a
 *  re-lower too: a module view posted before its bundle arrived (or
 *  without one) must link across modules once the bundle is there,
 *  otherwise nothing beyond the boundary is plottable until the text
 *  happens to change. */
export function lowerInputsChanged(
  prev: BundleContext & { source: any },
  next: BundleContext & { source: any },
): boolean {
  if (prev.source !== next.source) return true;
  if ((prev.path ?? null) !== (next.path ?? null)) return true;
  // An absent bundle and an empty one are the same input to the engine.
  const norm = (x: any) => (x && Object.keys(x).length ? x : null);
  for (const field of ['bundleSources', 'bundleFiles', 'bundleResolutions'] as const) {
    if (prev[field] === next[field]) continue;
    const a = norm(prev[field]), b = norm(next[field]);
    if (!a || !b) { if (a !== b) return true; else continue; }
    const ka = Object.keys(a), kb = Object.keys(b);
    if (ka.length !== kb.length) return true;
    for (const k of ka) {
      if (!(k in b)) return true;
      if (a[k] === b[k]) continue;
      if (field === 'bundleFiles') {
        if (a[k].length !== b[k].length || a[k].some((byte: number, i: number) => byte !== b[k][i])) return true;
      } else if (field === 'bundleResolutions') {
        if (JSON.stringify(a[k]) !== JSON.stringify(b[k])) return true;
      } else return true;
    }
  }
  return false;
}

export function applySourceUpdate(ctx: Ctx, msg: any) {
  // Captured BEFORE the sourceChanged block below (re)assigns
  // ctx.currentBindings, so this distinguishes an edit of an ALREADY-open
  // model from the very first sourceUpdate that opens one (hadPriorBindings
  // is false there). Only the former defers a stateful-sampler backend's
  // auto re-render (see autoTrigger below) — the initial paint still
  // samples immediately so the pane isn't left empty on load.
  const hadPriorBindings = !!ctx.currentBindings;
  // The module's path + dep bundle are STICKY to the current model
  // (moduleContextOnUpdate): a same-model re-lower (target-nav / edit) keeps
  // them so relative load_module deps still resolve against THIS module — and
  // a cross-module back-navigation can re-sync the editor source (spec §04).
  const previousContext = { path: ctx.currentPath, bundleSources: ctx.currentBundleSources,
    bundleFiles: ctx.currentBundleFiles, bundleResolutions: ctx.currentBundleResolutions };
  const modCtx = moduleContextOnUpdate(previousContext, msg);
  // Re-lower on any change of what the engine sees: text, path or bundle.
  const sourceChanged = lowerInputsChanged(
    { source: ctx.currentSource, ...previousContext },
    { source: msg.source, ...modCtx });
  ctx.currentPath = modCtx.path;
  ctx.currentBundleSources = modCtx.bundleSources;
  ctx.currentBundleFiles = modCtx.bundleFiles;
  ctx.currentBundleResolutions = modCtx.bundleResolutions;
  // currentVariantId is initialised to 'flatppl' in main.ts and
  // there is only one canonical surface (spec §05); the host MAY
  // override via msg.variant for forward-compatibility but no
  // current host does. Retained as the explicit seam should a
  // genuinely-different surface form ever land.
  if (msg.variant) ctx.currentVariantId = msg.variant;
  // Same-model edits defer stateful sampling behind the Sample button.
  // Capture this before asynchronous preparation so later target-only
  // messages cannot turn a fresh model load into an edit-triggered refresh.
  const autoTrigger = sourceChanged && hadPriorBindings && msg.path === undefined;
  if (sourceChanged) {
    ctx.bundleVersion = (ctx.bundleVersion || 0) + 1;
    ctx.currentSource = msg.source;
    ctx.pendingSourceUpdate = null;
    try {
      // Multi-file (spec §04): the host pre-resolves `load_module` deps
      // into `msg.bundleSources` (keyed by resolved path) and supplies the
      // primary's own path for relative resolution. `currentBindings`
      // stays the PRIMARY module (the DAG renders it); `currentLinked
      // Bindings` is the engine-internal flattened graph that drives
      // derivation building / materialisation (cross-module refs resolved).
      const result = FlatPPLEngine.prepareSource(msg.source, {
        variant: ctx.currentVariantId,
        bundle: engineBundle(modCtx),
        path: ctx.currentPath || undefined,
      }, () => loadWasmApi(ctx));
      // Ordinary models still mount synchronously. Only derivative expansion
      // waits for WASM, once for this source/bundle; target-only messages reuse
      // that pending preparation and select their latest requested view.
      if (result instanceof Promise) {
        const version = ctx.bundleVersion;
        const pending = ctx.pendingSourceUpdate = { msg };
        result.then((prepared: any) => {
          if (version !== ctx.bundleVersion) return;
          ctx.pendingSourceUpdate = null;
          applyPreparedSource(ctx, prepared, msg.source);
          finishSourceUpdate(ctx, pending.msg, sourceChanged, autoTrigger);
        }).catch((error: any) => {
          if (version !== ctx.bundleVersion) return;
          ctx.pendingSourceUpdate = null;
          sourceUpdateFailed(ctx, error);
        });
        return;
      }
      applyPreparedSource(ctx, result, msg.source);
    } catch (e) {
      sourceUpdateFailed(ctx, e);
      return;
    }
  } else if (ctx.pendingSourceUpdate) {
    ctx.pendingSourceUpdate.msg = msg;
    return;
  }
  finishSourceUpdate(ctx, msg, sourceChanged, autoTrigger);
}

/** Adopt the compiled graph without replacing the editor's source or bundle. */
function applyPreparedSource(ctx: Ctx, result: any, source: string) {
  ctx.sourceErrors = sourceErrorsFor(result);
  const notice = document.getElementById('graph-source-notice');
  if (notice) { notice.hidden = ctx.sourceErrors.length === 0; notice.textContent = 'Source needs attention.'; }
  ctx.currentBindings = result.bindings;
  ctx.analyzedSource = source;
  ctx.currentLinkedBindings = result.linkedBindings || result.bindings;
  ctx.currentLoweredModule = result.loweredModule;
  ctx.currentModuleRegistry = result.linkedModuleRegistry;
  ctx.currentExecution = result.execution;
  ctx.inferenceTargets = new Map();
  ctx.inferenceError = null;
  // Derivations key the sample cache: new source or dependencies require a reset.
  rebuildDerivations(ctx);
}

/** Keep the last valid graph while surfacing a parse or derivative diagnostic. */
function sourceUpdateFailed(ctx: Ctx, error: any) {
  console.error('FlatPPL source error:', error);
  ctx.sourceErrors = [{ severity: 'error', message: error instanceof Error ? error.message : String(error) }];
  const notice = document.getElementById('graph-source-notice');
  if (notice) { notice.hidden = false; notice.textContent = 'Source needs attention. The graph shows the last valid model.'; }
  ctx.currentPlotPlan = null;
  if (ctx.plotEnabled) renderPlotForCurrent(ctx);
  if (ctx.mathEnabled) renderMathForCurrent(ctx);
}

/** Focus the requested original binding after its execution graph is ready. */
function finishSourceUpdate(ctx: Ctx, msg: any, sourceChanged: boolean, autoTrigger: boolean) {
  if (msg.type === 'showModule') {
    enterModuleView(ctx, msg.pushHistory);
    return;
  }
  // The DAG view tracks two distinct foci:
  //   currentState.targetName   — sub-DAG root (set by initial
  //                                nav and DAG dbltap; mirrored
  //                                to URL via host.setTarget).
  //   currentPlotBindingName    — node whose plot is rendered in
  //                                the right pane (set additionally
  //                                by single-tap on a DAG node).
  // On a source-only refresh (persist's debounced re-render) we
  // want to KEEP whatever the user was looking at. focusNode
  // already preserves currentState.targetName when msg.targetName
  // is null, and re-renders the same sub-DAG. But its
  // updatePlotForBinding call resets the plot pane back to the
  // sub-DAG root, losing any divergent single-tap selection.
  // Capture currentPlotBindingName here and restore it after
  // focusNode finishes.
  let preservedPlotBinding = null;
  if (sourceChanged && ctx.currentPlotBindingName
      && ctx.currentState
      && ctx.currentPlotBindingName !== ctx.currentState.targetName) {
    preservedPlotBinding = ctx.currentPlotBindingName;
  }
  focusNode(ctx, msg.targetName, msg.pushHistory, { autoTrigger });
  if (preservedPlotBinding
      && ctx.currentBindings && ctx.currentBindings.has(preservedPlotBinding)
      && ctx.currentPlotBindingName !== preservedPlotBinding) {
    updatePlotForBinding(ctx, preservedPlotBinding, { autoTrigger });
  }
}

/** Resize changed chart content boxes, reading layout before canvas writes. */
export function resizeAllEchartsInPlot(ctx: Ctx) {
  const root = document.getElementById('plot-content');
  if (!root) return;
  const pending: Array<{ chart: any; width: number; height: number }> = [];
  // The root itself can host a single chart. Corner grids host one per cell.
  for (const node of [root, ...Array.from(root.querySelectorAll('div'))]) {
    const chart = echarts.getInstanceByDom(node);
    if (!chart) continue;
    // Match ECharts' content sizing: client dimensions exclude borders but
    // include padding. Its CSS fallback also covers temporarily hidden hosts.
    const style = getComputedStyle(node);
    const width = ((node.clientWidth || parseInt(style.width) || parseInt(node.style.width))
      - (parseInt(style.paddingLeft) || 0) - (parseInt(style.paddingRight) || 0)) || 0;
    const height = ((node.clientHeight || parseInt(style.height) || parseInt(node.style.height))
      - (parseInt(style.paddingTop) || 0) - (parseInt(style.paddingBottom) || 0)) || 0;
    // Even an unchanged ECharts resize reruns layout and every scatter series.
    // A one-pixel pane drag leaves most small corner cells the same size.
    if (width !== chart.getWidth() || height !== chart.getHeight()) pending.push({ chart, width, height });
  }
  for (const { chart, width, height } of pending) {
    try { chart.resize({ width, height }); } catch (_) {}
  }
}

export function resizeAndFitCy(ctx: Ctx) {
  if (!ctx.cy) return;
  // Resize the canvas PROMPTLY (so rendering matches the container) but
  // DEBOUNCE the re-fit. The container settles its size in several steps
  // during page/flex layout, and firing cy.fit() on each step re-centers
  // the graph — shifting node screen positions repeatedly. A double-click
  // landing in that window has its second tap miss the moved node (the
  // node never moves once settled — layout is animate:false). cy.resize()
  // alone preserves pan/zoom (no node movement); the single trailing
  // cy.fit() re-centers once, after resizes have stopped.
  try { ctx.cy.resize(); } catch (_) {}
  if (ctx._cyFitTimer) { try { clearTimeout(ctx._cyFitTimer); } catch (_) {} }
  ctx._cyFitTimer = setTimeout(function () {
    ctx._cyFitTimer = null;
    if (!ctx.cy) return;
    if (ctx.graphAutoFit) try { fitGraph(ctx); } catch (_) {}
  }, 150);
}
