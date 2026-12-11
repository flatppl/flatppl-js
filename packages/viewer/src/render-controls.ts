// @flatppl/viewer — preset + domain control popovers —
//
// buildPresetControl / buildDomainControl construct the
// codicon-buttoned popover UIs above the plot pane that let users
// override per-binding preset values / cartprod ranges, persist them
// to source, or reset to the source's declared values.

import type { Ctx } from './types';
import { computeAutoValues, hasDomainOverrides, hasOverrides, setDomainOverrideFor, setOverrideFor } from './overrides.js';
import { canPersistActive, canPersistDomain, persistActive, persistDomain } from './persist.js';
import { makeActionButton } from './render-frame.js';
import { domainBoundsText, GRADIENT_BACKENDS, posteriorDerivation, presetValuesText } from './util.js';

type ControlEntry = {
  name: string | null;
  modified: boolean;
  shortLabel: string;
  longLabel: string;
};
type OutsideClickHandler = ((ev: MouseEvent) => void) | null;
let settingsId = 0;

// `trailing`, when given, is placed immediately right of the dropdown and
// LEFT of the reset/save action group — so a caller's action button (e.g. the
// profile plot's ⛰ find-max) sits next to the selector, not after the icons.
export function buildPresetControl(ctx: Ctx, plan: any, onChange: () => void, trailing?: Node): DocumentFragment {
  const frag = document.createDocumentFragment();
  if (!plan.axes || plan.axes.length === 0) return frag;

  // One row per preset name (auto plus each named preset). The
  // "(modified)" tag is appended to the label when the active
  // override entry has values — there's no separate
  // "<name> (modified)" row anymore. Switching presets just
  // changes plan.presetName; the override store decides whether
  // the row reads as modified.
  const entries: ControlEntry[] = [];
  const presets = plan.matchedPresets || [];
  const autoValues = computeAutoValues(ctx, plan);

  function buildEntry(name: string | null, baseValues: any, isAuto: boolean, autoIsMle?: boolean): ControlEntry {
    const entryOverride = (name == null) ? plan.autoOverride : ctx.presetOverrides.get(name);
    const modified = !!(entryOverride && entryOverride.values
      && Object.keys(entryOverride.values).length > 0);
    const combined = Object.assign({}, baseValues, (entryOverride && entryOverride.values) || {});
    // One `auto` row; labelled `auto (MLE)` when its value is the converged MLE
    // (likelihood mode), plain `auto` otherwise — never both.
    const displayName = isAuto ? (autoIsMle ? 'auto (MLE)' : 'auto') : name;
    const tag = modified ? ' (modified)' : '';
    return {
      name: name,
      modified: modified,
      shortLabel: displayName + tag,
      longLabel: displayName + tag + ': ' + presetValuesText(combined),
    };
  }

  // Single `auto` entry. Its value is the converged MLE (mode) when the
  // background optimiser is ready for this likelihood, else the prior-draw
  // auto — matching the actual default pivot (overrides.baseValuesFor). There
  // is no separate `auto (MLE)` row: one auto, labelled (MLE) when MLE-backed.
  const mleCache = ctx.modeCenterCache && ctx.modeCenterCache.get(plan.name);
  const autoIsMle = !!(plan.signature && (plan.signature.obsIR != null || plan.signature.terms)
    && mleCache && mleCache.status === 'ready' && mleCache.values);
  entries.push(buildEntry(null, autoIsMle ? mleCache.values : autoValues, true, autoIsMle));
  for (let pi = 0; pi < presets.length; pi++) {
    entries.push(buildEntry(presets[pi].name, presets[pi].values || {}, false));
  }

  function isActive(entry: ControlEntry): boolean { return entry.name === plan.presetName; }
  let activeEntry: ControlEntry | null = null;
  for (let k = 0; k < entries.length; k++) {
    if (isActive(entries[k])) { activeEntry = entries[k]; break; }
  }
  if (!activeEntry) activeEntry = entries[0];

  const wrap = document.createElement('span');
  wrap.style.position = 'relative';
  wrap.style.display = 'inline-flex';
  wrap.style.alignItems = 'center';
  wrap.style.gap = '0.3em';

  const lbl = document.createElement('label');
  lbl.textContent = 'Inputs:';
  lbl.style.color = 'var(--vscode-descriptionForeground, #767676)';

  const btn = document.createElement('button');
  btn.type = 'button';
  btn.style.background = 'var(--vscode-dropdown-background, #3c3c3c)';
  btn.style.color = 'var(--vscode-dropdown-foreground, #cccccc)';
  btn.style.border = '1px solid var(--vscode-dropdown-border, #555)';
  btn.style.padding = '2px 6px';
  btn.style.fontSize = '1em';
  btn.style.fontFamily = 'var(--vscode-font-family, sans-serif)';
  btn.style.cursor = 'pointer';
  btn.style.borderRadius = '2px';
  btn.textContent = activeEntry.shortLabel + '  ▾';
  btn.title = activeEntry.longLabel;

  const panel = document.createElement('div');
  panel.style.position = 'absolute';
  panel.style.top = 'calc(100% + 4px)';
  panel.style.left = '0';
  panel.style.zIndex = '50';
  panel.style.minWidth = '100%';
  panel.style.maxHeight = '20em';
  panel.style.overflowY = 'auto';
  panel.style.padding = '0.2em';
  panel.style.background = 'var(--vscode-editorWidget-background, #252526)';
  panel.style.border = '1px solid var(--vscode-panel-border, rgba(255,255,255,0.15))';
  panel.style.borderRadius = '3px';
  panel.style.boxShadow = '0 2px 8px rgba(0,0,0,0.4)';
  panel.style.display = 'none';
  panel.style.whiteSpace = 'nowrap';

  let outsideClickHandler: OutsideClickHandler = null;
  function closePanel(): void {
    panel.style.display = 'none';
    if (outsideClickHandler) {
      document.removeEventListener('mousedown', outsideClickHandler);
      outsideClickHandler = null;
    }
  }
  function openPanel(): void {
    panel.style.display = 'block';
    // Defer the outside-click attach so the same click that
    // opened the panel doesn't immediately close it.
    setTimeout(function() {
      outsideClickHandler = function(ev: MouseEvent) {
        if (!wrap.contains(ev.target as Node)) closePanel();
      };
      document.addEventListener('mousedown', outsideClickHandler);
    }, 0);
  }

  btn.addEventListener('click', function(ev) {
    ev.stopPropagation();
    if (panel.style.display === 'none') openPanel(); else closePanel();
  });

  entries.forEach(function(entry) {
    const row = document.createElement('div');
    row.textContent = entry.longLabel;
    row.style.padding = '0.25em 0.6em';
    row.style.cursor = 'pointer';
    row.style.fontFamily = 'var(--vscode-font-family, sans-serif)';
    row.style.borderRadius = '2px';
    if (isActive(entry)) {
      row.style.background = 'rgba(13, 113, 199, 0.45)';
      row.style.color = '#fff';
    }
    row.addEventListener('mouseenter', function() {
      if (!isActive(entry)) row.style.background = 'rgba(255,255,255,0.06)';
    });
    row.addEventListener('mouseleave', function() {
      if (!isActive(entry)) row.style.background = '';
    });
    row.addEventListener('click', function(ev) {
      ev.stopPropagation();
      plan.presetName = entry.name;
      closePanel();
      onChange();
    });
    panel.appendChild(row);
  });

  wrap.appendChild(lbl);
  wrap.appendChild(btn);
  wrap.appendChild(panel);

  frag.appendChild(wrap);
  if (trailing) frag.appendChild(trailing);

  // Reset / save action buttons live in a tight inline-flex group
  // so the two icons read as a single control rather than each
  // inheriting the toolbar's wider gap.
  // Reset button — visible only when the active selection has
  // overrides. Clears the override entry (auto → plan.autoOverride
  // = null; named → presetOverrides.delete(name)) and re-renders
  // through onChange. The dropdown row's "(modified)" tag then
  // disappears with no further user action.
  if (hasOverrides(ctx, plan)) {
    const actionGroup = document.createElement('span');
    actionGroup.style.display = 'inline-flex';
    actionGroup.style.gap = '2px';
    const resetBtn = makeActionButton(ctx, 'discard', 'Reset preset to source values');
    resetBtn.addEventListener('click', function(ev) {
      ev.stopPropagation();
      setOverrideFor(ctx, plan, null);
      onChange();
    });
    actionGroup.appendChild(resetBtn);

    // Persist button — visible when the active selection is a
    // named preset with overrides AND the host supports
    // writing (web edit-mode on, or VS Code) AND the source RHS
    // is preset(<kwarg>=<literal>, …) with no non-literal
    // values. Hidden otherwise so the user never sees a
    // disabled-looking button.
    //   - named preset + overrides → 'save'    (overwrite RHS)
    //   - auto + overrides         → 'save-as' (append new binding)
    // canPersistActive enforces the host-capability split: 'save'
    // needs host.editSource; 'save-as' additionally needs
    // host.promptForName.
    if (canPersistActive(ctx, plan)) {
      const isSaveAs = (plan.presetName == null);
      const persistBtn = makeActionButton(ctx, 
        isSaveAs ? 'save-as' : 'save',
        isSaveAs
          ? 'Save as new preset binding'
          : 'Save overrides into preset'
      );
      persistBtn.addEventListener('click', function(ev) {
        ev.stopPropagation();
        persistActive(ctx, plan);
      });
      actionGroup.appendChild(persistBtn);
    }
    frag.appendChild(actionGroup);
  }
  return frag;
}

export function buildDomainControl(ctx: Ctx, plan: any, onChange: () => void, trailing?: Node): DocumentFragment {
  const frag = document.createDocumentFragment();
  if (!plan.axes || plan.axes.length === 0) return frag;

  const domains = plan.matchedDomains || [];
  // kwarg display order: take it from plan.signature.inputs so
  // every entry — including modifications — reads in the same
  // order as the source signature, regardless of which kwargs
  // got user overrides.
  const inputs = (plan.signature && plan.signature.inputs) || [];
  const kwargOrder: string[] = [];
  for (let ki = 0; ki < inputs.length; ki++) {
    if (inputs[ki].kwargName) kwargOrder.push(inputs[ki].kwargName);
  }

  function buildEntry(name: string | null, baseRanges: any, baseSetNames: any, isAuto: boolean): ControlEntry {
    const entryOverride = (name == null)
      ? plan.domainAutoOverride
      : ctx.domainOverrides.get(name);
    const modified = !!(entryOverride && entryOverride.ranges
      && Object.keys(entryOverride.ranges).length > 0);
    const combinedRanges = Object.assign({}, baseRanges,
      (entryOverride && entryOverride.ranges) || {});
    // User overrides shadow source named-set fields: drop those
    // entries from setNames so the kwarg renders with the
    // bounded interval rather than both.
    const combinedSetNames = Object.assign({}, baseSetNames);
    for (const k in combinedRanges) {
      if (Object.prototype.hasOwnProperty.call(combinedRanges, k)) {
        delete combinedSetNames[k];
      }
    }
    const displayName = isAuto ? 'auto' : name;
    const tag = modified ? ' (modified)' : '';
    return {
      name: name,
      modified: modified,
      shortLabel: displayName + tag,
      longLabel: displayName + tag + ': '
        + domainBoundsText(kwargOrder, combinedRanges, combinedSetNames),
    };
  }

  const entries: ControlEntry[] = [];
  entries.push(buildEntry(null, {}, {}, true));
  for (let di = 0; di < domains.length; di++) {
    entries.push(buildEntry(
      domains[di].name,
      domains[di].ranges || {},
      domains[di].setNames || {},
      false));
  }

  function isActive(entry: ControlEntry): boolean { return entry.name === plan.domainName; }
  let activeEntry: ControlEntry | null = null;
  for (let k = 0; k < entries.length; k++) {
    if (isActive(entries[k])) { activeEntry = entries[k]; break; }
  }
  if (!activeEntry) activeEntry = entries[0];

  const wrap = document.createElement('span');
  wrap.style.position = 'relative';
  wrap.style.display = 'inline-flex';
  wrap.style.alignItems = 'center';
  wrap.style.gap = '0.3em';

  const lbl = document.createElement('label');
  lbl.textContent = 'Domain:';
  lbl.style.color = 'var(--vscode-descriptionForeground, #767676)';

  const btn = document.createElement('button');
  btn.type = 'button';
  btn.style.background = 'var(--vscode-dropdown-background, #3c3c3c)';
  btn.style.color = 'var(--vscode-dropdown-foreground, #cccccc)';
  btn.style.border = '1px solid var(--vscode-dropdown-border, #555)';
  btn.style.padding = '2px 6px';
  btn.style.fontSize = '1em';
  btn.style.fontFamily = 'var(--vscode-font-family, sans-serif)';
  btn.style.cursor = 'pointer';
  btn.style.borderRadius = '2px';
  btn.textContent = activeEntry.shortLabel + '  ▾';
  btn.title = activeEntry.longLabel;

  const panel = document.createElement('div');
  panel.style.position = 'absolute';
  panel.style.top = 'calc(100% + 4px)';
  panel.style.left = '0';
  panel.style.zIndex = '50';
  panel.style.minWidth = '100%';
  panel.style.maxHeight = '20em';
  panel.style.overflowY = 'auto';
  panel.style.padding = '0.2em';
  panel.style.background = 'var(--vscode-editorWidget-background, #252526)';
  panel.style.border = '1px solid var(--vscode-panel-border, rgba(255,255,255,0.15))';
  panel.style.borderRadius = '3px';
  panel.style.boxShadow = '0 2px 8px rgba(0,0,0,0.4)';
  panel.style.display = 'none';
  panel.style.whiteSpace = 'nowrap';

  let outsideClickHandler: OutsideClickHandler = null;
  function closePanel(): void {
    panel.style.display = 'none';
    if (outsideClickHandler) {
      document.removeEventListener('mousedown', outsideClickHandler);
      outsideClickHandler = null;
    }
  }
  function openPanel(): void {
    panel.style.display = 'block';
    setTimeout(function() {
      outsideClickHandler = function(ev: MouseEvent) {
        if (!wrap.contains(ev.target as Node)) closePanel();
      };
      document.addEventListener('mousedown', outsideClickHandler);
    }, 0);
  }

  btn.addEventListener('click', function(ev) {
    ev.stopPropagation();
    if (panel.style.display === 'none') openPanel(); else closePanel();
  });

  entries.forEach(function(entry) {
    const row = document.createElement('div');
    row.textContent = entry.longLabel;
    row.style.padding = '0.25em 0.6em';
    row.style.cursor = 'pointer';
    row.style.fontFamily = 'var(--vscode-font-family, sans-serif)';
    row.style.borderRadius = '2px';
    if (isActive(entry)) {
      row.style.background = 'rgba(13, 113, 199, 0.45)';
      row.style.color = '#fff';
    }
    row.addEventListener('mouseenter', function() {
      if (!isActive(entry)) row.style.background = 'rgba(255,255,255,0.06)';
    });
    row.addEventListener('mouseleave', function() {
      if (!isActive(entry)) row.style.background = '';
    });
    row.addEventListener('click', function(ev) {
      ev.stopPropagation();
      plan.domainName = entry.name;
      closePanel();
      onChange();
    });
    panel.appendChild(row);
  });

  wrap.appendChild(lbl);
  wrap.appendChild(btn);
  wrap.appendChild(panel);
  frag.appendChild(wrap);
  if (trailing) frag.appendChild(trailing);

  // Reset / save / save-as icons mirror the Inputs control,
  // grouped in a tight inline-flex span so they read as one
  // pair rather than picking up the toolbar's wider gap.
  if (hasDomainOverrides(ctx, plan)) {
    const actionGroup = document.createElement('span');
    actionGroup.style.display = 'inline-flex';
    actionGroup.style.gap = '2px';
    const resetBtn = makeActionButton(ctx, 'discard', 'Reset domain to source ranges');
    resetBtn.addEventListener('click', function(ev) {
      ev.stopPropagation();
      setDomainOverrideFor(ctx, plan, null);
      onChange();
    });
    actionGroup.appendChild(resetBtn);

    if (canPersistDomain(ctx, plan)) {
      const isSaveAs = (plan.domainName == null);
      const persistBtn = makeActionButton(ctx, 
        isSaveAs ? 'save-as' : 'save',
        isSaveAs
          ? 'Save as new cartprod domain binding'
          : 'Save range overrides into cartprod'
      );
      persistBtn.addEventListener('click', function(ev) {
        ev.stopPropagation();
        persistDomain(ctx, plan);
      });
      actionGroup.appendChild(persistBtn);
    }
    frag.appendChild(actionGroup);
  }

  return frag;
}

export { GRADIENT_BACKENDS };
// These worker backends report progress during a run.
export const SAMPLING_BACKENDS = ['mh', 'ram', 'slice', 'emcee', 'demcz', 'amis', 'smc', 'nested', 'elliptical-slice-sampler', ...GRADIENT_BACKENDS];

// Unified sampler / draw control for the plot toolbar. On a bayesupdate
// POSTERIOR (`isPosterior`) the sampler selector is live: IS (importance
// sampling), MH / RAM / slice / emcee (MCMC), AMIS, SMC, ESS — writing onto
// ctx.inferenceOpts. On a non-posterior (prior / tractable) plot there is no
// backend to choose (forward simulation), so the selector is blanked and
// disabled; the cog then exposes only the forward draw count + seed.
//
// The FORWARD draw count + seed (ctx.SAMPLE_COUNT / ctx.rootSeed) also drive
// the IS backend (its importance draws are the global forward draws), so the
// cog shows them for IS as well as for the blanked forward mode.
//
// Sampling is DEFERRED behind an explicit "Sample" button: editing the sampler
// dropdown or any gear knob only mutates ctx and flags the button dirty —
// nothing re-samples until the user clicks Sample, which calls onChange
// (clears the measure cache and re-renders → re-draws). The same button re-runs
// with unchanged settings, so it doubles as a re-draw/re-roll. The engine reads
// ctx.inferenceOpts / SAMPLE_COUNT / rootSeed via the matCtx — see
// engine-facade.getMeasure.
export function buildInferenceControl(ctx: Ctx, onChange: () => void, isPosterior: boolean = true): HTMLElement {
  ctx.closeInferenceSettings?.();
  const opts = ctx.inferenceOpts;
  const gradient = (backend: string) => GRADIENT_BACKENDS.includes(backend);
  // A gradient run starts at 1,000 retained draws without overwriting the
  // user's existing MH/ensemble count when they switch back.
  const drawCounts = ctx.inferenceDrawCounts ||= {
    legacy: gradient(opts.backend) ? 4000 : opts.draws,
    gradient: gradient(opts.backend) ? opts.draws : 1000,
  };
  const prefix = 'sampler-settings-' + (++settingsId);
  let fieldId = 0;

  // The row set + selector state key off the EFFECTIVE backend: the chosen
  // posterior backend, or the synthetic 'forward' mode on non-posterior plots.
  const logweighted = posteriorDerivation(ctx, ctx.currentPlotBindingName)?.kind === 'weighted';
  const available = (backend: string) => !logweighted || gradient(backend) || ['is', 'ram', 'amis'].includes(backend);
  function effectiveBackend(): string {
    if (!isPosterior) return 'forward';
    return available(opts.backend) ? opts.backend : '';
  }

  // `appliedSnapshot` records the config last committed via onChange, so
  // markDirty can tell a pending edit ("Sample ●", highlighted) from a clean
  // state ("Sample", used as a plain re-draw). Serialised over every knob,
  // including the forward draw count + seed (SAMPLE_COUNT / rootSeed).
  function snapshotOpts(): string {
    return JSON.stringify([opts.backend, opts.chains, opts.walkers, opts.warmup,
      opts.draws, opts.seed, opts.amisIters, opts.amisSamples,
      opts.smcParticles, opts.smcSteps, opts.smcCESS,
      opts.targetAcceptance, opts.maxTreeDepth, opts.metric, opts.initPositions,
      opts.energyErrorTarget, opts.particles, opts.iterations, opts.noise, opts.svgdStep,
      ctx.SAMPLE_COUNT, ctx.rootSeed]);
  }
  let appliedSnapshot = snapshotOpts();

  function styleControl(el: HTMLElement) {
    el.style.background = 'var(--vscode-dropdown-background, #3c3c3c)';
    el.style.color = 'var(--vscode-dropdown-foreground, #cccccc)';
    el.style.border = '1px solid var(--vscode-dropdown-border, #555)';
    el.style.padding = '1px 4px';
    el.style.fontSize = '1em';
    el.style.fontFamily = 'var(--vscode-font-family, sans-serif)';
    el.style.borderRadius = '2px';
    el.style.cursor = 'pointer';
    el.classList.add('viewer-control');
  }

  const wrap = document.createElement('span');
  wrap.style.position = 'relative';
  wrap.style.display = 'inline-flex';
  wrap.style.alignItems = 'center';
  wrap.style.gap = '0.3em';

  const lbl = document.createElement('label');
  lbl.textContent = 'Method:';
  lbl.style.color = 'var(--vscode-descriptionForeground, #767676)';

  const sel = document.createElement('select');
  sel.id = prefix + '-backend';
  sel.name = 'sampler';
  lbl.htmlFor = sel.id;
  const prompt = document.createElement('option');
  prompt.value = isPosterior ? '' : '__forward__';
  prompt.textContent = isPosterior ? 'Choose a sampler' : '—';
  prompt.disabled = isPosterior;
  sel.appendChild(prompt);
  for (const [v, t] of [['is', 'IS'], ['nuts', 'NUTS'], ['mala', 'MALA'], ['pathfinder', 'Pathfinder'], ['mclmc', 'MCLMC'], ['svgd', 'SVGD'], ['mh', 'MH'], ['ram', 'RAM'], ['slice', 'slice'], ['emcee', 'emcee'], ['demcz', 'DEMCz'], ['amis', 'AMIS'], ['smc', 'SMC'], ['nested', 'nested'], ['elliptical-slice-sampler', 'ESS']]) {
    if (!available(v)) continue;
    const o = document.createElement('option');
    o.value = v; o.textContent = t;
    sel.appendChild(o);
  }
  styleControl(sel);
  if (isPosterior) {
    sel.value = effectiveBackend();
    sel.title = 'Posterior inference backend. IS = importance sampling; '
      + 'NUTS = default gradient MCMC method; MALA = gradient MCMC; '
      + 'Pathfinder = Gaussian variational inference. '
      + 'MCLMC = microcanonical Langevin, approximate: it has no accept step, so the step size leaves a bias. '
      + 'At the default energy error target, variances can be off by about 2%; lower the target for tighter results. '
      + 'On the playground examples NUTS gives more effective samples (linear-regression: 897 against 215); '
      + 'MCLMC pays off on larger, smoother targets. Its one warmup estimate of the metric can miss the widest '
      + 'coordinates when coordinate scales differ by a factor of 1000 or more. '
      + 'SVGD starts from several Pathfinder fits and runs in coordinates whitened by them '
      + '(dense up to 200 coordinates, diagonal above). '
      + 'SVGD = Stein variational gradient descent, approximate: the plain form gives too little spread as the dimension grows; '
      + 'the noise form is closer, and its error shrinks with more particles and smaller steps. '
      + 'MH / RAM / slice / emcee / DEMCz run MCMC (DEMCz = differential-evolution ensemble, auto-adapts to covariance); AMIS = adaptive multiple importance sampling; '
      + 'SMC = sequential Monte Carlo (robust on funnels; reports evidence); '
      + 'IS / AMIS / SMC require a sampleable joint prior. '
      + 'nested = nested sampling (robust on multimodal posteriors; reports evidence logZ); '
      + 'ESS = elliptical slice sampling (uses a Gaussian reference; model priors need not be Gaussian).';
  } else {
    // Forward / tractable plots draw directly — no backend to pick. Blank +
    // disable the selector; the cog still exposes the forward draw count + seed.
    sel.value = prompt.value;
    sel.disabled = true;
    sel.style.opacity = '0.5';
    sel.style.cursor = 'default';
    sel.title = 'Prior / tractable plots draw directly (no sampler backend). '
      + 'Use the gear to set the forward draw count + seed.';
  }

  const gear = document.createElement('button');
  gear.type = 'button';
  gear.textContent = '⚙';
  gear.title = 'Sampler settings';
  gear.setAttribute('aria-label', 'Sampler settings');
  gear.setAttribute('aria-expanded', 'false');
  gear.setAttribute('aria-haspopup', 'dialog');
  gear.setAttribute('aria-controls', prefix);
  styleControl(gear);

  // Advanced popup. Position:fixed (not absolute) so it escapes the header's
  // `overflow: hidden` clip and renders above the graph canvas's stacking
  // context; coordinates are set from the gear button's rect on open.
  const panel = document.createElement('div');
  panel.id = prefix;
  panel.setAttribute('role', 'dialog');
  panel.setAttribute('aria-label', 'Sampler settings');
  panel.style.position = 'fixed';
  panel.style.zIndex = '9999';
  panel.style.padding = '0.5em';
  panel.style.background = 'var(--vscode-editorWidget-background, #252526)';
  panel.style.border = '1px solid var(--vscode-panel-border, rgba(255,255,255,0.15))';
  panel.style.borderRadius = '3px';
  panel.style.boxShadow = '0 2px 8px rgba(0,0,0,0.4)';
  panel.style.display = 'none';
  panel.style.fontSize = '0.9em';
  panel.style.minWidth = '12em';
  panel.style.maxWidth = 'calc(100vw - 16px)';
  panel.style.maxHeight = 'calc(100dvh - 16px)';
  panel.style.overflowY = 'auto';

  // Rows tagged with the backends they apply to, so the popup shows only the
  // knobs relevant to the current sampler (MCMC vs AMIS have different params).
  const rows: { el: HTMLElement; backends: string[] }[] = [];

  // One labelled number input row. `get` reads the current value, `set` writes
  // it back (empty string → null for the optional seed). `backends` lists which
  // samplers the row applies to. Returns the input so the caller can refresh it.
  function numRow(label: string, backends: string[], get: () => number | null, set: (v: number | null) => void,
                  opt?: { step?: number; min?: number; max?: number }): HTMLInputElement {
    const row = document.createElement('div');
    row.style.display = 'flex';
    row.style.justifyContent = 'space-between';
    row.style.alignItems = 'center';
    row.style.gap = '0.6em';
    row.style.margin = '0.15em 0';
    const rl = document.createElement('label');
    rl.textContent = label;
    rl.style.opacity = '0.7';
    const inp = document.createElement('input');
    inp.id = prefix + '-' + (++fieldId);
    inp.name = label;
    rl.htmlFor = inp.id;
    inp.type = 'number';
    inp.style.width = '5.5em';
    // Default integer step (counts); callers override for fractional knobs (the
    // spinner buttons then move by `step`, not to the nearest integer).
    inp.step = opt && opt.step != null ? String(opt.step) : '1';
    if (opt && opt.min != null) inp.min = String(opt.min);
    if (opt && opt.max != null) inp.max = String(opt.max);
    styleControl(inp);
    const cur = get();
    inp.value = cur == null ? '' : String(cur);
    inp.addEventListener('change', function () {
      const raw = inp.value.trim();
      set(raw === '' ? null : Number(raw));
      markDirty();
    });
    row.append(rl, inp);
    panel.appendChild(row);
    rows.push({ el: row, backends });
    return inp;
  }

  // One labelled `<select>` row (mirrors numRow's layout/tagging, styled like
  // the backend selector above). `options` is a list of [value, label] pairs.
  function selectRow(label: string, backends: string[], options: [string, string][],
                     get: () => string, set: (v: string) => void, title?: string): HTMLSelectElement {
    const row = document.createElement('div');
    row.style.display = 'flex';
    row.style.justifyContent = 'space-between';
    row.style.alignItems = 'center';
    row.style.gap = '0.6em';
    row.style.margin = '0.15em 0';
    const rl = document.createElement('label');
    rl.textContent = label;
    rl.style.opacity = '0.7';
    const rsel = document.createElement('select');
    rsel.id = prefix + '-' + (++fieldId);
    rsel.name = label;
    rl.htmlFor = rsel.id;
    for (const [v, t] of options) {
      const o = document.createElement('option');
      o.value = v; o.textContent = t;
      rsel.appendChild(o);
    }
    styleControl(rsel);
    rsel.value = get();
    if (title) rsel.title = title;
    rsel.addEventListener('change', function () {
      set(rsel.value);
      markDirty();
    });
    row.append(rl, rsel);
    panel.appendChild(row);
    rows.push({ el: row, backends });
    return rsel;
  }

  // The latent-count knob means "chains" for MH and "walkers" for emcee/DEMCz.
  const countRow = document.createElement('div');
  const countLabel = document.createElement('label');
  countLabel.style.opacity = '0.7';
  const countInput = document.createElement('input');
  countInput.id = prefix + '-count';
  countLabel.htmlFor = countInput.id;
  countInput.type = 'number';
  countInput.style.width = '5.5em';
  styleControl(countInput);
  countRow.style.display = 'flex';
  countRow.style.justifyContent = 'space-between';
  countRow.style.alignItems = 'center';
  countRow.style.gap = '0.6em';
  countRow.style.margin = '0.15em 0';
  countRow.append(countLabel, countInput);

  function refreshCountRow() {
    if (opts.backend === 'emcee' || opts.backend === 'demcz') {
      countLabel.textContent = 'walkers';
      countInput.name = 'walkers';
      countInput.value = opts.walkers == null ? '' : String(opts.walkers);
      countInput.placeholder = 'auto';
    } else {
      countLabel.textContent = 'chains';
      countInput.name = 'chains';
      countInput.value = String(opts.chains);
      countInput.placeholder = '';
    }
  }
  countInput.addEventListener('change', function () {
    const raw = countInput.value.trim();
    if (opts.backend === 'emcee' || opts.backend === 'demcz') opts.walkers = raw === '' ? null : Number(raw);
    else opts.chains = raw === '' ? 4 : Number(raw);
    markDirty();
  });

  const chainGradient = GRADIENT_BACKENDS.filter(b => b !== 'svgd');
  const drawsInput = numRow('draws', ['mh', 'ram', 'slice', 'emcee', 'demcz', 'elliptical-slice-sampler', ...chainGradient], function () { return opts.draws; }, function (v) { opts.draws = v == null ? 1000 : v; });
  drawsInput.title = 'Retained draws per chain after warmup. Pathfinder draws from its fitted Gaussian.';
  numRow('warmup', ['mh', 'ram', 'slice', 'emcee', 'demcz', 'elliptical-slice-sampler', 'nuts', 'mala', 'mclmc'], function () { return opts.warmup; }, function (v) { opts.warmup = v == null ? 1000 : v; });
  panel.appendChild(countRow);
  rows.push({ el: countRow, backends: ['mh', 'ram', 'slice', 'emcee', 'demcz', 'elliptical-slice-sampler', 'nuts', 'mala', 'mclmc'] });
  const energyInput = numRow('energy error target', ['mclmc'], () => opts.energyErrorTarget ?? 5e-4,
    v => { opts.energyErrorTarget = v ?? undefined; }, { step: 0.0001, min: 0 });
  energyInput.title = 'Target energy error variance per dimension. A smaller value gives smaller steps and less bias. Default 0.0005.';
  const particlesInput = numRow('particles', ['svgd'], () => opts.particles ?? null,
    v => { opts.particles = v ?? undefined; }, { min: 2 });
  const iterationsInput = numRow('iterations', ['svgd'], () => opts.iterations ?? null,
    v => { opts.iterations = v ?? undefined; }, { min: 1 });
  iterationsInput.title = 'Updates of each cloud. Two independent clouds run, and the result joins them.';
  iterationsInput.placeholder = '1000';
  particlesInput.placeholder = '100';
  particlesInput.title = 'Particles per cloud. Each iteration costs one gradient per particle and O(n²) kernel work, so the default stays at 100.';
  const svgdStepInput = numRow('step', ['svgd'], () => opts.svgdStep ?? null,
    v => { opts.svgdStep = v ?? undefined; }, { step: 0.05, min: 0 });
  selectRow('noise', ['svgd'], [['on', 'On (closer spread)'], ['off', 'Off (plain SVGD)']],
    () => opts.noise === false ? 'off' : 'on', v => { opts.noise = v === 'on'; },
    'The noise term makes SVGD a Langevin diffusion with kernel preconditioning. Plain SVGD gives too little spread as the dimension grows.');
  const acceptanceInput = numRow('target acceptance', ['nuts', 'mala'],
    () => opts.targetAcceptance ?? (opts.backend === 'mala' ? 0.57 : 0.80),
    v => { opts.targetAcceptance = v; }, { step: 0.01, min: 0.01, max: 0.99 });
  acceptanceInput.title = 'Leave blank to use 0.80 for NUTS or 0.57 for MALA.';
  numRow('maximum tree depth', ['nuts'], () => opts.maxTreeDepth ?? 10,
    v => { opts.maxTreeDepth = v ?? 10; }, { min: 1 });
  const metricInput = selectRow('metric', ['nuts', 'mala'],
    [['diagonal', 'Adaptive diagonal'], ['gradient', 'Position + gradient (NUTS)'],
      ['fisher', 'Poisson Fisher (NUTS)'], ['unit', 'Unit']],
    () => opts.metric ?? 'diagonal', v => { opts.metric = v as typeof opts.metric; },
    'Adaptive metrics use warmup positions or positions and gradients. Poisson Fisher uses independent counts to fix a dense metric at the first initial point, the model preset, or the origin in unconstrained coordinates.');

  const initialRow = document.createElement('div');
  initialRow.style.flexWrap = 'wrap';
  initialRow.style.gap = '0.4em';
  const initialLabel = document.createElement('label');
  initialLabel.textContent = 'initial values (JSON)';
  const initialInput = document.createElement('input');
  initialInput.id = prefix + '-initial';
  initialInput.name = 'initPositions';
  initialInput.type = 'text';
  initialInput.placeholder = 'automatic';
  initialInput.style.width = '13em';
  styleControl(initialInput);
  initialInput.value = opts.initPositions == null ? '' : JSON.stringify(opts.initPositions);
  initialLabel.htmlFor = initialInput.id;
  initialRow.append(initialLabel, initialInput);
  panel.appendChild(initialRow);
  rows.push({ el: initialRow, backends: chainGradient });
  const initialError = document.createElement('span');
  initialError.setAttribute('role', 'alert');
  initialError.hidden = true;
  initialError.style.flexBasis = '100%';
  initialRow.appendChild(initialError);
  let invalidInitialValues = false;
  initialInput.addEventListener('change', () => {
    try {
      const value = initialInput.value.trim() ? JSON.parse(initialInput.value) : null;
      if (value !== null && !Array.isArray(value)) throw new Error('Expected an array');
      opts.initPositions = value;
      invalidInitialValues = false;
      initialError.textContent = '';
      initialError.hidden = true;
    } catch (_) {
      invalidInitialValues = true;
      initialError.textContent = 'Enter a JSON array of initial values, or leave blank for automatic.';
      initialError.hidden = false;
    }
    markDirty();
  });
  numRow('iterations', ['amis'], function () { return opts.amisIters; }, function (v) { opts.amisIters = v == null ? 30 : v; });
  numRow('samples/iter', ['amis'], function () { return opts.amisSamples; }, function (v) { opts.amisSamples = v == null ? 300 : v; });
  numRow('particles', ['smc'], function () { return opts.smcParticles; }, function (v) { opts.smcParticles = v == null ? 2000 : v; });
  numRow('chain', ['smc'], function () { return opts.smcSteps; }, function (v) { opts.smcSteps = v == null ? 12 : v; });
  numRow('CESS ratio', ['smc'], function () { return opts.smcCESS; }, function (v) { opts.smcCESS = v == null ? 0.7 : v; },
    { step: 0.05, min: 0.05, max: 0.99 });
  numRow('live points', ['nested'], function () { return opts.nLive; }, function (v) { opts.nLive = v == null ? 400 : v; },
    { min: 2 });
  numRow('dlogz', ['nested'], function () { return opts.dlogz; }, function (v) { opts.dlogz = v == null ? 0.5 : v; },
    { step: 0.05, min: 0.01 });
  selectRow('region', ['nested'],
    [['off', 'region-free'], ['whitened', 'whitened'], ['identity', 'RadFriends'], ['cluster', 'cluster']],
    function () { return opts.regionMetric || 'off'; },
    function (v) { opts.regionMetric = v as 'off' | 'whitened' | 'identity' | 'cluster'; },
    'Constrained-draw region for nested sampling. region-free (default) is the most '
    + 'reliable for the evidence logZ; whitened = global MLFriends ellipsoid; '
    + 'RadFriends = raw-cube-metric balls; cluster = per-cluster local ellipsoids — '
    + 'fastest sampling, but trades away logZ accuracy (use for exploration, not evidence).');
  const seedInput = numRow('seed', ['mh', 'ram', 'slice', 'emcee', 'demcz', 'amis', 'smc', 'nested', 'elliptical-slice-sampler', ...GRADIENT_BACKENDS], function () { return opts.seed; }, function (v) { opts.seed = v; });
  seedInput.placeholder = String(ctx.rootSeed);
  seedInput.title = 'Leave blank to use the viewer seed.';
  // Forward draw count + seed — shown for IS (its importance draws ARE the
  // global forward draws) and for the blanked forward mode on non-posterior
  // plots. These write ctx.SAMPLE_COUNT / ctx.rootSeed, not opts.
  numRow('draws', ['is', 'forward'], function () { return ctx.SAMPLE_COUNT; },
    function (v) { ctx.SAMPLE_COUNT = v == null || v <= 0 ? ctx.SAMPLE_COUNT : v | 0; },
    { min: 1, step: 1000 });
  numRow('seed', ['is', 'forward'], function () { return ctx.rootSeed; },
    function (v) { ctx.rootSeed = v == null ? ctx.rootSeed : v | 0; });
  refreshCountRow();

  // Every mode now carries at least the draws + seed rows, so the gear is
  // always active. Show only the rows that apply to the effective backend
  // (the chosen posterior backend, or 'forward' on non-posterior plots).
  function refreshEnabled() {
    const eb = effectiveBackend();
    gear.disabled = !eb;
    gear.style.opacity = eb ? '1' : '0.5';
    gear.style.cursor = eb ? 'pointer' : 'default';
    for (const r of rows) r.el.style.display = r.backends.indexOf(eb) >= 0 ? 'flex' : 'none';
    acceptanceInput.value = String(opts.targetAcceptance ?? (opts.backend === 'mala' ? 0.57 : 0.80));
    acceptanceInput.placeholder = opts.backend === 'mala' ? '0.57' : '0.80';
    // MALA keeps its position-based adaptation when switching away from NUTS.
    if (opts.backend === 'mala' && (opts.metric === 'gradient' || opts.metric === 'fisher')) opts.metric = 'diagonal';
    metricInput.value = opts.metric ?? 'diagonal';
    metricInput.querySelectorAll<HTMLOptionElement>('option').forEach(option => {
      option.disabled = (option.value === 'gradient' || option.value === 'fisher') && opts.backend !== 'nuts';
    });
    svgdStepInput.placeholder = opts.noise === false ? '0.001' : '0.5';
    svgdStepInput.title = opts.noise === false
      ? 'Step of the authors\' adaptive rule, in coordinates whitened by the Pathfinder start. Default 0.001.'
      : 'Noise-form step in coordinates whitened by the Pathfinder start, where the target is near unit scale. Smaller steps give less bias and need more iterations. Default 0.5.';
    initialInput.title = opts.backend === 'pathfinder'
      ? 'One initial point in model coordinates, inside a JSON array.'
      : 'One initial point per logical chain, in model coordinates, inside a JSON array.';
  }

  let outside: ((ev: MouseEvent) => void) | null = null;
  function closePanel() {
    panel.style.display = 'none';
    gear.setAttribute('aria-expanded', 'false');
    if (outside) { document.removeEventListener('mousedown', outside); outside = null; }
  }
  ctx.closeInferenceSettings = closePanel;
  panel.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape') { ev.preventDefault(); ev.stopPropagation(); closePanel(); gear.focus(); }
  });
  wrap.addEventListener('focusout', (ev) => {
    if (ev.relatedTarget && !wrap.contains(ev.relatedTarget as Node)) closePanel();
  });
  gear.addEventListener('click', function () {
    if (gear.disabled) return;
    if (panel.style.display === 'none') {
      refreshCountRow();
      // Anchor the fixed popup under the gear's right edge (viewport coords).
      const r = gear.getBoundingClientRect();
      panel.style.top = (r.bottom + 4) + 'px';
      panel.style.right = Math.max(4, window.innerWidth - r.right) + 'px';
      panel.style.display = 'block';
      gear.setAttribute('aria-expanded', 'true');
      const bounds = panel.getBoundingClientRect();
      panel.style.top = Math.max(8, Math.min(r.bottom + 4, window.innerHeight - bounds.height - 8)) + 'px';
      const first = rows.find((row) => row.el.style.display !== 'none');
      first?.el.querySelector<HTMLInputElement | HTMLSelectElement>('input, select')?.focus();
      outside = function (ev: MouseEvent) {
        if (!wrap.contains(ev.target as Node)) closePanel();
      };
      document.addEventListener('mousedown', outside);
    } else {
      closePanel();
    }
  });

  sel.addEventListener('change', function () {
    const previousFamily = gradient(opts.backend) ? 'gradient' : 'legacy';
    drawCounts[previousFamily] = opts.draws;
    opts.backend = sel.value;
    opts.draws = drawCounts[gradient(opts.backend) ? 'gradient' : 'legacy'];
    drawsInput.value = String(opts.draws);
    ctx.inferenceError = null;
    errorNotice.textContent = '';
    refreshEnabled();
    refreshCountRow();
    markDirty();
  });

  // Explicit Sample / re-draw button. Highlighted ("Sample ●") whenever the
  // pending config differs from what was last drawn; a plain "Sample" otherwise
  // (still clickable, to re-run / re-roll with the current settings).
  const applyBtn = document.createElement('button');
  applyBtn.type = 'button';
  applyBtn.textContent = 'Sample';
  styleControl(applyBtn);
  applyBtn.style.fontWeight = '600';
  function refreshApply() {
    const backend = effectiveBackend();
    applyBtn.disabled = !backend || (gradient(backend) && invalidInitialValues);
    const dirty = snapshotOpts() !== appliedSnapshot;
    applyBtn.textContent = dirty ? 'Sample ●' : 'Sample';
    if (dirty) {
      applyBtn.style.background = 'var(--vscode-button-background, #0e639c)';
      applyBtn.style.color = 'var(--vscode-button-foreground, #ffffff)';
      applyBtn.style.borderColor = 'var(--vscode-button-background, #0e639c)';
      applyBtn.title = 'Apply the changed sampler settings and draw';
    } else {
      applyBtn.style.background = 'var(--vscode-dropdown-background, #3c3c3c)';
      applyBtn.style.color = 'var(--vscode-dropdown-foreground, #cccccc)';
      applyBtn.style.borderColor = 'var(--vscode-dropdown-border, #555)';
      applyBtn.title = backend ? 'Re-run the sampler with the current settings (re-draw)' : 'Choose a sampler first';
    }
  }
  function markDirty() { refreshApply(); }
  applyBtn.addEventListener('click', function () {
    if (applyBtn.disabled) return;
    closePanel();
    // A CLEAN click means "re-draw with the current settings". For the
    // deterministic forward PRNG (forward mode, and IS whose importance draws
    // are seeded by rootSeed) re-running the same seed reproduces the identical
    // sample — so bump rootSeed to actually re-roll. MCMC re-rolls natively
    // (fresh chain randomness), so leave its seed alone.
    const clean = snapshotOpts() === appliedSnapshot;
    if (clean && (!isPosterior || opts.backend === 'is')) {
      ctx.rootSeed = (ctx.rootSeed | 0) + 1;
    }
    onChange();
    appliedSnapshot = snapshotOpts();
    refreshApply();
  });

  refreshEnabled();
  refreshApply();
  const errorNotice = document.createElement('span');
  errorNotice.setAttribute('role', 'alert');
  errorNotice.style.whiteSpace = 'normal';
  const failure = ctx.inferenceError;
  if (failure?.backend === opts.backend) errorNotice.textContent = failure.message;
  wrap.append(lbl, sel, gear, applyBtn, errorNotice, panel);
  return wrap;
}
