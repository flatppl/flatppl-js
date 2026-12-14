// @flatppl/viewer — preset + domain control popovers —
//
// buildPresetControl / buildDomainControl construct the
// codicon-buttoned popover UIs above the plot pane that let users
// override per-binding preset values / cartprod ranges, persist them
// to source, or reset to the source's declared values.

import { priorResult, priorSettings } from './prior-sampling.js';
import { fitButton } from './render-fit.js';
import type { Ctx } from './types';
import { computeAutoValues, hasDomainOverrides, hasOverrides, setDomainOverrideFor, setOverrideFor } from './overrides.js';
import { canPersistActive, canPersistDomain, persistActive, persistDomain } from './persist.js';
import { makeActionButton } from './render-frame.js';
import { defaultAcceptance, domainBoundsText, GRADIENT_BACKENDS, posteriorDerivation, presetValuesText } from './util.js';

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

// About 8,000 retained points for four chains, eight walkers or one fitted Gaussian.
export function samplerDefaults(backend: string): Ctx['inferenceOpts'] {
  const ensemble = backend === 'emcee' || backend === 'demcz';
  return {
    backend, chains: 4, walkers: null, warmup: 1000,
    draws: ensemble ? 1000 : backend === 'pathfinder' ? 8000 : 2000,
    seed: null, amisIters: 30, amisSamples: 300,
    smcParticles: 4800, smcSteps: 12, smcCESS: 0.7,
    nLive: 400, dlogz: 0.5, regionMetric: 'off',
    targetAcceptance: defaultAcceptance(backend),
    maxTreeDepth: 10, metric: backend === 'nuts' || backend === 'balls' ? 'auto' : backend === 'mala' ? 'dense' : 'diagonal', initPositions: null,
  };
}

// Round counts step by a thousand. Typing any other positive integer
// switches back to unit steps without a native step mismatch.
function drawSteps(input: HTMLInputElement) {
  function sync() {
    const n = Number(input.value);
    input.min = input.step = n >= 1000 && n % 1000 === 0 ? '1000' : '1';
  }
  input.addEventListener('input', sync);
  sync();
  return sync;
}

export function priorControls(ctx: Ctx) {
  const settings = priorSettings(ctx);
  const { draft, applied } = settings;
  const run = priorResult(ctx)?.priorRun;
  const wrap = document.createElement('span');
  wrap.className = 'plot-options';
  const panel = document.createElement('div');
  panel.className = 'plot-settings';
  panel.setAttribute('role', 'group');
  panel.setAttribute('aria-label', 'Prior settings');
  function button(text: string, title: string, click: () => void) {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = text;
    b.title = title;
    b.addEventListener('click', click);
    return b;
  }
  const toggle = button('Prior ▾', 'Draw presets and seed', () => expand(!settings.expanded));
  function expand(open: boolean) {
    settings.expanded = open;
    panel.hidden = !open;
    toggle.setAttribute('aria-expanded', String(open));
  }
  expand(settings.expanded);
  function number(title: string, value: number, min: number, max: number) {
    const input = document.createElement('input');
    input.type = 'number';
    input.setAttribute('aria-label', title);
    input.min = String(min);
    input.max = String(max);
    input.required = true;
    input.value = Number.isFinite(value) ? String(value) : '';
    input.addEventListener('input', refresh);
    input.addEventListener('keydown', e => {
      if (e.key === 'Enter' && !sample.disabled) sample.click();
    });
    return input;
  }
  const label = document.createElement('label');
  label.className = 'prior-count';
  const count = number('Draws', draft.count, 1, 2147483647);
  const syncSteps = drawSteps(count);
  label.append('Draws ', count);
  const sample = button('Sample', 'Replace the current draws', () => ctx.onPriorSample!(false));
  const add = button('+ Add', '', () => ctx.onPriorSample!(true));
  const mode = document.createElement('select');
  mode.setAttribute('aria-label', 'Seed mode');
  for (const [value, text] of [['fixed', 'Fixed seed'], ['fresh', 'Fresh seed']]) {
    const option = document.createElement('option');
    option.value = value;
    option.textContent = text;
    mode.appendChild(option);
  }
  mode.value = draft.fresh ? 'fresh' : 'fixed';
  mode.addEventListener('change', refresh);
  const seed = number('Prior seed', draft.seed, -2147483648, 4294967295);
  seed.className = 'prior-seed';
  for (const n of [1000, 10000, 50000, 100000]) {
    const preset = button(n / 1000 + 'k', 'Set draws to ' + n, () => {
      count.value = String(n);
      syncSteps();
      refresh();
    });
    panel.appendChild(preset);
  }
  panel.append(mode, seed);
  wrap.append(toggle, label, sample);
  if (run?.appendable) wrap.append(add);
  wrap.append(panel);
  function refresh() {
    draft.fresh = mode.value === 'fresh';
    seed.hidden = draft.fresh;
    draft.count = count.value ? Number(count.value) : NaN;
    draft.seed = seed.value ? Number(seed.value) : NaN;
    const validSeed = Number.isInteger(draft.seed) && draft.seed >= Number(seed.min) && draft.seed <= Number(seed.max);
    const seedChanged = draft.fresh !== applied.fresh || (!draft.fresh && draft.seed !== applied.seed);
    sample.disabled = !Number.isInteger(draft.count) || draft.count <= 0 || draft.count > Number(count.max)
      || (!draft.fresh && !validSeed);
    sample.textContent = draft.count !== applied.count || seedChanged ? 'Sample ●' : 'Sample';
    add.disabled = sample.disabled || seedChanged || draft.count + (run?.total ?? 0) > Number(count.max);
    add.title = seedChanged ? 'Sample with the new seed first'
      : 'Add ' + draft.count + ' draws to this run using the next independent stream';
  }
  refresh();
  return wrap;
}

// Ordinary priors own their settings. The posterior and comparison menus
// share the backend selector. Applied kernels keep their existing controls.
export function buildInferenceControl(ctx: Ctx, onChange: () => void, isPosterior: boolean = true,
  placement: 'popover' | 'inline' = 'popover'): HTMLElement {
  const inline = placement === 'inline';
  ctx.closeInferenceSettings?.();
  if (!isPosterior && ctx.onPriorSample && ctx.currentPlotPlan?.mode === 'samples') return priorControls(ctx);
  let opts = ctx.inferenceOpts;
  const settings = ctx.inferenceByBackend ||= new Map();
  const refreshFields: (() => void)[] = [];
  const gradient = (backend: string) => GRADIENT_BACKENDS.includes(backend);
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
    return JSON.stringify([opts, ctx.SAMPLE_COUNT, ctx.rootSeed]);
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
  const families: Record<string, string[][]> = {
    'Gradient MCMC': [['nuts', 'NUTS'], ['mala', 'MALA'], ['balls', 'BaLLS'], ['mclmc', 'MCLMC']],
    'Gradient-free MCMC': [['mh', 'MH'], ['ram', 'RAM'], ['slice', 'slice'],
      ['elliptical-slice-sampler', 'ESS'], ['emcee', 'emcee'], ['demcz', 'DEMCz']],
    'Importance and population sampling': [['is', 'IS'], ['amis', 'AMIS'], ['smc', 'SMC'], ['nested', 'nested']],
    'Posterior approximations': [['laplace', 'Laplace'], ['nested-laplace', 'Nested Laplace'], ['inla', 'INLA'],
      ['pathfinder', 'Pathfinder'], ['mgvi', 'MGVI'], ['geovi', 'geoVI'], ['svgd', 'SVGD']],
  };
  for (const [family, methods] of Object.entries(families)) {
    const group = document.createElement('optgroup');
    group.label = family;
    for (const [value, label] of methods) {
      if (!available(value)) continue;
      const option = document.createElement('option');
      option.value = value;
      option.textContent = label;
      group.appendChild(option);
    }
    if (group.children.length) sel.appendChild(group);
  }
  styleControl(sel);
  if (isPosterior) {
    sel.value = effectiveBackend();
    sel.title = 'Posterior inference backend. IS = importance sampling; '
      + 'NUTS = default gradient MCMC method; MALA = gradient MCMC; '
      + 'BaLLS = Ball-augmented Local Linearisation Sampler. Gradients guide candidates on one ellipsoid or along a path of linked balls. '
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
  panel.style.boxSizing = 'border-box';
  panel.style.overflowY = 'auto';

  // Rows tagged with the backends they apply to, so the popup shows only the
  // knobs relevant to the current sampler (MCMC vs AMIS have different params).
  const rows: { el: HTMLElement; backends: string[] }[] = [];

  // One labelled number input row. `get` reads the current value, `set` writes
  // it back (empty string → null for the optional seed). `backends` lists which
  // samplers the row applies to. Returns the input so the caller can refresh it.
  function numRow(label: string, backends: string[], get: () => number | null, set: (v: number | null) => void,
                  opt?: { step?: number | 'any'; min?: number; max?: number }): HTMLInputElement {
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
    inp.style.width = '7.5em';
    // Default integer step (counts); callers override for fractional knobs (the
    // spinner buttons then move by `step`, not to the nearest integer).
    inp.step = opt && opt.step != null ? String(opt.step) : '1';
    if (opt && opt.min != null) inp.min = String(opt.min);
    if (opt && opt.max != null) inp.max = String(opt.max);
    styleControl(inp);
    const refresh = () => { inp.value = String(get() ?? ''); };
    refresh();
    refreshFields.push(refresh);
    inp.addEventListener('change', function () {
      const raw = inp.value.trim();
      set(raw === '' ? null : Number(raw));
      if (!raw) refresh();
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
    refreshFields.push(() => { rsel.value = get(); });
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
  const drawsInput = numRow('draws', ['mh', 'ram', 'slice', 'emcee', 'demcz', 'elliptical-slice-sampler', ...chainGradient], function () { return opts.draws; }, function (v) { opts.draws = v ?? samplerDefaults(opts.backend).draws; });
  drawsInput.title = 'Retained draws per chain or walker after warmup. Variational methods draw from a single fit.';
  const chains = ['mh', 'ram', 'slice', 'emcee', 'demcz', 'elliptical-slice-sampler', 'nuts', 'mala', 'balls', 'mclmc'];
  numRow('warmup', chains, function () { return opts.warmup; }, function (v) { opts.warmup = v == null ? 1000 : v; });
  panel.appendChild(countRow);
  rows.push({ el: countRow, backends: chains });
  const integrators: [string, string][] = [['leapfrog', 'Leapfrog'], ['minimal-norm', 'McLachlan'],
    ['yoshida', 'Yoshida'], ['omelyan', 'Omelyan']];
  const costs = 'Each step uses 1, 2, 3 or 5 gradients for Leapfrog, McLachlan, Yoshida or Omelyan.';
  selectRow('integrator', ['nuts'], integrators, () => opts.integrator ?? 'leapfrog',
    v => { opts.integrator = v as typeof opts.integrator; }, costs);
  selectRow('integrator', ['mclmc'], integrators, () => opts.mclmcIntegrator ?? 'minimal-norm',
    v => { opts.mclmcIntegrator = v as typeof opts.mclmcIntegrator; }, costs).name = 'mclmcIntegrator';
  selectRow('metric', ['mclmc'], [['diagonal', 'Adaptive diagonal'], ['unit', 'Unit']],
    () => opts.mclmcMetric ?? 'diagonal', v => { opts.mclmcMetric = v as typeof opts.mclmcMetric; }).name = 'mclmcMetric';
  const positive = { step: 'any' as const, min: 0 };
  numRow('candidates', ['balls'], () => opts.candidates ?? 2,
    v => { opts.candidates = v ?? undefined; }, { min: 1 }).title =
    'New points per step. BaLLS also includes the current point when it draws the next state.';
  const radius = numRow('RMS radius', ['balls'], () => opts.radius ?? null,
    v => { opts.radius = v ?? undefined; }, positive);
  radius.placeholder = 'adaptive';
  radius.title = 'Root mean square radius in whitened coordinates. Leave blank to tune it during warmup. A fixed radius selects single-ball steps.';
  numRow('fixed step size', ['mclmc'], () => opts.mclmcStep ?? null,
    v => { opts.mclmcStep = v ?? undefined; }, positive).placeholder = 'adaptive';
  numRow('decoherence length', ['mclmc'], () => opts.momentumDecay ?? null,
    v => { opts.momentumDecay = v ?? undefined; }, positive).placeholder = 'adaptive';
  const energyInput = numRow('energy error target', ['mclmc'], () => opts.energyErrorTarget ?? 5e-4,
    v => { opts.energyErrorTarget = v ?? undefined; }, { step: 0.0001, min: 0 });
  energyInput.title = 'Target energy error variance per dimension. A smaller value gives smaller steps and less bias. Default 0.0005.';
  selectRow('metric', ['mgvi'], [['fisher', 'Prior Fisher'], ['lbfgs', 'L-BFGS (approximate)']],
    () => opts.mgviMetric ?? 'fisher', v => { opts.mgviMetric = v as typeof opts.mgviMetric; refreshEnabled(); },
    'Prior Fisher needs a known prior transform and likelihood. L-BFGS estimates curvature from posterior gradients in free coordinates.').name = 'mgviMetric';
  selectRow('if inverse fails', ['geovi'], [['stop', 'Stop (strict)'], ['linear', 'Use MGVI (hybrid)']],
    () => opts.linearFallback ? 'linear' : 'stop', v => { opts.linearFallback = v === 'linear'; },
    'The hybrid uses the linear MGVI step for the same noise when a nonlinear solve fails. The result shows how often this happens.');
  selectRow('importance correction', ['mgvi', 'geovi', 'pathfinder'],
    [['off', 'Off'], ['on', ctx.CONFIG?.retainDraws ? 'Gaussian weighting' : 'Gaussian resampling']],
    () => opts.importance ? 'on' : 'off', v => { opts.importance = v === 'on'; },
    (ctx.CONFIG?.retainDraws ? 'Keep fresh Gaussian draws with their importance weights.'
      : 'Score fresh Gaussian draws and resample them by their importance weights.')
      + ' For geoVI the Gaussian uses the fitted center and final metric.');
  const variational = ['mgvi', 'geovi'];
  numRow('max updates', variational, () => opts.mgviSteps ?? 12,
    v => { opts.mgviSteps = v ?? undefined; }, { min: 1 });
  numRow('shift tolerance', variational, () => opts.meanTolerance ?? 0.1,
    v => { opts.meanTolerance = v ?? undefined; }, positive).title =
    'Stop after two successive RMS shifts below this many posterior standard deviations. Zero disables early stopping.';
  numRow('residual pairs', variational, () => opts.residualPairs ?? 4,
    v => { opts.residualPairs = v ?? undefined; }, { min: 1 }).title = 'Each pair uses opposite Gaussian noise. The number of pairs doubles after six updates.';
  numRow('mean steps per update', variational, () => opts.meanSteps ?? 8,
    v => { opts.meanSteps = v ?? undefined; }, { min: 1 });
  const mgviSolver = selectRow('solver', variational, [['auto', 'Automatic'], ['dense', 'Dense Cholesky'], ['cg', 'Conjugate gradient']],
    () => opts.solver ?? 'auto', v => { opts.solver = v as typeof opts.solver; refreshEnabled(); },
    'Automatic uses matrix products for large models. Each draw then needs a conjugate gradient solve.');
  const cgControls = [
    numRow('CG relative tolerance', variational, () => opts.cgTolerance ?? 1e-6,
      v => { opts.cgTolerance = v ?? undefined; }, positive),
    numRow('CG step limit', variational, () => opts.cgSteps ?? 200,
      v => { opts.cgSteps = v ?? undefined; }, { min: 1 }),
  ];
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
  const bandwidth = numRow('kernel bandwidth', ['svgd'], () => opts.bandwidth ?? null,
    v => { opts.bandwidth = v ?? undefined; }, positive);
  bandwidth.placeholder = 'median';
  bandwidth.title = 'Fixed denominator h in exp(−‖x − y‖² / h), in whitened coordinates. Leave blank for the median heuristic.';
  numRow('initial paths', ['svgd'], () => opts.svgdPaths ?? 8,
    v => { opts.svgdPaths = v ?? undefined; }, { min: 1 }).title = 'Independent Pathfinder fits per cloud.';
  selectRow('noise', ['svgd'], [['on', 'On (closer spread)'], ['off', 'Off (plain SVGD)']],
    () => opts.noise === false ? 'off' : 'on', v => { opts.noise = v === 'on'; },
    'The noise term makes SVGD a Langevin diffusion with kernel preconditioning. Plain SVGD gives too little spread as the dimension grows.');
  const acceptanceInput = numRow('target acceptance', ['nuts', 'mala'],
    () => opts.targetAcceptance ?? defaultAcceptance(opts.backend),
    v => { opts.targetAcceptance = v ?? defaultAcceptance(opts.backend); }, { step: 0.01, min: 0.01, max: 0.99 });
  acceptanceInput.title = 'Leave blank to use 0.90 for NUTS or 0.70 for MALA.';
  const initialStep = numRow('initial step size', ['nuts', 'mala'], () => opts.stepSize ?? null,
    v => { opts.stepSize = v ?? undefined; }, positive);
  initialStep.placeholder = 'automatic';
  initialStep.title = 'Warmup tunes this value. Set warmup to zero to use a fixed step size.';
  numRow('maximum tree depth', ['nuts'], () => opts.maxTreeDepth ?? 10,
    v => { opts.maxTreeDepth = v ?? 10; }, { min: 1 });
  numRow('divergence threshold', ['nuts', 'mala'], () => opts.maxEnergyError ?? 1000,
    v => { opts.maxEnergyError = v ?? undefined; }, positive).title = 'Maximum increase in Hamiltonian energy before a step is marked divergent.';
  const metricInput = selectRow('metric', ['nuts', 'mala', 'balls'],
    [['auto', 'Automatic'], ['diagonal', 'Adaptive diagonal'], ['dense', 'Adaptive dense'],
      ['fixed', 'Fixed inverse mass'],
      ['pathfinder', 'Pathfinder'], ['gradient', 'Position + gradient (NUTS)'],
      ['priorFisher', 'Fisher in prior coordinates'], ['fisher', 'Poisson Fisher'], ['unit', 'Unit']],
    () => opts.metric ?? 'diagonal', v => { opts.metric = v as typeof opts.metric; refreshEnabled(); },
    'Automatic learns a dense metric for 2–32 free coordinates. Above 32, NUTS uses a diagonal metric and BaLLS can learn a few stiff directions during warmup. Pathfinder fits a starting point and fixed covariance per chain. Fisher in prior coordinates uses the likelihood information after mapping the prior to a standard Normal. Poisson Fisher uses independent counts in the usual unconstrained coordinates.');

  const jsonInputs: { row: HTMLElement; error: HTMLElement }[] = [];
  function jsonRow(label: string, name: 'initPositions' | 'inverseMetric' | 'essMean' | 'essCovariance' | 'proposalCovariance',
                   backends: string[], title: string) {
    const row = document.createElement('div');
    row.style.flexWrap = 'wrap';
    row.style.justifyContent = 'space-between';
    row.style.alignItems = 'center';
    row.style.gap = '0.4em';
    row.style.margin = '0.15em 0';
    const caption = document.createElement('label');
    caption.textContent = label;
    caption.style.opacity = '0.7';
    const input = document.createElement('input');
    input.id = prefix + '-' + name;
    input.name = name;
    input.type = 'text';
    input.placeholder = 'automatic';
    input.title = title;
    input.style.width = '13em';
    styleControl(input);
    caption.htmlFor = input.id;
    const error = document.createElement('span');
    error.setAttribute('role', 'alert');
    error.hidden = true;
    error.style.flexBasis = '100%';
    row.append(caption, input, error);
    panel.appendChild(row);
    rows.push({ el: row, backends });
    jsonInputs.push({ row, error });
    const refresh = () => {
      input.value = opts[name] == null ? '' : JSON.stringify(opts[name]);
      error.hidden = true;
    };
    refresh();
    refreshFields.push(refresh);
    input.addEventListener('change', () => {
      try {
        const value = input.value.trim() ? JSON.parse(input.value) : null;
        if (value !== null && !Array.isArray(value)) throw new Error('Expected an array');
        opts[name] = value;
        error.hidden = true;
        error.textContent = '';
      } catch {
        error.textContent = 'Enter a JSON array or leave blank.';
        error.hidden = false;
      }
      markDirty();
    });
    return { row, input };
  }
  const covarianceHint = 'Enter a variance vector [1,2] or covariance matrix [[1,0.5],[0.5,2]] in unconstrained coordinate order.';
  const mass = jsonRow('inverse mass (JSON)', 'inverseMetric', ['nuts', 'mala', 'balls'], covarianceHint);
  const initialInput = jsonRow('initial values (JSON)', 'initPositions', chainGradient, '').input;
  const pathControls = [
    numRow('maximum iterations', ['laplace', 'nested-laplace', 'inla', 'pathfinder'], () => opts.maxIterations ?? (opts.backend === 'pathfinder' ? 1000 : 500),
      v => { opts.maxIterations = v ?? undefined; }, { min: 1 }),
    numRow('L-BFGS history', ['pathfinder'], () => opts.historySize ?? 6,
      v => { opts.historySize = v ?? undefined; }, { min: 1 }),
    numRow('ELBO draws', ['pathfinder'], () => opts.elboDraws ?? 25,
      v => { opts.elboDraws = v ?? undefined; }, { min: 1 }),
  ];
  pathControls[2].title = 'Draws used to compare Gaussian fits at each Pathfinder iteration.';
  const walks = ['mh', 'ram'];
  numRow('proposal scale', walks, () => opts.proposalScale ?? null,
    v => { opts.proposalScale = v ?? undefined; }, positive).placeholder = 'automatic';
  numRow('proposal acceptance', walks, () => opts.proposalAcceptance ?? null,
    v => { opts.proposalAcceptance = v ?? undefined; }, { step: 0.01, min: 0.01, max: 0.99 }).placeholder = 'automatic';
  jsonRow('initial covariance (JSON)', 'proposalCovariance', walks, covarianceHint);
  const ellipse = ['elliptical-slice-sampler'];
  numRow('shrink limit', ellipse, () => opts.essMaxShrink ?? 50,
    v => { opts.essMaxShrink = v ?? undefined; }, { min: 1 });
  jsonRow('reference mean (JSON)', 'essMean', ellipse, 'Fixed Gaussian reference in unconstrained coordinates. Supplying only a mean uses unit covariance.');
  jsonRow('reference covariance (JSON)', 'essCovariance', ellipse, covarianceHint + ' Supplying only a covariance uses mean zero.');
  numRow('iterations', ['amis'], function () { return opts.amisIters; }, function (v) { opts.amisIters = v == null ? 30 : v; });
  numRow('samples/iter', ['amis'], function () { return opts.amisSamples; }, function (v) { opts.amisSamples = v == null ? 300 : v; });
  numRow('particles', ['smc'], function () { return opts.smcParticles; }, function (v) { opts.smcParticles = v ?? samplerDefaults('smc').smcParticles; });
  selectRow('resampling', ['smc'], [['systematic', 'Systematic'], ['stratified', 'Stratified'],
    ['multinomial', 'Multinomial'], ['residual', 'Residual']], () => opts.smcResampling ?? 'systematic',
    v => { opts.smcResampling = v as typeof opts.smcResampling; });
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
  const axis = numRow('integration axis', ['nested-laplace'], () => opts.laplaceAxis ?? null,
    v => { opts.laplaceAxis = v ?? undefined; }, { min: 1 });
  axis.placeholder = 'Auto';
  axis.title = 'Enter a free coordinate starting at 1. Auto chooses the bounded coordinate with the least local curvature, or the first if none have bounds.';
  selectRow('curvature', ['inla'], [['auto', 'Auto'], ['observed', 'Observed'], ['poisson', 'Fixed Poisson Fisher']],
    () => opts.inlaCurvature ?? 'auto', v => { opts.inlaCurvature = v as typeof opts.inlaCurvature; },
    'Auto uses fixed Poisson Fisher when available above 32 free Gaussian coordinates. Otherwise it refits the field at each point.');
  const seedInput = numRow('seed', ['mh', 'ram', 'slice', 'emcee', 'demcz', 'amis', 'smc', 'nested', 'elliptical-slice-sampler', ...GRADIENT_BACKENDS], function () { return opts.seed; }, function (v) { opts.seed = v; });
  seedInput.placeholder = String(ctx.rootSeed);
  seedInput.title = 'Leave blank to use the viewer seed.';
  // Importance sampling and applied kernels use the host's forward defaults.
  const forwardCount = numRow('draws', ['is', 'forward'], function () { return ctx.SAMPLE_COUNT; },
    function (v) { ctx.SAMPLE_COUNT = v == null || v <= 0 ? ctx.SAMPLE_COUNT : v | 0; },
    { min: 1 });
  refreshFields.push(drawSteps(forwardCount));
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
    acceptanceInput.placeholder = defaultAcceptance(opts.backend)?.toFixed(2) ?? '';
    const usesMass = eb === 'nuts' || eb === 'mala' || eb === 'balls';
    if (usesMass && ['auto', 'unit', 'fisher', 'priorFisher', 'pathfinder'].includes(metricInput.value)) mass.row.style.display = 'none';
    if (eb === 'mgvi' && opts.mgviMetric === 'lbfgs') (mgviSolver.parentNode as HTMLElement).style.display = 'none';
    if (variational.includes(eb) && (opts.solver === 'dense' || (eb === 'mgvi' && opts.mgviMetric === 'lbfgs'))) {
      for (const control of cgControls) (control.parentNode as HTMLElement).style.display = 'none';
    }
    mass.input.placeholder = opts.metric === 'fixed' ? 'required' : 'automatic';
    mass.input.title = opts.metric === 'fixed' ? covarianceHint + ' This value stays fixed during warmup.'
      : (opts.metric === 'dense' ? covarianceHint : 'Enter a variance vector [1,2] in unconstrained coordinate order.')
        + ' Warmup updates these starting values.';
    if (usesMass && opts.metric === 'pathfinder') {
      for (const control of pathControls) (control.parentNode as HTMLElement).style.display = 'flex';
    }
    metricInput.querySelectorAll<HTMLOptionElement>('option').forEach(option => {
      option.disabled = option.value === 'gradient' ? eb !== 'nuts'
        : ['auto', 'fisher', 'priorFisher'].includes(option.value) && eb !== 'nuts' && eb !== 'balls';
    });
    svgdStepInput.placeholder = opts.noise === false ? '0.001' : '0.5';
    svgdStepInput.title = opts.noise === false
      ? 'Step of the authors\' adaptive rule, in coordinates whitened by the Pathfinder start. Default 0.001.'
      : 'Noise-form step in coordinates whitened by the Pathfinder start, where the target is near unit scale. Smaller steps give less bias and need more iterations. Default 0.5.';
    initialInput.title = ['laplace', 'nested-laplace', 'inla', 'pathfinder'].includes(opts.backend) || variational.includes(opts.backend)
      ? 'One initial point in model coordinates, inside a JSON array.'
      : 'One initial point per logical chain, in model coordinates, inside a JSON array.';
    if (panel.style.display !== 'none') placePanel();
  }

  function placePanel() {
    const r = gear.getBoundingClientRect();
    const gap = 4, margin = 8;
    const above = r.top - gap - margin;
    const below = window.innerHeight - r.bottom - gap - margin;
    panel.style.right = Math.max(gap, window.innerWidth - r.right) + 'px';
    panel.style.maxHeight = '';
    const up = above > below && panel.getBoundingClientRect().height > below;
    panel.style.top = up ? '' : (r.bottom + gap) + 'px';
    panel.style.bottom = up ? (window.innerHeight - r.top + gap) + 'px' : '';
    panel.style.maxHeight = Math.max(0, up ? above : below) + 'px';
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
    if (!inline && ev.relatedTarget && !wrap.contains(ev.relatedTarget as Node)) closePanel();
  });
  gear.addEventListener('click', function () {
    if (gear.disabled) return;
    if (panel.style.display === 'none') {
      refreshCountRow();
      panel.style.display = 'block';
      gear.setAttribute('aria-expanded', 'true');
      if (inline) return;
      placePanel();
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
    settings.set(opts.backend, opts);
    opts = settings.get(sel.value) ?? samplerDefaults(sel.value);
    ctx.inferenceOpts = opts;
    for (const refresh of refreshFields) refresh();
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
    applyBtn.disabled = !backend || jsonInputs.some(({ row, error }) => row.style.display !== 'none' && !error.hidden)
      || (mass.row.style.display !== 'none' && opts.metric === 'fixed' && !opts.inverseMetric);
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
  wrap.append(lbl, sel, gear, applyBtn);
  // A comparison keeps each model's settings inside its own card.
  if (inline) {
    panel.removeAttribute('role');
    gear.removeAttribute('aria-haspopup');
    panel.className = 'cp-native-settings';
    applyBtn.dataset.sample = 'true';
  } else if (isPosterior) wrap.appendChild(fitButton(ctx));
  wrap.append(errorNotice, panel);
  return wrap;
}
