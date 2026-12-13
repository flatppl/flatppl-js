// Each viewer shares the user's display choices across bindings and plot modes.
import type { Ctx, PlotLevels } from './types';
import { parseQuantiles, quantileSets, quickPlots } from './distribution-plots.js';

export function plotLevels(ctx: Ctx): PlotLevels {
  return ctx.plotLevels ??= { quantiles: [0.05, 0.5, 0.95], contours: [0.68, 0.95], quick: 'violin', full: false, bins: 128 };
}

export function levelControls(ctx: Ctx, mode: string, redraw: () => void) {
  const state = plotLevels(ctx);
  const pair = mode === 'scatter';
  const wrap = document.createElement('span');
  wrap.className = 'plot-options';
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = (pair ? 'Contours' : mode === 'correlations' ? 'Levels' : 'Quantiles') + ' ▾';
  button.setAttribute('aria-expanded', 'false');
  const panel = document.createElement('div');
  panel.className = 'plot-settings';
  panel.hidden = true;
  button.addEventListener('click', () => {
    panel.hidden = !panel.hidden;
    button.setAttribute('aria-expanded', String(!panel.hidden));
  });

  function choice(name: string, choices: Record<string, string>, value: string, host: HTMLElement = panel) {
    const select = document.createElement('select');
    select.setAttribute('aria-label', name);
    for (const [key, text] of Object.entries(choices)) {
      const o = document.createElement('option');
      o.value = key;
      o.textContent = text;
      select.appendChild(o);
    }
    select.value = value;
    host.appendChild(select);
    return select;
  }
  function field(key: 'quantiles' | 'contours') {
    const label = document.createElement('label');
    const contour = key === 'contours';
    const title = contour ? 'Contour masses' : 'Quantiles';
    label.textContent = title + ' ';
    const input = document.createElement('input');
    input.type = 'text';
    input.setAttribute('aria-label', title);
    input.value = state[key].join(', ');
    input.title = contour ? 'Probability inside each contour. Clear for points only.' : 'Quantiles from 0 to 1, separated by commas.';
    function apply() {
      const values = contour && !input.value.trim() ? [] : parseQuantiles(input.value);
      if (!values || (contour && values.some(q => q <= 0 || q >= 1))) {
        input.setCustomValidity(contour ? 'Enter masses strictly between 0 and 1.' : 'Enter quantiles from 0 to 1.');
        input.reportValidity();
        return;
      }
      input.setCustomValidity('');
      state[key] = values;
      input.value = values.join(', ');
      redraw();
    }
    input.addEventListener('input', () => input.setCustomValidity(''));
    input.addEventListener('change', apply);
    input.addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); input.blur(); } });
    label.appendChild(input);
    panel.appendChild(label);
    if (!contour) {
      const presets = choice('Quantile presets', quantileSets, '');
      presets.addEventListener('change', () => {
        if (!presets.value) return;
        input.value = presets.value;
        presets.value = '';
        apply();
      });
    }
  }
  if (mode === 'overview') {
    const quick = choice('Quick plot', quickPlots, state.quick);
    quick.addEventListener('change', () => { state.quick = quick.value as typeof state.quick; redraw(); });
  }
  if (mode === 'marginals') {
    const kind = choice('Marginal plot', { ...quickPlots, jitter: 'Jittered draws' }, state.marginal ?? state.quick, wrap);
    kind.addEventListener('change', () => { state.marginal = kind.value as typeof state.marginal; redraw(); });
  }
  wrap.append(button, panel);
  if (!pair) field('quantiles');
  if (pair || mode === 'correlations') field('contours');
  if (['marginals', 'correlations', 'density', 'overview', 'scatter'].includes(mode)) {
    const label = document.createElement('label');
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.checked = state.full;
    input.addEventListener('change', () => { state.full = input.checked; redraw(); });
    const title = document.createElement('span');
    title.textContent = ' Full range';
    label.append(input, title);
    panel.appendChild(label);
  }
  return wrap;
}
