// Axis preferences change display coordinates only. Bounds and statistics stay in model units.
import type { Ctx } from './types';
import { plotLevels } from './plot-levels.js';
import { formatScalar } from './util.js';

export const valueScales = {
  identity: { label: 'Linear', forward: (x: number) => x, inverse: (v: number) => v },
  log: { label: 'Log (base 10)', forward: Math.log10, inverse: (v: number) => 10 ** v },
  sqrt: { label: 'Square root', forward: Math.sqrt, inverse: (v: number) => v >= 0 ? v * v : NaN },
  symlog: { label: 'Symmetric log', forward: (x: number) => Math.sign(x) * Math.log1p(Math.abs(x)),
    inverse: (v: number) => Math.sign(v) * Math.expm1(Math.abs(v)) },
  logit: { label: 'Logit', forward: (x: number) => Math.log(x) - Math.log1p(-x),
    inverse: (v: number) => 1 / (1 + Math.exp(-v)) },
};

export type AxisOptions = { scale: keyof typeof valueScales; min?: number; max?: number; shared?: boolean };

export function axisOptions(ctx: Ctx, role: string, quantity = '', scale: AxisOptions['scale'] = 'identity'): AxisOptions {
  const axes = plotLevels(ctx).axes ??= {};
  const key = JSON.stringify([ctx.currentPlotBindingName, role, quantity]);
  return axes[key] ??= { scale };
}

export function axisLabel(options: AxisOptions) {
  const { inverse } = valueScales[options.scale];
  return (v: number) => {
    const x = inverse(v);
    return Number.isFinite(x) ? formatScalar(x) : '';
  };
}

export function axisLimits({ scale, min, max }: AxisOptions) {
  const { forward } = valueScales[scale];
  return { min: min == null ? undefined : forward(min), max: max == null ? undefined : forward(max) };
}

// Automatic padding can cross zero, even when the data are strictly positive.
// Restrict log axes to their positive support, without changing the sample.
export function axisRange(options: AxisOptions, lo: number, hi: number, data: ArrayLike<number>[]) {
  const { scale, min, max } = options;
  const { forward, inverse } = valueScales[scale];
  if (scale === 'log' && (lo <= 0 || hi <= 0)) {
    let first = Infinity, last = 0;
    for (const column of data) for (let i = 0; i < column.length; i++) {
      const x = column[i];
      if (x > 0) { first = Math.min(first, x); last = Math.max(last, x); }
    }
    if (!last) throw Error('No positive values for log scale. Choose Linear or Symmetric log under Axes.');
    if (lo <= 0) lo = first / 1.1 || first;
    if (hi <= lo) hi = last * 1.1;
  }
  lo = min ?? lo;
  hi = max ?? hi;
  if (!(hi > lo)) {
    if (max == null) hi = scale === 'log' ? lo * 10 : lo + (Math.abs(lo) || 1);
    else lo = scale === 'log' ? hi / 10 : hi - (Math.abs(hi) || 1);
  }
  const minCoord = forward(lo), maxCoord = forward(hi);
  // Let the chart clip a segment which crosses the log domain boundary.
  function edge(x: number) {
    const v = forward(x);
    return Number.isFinite(v) ? v : minCoord - (maxCoord - minCoord);
  }
  return { lo, hi, min: minCoord, max: maxCoord, forward, inverse, edge };
}

type Entry = [string, AxisOptions];
export type AxisMenu = ReturnType<typeof axisMenu>;

// A chart redraw leaves the editor mounted. The selected quantity in a matrix
// stays in view, and changing one bound never steals focus from the other.
export function axisMenu(redrawChart: () => void) {
  const element = document.createElement('span');
  element.className = 'plot-options';
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = 'Axes ▾';
  button.hidden = true;
  button.setAttribute('aria-expanded', 'false');
  const panel = document.createElement('div');
  panel.className = 'plot-settings plot-axes';
  panel.hidden = true;
  element.append(button, panel);
  let entries: Entry[] = [];
  let redraw: () => void;
  let mode: 'pair' | 'quantity' | 'interval' = 'pair';
  let selected = 0;
  function highlight() {
    button.classList.toggle('plot-axis-active', entries.some(([, a]) => a.scale !== 'identity' || a.min != null || a.max != null));
  }
  function editor([name, axis]: Entry) {
    const row = document.createElement('div');
    row.className = 'plot-axis-row';
    const scale = document.createElement('select');
    scale.setAttribute('aria-label', name + ' scale');
    for (const [key, s] of Object.entries(valueScales)) {
      if ((mode === 'interval' && name === 'Y') || (key !== 'sqrt' && key !== 'logit')) scale.add(new Option(s.label, key));
    }
    if (mode !== 'quantity') {
      const title = document.createElement('span');
      title.textContent = name;
      row.appendChild(title);
    }
    row.appendChild(scale);
    function bound(caption: string, key: string) {
      const label = document.createElement('label');
      const input = document.createElement('input');
      input.type = 'number';
      input.step = 'any';
      input.placeholder = 'Auto';
      input.setAttribute('aria-label', name + ' ' + key);
      input.addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); input.blur(); } });
      label.append(caption + ' ', input);
      row.appendChild(label);
      return input;
    }
    const min = bound('Min', 'minimum'), max = bound('Max', 'maximum');
    const reset = document.createElement('button');
    reset.type = 'button';
    reset.textContent = 'Reset';
    reset.setAttribute('aria-label', 'Reset ' + name + ' axis');
    const note = document.createElement('span');
    note.setAttribute('role', 'status');
    row.append(reset, note);
    function sync() {
      scale.value = axis.scale;
      min.value = String(axis.min ?? '');
      max.value = String(axis.max ?? '');
      note.classList.remove('plot-invalid');
      note.textContent = axis.scale === 'log' ? 'Positive values only' : '';
    }
    function apply() {
      const key = scale.value as AxisOptions['scale'];
      const low = min.value ? min.valueAsNumber : undefined;
      const high = max.value ? max.valueAsNumber : undefined;
      const valid = (x?: number) => x == null || Number.isFinite(valueScales[key].forward(x));
      note.classList.add('plot-invalid');
      if (!min.validity.valid || !max.validity.valid || !valid(low) || !valid(high)) {
        note.textContent = key === 'log' ? 'Log bounds must be positive.' : key === 'logit'
          ? 'Use bounds strictly between 0 and 1.' : 'Enter a valid bound for this scale.';
        return;
      }
      if (low != null && high != null && low >= high) {
        note.textContent = 'Min must be less than max.';
        return;
      }
      Object.assign(axis, { scale: key, min: low, max: high });
      sync();
      highlight();
      redraw();
    }
    for (const el of [scale, min, max]) el.addEventListener('change', apply);
    reset.addEventListener('click', () => {
      delete axis.shared;
      scale.value = 'identity';
      min.value = max.value = '';
      apply();
    });
    sync();
    return row;
  }
  function populate() {
    panel.replaceChildren();
    if (mode === 'quantity') {
      const pick = document.createElement('select');
      pick.setAttribute('aria-label', 'Axis quantity');
      entries.forEach(([label], i) => pick.add(new Option(label, String(i))));
      pick.selectedIndex = selected;
      pick.addEventListener('change', () => {
        selected = pick.selectedIndex;
        panel.lastElementChild!.replaceWith(editor(entries[selected]));
      });
      panel.append(pick, editor(entries[selected]));
    } else for (const entry of entries) panel.appendChild(editor(entry));
  }
  button.addEventListener('click', () => {
    panel.hidden = !panel.hidden;
    button.setAttribute('aria-expanded', String(!panel.hidden));
    if (!panel.hidden) populate();
  });
  function set(next: Entry[], kind: typeof mode = 'pair', onChange = redrawChart) {
    redraw = onChange;
    if (mode === kind && entries.length === next.length && entries.every(([, a], i) => a === next[i][1])) return;
    mode = kind;
    entries = next;
    button.hidden = !entries.length;
    if (button.hidden) { panel.hidden = true; button.setAttribute('aria-expanded', 'false'); }
    selected = 0;
    highlight();
    if (!panel.hidden) populate();
  }
  return { element, set };
}
