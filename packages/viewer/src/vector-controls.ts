import { showPopover } from './show-popover.js';
import type { VectorDisplay } from './types';

export function curveControls(names: string[], selected: string[], onChange: () => void): HTMLElement {
  const { control, button, panel } = showPopover('Curves', 'Choose curves to plot on the same axes');
  const updateLabel = () => { button.textContent = 'Curves (' + selected.length + ') ▾'; };
  updateLabel();
  panel.style.maxHeight = 'min(20em, calc(100dvh - 8px))';
  panel.style.maxWidth = 'calc(100vw - 8px)';
  panel.style.overflow = 'auto';
  for (const name of names) {
    const label = document.createElement('label');
    label.style.display = 'block';
    const check = document.createElement('input');
    check.type = 'checkbox';
    check.checked = selected.includes(name);
    check.addEventListener('change', () => {
      if (check.checked) selected.push(name);
      else selected.splice(selected.indexOf(name), 1);
      updateLabel();
      onChange();
    });
    label.append(check, ' ' + name);
    panel.appendChild(label);
  }
  return control;
}

/** Native popover keeps the controls accessible in a short plot panel. */
export function vectorControls(options: VectorDisplay, onChange: () => void): HTMLElement {
  const { control, panel } = showPopover('Vector plot settings', 'Choose lines and bands');
  function row() {
    const el = document.createElement('div');
    Object.assign(el.style, { display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '0.7em', padding: '0.2em 0' });
    panel.appendChild(el);
    return el;
  }
  function checkbox(key: 'median' | 'mean' | 'interval' | 'deviation', text: string, field?: HTMLInputElement, unit = '') {
    const el = row();
    const label = document.createElement('label');
    const check = document.createElement('input');
    check.type = 'checkbox';
    check.checked = options[key];
    if (key === 'deviation') check.setAttribute('aria-label', 'Standard deviation band');
    check.addEventListener('change', () => {
      options[key] = check.checked;
      if (field) field.disabled = !check.checked;
      onChange();
    });
    label.append(check, ' ' + text);
    el.appendChild(label);
    if (field) {
      field.disabled = !check.checked;
      const value = document.createElement('span');
      value.append(field, ' ' + unit);
      el.appendChild(value);
    }
  }
  function number(key: 'multiplier', label: string) {
    const input = document.createElement('input');
    input.type = 'number';
    input.required = true;
    input.step = 'any';
    input.min = '0';
    input.style.width = '5em';
    input.value = String(options[key]);
    input.setAttribute('aria-label', label);
    input.title = label;
    input.addEventListener('change', () => {
      if (input.validity.valid) {
        options[key] = input.valueAsNumber;
        onChange();
      } else {
        input.reportValidity();
        input.value = String(options[key]);
      }
    });
    return input;
  }
  const style = document.createElement('label');
  const kind = document.createElement('select');
  for (const [key, title] of Object.entries({ auto: 'Auto', points: 'Points and intervals', band: 'Lines and bands' })) {
    kind.add(new Option(title, key));
  }
  kind.value = options.style;
  kind.addEventListener('change', () => {
    options.style = kind.value as VectorDisplay['style'];
    onChange();
  });
  style.append('Plot ', kind);
  row().appendChild(style);
  checkbox('median', 'Median');
  checkbox('mean', 'Mean');
  checkbox('interval', 'Quantile bands');
  checkbox('deviation', 'Mean ±', number('multiplier', 'Standard deviation multiplier'), 'SD');
  return control;
}
