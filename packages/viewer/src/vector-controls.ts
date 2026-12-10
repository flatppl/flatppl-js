import { valueScales } from './render-intervals.js';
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
  const { control, panel } = showPopover('Vector plot settings', 'Choose lines, bands, and value-axis scale');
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
  function number(key: 'percent' | 'multiplier', label: string, max?: number) {
    const input = document.createElement('input');
    input.type = 'number';
    input.required = true;
    input.step = 'any';
    input.min = '0';
    if (max !== undefined) input.max = String(max);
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
  checkbox('median', 'Median');
  checkbox('mean', 'Mean');
  checkbox('interval', 'Central interval', number('percent', 'Central interval percentage', 100), '%');
  checkbox('deviation', 'Mean ±', number('multiplier', 'Standard deviation multiplier'), 'SD');
  const label = document.createElement('label');
  const select = document.createElement('select');
  for (const [key, scale] of Object.entries(valueScales)) select.add(new Option(scale.label, key));
  select.value = options.yScale;
  select.addEventListener('change', () => {
    options.yScale = select.value as VectorDisplay['yScale'];
    onChange();
  });
  label.append('Y scale ', select);
  row().appendChild(label);
  return control;
}
