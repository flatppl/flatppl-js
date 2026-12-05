import { valueScales } from './render-intervals.js';
import type { VectorDisplay } from './types';

/** Native popover keeps the controls accessible in a short plot panel. */
export function vectorControls(options: VectorDisplay, onChange: () => void): HTMLElement {
  const wrap = document.createElement('span');
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = 'Show ▾';
  button.title = 'Choose lines, bands, and value-axis scale';
  const panel = document.createElement('div');
  panel.popover = 'auto';
  panel.setAttribute('role', 'group');
  panel.setAttribute('aria-label', 'Vector plot settings');
  Object.assign(panel.style, {
    position: 'fixed', inset: 'auto', margin: '0', padding: '0.5em 0.75em', borderRadius: '4px',
    color: 'var(--vscode-editor-foreground, CanvasText)', background: 'var(--vscode-editorWidget-background, Canvas)',
    border: '1px solid var(--vscode-panel-border, GrayText)',
  });
  button.popoverTargetElement = panel;
  wrap.append(button, panel);
  panel.addEventListener('toggle', () => {
    if (!panel.matches(':popover-open')) return;
    const r = button.getBoundingClientRect();
    panel.style.left = Math.max(4, Math.min(r.left, innerWidth - panel.offsetWidth - 4)) + 'px';
    panel.style.top = Math.max(4, Math.min(r.bottom + 4, innerHeight - panel.offsetHeight - 4)) + 'px';
  });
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
  return wrap;
}
