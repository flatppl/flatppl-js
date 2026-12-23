import { parseInput } from '@flatppl/notebook';

// Stage edits locally so cancelling also discards imported values.
export function editInputs(
  names: string[],
  current: Record<string, unknown>,
  apply: (next: Record<string, unknown>, save: boolean) => void
) {
  const dialog = document.createElement('dialog');
  dialog.className = 'nb-ui nb-arrange nb-edit-cell';
  dialog.setAttribute('aria-label', 'External inputs');
  const form = document.createElement('form');
  dialog.append(form);
  form.innerHTML =
    '<h2>External inputs</h2><p>Enter a JSON value or leave blank to unset. Import a JSON object keyed by input name.</p>';
  function field(name: string, type = 'text') {
    const label = document.createElement('label');
    const input = document.createElement('input');
    input.type = type;
    input.setAttribute('aria-label', name);
    input.oninput = () => input.setCustomValidity('');
    label.append(name, input);
    form.append(label);
    return input;
  }
  const file = field('Import JSON', 'file');
  file.accept = '.json,application/json';
  const error = document.createElement('span');
  error.setAttribute('role', 'alert');
  form.append(error);
  const fields = new Map<string, HTMLInputElement>();
  for (const name of names) {
    const input = field(name);
    input.placeholder = '42, "text", [1, 2] or true';
    if (Object.hasOwn(current, name)) input.value = JSON.stringify(current[name]) ?? '';
    fields.set(name, input);
  }
  const save = field('Save as default in this notebook', 'checkbox');
  const footer = document.createElement('footer');
  footer.innerHTML = '<button type="button">Cancel</button><button type="submit">Apply</button>';
  footer.querySelector('button')!.onclick = () => dialog.close();
  form.append(footer);
  const submit = footer.querySelector<HTMLButtonElement>('[type=submit]')!;
  file.onchange = async () => {
    const selected = file.files?.[0];
    if (!selected) return;
    error.textContent = '';
    submit.disabled = file.disabled = true;
    try {
      const values = parseInput(await selected.text());
      if (!values || typeof values !== 'object' || Array.isArray(values) || (JSON as any).isRawJSON?.(values))
        throw Error();
      for (const [name, input] of fields) {
        if (!Object.hasOwn(values, name)) continue;
        input.value = JSON.stringify(values[name]);
        input.setCustomValidity('');
      }
    } catch {
      file.value = '';
      error.textContent = 'Choose a JSON object keyed by input name.';
    } finally {
      submit.disabled = file.disabled = false;
    }
  };
  form.onsubmit = (event) => {
    event.preventDefault();
    const next: Record<string, unknown> = Object.assign(Object.create(null), current);
    for (const [name, input] of fields) {
      const value = input.value.trim();
      try {
        if (value) next[name] = parseInput(value);
        else delete next[name];
      } catch {
        input.setCustomValidity('Enter valid JSON or leave blank to unset.');
        input.reportValidity();
        return;
      }
    }
    apply(next, save.checked);
    dialog.close();
  };
  document.body.append(dialog);
  dialog.addEventListener('close', () => dialog.remove(), { once: true });
  dialog.showModal();
}
