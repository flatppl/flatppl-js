// Notebook definitions and views are independent of the model file.
import { liveText, statistic, type Extra, type View } from '@flatppl/notebook';
import { esc, type NotebookModel } from './notation.js';
import { table } from './results.js';
import { previewTypst } from './notebook-export.js';

type Lookup = (name: string) => { sample: any; stale: boolean } | undefined;
const names = {
  code: 'FlatPPL',
  markdown: 'Markdown',
  typst: 'Typst',
  plot: 'Plot',
  table: 'Table',
  variant: 'Variant',
};
type Kind = keyof typeof names;
const split = (text: string) =>
  text
    .split(/,(?![^\[]*\])/)
    .map((s) => s.trim())
    .filter(Boolean);

export function editCell(
  kind: Kind,
  options: {
    current?: Extra;
    variant: string;
    variants: string[];
    targets: string[];
    initial?: string;
    replace?: string;
    lookup: Lookup;
    apply: (cell?: Extra, name?: string, binding?: string) => void;
  }
) {
  const { current, targets, variant } = options;
  const dialog = document.createElement('dialog');
  dialog.className = 'nb-ui nb-arrange nb-edit-cell';
  const title = (current ? 'Edit ' : 'Add ') + names[kind] + (kind === 'variant' ? '' : ' cell');
  dialog.setAttribute('aria-label', title);
  const fields = document.createElement('form');
  dialog.append(fields);
  fields.innerHTML = '<h2>' + title + '</h2>';
  function field<T extends HTMLElement>(name: string, input: T): T {
    const label = document.createElement('label');
    input.setAttribute('aria-label', name);
    label.append(name, input);
    fields.append(label);
    return input;
  }
  function hint(text: string) {
    const p = document.createElement('p');
    p.textContent = text;
    fields.append(p);
  }
  let save: () => void;
  if (kind === 'variant') {
    hint('Start from the shared model. Click an equation in this variant to replace it here only.');
    const name = field('Variant name', document.createElement('input'));
    name.required = true;
    name.oninput = () => name.setCustomValidity('');
    save = () => {
      const key = name.value.trim();
      if (!key || key.includes('/') || options.variants.includes(key)) {
        name.setCustomValidity('Choose a unique name without a slash.');
        name.reportValidity();
        return;
      }
      options.apply(undefined, key);
      dialog.close();
    };
  } else if (kind === 'plot' || kind === 'table') {
    const view = current as View | undefined;
    const run = field('Run', document.createElement('select'));
    for (const id of new Set([...(view ? [view.run] : []), ...targets])) run.add(new Option(id, id));
    if (!run.length) hint('Open a posterior with its run button first.');
    const q = field('Quantities', document.createElement('input'));
    q.placeholder = 'All quantities';
    q.value = view?.quantities.join(', ') ?? '';
    const choices = document.createElement('div');
    choices.className = 'nb-quantities';
    const list = () => {
      choices.replaceChildren();
      for (const axis of options.lookup(run.value)?.sample?.stats ?? []) {
        const button = document.createElement('button');
        button.type = 'button';
        button.textContent = axis.title;
        button.setAttribute('aria-pressed', String(split(q.value).includes(axis.title)));
        button.onclick = () => {
          const selected = new Set(split(q.value));
          if (!selected.delete(axis.title)) selected.add(axis.title);
          q.value = [...selected].join(', ');
          list();
        };
        choices.append(button);
      }
    };
    q.oninput = list;
    run.onchange = () => {
      q.value = '';
      list();
    };
    fields.append(choices);
    list();
    const quantiles = document.createElement('input');
    if (kind === 'table') {
      field('Quantiles', quantiles).value = (view?.quantiles ?? [0.05, 0.5, 0.95]).join(', ');
      quantiles.oninput = () => quantiles.setCustomValidity('');
    }
    const beside = field('Beside previous view', document.createElement('input'));
    beside.type = 'checkbox';
    beside.checked = view?.beside ?? kind === 'table';
    save = () => {
      const levels = split(quantiles.value).map(Number);
      if (kind === 'table' && (!levels.length || levels.some((x) => !(0 <= x && x <= 1)))) {
        quantiles.setCustomValidity('Enter quantiles between 0 and 1.');
        quantiles.reportValidity();
        return;
      }
      if (!run.value) return;
      options.apply({
        kind,
        run: run.value,
        quantities: split(q.value),
        beside: beside.checked,
        ...(kind === 'table' && { quantiles: levels }),
      });
      dialog.close();
    };
  } else {
    const text = field(names[kind], document.createElement('textarea'));
    text.value = current && 'lines' in current ? current.lines.join('\n') : (options.initial ?? '');
    text.spellcheck = false;
    text.rows = 7;
    let binding: HTMLInputElement | undefined;
    if (kind === 'code') {
      hint(
        variant === 'baseline'
          ? 'Shared across variants. The model file stays unchanged.'
          : 'Only in ' + variant + '.'
      );
      if (variant !== 'baseline') {
        binding = field('Replace binding', document.createElement('input'));
        binding.placeholder = 'Leave blank for a new definition';
        binding.value = options.replace ?? '';
      }
    } else {
      hint('Use {{G}} for a scalar or {{Pi_post.b.mean}} for a run statistic. Choose mean, sd, median or q95.');
    }
    save = () => {
      const lines = text.value.split('\n');
      options.apply(
        { kind, lines, ...(kind === 'code' && variant !== 'baseline' && { variant }) },
        undefined,
        binding?.value.trim()
      );
      dialog.close();
    };
    text.onkeydown = (e) => {
      if (e.key === 'Enter' && (e.ctrlKey || e.metaKey || e.shiftKey)) {
        e.preventDefault();
        fields.requestSubmit();
      }
    };
  }
  const footer = document.createElement('footer');
  footer.innerHTML =
    (current ? '<button type="button" class="nb-remove">Delete cell</button>' : '') +
    '<button type="button">Cancel</button><button type="submit">' +
    (current ? 'Apply' : 'Add') +
    '</button>';
  if (current)
    footer.querySelector('button')!.onclick = () => {
      options.apply();
      dialog.close();
    };
  footer.querySelectorAll('button')[current ? 1 : 0].onclick = () => dialog.close();
  fields.append(footer);
  fields.onsubmit = (e) => {
    e.preventDefault();
    save();
  };
  document.body.append(dialog);
  dialog.addEventListener('close', () => dialog.remove(), { once: true });
  dialog.showModal();
}

export function paintCell(
  el: HTMLElement,
  cell: Exclude<Extra, { kind: 'code' }>,
  model: NotebookModel,
  lookup: Lookup
) {
  let stale = false;
  const resolve = (run: string) => {
    const state = lookup(run);
    if (state?.stale) stale = true;
    return state?.sample;
  };
  if ('lines' in cell) {
    const { text, missing } = liveText(cell.lines, (key) => {
      const [run, ...parts] = key.split('.');
      if (!parts.length) return model.values.fixedValues.get(key);
      const stat = parts.pop()!;
      const series = resolve(run)?.stats.find((s: any) => s.title === parts.join('.'))?.series;
      return series && statistic(stat, series);
    });
    el.dataset.source = text;
    el.innerHTML =
      cell.kind === 'typst'
        ? '<div class="nb-typst"></div>'
        : '<div class="nb-prose">' +
          (window.FlatPPLViewer?.renderDoc?.({ markup: 'md', lines: text.split('\n') }) ?? esc(text)) +
          '</div>';
    if (cell.kind === 'typst') {
      const body = el.querySelector<HTMLElement>('.nb-typst')!;
      body.textContent = text;
      const preview = document.createElement('button');
      preview.className = 'nb-ui nb-action';
      preview.textContent = 'Typeset';
      preview.onclick = () => previewTypst(text, body);
      el.append(preview);
    }
    if (missing.length)
      el.insertAdjacentHTML(
        'beforeend',
        '<span class="nb-warning">Missing ' + esc(missing.join(', ')) + '</span>'
      );
  } else {
    const sample = resolve(cell.run);
    const stats =
      sample?.stats.filter((s: any) => !cell.quantities.length || cell.quantities.includes(s.title)) ?? [];
    const plot = cell.kind === 'plot';
    const missing = cell.quantities.filter((name) => !stats.some((s: any) => s.title === name));
    el.innerHTML =
      '<div class="nb-label">' +
      esc(cell.run) +
      (sample ? ' · ' + sample.count.toLocaleString('en-US') + ' draws' : '') +
      '</div>' +
      (stats.length
        ? '<div class="nb-scroll-table">' +
          table(
            { ...sample, stats },
            {
              view: 'summary',
              draw: 1,
              histogram: plot,
              mean: !plot,
              sd: !plot,
              quantiles: !plot,
              levels: cell.quantiles ?? [0.05, 0.5, 0.95],
            }
          ) +
          '</div>'
        : '') +
      (!sample
        ? '<span class="nb-wait">No draws yet. Choose Sample on the posterior.</span>'
        : missing.length
          ? '<span class="nb-warning">Missing ' + esc(missing.join(', ')) + '</span>'
          : '');
  }
  if (stale) el.insertAdjacentHTML('afterbegin', '<span class="nb-stale">Stale</span>');
}
