// Predictive draws are atom-major. Keep a replicate together for each check.
import { defaultVectorDisplay, renderVectorIntervals, vectorSummaries } from './render-intervals.js';
import { renderDistribution } from './render-distribution.js';
import { axisOptions, type AxisMenu } from './plot-axes.js';
import { plotLevels } from './plot-levels.js';
import type { Ctx } from './types';

type Field = { yRep: { samples: Float64Array }; observed: number[] };
type Check = 'index' | 'mean' | 'sd';

export function predictiveField(field: Field, count: number, logWeights?: Float64Array) {
  const { observed, yRep: { samples } } = field;
  const width = samples.length / count;
  if (!Number.isInteger(width) || !width || observed.length !== width) {
    throw Error('Predictive draws and observations have different lengths.');
  }
  if (!observed.every(Number.isFinite)) throw Error('The observed values must be finite.');
  const discrete = samples.every(Number.isSafeInteger);
  const measure = { samples, dims: [width], logWeights };
  let summaries: ReturnType<typeof vectorSummaries> | undefined;
  function statistic(key: 'mean' | 'sd') {
    // Use the same population statistic for the data and every replicated dataset.
    const statisticOf = (x: ArrayLike<number>) => FlatPPLEngine.histogram.meanSd(x)[key];
    return { logWeights, observed: statisticOf(observed),
      samples: Float64Array.from({ length: count }, (_, i) => statisticOf(samples.subarray(i * width, (i + 1) * width))) };
  }
  return { width, discrete, observed, measure, statistic,
    byIndex: () => summaries ??= vectorSummaries(measure, discrete) };
}

/** Keep the draw matrix and selected field while the user changes quantiles or views. */
export function predictiveCheck(result: { fields: Record<string, Field> } | null, count: number, logWeights?: Float64Array) {
  const fields = result?.fields ?? {};
  const names = Object.keys(fields);
  let name = names[0], check: Check = 'index';
  let field: ReturnType<typeof predictiveField> | undefined;

  return function render(ctx: Ctx, host: HTMLElement, redraw: () => void, editor: AxisMenu) {
    if (!names.length) {
      host.textContent = 'This posterior has no sampleable observation fields.';
      return;
    }
    const bar = document.createElement('div');
    bar.className = 'plot-detail';
    const plot = document.createElement('div');
    plot.className = 'plot-detail-chart';
    host.style.display = 'flex';
    host.style.flexDirection = 'column';
    host.style.overflow = 'auto';
    host.appendChild(bar);
    function choice(title: string, entries: [string, string][], value: string) {
      const select = document.createElement('select');
      select.setAttribute('aria-label', title);
      for (const [key, text] of entries) select.add(new Option(text, key));
      select.value = value;
      bar.appendChild(select);
      return select;
    }
    if (names.length > 1) {
      const select = choice('Observed field', names.map(n => [n, n]), name);
      select.addEventListener('change', () => {
        name = select.value;
        field = undefined;
        redraw();
      });
    } else {
      const label = document.createElement('code');
      label.textContent = name;
      bar.appendChild(label);
    }
    try {
      field ??= predictiveField(fields[name], count, logWeights);
      if (field.width > 1) {
        const select = choice('Predictive check', [['index', 'By index'], ['mean', 'Mean'], ['sd', 'SD']], check);
        select.addEventListener('change', () => {
          check = select.value as Check;
          redraw();
        });
      }
      if (field.width > 1 && check === 'index') {
        const summaries = field.byIndex();
        const { quantiles } = plotLevels(ctx);
        if (quantiles.length > 1) {
          const first = quantiles[0], last = quantiles[quantiles.length - 1];
          let inside = 0, total = 0;
          for (const [i, s] of summaries.entries()) {
            if (!s) continue;
            total++;
            if (s.quantile(first) <= field.observed[i] && field.observed[i] <= s.quantile(last)) inside++;
          }
          const note = document.createElement('span');
          note.className = 'plot-values';
          note.textContent = `${inside} of ${total} observed inside Q${first}–Q${last}`;
          bar.appendChild(note);
        }
        host.appendChild(plot);
        const xAxis = axisOptions(ctx, 'predictive index', name), yAxis = axisOptions(ctx, 'prediction', name);
        editor.set([['X', xAxis], ['Y', yAxis]], 'interval');
        renderVectorIntervals(ctx, plot, [{ name, summaries }], { ...defaultVectorDisplay, quantiles, xAxis, yAxis }, field.observed);
      } else {
        const scalar = field.width === 1;
        const values = scalar ? { ...field.measure, observed: field.observed[0] } : field.statistic(check === 'sd' ? 'sd' : 'mean');
        const label = scalar ? name : (check === 'sd' ? 'SD' : 'Mean') + '(' + name + ')';
        renderDistribution(ctx, host, { samples: values.samples, key: name, label }, values,
          scalar && field.discrete, editor, null, { observed: values.observed, controls: bar });
      }
    } catch (error) {
      host.appendChild(plot);
      plot.textContent = error instanceof Error ? error.message : String(error);
    }
  };
}
