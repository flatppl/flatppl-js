import type { Ctx } from './types';
import type { Curve } from '../../engine/fit-types';
import { cancelAllSampling, pointFit } from './worker.js';
import { renderPlotFrame } from './render-frame.js';
import { renderPlotForCurrent } from './render-plot.js';
import { posteriorDerivation } from './util.js';

type Coordinate = { name: string; lower: number; upper: number; start: number; positive?: boolean };
const format = (x: number) => Number.isFinite(x) ? String(+x.toPrecision(7)) : '—';

function button(text: string) {
  const b = document.createElement('button');
  b.type = 'button';
  b.className = 'viewer-control fit-control';
  b.textContent = text;
  return b;
}

function select(name: string, choices: string[][]) {
  const el = document.createElement('select');
  el.className = 'viewer-control fit-control';
  el.setAttribute('aria-label', name);
  for (const [value, label] of choices) el.add(new Option(label, value));
  return el;
}

export function fitButton(ctx: Ctx, likelihood = false) {
  const b = button('Fit…');
  b.title = likelihood ? 'Fit this likelihood and profile a parameter' : 'Fit a mode or estimate a marginal';
  b.onclick = () => openFit(ctx, likelihood);
  return b;
}

function openFit(ctx: Ctx, likelihood: boolean) {
  const plan = ctx.currentPlotPlan;
  if (!plan) return;
  const name = plan.name;
  const posterior = posteriorDerivation(ctx, name);
  const back = button(likelihood ? 'Back to plot' : 'Back to sampling');
  const objective = select('Objective', [
    ...(!likelihood ? [['map', 'MAP']] : []),
    ...(likelihood || posterior?.kind === 'bayesupdate' ? [['mle', 'Maximum likelihood']] : []),
  ]);
  const solver = select('Optimizer', [['lbfgs', 'L-BFGS'], ['fisher', 'Fisher scoring']]);
  const method = select('Uncertainty', []);
  const axis = select('Parameter', []);
  const level = select('Interval level', [['0.682689492137', '68.27%'], ['0.9', '90%'], ['0.95', '95%'], ['0.99', '99%']]);
  const fit = button('Fit');
  objective.title = 'MAP includes the prior density. Maximum likelihood uses the likelihood alone.';
  solver.title = 'Fisher scoring uses the expected information of supported likelihoods.';
  method.title = 'Curvature errors need a smooth interior maximum. Marginal estimates use one local mode.';
  fit.classList.add('fit-run');
  const toolbar = document.createDocumentFragment();
  toolbar.append(back, objective, solver, method, axis, level, fit);
  const body = document.createElement('div');
  body.className = 'fit-results';
  const hint = document.createElement('div');
  const status = document.createElement('strong');
  status.setAttribute('role', 'status');
  const plot = document.createElement('div');
  const table = document.createElement('table');
  const point = document.createElement('pre');
  body.append(hint, status, plot, point, table);
  renderPlotFrame(ctx, { toolbarControls: toolbar, compactToolbar: true,
    chartCallback(host: HTMLElement) { host.appendChild(body); } });
  const detail = document.createElement('div');
  hint.after(detail);
  let rows: ReturnType<typeof parameter>[] = [];
  let busy = false;
  function setBusy(flag: boolean) {
    busy = flag;
    fit.textContent = flag ? 'Stop' : 'Fit';
    for (const el of [back, objective, solver, method, axis, level]) el.disabled = flag;
    for (const row of rows) row.start.disabled = row.fixed.disabled = flag;
  }
  function parameter(p: Coordinate, i: number) {
    const row = table.insertRow();
    const fixed = document.createElement('input');
    fixed.type = 'checkbox';
    fixed.setAttribute('aria-label', 'Fix ' + p.name);
    row.insertCell().appendChild(fixed);
    const name = row.insertCell();
    name.textContent = p.name;
    name.title = (p.positive ? '(0' : '[' + p.lower) + ', ' + p.upper + ']';
    const start = document.createElement('input');
    start.type = 'number';
    start.step = 'any';
    start.valueAsNumber = p.start;
    start.setAttribute('aria-label', 'Start ' + p.name);
    start.className = 'fit-control';
    row.insertCell().appendChild(start);
    const estimate = row.insertCell(), error = row.insertCell();
    axis.add(new Option(p.name, String(i)));
    return { start, fixed, estimate, error };
  }

  function resetResults() {
    ctx.plotEchart?.dispose();
    ctx.plotEchart = null;
    plot.style.height = '';
    point.textContent = status.textContent = '';
    for (const row of rows) row.estimate.textContent = row.error.textContent = '';
    axis.hidden = level.hidden = !['profile', 'marginal', 'inla'].includes(method.value);
    detail.textContent = method.value === 'inla' ? 'INLA averages local Gaussian field estimates over the free hyperparameters.'
      : method.value === 'marginal' ? 'Nested Laplace approximates the marginal around one mode.'
      : method.value === 'profile' ? 'The profile refits the other free parameters at each point.' : '';
    const curvature = method.value === 'hesse';
    for (const row of Array.from(table.rows)) row.cells[4].hidden = !curvature;
  }

  async function prepare() {
    resetResults();
    solver.hidden = objective.value === 'map';
    hint.textContent = likelihood ? 'The likelihood domain supplies the search bounds.'
      : solver.hidden ? 'Maximize the posterior density in model coordinates.'
        : 'Maximize the likelihood within the parameter bounds. The prior contributes no score.';
    setBusy(true);
    status.textContent = 'Preparing fit…';
    try {
      const prepared = await pointFit(ctx, name, objective.value, false);
      if (!body.isConnected) return;
      const layout: Coordinate[] = prepared.layout;
      const previous = rows;
      method.replaceChildren(new Option('Point only', 'none'), new Option('Curvature errors', 'hesse'));
      if (prepared.charted) {
        hint.textContent += ' Starts, fixed values and errors use free coordinates. The model point appears below.';
      } else if (objective.value === 'mle') {
        method.add(new Option('Profile likelihood', 'profile'));
      } else {
        method.add(new Option('Nested Laplace', 'marginal'));
        if (prepared.gaussianBlocks?.length) method.add(new Option('INLA', 'inla'));
      }
      axis.replaceChildren();
      table.replaceChildren();
      const header = table.createTHead().insertRow();
      for (const label of ['Fix', 'Parameter', 'Start', 'Estimate', 'Std. error']) {
        const th = document.createElement('th');
        th.textContent = label;
        header.appendChild(th);
      }
      table.createTBody();
      rows = layout.map(parameter);
      if (previous.length === rows.length) rows.forEach((r, i) => {
        r.fixed.checked = previous[i].fixed.checked;
        r.start.value = previous[i].start.value;
      });
      resetResults();
    } catch (error) {
      rows = [];
      table.replaceChildren();
      status.textContent = (error as Error).message;
    } finally {
      setBusy(false);
      fit.disabled = rows.length === 0;
    }
  }

  async function run() {
    if (busy) { cancelAllSampling(ctx); return; }
    resetResults();
    setBusy(true);
    status.textContent = 'Fitting…';
    try {
      const { result } = await pointFit(ctx, name, objective.value, !solver.hidden && solver.value === 'fisher', {
        start: rows.map(r => r.start.valueAsNumber), fixed: rows.map(r => r.fixed.checked),
        uncertainty: method.value, index: Number(axis.value), mass: Number(level.value),
      });
      if (!body.isConnected) return;
      const { mode, errors, curve, evaluations, warning } = result;
      status.textContent = mode.status + ' ' + (objective.value === 'map' ? 'Log posterior (up to a constant)' : 'Log likelihood')
        + ' ' + format(mode.value) + ' · ' + mode.iterations + ' iterations · ' + evaluations + ' evaluations';
      if (warning) status.textContent += ' · ' + warning;
      if (!mode.converged && curve) {
        status.textContent = 'Joint MAP unavailable. ' + mode.status + ' INLA used conditional fits · ' + evaluations + ' evaluations';
      }
      if (mode.converged) rows.forEach((r, i) => {
        r.estimate.textContent = format(mode.position[i]);
        if (errors) r.error.textContent = format(errors[i]);
      });
      if (mode.converged && result.point != null) {
        point.textContent = 'Model point\n' + JSON.stringify(result.point, (_k, v) =>
          v?.shape && v.data ? Array.from(v.data) : v, 2);
      }
      if (curve) {
        const label = axis.selectedOptions[0].text;
        const profile = method.value === 'profile';
        const kind = profile ? 'asymptotic profile interval' : 'equal-tailed credible interval';
        status.append(document.createElement('br'), label + ' · ' + level.selectedOptions[0].text + ' ' + kind
          + ' [' + format(curve.lower) + ', ' + format(curve.upper) + '] ' + (curve.note ?? ''));
        drawCurve(ctx, plot, curve, label, profile);
      }
    } catch (error) {
      status.textContent = (error as Error).message;
    } finally { setBusy(false); }
  }
  back.onclick = () => renderPlotForCurrent(ctx);
  objective.onchange = prepare;
  fit.onclick = run;
  method.onchange = () => {
    level.value = method.value === 'profile' ? '0.682689492137' : '0.95';
    resetResults();
  };
  table.oninput = axis.onchange = level.onchange = solver.onchange = resetResults;
  void prepare();
}

function drawCurve(ctx: Ctx, plot: HTMLElement, curve: Curve, label: string, profile: boolean) {
  plot.style.height = '220px';
  const fg = getComputedStyle(plot).color;
  const width = curve.upper - curve.lower;
  const chart = ctx.plotEchart = echarts.init(plot);
  chart.setOption({
    animation: false, textStyle: { color: fg }, tooltip: { trigger: 'axis', renderMode: 'richText' },
    grid: { left: 58, right: 24, top: 36, bottom: 45 },
    xAxis: { type: 'value', name: label, nameLocation: 'center', nameGap: 27,
      axisLabel: { hideOverlap: true, formatter: (x: number) => String(+x.toPrecision(4)) },
      min: Math.max(curve.x[0], curve.lower - width), max: Math.min(curve.x[curve.x.length - 1], curve.upper + width) },
    yAxis: { type: 'value', name: profile ? '−2 Δ log L' : 'Marginal density', nameLocation: 'end',
      axisLine: { onZero: false }, axisLabel: { formatter: (x: number) => String(+x.toPrecision(4)) } },
    series: [{ type: 'line', showSymbol: false, data: curve.x.map((x, i) => [x, curve.y[i]]),
      markArea: { silent: true, itemStyle: { opacity: 0.13 }, data: [[{ xAxis: curve.lower }, { xAxis: curve.upper }]] } }],
  });
}
