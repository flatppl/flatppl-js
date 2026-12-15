import type { Ctx } from './types';
import type { Contour, Curve, Profile } from '../../engine/fit-types';
import { cancelAllSampling, pointFit } from './worker.js';
import { renderPlotFrame } from './render-frame.js';
import { renderPlotForCurrent } from './render-plot.js';
import { generatedColumns } from './generated-quantities.js';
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
  const boundary = likelihood && 'signature' in plan ? plan.signature : posterior;
  const back = button(likelihood ? 'Back to plot' : 'Back to sampling');
  const objective = select('Objective', [
    ...(!likelihood ? [['map', 'MAP']] : []),
    ...(likelihood || posterior?.kind === 'bayesupdate' ? [['mle', 'Maximum likelihood']] : []),
  ]);
  const solver = select('Optimizer', [
    ['lbfgs', 'L-BFGS'], ['fisher', 'Fisher scoring'], ['migrad', 'Minuit · MIGRAD'],
    ['minimize', 'Minuit · MINIMIZE'], ['simplex', 'Minuit · SIMPLEX'],
  ]);
  const usesMinuit = () => ['migrad', 'minimize', 'simplex'].includes(solver.value);
  const settings = document.createElement('details');
  const summary = document.createElement('summary');
  summary.textContent = 'Minuit settings';
  const strategy = select('Strategy', [['0', 'Low'], ['1', 'Normal'], ['2', 'High']]);
  strategy.value = '1';
  const tolerance = document.createElement('input'), calls = document.createElement('input');
  tolerance.type = calls.type = 'number';
  tolerance.step = 'any';
  tolerance.value = '0.1';
  calls.min = '1';
  calls.placeholder = 'Auto';
  const numerical = document.createElement('input'), scan = document.createElement('input');
  numerical.type = scan.type = 'checkbox';
  function field(text: string, input: HTMLElement) {
    const label = document.createElement('label');
    label.append(text + ' ', input);
    return label;
  }
  const effort = field('Strategy', strategy), differences = field('Numerical gradient', numerical);
  settings.append(summary, effort, field('Tolerance', tolerance), field('Max calls', calls), differences,
    field('SCAN before fit', scan));
  settings.oninput = () => resetResults();
  const method = select('Uncertainty', []);
  const curvature = select('INLA curvature', [['auto', 'Auto'], ['observed', 'Observed'], ['poisson', 'Fixed Poisson Fisher']]);
  const axis = select('Parameter', []);
  const level = select('Interval level', [['0.682689492137', '68.27%'], ['0.9', '90%'], ['0.95', '95%'], ['0.99', '99%']]);
  const other = select('Second parameter', []);
  const jointLevels = new Option('68.27% and 95%', '0.682689492137,0.95');
  level.add(jointLevels);
  level.add(new Option('Custom…', 'custom'));
  const custom = document.createElement('input');
  custom.className = 'viewer-control fit-control';
  custom.setAttribute('aria-label', 'Custom level (%)');
  custom.size = 10;
  const all = document.createElement('input');
  all.type = 'checkbox';
  all.setAttribute('aria-label', 'Profile all free parameters');
  all.oninput = () => {
    for (const row of rows) row.profile.checked = all.checked && !row.fixed.checked;
  };
  const fit = button('Fit');
  objective.title = 'MAP includes the prior density. Maximum likelihood uses the likelihood alone.';
  solver.title = 'MIGRAD uses gradients. SIMPLEX needs only scores. MINIMIZE retries failed MIGRAD fits with SIMPLEX and MIGRAD.';
  method.title = 'Curvature errors need a smooth interior maximum. Marginal estimates use one local mode.';
  fit.classList.add('fit-run');
  const toolbar = document.createDocumentFragment();
  const percent = document.createElement('label');
  percent.append(custom, ' %');
  toolbar.append(back, objective, solver, method, curvature, axis, other, level, percent, fit);
  const body = document.createElement('div');
  body.className = 'fit-results';
  const hint = document.createElement('div');
  const status = document.createElement('strong');
  status.setAttribute('role', 'status');
  const plot = document.createElement('div');
  const table = document.createElement('table');
  const point = document.createElement('pre');
  const generated = document.createElement('div');
  const matrices = document.createElement('div');
  body.append(hint, settings, status, generated, plot, point, table, matrices);
  renderPlotFrame(ctx, { toolbarControls: toolbar, compactToolbar: true,
    chartCallback(host: HTMLElement) { host.appendChild(body); } });
  const detail = document.createElement('div');
  hint.after(detail);
  let rows: ReturnType<typeof parameter>[] = [];
  let busy = false;
  function setBusy(flag: boolean) {
    busy = flag;
    fit.textContent = flag ? 'Stop' : 'Fit';
    for (const el of [back, objective, solver, method, curvature, axis, other, level, custom, all, strategy, calls, tolerance, scan, numerical]) el.disabled = flag;
    for (const row of rows) {
      row.start.disabled = row.fixed.disabled = row.step.disabled = flag;
      row.profile.disabled = flag || row.fixed.checked;
    }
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
    const step = document.createElement('input');
    step.type = 'number';
    step.step = 'any';
    step.min = '0';
    step.placeholder = 'Auto';
    step.setAttribute('aria-label', 'Step ' + p.name);
    step.className = 'fit-control';
    row.insertCell().appendChild(step);
    const estimate = row.insertCell(), error = row.insertCell();
    const profile = document.createElement('input');
    profile.type = 'checkbox';
    profile.setAttribute('aria-label', 'Profile ' + p.name);
    profile.checked = i < 2;
    row.insertCell().appendChild(profile);
    const interval = row.insertCell();
    axis.add(new Option(p.name, String(i)));
    other.add(new Option(p.name, String(i)));
    return { start, step, fixed, estimate, error, profile, interval, name: p.name };
  }

  function resetResults() {
    ctx.plotEchart?.dispose();
    ctx.plotEchart = null;
    plot.style.height = '';
    generated.replaceChildren();
    matrices.replaceChildren();
    const minuit = usesMinuit();
    settings.hidden = !minuit;
    effort.hidden = differences.hidden = solver.value === 'simplex';
    const labels: Record<string, string[]> = {
      hesse: ['Curvature errors', 'HESSE errors'], profile: ['Profile likelihood', 'MINOS interval'],
      profiles: ['Multiple profiles', 'MINOS intervals'], contour: ['Joint contour', 'Minuit contour'],
    };
    for (const option of Array.from(method.options)) {
      if (labels[option.value]) option.text = labels[option.value][minuit ? 1 : 0];
      option.hidden = minuit && (option.value === 'marginal' || option.value === 'inla');
    }
    if (method.selectedOptions[0]?.hidden) method.value = 'none';
    curvature.hidden = method.value !== 'inla';
    point.textContent = status.textContent = '';
    const joint = method.value === 'contour', multiple = method.value === 'profiles';
    axis.hidden = !['profile', 'contour', 'marginal', 'inla'].includes(method.value);
    other.hidden = !joint;
    level.hidden = axis.hidden && !multiple;
    jointLevels.hidden = jointLevels.disabled = !joint;
    percent.hidden = level.hidden || level.value !== 'custom';
    custom.placeholder = joint ? '80, 95' : 'Level';
    detail.textContent = method.value === 'inla' ? (curvature.value === 'auto'
      ? 'Auto uses fixed Poisson Fisher when available above 32 free Gaussian coordinates. Otherwise it refits the field at each point.'
      : curvature.value === 'poisson'
      ? 'Fixed Poisson Fisher uses the field covariance at the MAP and one scoring step per grid point.'
      : 'INLA averages local Gaussian field estimates over the free hyperparameters.')
      : method.value === 'marginal' ? 'Nested Laplace approximates the marginal around one mode.'
      : joint ? 'Joint confidence contours refit the other free parameters. Custom levels accept comma-separated percentages.'
      : multiple ? 'Choose parameters in the Profile column. Each interval refits the other free parameters.'
      : method.value === 'profile' ? 'The profile refits the other free parameters at each point.' : '';
    for (const row of Array.from(table.rows)) {
      row.cells[3].hidden = !minuit;
      row.cells[5].hidden = method.value !== 'hesse';
      row.cells[6].hidden = row.cells[7].hidden = !multiple;
    }
    const free = rows.flatMap((row, i) => row.fixed.checked ? [] : [i]);
    if (axis.selectedIndex < 0 || rows[axis.selectedIndex]?.fixed.checked) axis.selectedIndex = free[0] ?? -1;
    if (other.selectedIndex < 0 || other.selectedIndex === axis.selectedIndex || rows[other.selectedIndex]?.fixed.checked) {
      other.selectedIndex = free.find(i => i !== axis.selectedIndex) ?? -1;
    }
    rows.forEach((row, i) => {
      row.estimate.textContent = row.error.textContent = row.interval.textContent = '';
      row.profile.disabled = axis.options[i].disabled = row.fixed.checked;
      other.options[i].disabled = row.fixed.checked || i === axis.selectedIndex;
    });
    const checked = free.filter(i => rows[i].profile.checked).length;
    all.checked = checked > 0 && checked === free.length;
    all.indeterminate = checked > 0 && checked !== free.length;
  }

  async function prepare() {
    resetResults();
    const map = objective.value === 'map';
    solver.options[1].disabled = solver.options[1].hidden = map;
    if (map && solver.value === 'fisher') solver.value = 'lbfgs';
    hint.textContent = likelihood ? 'The likelihood domain supplies the search bounds.'
      : map ? 'Maximize the posterior density in model coordinates.'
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
        if (layout.length > 1) {
          method.add(new Option('Multiple profiles', 'profiles'));
          method.add(new Option('Joint contour', 'contour'));
        }
      } else {
        method.add(new Option('Nested Laplace', 'marginal'));
        if (prepared.gaussianBlocks?.length) method.add(new Option('INLA', 'inla'));
      }
      axis.replaceChildren();
      other.replaceChildren();
      table.replaceChildren();
      const header = table.createTHead().insertRow();
      for (const label of ['Fix', 'Parameter', 'Start', 'Step', 'Estimate', 'Std. error', 'Profile', 'Interval']) {
        const th = document.createElement('th');
        th.textContent = label;
        header.appendChild(th);
      }
      header.cells[6].prepend(all, ' ');
      table.createTBody();
      rows = layout.map(parameter);
      if (previous.length === rows.length) rows.forEach((r, i) => {
        r.fixed.checked = previous[i].fixed.checked;
        r.start.value = previous[i].start.value;
        r.step.value = previous[i].step.value;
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
      const joint = method.value === 'contour';
      const indices = joint ? [axis.selectedIndex, other.selectedIndex]
        : rows.flatMap((r, i) => r.profile.checked && !r.fixed.checked ? [i] : []);
      if (joint && indices.includes(-1)) throw new Error('Choose two free parameters.');
      if (!axis.hidden && axis.selectedIndex < 0) throw new Error('Choose a free parameter.');
      const levels = level.value === 'custom' && !level.hidden
        ? custom.value.split(',').map(p => Number(p.trim()) / 100) : level.value.split(',').map(Number);
      if (levels.some(p => !(p > 0 && p < 1))) throw new Error('Enter a percentage between 0 and 100, excluding both endpoints.');
      if (levels.length > 1 && !joint) throw new Error('Enter one percentage for this interval.');
      const label = level.value === 'custom' ? custom.value.trim() + '%' : level.selectedOptions[0].text;
      const minuit = usesMinuit() ? {
        method: solver.value, strategy: Number(strategy.value), numerical: numerical.checked, scan: scan.checked,
        tolerance: tolerance.valueAsNumber, maxCalls: calls.value === '' ? undefined : calls.valueAsNumber,
        steps: rows.map(r => r.step.value === '' ? undefined : r.step.valueAsNumber),
      } : undefined;
      const { result } = await pointFit(ctx, name, objective.value, solver.value === 'fisher', {
        minuit,
        start: rows.map(r => r.start.valueAsNumber), fixed: rows.map(r => r.fixed.checked),
        inlaCurvature: method.value === 'inla' ? curvature.value : undefined,
        uncertainty: method.value, index: axis.selectedIndex, indices, mass: levels[0], levels,
      });
      if (!body.isConnected) return;
      const { mode, errors, curve, evaluations, warning } = result;
      status.textContent = mode.status + ' ' + (objective.value === 'map' ? 'Log posterior (up to a constant)' : 'Log likelihood')
        + ' ' + format(mode.value) + ' · ' + mode.iterations + ' iterations · ' + evaluations + ' evaluations';
      if (result.minuit) {
        const { method, criterion, edm, quality, atLimit } = result.minuit;
        status.textContent += ' · ' + method.toUpperCase() + (criterion === 'spread' ? ' spread ' : ' EDM ') + format(edm);
        if (quality !== 'none') status.textContent += ' · Covariance ' + quality;
        if (atLimit.length) status.textContent += ' · At limit ' + atLimit.map((i: number) => rows[i].name).join(', ');
        if (result.covariance) showMatrices(matrices, rows.map(r => r.name), result.covariance, result.correlation);
      }
      if (warning) status.textContent += ' · ' + warning;
      if (!mode.converged && curve) {
        status.textContent = 'Joint MAP unavailable. ' + mode.status + ' INLA used conditional fits · ' + evaluations + ' evaluations';
      }
      if (curve && method.value === 'inla') status.textContent += result.fixedFisher ? ' · Fixed Poisson Fisher' : ' · Observed curvature';
      if (mode.converged) rows.forEach((r, i) => {
        r.estimate.textContent = format(mode.position[i]);
        if (errors) r.error.textContent = format(errors[i]);
      });
      if (mode.converged) ctx.inspectFit = { name, measure: result.measure, version: ctx.bundleVersion, objective: objective.value, constrained: rows.some(r => r.fixed.checked) };
      if (mode.converged && result.point != null) {
        point.textContent = 'Model point\n' + JSON.stringify(result.point, (_k, v) =>
          v?.shape && v.data ? Array.from(v.data) : v, 2);
      }
      if (mode.converged) showGenerated(ctx, generated, result.measure, boundary, objective.value.toUpperCase());
      if (result.contours) {
        const curves: Contour[] = result.contours;
        const [i, j] = indices;
        status.append(document.createElement('br'), 'Joint asymptotic confidence contours · 2 degrees of freedom');
        const note = curves.find(c => c.note)?.note;
        if (note) status.append(' · ' + note);
        drawContours(ctx, plot, curves, rows[i].name, rows[j].name, [mode.position[i], mode.position[j]]);
      }
      if (result.profiles) {
        status.append(document.createElement('br'), label + ' individual asymptotic profile intervals. Select an interval to see its curve.');
        for (const item of result.profiles as Profile[]) {
          const row = rows[item.index], c = item.curve;
          if (!c) { row.interval.textContent = item.warning ?? ''; continue; }
          const show = button('[' + format(c.lower) + ', ' + format(c.upper) + ']');
          show.setAttribute('aria-label', 'Plot profile for ' + row.name + ' ' + show.textContent);
          show.onclick = () => {
            ctx.plotEchart?.dispose();
            drawCurve(ctx, plot, c, row.name, true);
          };
          row.interval.append(show, c.note ? ' ' + c.note : '');
          if (!ctx.plotEchart) show.click();
        }
      }
      if (curve) {
        const name = axis.selectedOptions[0].text;
        const profile = method.value === 'profile';
        const kind = profile ? 'asymptotic profile interval' : 'equal-tailed credible interval';
        status.append(document.createElement('br'), name + ' · ' + label + ' ' + kind
          + ' [' + format(curve.lower) + ', ' + format(curve.upper) + '] ' + (curve.note ?? ''));
        drawCurve(ctx, plot, curve, name, profile);
      }
    } catch (error) {
      status.textContent = (error as Error).message;
    } finally { setBusy(false); }
  }
  back.onclick = () => renderPlotForCurrent(ctx);
  objective.onchange = prepare;
  fit.onclick = run;
  method.onchange = () => {
    level.value = method.value === 'contour' ? jointLevels.value
      : method.value.startsWith('profile') ? '0.682689492137' : '0.95';
    resetResults();
  };
  table.oninput = custom.oninput = axis.onchange = other.onchange = level.onchange = solver.onchange = curvature.onchange = resetResults;
  void prepare();
}

/** Large fits should pay the DOM cost of a square table only on demand. */
function showMatrices(host: HTMLElement, names: string[], covariance: Float64Array, correlation: Float64Array) {
  const panel = document.createElement('details'), summary = document.createElement('summary');
  summary.textContent = 'Covariance and correlations';
  const selectMatrix = select('Matrix', [['cov', 'Covariance'], ['cor', 'Correlation']]);
  const table = document.createElement('table');
  panel.append(summary, selectMatrix, table);
  host.append(panel);
  function draw() {
    if (!panel.open) return;
    const values = selectMatrix.value === 'cov' ? covariance : correlation;
    table.replaceChildren();
    const header = table.createTHead().insertRow();
    for (const name of ['', ...names]) {
      const th = document.createElement('th');
      th.textContent = name;
      header.append(th);
    }
    const body = table.createTBody();
    for (const [i, name] of names.entries()) {
      if (!covariance[i * (names.length + 1)]) { header.cells[i + 1].hidden = true; continue; }
      const row = body.insertRow();
      row.insertCell().textContent = name;
      for (let j = 0; j < names.length; j++) if (covariance[j * (names.length + 1)]) {
        row.insertCell().textContent = format(values[i * names.length + j]);
      }
    }
  }
  panel.ontoggle = selectMatrix.onchange = draw;
}

function showGenerated(ctx: Ctx, host: HTMLElement, measure: any, boundary: any, objective: string) {
  const output = document.createElement('output');
  const columns = generatedColumns(ctx, measure, boundary, () => output.isConnected);
  if (!columns.size) return;
  const picker = select('Generated quantity', Array.from(columns.keys(), name => [name, name]));
  const scalar = Array.from(columns.keys()).find(name => ctx.derivationsState?.bindings.get(name)?.inferredType?.kind === 'scalar');
  if (scalar) picker.value = scalar;
  host.append('Generated at ' + objective + ' ', picker, ' = ', output);
  async function display() {
    const name = picker.value;
    output.textContent = '…';
    try {
      const { samples, dims } = await columns.get(name)!();
      if (picker.value !== name) return;
      output.textContent = dims ? '[' + Array.from(samples as Float64Array, format).join(', ') + ']' : format(samples[0]);
    } catch (error) {
      if (picker.value === name) output.textContent = (error as Error).message;
    }
  }
  picker.onchange = display;
  void display();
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

/** Each contour traces a joint likelihood-ratio cutoff with two free axes. */
function drawContours(ctx: Ctx, plot: HTMLElement, contours: Contour[], x: string, y: string, mle: number[]) {
  plot.style.height = '300px';
  const fg = getComputedStyle(plot).color;
  const chart = ctx.plotEchart = echarts.init(plot);
  const axis = { type: 'value', scale: true, axisLine: { onZero: false },
    axisLabel: { hideOverlap: true, formatter: (v: number) => String(+v.toPrecision(4)) } };
  chart.setOption({
    animation: false, textStyle: { color: fg }, tooltip: { trigger: 'item', renderMode: 'richText' },
    legend: { type: 'scroll', top: 0, textStyle: { color: fg } },
    color: ['#4376d2', '#d6692a', '#18a38d', '#a16cc9', '#b99428'],
    grid: { left: 12, right: 20, top: 56, bottom: 38, containLabel: true },
    xAxis: { ...axis, name: x, nameLocation: 'center', nameGap: 28 },
    yAxis: { ...axis, name: y, nameLocation: 'end', nameGap: 10 },
    series: [
      ...contours.map(c => ({ type: 'line', name: (c.mass === 0.682689492137 ? 68.27 : +(100*c.mass).toPrecision(8)) + '%',
        data: c.points, showSymbol: false, lineStyle: { width: 2 } })),
      { type: 'scatter', name: 'MLE', data: [mle], symbol: 'diamond', symbolSize: 10 },
    ],
  });
}
