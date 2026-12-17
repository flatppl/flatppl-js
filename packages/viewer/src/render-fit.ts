import type { Ctx } from './types';
import type { Contour, ContourProfile, Curve, Profile, ProfileGrid } from '../../engine/fit-types';
import { marchingSquares } from './contour2d.js';
import { cancelAllSampling, pointFit } from './worker.js';
import { disposePlotCharts, renderPlotFrame } from './render-frame.js';
import { fixedVectors, vectorFields } from './render-intervals.js';
import { plotInk } from './palette.js';
import { renderPlotForCurrent } from './render-plot.js';
import { generatedColumns } from './generated-quantities.js';
import { posteriorDerivation } from './util.js';

type Coordinate = { name: string; lower: number; upper: number; start: number; positive?: boolean };
const format = (x: number) => Number.isFinite(x) ? String(+x.toPrecision(7)) : '—';

// A two-vector record can scan a parameter in its native units and plot
// the same points in another coordinate, e.g. angle and mixing amplitude.
function gridLabel(ctx: Ctx, key: string, parameter: string) {
  const binding = ctx.derivationsState?.bindings.get(key);
  if (binding?.phase !== 'fixed' || binding.inferredType?.kind !== 'record') return;
  const fields = binding.inferredType.fields;
  const names = Object.keys(fields);
  if (names.length === 2 && names.includes(parameter) && names.every(k => fields[k].kind === 'array'
    && fields[k].rank === 1 && ['real', 'integer'].includes(fields[k].elem?.prim))) {
    return names.find(k => k !== parameter);
  }
}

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
  const sigmaLevels = new Option('1σ, 2σ and 3σ', '0.682689492137,0.954499736104,0.997300203937');
  const jointMethod = () => ['contour', 'contour-profiles', 'grid'].includes(method.value);
  const gridInputs = document.createElement('div');
  const gridAxes = [axis, other].map((param, i) => {
    const input = document.createElement('input');
    input.placeholder = 'Vector or comma-separated values';
    input.size = 23;
    input.className = 'viewer-control fit-control';
    gridInputs.append(field(i ? 'Y grid' : 'X grid', input), ' ');
    return { input, param };
  });
  const gridTolerance = document.createElement('input');
  const gridRestart = document.createElement('input');
  gridRestart.type = 'checkbox';
  // As with the axis vectors, a model can suggest editable grid defaults.
  const defaults = ctx.derivationsState?.fixedValues.get('profile_grid_settings');
  gridRestart.checked = defaults?.restart === true;
  gridTolerance.type = 'number';
  gridTolerance.step = 'any';
  gridTolerance.value = Number.isFinite(defaults?.tolerance) && defaults.tolerance > 0
    ? String(defaults.tolerance) : '0.0003';
  gridTolerance.className = 'viewer-control fit-control';
  const gridToleranceField = field('Fit tolerance', gridTolerance);
  gridInputs.append(gridToleranceField, ' ', field('Restart each point from Start', gridRestart));
  level.add(jointLevels);
  level.add(sigmaLevels);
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
  body.append(hint, settings, status, plot, generated, point, table, matrices);
  renderPlotFrame(ctx, { toolbarControls: toolbar, compactToolbar: true,
    chartCallback(host: HTMLElement) { host.appendChild(body); } });
  const detail = document.createElement('div');
  hint.after(detail, gridInputs);
  let rows: ReturnType<typeof parameter>[] = [];
  let busy = false;
  function setBusy(flag: boolean) {
    busy = flag;
    fit.textContent = flag ? 'Stop' : 'Fit';
    gridTolerance.disabled = gridRestart.disabled = flag;
    for (const { input } of gridAxes) input.disabled = flag;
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
    disposePlotCharts(ctx, body);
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
      if (option.value === 'grid') option.hidden = solver.value === 'fisher';
    }
    if (method.selectedOptions[0]?.hidden) method.value = 'none';
    curvature.hidden = method.value !== 'inla';
    point.textContent = status.textContent = '';
    const joint = jointMethod(), multiple = method.value === 'profiles';
    axis.hidden = !joint && !['profile', 'marginal', 'inla'].includes(method.value);
    other.hidden = !joint;
    gridInputs.hidden = method.value !== 'grid';
    gridToleranceField.hidden = minuit;
    level.hidden = axis.hidden && !multiple;
    if (level.hidden) level.value = '0.95';
    jointLevels.hidden = jointLevels.disabled = !joint;
    sigmaLevels.hidden = sigmaLevels.disabled = !joint;
    percent.hidden = level.hidden || level.value !== 'custom';
    custom.placeholder = joint ? '80, 95' : 'Level';
    detail.textContent = method.value === 'inla' ? (curvature.value === 'auto'
      ? 'Auto uses fixed Poisson Fisher when available above 32 free Gaussian coordinates. Otherwise it refits the field at each point.'
      : curvature.value === 'poisson'
      ? 'Fixed Poisson Fisher uses the field covariance at the MAP and one scoring step per grid point.'
      : 'INLA averages local Gaussian field estimates over the free hyperparameters.')
      : method.value === 'marginal' ? 'Nested Laplace approximates the marginal around one mode.'
      : method.value === 'grid' ? 'Refit at each pair of grid values. Use a fixed model vector or increasing comma-separated values for each axis.'
      : method.value === 'contour-profiles' ? 'The side plots profile one parameter at a time. The cross shows their 1σ intervals.'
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
    if (!gridInputs.hidden) {
      const fixed = fixedVectors(ctx);
      for (const { input, param } of gridAxes) {
        const key = rows[param.selectedIndex]?.name;
        if (input.dataset.param !== key) {
          input.dataset.param = key;
          const name = key + '_grid';
          input.value = fixed.has(name) || gridLabel(ctx, name, key) ? name : '';
        }
      }
    }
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
      // A model can supply nominal values in the order of the Start column.
      // Charted fits use internal coordinates instead of model parameters.
      const preset = name + '_fit_start';
      const start = !prepared.charted && fixedVectors(ctx, true).get(preset)?.();
      if (start && (start.length !== layout.length || !start.every(Number.isFinite))) {
        throw new Error(preset + ' must contain one finite value per fit coordinate.');
      }
      method.replaceChildren(new Option('Point only', 'none'), new Option('Curvature errors', 'hesse'));
      if (prepared.charted) {
        hint.textContent += ' Starts, fixed values and errors use free coordinates. The model point appears below.';
      } else if (objective.value === 'mle') {
        method.add(new Option('Profile likelihood', 'profile'));
        if (layout.length > 1) {
          method.add(new Option('Multiple profiles', 'profiles'));
          method.add(new Option('Joint contour', 'contour'));
          method.add(new Option('Contour with profiles', 'contour-profiles'));
        }
      } else {
        method.add(new Option('Nested Laplace', 'marginal'));
        if (prepared.gaussianBlocks?.length) method.add(new Option('INLA', 'inla'));
      }
      if (!prepared.charted && layout.length > 1) method.add(new Option('Profile grid', 'grid'));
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
      rows = layout.map((p, i) => parameter(start ? { ...p, start: start[i] } : p, i));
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
      const joint = jointMethod();
      const indices = joint ? [axis.selectedIndex, other.selectedIndex]
        : rows.flatMap((r, i) => r.profile.checked && !r.fixed.checked ? [i] : []);
      if (joint && indices.includes(-1)) throw new Error('Choose two free parameters.');
      if (!axis.hidden && axis.selectedIndex < 0) throw new Error('Choose a free parameter.');
      const levels = level.value === 'custom' && !level.hidden
        ? custom.value.split(',').map(p => Number(p.trim()) / 100) : level.value.split(',').map(Number);
      if (levels.some(p => !(p > 0 && p < 1))) throw new Error('Enter a percentage between 0 and 100, excluding both endpoints.');
      if (levels.length > 1 && !joint) throw new Error('Enter one percentage for this interval.');
      let gridValues: number[][] | undefined;
      const displayed: { name: string; axis: Float64Array }[] = [];
      if (method.value === 'grid') {
        const fixed = fixedVectors(ctx);
        gridValues = gridAxes.map(({ input }, k) => {
          const text = input.value.trim();
          const parameter = rows[indices[k]].name;
          const label = gridLabel(ctx, text, parameter);
          const record = label && ctx.derivationsState!.fixedValues.get(text);
          const plain = (field: string): number[] => FlatPPLEngine.orchestrator.valueToPlain(record[field]);
          const values = label ? plain(parameter) : fixed.get(text)?.() ?? text.split(',').map(s => s.trim() ? Number(s) : NaN);
          if (values.length < 2 || values.some((v, i) => !Number.isFinite(v) || (i > 0 && v <= values[i - 1]))) {
            throw new Error('Enter a fixed vector or at least two increasing numbers for each grid axis.');
          }
          const axis = Float64Array.from(label ? plain(label) : values);
          const direction = Math.sign(axis[1] - axis[0]);
          if (axis.length !== values.length || axis.some((v, i) => !Number.isFinite(v) || (i > 0 && (v - axis[i - 1]) * direction <= 0))) {
            throw new Error('Each grid value needs a plot coordinate. Plot coordinates must increase or decrease strictly.');
          }
          displayed.push({ name: label ?? parameter, axis });
          return values;
        });
        if (!usesMinuit() && !(gridTolerance.valueAsNumber > 0)) throw new Error('Enter a positive fit tolerance.');
        status.textContent = 'Profiling ' + gridValues[0].length + ' × ' + gridValues[1].length + ' grid points…';
      }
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
        uncertainty: gridValues ? 'grid' : joint ? 'contour' : method.value, contourProfiles: method.value === 'contour-profiles',
        gridAxes: gridValues, gridRestart: gridRestart.checked,
        tolerance: gridValues && !minuit ? gridTolerance.valueAsNumber : undefined,
        index: axis.selectedIndex, indices, mass: levels[0], levels,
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
      if (result.grid && gridValues) {
        const { deviance, best: fitted } = result.grid as ProfileGrid;
        const [{ axis: x, name: xName }, { axis: y, name: yName }] = displayed;
        const best = [x[gridValues[0].indexOf(fitted[0])], y[gridValues[1].indexOf(fitted[1])]];
        const curves = levels.map(mass => {
          const limit = -2 * Math.log1p(-mass);
          const segments = marchingSquares(deviance, x, y, limit);
          return { mass, limit, points: segments.flatMap(([a, b]) => [a, b, [NaN, NaN]]) };
        });
        status.append(document.createElement('br'), x.length + ' × ' + y.length + ' profile grid · Best grid point ('
          + best.map(format).join(', ') + ') · −2 Δ log ' + (objective.value === 'map' ? 'posterior' : 'likelihood')
          + ' from the grid maximum · 2D χ² thresholds');
        if (curves.some(c => !c.points.length)) status.append(' · Some levels do not cross the grid.');
        if (curves.some(c => c.points.length)) drawContours(ctx, plot, curves, xName, yName, best, undefined, [x, y]);
      }
      if (result.contours) {
        const curves: Contour[] = result.contours;
        const [i, j] = indices;
        status.append(document.createElement('br'), 'Joint asymptotic confidence contours · 2 degrees of freedom');
        const note = curves.find(c => c.note)?.note;
        if (note) status.append(' · ' + note);
        const sides: ContourProfile[] | undefined = result.contourProfiles;
        sides?.forEach((side, k) => {
          status.append(document.createElement('br'), rows[indices[k]].name + ' · 1σ [' + format(side.lower)
            + ', ' + format(side.upper) + '] ' + (side.note ?? side.curve.note ?? ''));
        });
        drawContours(ctx, plot, curves, rows[i].name, rows[j].name, [mode.position[i], mode.position[j]], sides);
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
    level.value = method.value === 'contour-profiles' || method.value === 'grid' ? sigmaLevels.value
      : method.value === 'contour' ? jointLevels.value
      : method.value.startsWith('profile') ? '0.682689492137' : '0.95';
    resetResults();
  };
  gridInputs.oninput = table.oninput = custom.oninput = axis.onchange = other.onchange = level.onchange = solver.onchange = curvature.onchange = resetResults;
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

/** Show the values at the constrained model point. Share a column between
 * the value readout and every trace that uses it, only within this fit. */
function showGenerated(ctx: Ctx, host: HTMLElement, measure: any, boundary: any, objective: string) {
  const panel = document.createElement('div');
  const columns = generatedColumns(ctx, measure, boundary, () => panel.isConnected);
  const fields = vectorFields(measure, ctx.currentPlotPlan!.name, true);
  if (!columns.size && !fields.size) return;
  const fixed = fixedVectors(ctx, true);
  const cache = new Map<string, Promise<number[]>>();
  function values(name: string) {
    if (!cache.has(name)) {
      const read = columns.get(name) ?? fields.get(name);
      cache.set(name, read ? read().then(m => Array.from<number>(m.samples)) : Promise.resolve(fixed.get(name)!()));
    }
    return cache.get(name)!;
  }
  const generated = Array.from(columns.keys());
  const names = generated.filter(name => {
    const type = ctx.derivationsState?.bindings.get(name)?.inferredType;
    return type?.kind === 'scalar' || type?.rank === 1;
  });
  for (const name of fields.keys()) if (!columns.has(name)) names.push(name);
  for (const name of fixed.keys()) if (!columns.has(name) && !fields.has(name)) names.push(name);

  const output = document.createElement('output');
  const picker = select('Generated quantity', generated.map(name => [name, name]));
  const scalar = generated.find(name => ctx.derivationsState?.bindings.get(name)?.inferredType?.kind === 'scalar');
  if (scalar) picker.value = scalar;
  const toggle = button('Plot curves');
  const add = button('Add curve');
  const heading = document.createElement('div');
  heading.className = 'fit-curve-controls';
  heading.append(columns.size ? 'Generated at ' + objective : 'Fitted at ' + objective, picker, toggle, add);
  host.append(heading, output, panel);
  picker.hidden = !columns.size;
  add.hidden = panel.hidden = true;
  toggle.hidden = !names.length;
  async function display() {
    const name = picker.value;
    output.textContent = '…';
    try {
      const data = await values(name);
      const scalar = ctx.derivationsState?.bindings.get(name)?.inferredType?.kind === 'scalar';
      if (picker.value === name) output.textContent = scalar ? format(data[0]) : '[' + data.map(format).join(', ') + ']';
    } catch (error) {
      if (picker.value === name) output.textContent = (error as Error).message;
    }
  }
  const chart = document.createElement('div');
  const message = document.createElement('div');
  message.setAttribute('role', 'status');
  panel.append(message, chart);
  const rows = new Set<Record<'x' | 'y' | 'style' | 'reference' | 'error', HTMLSelectElement>>();
  let revision = 0;
  picker.onchange = () => {
    const first = rows.values().next().value;
    if (first && names.includes(picker.value)) {
      first.y.value = picker.value;
      first.style.value = 'line';
      first.reference.hidden = first.error.hidden = true;
      first.x.value = '';
    }
    void display();
  };
  if (columns.size) void display();
  function addCurve(initial: string) {
    const row = document.createElement('div');
    row.className = 'fit-curve-controls';
    row.setAttribute('role', 'group');
    row.setAttribute('aria-label', 'Fit curve');
    const choices = names.map(name => [name, name]);
    const y = select('Y', [['', 'Choose quantity'], ...choices]);
    const x = select('X', [['', 'Index'], ...choices]);
    const style = select('Draw as', [
      ['line', 'Line'], ['scatter', 'Points'], ['step', 'Step'], ['bar', 'Bars'],
      ['errors', 'Points with errors'], ['residual', 'Residuals'], ['pull', 'Pulls'], ['ratio', 'Ratio'],
    ]);
    const reference = select('Reference', [['', 'Choose reference'], ...choices]);
    const error = select('Y uncertainty', [['', 'Choose uncertainty'], ...choices]);
    reference.hidden = error.hidden = true;
    const remove = button('×');
    remove.setAttribute('aria-label', 'Remove curve');
    y.value = initial;
    x.value = rows.values().next().value?.x.value ?? '';
    const entry = { x, y, style, reference, error };
    rows.add(entry);
    row.append('Y', y, 'X', x, style, reference, error, remove);
    panel.insertBefore(row, message);
    function updateStyle() {
      reference.hidden = !['residual', 'pull', 'ratio'].includes(style.value);
      error.hidden = style.value !== 'errors' && style.value !== 'pull';
      void draw();
    }
    y.onchange = () => {
      style.value = fixed.has(y.value) ? 'scatter' : 'line';
      updateStyle();
    };
    style.onchange = updateStyle;
    x.onchange = reference.onchange = error.onchange = draw;
    remove.onclick = () => { rows.delete(entry); row.remove(); void draw(); };
    if (initial) void draw();
    else y.focus();
  }
  add.onclick = () => addCurve('');
  toggle.onclick = () => {
    const show = panel.hidden;
    toggle.textContent = show ? (columns.size ? 'Values' : 'Hide curves') : 'Plot curves';
    picker.hidden = show || !columns.size;
    output.hidden = show;
    add.hidden = panel.hidden = !show;
    if (!show) {
      revision++;
      echarts.getInstanceByDom(chart)?.dispose();
      const first = rows.values().next().value;
      if (first && columns.has(first.y.value) && picker.value !== first.y.value) {
        picker.value = first.y.value;
        void display();
      }
    } else if (!rows.size) {
      addCurve(names.includes(picker.value) ? picker.value : names[0]);
    } else void draw();
  };

  // Keep the separate likelihood profile or contour in ctx.plotEchart.
  // The frame already resizes and disposes additional charts by host.
  async function draw() {
    const current = ++revision;
    const selected = Array.from(rows, r => ({
      x: r.x.value, y: r.y.value, style: r.style.value,
      reference: r.reference.hidden ? undefined : r.reference.value,
      error: r.error.hidden ? undefined : r.error.value,
    })).filter(r => r.y);
    echarts.getInstanceByDom(chart)?.dispose();
    chart.style.height = '';
    message.textContent = selected.length ? 'Evaluating…' : 'Choose a quantity to plot.';
    if (!selected.length) return;
    try {
      const ink = plotInk(ctx);
      const palette = [ink.distribution, ink.quantile, '#18a38d', '#a16cc9', '#b99428'];
      const series = await Promise.all(selected.map(async ({ x, y, style, reference, error }, i) => {
        if (reference === '') throw new Error('Choose a reference for ' + y + '.');
        if (error === '') throw new Error('Choose a Y uncertainty for ' + y + '.');
        const [ys, xs, refs, errors] = await Promise.all([
          values(y), x ? values(x) : undefined, reference ? values(reference) : undefined, error ? values(error) : undefined,
        ]);
        for (const extra of [refs, errors]) {
          if (extra && extra.length !== 1 && extra.length !== ys.length) {
            throw new Error('Choose a scalar or a vector with ' + ys.length + ' values for ' + y + '.');
          }
        }
        if (errors?.some(v => !Number.isFinite(v) || v < 0 || (v === 0 && style === 'pull'))) {
          throw new Error(style === 'pull' ? 'Pulls need positive uncertainties.' : 'Error bars need nonnegative uncertainties.');
        }
        const data = fitCurveData(y, ys, x, xs).map((pair, j) => {
          if (!pair) return null;
          const [u, v] = pair;
          const sd = errors?.[errors.length === 1 ? 0 : j] ?? 1;
          if (style === 'errors') return [u, v, v - sd, v + sd];
          if (!refs) return pair;
          const ref = refs[refs.length === 1 ? 0 : j];
          if (!Number.isFinite(ref)) return null;
          const value = style === 'ratio' ? v / ref : (v - ref) / sd;
          return Number.isFinite(value) ? [u, value] : null;
        });
        const name = style === 'pull' ? '(' + y + ' − ' + reference + ') / ' + error
          : reference ? y + (style === 'ratio' ? ' / ' : ' − ') + reference : y;
        const color = palette[i % palette.length];
        if (style === 'errors') return errorBars(name, data, color);
        const type = style === 'step' || style === 'line' ? 'line' : style === 'bar' ? 'bar' : 'scatter';
        return { name, type, data, itemStyle: { color }, step: style === 'step' ? 'middle' : false,
          showSymbol: style === 'line' && data.length <= 60, symbolSize: type === 'line' ? 5 : 8 };
      }));
      if (current !== revision || !chart.isConnected) return;
      const axis = selected[0].x;
      const shared = selected.every(row => row.x === axis);
      if (!shared) series.forEach((s, i) => { s.name += ' vs ' + (selected[i].x || 'Index'); });
      const fg = getComputedStyle(panel).color;
      message.textContent = '';
      chart.style.height = 'clamp(240px, 35vh, 420px)';
      echarts.init(chart).setOption({
        animation: false, textStyle: { color: fg },
        tooltip: { trigger: 'item', renderMode: 'richText', formatter: (p: any) =>
          p.seriesName + '[' + (p.dataIndex + 1) + ']\n' + p.data.map(format).join(', ') },
        grid: { containLabel: true, left: 8, right: 18, top: 38, bottom: 38 },
        legend: { type: 'scroll', top: 0, textStyle: { color: fg } },
        xAxis: { type: 'value', scale: true, minInterval: shared && !axis ? 1 : undefined,
          name: shared ? axis || 'Index' : '', nameLocation: 'center', nameGap: 25, axisLine: { onZero: false } },
        yAxis: { type: 'value', scale: !selected.some(r => r.style === 'bar'), axisLine: { onZero: false } },
        series,
      });
    } catch (error) {
      if (current === revision) message.textContent = (error as Error).message;
    }
  }
}

/** Include both error endpoints when ECharts computes the vertical extent. */
function errorBars(name: string, data: (number[] | null)[], color: string) {
  return { name, data, type: 'custom', itemStyle: { color }, encode: { x: 0, y: [1, 2, 3] },
    renderItem: ({ dataIndex }: any, api: any) => {
      const point = data[dataIndex];
      if (!point) return;
      const [x, y] = api.coord(point);
      const lo = api.coord([point[0], point[2]])[1], hi = api.coord([point[0], point[3]])[1];
      const line = (x1: number, y1: number, x2: number, y2: number) =>
        ({ type: 'line', shape: { x1, y1, x2, y2 }, style: { stroke: color, lineWidth: 1.5 } });
      return { type: 'group', children: [line(x, lo, x, hi), line(x - 4, lo, x + 4, lo), line(x - 4, hi, x + 4, hi),
        { type: 'circle', shape: { cx: x, cy: y, r: 3 }, style: { fill: color } }] };
    } };
}

/** Pair components in model order (§07 get). Sorting X would break a parametric curve. */
function fitCurveData(y: string, ys: number[], x: string, xs?: number[]) {
  if (xs && xs.length !== ys.length) {
    throw new Error(x + ' has ' + xs.length + ' values and ' + y + ' has ' + ys.length + '. Choose equal lengths.');
  }
  return ys.map((v, i) => {
    const u = xs ? xs[i] : i + 1;
    return Number.isFinite(u) && Number.isFinite(v) ? [u, v] : null;
  });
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

/** Draw a joint profile relative to the continuous or grid maximum. */
function drawContours(ctx: Ctx, plot: HTMLElement, contours: Contour[], x: string, y: string, best: number[],
                      sides?: ContourProfile[], grid?: [Float64Array, Float64Array]) {
  const marker = grid ? 'Best grid point' : 'MLE';
  plot.style.height = sides || grid ? 'clamp(360px, 55vh, 560px)' : '300px';
  const fg = getComputedStyle(plot).color;
  const chart = ctx.plotEchart = echarts.init(plot);
  const axis = { type: 'value', scale: true, axisLine: { onZero: false },
    axisLabel: { hideOverlap: true, formatter: (v: number) => String(+v.toPrecision(4)) } };
  const colors = ['#d95d46', '#159c86', '#4376d2', '#a16cc9', '#b99428'];
  const levels = [...contours].sort((a, b) => a.mass - b.mass);
  const names = levels.map(c => {
    const sigma = [0.682689492137, 0.954499736104, 0.997300203937].indexOf(c.mass);
    return sigma < 0 ? +(100 * c.mass).toPrecision(8) + '%' : (sigma + 1) + 'σ';
  });
  const series: any[] = levels.map((c, i) => ({
    type: 'line', name: names[i], data: c.points, showSymbol: false, lineStyle: { width: 2 },
    itemStyle: { color: colors[i % colors.length] },
  }));
  series.push({ type: 'scatter', name: marker, data: [best], symbol: 'diamond', symbolSize: 10,
    itemStyle: { color: fg }, z: 5 });
  const grids: any[] = [{ left: 12, right: 20, top: 56, bottom: 38, containLabel: true }];
  const xs: any[] = [{ ...axis, name: x, nameLocation: 'center', nameGap: 28 }];
  const ys: any[] = [{ ...axis, name: y, nameLocation: 'end', nameGap: 10 }];
  if (grid) {
    grid.forEach((v, k) => {
      const a = v[0], b = v[v.length - 1];
      Object.assign(k ? ys[0] : xs[0], { min: Math.min(a, b), max: Math.max(a, b) });
    });
  }
  if (sides) {
    // All three panels use identical coordinate ranges on shared axes.
    const left = 72, right = '23%', top = '28%', bottom = 52;
    grids[0] = { left, right, top, bottom };
    grids.push({ left, right, top: 42, bottom: '72%' }, { left: '77%', right: 14, top, bottom });
    Object.assign(ys[0], { nameLocation: 'center', nameGap: 52 });
    const ratio = { type: 'value', name: 'Δχ²', nameLocation: 'center', nameGap: 28, min: 0, splitNumber: 3,
      axisLabel: { hideOverlap: true, showMinLabel: false } };
    sides.forEach(({ curve, lower, upper }, k) => {
      const extent = levels.flatMap(c => c.points.map(p => p[k]));
      const shared = { min: Math.min(curve.lower, ...extent), max: Math.max(curve.upper, ...extent),
        axisLabel: { ...axis.axisLabel, showMinLabel: false, showMaxLabel: false } };
      Object.assign(k ? ys[0] : xs[0], shared);
      const gridIndex = k + 1;
      const hidden = { ...axis, ...shared, axisLabel: { show: false } };
      xs.push({ gridIndex, ...(k ? ratio : hidden) });
      ys.push({ gridIndex, ...(k ? hidden : ratio) });
      const pair = (v: number, w: number) => k ? [w, v] : [v, w];
      series.push({ type: 'line', name: k ? y : x, xAxisIndex: gridIndex, yAxisIndex: gridIndex,
        showSymbol: false, data: curve.x.map((v, i) => pair(v, curve.y[i])), itemStyle: { color: colors[2] } },
      { type: 'line', name: 'MLE', data: [pair(lower, best[1 - k]), pair(upper, best[1 - k])],
        showSymbol: false, lineStyle: { color: fg, width: 2 }, z: 4 });
    });
    // These are closed parametric curves. An area chart would fill to the axis.
    levels.forEach((c, i) => {
      const color = colors[i % colors.length];
      series.unshift({ type: 'custom', name: names[i], data: [best], silent: true, z: 1,
        itemStyle: { color }, renderItem: (_: unknown, api: any) => ({
          type: 'polygon', shape: { points: c.points.map(p => api.coord(p)) },
          style: { fill: color, opacity: 0.65 },
        }) });
    });
  }
  chart.setOption({
    animation: false, textStyle: { color: fg }, tooltip: { trigger: 'item', renderMode: 'richText' },
    legend: { data: [...names, marker], type: 'scroll', top: 0, textStyle: { color: fg } },
    grid: grids, xAxis: xs, yAxis: ys, series,
  });
}
