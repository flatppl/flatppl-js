import { plotInk } from './palette.js';
// The same full-width distribution for a scalar binding and a row in Overview.
import { autoBandwidth, densityBins, kde, sampleSeries } from './comparison-stats.js';
import { fmt } from './distribution-plots.js';
import { axisOptions, axisRange, axisLabel, valueScales, type AxisMenu } from './plot-axes.js';
import { plotLevels } from './plot-levels.js';
import { singleProbability } from './probability.js';
import { atomBars, plotWeights, type Axis } from './render-overview.js';
import type { Ctx } from './types';
import { formatScalar, hasRows, plotZoomOptions } from './util.js';

export function renderDistribution(ctx: Ctx, host: HTMLElement, axis: Axis, measure: any,
  discrete: boolean, editor: AxisMenu, density?: { xs: number[]; ys: number[] } | null,
  check?: { observed: number; controls: HTMLElement }) {
  const observed = check?.observed;
  const values = axis.samples;
  if (!values.length || !values.every(Number.isFinite)) {
    host.textContent = 'No finite sample series for ' + axis.label + '.';
    return;
  }
  const logs: Float64Array | undefined = measure?.logWeights?.length === values.length ? measure.logWeights : undefined;
  const key = ctx.currentPlotBindingName;
  const cached = key ? ctx.seriesCache?.get(key) : undefined;
  const a = cached && cached.samples === values ? cached.series : sampleSeries(values, plotWeights(logs), axis.label, discrete ? 'discrete' : 'linear');
  if (key && measure?.samples === values) ctx.seriesCache?.set(key, { samples: values, series: a });
  // Compare shows probability distributions. Preserve the actual measure mass in Plots.
  const mass = logs && observed === undefined ? logs.reduce((sum, w) => sum + Math.exp(w), 0) : 1;
  const point = a.q(0) === a.q(1);
  const atoms = discrete || point;
  const levels = plotLevels(ctx);
  const qs = levels.quantiles;
  // A separate spike per integer stops being readable for wide count data.
  // Keep exact mass and CDF views available alongside the binned default.
  const wide = discrete && !point && a.q(1) - a.q(0) > 256 && atomBars(a).length > 128;
  const full = levels.full || (atoms && !wide) || hasRows(ctx, measure) || values.length < 200;
  let lo = a.q(full ? 0 : Math.min(0.005, qs[0]));
  let hi = a.q(full ? 1 : Math.max(0.995, qs[qs.length - 1]));
  if (hi === lo) { lo = a.q(0); hi = a.q(1); }
  if (observed !== undefined) {
    lo = Math.min(lo, observed);
    hi = Math.max(hi, observed);
  }
  const id = check ? 'prediction:' + axis.label : axis.key;
  const xAxis = axisOptions(ctx, 'value', id);
  const controls = check?.controls ?? document.createElement('div');
  controls.className = 'plot-detail';
  const name = document.createElement('code');
  name.textContent = name.title = axis.label;
  const kind = document.createElement('select');
  kind.setAttribute('aria-label', 'Distribution plot');
  for (const label of (wide ? ['Histogram', 'Mass', 'ECDF'] : atoms ? ['Mass', 'ECDF'] : ['Histogram', 'KDE', 'ECDF'])) {
    const option = document.createElement('option');
    option.textContent = option.value = label;
    kind.appendChild(option);
  }
  const label = document.createElement('label');
  const field = document.createElement('input');
  field.type = 'number';
  field.min = field.step = '1';
  field.value = String(levels.bins);
  field.required = true;
  const adjust = document.createElement('span');
  adjust.className = 'plot-adjust';
  const auto = document.createElement('button');
  auto.textContent = 'Auto';
  const markers = document.createElement('span');
  markers.className = 'plot-values';
  if (observed !== undefined) {
    const mark = document.createElement('span');
    mark.textContent = 'Observed ' + fmt(observed) + ' · P(X ≤ obs) ' + fmt(100 * a.below(observed, true)) + '%';
    mark.className = 'plot-median';
    markers.appendChild(mark);
  }
  if (!check) for (const p of qs) {
    const mark = document.createElement('span');
    mark.textContent = 'Q' + p + ' ' + fmt(a.q(p));
    if (p === 0.5) mark.className = 'plot-median';
    markers.appendChild(mark);
  }
  if (!check) controls.appendChild(name);
  controls.append(kind, label, adjust, auto);
  if (!check && ctx.inspect && key && ctx.derivationsState?.derivations[key]?.kind==='bayesupdate') {
    const button=document.createElement('button');
    button.type='button';
    button.textContent='Inspect';
    button.onclick=()=>ctx.inspect.open(undefined,key,axis.key);
    controls.append(button);
  }
  const plot = document.createElement('div');
  plot.className = 'plot-detail-chart';
  host.style.display = 'flex';
  host.style.flexDirection = 'column';
  host.style.overflow = 'auto';
  if (!check) host.appendChild(controls);
  const notice = document.createElement('span');
  notice.setAttribute('role', 'status');
  host.append(notice, plot);
  const chart = ctx.plotEchart = echarts.init(plot);
  if (!check) singleProbability(host, controls, plot, chart, levels, key + '/' + axis.key, axis.label, a, xAxis);
  controls.appendChild(markers);
  if (levels.distribution === 'ECDF' || (levels.distribution === 'KDE' && !atoms)) kind.value = levels.distribution;
  const h = autoBandwidth(a, lo, hi);
  let bandwidth = h;
  function paint() {
    const yAxis = axisOptions(ctx, kind.value === 'ECDF' ? 'cumulative' : 'density', id);
    editor.set([['X', xAxis], ['Y', yAxis]], 'pair', paint);
    const offset = atoms ? 0.5 : 0;
    let x;
    try {
      x = axisRange(xAxis, lo - offset, hi + offset, [a.x, observed === undefined ? [] : [observed]]);
    } catch (error) {
      notice.textContent = error instanceof Error ? error.message : String(error);
      plot.hidden = true;
      return;
    }
    plot.hidden = false;
    notice.textContent = '';
    const cropped = x.lo > a.q(0) || x.hi < a.q(1);
    // Expand a trimmed plot if explicit bounds request the tails. A narrower
    // window clips the existing curve without normalizing it a second time.
    const from = Math.max(a.q(0), Math.min(lo, x.lo)), to = Math.min(a.q(1), Math.max(hi, x.hi));
    const bins = levels.bins;
    const smooth = kind.value === 'KDE', ecdf = kind.value === 'ECDF';
    const fg = getComputedStyle(document.body).color;
    const ink = plotInk(ctx).distribution;
    const rose = plotInk(ctx).quantile;
    label.hidden = ecdf || kind.value === 'Mass';
    adjust.hidden = auto.hidden = !smooth;
    const title = smooth ? 'Bandwidth' : 'Bins';
    if (field.getAttribute('aria-label') !== title) label.replaceChildren(title + ' ', field);
    field.setAttribute('aria-label', title);
    field.min = smooth ? '5e-324' : '1';
    field.step = smooth ? 'any' : '1';
    field.max = smooth ? '' : String(Number.MAX_SAFE_INTEGER);
    field.value = String(smooth ? +bandwidth.toPrecision(6) : bins);
    const series: any[] = [];
    if (ecdf) {
      const pairs = [[Math.min(x.lo, from), a.below(Math.min(x.lo, from))]];
      for (let j = 0; j < a.x.length; j++) {
        const x = a.x[j];
        if (x >= from && x <= to && x !== a.x[j + 1]) pairs.push([x, a.below(x, true)]);
      }
      if (x.hi > to) pairs.push([x.hi, a.below(to, true)]);
      series.push({ type: 'line', name: 'Cumulative probability', step: 'end', symbol: 'none',
        data: pairs, lineStyle: { color: ink, width: 1.8 } });
    } else if (kind.value === 'Mass') {
      series.push({ type: 'bar', name: 'Mass', data: atomBars(a).map(([v, p]) => [v, p * mass]),
        barMaxWidth: 42, barMinWidth: 1, itemStyle: { color: ink, opacity: 0.75 } });
    } else if (smooth) {
      const points = kde(a, from, to, bandwidth);
      series.push({ type: 'line', name: 'KDE', symbol: 'none', data: points?.map(([x, v]) => [x, v * mass]),
        lineStyle: { color: ink, width: 1.8 }, areaStyle: { color: ink, opacity: 0.12 } });
    } else {
      const dx = (to - from) / bins;
      const pairs = [[from, 0]];
      let next = 0;
      for (const [j, height] of densityBins(a, from, to, bins)) {
        const left = from + j * dx;
        if (j > next) pairs.push([from + next * dx, 0], [left, 0]);
        pairs.push([left, height * mass], [left + dx, height * mass]);
        next = j + 1;
      }
      pairs.push([from + next * dx, 0], [to, 0]);
      series.push({ type: 'line', name: 'Histogram', data: pairs, symbol: 'none',
        lineStyle: { color: ink, width: 1.8 }, areaStyle: { color: ink, opacity: 0.16 } });
    }
    if (density?.xs?.length && !ecdf) {
      series.push({ type: discrete ? 'scatter' : 'line', name: 'Analytic', symbol: discrete ? 'circle' : 'none',
        data: Array.from(density.xs, (x, i) => [x, density.ys[i]]),
        itemStyle: { color: rose }, lineStyle: { color: rose, width: 2 } });
    }
    const y = valueScales[yAxis.scale];
    let floor = yAxis.min ?? 0;
    if (yAxis.min == null && yAxis.max != null && yAxis.max <= 0) floor = yAxis.max - 1;
    if (yAxis.scale === 'log' && !floor) {
      let smallest = Infinity;
      for (const curve of series) for (const [, v] of curve.data ?? []) {
        if (v > 0) smallest = Math.min(smallest, v);
      }
      floor = Number.isFinite(smallest) ? smallest / 2 || smallest : 1e-6;
      if (yAxis.max != null && floor >= yAxis.max) floor = yAxis.max / 10;
    }
    // Project the existing density, ECDF or mass. A zero-height bin touches
    // the bottom of a log plot. Keep raw values for the tooltip.
    if (xAxis.scale !== 'identity' || yAxis.scale !== 'identity') for (const curve of series) {
      curve.data = (curve.data ?? []).map(([u, v]: number[]) => {
        const px = x.forward(u), py = y.forward(v);
        if (!Number.isFinite(px) && (atoms || curve.name === 'Analytic')) return null;
        return { value: [Number.isFinite(px) ? px : x.min - 1, Number.isFinite(py) ? py : y.forward(floor)], raw: [u, v] };
      }).filter(Boolean);
      if (curve.areaStyle && yAxis.scale === 'log') curve.areaStyle.origin = 'start';
    }
    series.push({ type: 'line', symbol: 'none', silent: true, data: [],
      markLine: { silent: true, animation: false, symbol: 'none', label: { show: false },
        lineStyle: { color: observed === undefined ? rose : ink, width: 1.4 }, data: qs.filter(p => Number.isFinite(x.forward(a.q(p)))).map(p => ({ xAxis: x.forward(a.q(p)),
          lineStyle: { type: p === 0.5 ? 'solid' : 'dashed', opacity: p === 0.5 ? 1 : 0.66 } })) } });
    if (observed !== undefined && Number.isFinite(x.forward(observed))) {
      series.push({ type: 'line', symbol: 'none', data: [], silent: true, markLine: {
        symbol: 'none', label: { show: false }, lineStyle: { type: 'solid', color: rose, width: 2.5 },
        data: [{ xAxis: x.forward(observed) }] } });
    }
    const zoom = plotZoomOptions(fg);
    const axisStyle = { type: 'value', axisLabel: { color: fg, hideOverlap: true, formatter: formatScalar },
      axisLine: { show: true, onZero: false, lineStyle: { color: fg, opacity: 0.45 } } };
    chart.setOption({
      animation: false, ...zoom, grid: { left: 58, right: 24, top: 37, bottom: 28 },
      tooltip: { trigger: 'axis', confine: true, renderMode: 'richText', formatter: (items: any[]) =>
        items.map(item => {
          const [u, v] = item.data.raw ?? item.value;
          return item.seriesName + '  ' + formatScalar(u) + ' · ' + formatScalar(v);
        }).join('\n') },
      legend: { show: !!density?.xs?.length && !ecdf, data: [series[0].name, 'Analytic'], top: 2, left: 128,
        type: 'scroll', right: cropped ? 85 : 8, textStyle: { color: fg, fontSize: 11 } },
      title: { text: cropped ? fmt(100 * (a.below(x.hi, true) - a.below(x.lo))) + '% in range' : '',
        top: 4, right: 6, textStyle: { color: fg, fontSize: 11, fontWeight: 'normal' } },
      xAxis: { ...axisStyle, min: x.min, max: x.max, minInterval: discrete && xAxis.scale === 'identity' ? 1 : null,
        axisLabel: { ...axisStyle.axisLabel, formatter: axisLabel(xAxis), showMinLabel: !atoms, showMaxLabel: !atoms }, splitLine: { show: false } },
      yAxis: { ...axisStyle, min: y.forward(floor), max: yAxis.max == null ? undefined : y.forward(yAxis.max),
        startValue: yAxis.scale === 'log' ? y.forward(floor) : 0,
        axisLabel: { ...axisStyle.axisLabel, formatter: axisLabel(yAxis) }, scale: true, splitNumber: 4, splitLine: { lineStyle: { color: fg, opacity: 0.14 } } },
      series,
    }, true);
    chart.resize?.();
  }
  field.addEventListener('change', () => {
    if (kind.value === 'KDE') {
      if (!(field.valueAsNumber > 0)) { field.reportValidity(); return; }
      bandwidth = field.valueAsNumber;
    } else {
      if (!field.checkValidity()) { field.reportValidity(); return; }
      levels.bins = field.valueAsNumber;
    }
    paint();
  });
  function step(direction: number) {
    bandwidth = Math.max(h / 20, bandwidth + direction * h / 20);
    paint();
  }
  for (const dir of [1, -1]) {
    const button = document.createElement('button');
    button.type = 'button';
    button.setAttribute('aria-label', dir === 1 ? 'Increase bandwidth' : 'Decrease bandwidth');
    button.title = 'Adjust by 5% of the default bandwidth';
    button.textContent = dir === 1 ? '▴' : '▾';
    button.addEventListener('click', () => step(dir));
    adjust.appendChild(button);
  }
  field.addEventListener('keydown', e => {
    if (e.key === 'Enter') { field.blur(); return; }
    if (kind.value !== 'KDE' || !['ArrowUp', 'ArrowDown'].includes(e.key)) return;
    e.preventDefault();
    step(e.key === 'ArrowUp' ? 1 : -1);
  });
  auto.addEventListener('click', () => { bandwidth = h; paint(); });
  kind.addEventListener('change', () => { levels.distribution = kind.value; paint(); });
  paint();
}
