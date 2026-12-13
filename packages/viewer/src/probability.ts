// The numeric controls and the draggable rules use one probability calculation.
import { prob, type Series, type Threshold } from './comparison-stats.js';
import { fmt } from './distribution-plots.js';
import { valueScales, type AxisOptions } from './plot-axes.js';
import type { PlotLevels } from './types';

type Quantity = { cfg: Threshold; live: Series[]; axis?: AxisOptions; onCutChange?(host: HTMLElement): void };
const projection = (q: Quantity) => valueScales[q.axis?.scale ?? 'identity'];
export const pct = (x: number) => fmt(100 * x) + '%';

export function placeCutLabels(host: HTMLElement) {
  for (const graph of Array.from(host.querySelectorAll(':is(.cp-graph,.plot-rules):has([data-cut="high"])'))) {
    const [a, b] = Array.from(graph.querySelectorAll('.cp-rule span'), (el) => el.getBoundingClientRect());
    graph.classList.toggle('cp-stagger', a.right + 5 > b.left && b.right + 5 > a.left);
  }
}
export const cutText = (x: number) => String(+x.toPrecision(8));
export function condition(cfg: Threshold) {
  const { op, cut, high } = cfg;
  return op === 'between'
    ? `${cutText(Math.min(cut, high))} ≤ x ≤ ${cutText(Math.max(cut, high))}`
    : `x ${op} ${cutText(cut)}`;
}
function rulePosition(x: number, lo: number, hi: number) {
  const p = (100 * (x - lo)) / (hi - lo);
  const anchor = Math.min(50, 4 * p) + Math.max(0, 4 * p - 350);
  return 'left:' + p + '%;--label-x:' + -anchor + '%';
}
export function mark(q: Quantity, lo: number, hi: number) {
  return (q.cfg.op === 'between' ? ['cut', 'high'] : ['cut'])
    .map((key) => {
      const x = key === 'cut' ? q.cfg.cut : q.cfg.high;
      const point = projection(q).forward(x);
      return `<div class="cp-rule" data-cut="${key}" data-lo="${lo}" data-hi="${hi}" style="${Number.isFinite(point) ? rulePosition(point, lo, hi) : ''}" ${point >= lo && point <= hi ? '' : 'hidden'}><span>${cutText(x)}</span></div>`;
    })
    .join('');
}
// Moving the threshold changes only the rules and probabilities, never the draws or curves.
export function moveCut(host: HTMLElement, q: Quantity, key: 'cut' | 'high', value: number, editing = false) {
  q.cfg[key] = value;
  const field = host.querySelector<HTMLInputElement>('[data-setting="' + key + '"]')!;
  if (!editing) field.value = cutText(value);
  field.title = String(value);
  const slider = host.querySelector<HTMLInputElement>('.cp-drag');
  if (slider && key === 'cut') slider.value = String(value);
  host.querySelectorAll<HTMLElement>('[data-cut="' + key + '"]').forEach((line) => {
    const lo = +line.dataset.lo!,
      hi = +line.dataset.hi!;
    const point = projection(q).forward(value);
    line.hidden = !(point >= lo && point <= hi);
    line.style.cssText = line.hidden ? '' : rulePosition(point, lo, hi);
    line.firstElementChild!.textContent = cutText(value);
  });
  if (q.cfg.op === 'between') placeCutLabels(host);
  const header = host.querySelector('.cp-stat thead th:last-child');
  if (header) header.textContent = 'P(' + condition(q.cfg) + ')';
  host.querySelectorAll('.cp-prob').forEach((cell, i) => (cell.textContent = pct(prob(q.live[i], q.cfg))));
  q.onCutChange?.(host);
}
export function dragThreshold(e: PointerEvent, host: HTMLElement, graph: HTMLElement, q: Quantity) {
  const line = graph.querySelector<HTMLElement>('.cp-rule');
  if (!line || e.button !== 0 || !e.isPrimary) return;
  const rect = graph.getBoundingClientRect(),
    left = rect.left + graph.clientLeft,
    width = rect.width - graph.clientLeft;
  const lo = +line.dataset.lo!,
    hi = +line.dataset.hi!,
    scale = (hi - lo) / width;
  const { forward, inverse } = projection(q);
  const clamp = (x: number) => Math.max(lo, Math.min(hi, x));
  const at = clamp(lo + (e.clientX - left) * scale);
  const target = (e.target as Element).closest<HTMLElement>('[data-cut]')?.dataset.cut;
  const distance = (x: number) => Number.isFinite(forward(x)) ? Math.abs(forward(x) - at) : Infinity;
  const key = target === 'high' || (!target && q.cfg.op === 'between' && distance(q.cfg.high) < distance(q.cfg.cut)) ? 'high' : 'cut';
  let last = e.clientX;
  e.preventDefault();
  graph.setPointerCapture(e.pointerId);
  if (!target && !e.shiftKey) moveCut(host, q, key, inverse(at));
  graph.onpointermove = (ev: PointerEvent) => {
    if (ev.pointerId !== e.pointerId) return;
    const delta = (ev.clientX - last) * scale * (ev.shiftKey ? 0.05 : 1);
    last = ev.clientX;
    const start = forward(q.cfg[key]);
    moveCut(host, q, key, inverse(clamp((Number.isFinite(start) ? start : at) + delta)));
  };
  graph.onlostpointercapture = () => {
    graph.onpointermove = graph.onlostpointercapture = null;
  };
}

// Keep the same thresholds when changing plot type or quantiles. The overlay
// follows the visible axis extent, including chart zoom and panel resizing.
export function singleProbability(host: HTMLElement, controls: HTMLElement, plot: HTMLElement, chart: any,
  levels: PlotLevels, key: string, label: string, a: Series, axis: AxisOptions) {
  if (levels.threshold?.key !== key) {
    levels.threshold = { key, op: '>', cut: a.q(0.5), high: a.q(0.75) };
  }
  const cfg = levels.threshold;
  const q = { cfg, live: [a], axis };
  const group = document.createElement('span');
  group.className = 'plot-probability';
  const op = document.createElement('select');
  op.setAttribute('aria-label', 'Probability condition');
  for (const value of ['>', '<', 'between', 'off']) {
    const option = document.createElement('option');
    option.value = value;
    option.textContent = value === 'off' ? 'Off' : value;
    op.appendChild(option);
  }
  op.value = cfg.hidden ? 'off' : cfg.op;
  function input(k: 'cut' | 'high') {
    const input = document.createElement('input');
    input.type = 'number';
    input.step = 'any';
    input.setAttribute('data-setting', k);
    input.setAttribute('aria-label', (k === 'high' ? 'Upper threshold for ' : 'Threshold for ') + label);
    input.value = cutText(cfg[k]);
    input.title = String(cfg[k]);
    input.addEventListener('focus', () => {
      input.value = String(cfg[k]);
      input.select();
    });
    input.addEventListener('input', () => {
      if (Number.isFinite(input.valueAsNumber)) moveCut(host, q, k, input.valueAsNumber, true);
    });
    input.addEventListener('keydown', e => {
      if (e.key === 'Enter') input.blur();
      if (e.key !== 'ArrowUp' && e.key !== 'ArrowDown') return;
      e.preventDefault();
      const [lo, hi] = chart.getModel().getComponent('xAxis').axis.scale.getExtent();
      const step = (hi - lo) / rules.clientWidth * (e.shiftKey ? 0.05 : 1);
      const { forward, inverse } = projection(q);
      const at = forward(cfg[k]);
      const next = inverse(Number.isFinite(at) ? at + (e.key === 'ArrowUp' ? step : -step) : lo);
      if (Number.isFinite(next)) moveCut(host, q, k, next);
    });
    input.addEventListener('blur', () => { input.value = cutText(cfg[k]); });
    return input;
  }
  const lower = input('cut'), upper = input('high');
  const and = document.createElement('span');
  and.textContent = 'and';
  const output = document.createElement('output');
  output.className = 'cp-prob';
  const title = document.createElement('span');
  title.className = 'plot-probability-title';
  title.textContent = 'Probability';
  group.append(title, op, lower, and, upper, output);
  controls.appendChild(group);
  const rules = document.createElement('div');
  rules.className = 'plot-rules';
  rules.title = 'Drag the threshold. Hold Shift for finer control.';
  rules.addEventListener('pointerdown', e => dragThreshold(e, host, rules, q));
  plot.appendChild(rules);
  let frame = '';
  function position() {
    if (cfg.hidden) return;
    const model = chart.getModel();
    const { x, y, width, height } = model.getComponent('grid').coordinateSystem.getRect();
    const [lo, hi] = model.getComponent('xAxis').axis.scale.getExtent();
    const next = [x, y, width, height, lo, hi, axis.scale].join();
    if (next === frame) return;
    frame = next;
    Object.assign(rules.style, { left: x + 'px', top: y + 'px', width: width + 'px', height: height + 'px' });
    rules.innerHTML = mark(q, lo, hi);
    if (cfg.op === 'between') placeCutLabels(host);
  }
  function update() {
    and.hidden = upper.hidden = op.value !== 'between';
    lower.hidden = output.hidden = rules.hidden = !!cfg.hidden;
    output.textContent = pct(prob(a, cfg));
  }
  op.addEventListener('change', () => {
    cfg.hidden = op.value === 'off';
    if (!cfg.hidden) cfg.op = op.value as Threshold['op'];
    update();
    frame = '';
    chart.resize();
    position();
  });
  update();
  chart.on('rendered', position);
}
