// Distributions on a shared vertical scale, the corner matrix and paired scatter.
import { plotColor, plotInk } from './palette.js';
import { densityContours } from './contour2d.js';
import { contourLines } from './render-field.js';
import { quickBounds, fmt } from './distribution-plots.js';
import { nameSeed } from './orchestration.js';
import { listScalarAxes, makeMainThreadPrng, renderDocTitle } from './util.js';
import { kde, sampleSeries, type Series } from './comparison-stats.js';
import { atomBars, plotWeights, isDiscrete, type Axis } from './render-overview.js';
import { axisOptions, axisRange, axisLabel } from './plot-axes.js';
import { plotLevels } from './plot-levels.js';
import { esc, formatScalar, hasRows, plotZoomOptions } from './util.js';
import type { Ctx } from './types';

/** Each column shares the value axis. Only the width of each violin is normalized. */
export function renderMarginals(ctx: Ctx, host: HTMLElement, measure: any, binding: string, axes: Axis[]) {
  const { marginal, quick, quantiles, full } = plotLevels(ctx);
  const kind = marginal ?? quick;
  const weights = plotWeights(measure.logWeights);
  const discrete = axes.map(axis => isDiscrete(ctx, axis));
  const data = axes.map((axis, i) => axis.samples.length && axis.samples.every((x,j) => weights?.[j] === 0 || Number.isFinite(x))
    ? sampleSeries(axis.samples, weights, axis.label, discrete[i] ? 'discrete' : 'linear') : null);
  const live = data.filter((a): a is Series => !!a);
  if (!live.length) {
    host.textContent = axes.length ? 'No finite values to plot.' : 'Select a quantity to plot.';
    return;
  }
  const options = axisOptions(ctx, 'marginals');
  const [start, end] = quickBounds(live, kind, quantiles, full || hasRows(ctx, measure));
  const range = axisRange(options, start, end, live.map(a => a.x));
  const { lo, hi } = range;
  const fg = getComputedStyle(document.body).color;
  // Jitter along the category axis only. Weights and actual values determine height.
  const columns = data.map((a, i) => {
    if (!a) return null;
    const density = kind !== 'violin' ? null : discrete[i] ? atomBars(a) : kde(a, Math.min(start, lo), Math.max(end, hi));
    const peak = density?.reduce((p, [, y]) => Math.max(p, y), 0);
    const dots = [];
    if (kind === 'jitter') {
      const random = makeMainThreadPrng(nameSeed(ctx, binding + ':' + axes[i].key));
      const values = axes[i].samples;
      const n = Math.min(500, values.length);
      const indices = FlatPPLEngine.empirical.systematicResample(measure.logWeights ?? new Float64Array(values.length), n, random);
      for (const j of indices) if (values[j] >= lo && values[j] <= hi) dots.push([random() * 2 - 1, values[j]]);
    }
    return { a, density, peak, dots };
  });
  // Keep the actual indices, including gaps, when choosing part of a vector.
  const labels = axes.map(a => a.label);
  const groups: { name: string; start: number; count: number }[] = [];
  for (const [i, label] of labels.entries()) {
    const match = label.match(/^(.*)(\[\d+\])$/);
    if (!match) continue;
    const name = match[1] || binding;
    labels[i] = match[2];
    const last = groups[groups.length - 1];
    if (last?.name === name && last.start + last.count === i) last.count++;
    else groups.push({ name, start: i, count: 1 });
  }
  // Give every tick room. Wide selections scroll inside the pane.
  const width = Math.max(44, ...labels.map(label => 8 * label.length + 12),
    ...groups.map(g => (8 * g.name.length + 18) / g.count));
  const braces = groups.length ? [{
    type: 'custom', silent: true, clip: false, tooltip: { show: false }, encode: { x: 0, y: 1 },
    data: groups.map(g => [g.start, range.min]),
    renderItem: ({ dataIndex }: any, api: any) => {
      const { name, start, count } = groups[dataIndex];
      const [x, bottom] = api.coord([start, range.min]), step = api.size([1, 0])[0];
      const left = x - step / 2 + 5, right = left + count * step - 10;
      const mid = (left + right) / 2, y = bottom + 27;
      const color = getComputedStyle(document.body).color;
      return { type: 'group', children: [
        { type: 'polyline', shape: { points: [
          [left, y - 4], [left, y], [mid - 5, y], [mid, y + 4], [mid + 5, y], [right, y], [right, y - 4],
        ] }, style: { stroke: color, opacity: 0.6, fill: 'none' } },
        { type: 'text', style: { text: name, x: mid, y: y + 6, align: 'center', verticalAlign: 'top', fill: color } },
      ] };
    },
  }] : [];
  const canvas = document.createElement('div');
  host.style.overflow = 'auto';
  Object.assign(canvas.style, { height: '100%', minWidth: (axes.length * width + 55) + 'px' });
  host.appendChild(canvas);
  const chart = ctx.plotEchart = echarts.init(canvas);
  chart.setOption({
    animation: false, grid: { top: 9, left: 7, bottom: groups.length ? 32 : 6, right: 12, containLabel: true },
    tooltip: { trigger: 'axis', appendTo: document.body, formatter: (items: any[]) => {
      const i = items[0]?.dataIndex, a = data[i];
      if (!a) return '';
      return [esc(axes[i].label), 'Mean  ' + fmt(a.mean), 'SD  ' + fmt(a.sd),
        ...quantiles.map(p => 'Q' + p + '  ' + fmt(a.q(p)))].join('<br>');
    } },
    xAxis: { type: 'category', data: axes.map(a => a.label), axisTick: { alignWithLabel: true },
      axisLine: { onZero: false, lineStyle: { color: fg, opacity: 0.45 } },
      axisLabel: { color: fg, interval: 0, formatter: (_: string, i: number) => labels[i] } },
    yAxis: { type: 'value', min: range.min, max: range.max, scale: true, splitNumber: 4,
      axisLabel: { color: fg, hideOverlap: true, showMinLabel: options.min != null, showMaxLabel: options.max != null, formatter: axisLabel(options) },
      splitLine: { lineStyle: { color: fg, opacity: 0.12 } } },
    series: [{ type: 'custom', clip: true, encode: { x: 0, y: 1 },
      data: data.map((a, i) => [i, a ? range.edge(a.q(0.5)) : null]),
      renderItem: ({ dataIndex: i, context }: any, api: any) => {
        const col = columns[i];
        if (!col) return;
        const { a, density, peak, dots } = col;
        const { distribution: ink, quantile: rose } = plotInk(ctx);
        const text = context.textColor ??= getComputedStyle(document.body).color;
        const x = api.coord([i, range.min])[0], y = (v: number) => api.coord([i, range.edge(v)])[1];
        const w = Math.min(68, api.size([1, 0])[0] * 0.38);
        const children: any[] = [];
        const line = (x1: number, y1: number, x2: number, y2: number, color: string, width: number) =>
          children.push({ type: 'line', shape: { x1, y1, x2, y2 }, style: { stroke: color, lineWidth: width } });
        const tick = (v: number, size: number, color = ink, width = 2) => line(x - size, y(v), x + size, y(v), color, width);
        if (kind === 'jitter') {
          for (const [j, value] of dots) children.push({ type: 'circle', shape: { cx: x + w * j, cy: y(value), r: 1.8 },
            style: { fill: ink, opacity: dots.length < 50 ? 0.75 : 0.28 } });
        } else if (kind === 'violin') {
          if (density && peak && discrete[i]) {
            for (const [v, p] of density) tick(v, w * p / peak, ink, 4);
          } else if (density && peak) {
            const side = (sign: number) => density.map(([v, h]) => [x + sign * w * h / peak, y(v)]);
            children.push({ type: 'polygon', shape: { points: [...side(-1), ...side(1).reverse()] },
              style: { stroke: ink, fill: ink, fillOpacity: 0.28, lineWidth: 1.4 } });
          } else tick(a.q(0.5), w);
        } else {
          const box = kind === 'box';
          const min = a.q(box ? 0 : quantiles[0]), max = a.q(box ? 1 : quantiles[quantiles.length - 1]);
          line(x, y(min), x, y(max), ink, 2);
          if (box) {
            tick(min, w / 4);
            tick(max, w / 4);
            children.push({ type: 'rect', shape: { x: x - w / 2, y: y(a.q(0.75)), width: w,
              height: y(a.q(0.25)) - y(a.q(0.75)) }, style: { fill: ink, fillOpacity: 0.28, stroke: ink } });
            tick(a.q(0.5), w / 2);
          }
        }
        for (const p of quantiles) {
          if (p === 0.5) children.push({ type: 'circle', shape: { cx: x, cy: y(a.q(p)), r: 4.5 }, style: { fill: rose } });
          else tick(a.q(p), Math.min(13, w * 0.6), text);
        }
        return { type: 'group', children };
      },
    }, ...braces],
  });
}

/** Mouse dragging scrolls the corner viewport; touch keeps native scrolling. */
function installCornerPanning(host: HTMLElement): () => void {
  let drag: { pointer: number; x: number; y: number; left: number; top: number; moved: boolean } | null = null;
  let suppressClick = false;
  const overflows = () => host.scrollWidth > host.clientWidth || host.scrollHeight > host.clientHeight;
  function updateCursor(ev: PointerEvent) {
    host.classList.toggle('plot-pannable', ev.pointerType === 'mouse' && overflows());
  }
  function onDown(ev: PointerEvent) {
    updateCursor(ev);
    suppressClick = false;
    if (drag || ev.pointerType !== 'mouse' || ev.button !== 0) return;
    const target = ev.target as Element | null;
    if (target?.closest('button, input, select, textarea, a, [role="button"], [contenteditable="true"]')) return;
    if (!overflows()) return;
    drag = { pointer: ev.pointerId, x: ev.clientX, y: ev.clientY,
      left: host.scrollLeft, top: host.scrollTop, moved: false };
  }
  function onMove(ev: PointerEvent) {
    if (!drag) updateCursor(ev);
    if (!drag || ev.pointerId !== drag.pointer) return;
    const dx = ev.clientX - drag.x, dy = ev.clientY - drag.y;
    if (!drag.moved) {
      if (Math.hypot(dx, dy) < 4) return;
      drag.moved = true;
      host.setPointerCapture(ev.pointerId);
      host.classList.add('plot-panning');
    }
    ev.preventDefault();
    host.scrollLeft = Math.max(0, Math.min(host.scrollWidth - host.clientWidth, drag.left - dx));
    host.scrollTop = Math.max(0, Math.min(host.scrollHeight - host.clientHeight, drag.top - dy));
  }
  function stop(ev?: PointerEvent) {
    if (!drag || (ev && ev.pointerId !== drag.pointer)) return;
    const pointer = drag.pointer;
    suppressClick = ev?.type === 'pointerup' && drag.moved;
    drag = null;
    host.classList.remove('plot-panning');
    if (host.hasPointerCapture(pointer)) host.releasePointerCapture(pointer);
  }
  function onLeave(ev: PointerEvent) { if (drag && !drag.moved) stop(ev); }
  function onClick(ev: MouseEvent) {
    if (!suppressClick) return;
    suppressClick = false;
    ev.preventDefault();
    ev.stopPropagation();
  }
  host.addEventListener('pointerover', updateCursor);
  host.addEventListener('pointerdown', onDown);
  host.addEventListener('pointermove', onMove);
  host.addEventListener('pointerup', stop);
  host.addEventListener('pointercancel', stop);
  host.addEventListener('lostpointercapture', stop);
  host.addEventListener('pointerleave', onLeave);
  host.addEventListener('click', onClick, true);
  return () => {
    stop();
    host.classList.remove('plot-pannable');
    host.removeEventListener('pointerover', updateCursor);
    host.removeEventListener('pointerdown', onDown);
    host.removeEventListener('pointermove', onMove);
    host.removeEventListener('pointerup', stop);
    host.removeEventListener('pointercancel', stop);
    host.removeEventListener('lostpointercapture', stop);
    host.removeEventListener('pointerleave', onLeave);
    host.removeEventListener('click', onClick, true);
  };
}

/**
 * Build the corner-plot grid (diagonal marginals + below-diagonal
 * scatters) for the currently-selected axes. ctx.host is the parent
 * div whose contents we replace; it must be a flex/block child
 * with a fixed height so the inner grid expands correctly.
 */
export function renderCornerGrid(ctx: Ctx, hostEl: any, measure: any, bindingName: any, axesArg?: ReturnType<typeof listScalarAxes>) {
  ctx.stopPlotPanning?.();
  ctx.stopPlotPanning = undefined;
  hostEl.innerHTML = '';
  const axes = (axesArg || listScalarAxes(measure))
    .filter(function(a: any) { return ctx.recordSelection!.selected.indexOf(a.key) >= 0; });
  const n = axes.length;
  if (n === 0) {
    const empty = document.createElement('div');
    empty.textContent = 'Select at least one axis to plot.';
    empty.style.opacity = '0.5';
    empty.style.padding = '24px';
    empty.style.textAlign = 'center';
    hostEl.appendChild(empty);
    return;
  }

  const fg = getComputedStyle(document.body).color || '#ccc';
  const color = plotInk(ctx).distribution;
  const logWeights = measure.logWeights;
  const histOptsBase = { logWeights, trimQ: plotTail(ctx, measure) };

  // One trimmed range per variate keeps marginals and pairs comparable,
  // including when an outlier or weighted resampling changes the scatter.
  const histograms = axes.map(a => FlatPPLEngine.histogram.freedmanDiaconisHistogram(a.samples, histOptsBase));
  const ranges = axes.map((a, i) => {
    const [lo, hi] = histograms[i].support;
    return axisRange(axisOptions(ctx, 'value', a.key), lo, hi, [a.samples]);
  });
  function formatTick(value: number, span: number) {
    // Keep offset coordinates distinct even when their spread is small.
    const precision = Math.min(15, Math.max(4, 3 + Math.ceil(Math.log10(Math.max(Math.abs(value), span) / span))));
    const plain = Number.isInteger(value) ? String(value) : String(Number(value.toPrecision(precision)));
    const scientific = Number(plain).toExponential().replace('e+', 'e');
    return scientific.length < plain.length ? scientific : plain;
  }
  // Numeric ticks use ten-pixel text. Reserve one shared left gutter for
  // both integer ticks and formatted bounds, including small densities.
  const tickValues = histograms.flatMap(hist => {
    const span = hist.support[1] - hist.support[0], peak = Math.max(0, ...hist.ys);
    return [[hist.support[0], span], [hist.support[1], span], [peak, peak || 1]];
  });
  const tickChars = Math.max(...tickValues.map(([value, span]) =>
    Math.max(formatTick(value, span).length, formatTick(Math.trunc(value), span).length)));
  const leftGutter = Math.max(42, tickChars * 6 + 6);

  // Grid layout with two extra tracks: a leftmost column for
  // vertical y-axis labels (one per plot row), and a bottom row
  // for horizontal x-axis labels (one per plot column). The
  // label tracks are bounded so long names cannot enlarge the grid.
  //
  //   col:    [label] [1fr] [1fr] ... [1fr]      n+1 columns
  //   row:    [1fr]                              n rows of plots
  //           [1fr]
  //           ...
  //           [label]                            1 row of x labels
  hostEl.style.display = 'grid';
  // All selected dimensions fit the pane. Keep the total gap budget bounded
  // as the axis count grows, including in short or narrow mobile panes.
  //
  // The tick labels of the left column and the bottom row get tracks of
  // their own. An edge cell spans its tick track, so every column and every
  // row of plots has the same data rectangle at any variate count.
  const hostWidth = hostEl.clientWidth, hostHeight = hostEl.clientHeight;
  const gap = hostWidth > 0 && hostHeight > 0
    ? Math.min(3, Math.min(hostWidth, hostHeight) * 0.04 / n) : 3;
  const tickWidth = hostWidth > 0 ? Math.min(leftGutter, hostWidth * 0.25) : leftGutter;
  const tickHeight = hostHeight > 0 ? Math.min(16, hostHeight * 0.1) : 16;
  hostEl.style.gridTemplateColumns = 'min(14px, 4%) ' + tickWidth + 'px repeat(' + n + ', minmax(0, 1fr))';
  hostEl.style.gridTemplateRows    = 'repeat(' + n + ', minmax(0, 1fr)) ' + tickHeight + 'px min(16px, 8%)';
  hostEl.style.gap = gap + 'px';
  hostEl.style.minHeight = '0';
  hostEl.style.overflow = 'auto';
  ctx.stopPlotPanning = installCornerPanning(hostEl);

  // ---- y-axis labels (left column, vertical) -----------------
  // Each label sits in column 1 (the bounded leftmost
  // track) at row r+1, naming the variable on the y-axis of
  // every cell in that row. Rotated 90deg counterclockwise so
  // it reads bottom-up.
  for (let yi = 0; yi < n; yi++) {
    const ylab = document.createElement('div');
    // Provenance-labelled axes (tuple-plan axisLabels) carry a real
    // sibling binding name — try its doc-comment math before falling
    // back to the plain label; an ordinary record-field path (e.g.
    // "mu.sigma") never matches a binding and stays plain text.
    if (!renderDocTitle(ctx, ylab, axes[yi].label)) ylab.textContent = axes[yi].label;
    ylab.title = axes[yi].label;
    ylab.style.gridColumn = '1 / span 1';
    ylab.style.gridRow = (yi + 1) + ' / span 1';
    ylab.style.writingMode = 'vertical-rl';
    ylab.style.transform = 'rotate(180deg)';
    ylab.style.display = 'flex';
    ylab.style.alignItems = 'center';
    ylab.style.justifyContent = 'center';
    ylab.style.fontFamily = 'var(--vscode-editor-font-family, monospace)';
    ylab.style.fontSize = '10px';
    ylab.style.lineHeight = '1';
    ylab.style.opacity = '0.85';
    ylab.style.minHeight = '0';
    ylab.style.minWidth = '0';
    ylab.style.overflow = 'hidden';
    ylab.style.whiteSpace = 'nowrap';
    ylab.style.textOverflow = 'ellipsis';
    hostEl.appendChild(ylab);
  }

  // ---- x-axis labels (bottom row, horizontal) ----------------
  // Each label sits in row n+1 (the bounded bottom track)
  // at column c+2 (skipping the leftmost y-label track),
  // naming the variable on the x-axis of every cell in that
  // column.
  for (let xi = 0; xi < n; xi++) {
    const xlab = document.createElement('div');
    if (!renderDocTitle(ctx, xlab, axes[xi].label)) xlab.textContent = axes[xi].label;
    xlab.title = axes[xi].label;
    xlab.style.gridColumn = (xi + 3) + ' / span 1';
    xlab.style.gridRow = (n + 2) + ' / span 1';
    xlab.style.textAlign = 'center';
    xlab.style.fontFamily = 'var(--vscode-editor-font-family, monospace)';
    xlab.style.fontSize = '10px';
    xlab.style.lineHeight = '1';
    xlab.style.opacity = '0.85';
    xlab.style.minHeight = '0';
    xlab.style.minWidth = '0';
    xlab.style.overflow = 'hidden';
    xlab.style.whiteSpace = 'nowrap';
    xlab.style.textOverflow = 'ellipsis';
    hostEl.appendChild(xlab);
  }

  // Per-cell builder: chart container only — no internal label,
  // axis names live on the grid edges. (Plot row r, plot col c
  // → grid row r+1, grid col c+2 because of the two label tracks.)
  function makeCell(row: any, col: any) {
    const cell = document.createElement('div');
    cell.style.gridRow    = (row + 1) + ' / span ' + (row === n - 1 ? 2 : 1);
    cell.style.gridColumn = col === 0 ? '2 / span 2' : (col + 3) + ' / span 1';
    cell.style.minHeight = '0';
    cell.style.minWidth  = '0';
    cell.style.position = 'relative';
    cell.style.overflow = 'hidden';
    cell.style.background = 'rgba(255,255,255,0.02)';
    cell.style.border = '1px solid var(--vscode-panel-border, rgba(255,255,255,0.08))';
    cell.style.borderRadius = '3px';
    hostEl.appendChild(cell);
    return cell;
  }

  const INSET = 4;
  const leftInset = tickWidth + gap + INSET, bottomInset = tickHeight + gap + 8;
  function cellAxes(chart: any, row: number, col: number) {
    const diagonal = row === col;
    const leftEdge = col === 0, bottomEdge = row === n - 1;
    const left = leftEdge ? leftInset : INSET, bottom = bottomEdge ? bottomInset : 8;
    function axis(showLabels: boolean, splitLines: boolean, horizontal: boolean) {
      return {
        type: 'value', scale: true, splitNumber: 3,
        axisLine: { show: showLabels, onZero: false, lineStyle: { color: fg, opacity: 0.4 } },
        axisTick: { show: showLabels, inside: false, length: 3, lineStyle: { color: fg, opacity: 0.4 } },
        axisLabel: { show: showLabels, inside: false, color: fg, opacity: 0.85, fontSize: 10, margin: 5, hideOverlap: true,
          ...(horizontal ? { alignMinLabel: 'left', alignMaxLabel: 'right', showMinLabel: true, showMaxLabel: true } : {}),
          formatter: (value: number) => {
            if (chart.getWidth() < 72 || chart.getHeight() < 50) return '';
            const span = horizontal ? histograms[col].support[1] - histograms[col].support[0]
              : diagonal ? Math.max(1e-300, ...histograms[row].ys) : histograms[row].support[1] - histograms[row].support[0];
            const raw = horizontal ? ranges[col].inverse(value) : diagonal ? value : ranges[row].inverse(value);
            const text = formatTick(raw, span);
            if (!horizontal && text.length * 6 + 6 > Math.min(tickWidth, chart.getWidth() * 0.7)) return '';
            if (horizontal) {
              const small = chart.getWidth() <= left + INSET + 8;
              const start = small ? chart.getWidth() * (leftEdge ? 0.7 : 0.02) : left;
              const right = small ? chart.getWidth() * 0.98 : chart.getWidth() - INSET;
              const { min, max } = ranges[col];
              const x = start + (value - min) / (max - min) * (right - start);
              const width = text.length * 6;
              if (width > right - start) return '';
              if (value > min && value < max && (x - width / 2 < start || x + width / 2 > right)) return '';
            }
            return text;
          } },
        splitLine: { show: splitLines, lineStyle: { color: fg, opacity: 0.1 } },
      };
    }
    return {
      // An edge cell reaches over its tick track. Its inset covers that track,
      // so its data rectangle matches the other cells of the row or column.
      grid: { left, right: INSET, top: 8, bottom, outerBoundsMode: 'none' },
      xAxis: { ...axis(bottomEdge, !diagonal, true), min: ranges[col].min, max: ranges[col].max },
      yAxis: { ...axis(leftEdge, true, false), ...(diagonal ? { min: 0 }
        : { min: ranges[row].min, max: ranges[row].max }) },
      // A cell too small for its insets keeps a positive data rectangle. The
      // grid tracks never make a cell that small until a track is a few pixels wide.
      media: [
        { query: { maxWidth: left + INSET + 8 }, option: { grid: { left: leftEdge ? '70%' : '2%', right: '2%' } } },
        { query: { minWidth: left + INSET + 8 }, option: { grid: { left, right: INSET } } },
        { query: { maxHeight: bottom + 16 }, option: { grid: { top: '10%', bottom: bottomEdge ? '30%' : '10%' } } },
        { query: { minHeight: bottom + 16 }, option: { grid: { top: 8, bottom } } },
      ],
    };
  }

  // ---- Diagonals: 1D marginals --------------------------------
  // Each cell delegates to a helper so the renderItem closure
  // captures *that call's* `rects` / `color` parameters by name
  // — not a `var`-hoisted loop variable that gets overwritten on
  // the next iteration. (The bug: var seriesRects/seriesColor
  // are function-scoped, so all closures end up reading the LAST
  // iteration's values; the first paint looks correct because
  // setOption renders synchronously, but resize-triggered
  // re-renders pick up the wrong data and the upper cells go
  // blank.)
  function renderDiagonalCell(inner: any, rects: any, color: any, index: number) {
    const ec1 = echarts.init(inner);
    ec1.setOption({
      backgroundColor: 'transparent',
      animation: false,
      ...cellAxes(ec1, index, index),
      series: [{
        markLine: quantileLines(ctx, axes[index], ranges[index], logWeights),
        type: 'custom', clip: true,
        data: rects,
        renderItem: function(_p: any, api: any) {
          const d = rects[_p.dataIndex];
          const lt = api.coord([d.x0, d.value[1]]);
          const rb = api.coord([d.x1, 0]);
          return {
            type: 'rect',
            shape: { x: lt[0], y: lt[1], width: rb[0] - lt[0], height: rb[1] - lt[1] },
            style: api.style({ fill: plotColor(ctx, color), opacity: 0.55, stroke: plotColor(ctx, color), lineWidth: 0.5 }),
          };
        },
        encode: { x: 0, y: 1 },
      }],
    });
  }
  for (let i = 0; i < n; i++) {
    const inner = makeCell(i, i);
    const hist = histograms[i];
    const rects: Array<{ value: number[]; x0: number; x1: number }> = [];
    for (let k = 0; k < hist.xs.length; k++) {
      rects.push({
        value: [ranges[i].edge(hist.xs[k]), hist.ys[k]],
        x0: ranges[i].edge(hist.binEdges[k]),
        x1: ranges[i].edge(hist.binEdges[k + 1]),
      });
    }
    renderDiagonalCell(inner, rects, color, i);
  }

  if (n < 2) return;   // single-field record: only the diagonal

  // ---- Below-diagonal: 2D joint scatters ----------------------
  // Subsample if N is large enough that overplotting kills
  // readability. ECharts handles 50k points fine; 100k starts to
  // chug.
  //
  // Two paths:
  //   * Unweighted measure: take an even slice (deterministic
  //     stride) so the visual is stable across re-renders.
  //   * Weighted measure (e.g. an importance-weighted posterior
  //     from bayesupdate): plain stride would render the
  //     *prior's* atom positions with no regard for weights —
  //     the resulting scatter looks like the prior, even though
  //     the diagonal histograms (which use logWeights) correctly
  //     show the posterior. Fix: importance-resample atom
  //     indices via systematicResample, producing a uniform-
  //     weight subset that visualises the actual posterior.
  //     Per-binding seeded PRNG keeps the resample deterministic
  //     across re-renders.
  const anyN = axes[0].samples.length;
  const indices = scatterIndices(ctx, measure, bindingName, anyN);
  // Pre-build one positional list per axis to avoid repeated
  // .samples lookups in the inner loop below.
  const cols = axes.map(function(a) { return a.samples; });

  for (let row = 1; row < n; row++) {
    for (let col = 0; col < row; col++) {
      const xCol = cols[col], yCol = cols[row];
      const inner2 = makeCell(row, col);
      // ECharts accepts interleaved typed coordinates. Preserve binary64
      // values without allocating and cloning a separate array per point.
      const pts = new Float64Array(indices.length * 2);
      for (let p = 0; p < indices.length; p++) {
        const idx = indices[p];
        pts[p * 2] = xCol[idx];
        pts[p * 2 + 1] = yCol[idx];
      }
      // Point opacity scales with point count — denser data
      // gets more transparency so clouds don't saturate.
      const alpha = Math.max(0.05, Math.min(0.6, 800 / indices.length));
      const contourSeries = histograms[col].xs.length > 1 && histograms[row].xs.length > 1
        ? scatterContours(ctx, pts, fg, [histograms[col].support[0], histograms[col].support[1],
          histograms[row].support[0], histograms[row].support[1]]) : [];
      const data = projectPair(pts, contourSeries, ranges[col], ranges[row]);
      const ec2 = echarts.init(inner2);
      ec2.setOption({
        backgroundColor: 'transparent',
        animation: false,
        ...cellAxes(ec2, row, col),
        series: [{
          type: 'scatter',
          data,
          dimensions: ['x', 'y'],
          encode: { x: 0, y: 1 },
          symbolSize: 3,
          large: true,
          largeThreshold: 2000,
          itemStyle: { color: color, opacity: alpha },
        }].concat(contourSeries as any[]),
      });
    }
  }
  // Above-diagonal cells are intentionally left empty (corner-
  // plot convention).
}

function plotTail(ctx: Ctx, measure: any) {
  const { full, quantiles, contours } = plotLevels(ctx);
  return full || hasRows(ctx, measure) ? 0 : Math.min(0.005, quantiles[0], 1 - quantiles[quantiles.length - 1],
    (1 - (contours[contours.length - 1] ?? 0)) / 5);
}

function quantileLines(ctx: Ctx, axis: Axis, range: ReturnType<typeof axisRange>, logs?: Float64Array) {
  const { samples } = axis;
  if (!samples.length || !samples.every(Number.isFinite) || (logs && !logs.some(Number.isFinite))) return;
  const a = sampleSeries(samples, plotWeights(logs), axis.label, isDiscrete(ctx, axis) ? 'discrete' : 'linear');
  return {
    silent: true, symbol: 'none', label: { show: false },
    lineStyle: { color: plotInk(ctx).quantile, width: 1.3 },
    data: plotLevels(ctx).quantiles.map(p => ({ xAxis: range.edge(a.q(p)), lineStyle: { type: p === 0.5 ? 'solid' : 'dashed' } })),
  };
}

function scatterIndices(ctx: Ctx, measure: any, bindingName: string, anyN: number) {
  const maxPoints = hasRows(ctx, measure) ? anyN : 20000;
  let indices;
  if (anyN > 0 && measure.logWeights) {
    const nOut = Math.min(anyN, maxPoints);
    const rsPrng = makeMainThreadPrng(nameSeed(ctx, bindingName + ':scatter'));
    indices = FlatPPLEngine.empirical.systematicResample(
      measure.logWeights, nOut, rsPrng);
  } else {
    const stride = anyN > maxPoints ? Math.ceil(anyN / maxPoints) : 1;
    const len = Math.ceil(anyN / stride);
    indices = new Int32Array(len);
    for (let ii = 0, jj = 0; ii < anyN; ii += stride, jj++) indices[jj] = ii;
  }
  return indices;
}

function scatterContours(ctx: Ctx, pts: Float64Array, fg: string, range?: [number, number, number, number]) {
  const x = new Float64Array(pts.length / 2), y = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) { x[i] = pts[2 * i]; y[i] = pts[2 * i + 1]; }
  return contourLines(densityContours(x, y, plotLevels(ctx).contours, { range }), fg);
}

// Compute contour mass in the model's coordinates, then map both layers together.
function projectPair(points: Float64Array, contours: ReturnType<typeof contourLines>,
  x: ReturnType<typeof axisRange>, y: ReturnType<typeof axisRange>) {
  for (const curve of contours) for (const { coords } of curve.data) for (const p of coords) {
    p[0] = x.edge(p[0]);
    p[1] = y.edge(p[1]);
  }
  let n = 0;
  for (let i = 0; i < points.length; i += 2) {
    const u = x.forward(points[i]), v = y.forward(points[i + 1]);
    if (Number.isFinite(u) && Number.isFinite(v)) {
      points[n++] = u;
      points[n++] = v;
    }
  }
  return n === points.length ? points : points.subarray(0, n);
}

export function renderScatter(ctx: Ctx, host: HTMLElement, measure: any, axes: ReturnType<typeof listScalarAxes>) {
  const [x, y] = axes;
  if (!x || !y || !x.samples.length || x.samples.length !== y.samples.length) {
    host.textContent = 'Select two quantities with paired values.';
    return;
  }
  const fg = getComputedStyle(document.body).color;
  const rows = hasRows(ctx, measure);
  const indices = scatterIndices(ctx, measure, ctx.currentPlotBindingName || '', x.samples.length);
  const pts = new Float64Array(indices.length * 2);
  indices.forEach((j: number, i: number) => {
    pts[i * 2] = x.samples[j];
    pts[i * 2 + 1] = y.samples[j];
  });
  const { full, contours: masses } = plotLevels(ctx);
  // Fit the cloud, but leave enough mass for every requested contour. Never trim observed rows.
  const tail = rows || full || indices.length < 200 ? 0 : Math.min(0.005, (1 - (masses[masses.length - 1] ?? 0)) / 5);
  const weights = plotWeights(measure.logWeights);
  function rangeOf(axis: typeof x) {
    const s = sampleSeries(axis.samples, weights, axis.label, 'linear');
    let lo = s.q(tail), hi = s.q(1 - tail);
    if (!(hi > lo)) { lo = s.q(0); hi = s.q(1); }
    const pad = (hi - lo) * 0.06 || Math.max(0.5, Math.abs(lo) * 0.01);
    return [lo - pad, hi + pad];
  }
  const [xmin, xmax] = rangeOf(x);
  const [ymin, ymax] = rangeOf(y);
  const contours = rows ? [] : scatterContours(ctx, pts, fg, [xmin, xmax, ymin, ymax]);
  const xOptions = axisOptions(ctx, 'value', x.key), yOptions = axisOptions(ctx, 'value', y.key);
  const X = axisRange(xOptions, xmin, xmax, [x.samples]);
  const Y = axisRange(yOptions, ymin, ymax, [y.samples]);
  const trimmed = pts.some((v, i) => i % 2 ? v < Y.lo || v > Y.hi : v < X.lo || v > X.hi);
  const data = projectPair(pts, contours, X, Y);
  if (!data.length) {
    host.textContent = 'No paired values on these scales. Change the scales under Axes.';
    return;
  }
  const axis = (name: string, formatter: (v: number) => string) => ({
    type: 'value', name, nameLocation: 'center', nameGap: 27, scale: true, boundaryGap: ['8%', '8%'],
    splitNumber: 4, axisLabel: { color: fg, hideOverlap: true, formatter },
    nameTextStyle: { color: fg }, splitLine: { lineStyle: { color: fg, opacity: 0.12 } },
  });
  const zoom = plotZoomOptions(fg);
  ctx.plotEchart = echarts.init(host);
  ctx.plotEchart.setOption({
    animation: false, grid: { top: 38, left: 67, bottom: 46, right: 24 },
    toolbox: zoom.toolbox, dataZoom: zoom.dataZoom, tooltip: { trigger: 'item', confine: true, renderMode: 'richText',
      formatter: ({ value }: any) => x.label + '  ' + fmt(X.inverse(value[0])) + '\n' + y.label + '  ' + fmt(Y.inverse(value[1])) },
    xAxis: { ...axis(x.label, axisLabel(xOptions)), min: X.min, max: X.max },
    yAxis: { ...axis(y.label, axisLabel(yOptions)), min: Y.min, max: Y.max, nameGap: 49 },
    title: { text: trimmed ? 'Tails clipped' : '', top: 3, right: 5, textStyle: { color: fg, fontSize: 11, fontWeight: 'normal' } },
    legend: { show: contours.length > 0, right: trimmed ? 88 : 8, top: 0, type: 'scroll', left: 131,
      data: contours.map((c, i) => ({ name: c.name, icon: 'none',
        textStyle: { color: fg }, lineStyle: c.lineStyle })),
      itemWidth: 0, itemGap: 12, formatter: (name: string) => {
        const i = contours.findIndex(c => c.name === name);
        return ['━━ ', '╍╍ ', '··· '][i % 3] + name.slice(5);
      }, textStyle: { color: fg } },
    series: [{ type: 'scatter', data, dimensions: ['x', 'y'], encode: { x: 0, y: 1 },
      symbolSize: indices.length < 50 ? 9 : 3, large: true, largeThreshold: 2000,
      itemStyle: { color: plotInk(ctx).distribution, opacity: Math.max(0.06, Math.min(0.9, 800 / indices.length)) },
    }, ...contours],
  });
}
