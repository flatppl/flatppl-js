// Refresh mounted ECharts presentation after a host theme change. Patching
// component styles keeps sampled data, selected legends and dataZoom intact.
// Web themes use data-theme on <html>; VS Code changes body classes/styles.

/** Update only the chart components whose colors come from the host theme. */
export function updateChartTheme(chart: any, foreground: string, background: string,
  recolor?: (color: string) => string, reramp?: (ramp: string[]) => string[]): void {
  const model = chart.getModel();
  const patch: Record<string, any> = { textStyle: { color: foreground } };
  const components: Record<string, any> = {
    title: { textStyle: { color: foreground }, subtextStyle: { color: foreground } },
    legend: { textStyle: { color: foreground }, pageTextStyle: { color: foreground } },
    visualMap: { textStyle: { color: foreground } },
    toolbox: { iconStyle: { borderColor: foreground } },
    tooltip: { textStyle: { color: foreground }, backgroundColor: background },
    xAxis: {
      nameTextStyle: { color: foreground }, axisLabel: { color: foreground },
      axisLine: { lineStyle: { color: foreground } },
      axisTick: { lineStyle: { color: foreground } },
      splitLine: { lineStyle: { color: foreground } },
    },
  };
  components.yAxis = components.xAxis;
  for (const [name, style] of Object.entries(components)) {
    const entries: any[] = [];
    model.eachComponent(name, (component: any) => {
      const entry: any = { id: component.id, ...style };
      // A value ramp that came from the palette follows the palette.
      const ramp = name === 'visualMap' && reramp ? component.get(['inRange', 'color']) : null;
      if (Array.isArray(ramp)) entry.inRange = { color: reramp!(ramp) };
      entries.push(entry);
    });
    if (entries.length) patch[name] = entries;
  }
  // Contours and heatmap value labels use foreground ink. Bars, points and heatmap
  // ramps encode data and must keep their own colors. Read component metadata
  // instead of getOption(), which clones every sample array in a large plot.
  const seriesStyles: any[] = [];
  model.eachSeries((series: any) => {
    const style: any = { id: series.id };
    // A series colour that came from the palette follows the palette.
    // An id-only entry still makes a custom series draw its items again.
    if (recolor) {
      for (const path of [['itemStyle'], ['lineStyle'], ['areaStyle'], ['markLine', 'lineStyle']]) {
        const color = series.get([...path, 'color']);
        if (typeof color !== 'string' || recolor(color) === color) continue;
        let slot = style;
        for (const key of path) slot = slot[key] = slot[key] || {};
        slot.color = recolor(color);
      }
    }
    if (series.subType === 'lines') style.lineStyle = { color: foreground };
    if (series.subType === 'heatmap') style.label = { color: foreground };
    if (recolor || Object.keys(style).length > 1) seriesStyles.push(style);
  });
  if (seriesStyles.length) patch.series = seriesStyles;
  chart.setOption(patch, { silent: true });
}

/** Observe host theme attributes for this mount. Return its teardown hook.
 *  `onTheme` gets the same colors, for canvases that are not ECharts. */
export function observeChartTheme(root: HTMLElement,
  onTheme?: (foreground: string, background: string) => void,
  recolor?: (color: string) => string, reramp?: (ramp: string[]) => string[]): () => void {
  const doc = root.ownerDocument;
  let previous = '';
  const refresh = () => {
    const style = getComputedStyle(doc.body);
    const foreground = style.color || '#ccc';
    const background = style.getPropertyValue('--vscode-editorWidget-background').trim()
      || style.backgroundColor;
    const key = foreground + '\n' + background;
    if (key === previous) return;
    previous = key;
    onTheme?.(foreground, background);
    if (typeof echarts === 'undefined') return;
    for (const element of [root, ...Array.from(root.querySelectorAll('div'))]) {
      const chart = echarts.getInstanceByDom(element);
      if (chart && !chart.isDisposed()) updateChartTheme(chart, foreground, background, recolor, reramp);
    }
  };
  // The first read does not need an observer: canvases take the theme at mount.
  refresh();
  if (typeof MutationObserver !== 'function') return () => {};
  const observer = new MutationObserver(refresh);
  const attrs = { attributes: true, attributeFilter: ['class', 'style', 'data-theme'] };
  observer.observe(doc.documentElement, attrs);
  observer.observe(doc.body, attrs);
  return () => observer.disconnect();
}
