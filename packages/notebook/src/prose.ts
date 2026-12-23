// Substitutions contain numbers only. A model value must never become executable markup.
export function liveText(lines: string[], lookup: (key: string) => number | undefined) {
  const missing = new Set<string>();
  const text = lines.join('\n').replace(/\{\{\s*([^{}\n]+?)\s*\}\}/g, (_, key) => {
    const value = lookup(key);
    if (typeof value === 'number' && Number.isFinite(value)) return String(+value.toPrecision(6));
    missing.add(key);
    return '[missing]';
  });
  return { text, missing: [...missing] };
}
export function statistic(key: string, series: { mean: number; sd: number; q(p: number): number }) {
  if (key === 'mean' || key === 'sd') return series[key];
  if (key === 'median') return series.q(0.5);
  if (/^q\d{1,2}$/.test(key)) return series.q(Number(key.slice(1)) / 100);
}
