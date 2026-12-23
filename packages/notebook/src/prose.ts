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

// Both variant names and quantity paths may contain dots. Match the
// longest run name before looking for a column on that run.
export function liveValue(
  key: string, fixed: Map<string, unknown>,
  lookup: (run: string) => { title: string; series: Parameters<typeof statistic>[1] }[] | undefined
) {
  const end = key.lastIndexOf('.');
  if (end < 0) {
    const value = fixed.get(key);
    return typeof value === 'number' ? value : undefined;
  }
  for (let i = key.lastIndexOf('.', end - 1); i > 0; i = key.lastIndexOf('.', i - 1)) {
    const stats = lookup(key.slice(0, i));
    if (!stats) continue;
    const series = stats.find(s => s.title === key.slice(i + 1, end))?.series;
    return series && statistic(key.slice(end + 1), series);
  }
}

// §05 Comments and Documentation. A source cell points at the opening
// fence. Keep the whole note there so a code cell emits its body once.
export function sourceNotes(source: string) {
  const lines = source.split('\n');
  const notes = new Map<number, string>();
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!/^[#%]/.test(line) || /^#\s*@math\s+/.test(line)) continue;
    const start = i;
    const fence = line === '###' ? '###' : /^%%%(?:md|typ)?$/.test(line) ? '%%%' : undefined;
    let text = line.replace(/^(?:#|%(?:md|typ)?)\s*/, '');
    if (fence) {
      while (++i < lines.length && lines[i].trim() !== fence) {}
      text = lines.slice(start + 1, i).join('\n').trim();
    }
    if (text) notes.set(start, text);
  }
  return notes;
}
