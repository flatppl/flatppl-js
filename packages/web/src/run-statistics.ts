// Analysis uses the empirical draws in the saved run. Their order matters
// for contrasts, conditioning and correlations within a single fit.
export interface Series {
  x: Float64Array;
  mean: number;
  sd: number;
  effective: number;
  q(p: number): number;
  weight(i: number): number;
  below(x: number, inclusive?: boolean): number;
}
export interface Run {
  run: string;
  name: string;
  method: string;
  revision?: string;
  settings: Record<string, any>;
  diagnostics?: any;
  n: number;
  keys: string[];
  generated: string[];
  weights: Float64Array | null;
  column(key: string): Promise<Float64Array>;
  close(): void;
}
export interface AnalysisTools {
  sampleSeries(x: Float64Array, weights: Float64Array | null, key: string): Series;
  kde(s: Series, lo: number, hi: number, bandwidth?: number): number[][] | null;
  parseQuantiles(text: string): number[] | null;
  prob(s: Series, rule: Rule): number;
}
export interface Rule {op:'<' | '>' | 'between'; cut:number; high:number}
export interface Filter extends Rule {key:string}
export interface Contrast {left:string; op:'−' | '+' | '×' | '÷'; right:string}
export interface Slice {
  index: number;
  run: Run;
  mass: number;
  weights: Float64Array | null;
  columns: Map<string, Float64Array>;
  stats: Map<string, Series>;
}

// Shortest closed interval containing at least the requested empirical
// mass. Retain ties and atoms. The interval can span two or more modes.
export function shortest(s: Series, mass: number) {
  if (!(mass > 0 && mass <= 1)) throw new Error('Interval mass must be in (0, 1].');
  const x = s.x;
  let lo = x[0], hi = x[x.length - 1];
  if (mass === 1) return [lo, hi];
  let left = 0, total = 0;
  for (let right = 0; right < x.length; right++) {
    total += s.weight(right);
    while (left < right && total - s.weight(left) >= mass - 1e-14) total -= s.weight(left++);
    if (total >= mass - 1e-14 && x[right] - x[left] < hi - lo) {
      lo = x[left];
      hi = x[right];
    }
  }
  return [lo, hi];
}

export function paired(a: Float64Array, b: Float64Array, op: Contrast['op']) {
  if (a.length !== b.length) throw new Error('The quantities have different row counts.');
  return a.map((v, i) => {
    const value = op === '−' ? v - b[i] : op === '+' ? v + b[i] : op === '×' ? v * b[i] : v / b[i];
    if (!Number.isFinite(value)) throw new Error('The contrast has a non-finite value at row ' + (i + 1) + '.');
    return value;
  });
}

export function association(slice: Slice, a: string, b: string, covariance = false) {
  const x = slice.columns.get(a), y = slice.columns.get(b);
  const sx = slice.stats.get(a), sy = slice.stats.get(b);
  if (!x || !y || !sx || !sy) return NaN;
  let cross = 0;
  for (let i = 0; i < x.length; i++) {
    const w = slice.weights ? slice.weights[i] : 1 / x.length;
    cross += w * (x[i] - sx.mean) * (y[i] - sy.mean);
  }
  return covariance ? cross : sx.sd && sy.sd ? Math.min(1, Math.max(-1, cross / sx.sd / sy.sd)) : NaN;
}

export async function analyze(run: Run, index: number, keys: string[], filter: Filter | null,
  contrasts: Map<string, Contrast>, tools: AnalysisTools): Promise<Slice> {
  const columns = new Map<string, Float64Array>();
  const stats = new Map<string, Series>();
  const available = new Set([...run.keys, ...run.generated]);
  async function get(key: string) {
    const op = contrasts.get(key);
    if (op) return available.has(op.left) && available.has(op.right)
      ? paired(await run.column(op.left), await run.column(op.right), op.op) : null;
    return available.has(key) ? run.column(key) : null;
  }
  let weights = run.weights, mass = 1;
  if (filter) {
    const values = await get(filter.key);
    if (!values) throw new Error(filter.key + ' is absent from ' + run.name + '. Choose a shared condition.');
    const {op, cut, high} = filter;
    const mask = values.map((value, i) => {
      const match = op === '>' ? value > cut : op === '<' ? value < cut : value >= cut && value <= high;
      return match ? (weights ? weights[i] : 1 / run.n) : 0;
    });
    mass = mask.reduce((a,b) => a + b, 0);
    if (!mass) return {index, run, weights:mask, mass, columns, stats};
    weights = mask.map(w => w / mass);
  }
  for (const key of keys) {
    const values = await get(key);
    if (!values) continue;
    if (values.length !== run.n) throw new Error('Wrong row count for ' + key + '.');
    columns.set(key, values);
    stats.set(key, tools.sampleSeries(values, weights, key));
  }
  return {index, run, weights, mass, columns, stats};
}

export function diagnostics(run: Run) {
  const d = run.diagnostics || {};
  const weights = run.weights;
  const summary: Record<string, number> = {'Saved rows':run.n};
  if (d.nSamples != null) summary['Sampler draws'] = d.nSamples;
  if (weights) {
    summary['Weight ESS'] = 1 / weights.reduce((v,w) => v + w*w, 0);
    summary['Largest weight'] = weights.reduce((v,w) => Math.max(v,w), 0);
    summary['Nonzero weights'] = weights.reduce((v,w) => v + Number(w > 0), 0);
  }
  if (d.importanceEss != null) summary['Importance ESS'] = d.importanceEss;
  if (d.acceptRate != null) summary['Acceptance'] = d.acceptRate;
  if (run.settings?.seed != null) summary.Seed = run.settings.seed;
  return summary;
}
