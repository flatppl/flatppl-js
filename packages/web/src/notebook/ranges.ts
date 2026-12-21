import type { NotebookModel } from './notation.js';
// Start from the input's support, a prior scale, or actual call arguments.
// Refine likelihood bounds from log densities only, without drawing a sample.
import { rangeFromSetDescriptor } from '../../../viewer/src/util.js';
function seed(model: NotebookModel, spec: any, index: number) {
  const arg = spec.args.find((a: any) => index >= a.start && index < a.start + a.count);
  if (!arg) return { range: [-5, 5] };
  const field = index - arg.start;
  const { bindings } = model.analysis;
  const engine = FlatPPLEngine.orchestrator;
  const linked = model.values.bindings;
  const source = engine.signatureOf(spec.name, linked)?.inputs.find((i: any) => i.kwargName === arg.key)?.source;
  const support = source && engine.resolveAxisBaseSet(source, linked);
  const range = rangeFromSetDescriptor(support);
  if (range && ['interval', 'unitinterval'].includes(support.kind)) return { range, bounded: true };
  const parameter = (args: any, key: any, i: number) =>
    args.find((a: any) => a.type === 'KeywordArg' && a.name === key)?.value ??
    (args[i]?.type === 'KeywordArg' ? undefined : args[i]);
  const number = (node: any): number => {
    if (!node) return NaN;
    if (node.type === 'NumberLiteral') return node.value;
    if (node.type === 'UnaryExpr' && node.op === '-') return -number(node.operand);
    if (node.type === 'Identifier') return model.values.fixedValues.get(node.name);
    return NaN;
  };
  if (spec.kind === 'likelihood') {
    let node = bindings.get(source || arg.key)?.node.value;
    const seen = new Set();
    while (node && !seen.has(node)) {
      seen.add(node);
      if (node.type === 'Identifier') node = bindings.get(node.name)?.node.value;
      else if (['draw', 'iid', 'broadcast'].includes(node.callee?.name)) node = node.args[0];
      else break;
    }
    const dist = node?.callee?.name,
      args = node?.args || [];
    const names: Record<string, string[]> = {
      Normal: ['mu', 'sigma'],
      LogNormal: ['mu', 'sigma'],
      MvNormal: ['mu', 'Sigma'],
      Exponential: ['lambda'],
      Uniform: ['support'],
    };
    const parts = names[dist]?.map((name: string, i: number) => parameter(args, name, i)) || args;
    const [a, b] = parts.map(number);
    if (dist === 'Uniform' && parts[0]?.callee?.name === 'interval') {
      const [lo, hi] = parts[0].args.map(number);
      if (Number.isFinite(lo) && Number.isFinite(hi) && lo < hi) return { range: [lo, hi], bounded: true };
    }
    if (['Beta', 'Kumaraswamy'].includes(dist)) return { range: [0, 1], bounded: true };
    if (dist === 'Normal' && Number.isFinite(a) && Number.isFinite(b) && b > 0)
      return { range: [a - 3 * b, a + 3 * b] };
    if (dist === 'MvNormal' && parts.length === 2) {
      const val = (node: any) => {
        const loc = node?.loc;
        if (!loc) return;
        const expr = model.source.slice(
          model.starts[loc.start.line] + loc.start.col,
          model.starts[loc.end.line] + loc.end.col
        );
        const key = 'nbRangeValue';
        if (bindings.has(key)) return;
        const parsed = FlatPPLEngine.processSource(
          model.executable + '\n' + key + ' = ' + expr + '\n',
          model.processOpts
        );
        if (parsed.diagnostics.some((x: any) => x.severity === 'error')) return;
        const value = FlatPPLEngine.orchestrator
          .buildDerivations(parsed.linkedBindings, { moduleRegistry: parsed.linkedModuleRegistry })
          .fixedValues.get(key);
        if (value?.shape) return FlatPPLEngine.value._logicalDense(value);
      };
      try {
        const mu = val(parts[0]),
          cov = val(parts[1]);
        const center = mu?.data[field],
          sd = Math.sqrt(cov?.data[field * (1 + cov.shape[1])]);
        if (Number.isFinite(center) && Number.isFinite(sd) && sd > 0)
          return { range: [center - 3 * sd, center + 3 * sd] };
      } catch {}
    }
    if (['LogNormal', 'Gamma', 'Exponential', 'HalfNormal', 'Weibull', 'ChiSquare', 'InverseGamma'].includes(dist)) {
      let high = 5;
      if (dist === 'Exponential' && a > 0) high = 5 / a;
      if (dist === 'LogNormal' && Number.isFinite(a + 3 * b)) high = Math.exp(a + 3 * b);
      return { range: [Math.max(1e-10, high * 1e-5), high], positive: true };
    }
  } else {
    const data = [];
    for (const binding of bindings.values()) {
      const call = binding.node?.value;
      if (call?.callee?.name !== spec.name) continue;
      const x = number(parameter(call.args, arg.key, spec.args.indexOf(arg)));
      if (Number.isFinite(x)) data.push(x);
    }
    if (data.length) {
      const low = Math.min(...data),
        high = Math.max(...data);
      if (low < high) return { range: [low, high] };
      const half = Math.abs(low) || 1;
      return { range: [low - half, low + half] };
    }
  }
  return { range: range || [-5, 5], positive: support?.kind === 'posreals' };
}
function defaults(model: NotebookModel, spec: any, q: any) {
  if (spec.kind === 'kernel' || spec.pointOnly) return;
  const a = seed(model, spec, q.axis),
    b = seed(model, spec, q.other);
  q.seeds = [a, b];
  [q.from, q.to] = a.range.map(String);
  [q.bottom, q.top] = b.range.map(String);
}
async function refine(q: any, spec: any, probe: any) {
  const count = q.mode === 'plane' ? 2 : 1,
    likelihood = spec.kind === 'likelihood';
  const axes = q.seeds.slice(0, count);
  let bounds = axes.map((a: any) => a.range.slice());
  const steps = count === 1 ? 20 : 10;
  for (let i = 0; i < (likelihood ? 3 : 1); i++) {
    const grid = bounds.map(([lo, hi]: any) =>
      Array.from({ length: steps + 1 }, (_, j) => lo + ((hi - lo) * j) / steps)
    );
    const points = (grid[1] || [0]).flatMap((y: any) => grid[0].map((x: any) => [x, y]));
    let ys;
    try {
      ys = await probe(points);
    } catch {
      break;
    }
    const valid = ys.filter(Number.isFinite);
    if (!valid.length) break;
    const peak = Math.max(...valid),
      threshold = likelihood ? peak - 7 : -Infinity;
    const selected = points.filter((_: any, k: any) => Number.isFinite(ys[k]) && ys[k] >= threshold);
    const next = bounds.map(([lo, hi]: any, d: any) => {
      const x = selected.map((t: any) => t[d]),
        min = Math.min(...x),
        max = Math.max(...x),
        delta = (hi - lo) / steps;
      if (!likelihood) return min < max ? [min, max] : [lo, hi];
      if (min === lo && max === hi) return [lo, hi];
      let left = min - delta,
        right = max + delta;
      if (!axes[d].bounded) {
        if (min === lo) left -= (delta * steps) / 2;
        if (max === hi) right += (delta * steps) / 2;
      }
      if (axes[d].bounded || axes[d].positive) left = Math.max(axes[d].range[0], left);
      if (axes[d].bounded) right = Math.min(axes[d].range[1], right);
      return Number.isFinite(left) && Number.isFinite(right) && left < right ? [left, right] : [lo, hi];
    });
    if (next.every(([a, b]: any, d: any) => a === bounds[d][0] && b === bounds[d][1])) break;
    bounds = next;
  }
  const clean = (pair: any) => {
    const rounded = pair.map((x: any) => +x.toPrecision(6));
    return (rounded[0] < rounded[1] ? rounded : pair).map(String);
  };
  [q.from, q.to] = clean(bounds[0]);
  if (bounds[1]) [q.bottom, q.top] = clean(bounds[1]);
}
export { defaults, refine };
