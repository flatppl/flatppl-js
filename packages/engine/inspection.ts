// Run on a dedicated, disposable worker. A scan changes one coordinate of an
// actual joint point. In particular a vector of marginal medians is not a draw.
const engine = require('./index.ts');
const { evaluator, query, modelInput } = require('./gradient-inference.ts');
const { collectSelfRefs } = require('./ir-shared.ts');
const { measureN, valueOf } = require('./materialiser-shared.ts');
const { _sliceRow, _logicalDense, isValue } = require('./value.ts');

type Axis = {
  key: string;
  path: (string | number)[];
  lo: number;
  hi: number;
  discrete: boolean;
  group?: string;
  peers?: Axis[];
};

function axesFor(domain: any, target: string) {
  const axes: Axis[] = [];
  function walk(d: any, key: string, path: Axis['path']) {
    const indexed = (i: number) => key + '[' + (i + 1) + ']';
    switch (d.set) {
      case 'record':
        for (const f of d.fields) walk(f.set, key ? key + '.' + f.name : f.name, [...path, f.name]);
        return;
      case 'cartprod':
        d.of.forEach((f: any, i: number) => walk(f, indexed(i), [...path, i]));
        return;
      case 'cartpow': {
        const visit = (indices: number[]) => {
          if (indices.length === d.shape.length) {
            walk(d.of, key + '[' + indices.map((i) => i + 1).join(',') + ']', [...path, ...indices]);
            return;
          }
          for (let i = 0; i < d.shape[indices.length]; i++) visit([...indices, i]);
        };
        visit([]);
        return;
      }
      case 'ordered':
      case 'stdsimplex':
      case 'zerosum': {
        const peers: Axis[] = [];
        for (let i = 0; i < d.n; i++) {
          const simplex = d.set === 'stdsimplex';
          peers.push({
            key: indexed(i),
            path: [...path, i],
            group: d.set,
            peers,
            lo: simplex ? 0 : -Infinity,
            hi: simplex ? 1 : Infinity,
            discrete: false,
          });
        }
        axes.push(...peers);
        return;
      }
    }
    const discrete = ['integers', 'posintegers', 'nonnegintegers', 'booleans'].includes(d.set);
    const unit = ['unitinterval', 'booleans'].includes(d.set);
    const lo =
      d.set === 'interval'
        ? Number(d.lo)
        : d.set === 'posintegers'
          ? 1
          : unit || ['posreals', 'nonnegreals', 'nonnegintegers'].includes(d.set)
            ? 0
            : -Infinity;
    const hi = d.set === 'interval' ? Number(d.hi) : unit ? 1 : Infinity;
    axes.push({
      key: key || target,
      path,
      lo: Number.isNaN(lo) ? -Infinity : lo,
      hi: Number.isNaN(hi) ? Infinity : hi,
      discrete,
    });
  }
  walk(domain, domain.set === 'record' ? '' : target, []);
  return axes;
}

function read(point: any, axis: Axis) {
  return Number(axis.path.reduce((v, k) => v[k], point));
}

function replace(point: any, axis: Axis, value: number) {
  function put(v: any, i: number): any {
    if (i === axis.path.length) return typeof v === 'boolean' ? !!value : value;
    const k = axis.path[i],
      out = Array.isArray(v) ? v.slice() : { ...v };
    out[k] = put(v[k], i + 1);
    return out;
  }
  return put(point, 0);
}

function plain(v: any): any {
  if (isValue(v))
    return v.shape.length ? Array.from({ length: v.shape[0] }, (_, i) => plain(_sliceRow(v, i))) : v.data[0];
  if (ArrayBuffer.isView(v)) return Array.from(v as any);
  if (Array.isArray(v)) return v.map(plain);
  if (v && typeof v === 'object') return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, plain(x)]));
  return v;
}

function atom(m: any, i: number, domain: any): any {
  if (domain.set === 'record')
    return Object.fromEntries(domain.fields.map((f: any) => [f.name, atom(m.fields[f.name], i, f.set)]));
  if (m.elems) return m.elems.map((f: any, j: number) => atom(f, i, domain.of[j]));
  if (!m.dims?.length && m.samples) return m.samples[i];
  return plain(_sliceRow(valueOf(m) ?? { shape: [measureN(m), ...m.dims], data: m.samples }, i));
}

function axisPath(a: Axis, anchor: any, adjust?: string) {
  const others = (a.peers || []).filter((p) => p !== a);
  const x = read(anchor, a),
    j = a.peers?.indexOf(a) ?? -1;
  let { lo, hi } = a;
  const peer = others.find((p) => p.key === adjust) ?? (a.group === 'zerosum' ? others[others.length - 1] : undefined);
  if (a.group === 'ordered') {
    if (j > 0) lo = read(anchor, others[j - 1]);
    if (j < others.length) hi = read(anchor, others[j]);
  }
  if (a.group === 'stdsimplex' && peer) hi = x + read(anchor, peer);
  if (a.group === 'stdsimplex' && !peer && x === 1) throw Error('Select a component to adjust at this simplex vertex.');
  const at = (u: number) => {
    let point = replace(anchor, a, u);
    if (peer && a.group !== 'ordered') point = replace(point, peer, read(anchor, peer) + (x - u));
    else if (a.group === 'stdsimplex') {
      for (const p of others) point = replace(point, p, read(anchor, p) * ((1 - u) / (1 - x)));
    }
    return point;
  };
  return { at, lo, hi, x, group: a.group, adjust: peer?.key, peers: others.map((p) => p.key) };
}

function quantile(values: number[], weights: number[] | undefined, p: number) {
  const ix = values.map((_, i) => i).filter((i) => Number.isFinite(values[i]) && (!weights || weights[i] > 0));
  ix.sort((a, b) => values[a] - values[b]);
  if (!ix.length) throw Error('The selected quantity has no finite draws with positive weight.');
  if (weights) {
    let c = 0;
    for (const i of ix) if ((c += weights[i]) >= p) return values[i];
    return values[ix[ix.length - 1]];
  }
  const pos = (ix.length - 1) * p,
    j = Math.floor(pos);
  return values[ix[j]] + (values[ix[Math.ceil(pos)]] - values[ix[j]]) * (pos - j);
}

function vector(v: any): number[] {
  return typeof v === 'number' ? [v] : Array.from(isValue(v) ? _logicalDense(v).data : v);
}

function generated(graph: any, deriv: any, axes: Axis[]) {
  const fields = new Map<string, string>();
  for (const d of deriv?.subs ?? [deriv]) {
    d?.paramKwargs?.forEach((key: string, i: number) => fields.set(d.params?.[i] ?? key, key));
  }
  const prior = graph.derivations[deriv?.from];
  const record = prior?.kind === 'alias' ? graph.derivations[prior.from] : prior;
  if (deriv?.kind === 'bayesupdate') {
    for (const [k, v] of Object.entries(record?.fields || {})) {
      if (typeof v === 'string' && graph.bindings.get(v)?.type === 'draw') fields.set(v, k);
    }
    for (const a of axes) {
      const root = String(a.path[0]);
      const field = record?.fields?.[root],
        ref = graph.derivations[field]?.from;
      const draw = graph.bindings.get(root),
        copy = graph.bindings.get(ref);
      const start = draw?.ir?.loc?.start,
        origin = copy?.ir?.loc?.start;
      if (
        draw?.type === 'draw' &&
        copy?.absorbedByLaw &&
        start &&
        origin &&
        start.line === origin.line &&
        start.col === origin.col
      )
        fields.set(root, root);
    }
  }
  const memo = new Map<string, Set<string> | null>();
  function deps(name: string): Set<string> | null {
    if (fields.has(name)) return new Set([fields.get(name)!]);
    if (memo.has(name)) return memo.get(name)!;
    const b = graph.bindings.get(name);
    if (!b || b.phase === 'fixed' || graph.fixedValues.has(name)) return new Set();
    if (!b.ir || ['draw', 'input'].includes(b.type)) return null;
    memo.set(name, null);
    const found = new Set<string>();
    for (const ref of collectSelfRefs(b.ir, true)) {
      const via = deps(ref);
      if (!via) return null;
      via.forEach((k) => found.add(k));
    }
    memo.set(name, found);
    return found;
  }
  const variables: Record<string, string[]> = Object.create(null);
  for (const [name, b] of graph.bindings) {
    const type = b.inferredType;
    if (
      fields.has(name) ||
      name.includes('$') ||
      name.startsWith('__') ||
      !['real', 'integer'].includes((type?.elem ?? type)?.prim)
    )
      continue;
    const via = deps(name);
    if (!via?.size) continue;
    const inputs = axes.filter((a) => via.has(String(a.path[0]))).map((a) => a.key);
    if (inputs.length) variables[name] = inputs;
  }
  function compile(name: string, domain: any) {
    const run = evaluator(graph, new Set(fields.keys()), graph.bindings.get(name).ir);
    return (p: any) => {
      const point = modelInput(p, domain);
      return vector(run(Object.fromEntries(Array.from(fields, ([n, k]) => [n, point[k]]))));
    };
  }
  return { variables, compile };
}

async function priorBatch(graph: any, prior: string, seed: number) {
  const { createWorkerHandler } = require('./worker.ts');
  const w = createWorkerHandler({ seed });
  const cache = new Map();
  const ctx = {
    ...graph,
    sampleCount: 48,
    rootSeed: seed,
    rootKey: engine.rng.keyFromSeed(seed),
    marginalizationCount: 64,
    getMeasure: (name: string) => {
      if (!cache.has(name)) cache.set(name, engine.materialiser.materialiseMeasure(name, ctx));
      return cache.get(name);
    },
    sendWorker: async (message: any) => {
      const reply = await w.handle(message);
      if (reply?.type === 'error') throw Error(reply.message);
      return reply;
    },
  };
  return ctx.getMeasure(prior);
}

function grid(x: number, lo: number, hi: number, count: number, integer: boolean) {
  if (!(Number.isFinite(lo) && Number.isFinite(hi) && lo < hi))
    throw Error('Enter two finite, increasing bounds within support.');
  const points = new Set<number>();
  for (let j = 0; j < count; j++) {
    const u = lo + ((hi - lo) * j) / (count - 1);
    points.add(integer ? Math.round(u) : u);
  }
  if (x >= lo && x <= hi) points.add(x);
  if (points.size < 2) throw Error('Choose bounds with at least two distinct values.');
  return [...points].sort((a, b) => a - b);
}

function projection(
  path: ReturnType<typeof axisPath>,
  grid: number[],
  project: (p: any) => number,
  transform: boolean
) {
  const x = grid.map((u) => project(path.at(u)));
  const direction = Math.sign(x[x.length - 1] - x[0]);
  const monotone = direction && x.every((v, i) => Number.isFinite(v) && (!i || direction * (v - x[i - 1]) > 0));
  const correction = (u: number) => {
    const step = Math.cbrt(Number.EPSILON) * Math.max(Math.abs(u), grid[grid.length - 1] - grid[0]);
    const a = Math.max(path.lo, u - step),
      b = Math.min(path.hi, u + step);
    return -Math.log(Math.abs((project(path.at(b)) - project(path.at(a))) / (b - a)));
  };
  const jac = transform && monotone ? grid.map(correction) : [];
  const adjusted = !!jac.length && jac.every(Number.isFinite) && Number.isFinite(correction(path.x));
  return {
    x: monotone ? x : grid,
    projected: !!monotone,
    adjusted,
    jac: adjusted ? jac.map((v) => v - correction(path.x)) : null,
  };
}

function inspectScores(run: (p: any) => any, terms: string[][], anchor: any, points: any[], jac: number[] | null) {
  const base = run(anchor);
  if (!Number.isFinite(base.total))
    throw Error('The anchor has non-finite log density. Choose a different draw or point.');
  const cols = ['total', ...('prior' in base ? ['prior', 'likelihood'] : []), ...terms.map((_, i) => 'term' + i)];
  const asRows = (result: any) => cols.flatMap((key) => vector(result[key]));
  const zero = asRows(base);
  const rows = zero.map(() => new Float64Array(points.length).fill(NaN));
  const failures: string[] = [];
  for (const [j, point] of points.entries()) {
    try {
      const current = asRows(run(point));
      if (current.length !== rows.length) throw Error('The score changed shape.');
      for (let i = 0; i < rows.length; i++) rows[i][j] = current[i] - zero[i];
      if (jac) {
        rows[0][j] += jac[j];
        if ('prior' in base) rows[1][j] += jac[j];
      }
      if (!Number.isFinite(rows[0][j])) failures[j] = 'Outside the finite score region';
    } catch (e) {
      failures[j] = (e as Error).message;
    }
  }
  const total = rows[0],
    prior = 'prior' in base ? rows[1] : null,
    likelihood = prior ? rows[2] : null;
  let offset = prior ? 3 : 1;
  const blocks = terms.map(([part, binding], i) => {
    const size = vector(base['term' + i]).length;
    const values = rows.slice(offset, offset + size);
    offset += size;
    return { part, binding, values };
  });
  if (jac)
    blocks.push({ part: prior ? 'prior' : 'joint', binding: 'Change of variables', values: [Float64Array.from(jac)] });
  return { total, prior, likelihood, blocks, failures };
}

async function createInspector(model: any, load: () => Promise<any>) {
  const { source, opts, name, seed = 41 } = model;
  const prepared = await engine.prepareInferenceTarget(source, name, { ...opts, inspect: true }, load);
  if (!prepared.terms) throw Error('This compiler lacks Inspect support.');
  const { domain, terms } = prepared;
  const score = query(prepared.source, prepared.opts);
  const evaluate = evaluator(score, 'point', score.bindings.get('outputs').ir);
  const run = (p: any) => evaluate(modelInput(p, domain));
  const axes = axesFor(domain, name);
  const graph = query(source, opts);
  let deriv = graph.derivations[name];
  while (['alias', 'normalize'].includes(deriv?.kind)) deriv = graph.derivations[deriv.from];
  const projections = generated(graph, deriv, axes);
  const meta = { axes: axes.map((a) => a.key), generated: projections.variables, terms, seed };
  let measure = model.measure,
    label = model.label || 'Posterior';
  let point = model.point,
    reason = '';
  if (!measure && point == null) {
    try {
      const prior = deriv?.kind === 'bayesupdate' ? deriv.from : null;
      const mass = graph.bindings.get(prior)?.inferredType?.mass;
      if (mass === 'locallyfinite') throw Error('This prior is improper. Supply a model point or fit the posterior.');
      let parent = graph.derivations[prior];
      while (['alias', 'normalize'].includes(parent?.kind)) parent = graph.derivations[parent.from];
      if (!prior || mass !== 'normalized' || parent?.kind === 'bayesupdate')
        throw Error('Choose a point or fit the model first.');
      label = 'Prior';
      measure = await priorBatch(graph, prior, seed);
      if (!measure || !measureN(measure)) throw Error('No prior draws available.');
    } catch (e) {
      reason = (e as Error).message;
      measure = null;
    }
  }
  const count = measure ? measureN(measure) : 1;
  const logs = measure?.logWeights;
  if (logs && !logs.some(Number.isFinite)) throw Error('All sample weights are zero.');
  const weights: number[] | undefined =
    logs?.length && !logs.every((v: number) => v === logs[0])
      ? Array.from(engine.histogram.normaliseWeights(logs))
      : undefined;
  return async (req: any) => {
    if (req.point !== undefined) {
      point = req.point;
      label = 'Manual';
    }
    if (!measure && point == null) return { ...meta, reason: reason || 'Supply a model point.' };
    const manual = point != null;
    const get = (i: number) => (manual ? plain(point) : atom(measure, i, domain));
    const focus = /^(.*)\[(\d+)\]$/.exec(req.quantity ?? '');
    const fromPlot = focus && projections.variables[focus[1]] ? focus : null;
    const quantity = fromPlot?.[1] || req.quantity || axes[0]?.key;
    const inputs = projections.variables[quantity];
    const axis = axes.find((a) => a.key === (inputs ? req.vary || inputs[0] : quantity));
    if (!axis || (inputs && !inputs.includes(axis.key))) throw Error('Choose an input for this quantity.');
    const project = inputs ? projections.compile(quantity, domain) : (p: any) => [read(p, axis)];
    const component = req.component ?? (fromPlot ? Number(fromPlot[2]) - 1 : 0);
    const size = project(get(0)).length;
    if (!Number.isInteger(component) || component < 0) throw Error('Choose a component starting at 1.');
    if (component >= size) throw Error('This component is outside the generated quantity.');
    const selected = (p: any) => project(p)[component];
    const values: number[] = [],
      upstream: number[] = [];
    const n = manual ? 1 : count;
    for (let i = 0; i < n; i++) {
      const p = get(i);
      values.push(selected(p));
      upstream.push(read(p, axis));
    }
    const w = manual ? undefined : weights;
    const median = quantile(values, w, 0.5);
    const distance = (i: number) =>
      (!w || w[i] > 0) && Number.isFinite(values[i]) ? Math.abs(values[i] - median) : Infinity;
    const index = req.index ?? values.reduce((best, _, i) => (distance(i) < distance(best) ? i : best), 0);
    if (!Number.isInteger(index) || index < 0 || index >= n) throw Error('Choose an available draw.');
    const anchor = get(index);
    const path = axisPath(axis, anchor, req.adjust);
    const q = req.quantiles ?? [0.05, 0.95];
    const a = quantile(upstream, w, Math.min(...q)),
      b = quantile(upstream, w, Math.max(...q));
    const pad = (b - a) / 2 || Math.max(Math.abs(path.x) * 0.5, axis.discrete ? 3 : 1);
    let lo = Math.max(path.lo, req.lo ?? Math.min(path.x, a - pad));
    let hi = Math.min(path.hi, req.hi ?? Math.max(path.x, b + pad));
    if (axis.discrete) {
      lo = Math.ceil(lo);
      hi = Math.floor(hi);
    }
    // Do not place an automatic grid point at a pole (e.g. lifetime at zero rate).
    if (inputs && req.lo == null && !Number.isFinite(selected(path.at(lo)))) lo = Math.min(a, path.x);
    if (inputs && req.hi == null && !Number.isFinite(selected(path.at(hi)))) hi = Math.max(b, path.x);
    const u = grid(path.x, lo, hi, req.refine ? 101 : 25, axis.discrete);
    const projected = inputs
      ? projection(path, u, selected, !axis.discrete && req.transform !== false)
      : { x: u, projected: false, adjusted: false, jac: null };
    const scores = inspectScores(run, terms, anchor, u.map(path.at), projected.jac);
    const { at, ...constraints } = path;
    return {
      ...meta,
      ...scores,
      label,
      index,
      anchor,
      quantity,
      component,
      size,
      vary: axis.key,
      discrete: axis.discrete,
      path: constraints,
      lo,
      hi,
      u,
      ...projected,
      samples: projected.projected ? values : upstream,
      weights: w,
      anchorX: projected.projected ? values[index] : path.x,
      generatedValues: inputs ? u.map((x) => selected(at(x))) : undefined,
    };
  };
}

module.exports = { createInspector, axesFor, axisPath, projection, inspectScores, quantile };
