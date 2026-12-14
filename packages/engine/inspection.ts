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
      out = Array.isArray(v) ? v.slice() : typeof k === 'number' ? [] : { ...v };
    out[k] = put(v?.[k], i + 1);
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

function axisPath(a: Axis, anchor: any, adjust?: string, fixed = new Set<string>()) {
  const others = (a.peers || []).filter((p) => p !== a && (a.group === 'ordered' || !fixed.has(p.key)));
  if ((a.group === 'zerosum' || a.group === 'stdsimplex') && !others.length)
    throw Error('Leave another component free to preserve the sum.');
  const x = read(anchor, a),
    j = a.peers?.indexOf(a) ?? -1;
  let { lo, hi } = a;
  const peer = others.find((p) => p.key === adjust) ?? (a.group === 'zerosum' ? others[others.length - 1] : undefined);
  if (a.group === 'ordered') {
    if (j > 0) lo = read(anchor, others[j - 1]);
    if (j < others.length) hi = read(anchor, others[j]);
  }
  if (a.group === 'stdsimplex')
    hi = peer ? x + read(anchor, peer) : x + others.reduce((sum, p) => sum + read(anchor, p), 0);
  if (a.group === 'stdsimplex' && !peer && x === hi)
    throw Error('Select a component to adjust at this simplex vertex.');
  const at = (u: number) => {
    let point = replace(anchor, a, u);
    if (peer && a.group !== 'ordered') point = replace(point, peer, read(anchor, peer) + (x - u));
    else if (a.group === 'stdsimplex') {
      for (const p of others) point = replace(point, p, read(anchor, p) * ((hi - u) / (hi - x)));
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

async function priorBatch(graph: any, prior: string, seed: number, count: number) {
  if (!Number.isSafeInteger(count) || count < 1) throw Error('Enter a positive prior draw count.');
  const { createWorkerHandler } = require('./worker.ts');
  const w = createWorkerHandler({ seed });
  const cache = new Map();
  const ctx = {
    ...graph,
    sampleCount: count,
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

// The displayed profile is relative to the same fixed anchor as the scan.
// Differences within a knot also cancel any constants omitted by the fit compiler.
async function profileScan(
  model: any,
  load: () => Promise<any>,
  objective: string,
  axes: Axis[],
  axis: Axis,
  path: ReturnType<typeof axisPath>,
  anchor: any,
  grid: number[],
  fixed: Float64Array,
  run: (p: any) => any,
  projected: ReturnType<typeof projection>,
  inputs: string[] | undefined,
  selected: (p: any) => number,
  held: Set<string>
) {
  const { fitLayout, fitMode } = require('./point-fit.ts');
  const { compileInferenceTarget } = require('./gradient-inference.ts');
  const { maximize } = require('./fit-mode.ts');
  const likelihood = objective === 'likelihood';
  if (!fixed) throw Error('This score has no separate likelihood.');
  if (axes.some((a) => a !== axis && !held.has(a.key) && a.discrete))
    throw Error('Profiling requires continuous nuisance parameters.');
  if (axes.length === 1) throw Error('No other parameters can adjust.');
  const multi = projected.projected && (inputs?.length ?? 0) > 1;
  let direct: ((point: any) => any) | undefined;
  // A joint chart coordinate cannot in general be held in place to fix a
  // model coordinate. Only use the analytic fit for a rectangular layout.
  if (!multi && !axes.some((a) => a.group || a.discrete)) {
    try {
      const prep = await engine.prepareInferenceTarget(
        model.source,
        model.name,
        { ...model.opts, inspect: false, fit: likelihood ? 'mle' : 'map' },
        load
      );
      const target = compileInferenceTarget(prep);
      const layout = fitLayout(prep);
      const mask = layout.map((c: any) => c.name === axis.key || held.has(c.name));
      if (!prep.charted && mask.filter(Boolean).length === held.size + 1) {
        direct = (point: any) => {
          const start = target.unconstrain(point);
          const base = target.score(start);
          const { mode } = fitMode(prep, target, { start, fixed: mask, maxIterations: 150 });
          return { ...mode, gain: mode.value - base };
        };
      }
    } catch {
      /* The score can exist even when its derivative cannot compile. */
    }
  }

  // Eliminate one component in each simplex or zero-sum vector. For a
  // generated coordinate, solve the level equation along the chosen input.
  const pivots = axes
    .filter((a) => a.peers && a.group !== 'ordered' && a === a.peers[0])
    .map((a) => {
      const others = a.peers!.filter((p) => p !== axis && !held.has(p.key));
      return others.find((p) => p.key === path.adjust) ?? others[others.length - 1];
    })
    .filter(Boolean);
  const free = axes.filter((a) => a !== axis && !held.has(a.key) && !pivots.includes(a));
  if (!free.length) throw Error('No other free parameters can adjust.');
  const lower = Float64Array.from(free, (a) => a.lo),
    upper = Float64Array.from(free, (a) => a.hi);
  const step = Math.cbrt(Number.EPSILON);
  function numeric(point: any, i: number) {
    const initial = Float64Array.from(free, (a) => read(point, a));
    function score(q: Float64Array) {
      let p = point;
      for (let k = 0; k < free.length; k++) p = replace(p, free[k], q[k]);
      function at(u: number) {
        let v = replace(p, axis, u);
        for (const pivot of pivots) {
          const target = pivot.group === 'stdsimplex' ? 1 : 0;
          const other = pivot.peers!.reduce((sum, a) => (a === pivot ? sum : sum + read(v, a)), 0);
          v = replace(v, pivot, target - other);
        }
        return v;
      }
      let u = grid[i],
        correction = 0;
      if (multi) {
        const goal = projected.x[i];
        for (let j = 0; j < 20; j++) {
          const h = step * Math.max(Math.abs(u), grid[grid.length - 1] - grid[0]);
          const a = Math.max(axis.lo, u - h),
            b = Math.min(axis.hi, u + h);
          const d = (selected(at(b)) - selected(at(a))) / (b - a);
          if (!Number.isFinite(d) || !d) return -Infinity;
          const du = (selected(at(u)) - goal) / d;
          if (!Number.isFinite(du)) return -Infinity;
          if (Math.abs(du) <= 1e-10 * Math.max(Math.abs(u), grid[grid.length - 1] - grid[0])) {
            if (projected.adjusted && !likelihood) correction = -Math.log(Math.abs(d));
            break;
          }
          u -= du;
          if (j === 19 || u < axis.lo || u > axis.hi) return -Infinity;
        }
      }
      const v = at(u);
      for (const a of axes) {
        const x = read(v, a);
        if (x < a.lo || x > a.hi || !Number.isFinite(x)) return -Infinity;
        if (a.group === 'ordered') {
          const j = a.peers!.indexOf(a);
          if (j && x <= read(v, a.peers![j - 1])) return -Infinity;
        }
      }
      try {
        return run(v)[likelihood ? 'likelihood' : 'total'] + correction;
      } catch {
        return -Infinity;
      }
    }
    const base = score(initial);
    const mode = maximize({
      initial,
      lower,
      upper,
      maxIterations: 150,
      valueGrad(q: Float64Array) {
        const value = score(q);
        const grad = q.map((x, j) => {
          const h = step * Math.max(1, Math.abs(x));
          const l = q.slice(),
            r = q.slice();
          l[j] = Math.max(lower[j], x - h);
          r[j] = Math.min(upper[j], x + h);
          const a = score(l),
            b = score(r);
          if (!Number.isFinite(a)) return (b - value) / (r[j] - x);
          if (!Number.isFinite(b)) return (value - a) / (x - l[j]);
          return (b - a) / (r[j] - l[j]);
        });
        return { value, grad };
      },
    });
    return { ...mode, gain: mode.value - base };
  }
  const failures: string[] = [],
    iterations: number[] = [];
  const delta = fixed.map((v, i) => {
    try {
      if (!Number.isFinite(v)) throw Error('Invalid fixed score.');
      const point = path.at(grid[i]);
      const mode = direct ? direct(point) : numeric(point, i);
      iterations[i] = mode.iterations;
      if (!mode.converged) throw Error(mode.status);
      if (!Number.isFinite(mode.gain) || mode.gain < -1e-7) throw Error('No finite improvement at the fitted point.');
      return v + Math.max(0, mode.gain);
    } catch (e) {
      failures[i] = (e as Error).message;
      return NaN;
    }
  });
  return {
    objective,
    delta,
    failures,
    iterations,
    free: free.map((a) => a.key),
    method: direct ? 'Analytic gradient' : 'Numerical gradient',
  };
}

// The importance ratio uses model density in common coordinates, even if a
// display shows a transformed quantity. Preserve the sampler's own weights.
function reweight(logRatios: Float64Array, weights?: number[]) {
  const n = logRatios.length;
  if (n < 2 || (weights && weights.length !== n)) throw Error('Use at least two matching posterior draws.');
  const old = weights || Array(n).fill(1 / n);
  const logs = logRatios.map((v, i) => (old[i] === 0 ? -Infinity : v + Math.log(old[i])));
  const peak = logs.reduce((a, b) => Math.max(a, b), -Infinity);
  if (!Number.isFinite(peak)) throw Error('No finite overlap. Use a fresh fit.');
  const next = logs.map((x) => Math.exp(x - peak));
  const sum = next.reduce((a, b) => a + b, 0);
  let largest = 0,
    overlap = 0,
    original = 0,
    squares = 0;
  for (let i = 0; i < n; i++) {
    next[i] /= sum;
    squares += next[i] ** 2;
    original += old[i] ** 2;
    largest = Math.max(largest, next[i]);
    overlap += Math.min(old[i], next[i]);
  }
  const ess = 1 / squares,
    before = 1 / original;
  return {
    weights: Array.from(next),
    ess,
    before,
    largest,
    overlap,
    weak: ess < before / 2 || overlap < 0.5 || largest > 0.1,
  };
}

async function compileInspection(model: any, load: () => Promise<any>) {
  const { source, opts, name } = model;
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
  return { domain, terms, run, axes, graph, deriv, projections };
}

// A reference fit optimises the whole model once. A profile instead
// optimises the remaining free coordinates separately at each scan point.
async function referenceFit(model: any, load: () => Promise<any>, fit: string, initial: any) {
  const { fitMode } = require('./point-fit.ts');
  const { compileInferenceTarget } = require('./gradient-inference.ts');
  const prepared = await engine.prepareInferenceTarget(
    model.source,
    model.name,
    { ...model.opts, inspect: false, fit },
    load
  );
  const target = compileInferenceTarget(prepared);
  const start = initial == null ? undefined : target.unconstrain(initial);
  const { mode } = fitMode(prepared, target, { start });
  if (!mode.converged) throw Error(fit.toUpperCase() + ' did not converge. ' + mode.status);
  return plain(target.constrain(mode.position));
}

function validatePoint(axes: Axis[], point: any) {
  for (const a of axes) {
    const value = a.path.reduce((v, k) => v?.[k], point);
    const x = typeof value === 'boolean' ? Number(value) : value;
    if (!Number.isFinite(x) || x < a.lo || x > a.hi || (a.discrete && !Number.isInteger(x)))
      throw Error('Enter a valid ' + (a.discrete ? 'integer ' : '') + 'value for ' + a.key + '.');
  }
}

async function createInspector(model: any, load: () => Promise<any>) {
  const { seed = 41 } = model;
  const { domain, terms, run, axes, graph, deriv, projections } = await compileInspection(model, load);
  // Only offer complete fixed model records. A preset can depend on loaded
  // data. Its name never selects a sampler start or changes the default draw.
  const presets = [];
  if (domain.set === 'record') {
    for (const [name, b] of graph.bindings) {
      const t = b.inferredType;
      if (name.startsWith('__') || b.phase !== 'fixed' || t?.kind !== 'record' || !t.fields) continue;
      if (Object.keys(t.fields).length !== domain.fields.length || !domain.fields.every((f: any) => f.name in t.fields))
        continue;
      const values = plain(graph.fixedValues.get(name));
      if (axes.every((a) => Number.isFinite(a.path.reduce((v, k) => v?.[k], values)))) presets.push({ name, values });
    }
  }
  const meta = {
    axes: axes.map((a) => a.key),
    generated: projections.variables,
    terms,
    seed,
    presets,
    fitted: model.fitted ? atom(model.fitted, 0, domain) : undefined,
    discreteAxes: axes.filter((a) => a.discrete).map((a) => a.key),
  };
  let measure = model.measure,
    label = model.label || 'Posterior';
  const point = model.point ?? (model.useFit ? meta.fitted : undefined);
  let reason = '';
  if (!measure && point == null) {
    try {
      const prior = deriv?.kind === 'bayesupdate' ? deriv.from : model.prior;
      const mass = graph.bindings.get(prior)?.inferredType?.mass;
      if (mass === 'locallyfinite') throw Error('This prior is improper. Supply a model point or fit the posterior.');
      let parent = graph.derivations[prior];
      while (['alias', 'normalize'].includes(parent?.kind)) parent = graph.derivations[parent.from];
      if (!prior || mass !== 'normalized' || parent?.kind === 'bayesupdate')
        throw Error('Choose a point or fit the model first.');
      label = 'Prior';
      measure = await priorBatch(graph, prior, seed, model.priorDraws ?? 48);
      if (!measure || !measureN(measure)) throw Error('No prior draws available.');
    } catch (e) {
      reason = (e as Error).message;
      measure = null;
    }
  }
  // Return the automatic preview once, so the viewer can extend its stream.
  let preview = !model.measure && label === 'Prior' && model.keepPreview ? measure : undefined;
  const count = measure ? measureN(measure) : 1;
  const logs = measure?.logWeights;
  if (logs && !logs.some(Number.isFinite)) throw Error('All sample weights are zero.');
  const weights: number[] | undefined =
    logs?.length && !logs.every((v: number) => v === logs[0])
      ? Array.from(engine.histogram.normaliseWeights(logs))
      : undefined;
  return async (req: any) => {
    let reference = req.point ?? (req.useDraws ? undefined : point);
    if (req.values) {
      reference = axes.reduce((p, a, i) => replace(p, a, req.values[i]), undefined);
    }
    let fittedPoint;
    if (req.fit) {
      if (req.fit !== 'map' && (req.fit !== 'mle' || deriv?.kind !== 'bayesupdate'))
        throw Error('This score has no separate likelihood.');
      fittedPoint = await referenceFit(model, load, req.fit, req.start ?? reference);
      if (!req.fitFor) reference = fittedPoint;
    }
    if (!measure && reference == null) return { ...meta, reason: reason || 'Supply a model point.' };
    const manual = reference != null;
    if (manual) {
      reference = plain(reference);
      validatePoint(axes, reference);
    }
    const get = (i: number) => (measure ? atom(measure, i, domain) : reference);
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
    if (req.alternative) {
      if (!model.measure || label !== 'Posterior' || count < 2 || manual || req.fixed)
        throw Error('Use retained posterior draws to estimate a change.');
      const alt = await compileInspection({ ...req.alternative, name: model.name }, load);
      if (JSON.stringify(alt.domain) !== JSON.stringify(domain))
        throw Error('The parameter domains changed. Use a fresh fit.');
      if (inputs && !alt.projections.variables[quantity])
        throw Error('The generated quantity changed. Use a fresh fit.');
      const projectNew = inputs ? alt.projections.compile(quantity, domain) : project;
      const before: number[] = [],
        after: number[] = [];
      const ratios = Float64Array.from({ length: count }, (_, i) => {
        if (weights && weights[i] === 0) {
          before.push(0);
          after.push(0);
          return -Infinity;
        }
        const p = get(i),
          a = run(p).total,
          b = alt.run(p).total;
        if (!Number.isFinite(a) || (!Number.isFinite(b) && b !== -Infinity))
          throw Error('Invalid score at draw ' + (i + 1) + '. Use a fresh fit.');
        before.push(selected(p));
        const values = b === -Infinity ? null : projectNew(p);
        if (values && values.length !== size) throw Error('The generated quantity changed shape. Use a fresh fit.');
        after.push(values ? values[component] : 0);
        if (!Number.isFinite(before[i]) || !Number.isFinite(after[i]))
          throw Error('Non-finite quantity at draw ' + (i + 1) + '.');
        return b - a;
      });
      const { weights: next, ...diagnostics } = reweight(ratios, weights);
      const levels: number[] = req.quantiles || [0.05, 0.5, 0.95];
      const summary = (v: number[], w?: number[]) => [
        v.reduce((sum, x, i) => sum + x * (w?.[i] ?? 1 / count), 0),
        ...levels.map((q) => quantile(v, w, q)),
      ];
      return {
        ...diagnostics,
        levels,
        original: summary(before, weights),
        estimate: summary(after, next.every((x) => x === next[0]) ? undefined : next),
      };
    }
    const values: number[] = [],
      upstream: number[] = [];
    const n = count;
    for (let i = 0; i < n; i++) {
      const p = get(i);
      values.push(selected(p));
      upstream.push(read(p, axis));
    }
    const w = weights;
    const median = quantile(values, w, 0.5);
    const distance = (i: number) =>
      (!w || w[i] > 0) && Number.isFinite(values[i]) ? Math.abs(values[i] - median) : Infinity;
    const medianIndex = values.reduce((best, _, i) => (distance(i) < distance(best) ? i : best), 0);
    const index = req.index ?? medianIndex;
    if (!Number.isInteger(index) || index < 0 || index >= n) throw Error('Choose an available draw.');
    const base = reference ?? get(index);
    let anchor = base;
    const held = new Set<string>();
    const fixed = req.fitFor ? { ...req.fixed, [req.fitFor]: { point: fittedPoint } } : req.fixed;
    for (const [key, setting] of Object.entries(fixed ?? {})) {
      const a = axes.find((a) => a.key === key);
      if (!a) throw Error('Unknown coordinate ' + key + '.');
      let value: number;
      if (typeof setting === 'number') value = setting;
      else if ((setting as any)?.point != null) value = read((setting as any).point, a);
      else {
        if (!measure || label !== 'Posterior')
          throw Error('Use posterior draws to fix a parameter at a posterior summary.');
        const samples = Array.from({ length: count }, (_, i) => read(get(i), a));
        if (setting === 'mean')
          value = samples.reduce((sum, v, i) => (w?.[i] === 0 ? sum : sum + v * (w?.[i] ?? 1 / count)), 0);
        else {
          const q = (setting as any)?.q;
          if (!Number.isFinite(q) || q < 0 || q > 1) throw Error('Enter a quantile from 0 to 1.');
          value = quantile(samples, w, q);
        }
      }
      if (a.discrete && !Number.isInteger(value))
        throw Error(key + ' needs an integer value. Choose a draw or an integer quantile.');
      anchor = replace(anchor, a, value);
      if (a !== axis) held.add(a.key);
    }
    if (fixed) validatePoint(axes, anchor);
    const path = axisPath(axis, anchor, req.adjust, held);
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
    const resolution = req.resolution ?? (req.refine ? 101 : 25);
    if (!Number.isSafeInteger(resolution) || resolution < 3) throw Error('Use at least three grid points.');
    const u = grid(path.x, lo, hi, resolution, axis.discrete);
    const projected = inputs
      ? projection(path, u, selected, !axis.discrete && req.transform !== false)
      : { x: u, projected: false, adjusted: false, jac: null };
    const scores = inspectScores(run, terms, anchor, u.map(path.at), projected.jac);
    const profile = req.profile
      ? await profileScan(
          model,
          load,
          req.profile,
          axes,
          axis,
          path,
          anchor,
          u,
          req.profile === 'likelihood' ? scores.likelihood! : scores.total,
          run,
          projected,
          inputs,
          selected,
          held
        )
      : undefined;
    const { at, ...constraints } = path;
    const priorPreview = preview;
    preview = undefined;
    return {
      ...meta,
      priorPreview,
      medianIndex,
      resolution,
      anchorValues: axes.map((a) => read(anchor, a)),
      reference: base,
      fittedPoint,
      selectedValue: selected(anchor),
      drawLabel: measure ? label : null,
      ...scores,
      profile,
      label:
        req.fit && !req.fitFor
          ? req.fit.toUpperCase()
          : (req.pointLabel ?? (req.point != null || req.values ? 'Manual' : label)),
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
      samples: measure ? (projected.projected ? values : upstream) : [],
      weights: w,
      anchorX: projected.projected ? selected(anchor) : path.x,
      generatedValues: inputs ? u.map((x) => selected(at(x))) : undefined,
    };
  };
}

module.exports = { reweight, createInspector, axesFor, axisPath, projection, inspectScores, quantile };
