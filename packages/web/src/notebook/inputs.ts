import type { Ctx } from '../../../viewer/src/types.js';
import type { NotebookModel } from './notation.js';
// Construct a point or slice from the input types reported by FlatPPL.
import * as nbNotation from './notation.js';
import * as nbRanges from './ranges.js';
import { posteriorDerivation } from '../../../viewer/src/util.js';
const { esc } = nbNotation;
const FE = window.FlatPPLEngine;
const labels: Record<string, string> = { theta: 'θ', alpha: 'α', beta: 'β', sigma: 'σ', mu: 'μ' };
const labelKey = (key: string) => labels[key] || key;
const number = (v: any) => String(+v.toPrecision(5)).replace(/^-/, '−');
function plan(c: any, model: NotebookModel) {
  if (!model || c?.type !== 'eq') return null;
  const { bindings, derivations, fixedValues } = model.values;
  let name = c.id,
    type = bindings.get(name)?.inferredType;
  // A draw reified as a kernel can use the same boundary values.
  if (c.kind === 'draw')
    for (const [key, b] of bindings) {
      const call = b.node?.value;
      if (b.inferredType?.kind === 'kernel' && call?.callee?.name === 'kernelof' && call.args[0]?.name === name) {
        name = key;
        type = b.inferredType;
        break;
      }
    }
  if (['function', 'likelihood', 'kernel'].includes(type?.kind)) {
    const mode = type.kind,
      fields = [],
      args = [];
    if (!type.inputs?.length) return null;
    for (const input of type.inputs) {
      const t = input.type,
        vector = t.kind === 'array',
        count = vector ? t.shape?.[0] : 1;
      if (!Number.isInteger(count) || count < 1 || (vector && t.rank !== 1)) return null;
      const el = vector ? t.elem : t;
      if (!['scalar', 'any'].includes(el?.kind) || (el.prim && !['real', 'integer'].includes(el.prim))) return null;
      const start = fields.length;
      for (let i = 0; i < count; i++) {
        const label = labelKey(input.name) + (vector ? '[' + (i + 1) + ']' : '');
        fields.push({ label, integer: el.prim === 'integer' });
      }
      args.push({ key: input.name, start, count, vector });
    }
    const returns = type.result;
    if (mode === 'function' && !['any', 'scalar', 'array'].includes(returns?.kind)) return null;
    return { kind: mode, name, args, fields, pointOnly: returns?.kind === 'array' || fields.every((f) => f.integer) };
  }
  const v = fixedValues.get(name);
  if (v !== undefined)
    return ['number', 'string', 'boolean'].includes(typeof v) || v?.shape ? { kind: 'fixed' } : null;
  const d = derivations[name];
  if (!d || d.kind === 'unsupported' || !['scalar', 'measure', 'array', 'record', 'tuple'].includes(type?.kind))
    return null;
  return { kind: posteriorDerivation({ derivationsState: model.values } as Ctx, name) ? 'posterior' : 'sample' };
}
function blank(spec: any, model: NotebookModel) {
  const axis = spec.fields.findIndex((f: any) => !f.integer);
  const q = {
    auto: true,
    mode: spec.kind === 'kernel' ? 'sample' : spec.pointOnly ? 'point' : 'slice',
    axis,
    other: spec.fields.findIndex((f: any, i: number) => !f.integer && i !== axis),
    from: '',
    to: '',
    bottom: '',
    top: '',
    params: spec.fields.map(() => ''),
    log: false,
  };
  nbRanges.defaults(model, spec, q);
  return q;
}
function input(label: string, field: any, value: any, step = 'any') {
  return (
    '<label>' +
    esc(label) +
    '<input type="number" step="' +
    step +
    '" required aria-label="' +
    esc(label) +
    '" data-arg="' +
    field +
    '" value="' +
    esc(value) +
    '"></label>'
  );
}
function form(entry: any) {
  const { spec, form: q, p } = entry,
    plane = q.mode === 'plane',
    slice = plane || q.mode === 'slice';
  const options = (axis: any) =>
    spec.fields
      .map((f: any, i: number) =>
        f.integer
          ? ''
          : '<option value="' + i + '"' + (axis === i ? ' selected' : '') + '>' + esc(f.label) + '</option>'
      )
      .join('');
  const params = spec.fields
    .map((f: any, i: number) =>
      slice && (q.axis === i || (plane && q.other === i))
        ? ''
        : input(f.label, i, q.params[i], f.integer ? '1' : 'any')
    )
    .join('');
  const axisRow = (name: string, field: any, a: any, b: any) =>
    '<label>' +
    name +
    ' <select data-arg="' +
    field +
    '" aria-label="' +
    name +
    '">' +
    options(q[field]) +
    '</select></label>' +
    input(a === 'from' ? 'From' : 'Y from', a, q[a]) +
    input(a === 'from' ? 'To' : 'Y to', b, q[b]);
  const ranges = slice
    ? axisRow(plane ? 'X' : 'Vary', 'axis', 'from', 'to') +
      (plane ? '<div class="nb-axis-break"></div>' + axisRow('Y', 'other', 'bottom', 'top') : '')
    : '';
  const switcher =
    q.mode === 'sample'
      ? '<strong>Conditional draws</strong>'
      : spec.pointOnly
        ? '<strong>Evaluate</strong>'
        : '<div class="nb-modes" role="group" aria-label="Evaluation">' +
          Object.entries({ slice: 'Slice', ...(q.other >= 0 ? { plane: '2D slice' } : {}), point: 'At a point' })
            .map(
              ([m, title]) =>
                '<button data-method="' + m + '" aria-pressed="' + (q.mode === m) + '">' + title + '</button>'
            )
            .join('') +
          '</div>';
  const log =
    spec.kind === 'likelihood'
      ? '<label><input type="checkbox" data-arg="log"' + (q.log ? ' checked' : '') + '>Log likelihood</label>'
      : '';
  const auto = slice
    ? '<label title="Estimate the range when you press Plot. Editing a bound switches to manual ranges."><input type="checkbox" data-arg="auto"' +
      (q.auto ? ' checked' : '') +
      '>Auto range</label>'
    : '';
  const sampling = q.mode === 'sample';
  const count =
    sampling && !entry.sample
      ? '<label>Draws <input type="number" min="1" max="2147483647" step="1" required data-draws aria-label="Draws" value="' +
        esc(p.count) +
        '"></label>'
      : '';
  const action =
    sampling && entry.sample
      ? ''
      : '<button type="button" class="nb-submit" data-do="run">' +
        (slice ? 'Plot' : sampling ? 'Sample' : 'Evaluate') +
        '</button>';
  return (
    '<div class="nb-param"><div class="nb-param-top">' +
    switcher +
    auto +
    log +
    '</div><div class="nb-param-fields">' +
    ranges +
    params +
    count +
    action +
    '</div></div>'
  );
}
function controls(article: any, visible: any, evaluate: any, getModel: any) {
  function changed(row: any, t: any) {
    const entry = visible.get(row.dataset.cell),
      q = entry.form;
    const key = t.dataset.arg;
    if (key === 'axis' || key === 'other') {
      const alt = key === 'axis' ? 'other' : 'axis';
      if (q[alt] === Number(t.value)) q[alt] = q[key];
      q[key] = Number(t.value);
    } else if (key === 'log') q.log = t.checked;
    else if (key === 'auto') q.auto = t.checked;
    else if (['from', 'to', 'bottom', 'top'].includes(key)) {
      q[key] = t.value;
      q.auto = false;
      row.querySelector('[data-arg=auto]').checked = false;
    } else if (key !== undefined) q.params[+key] = t.value;
    else if (t.hasAttribute('data-draws')) entry.p.count = t.value;
    else q.mode = t.dataset.method;
    if (key === 'axis' || key === 'other' || key === 'auto' || t.dataset.method) {
      if (q.auto) nbRanges.defaults(getModel(), entry.spec, q);
      row.querySelector('.nb-param').outerHTML = form(entry);
    }
    row.querySelector('.nb-param-message')?.remove();
    if (entry.pending || entry.curve || entry.point !== undefined || entry.sample) {
      entry.inputChanged = true;
      row.querySelector('.nb-res')?.classList.add('is-stale');
      const badge = row.querySelector('.nb-input-stale');
      if (badge) badge.hidden = false;
    }
  }
  article.addEventListener('click', (e: any) => {
    const t = e.target.closest('[data-method]');
    if (t) changed(t.closest('[data-cell]'), t);
  });
  article.addEventListener('input', (e: any) => {
    const t = e.target;
    if (!t.closest('.nb-param')) return;
    t.setCustomValidity('');
    changed(t.closest('[data-cell]'), t);
  });
  article.addEventListener('keydown', (e: any) => {
    if (e.key === 'Enter' && e.target.closest('.nb-param input[type=number]')) {
      e.preventDefault();
      evaluate(e.target.closest('[data-cell]').dataset.cell);
    }
  });
}
function statement(spec: any, state: any, t?: number, u?: number) {
  const numbers = state.params.map((raw: any, i: number) => {
    const x =
      (state.mode === 'slice' || state.mode === 'plane') && i === state.axis
        ? t!
        : state.mode === 'plane' && i === state.other
          ? u!
          : Number(raw);
    return spec.fields[i].integer || !Number.isInteger(x) || Math.abs(x) >= 1e21 ? String(x) : x.toFixed(1);
  });
  const args = spec.args
    .map((a: any) => {
      const v = a.vector ? '[' + numbers.slice(a.start, a.start + a.count).join(', ') + ']' : numbers[a.start];
      return a.key + ' = ' + v;
    })
    .join(', ');
  return spec.kind === 'likelihood'
    ? 'logdensityof(' + spec.name + ', record(' + args + '))'
    : spec.name + '(' + args + ')';
}
function uniquePrefix(model: NotebookModel) {
  let prefix = 'nbPreview';
  while (model.source.includes(prefix)) prefix += 'X';
  return prefix;
}
function applied(model: NotebookModel, entry: any) {
  const name = uniquePrefix(model);
  return { name, source: model.executable + '\n' + name + ' = ' + statement(entry.spec, entry.form) + '\n' };
}
async function evaluateGrid(model: NotebookModel, spec: any, q: any, sendWorker: any, points: any, probe = false) {
  const slice = q.mode === 'slice' || q.mode === 'plane';
  const prefix = uniquePrefix(model);
  const source =
    model.executable +
    '\n' +
    points.map(([x, y]: any, i: number) => prefix + i + ' = ' + statement(spec, q, x, y)).join('\n') +
    '\n';
  const parsed = FE.processSource(source, model.processOpts);
  const issue = parsed.diagnostics.find((d: any) => d.severity === 'error');
  if (issue) throw Error(issue.message);
  const built = FE.orchestrator.buildDerivations(parsed.linkedBindings, {
    moduleRegistry: parsed.linkedModuleRegistry,
  });
  const cache = new Map();
  const ctx = {
    ...built,
    sampleCount: 1,
    rootSeed: 42,
    sendWorker,
    getMeasure(key: any) {
      if (posteriorDerivation({ derivationsState: built } as Ctx, key))
        throw Error('A posterior requires an explicit sample.');
      if (!cache.has(key)) cache.set(key, FE.materialiser.materialiseMeasure(key, ctx));
      return cache.get(key);
    },
  };
  return Promise.all(
    points.map(async (_: any, i: number) => {
      const key = prefix + i;
      let v = built.fixedValues.get(key);
      if (v === undefined) {
        if (!built.derivations[key]) throw Error('The model cannot evaluate this point.');
        const m = await ctx.getMeasure(key);
        v = m.shape === 'array' ? FE.value._sliceRow(m.value, 0) : m.samples[0];
      }
      if (probe) return v;
      if (spec.kind === 'likelihood' && !q.log) v = Math.exp(v);
      if (spec.kind === 'likelihood' && q.log && v === -Infinity) return v;
      if (typeof v === 'number' && !Number.isFinite(v))
        throw Error('The result is not finite. Try a different range.');
      if (slice && typeof v !== 'number') throw Error('Choose At a point for an array result.');
      return v;
    })
  );
}
async function points(model: NotebookModel, entry: any, sendWorker: any) {
  const { spec, form: q } = entry,
    plane = q.mode === 'plane',
    slice = plane || q.mode === 'slice';
  if (q.auto && slice) {
    nbRanges.defaults(model, spec, q);
    await nbRanges.refine(q, spec, (pts: any) => evaluateGrid(model, spec, q, sendWorker, pts, true));
  }
  const size = 25;
  const xs = Array.from(
    { length: plane ? size * size : slice ? 101 : 1 },
    (_, i) => Number(q.from) + (Number(q.to) - Number(q.from)) * (plane ? (i % size) / (size - 1) : i / 100)
  );
  const at = (i: number) =>
    Number(q.bottom) + ((Number(q.top) - Number(q.bottom)) * Math.floor(i / size)) / (size - 1);
  const ys = await evaluateGrid(
    model,
    spec,
    q,
    sendWorker,
    xs.map((x, i) => [x, at(i)])
  );
  if (!slice) return { point: ys[0] };
  if (!ys.some(Number.isFinite)) throw Error('No finite values in this range.');
  const yname = spec.kind === 'likelihood' ? (q.log ? 'Log likelihood' : 'Likelihood') : spec.name;
  if (plane)
    return { curve: heatmap(xs, at, ys, size, spec.fields[q.axis].label, spec.fields[q.other].label, yname) };
  return { curve: chart(xs, ys, spec.fields[q.axis].label, yname) };
}
function heatmap(xs: number[], at: any, vs: number[], size: number, xname: string, yname: string, title: string) {
  const lo = Math.min(...vs.filter(Number.isFinite)),
    hi = Math.max(...vs.filter(Number.isFinite)),
    dx = 400 / (size - 1),
    dy = 224 / (size - 1);
  const color = (t: any) => 'rgb(' + [235 - 214 * t, 244 - 146 * t, 245 - 108 * t].map(Math.round).join(',') + ')';
  const X = (i: number) => 76 + dx * i,
    Y = (j: number) => 247 - dy * j;
  const label = (x: any, y: any, t: any, align = 'middle') =>
    '<text x="' + x + '" y="' + y + '" text-anchor="' + align + '">' + esc(t) + '</text>';
  let pixels = '',
    axes = '',
    lines = '';
  for (let i = 0; i < size; i++) {
    if (i % 6 === 0) axes += label(X(i), 271, number(xs[i])) + label(58, Y(i) + 4, number(at(i * size)), 'end');
    axes +=
      '<rect x="502" y="' +
      (23 + (224 * i) / size) +
      '" width="13" height="' +
      (224 / size + 0.5) +
      '" fill="' +
      color(1 - i / (size - 1)) +
      '"/>';
    for (let j = 0; j < size; j++) {
      const k = i + j * size,
        t = hi === lo ? 0.5 : (vs[k] - lo) / (hi - lo);
      if (!Number.isFinite(vs[k])) continue;
      pixels +=
        '<rect x="' +
        (X(i) - dx / 2) +
        '" y="' +
        (Y(j) - dy / 2) +
        '" width="' +
        (dx + 0.3) +
        '" height="' +
        (dy + 0.3) +
        '" fill="' +
        color(t) +
        '"><title>' +
        esc(xname) +
        ' = ' +
        number(xs[i]) +
        ', ' +
        esc(yname) +
        ' = ' +
        number(at(k)) +
        ' · ' +
        esc(title) +
        ' = ' +
        number(vs[k]) +
        '</title></rect>';
      if (i === size - 1 || j === size - 1 || hi === lo) continue;
      const corners = [
        [i, j, vs[k]],
        [i + 1, j, vs[k + 1]],
        [i + 1, j + 1, vs[k + 1 + size]],
        [i, j + 1, vs[k + size]],
      ];
      if (corners.some((c) => !Number.isFinite(c[2]))) continue;
      for (let l = 1; l < 7; l++) {
        const level = lo + ((hi - lo) * l) / 7,
          points = [];
        for (let e = 0; e < 4; e++) {
          const [a, b, v] = corners[e],
            [c, d, w] = corners[(e + 1) % 4];
          if (v < level === w < level) continue;
          const r = (level - v) / (w - v);
          points.push(X(a + (c - a) * r).toFixed(2) + ' ' + Y(b + (d - b) * r).toFixed(2));
        }
        if (points.length === 4 && corners.reduce((s, p) => s + p[2], 0) / 4 < level !== corners[0][2] < level)
          points.push(points.shift());
        while (points.length >= 2) lines += 'M' + points.shift() + 'L' + points.shift();
      }
    }
  }
  return (
    '<div class="nb-curve nb-plane"><strong>' +
    esc(title) +
    '</strong><svg viewBox="0 0 618 292" role="img" aria-label="' +
    esc(title + ' by ' + xname + ' and ' + yname) +
    '">' +
    pixels +
    '<path d="' +
    lines +
    '"/>' +
    axes +
    label(276, 289, xname) +
    label(60, 12, yname, 'end') +
    label(522, 31, number(hi), 'start') +
    label(522, 247, number(lo), 'start') +
    '</svg></div>'
  );
}
function chart(xs: number[], ys: number[], xname: string, yname: string) {
  const low = Math.min(...ys.filter(Number.isFinite)),
    high = Math.max(...ys.filter(Number.isFinite));
  const pad = low === high ? Math.max(0.5, Math.abs(low) * 0.05) : (high - low) * 0.06;
  const ymin = low >= 0 ? Math.max(0, low - pad) : low - pad,
    ymax = high + pad;
  const at = (i: number) => [69 + (512 * i) / (xs.length - 1), 161 - (145 * (ys[i] - ymin)) / (ymax - ymin)];
  function marks(lo: number, hi: number, n: any) {
    const span = hi - lo,
      base = 10 ** Math.floor(Math.log10(span / n));
    const step = base * ([1, 2, 2.5, 5, 10].find((v) => v * base >= span / n) || 10);
    return Array.from({ length: n + 1 }, (_, i) => (Math.ceil(lo / step) + i) * step).filter(
      (v) => v <= hi + step * 1e-10
    );
  }
  let grid = '';
  for (const v of marks(ymin, ymax, 5)) {
    const y = 161 - (145 * (v - ymin)) / (ymax - ymin);
    grid +=
      '<path d="M69 ' + y + 'h512"/><text x="60" y="' + (y + 4) + '" text-anchor="end">' + number(v) + '</text>';
  }
  for (const v of marks(xs[0], xs.at(-1)!, 7)) {
    const x = 69 + (512 * (v - xs[0])) / (xs.at(-1)! - xs[0]);
    grid += '<path d="M' + x + ' 161v5"/><text x="' + x + '" y="181" text-anchor="middle">' + number(v) + '</text>';
  }
  grid += '<path d="M69 161h512"/>';
  const line = ys
    .map((y: any, i: number) =>
      Number.isFinite(y)
        ? (Number.isFinite(ys[i - 1]) ? 'L' : 'M') +
          at(i)
            .map((v) => v.toFixed(2))
            .join(',')
        : ''
    )
    .join(' ');
  const hits = xs
    .map(
      (x: any, i: number) =>
        '<rect x="' +
        (at(i)[0] - 2.56) +
        '" y="12" width="5.15" height="149" fill="transparent"><title>' +
        esc(xname) +
        ' = ' +
        number(x) +
        ' · ' +
        esc(yname) +
        ' = ' +
        number(ys[i]) +
        '</title></rect>'
    )
    .join('');
  return (
    '<div class="nb-curve"><strong>' +
    esc(yname) +
    '</strong><svg viewBox="0 0 618 210" role="img" aria-label="' +
    esc(yname) +
    ' by ' +
    esc(xname) +
    '">' +
    grid +
    '<path class="nb-trace-line" d="' +
    line +
    '"/><text x="325" y="204" text-anchor="middle">' +
    esc(xname) +
    '</text>' +
    hits +
    '</svg></div>'
  );
}
export { plan, blank, form, controls, points, applied };
