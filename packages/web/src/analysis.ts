// Portable runs use the same draw blocks as notebook snapshots. Version 1
// files still use Arrow. Native Desktop state.json stays private.
import { openDraws, writeDraws } from './notebook/draw-tensors.ts';
export { openDraws, writeDraws, setDrawWasm } from './notebook/draw-tensors.ts';
import { version as engineVersion } from '../../engine/package.json';
import { tableFromIPC } from 'apache-arrow';

export { tableFromArrays, tableFromIPC, tableToIPC, vectorFromArray, Table, Field, Schema, Utf8, Bool, Int64, Float64 } from 'apache-arrow';

const encoder = new TextEncoder();
const decoder = new TextDecoder('utf-8', { fatal: true });

export async function digest(bytes: Uint8Array) {
  const hash = await crypto.subtle.digest('SHA-256', bytes as BufferSource);
  return Array.from(new Uint8Array(hash), b => b.toString(16).padStart(2, '0')).join('');
}

// The file records the software that produced each fit. These fields
// describe a result and never select a driver or execute an entry point.
export function localProvenance(method: string) {
  const agent = navigator.userAgent;
  const match = /(Electron)\/([\d.]+)/.exec(agent) ?? /(Chrome|Firefox)\/([\d.]+)/.exec(agent);
  const engine = {name:'@flatppl/engine', version:engineVersion};
  const safari = /Version\/([\d.]+).*Safari\//.exec(agent);
  const runtime = match ? {name:match[1], version:match[2]} : safari ? {name:'Safari', version:safari[1]} : undefined;
  const numerics = globalThis.window?.__FLATPPL_CONFIG__?.numerics;
  return {engine, inference:{...engine, algorithm:method}, runtime, numerics};
}

export async function encodeAnalysis({summary, files}: any) {
  const members: Record<string, Uint8Array> = {};
  const sha256: Record<string, string> = {};
  for (const [path, data] of Object.entries(files)) {
    if (data instanceof Uint8Array) members[path] = data;
    else {
      const model = summary.models.find((m:any) => path === 'M' + m.id + '/draws');
      await writeDraws(members, path, model.result, data as Record<string, Float64Array | Int32Array>);
    }
  }
  for (const [path, bytes] of Object.entries(members)) sha256[path] = await digest(bytes);
  const models = summary.models.map((m: any) => m.producer === 'flatppl-js' && m.result && !m.provenance
    ? {...m, provenance:localProvenance(m.method)} : m);
  const manifest = {format:'flatppl-analysis', version:models.some((m:any) => m.result) ? 2 : 1, models, view:summary.view, sha256};
  members['run.json'] = encoder.encode(JSON.stringify(manifest, (_, v) =>
    ArrayBuffer.isView(v) ? Array.from(v as any) : v, 2));
  return window.FlatPPLEngine.writeArchive(members, {compression:'deflate',
    store:Object.keys(members).filter(k => k.endsWith('.safetensors.zst'))});
}

function modelInfo({id, producer, method, label, settings, seed, commit, provenance, role}: any) {
  return {id, producer, method, label, settings, seed, commit, provenance, role};
}

export function readMeasure(data: Uint8Array | Awaited<ReturnType<typeof openDraws>>, model: any) {
  const {rows, metadata, layout, prior, logTotalmass} = model.result;
  const diagnostics = model.result.diagnostics ?? (metadata.stats ? {} : undefined);
  const source = data instanceof Uint8Array ? null : data;
  const columns = new Map<string, Float64Array | Int32Array>();
  if (data instanceof Uint8Array) {
    const table = tableFromIPC(data);
    if (!Number.isSafeInteger(rows) || rows < 1 || table.numRows !== rows) throw Error('Wrong draw count.');
    for (const [i, field] of table.schema.fields.entries()) {
      const vector = table.getChildAt(i)!;
      const values = vector.toArray();
      if (vector.nullCount || !(values instanceof Float64Array || values instanceof Int32Array) ||
          values.length !== rows || columns.has(field.name)) throw Error('Invalid Arrow field ' + field.name);
      columns.set(field.name, values);
    }
  }
  function take(name: string) {
    if (source) return source.extra(name);
    const values = columns.get(name);
    if (!values) throw Error('Missing draw column ' + name);
    columns.delete(name);
    return values;
  }
  function index(name: string) {
    const v = take(name);
    if (!(v instanceof Int32Array)) throw Error('Expected integer indices for ' + name);
    return v;
  }
  function real(name: string) {
    const v = take(name);
    if (!(v instanceof Float64Array)) throw Error('Expected numeric samples for ' + name);
    return v;
  }
  const logWeights = metadata.logWeight ? real(metadata.logWeight) : null;
  const weight = metadata.weight ? real(metadata.weight) : undefined;
  if (weight && !logWeights) throw Error('Missing log weights.');
  if (logWeights) {
    if (!logWeights.some(Number.isFinite) || logWeights.some(x => Number.isNaN(x) || x === Infinity))
      throw Error('Invalid log weights.');
    if (weight) {
      const weights = window.FlatPPLEngine.histogram.normaliseWeights(logWeights);
      if (weight.some((w,i) => !Number.isFinite(w) || w < 0 || Math.abs(w - weights[i]) > 1e-10))
        throw Error('Weights disagree with log weights.');
    }
  }
  const origin = {...modelInfo(model), draw:index(metadata.draw), weight,
    chain:metadata.chain ? index(metadata.chain) : undefined};
  if (metadata.stats) {
    const stats = Array.from({length:rows}, () => ({} as Record<string,number | boolean>));
    for (const [key, name] of Object.entries(metadata.stats)) {
      const col = take(String(name));
      const flag = col instanceof Int32Array;
      stats.forEach((s,i) => {s[key] = flag ? !!col[i] : col[i];});
    }
    const groups = new Map<number, typeof stats>();
    stats.forEach((s,i) => {
      const id = origin.chain?.[i] ?? 0;
      if (!groups.has(id)) groups.set(id, []);
      groups.get(id)!.push(s);
    });
    const ids = origin.chain && diagnostics.chainStats?.map((s:any) => s.chainId);
    diagnostics.samplingStats = ids?.length && ids.every(Number.isInteger)
      ? ids.map((id:number) => groups.get(id)) : [...groups.values()];
    if (diagnostics.samplingStats.length !== groups.size || new Set(diagnostics.samplingStats).size !== groups.size ||
        diagnostics.samplingStats.some((g:any) => !g))
      throw Error('Chain statistics and draws disagree.');
  }
  function visit(node: any): any {
    if (node.fields) {
      const fields = Object.fromEntries(Object.entries(node.fields).map(([k,v]) => [k,visit(v)]));
      return {shape:'record', fields, diagnostics};
    }
    if (node.elems) return {shape:'tuple', elems:node.elems.map(visit), diagnostics};
    const dims: number[] = node.dims;
    if (!Array.isArray(dims) || !dims.every(d => Number.isSafeInteger(d) && d >= 0)) throw Error('Invalid sample shape.');
    const leaf = {shape:dims.length ? 'array' : 'scalar', dims:dims.length ? dims : undefined, diagnostics};
    if (source) {
      const re = source.leaf(node.tensor, dims);
      const im = node.imaginary ? source.leaf(node.imaginary, dims) : undefined;
      // Structured cloning sees only ordinary samples, never a function.
      return Object.defineProperties(leaf, {
        samples: { enumerable:true, get:re.all },
        imag: { enumerable:!!im, get:im?.all },
        component: { value:re.component },
      });
    }
    const width = dims.reduce((a,b) => a*b, 1);
    function values(names: string[]) {
      if (!Array.isArray(names) || names.length !== width) throw Error('Sample shape and columns disagree.');
      const parts = names.map(real);
      if (width === 1) return parts[0];
      const data = new Float64Array(rows * width);
      parts.forEach((v,j) => { for (let i=0; i<rows; i++) data[i*width+j] = v[i]; });
      return data;
    }
    const samples = values(node.columns);
    const imag = node.imaginary ? values(node.imaginary) : undefined;
    return {...leaf, samples, imag};
  }
  const measure = visit(layout);
  if (columns.size) throw Error('Unmapped draw column.');
  source?.finish();
  return Object.assign(measure, { origin, logWeights, logTotalmass, priorRun:prior });
}

export async function decodeAnalysis(bytes: Uint8Array, filename: string) {
  const archive = await window.FlatPPLEngine.readArchive(bytes, {id:filename, entryPath:'run.json'});
  try {
    const {format, version, models, view, sha256} = JSON.parse(decoder.decode(await archive.read('run.json')));
    if (format !== 'flatppl-analysis' || (version !== 1 && version !== 2)) throw Error('Unsupported analysis format.');
    if (!Array.isArray(models) || !models.length || !['comparison', 'plot'].includes(view?.kind) ||
        (view.kind === 'plot' && models.length !== 1)) throw Error('Invalid analysis models.');
    const ids = new Set<number>();
    for (const model of models) {
      if (!Number.isSafeInteger(model.id) || model.id < 1 || ids.has(model.id)) throw Error('Invalid model identifier.');
      ids.add(model.id);
    }
    const members: Record<string, Uint8Array> = Object.create(null);
    const budget = { left: window.FlatPPLEngine.DEFAULT_LIMITS.maxTotalBytes };
    for (const [path, entry] of Object.entries(archive.entries) as [string, any][]) {
      if (entry.symlink) throw Error('Analysis files cannot be links.');
      if (entry.directory) continue;
      if (!/^M[1-9]\d*\/draws\//.test(path)) budget.left -= entry.size;
      if (path === 'run.json') continue;
      const data = await archive.read(path);
      const match = /^M([1-9]\d*)\/(model\/.+|draws\.arrow|draws\/[1-9]\d*\.safetensors\.zst)$/.exec(path);
      if (!match || !ids.has(Number(match[1])) || await digest(data) !== sha256[path])
        throw Error('Unexpected or changed analysis file ' + path);
      members[path] = data;
    }
    if (Object.keys(members).length !== Object.keys(sha256).length) throw Error('Missing analysis file.');
    const items = [];
    for (const m of models) {
      const {id, label, file, target, method, producer, settings, commit, role = 'auto'} = m;
      const slot = view.slots?.[id] ?? (id-1)%6;
      if (!['auto','prior','posterior'].includes(role)) throw Error('Invalid model role.');
      if (m.seed != null && !Number.isSafeInteger(m.seed) && !(typeof m.seed === 'string' && /^-?\d+$/.test(m.seed)))
        throw Error('Supply integer seeds, using decimal strings for large seeds.');
      if (typeof target !== 'string' || !target || typeof method !== 'string' || typeof file !== 'string' ||
          typeof producer !== 'string' || (commit != null && typeof commit !== 'string') ||
          (label != null && typeof label !== 'string')) throw Error('Invalid analysis entry.');
      const path = 'M'+id+'/draws';
      let measure;
      if (m.result) {
        const data = version === 1 ? members[path+'.arrow'] : await openDraws(members, path, m.result, budget);
        if (!data) throw Error('Missing draws for ' + target);
        measure = readMeasure(data, m);
        if (version === 1) delete members[path+'.arrow'];
      }
      const fitted = producer === 'flatppl-js' && settings?.backend ? settings : undefined;
      const setup = !measure ? modelInfo(m) : undefined;
      items.push({id, slot, label, file, name:target, revision:commit, method, measure, fitted, setup, role});
    }
    if (Object.keys(members).some(k => /^M\d+\/draws[./]/.test(k))) throw Error('Unexpected draws.');
    const {kind, plot, wanted = [], settings = {}, quickPlot = 'violin', quantiles = [0.05,0.5,0.95], pair, showDifferences} = view;
    if (!Array.isArray(quantiles) || !quantiles.length || !quantiles.every((p,i) =>
        Number.isFinite(p) && p >= 0 && p <= 1 && (!i || p > quantiles[i-1]))) throw Error('Invalid quantiles.');
    if (!Array.isArray(wanted) || !wanted.every(k => typeof k === 'string')) throw Error('Invalid quantity selection.');
    for (const cfg of Object.values(settings) as any[]) {
      const both = cfg.manual?.between;
      if (!['>', '<', 'between'].includes(cfg.op) ||
          [cfg.cut, cfg.high, cfg.manual?.single, cfg.bandSteps].some(x => x != null && !Number.isFinite(x)) ||
          (both != null && (!Array.isArray(both) || both.length !== 2 || !both.every(Number.isFinite))) ||
          (cfg.bins != null && !(Number.isSafeInteger(cfg.bins) && cfg.bins > 0)) ||
          (cfg.bandwidth != null && !(Number.isFinite(cfg.bandwidth) && cfg.bandwidth > 0)))
        throw Error('Invalid comparison settings.');
    }
    const snapshot = {kind, models:items, plot, wanted:new Set(wanted), mappings:view.mappings, settings:new Map(Object.entries(settings)),
      quickPlot, quantiles, pair, showDifferences, picker:!wanted.length};
    return {name:filename.replace(/\.flatpplrun(?: \(\d+\))?(?:\.zip)?$/i,''), members, snapshot};
  } finally { await archive.close(); }
}
