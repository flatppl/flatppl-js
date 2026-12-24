// Load Arrow only on file actions. Native Desktop state.json stays private.
import { version as engineVersion } from '../../engine/package.json';
import { tableFromArrays, tableFromIPC, tableToIPC } from 'apache-arrow';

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
    const bytes = data instanceof Uint8Array ? data : tableToIPC(tableFromArrays(data as any), 'stream');
    members[path] = bytes;
    sha256[path] = await digest(bytes);
  }
  const models = summary.models.map((m: any) => m.producer === 'flatppl-js' && m.result && !m.provenance
    ? {...m, provenance:localProvenance(m.method)} : m);
  const manifest = {format:'flatppl-analysis', version:1, models, view:summary.view, sha256};
  members['run.json'] = encoder.encode(JSON.stringify(manifest, (_, v) =>
    ArrayBuffer.isView(v) ? Array.from(v as any) : v, 2));
  return window.FlatPPLEngine.writeArchive(members, {compression:'deflate'});
}

function modelInfo({id, producer, method, label, settings, seed, commit, provenance, role}: any) {
  return {id, producer, method, label, settings, seed, commit, provenance, role};
}

export function readMeasure(bytes: Uint8Array, model: any) {
  const {rows, metadata, layout, prior, logTotalmass} = model.result;
  const diagnostics = model.result.diagnostics ?? (metadata.stats ? {} : undefined);
  const table = tableFromIPC(bytes);
  if (!Number.isSafeInteger(rows) || rows < 1 || table.numRows !== rows) throw Error('Wrong draw count.');
  const columns = new Map<string, Float64Array | Int32Array>();
  for (const [i, field] of table.schema.fields.entries()) {
    const vector = table.getChildAt(i)!;
    const values = vector.toArray();
    if (vector.nullCount || !(values instanceof Float64Array || values instanceof Int32Array) ||
        values.length !== rows || columns.has(field.name)) throw Error('Invalid Arrow field ' + field.name);
    columns.set(field.name, values);
  }
  function take(name: string) {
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
    return {shape:dims.length ? 'array' : 'scalar', dims:dims.length ? dims : undefined, samples, imag, diagnostics};
  }
  const measure = visit(layout);
  if (columns.size) throw Error('Unmapped draw column.');
  return {...measure, origin, logWeights, logTotalmass, priorRun:prior};
}

export async function decodeAnalysis(bytes: Uint8Array, filename: string) {
  const archive = await window.FlatPPLEngine.readArchive(bytes, {id:filename, entryPath:'run.json'});
  try {
    const {format, version, models, view, sha256} = JSON.parse(decoder.decode(await archive.read('run.json')));
    if (format !== 'flatppl-analysis' || version !== 1) throw Error('Unsupported analysis format.');
    if (!Array.isArray(models) || !models.length || !['comparison', 'plot'].includes(view?.kind) ||
        (view.kind === 'plot' && models.length !== 1)) throw Error('Invalid analysis models.');
    const ids = new Set<number>();
    for (const model of models) {
      if (!Number.isSafeInteger(model.id) || model.id < 1 || ids.has(model.id)) throw Error('Invalid model identifier.');
      ids.add(model.id);
    }
    const members: Record<string, Uint8Array> = Object.create(null);
    for (const [path, entry] of Object.entries(archive.entries) as [string, any][]) {
      if (entry.symlink) throw Error('Analysis files cannot be links.');
      if (entry.directory || path === 'run.json') continue;
      const data = await archive.read(path);
      const match = /^M([1-9]\d*)\/(model\/.+|draws\.arrow)$/.exec(path);
      if (!match || !ids.has(Number(match[1])) || await digest(data) !== sha256[path])
        throw Error('Unexpected or changed analysis file ' + path);
      members[path] = data;
    }
    if (Object.keys(members).length !== Object.keys(sha256).length) throw Error('Missing analysis file.');
    const items = models.map((m: any) => {
      const {id, label, file, target, method, producer, settings, commit, role = 'auto'} = m;
      const slot = view.slots?.[id] ?? (id-1)%6;
      if (!['auto','prior','posterior'].includes(role)) throw Error('Invalid model role.');
      if (m.seed != null && !Number.isSafeInteger(m.seed) && !(typeof m.seed === 'string' && /^-?\d+$/.test(m.seed)))
        throw Error('Supply integer seeds, using decimal strings for large seeds.');
      if (typeof target !== 'string' || !target || typeof method !== 'string' || typeof file !== 'string' ||
          typeof producer !== 'string' || (commit != null && typeof commit !== 'string') ||
          (label != null && typeof label !== 'string')) throw Error('Invalid analysis entry.');
      const table = members['M'+id+'/draws.arrow'];
      if (!!m.result !== !!table) throw Error('Missing or unexpected Arrow table for ' + target);
      const measure = table ? readMeasure(table, m) : undefined;
      const fitted = producer === 'flatppl-js' && settings?.backend ? settings : undefined;
      const setup = !measure ? modelInfo(m) : undefined;
      return {id, slot, label, file, name:target, revision:commit, method, measure, fitted, setup, role};
    });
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
