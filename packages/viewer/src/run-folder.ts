// Collect the model, settings, samples and diagnostics. Portable runs keep
// each variable whole. Desktop state still references individual Arrow columns.
const encoder = new TextEncoder();
const decoder = new TextDecoder('utf-8', {fatal:true});
const arrays = {Float64Array, Float32Array, Uint32Array, Uint16Array, Uint8Array,
  Int32Array, Int16Array, Int8Array, BigUint64Array, BigInt64Array, Uint8ClampedArray};
const own = (o: object, key: string) => Object.prototype.hasOwnProperty.call(o, key);

function modelFiles(item: any, file: string) {
  const bundle = item.opts.bundle || {};
  const sources = {...bundle.sources, [item.path]:item.source};
  const files = bundle.files || {};
  const paths: Record<string,string> = {[item.path]:file};
  // Keep the original layout where possible. The existing bundle writer
  // makes parent, archive and remote references relative to this copy.
  const parent = item.path.slice(0, item.path.lastIndexOf('/') + 1);
  if (parent) for (const id of [...Object.keys(sources), ...Object.keys(files)]) {
    if (id.startsWith(parent)) paths[id] = id.slice(parent.length);
  }
  return FlatPPLEngine.bundleFiles({sources, files, resolutions:bundle.resolutions || {}}, paths);
}

type Columns = Record<string, Float64Array | Int32Array>;
type Members = Record<string, Uint8Array | Columns>;
type Reference = { $flatppl:'arrow'; file:string; names:string[] };

// Keep the row order within each chain. Components of an array occupy
// adjacent columns, with the original shape retained in state.json.
export function drawColumns(measure:any, target:string, file:string, portable: boolean) {
  const columns:Columns = Object.create(null);
  const refs = new WeakMap<object,Reference>();
  // An imported tensor may have zero components in every draw.
  let rows = portable ? measure.origin?.draw?.length ?? 0 : 0;
  function add(name:string, data:Float64Array | Int32Array, width = 1) {
    if (!rows && width) rows = data.length / width;
    if (rows * width !== data.length || !Number.isSafeInteger(rows)) throw new Error('Sample and weight lengths differ.');
    while (own(columns, name) || name === '__metadata__') name = '_' + name;
    columns[name] = data;
    return name;
  }
  function leaf(data:Float64Array, label:string, dims:number[]) {
    const width = dims.reduce((a,b)=>a*b,1);
    if (!width || !data.length) return [];
    if (data.length % width) throw new Error('Invalid sample shape for ' + label + '.');
    const names = [];
    for (let j = 0; j < width; j++) {
      const col = width === 1 ? data : Float64Array.from({length:data.length/width}, (_, i) => data[i*width+j]);
      names.push(add(dims.length ? label+'['+(j+1)+']' : label, col));
    }
    refs.set(data, {$flatppl:'arrow',file,names});
    return names;
  }
  function visit(m:any, prefix:string): any {
    if (m.fields) return {fields:Object.fromEntries(Object.entries(m.fields).map(
      ([k,v]) => [k,visit(v, prefix ? prefix+'.'+k : k)]))};
    if (m.elems) return {elems:m.elems.map((v:any,i:number)=>visit(v,prefix+'['+(i+1)+']'))};
    if (!(m.samples instanceof Float64Array)) throw Error('Expected numeric draws for ' + (prefix || target));
    const key = prefix || target, dims = m.dims || [];
    if (portable) {
      const width = dims.reduce((a:number, b:number) => a*b, 1);
      return {dims, tensor:add(m.imag ? key+'.re' : key, m.samples, width),
        imaginary:m.imag ? add(key+'.im', m.imag, width) : undefined};
    }
    return {dims, columns:leaf(m.samples, m.imag ? key+'.re' : key, dims),
      imaginary:m.imag ? leaf(m.imag,key+'.im',dims) : undefined};
  }
  const layout = visit(measure,'');
  if (!rows) throw new Error('This run has no numeric draws.');
  const metadata:Record<string,any> = {};
  if (measure.logWeights?.length) {
    const lw = measure.logWeights;
    metadata.logWeight = add('__log_weight', lw instanceof Float64Array ? lw : Float64Array.from(lw));
    // Recomputing exp on another runtime can change the last bit.
    const weights = measure.origin?.weight ?? FlatPPLEngine.histogram.normaliseWeights(lw);
    metadata.weight = add('__weight', weights);
    refs.set(weights, {$flatppl:'arrow',file,names:[metadata.weight]});
    refs.set(lw, {$flatppl:'arrow',file,names:[metadata.logWeight]});
  }
  const d = measure.diagnostics;
  const chains = d?.chainCount || d?.chainStats?.length;
  const length = chains && rows % chains === 0 ? rows / chains : rows;
  if (measure.origin?.chain) metadata.chain = add('__chain', measure.origin.chain);
  else if (!measure.origin && chains && rows % chains === 0) {
    metadata.chain = add('__chain', Int32Array.from({length:rows},(_,i) => {
      const index = Math.floor(i/length);
      return d?.chainStats?.[index]?.chainId ?? index+1;
    }));
  }
  metadata.draw = add('__draw', measure.origin?.draw ?? Int32Array.from({length:rows},(_,i)=>i%length+1));
  let diagnostics = d;
  if (portable && d?.samplingStats) {
    const {samplingStats, ...summary} = d;
    diagnostics = summary;
    // The viewer groups diagnostics by chain. Archive them in draw order.
    const ids = metadata.chain ? columns[metadata.chain] : undefined;
    const byId = new Map<number, number>();
    if (ids && d.chainStats?.every((s:any) => Number.isInteger(s.chainId))) {
      d.chainStats.forEach((s:any, i:number) => byId.set(s.chainId, i));
    }
    const offset = samplingStats.map(() => 0);
    const entries = Array.from({length:rows}, (_,i) => {
      const id = ids?.[i] ?? 0;
      if (!byId.has(id)) byId.set(id, byId.size);
      const group = byId.get(id)!;
      return samplingStats[group]?.[offset[group]++];
    });
    if (entries.some(v => !v) || samplingStats.some((v:any[],i:number) => v.length !== offset[i]))
      throw Error('Per-draw diagnostics and chains disagree.');
    metadata.stats = Object.fromEntries(Object.keys(entries[0]).map(key => {
      const values = typeof entries[0][key] === 'boolean'
        ? Int32Array.from(entries, s => Number(s[key])) : Float64Array.from(entries, s => s[key]);
      return [key, add('__stat.' + key, values)];
    }));
  }
  return {columns,refs,rows,metadata,layout,diagnostics};
}

export type RunMode = 'desktop' | 'setup' | 'results';

export function packRun(snapshot: any, mode: RunMode = 'desktop') {
  const files: Members = {};
  const references: WeakMap<object, Reference>[] = [];
  const summary: any = {kind:snapshot.kind, models:[]};
  const models = snapshot.models.map((item: any, i: number) => {
    const {opts, path, source, declarations, targets, measure, ...state} = item;
    const id = item.id ?? i+1;
    const prefix = 'M' + (mode === 'desktop' ? i+1 : id) + '/';
    const file = path.split('/').pop() || 'main.flatppl';
    const members = modelFiles(item, file);
    for (const key of Object.keys(members)) files[prefix + 'model/' + key] = members[key];
    const table = prefix + (mode === 'desktop' ? 'draws.arrow' : 'draws');
    const role = item.role ?? (measure?.priorRun ? 'prior' : 'posterior');
    const localSetup = (mode === 'setup' || !measure) && item.menu.inferenceOpts.backend && role === 'posterior';
    const saved = measure ? measure.origin : item.setup;
    const origin = localSetup ? undefined : saved;
    const settings = localSetup ? {...item.menu.inferenceOpts, sampleCount:item.menu.SAMPLE_COUNT}
      : mode === 'setup' && measure?.priorRun ? {...origin?.settings, ...measure.priorRun}
      : origin?.settings ?? measure?.priorRun ?? item.fitted ?? item.menu.inferenceOpts;
    const stored = mode === 'setup' || !measure ? null : drawColumns(measure,item.name,table,mode !== 'desktop');
    if (stored) {
      references.push(stored.refs);
      files[table] = stored.columns;
    }
    const {rows, metadata, layout, diagnostics} = stored || {};
    if (mode !== 'desktop') {
      summary.models.push({
        id, role, label:item.label ?? saved?.label, provenance:origin?.provenance,
        file, target:item.name, commit:item.revision ?? saved?.commit,
        method:localSetup ? settings.backend : origin?.method ?? (measure ? item.method : '') ?? '',
        producer:origin?.producer ?? 'flatppl-js', settings, seed:origin ? origin.seed : settings.seed ?? item.menu.rootSeed,
        result:stored ? {rows,metadata,layout,diagnostics,prior:measure.priorRun,
          logTotalmass:measure.logTotalmass} : undefined,
      });
      return;
    }
    summary.models.push({file, table, metadata, project:item.project, commit:item.revision, target:item.name,
      rows, draws:measure?.origin ? rows : measure?.diagnostics?.nSamples ?? rows,
      method:item.method, settings, quantities:item.quantities,
      inputs:Object.keys(members).filter(key => key !== file), entry:prefix + 'model/' + file});
    return {...state, file, measure};
  });
  if (mode !== 'desktop') {
    // The portable manifest is ordinary JSON. It never contains an editor
    // session, a worker cache or the native Desktop object serialisation.
    const {kind,plot,wanted,mappings,settings,quantiles,quickPlot,pair,showDifferences} = snapshot;
    const slots = Object.fromEntries(snapshot.models.map((r:any) => [r.id,r.slot]));
    const controls = kind === 'comparison' && Object.fromEntries([...settings].map(([key,cfg]) => {
      if (mode !== 'setup') return [key,cfg];
      // Auto cutoffs come from the fit. Keep only the user's choices.
      const {cut, high, ...choices} = cfg;
      return [key,choices];
    }));
    summary.view = kind === 'plot' ? {kind, plot}
      : {kind, slots, wanted:[...wanted], mappings, settings:controls, quantiles, quickPlot, pair, showDifferences};
    return {summary,files};
  }
  // JSON alone loses typed arrays, non-finite numbers and Maps. Keep the
  // bytes outside the JSON so large arrays do not become millions of keys.
  let index = 0;
  let model = 1;
  files['state.json'] = encoder.encode(JSON.stringify({...snapshot, models}, function(key, value) {
    if (this === models) model = Number(key) + 1;
    if (value && typeof value === 'object') {
      const reference = references[model-1].get(value);
      if (reference) return reference;
      // The record cache duplicates every scalar in row-major form.
      if (key === 'value' && this.fields && Array.isArray(value)) return undefined;
      if (key === 'diagnostics' && this !== models[model-1].measure &&
          value === models[model-1].measure.diagnostics) return {$flatppl:'diagnostics'};
    }
    if (ArrayBuffer.isView(value)) {
      const file = 'M' + model + '/values-' + (++index) + '.bin';
      files[file] = new Uint8Array(value.buffer, value.byteOffset, value.byteLength);
      return {$flatppl:value.constructor.name, file};
    }
    if (value instanceof Map) return {$flatppl:'map', entries:[...value]};
    if (value instanceof Set) return {$flatppl:'set', entries:[...value]};
    if (typeof value === 'number' && (!Number.isFinite(value) || Object.is(value, -0))) {
      return {$flatppl:'number', value:Object.is(value, -0) ? '-0' : String(value)};
    }
    if (typeof value === 'bigint') return {$flatppl:'bigint', value:String(value)};
    return value;
  }));
  return {summary, files};
}

export async function unpackRun(run: {name:string; members:Members; snapshot?:any}) {
  const {members} = run;
  function bytes(name:string) {
    const data = members[name];
    if (!(data instanceof Uint8Array)) throw new Error('Missing run file ' + name);
    return data;
  }
  const decoded = new Map<string,Float64Array>();
  const diagnostics = Symbol('diagnostics');
  const snapshot = run.snapshot ?? JSON.parse(decoder.decode(bytes('state.json')), (_, v) => {
    if (!v || typeof v.$flatppl !== 'string') return v;
    switch (v.$flatppl) {
      case 'diagnostics': return diagnostics;
      case 'arrow': {
        const table = members[v.file];
        if (!own(members,v.file) || table instanceof Uint8Array || !Array.isArray(v.names) || !v.names.length ||
            !v.names.every((n:string) => own(table,n) && table[n] instanceof Float64Array)) {
          throw new Error('Missing draw column.');
        }
        const id = JSON.stringify([v.file,v.names]);
        if (!decoded.has(id)) {
          const columns:Float64Array[] = v.names.map((n:string) => table[n]);
          const stride = columns.length;
          const values = stride === 1 ? columns[0] : new Float64Array(columns[0].length*stride);
          if (stride > 1) columns.forEach((c,j) => {
            for (let i=0; i<c.length; i++) values[i*stride+j] = c[i];
          });
          decoded.set(id,values);
        }
        return decoded.get(id);
      }
      case 'set': return new Set(v.entries);
      case 'map': return new Map(v.entries);
      case 'number': return Number(v.value);
      case 'bigint': return BigInt(v.value);
    }
    if (!own(arrays, v.$flatppl) || !own(members, v.file)) throw new Error('Unsupported draw array.');
    const ArrayType = arrays[v.$flatppl as keyof typeof arrays];
    return new ArrayType(Uint8Array.from(bytes(v.file)).buffer);
  });
  if (!['plot','comparison'].includes(snapshot.kind) || !Array.isArray(snapshot.models) || !snapshot.models.length) {
    throw new Error('Invalid run state.');
  }
  const id = 'run/' + crypto.randomUUID();
  for (const [i, item] of snapshot.models.entries()) {
    const restoreDiagnostics = (m:any) => {
      if (m.diagnostics === diagnostics) m.diagnostics = item.measure.diagnostics;
      if (m.fields) Object.values(m.fields).forEach(restoreDiagnostics);
      if (m.elems) m.elems.forEach(restoreDiagnostics);
    };
    if (item.measure) restoreDiagnostics(item.measure);
    const root = 'M' + (run.snapshot ? item.id : i+1) + '/model/';
    const entry = root + item.file;
    if (!own(members, entry) || !/^[^/\\]+\.flatppl$/i.test(item.file)) throw new Error('Missing model source.');
    const path = id + '/' + entry;
    const graph = await FlatPPLEngine.resolveBundleBytes(path, bytes(entry), (key: string) => {
      if (!key.startsWith(id + '/' + root)) throw new Error('Run input outside the saved model.');
      const name = key.slice(id.length + 1);
      return bytes(name);
    }, {strict:true});
    const {sources, files, resolutions} = graph;
    // Preserve the model's other supplied files, including its recipe,
    // Inspect labels and licences. Never collect unrelated local files.
    if (run.snapshot) {
      for (const key of Object.keys(members)) {
        if (key.startsWith(root)) files[id + '/' + key] = bytes(key);
      }
    }
    item.source = graph.primarySource;
    item.path = path;
    item.opts = {path, variant:'flatppl', bundle:{sources, files, resolutions}};
    item.runName = run.name;
  }
  return {...snapshot, id};
}
