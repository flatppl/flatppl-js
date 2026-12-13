// Portable runs. Draws live once in Arrow IPC. Keep the model, settings
// and supporting arrays alongside the interoperable table.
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
function drawColumns(measure:any, target:string, file:string) {
  const columns:Columns = Object.create(null);
  const refs = new WeakMap<object,Reference>();
  let rows = 0;
  function add(name:string, data:Float64Array | Int32Array) {
    if (!rows) rows = data.length;
    if (rows !== data.length) throw new Error('Sample and weight lengths differ.');
    while (own(columns, name)) name = '_' + name;
    columns[name] = data;
    return name;
  }
  function leaf(data:Float64Array, label:string, dims:number[]) {
    const width = dims.reduce((a,b)=>a*b,1);
    if (!width || !data.length) return;
    if (data.length % width) throw new Error('Invalid sample shape for ' + label + '.');
    const names = [];
    for (let j = 0; j < width; j++) {
      const col = width === 1 ? data : Float64Array.from({length:data.length/width}, (_, i) => data[i*width+j]);
      names.push(add(dims.length ? label+'['+(j+1)+']' : label, col));
    }
    refs.set(data, {$flatppl:'arrow',file,names});
  }
  function visit(m:any, prefix:string) {
    if (m.fields) {
      for (const [k,v] of Object.entries(m.fields)) visit(v, prefix ? prefix+'.'+k : k);
    } else if (m.elems) {
      m.elems.forEach((v:any,i:number)=>visit(v,prefix+'['+(i+1)+']'));
    } else if (m.samples instanceof Float64Array) {
      const key = prefix || target;
      leaf(m.samples, m.imag ? key+'.re' : key, m.dims || []);
      if (m.imag) leaf(m.imag, key+'.im', m.dims || []);
    }
  }
  visit(measure,'');
  if (!rows) throw new Error('This run has no numeric draws.');
  const metadata:Record<string,string> = {};
  if (measure.logWeights?.length) {
    const lw = measure.logWeights;
    metadata.logWeight = add('__log_weight', lw instanceof Float64Array ? lw : Float64Array.from(lw));
    metadata.weight = add('__weight', FlatPPLEngine.histogram.normaliseWeights(lw));
    refs.set(lw, {$flatppl:'arrow',file,names:[metadata.logWeight]});
  }
  const d = measure.diagnostics;
  const chains = d?.chainCount || d?.chainStats?.length;
  const length = chains && rows % chains === 0 ? rows / chains : rows;
  if (chains && rows % chains === 0) {
    metadata.chain = add('__chain', Int32Array.from({length:rows},(_,i)=>Math.floor(i/length)+1));
  }
  metadata.draw = add('__draw', Int32Array.from({length:rows},(_,i)=>i%length+1));
  return {columns,refs,rows,metadata};
}

export function packRun(snapshot: any) {
  const files: Members = {};
  const references: WeakMap<object, Reference>[] = [];
  const summary: any = {kind:snapshot.kind, models:[]};
  const models = snapshot.models.map((item: any, i: number) => {
    const {opts, path, source, declarations, targets, measure, ...state} = item;
    const prefix = 'M' + (i + 1) + '/';
    const file = path.split('/').pop() || 'main.flatppl';
    const members = modelFiles(item, file);
    for (const key of Object.keys(members)) files[prefix + 'model/' + key] = members[key];
    const table = prefix + 'draws.arrow';
    const {columns,refs,rows,metadata} = drawColumns(measure,item.name,table);
    references.push(refs);
    files[table] = columns;
    const settings = measure?.priorRun || item.fitted || item.menu.inferenceOpts;
    summary.models.push({file, table, metadata, project:item.project, commit:item.revision, target:item.name,
      rows, draws:measure?.diagnostics?.nSamples ?? rows,
      method:item.method, settings, quantities:item.quantities,
      inputs:Object.keys(members).filter(key => key !== file), entry:prefix + 'model/' + file});
    return {...state, file, measure};
  });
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

export async function unpackRun(run: {name:string; members:Members}) {
  const {members} = run;
  function bytes(name:string) {
    const data = members[name];
    if (!(data instanceof Uint8Array)) throw new Error('Missing run file ' + name);
    return data;
  }
  const decoded = new Map<string,Float64Array>();
  const diagnostics = Symbol('diagnostics');
  const snapshot = JSON.parse(decoder.decode(bytes('state.json')), (_, v) => {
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
    restoreDiagnostics(item.measure);
    const root = 'M' + (i + 1) + '/model/';
    const entry = root + item.file;
    if (!own(members, entry) || !/^[^/\\]+\.flatppl$/i.test(item.file)) throw new Error('Missing model source.');
    const path = id + '/' + entry;
    const graph = await FlatPPLEngine.resolveBundleBytes(path, bytes(entry), (key: string) => {
      if (!key.startsWith(id + '/' + root)) throw new Error('Run input outside the saved model.');
      const name = key.slice(id.length + 1);
      return bytes(name);
    }, {strict:true});
    const {sources, files, resolutions} = graph;
    item.source = graph.primarySource;
    item.path = path;
    item.opts = {path, variant:'flatppl', bundle:{sources, files, resolutions}};
    item.runName = run.name;
  }
  return {...snapshot, id};
}
