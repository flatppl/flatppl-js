// Dense draw storage for run archives, CLI caches and saved notebooks.
// A block is a standard SafeTensors file in one Zstd frame. The final
// (contiguous) axis holds the trace for one component across all draws.
import { frameContentSize, loadZstd, type Zstd } from '../../../share/src/zstd.ts';

type Values = Float64Array | Int32Array;
type Shape = number[];
type Block = { size: number; shapes: Record<string, Shape> };
type Files = Record<string, Uint8Array>;
const empty = new Uint8Array();
const encode = new TextEncoder();
const decode = new TextDecoder('utf-8', { fatal: true });
let wasm: Uint8Array | undefined;
let codec: Promise<Zstd> | undefined;

// The CLI carries the same libzstd as the site, including when offline.
export function setDrawWasm(bytes: Uint8Array) { wasm = bytes; }

// The ZIP writer sees compressed frames. Check their decoded sizes too,
// before the caller can replace a working cache entry with an unreadable one.
export function archiveOptions(files: Files, limits: { maxMemberBytes: number; maxTotalBytes: number }) {
  const store: string[] = [];
  let total = 0;
  for (const [name, data] of Object.entries(files)) {
    if (/^(M[1-9]\d*\/draws|runs\/[1-9]\d*)\/[1-9]\d*\.safetensors\.zst$/.test(name)) {
      store.push(name);
      total += frameContentSize(data, limits.maxMemberBytes);
    } else total += data.length;
  }
  if (total > limits.maxTotalBytes) throw Error('The saved draws and inputs exceed the uncompressed size limit.');
  return { compression: 'deflate' as const, store };
}

function compression() {
  return codec ??= (async () => {
    const bytes = wasm ?? await (await fetch(new URL('zstd.wasm', import.meta.url))).arrayBuffer();
    return loadZstd(bytes as BufferSource, 384 * 1024 ** 2);
  })();
}

function width(shape: Shape) {
  if (!Array.isArray(shape) || !shape.every(d => Number.isSafeInteger(d) && d >= 0))
    throw Error('Invalid tensor shape.');
  const n = shape.reduce((a, b) => a * b, 1);
  if (!Number.isSafeInteger(n)) throw Error('Invalid tensor size.');
  return n;
}

function capacity(rows: number, size = 0) {
  // Avoid thousands of tiny ZIP entries for very wide, short runs.
  return Math.max(1, Math.min(Math.max(64, Math.ceil(size / 2048)), Math.floor(16 * 1024 ** 2 / (8 * rows))));
}

// Split at the outermost axis that admits at least one complete inner
// slice. E.g. a [64,32] matrix gives 32 blocks of shape [2,32,draws].
function* tiles(dims: Shape, cap: number) {
  const size = width(dims);
  if (size <= cap) { yield dims; return; }
  let axis = 0, stride = size;
  while (stride / dims[axis] > cap) stride /= dims[axis++];
  stride /= dims[axis];
  const step = Math.floor(cap / stride);
  for (let i = 0; i < size / stride; ) {
    const take = Math.min(step, dims[axis] - i % dims[axis]);
    yield [...Array(axis).fill(1), take, ...dims.slice(axis + 1)];
    i += take;
  }
}

type Part = { name: string; data: Values; shape: Shape; start: number };
function encodeBlock(parts: Part[], rows: number) {
  // Put F64 before I32 to keep views aligned for odd row counts.
  parts.sort((a, b) => b.data.BYTES_PER_ELEMENT - a.data.BYTES_PER_ELEMENT);
  let length = 0;
  const header = Object.create(null);
  for (const { name, data, shape } of parts) {
    const end = length + width(shape) * rows * data.BYTES_PER_ELEMENT;
    header[name] = { dtype: data instanceof Int32Array ? 'I32' : 'F64',
      shape: [...shape, rows], data_offsets: [length, end] };
    length = end;
  }
  const json = encode.encode(JSON.stringify(header));
  const pad = Math.ceil(json.length / 8) * 8;
  const out = new Uint8Array(8 + pad + length);
  new DataView(out.buffer).setBigUint64(0, BigInt(pad), true);
  out.set(json, 8);
  out.fill(32, 8 + json.length, 8 + pad);
  for (const { name, data, start, shape } of parts) {
    const offset = 8 + pad + header[name].data_offsets[0];
    const stride = data.length / rows;
    if (stride === 1) out.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), offset);
    else {
      const trace = new Float64Array(out.buffer, offset, width(shape) * rows);
      for (let j = 0, count = width(shape); j < count; j++)
        for (let i = 0; i < rows; i++) trace[j * rows + i] = data[i * stride + start + j];
    }
  }
  return out;
}

export async function writeDraws(files: Files, path: string, result: any, values: Record<string, Values>) {
  const zstd = await compression();
  const { rows, layout } = result;
  const dims = new Map<string, Shape>();
  function visit(node: any) {
    if (node.fields) Object.values(node.fields).forEach(visit);
    else if (node.elems) node.elems.forEach(visit);
    else {
      dims.set(node.tensor, node.dims);
      if (node.imaginary) dims.set(node.imaginary, node.dims);
    }
  }
  visit(layout);
  const blocks: Block[] = [];
  let batch: Part[] = [], count = 0;
  function flush() {
    if (!batch.length) return;
    const raw = encodeBlock(batch, rows);
    const frame = zstd.compress(raw, empty, 3);
    if (!frame) throw Error('Could not compress the draw block.');
    blocks.push({ size: raw.length, shapes: Object.fromEntries(batch.map(p => [p.name, p.shape])) });
    files[path + '/' + blocks.length + '.safetensors.zst'] = frame;
    batch = [];
    count = 0;
  }
  // Also bound the block size for long chains. Keep IDs and weights
  // together outside wide variables so one trace never needs its peers.
  const cap = capacity(rows);
  const wide = [...dims.values()].reduce((s, d) => s + width(d), 0) > cap;
  const names = Object.keys(values);
  const extra = names.filter(k => !dims.has(k));
  for (const name of [...dims.keys(), ...extra]) {
    const data = values[name];
    const shape = dims.get(name) ?? [];
    if (wide && name === extra[0]) flush();
    let start = 0;
    for (const tile of tiles(shape, capacity(rows, width(shape)))) {
      if (start || count + width(tile) > cap) flush();
      batch.push({ name, data, shape: tile, start });
      count += width(tile);
      start += width(tile);
    }
  }
  flush();
  result.blocks = blocks;
}

function decodeBlock(raw: Uint8Array, block: Block, rows: number) {
  const n = Number(new DataView(raw.buffer, raw.byteOffset, raw.length).getBigUint64(0, true));
  if (n > raw.length - 8) throw Error('Invalid SafeTensors header size.');
  const header = JSON.parse(decode.decode(raw.subarray(8, 8 + n)));
  const out = new Map<string, Values>();
  let end = 0;
  const names = Object.keys(header).filter(k => k !== '__metadata__');
  names.sort((a,b) => header[a].data_offsets[0] - header[b].data_offsets[0] ||
    header[a].data_offsets[1] - header[b].data_offsets[1]);
  for (const name of names) {
    const { shape, dtype, data_offsets: [lo, hi] } = header[name];
    const Type = dtype === 'F64' ? Float64Array : dtype === 'I32' ? Int32Array : null;
    if (!Type || !Object.hasOwn(block.shapes, name) ||
        JSON.stringify(shape) !== JSON.stringify([...block.shapes[name], rows]) ||
        lo !== end || hi !== lo + width(shape) * Type.BYTES_PER_ELEMENT || hi > raw.length - n - 8)
      throw Error('Invalid draw tensor ' + name);
    const at = raw.byteOffset + 8 + n + lo;
    // A different producer can put an odd number of I32 values before F64.
    out.set(name, at % Type.BYTES_PER_ELEMENT
      ? new Type(raw.slice(8 + n + lo, 8 + n + hi).buffer)
      : new Type(raw.buffer as ArrayBuffer, at, width(shape)));
    end = hi;
  }
  if (end !== raw.length - 8 - n || out.size !== Object.keys(block.shapes).length)
    throw Error('Incomplete draw block.');
  return out;
}

// The ZIP reader has checked the compressed bytes. Keep them compressed
// until a consumer asks for a trace, a diagnostic or the full sample array.
export async function openDraws(files: Files, path: string, result: any, budget: { left: number }) {
  const zstd = await compression();
  const { rows } = result;
  type Piece = { shape: Shape; count: number; read: () => Values };
  const tensors = new Map<string, Piece[]>();
  if (!Number.isSafeInteger(rows) || rows < 1 || !Array.isArray(result.blocks) || !result.blocks.length)
    throw Error('Invalid draw count or blocks.');
  for (const [i, block] of (result.blocks as Block[]).entries()) {
    const file = path + '/' + (i + 1) + '.safetensors.zst';
    const frame = files[file];
    if (!frame || !Number.isSafeInteger(block.size) || block.size < 8 ||
        frameContentSize(frame, Math.min(budget.left, 128 * 1024 ** 2)) !== block.size)
      throw Error('Missing or invalid draw block ' + file);
    budget.left -= block.size;
    delete files[file];
    let decoded: Map<string, Values> | undefined;
    let min = 0;
    for (const [key, shape] of Object.entries(block.shapes)) {
      const count = width(shape);
      min += count * rows * 4;
      if (min > block.size) throw Error('Invalid draw block shape.');
      if (!tensors.has(key)) tensors.set(key, []);
      tensors.get(key)!.push({ shape, count, read() {
        decoded ??= decodeBlock(zstd.decompress(frame, empty, block.size), block, rows);
        return decoded.get(key)!;
      } });
    }
  }
  function take(name: string, dims: Shape = []) {
    const parts = tensors.get(name);
    tensors.delete(name);
    if (!parts) throw Error('Missing draw tensor ' + name);
    const expected = tiles(dims, capacity(rows, width(dims)));
    for (const piece of parts)
      if (JSON.stringify(piece.shape) !== JSON.stringify(expected.next().value))
        throw Error('Wrong draw shape for ' + name);
    if (!expected.next().done) throw Error('Incomplete draw tensor ' + name);
    return parts;
  }
  return {
    extra(name: string) { return take(name)[0].read(); },
    leaf(name: string, dims: Shape) {
      const pieces = take(name, dims);
      const size = width(dims);
      function component(j: number) {
        for (const p of pieces) {
          if (j < p.count) {
            const data = p.read();
            if (!(data instanceof Float64Array)) throw Error('Expected real draws for ' + name);
            return data.subarray(j * rows, (j + 1) * rows);
          }
          j -= p.count;
        }
        throw Error('Invalid draw component.');
      }
      let samples: Float64Array | undefined;
      function all() {
        if (samples) return samples;
        if (size === 1) return component(0);
        const data = new Float64Array(rows * size);
        for (let j = 0; j < size; j++) {
          const col = component(j);
          for (let i = 0; i < rows; i++) data[i * size + j] = col[i];
        }
        return samples = data;
      }
      return { component, all };
    },
    finish() { if (tensors.size) throw Error('Unmapped draw tensor.'); }
  };
}
