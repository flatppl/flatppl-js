import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { archiveOptions, setDrawWasm, openDraws, writeDraws } from '../src/notebook/draw-tensors.ts';

setDrawWasm(await readFile(new URL('../../../node_modules/@bokuweb/zstd-wasm/dist/web/zstd.wasm', import.meta.url)));

test('portable runs and notebooks count decoded blocks before replacing a cache entry', () => {
  for (const dir of ['runs/1', 'M1/draws']) {
    const key = dir + '/1.safetensors.zst';
    const files = { [key]: zstdCompressSync(new Uint8Array(1000)), 'main.flatppl': new Uint8Array(20) };
    const limits = { maxMemberBytes: 1000, maxTotalBytes: 1020 };
    assert.deepEqual(archiveOptions(files, limits).store, [key]);
    assert.throws(() => archiveOptions(files, { ...limits, maxTotalBytes: 1019 }), /size limit/);
  }
});

test('a tensor trace reads only its block and retains the original row order', async () => {
  const members: Record<string, Uint8Array> = {};
  const result = { rows: 3, layout: { tensor: 'Q', dims: [2, 133] } };
  const Q = Float64Array.from({ length: 3 * 266 }, (_, i) => i - 21);
  await writeDraws(members, 'draws', result, { Q, __draw: Int32Array.of(1,2,3) });
  const first = zstdDecompressSync(members['draws/1.safetensors.zst']);
  const header = JSON.parse(first.toString('utf8', 8, 8 + Number(first.readBigUInt64LE(0))));
  assert.deepEqual(header.Q.shape, [1,64,3]);
  const open = () => openDraws({ ...members }, 'draws', result, { left: 100000 });
  const source = await open();
  assert.deepEqual(source.extra('__draw'), Int32Array.of(1,2,3));
  assert.deepEqual(source.leaf('Q',[2,133]).all(), Q);
  source.finish();
  assert.throws(() => source.leaf('Q',[2,133]), /Missing draw tensor/);
  const mismatched = await open();
  assert.throws(() => mismatched.leaf('Q',[133,2]), /Wrong draw shape/);
  await assert.rejects(openDraws({ ...members }, 'draws', result, { left: 32 }), /size limit/);

  // A damaged first header cannot affect a trace in block five. Reading
  // the damaged component still fails instead of using fabricated values.
  first[8] = 0;
  members['draws/1.safetensors.zst'] = zstdCompressSync(first);
  const partial = (await open()).leaf('Q',[2,133]);
  assert.deepEqual(partial.component(199), Float64Array.of(178,444,710));
  assert.throws(() => partial.component(0));
});

test('read a Float64 tensor after three Int32 draw IDs', async () => {
  const header = JSON.stringify({
    __draw: {dtype:'I32',shape:[3],data_offsets:[0,12]},
    x: {dtype:'F64',shape:[3],data_offsets:[12,36]},
  });
  const length = Math.ceil(header.length/8)*8;
  const raw = Buffer.alloc(8 + length + 36, 32);
  raw.writeBigUInt64LE(BigInt(length));
  raw.write(header, 8);
  for (let i=0; i<3; i++) {
    raw.writeInt32LE(i+1, 8+length+4*i);
    raw.writeDoubleLE(i-0.25, 8+length+12+8*i);
  }
  const result = { rows:3, blocks:[{ size:raw.length, shapes:{ __draw:[], x:[] } }] };
  const source = await openDraws({'d/1.safetensors.zst':zstdCompressSync(raw)}, 'd', result, {left:raw.length});
  assert.deepEqual(source.leaf('x',[]).all(), Float64Array.of(-.25,.75,1.75));
  assert.deepEqual(source.extra('__draw'), Int32Array.of(1,2,3));
  source.finish();
});
