import { after, before, test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { crc32 } from 'node:zlib';
import { build } from 'esbuild';
import {
  AUTO_SHARE_BYTES, LINK_LIMITS, MAX_SHARE_CONTENT_BYTES, encodeContainer, linkToken,
  packDigits, shareAddress, tokenPayload, unpackDigits,
} from '../src/format.ts';
import { GOLDEN, comparable } from './golden.mts';
import { readZstdWasm } from '../zstd-wasm.mts';

const nodeModules = new URL('../../../node_modules/', import.meta.url).pathname;
let temporary: string;
let core: ReturnType<typeof import('../src/core.ts').createShareCore>;

before(async () => {
  temporary = await mkdtemp(join(tmpdir(), 'flatppl-share-'));
  // Hosts bundle the core with the dictionary, as here.
  await build({ entryPoints: [new URL('../src/core.ts', import.meta.url).pathname], bundle: true, platform: 'node',
    format: 'esm', outfile: join(temporary, 'core.mjs'), target: 'node16', loader: { '.zdict': 'binary' } });
  const { createShareCore } = await import(pathToFileURL(join(temporary, 'core.mjs')).href);
  core = createShareCore(() => readZstdWasm(nodeModules));
});

after(() => rm(temporary, { recursive: true, force: true }));

test('golden tokens decode to their container and re-encode to the same tokens', async () => {
  for (const golden of GOLDEN) {
    for (const token of [golden.link, golden.qr]) {
      const decoded = await core.decode(token);
      assert.equal(decoded.link, golden.link, golden.name);
      assert.deepEqual(decoded.view, golden.view, golden.name);
      assert.deepEqual(comparable(decoded.members), comparable(golden.members), golden.name);
    }
    assert.deepEqual(await core.encode(golden.view, golden.members), { link: golden.link, qr: golden.qr }, golden.name);
  }
});

test('retired share versions never select a replacement dictionary', async () => {
  for (const token of [
    'AiDBTQEAkAALmwEACQtbMiwzLDcsNiw0XQUARBXUBps1YgdtdMDCiJxNGN14HLHOcTn8',
    'AyAWsQAAAAAYeCA9IFswLjH_B10KPQVHKlQPALYdx3w',
    linkToken(Uint8Array.of(4)),
  ]) await assert.rejects(core.decode(token), /retired FlatPPL dictionary/);
});

test('a tie after the packed checksum keeps the original v1 format', async () => {
  // Packing saves four bytes in the compressed frame and adds four for the checksum.
  const bytes = new TextEncoder().encode('x = 0.123456789087\n');
  const { link } = await core.encode({ model: '', target: '' }, [{ name: 'main.flatppl', kind: 'file', bytes }]);
  assert.equal(tokenPayload(link)[0], 1);
});

test('packed shares check the original container and reject a damaged trailer', async () => {
  const { link, view, members } = GOLDEN[4];
  const payload = tokenPayload(link);
  assert.equal(payload[0], 6);
  assert.equal(Buffer.from(payload).readUInt32LE(payload.length - 4), crc32(encodeContainer(view, members)));
  const damaged = payload.slice();
  damaged[damaged.length - 1] ^= 1;
  await assert.rejects(core.decode(linkToken(damaged)), /checksum/);
  await assert.rejects(core.decode(linkToken(payload.slice(0, -4))));
  for (const token of [GOLDEN[0].link, link]) {
    const changed = tokenPayload(token);
    changed[0] = changed[0] === 1 ? 5 : 1;
    await assert.rejects(core.decode(linkToken(changed)));
  }
});

test('digit packing preserves leading zeros, odd runs, long runs and binary bytes', () => {
  const encode = (s: string) => new TextEncoder().encode(s);
  assert.deepEqual(packDigits(encode('007199')), Uint8Array.of(255, 3, 99, 71, 0));
  assert.equal(packDigits(encode('12345')), null);
  const raw = Uint8Array.of(0, 255, ...encode('-0.0012345e+06\r\n' + '0987654321'.repeat(103)), 255, 0);
  assert.deepEqual(unpackDigits(packDigits(raw)!), raw);
  for (const bytes of [[255], [255, 1, 0], [255, 3, 1, 2], [255, 3, 0, 100, 1]]) {
    assert.throws(() => unpackDigits(Uint8Array.from(bytes)), /Invalid share/);
  }
  const runs = Math.floor(AUTO_SHARE_BYTES / 510) + 1;
  const oversized = new Uint8Array(runs * 257).fill(255, 0, runs * 2);
  assert.throws(() => unpackDigits(oversized), /share-link limits/);
});

test('only an approved size can expand past 8 MiB, including packed digits', async () => {
  const { createShareCore } = await import(pathToFileURL(join(temporary, 'core.mjs')).href);
  const cold = createShareCore(() => assert.fail('requested the decoder before approval'));
  const view = { model: '', target: '' };
  // Two empty view fields and four bytes of length precede this file.
  const main = (size: number, byte: number) => [{ name: 'main.flatppl', kind: 'file' as const,
    bytes: new Uint8Array(size - 6).fill(byte) }];
  const exact = await core.encode(view, main(AUTO_SHARE_BYTES, 32));
  assert.equal((await core.decode(exact.link)).contentBytes, AUTO_SHARE_BYTES);
  const size = AUTO_SHARE_BYTES + 1;
  for (const byte of [32, 49]) {
    const files = main(size, byte);
    const { link, qr } = await core.encode(view, files);
    assert.ok(qr);
    for (const token of [link, qr]) {
      await assert.rejects(cold.decode(token), { bytes: size });
      await assert.rejects(core.decode(token, size - 1), { bytes: size });
      assert.deepEqual((await core.decode(token, size)).members, files);
      await assert.rejects(core.decode(token), { bytes: size });
    }
    const payload = tokenPayload(link);
    assert.equal(payload[0], byte === 49 ? 7 : 5);
    const crcOffset = payload.length - (byte === 49 ? 8 : 4);
    assert.equal(Buffer.from(payload).readUInt32LE(crcOffset), crc32(encodeContainer(view, files)));
    const damaged = payload.slice();
    damaged[crcOffset] ^= 1;
    await assert.rejects(core.decode(linkToken(damaged), size), /checksum/);
    if (byte !== 49) continue;
    const trailer = new DataView(payload.buffer, payload.byteOffset + payload.length - 4, 4);
    assert.equal(trailer.getUint32(0, true), size);
    trailer.setUint32(0, AUTO_SHARE_BYTES, true);
    await assert.rejects(cold.decode(linkToken(payload)), /Invalid restored/);
    trailer.setUint32(0, size + 1, true);
    await assert.rejects(core.decode(linkToken(payload), size + 1), /Invalid restored/);
    // Dropping the size field cannot smuggle a large result through version 6.
    payload[0] = 6;
    await assert.rejects(core.decode(linkToken(payload.slice(0, -4))), /share-link limits/);
  }
});

test('refusals name the limit', async () => {
  const main = (bytes: Uint8Array) => [{ name: 'main.flatppl', kind: 'file' as const, bytes }];
  const view = { model: '', target: '' };
  await assert.rejects(core.encode(view, main(new Uint8Array(MAX_SHARE_CONTENT_BYTES + 1))), /48 MiB/);
  await assert.rejects(core.encode(view, [{ name: 'main.flatppl', kind: 'symlink', bytes: new Uint8Array([97]) }]),
    /main\.flatppl as a file/);
  await assert.rejects(core.encode(view, [...main(new Uint8Array()), { name: 'x'.repeat(1025), kind: 'file' as const, bytes: new Uint8Array() }]),
    /1,024 bytes/);
});

test('the link limits are the browser limits of share-links.md', () => {
  assert.deepEqual({ ...LINK_LIMITS }, { maxArchiveBytes: 9 * 2 ** 20, maxMemberBytes: 8 * 2 ** 20,
    maxTotalBytes: 8 * 2 ** 20, maxEntries: 256, maxDepth: 4, maxPathBytes: 1024 });
});

test('share addresses accept links that carry the bundle and nothing else', () => {
  const token = GOLDEN[0].link, qr = GOLDEN[0].qr;
  const accepted = {
    [token]: { token },
    [qr]: { token: qr },
    [`  https://live.flatppl.org/#share=${token}  `]: { token },
    [`https://example.org/sub/#share=${qr}`]: { token: qr },
    [`HTTPS://LIVE.FLATPPL.ORG/#${qr}`]: { token: qr },
    [`#share=${token}&target=y`]: { token, target: 'y' },
    [`https://live.flatppl.org/#/files/new/shared-model/modules/prior.flatppl?target=mu&share=${token}`]:
      { token, model: 'modules/prior.flatppl', target: 'mu' },
    [`https://live.flatppl.org/#/files/new/shared-model/main.flatppl?share=${token}`]:
      { token, model: 'main.flatppl', target: null },
  };
  for (const [input, address] of Object.entries(accepted)) assert.deepEqual(shareAddress(input), address, input);
  for (const input of [
    'https://live.flatppl.org/',
    'https://live.flatppl.org/#/files/examples/eight-schools.flatppl?target=theta',
    'https://live.flatppl.org/#model=examples/eight-schools.flatppl',
    'https://live.flatppl.org/#archive=https%3A%2F%2Fexample.org%2Fm.zip',
    `https://live.flatppl.org/#share=${token}&archive=m.zip`,
    'examples/eight-schools.flatppl',
    'not a link',
  ]) assert.equal(shareAddress(input), null, input);
  assert.throws(() => shareAddress(`#share=${token}&share=${token}`), /Duplicate/);
});
