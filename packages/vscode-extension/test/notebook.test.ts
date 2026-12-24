// Exercise the actual extension worker, including its on-disk CLI cache.
const test: typeof import('node:test') = require('node:test');
const assert: typeof import('node:assert/strict') = require('node:assert/strict');
const fs: typeof import('node:fs') = require('node:fs');
const path: typeof import('node:path') = require('node:path');
const { tmpdir } = require('node:os');
const { Worker }: typeof import('node:worker_threads') = require('node:worker_threads');
const workerFile = path.join(__dirname, '../lib/notebook-run.cjs');
const source = fs.readFileSync(path.join(__dirname, '../../web/demo/regression-notebook.flatppl'), 'utf8');
const skip = !fs.existsSync(workerFile) && 'requires the WASM build';

function run(dir: string, operation: string, text = source, trace?: string, seed = 827) {
  const file = path.join(dir, 'study.flatnb');
  const opts = { path: 'study.flatppl', bundle: { sources: { 'study.flatppl': text }, files: {}, resolutions: {} } };
  return new Promise<any>((resolve, reject) => {
    const job = new Worker(workerFile, {
      env: { ...process.env, XDG_CACHE_HOME: dir },
      workerData: { operation, source: text, file, id: 'fit', target: 'Pi_post', opts,
        settings: { backend: 'is', draws: 256, seed } },
    });
    job.on('message', reply => {
      if (reply.labels) return job.postMessage(trace ? reply.labels.indexOf(trace) : -1);
      if (reply.error) reject(Error(reply.error));
      else resolve(reply.result);
    });
    job.on('error', reject);
    job.on('exit', code => reject(Error('Worker exited before replying. Exit code ' + code)));
  });
}

test('workspace notebook reads matching draws, a single weighted trace or neither when stale', { skip }, async t => {
  const dir = fs.mkdtempSync(path.join(tmpdir(), 'flatppl-extension-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  await assert.rejects(run(dir, 'cache'), /No cached draws/);
  const bytes = await run(dir, 'sample');
  assert.deepEqual(await run(dir, 'cache'), bytes);
  const { trace } = await run(dir, 'cache', source, 'theta[2]');
  assert.equal(trace.label, 'theta[2]');
  assert.equal(trace.samples.length, 256);
  assert.equal(trace.samples.buffer.byteLength, 256 * Float64Array.BYTES_PER_ELEMENT);
  assert.equal(trace.logWeights.length, 256);
  const first = await run(dir, 'cache', source, 'theta[1]');
  assert.notDeepEqual(first.trace.samples, trace.samples);
  assert.deepEqual(first.trace.logWeights, trace.logWeights);
  await assert.rejects(run(dir, 'cache', source.replace('sigma = 0.5', 'sigma = 0.7')), /no longer match/);
  await assert.rejects(run(dir, 'cache', source, undefined, 828), /no longer match/);
});

test('workspace notebook compiles PDFs and script-free inline previews with bundled Typst', { skip }, async () => {
  const pdf = await run(tmpdir(), 'pdf', '= Example\n$1 + 1 = 2$');
  assert.equal(Buffer.from(pdf).subarray(0, 5).toString(), '%PDF-');
  const svg = await run(tmpdir(), 'preview', 'Preview $1 + 1 = 2$');
  assert.match(svg, /^<svg/);
  assert.match(svg, /<path/);
  assert.doesNotMatch(svg, /<script/);
  await assert.rejects(run(tmpdir(), 'preview', '#missingFunction()'), /unknown variable/i);
});
