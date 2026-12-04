import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';

const require = createRequire(import.meta.url);
const { prepareSource, orchestrator } = require('../../engine/index.ts');
const glue = new URL('../dist/vendor/flatppl_wasm_api.js', import.meta.url);
const binary = new URL('../dist/vendor/flatppl_wasm_api_bg.wasm', import.meta.url);

test('the provisioned WASM expands a derivative into executable JS-engine source', {
  skip: (!existsSync(glue) || !existsSync(binary)) && 'needs a web build with the WASM API',
}, async () => {
  const api = await import(glue.href);
  await api.default({ module_or_path: await readFile(binary) });
  const source = 'x = 3.0\nresult = gradient(x * x, rate = x).rate';
  const model = await prepareSource(source, {}, async () => api);
  assert.deepEqual(model.diagnostics.filter(diagnostic => diagnostic.severity === 'error'), []);
  const state = orchestrator.buildDerivations(model.linkedBindings);
  assert.equal(state.fixedValues.get('result'), 6); // d(x²)/dx = 2x at x = 3.
});
