import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import engine from './index.ts';

let wasm;

async function loadWasm() {
  const dir = process.env.FLATPPL_WASM_DIR || fileURLToPath(new URL('./wasm/', import.meta.url));
  const api = await import(pathToFileURL(resolve(dir, 'flatppl_wasm_api.js')).href);
  const bytes = await readFile(resolve(dir, 'flatppl_wasm_api_bg.wasm'));
  await api.default({ module_or_path: bytes });
  return api;
}

/** Prepare a FlatPPL model for execution in Node. */
export function prepareSource(source, options) {
  return engine.prepareSource(source, options, () => wasm ??= loadWasm());
}

/** Prepare a continuous inference target for use by a sampling worker. */
export function prepareInferenceTarget(source, target, options = {}) {
  return engine.prepareInferenceTarget(source, target, options, () => wasm ??= loadWasm());
}
