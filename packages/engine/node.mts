import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createRequire } from 'node:module';
import type { BundleGraph } from './bundle-types.d.ts';

const engine = createRequire(import.meta.url)('./index.ts');

interface SourceOptions {
  path?: string;
  bundle?: Pick<BundleGraph, 'sources'> & Partial<BundleGraph>;
  variant?: 'flatppl' | { id: string };
}

interface InferenceOptions extends SourceOptions {
  fit?: string;
  fisher?: boolean;
  poissonFisher?: boolean;
  geometric?: boolean;
}

interface Wasm {
  default(input: { module_or_path: Uint8Array }): Promise<unknown>;
  expand_derivatives(input: string): string;
  prepare_inference_target(input: string): string;
}

let wasm: Promise<Wasm> | undefined;

async function loadWasm() {
  const dir = process.env.FLATPPL_WASM_DIR || fileURLToPath(new URL('./wasm/', import.meta.url));
  const api: Wasm = await import(pathToFileURL(resolve(dir, 'flatppl_wasm_api.js')).href);
  const bytes = await readFile(resolve(dir, 'flatppl_wasm_api_bg.wasm'));
  await api.default({ module_or_path: bytes });
  return api;
}

/** Prepare a FlatPPL model for execution in Node. */
export function prepareSource(source: string, options?: SourceOptions) {
  return engine.prepareSource(source, options, () => wasm ??= loadWasm());
}

/** Prepare a continuous inference target for use by a sampling worker. */
export function prepareInferenceTarget(source: string, target: string, options: InferenceOptions = {}) {
  return engine.prepareInferenceTarget(source, target, options, () => wasm ??= loadWasm());
}
