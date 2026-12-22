// The libzstd binary that src/zstd.ts drives, for the playground and VS Code
// builds. src/zstd.ts calls this binary's minified exports directly. After
// upgrading @bokuweb/zstd-wasm, check those names and the imports, then
// update the hash.
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';

const ZSTD_WASM_SHA256 = 'c2b26d1969ae6f4d52bcc04b506cc480312e71b28023da4d0eb2e6b3b7ed664b';

/** `nodeModules` is the workspace's hoisted node_modules directory. */
export async function readZstdWasm(nodeModules: string) {
  const bytes = await readFile(join(nodeModules, '@bokuweb/zstd-wasm/dist/web/zstd.wasm'));
  if (createHash('sha256').update(bytes).digest('hex') !== ZSTD_WASM_SHA256) {
    throw new Error('@bokuweb/zstd-wasm ships an unexpected zstd.wasm. See ZSTD_WASM_SHA256 in packages/share/zstd-wasm.mts.');
  }
  return bytes;
}
