import { mkdir, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { provisionWasmApi } from '../web/provision-wasm-api.mjs';

const destDir = fileURLToPath(new URL('./wasm/', import.meta.url));
await mkdir(destDir, { recursive: true });
if (await provisionWasmApi({ destDir, repoRoot: fileURLToPath(new URL('../../', import.meta.url)) })) {
  await writeFile(new URL('./wasm/package.json', import.meta.url), '{"type":"module"}\n');
}
