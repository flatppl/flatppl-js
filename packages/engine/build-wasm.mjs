import { mkdir } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { provisionWasmApi } from '../web/provision-wasm-api.mjs';

const destDir = fileURLToPath(new URL('./wasm/', import.meta.url));
await mkdir(destDir, { recursive: true });
await provisionWasmApi({ destDir, repoRoot: fileURLToPath(new URL('../../', import.meta.url)) });
