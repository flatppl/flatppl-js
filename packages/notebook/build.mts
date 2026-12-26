// Use the same entry point for Node and the optional Bun executable.
import { build } from 'esbuild';
import { execFileSync } from 'node:child_process';
import { mkdir, readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { buildCommit } from '../web/build-commit.mts';
import { numericalBuild } from './numerics.mts';
import { resolve } from 'node:path';

process.chdir(fileURLToPath(new URL('.', import.meta.url)));
const wasm = resolve(process.env.FLATPPL_WASM_DIR ?? '../engine/wasm');
const dist = resolve('dist');
await mkdir(dist, { recursive: true });
const logo = await readFile(
  resolve(process.env.FLATPPL_THEME_DIR ?? '../../vendor/flatppl-theme', 'assets/logo.svg'),
  'utf8'
);
const main = resolve(dist, 'flatpplnb.cjs');
const output = resolve(dist, process.platform === 'win32' ? 'flatpplnb.exe' : 'flatpplnb');
const revision = buildCommit() ?? 'dev';
const numerics = await numericalBuild(resolve('../..'), resolve(wasm, 'flatppl_wasm_api_bg.wasm'));
await build({
  entryPoints: ['cli/main.ts'],
  bundle: true,
  outfile: main,
  platform: 'node',
  target: 'node24',
  alias: {
    'flatppl-api': resolve(wasm, 'flatppl_wasm_api.js'),
    'flatppl-wasm': resolve(wasm, 'flatppl_wasm_api_bg.wasm'),
    'zstd-wasm': resolve('../../node_modules/@bokuweb/zstd-wasm/dist/web/zstd.wasm'),
    'typst-wasm': resolve(
      '../../node_modules/@myriaddreamin/typst-ts-web-compiler/pkg/typst_ts_web_compiler_bg.wasm'
    ),
    fonts: resolve('../../node_modules/@typst-wasm/fonts/dist/files'),
  },
  define: {
    LOGO: JSON.stringify(logo),
    REVISION: JSON.stringify(revision),
    NUMERICS: JSON.stringify(numerics),
    'window.FlatPPLEngine': 'globalThis.FlatPPLEngine',
    FlatPPLEngine: 'globalThis.FlatPPLEngine',
  },
  loader: { '.wasm': 'binary', '.otf': 'binary', '.ttf': 'binary', '.typ': 'text' },
  logOverride: { 'empty-import-meta': 'silent' },
});
if (process.argv.includes('--standalone')) {
  execFileSync('bun', ['build', '--compile', main, '--outfile=' + output], { cwd: dist, stdio: 'inherit' });
}
