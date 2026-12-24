import { build } from 'esbuild';
import { existsSync } from 'node:fs';
import { copyFile, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { buildCommit } from '../web/build-commit.mts';
import { numericalBuild } from '../notebook/numerics.mts';

export async function buildNotebook(root: string, lib: string, wasm: boolean) {
  const extension = join(root, 'packages/vscode-extension');
  const source = join(root, 'packages/web/src/notebook');
  const modules = join(root, 'node_modules');
  await build({
    entryPoints: [join(extension, 'src/notebookHost.ts')],
    bundle: true, minify: true, platform: 'node', external: ['vscode'],
    outfile: join(lib, 'notebook-host.cjs'),
  });
  const packages = new Set<string>();
  if (!wasm) return packages;
  const logo = join(process.env.FLATPPL_THEME_DIR ?? join(root, 'vendor/flatppl-theme'), 'assets/logo.svg');
  const mark = await readFile(existsSync(logo) ? logo : join(extension, 'media/visualize-module-light.svg'), 'utf8');
  const template = await readFile(join(source, 'notebook-paper.typ'), 'utf8');
  await writeFile(join(lib, 'notebook-paper.typ'), '#let mark = ' + JSON.stringify(mark) + '\n' + template);
  await copyFile(join(modules, 'apache-arrow/NOTICE.txt'), join(lib, 'Arrow-NOTICE.txt'));
  // Keep the PDF compiler binary separate so V8 does not parse a large
  // base64 literal on every sample or cache read.
  await copyFile(join(modules, '@myriaddreamin/typst-ts-web-compiler/pkg/typst_ts_web_compiler_bg.wasm'),
    join(lib, 'typst.wasm'));
  await copyFile(join(modules, '@myriaddreamin/typst-ts-renderer/pkg/typst_ts_renderer_bg.wasm'),
    join(lib, 'renderer.wasm'));
  const define = {
    REVISION: JSON.stringify(buildCommit() ?? 'dev'),
    NUMERICS: JSON.stringify(await numericalBuild(root, join(lib, 'flatppl_wasm_api_bg.wasm'))),
  };
  const web = await build({
    metafile: true, entryPoints: [join(source, 'vscode.ts')], bundle: true, minify: true,
    format: 'esm', platform: 'browser', outfile: join(lib, 'notebook.js'),
    define: { ...define, 'process.versions.node': 'undefined' },
    legalComments: 'inline',
  });
  await build({
    entryPoints: [join(extension, 'media/notebook.css')], bundle: true, minify: true,
    outfile: join(lib, 'notebook.css'),
  });
  const runner = await build({
    metafile: true, entryPoints: [join(root, 'packages/notebook/cli/workspace.ts')],
    bundle: true, platform: 'node', target: 'node20', minify: true, outfile: join(lib, 'notebook-run.cjs'),
    alias: {
      'flatppl-api': join(lib, 'flatppl_wasm_api.js'),
      fonts: join(modules, '@typst-wasm/fonts/dist/files'),
    },
    plugins: [{
      name: 'workspace-wasm',
      setup(b) {
        b.onResolve({ filter: /^(flatppl|zstd|typst|renderer)-wasm$/ }, args => ({
          path: args.path === 'flatppl-wasm' ? 'flatppl_wasm_api_bg.wasm' : args.path.replace('-wasm', '.wasm'), namespace: 'asset',
        }));
        b.onLoad({ filter: /.*/, namespace: 'asset' }, args => ({
          contents: "export default require('node:fs').readFileSync(require('node:path').join(__dirname, '" + args.path + "'));",
        }));
      },
    }],
    define: { ...define, LOGO: JSON.stringify(mark), 'window.FlatPPLEngine': 'globalThis.FlatPPLEngine', FlatPPLEngine: 'globalThis.FlatPPLEngine' },
    loader: { '.wasm': 'binary', '.otf': 'binary', '.ttf': 'binary', '.typ': 'text' },
    legalComments: 'inline', logOverride: { 'empty-import-meta': 'silent' },
  });
  // Include transitive browser and worker packages in the VSIX notices.
  for (const result of [web, runner]) {
    for (const path of Object.keys(result.metafile.inputs)) {
      const match = /node_modules\/((?:@[^/]+\/)?[^/]+)\//.exec(path);
      if (match) packages.add(match[1]);
    }
  }
  return packages;
}
