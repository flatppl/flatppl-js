// @flatppl/web — build.
//
// Produces a self-contained dist/ directory suitable for static
// hosting (GitHub Pages, Netlify, S3). Layout:
//
//   dist/
//     index.html              — copied from src/
//     app.js                  — host scripts in page order
//     vendor/                 — third-party + sibling-package bundles
//       cytoscape.min.js, dagre.min.js, …, echarts.min.js
//       engine.min.js         — bundled from @flatppl/engine
//       sampler-worker.min.js — bundled from @flatppl/engine (worker)
//       viewer.js             — bundled from @flatppl/viewer source
//     demo/                   — hand-curated, gallery-owned .flatppl
//                               programs (e.g. feature tests)
//     examples/               — synced from sibling repo flatppl-examples
//                               on every build (sibling-first, GitHub
//                               tarball fallback) so the canonical public
//                               examples don't have to be duplicated
//                               into this repo
//     models.json             — auto-generated manifest covering both
//                               demo/ and declared collections (the gallery shell
//                               fetches it on boot)
//     legal-notice.html, …    — standalone site pages rendered from the
//                               deployment's site overlay (FLATPPL_SITE_DIR;
//                               none by default), also the source of the
//                               footer links
//     sw.js                   — offline service worker (one-shot builds,
//                               which also content-hash the page scripts
//                               and stylesheets; see build-cache.mts)
//
// Mirrors packages/viewer/build.mts structurally for the engine
// bundling step; the flatppl-examples sync mirrors the
// flatppl-grammars sync in packages/vscode-extension/build-vendor.mts.
//
// Usage:
//   npm run build         # one-shot
//   npm run watch         # rebuild engine bundles on source changes

import { copyFile, mkdir, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import { existsSync, statSync, watch as fsWatch } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as esbuild from 'esbuild';
import { copyMinuitSource } from '../minuit/distribute.mts';
// Single source of truth for file-type / tree-bucket decisions, shared with
// the runtime (bundled to vendor/file-types.js below). Importing it here keeps
// the manifest filter + typing from drifting against surfaces.ts / app.ts.
import { hideTestExamplesEnv } from './src/file-types.mts';
// Deploy-specific site overlay (legal notice etc. + the footer links).
import { buildSite, insertSiteMeta, loadSiteConfig } from './build-site.mts';
import { contentHash, hashedName, removeStaleCopies, hashAssets, writeServiceWorker } from './build-cache.mts';
import { copyDirRecursive, listModelFiles, manifestEntry, syncExampleCollections } from './build-files.mts';
import { fetchArchiveTree } from './scripts/github-download.mts';
import { provisionWasmApi, WASM_BIN, WASM_GLUE } from './provision-wasm-api.mts';
import { insertThemeShell } from './theme-shell.mts';
import { numericalBuild } from '../notebook/numerics.mts';
import { buildCommit, commitStamp } from './build-commit.mts';
import { buildNotebookAssets } from './build-notebook.mts';
import { readZstdWasm } from '../share/zstd-wasm.mts';
import { syncTheme } from './scripts/fetch-theme.mts';

const here     = dirname(fileURLToPath(import.meta.url));   // packages/web/
const repoRoot = dirname(dirname(here));                    // flatppl-js/
const enginePkg = join(repoRoot, 'packages', 'engine');
const distDir   = join(here, 'dist');
const vendorDir = join(distDir, 'vendor');
const themeDir  = join(repoRoot, 'vendor', 'flatppl-theme');
const distThemeDir = join(distDir, 'theme');
const nm        = join(repoRoot, 'node_modules');

// MODEL_EXTENSIONS / typeForPath are imported from src/file-types.mts (the
// shared source of truth with surfaces.ts) — adding a format is a one-line
// change there and both the build and the runtime pick it up.

// flatppl-wasm-api artifact (the `wasm-pack --target web` output: an ESM
// glue + the wasm binary) — the Convert command AND the viewer's math pane.
// Provisioned into dist/vendor/ by provisionWasmConvert() through the
// shared provision-wasm-api.mts (staged, or built from the flatppl-rust
// sibling with wasm-pack; no download fallback; FLATPPL_CONVERT=off opts out).

// flatppl-examples sibling: the natural sibling layout where developers
// clone all FlatPPL repos next to each other. When this exists we copy
// from it directly; otherwise we fetch the pinned ref from GitHub. Same
// pattern as packages/vscode-extension/build-vendor.mts uses for
// flatppl-grammars.
// Isolated previews can use a worktree without repointing the shared sibling.
const examplesSibling = process.env.EXAMPLES_DIR || join(dirname(repoRoot), 'flatppl-examples');
const learnExamples = join(dirname(repoRoot), 'flatppl-resources/cheatsheets/examples');
const specDefinitions = process.env.FLATPPL_SPEC_DEFINITIONS || join(dirname(repoRoot), 'flatppl-design/build/definitions.json');
// Pin to a branch (`main`) during dev; switch to a commit SHA or release
// tag for stable nightly deploys.
const examplesPin = 'main';
const examplesArchive = { owner: 'flatppl', repo: 'flatppl-examples', ref: examplesPin };

// flatppl-grammars sibling: same sibling-first / GitHub-tarball pattern as the
// examples sync. Provides the canonical TextMate grammar AND the CodeMirror
// highlighter module (codemirror/textmate-highlight.ts).
// GRAMMARS_DIR (set by CI to a checked-out flatppl-grammars) takes precedence;
// otherwise the natural sibling layout for local dev. Tarball fallback if neither.
const grammarsSibling = process.env.GRAMMARS_DIR || join(dirname(repoRoot), 'flatppl-grammars');
const grammarsPin = 'main';
const grammarsArchive = { owner: 'flatppl', repo: 'flatppl-grammars', ref: grammarsPin };
const srcVendorDir = join(here, 'src', 'vendor');

// Site overlay: the deployment's own pages (legal notice, …) and, derived
// from them, the gallery's footer links. Deployment content, so it lives
// OUTSIDE this package: the public deploy's overlay is
// deploy/live.flatppl.org/site/ at the repo root (pages.yml points
// FLATPPL_SITE_DIR at it); unset, the build ships no pages and no footer.
// See build-site.mts for the manifest format.
const siteDir = process.env.FLATPPL_SITE_DIR || null;

// Scripts the viewer loads on first use instead of the page (viewer
// libraries.ts), in load order: the Cytoscape extensions register against
// the global the first script defines.
const LIBRARIES = {
  graph: ['cytoscape.min.js', 'dagre.min.js', 'cytoscape-dagre.js',
    'cytoscape-layers.min.js', 'cytoscape-bubblesets.min.js'].map((f) => 'vendor/' + f),
  plot: ['vendor/echarts.min.js'],
};

// Build-time feature flags baked into dist/build-flags.js; see
// writeBuildFlags() for the fields. Declared before the first producer
// (provisionWasmConvert) runs.
const buildFlags: {
  commit: string | null;
  numerics?: string;
  convert: boolean;
  hideTestExamples: boolean;
  footerLinks: import('./theme-shell.mts').Link[];
  libraries: typeof LIBRARIES;
  definitions?: unknown;
  serviceWorker?: boolean;
  wasmApiUrl?: string;
} = {
  commit: buildCommit(process.env, here),
  convert: false,
  hideTestExamples: hideTestExamplesEnv(process.env.FLATPPL_HIDE_TEST_EXAMPLES),
  footerLinks: [],
  libraries: LIBRARIES,
};
// Ship the Spec snapshot with the site, including offline use. Standalone
// development builds without a Spec checkout still work.
if (process.env.FLATPPL_SPEC_DEFINITIONS || existsSync(specDefinitions)) {
  buildFlags.definitions = JSON.parse(await readFile(specDefinitions, 'utf8'));
}

const WATCH = process.argv.includes('--watch');

await mkdir(vendorDir, { recursive: true });
await copyMinuitSource(vendorDir);

// ---------------------------------------------------------------------
// 0. Provision flatppl-theme into vendor/flatppl-theme (sibling checkout
//    first — unverified, the dev loop — else the pinned release, verified
//    against its own manifest; see scripts/fetch-theme.mts), then copy it
//    to dist/theme/ for the shell to load.
const theme = await syncTheme({ repoRoot, themeDir, log: (m) => console.log('  ' + m) });
await rm(distThemeDir, { recursive: true, force: true });
await copyDirRecursive(themeDir, distThemeDir);
console.log(`  copied flatppl-theme${theme.version ? ' v' + theme.version : ''} -> dist/theme/`);

// ---------------------------------------------------------------------
// 1. Copy ready-made UMD/min bundles from node_modules into dist/vendor/.

const COPY_LIBS = [
  { pkg: 'cytoscape',            src: 'cytoscape/dist/cytoscape.min.js',             dst: 'cytoscape.min.js' },
  { pkg: '@dagrejs/dagre',       src: '@dagrejs/dagre/dist/dagre.min.js',            dst: 'dagre.min.js' },
  { pkg: 'cytoscape-dagre',      src: 'cytoscape-dagre/dist/cytoscape-dagre.js',     dst: 'cytoscape-dagre.js' },
  { pkg: 'cytoscape-bubblesets', src: 'cytoscape-bubblesets/build/index.umd.min.js', dst: 'cytoscape-bubblesets.min.js' },
  { pkg: 'cytoscape-layers',     src: 'cytoscape-layers/build/index.umd.min.js',     dst: 'cytoscape-layers.min.js' },
  { pkg: 'vscode-oniguruma',     src: 'vscode-oniguruma/release/onig.wasm',           dst: 'onig.wasm' },
  // Temml: MathML styling + the (small, optional) script-capital font.
  // Temml-Local.css sets a font-family chain that picks up locally-
  // installed math fonts (Cambria Math / STIX Two Math / Noto Sans
  // Math / browser default), so no CDN / Google Fonts is involved.
  // `Temml.woff2` is only fetched if the page actually renders a
  // `\mathcal{...}` glyph (lazy per @font-face spec); ~9 KB.
  { pkg: 'temml',                src: 'temml/dist/Temml-Local.css',                  dst: 'temml.css' },
  { pkg: 'temml',                src: 'temml/dist/Temml.woff2',                      dst: 'Temml.woff2' },
  { pkg: '@typst-wasm/fonts', src: '@typst-wasm/fonts/dist/files/NewCMMath-Regular.otf', dst: 'NewCMMath-Regular.otf' },
  { pkg: '@typst-wasm/fonts', src: '@typst-wasm/fonts/dist/NOTICE', dst: 'NewCMMath-NOTICE.txt' },
];

for (const { pkg, src, dst } of COPY_LIBS) {
  const from = join(nm, src);
  const to = join(vendorDir, dst);
  if (!existsSync(from)) {
    console.error(`  ! missing: ${pkg} (looked for ${src} under ${nm})`);
    process.exit(1);
  }
  if (dst === 'temml.css') {
    const math = await readFile(join(here, '../viewer/src/math-style.css'), 'utf8');
    await writeFile(to, (await readFile(from, 'utf8')) + '\n' + math);
  } else await copyFile(from, to);
  console.log(`  copied ${pkg} -> dist/vendor/${dst}`);
}

// ---------------------------------------------------------------------
// 1b. Provision the flatppl-wasm-api convert artifact into dist/vendor/.
await provisionWasmConvert();

// ---------------------------------------------------------------------
// 2. Viewer bundle. From Phase 4 the viewer lives as ES modules
//    (packages/viewer/src/index.js + main.js + future submodules);
//    esbuild bundles src/index.js → vendor/viewer.js in IIFE format,
//    with the global merge (`window.FlatPPLViewer = window.FlatPPLViewer
//    || {}`) and DOMContentLoaded auto-mount wired explicitly inside
//    index.js (no `globalName:` — that would clobber a pre-existing
//    object the host may have populated). Watch builds stay readable.
//    Bundling happens below alongside the engine/worker/codemirror
//    builds, so all four bundles share the same `if (WATCH)` /
//    one-shot path.

// ---------------------------------------------------------------------
// 3. Build the page entry-point and app sources from src/ into dist/.
//
// Load the grammar before rendering the shell so the stub build does
// not preload the highlighter's unused assets.
const hasCmHighlighter = await syncGrammars();

// Files in src/ that are esbuild entry points (bundled into
// dist/vendor/...) rather than served as-is. Skip them in the
// flat copy / transpile loop to keep dist/ tidy and avoid serving
// ES-module source the page would never actually load.
const SRC_BUNDLE_ENTRIES = new Set([
  'codemirror-bundle-entry.js',
  'codemirror-bundle-entry.ts',
  // Bundled to vendor/file-types.js (IIFE global) below, not served as-is.
  'file-types.mts',
  // Written to dist/sw.js with its manifest by one-shot builds only.
  'sw.ts',
  'share-codec.ts',
  'analysis.ts',
  'share-worker.ts',
]);

// Per-file transpile-or-copy: each script in src/ is loaded by the page
// as a plain <script src="...">, NOT as an ES module — so the build
// first pass keeps file boundaries. Production combines the main page's
// IIFEs in document order once each script has been built. Non-.ts
// assets (index.html, style.css, …) are copied verbatim. Returns
// false if the entry was skipped (bundle entry, .d.ts, missing file).
async function transpileOrCopySrcFile(name: string) {
  if (SRC_BUNDLE_ENTRIES.has(name)) return false;
  // Ambient declaration files have no runtime output — they're for tsc
  // only. Skip them so dist/ doesn't get a meaningless `.d.js` sibling.
  if (name.endsWith('.d.ts')) return false;
  const srcPath = join(here, 'src', name);
  if (!existsSync(srcPath)) return false;
  // Skip directories (e.g. src/vendor/, the vendored-grammar drop dir): the
  // per-file transpile/copy loop and the src/ watcher both reach here, and
  // copyFile/transform on a directory throws EISDIR.
  if (!statSync(srcPath).isFile()) return false;
  if (name.endsWith('.ts')) {
    const src = await readFile(srcPath, 'utf8');
    const result = await esbuild.transform(src, {
      loader: 'ts',
      target: 'es2020',
      sourcefile: name,
    });
    const outName = name.slice(0, -3) + '.js';
    await writeFile(join(distDir, outName), result.code);
    console.log(`  transpiled src/${name} -> dist/${outName}`);
  } else {
    if (name === 'index.html') {
      const html = (await readFile(srcPath, 'utf8')).replace('<!-- highlighter-preloads -->',
        hasCmHighlighter ? '<link rel="preload" href="vendor/onig.wasm" as="fetch" crossorigin>\n'
          + '  <link rel="preload" href="vendor/flatppl.tmLanguage.json" as="fetch" crossorigin>' : '')
        .replace('<!-- build-commit -->', commitStamp(buildFlags.commit));
      const site = siteDir ? await loadSiteConfig(siteDir) : { url: null };
      await writeFile(join(distDir, name), await insertThemeShell(insertSiteMeta(html, site.url), {
        themeDir,
        mainTarget: 'source-pane',
      }));
      console.log(`  rendered src/${name} with shared theme shell -> dist/${name}`);
    } else {
      await copyFile(srcPath, join(distDir, name));
      console.log(`  copied src/${name} -> dist/${name}`);
    }
  }
  return true;
}

const SRC_FILES = await readdir(join(here, 'src'), { withFileTypes: true });
for (const ent of SRC_FILES) {
  if (!ent.isFile()) continue;  // skip src/vendor/ and any other subdirs
  await transpileOrCopySrcFile(ent.name);
}

// ---------------------------------------------------------------------
// 4. Hand-curated demo content (gallery-specific .flatppl programs,
//    feature tests, etc.) Recursive copy so subdirectories under demo/
//    are preserved.

async function syncDemoTree({ clean = true } = {}) {
  if (!existsSync(join(here, 'demo'))) return;
  // Avoid removing dist/demo when called from the watcher — serve.mts
  // holds a recursive fs.watch on dist/demo for the live-reload SSE
  // channel, and that watcher dies (ENOENT) if its target briefly
  // disappears. At startup the directory may already have been
  // cleaned out together with the rest of dist/ (`rm -rf dist`), so
  // a fresh full build still starts from scratch.
  if (clean) await rm(join(distDir, 'demo'), { recursive: true, force: true });
  await copyDirRecursive(join(here, 'demo'), join(distDir, 'demo'));
  console.log('  copied demo/ -> dist/demo/');
}

// Skip the rm at startup when running under --watch — serve.mts's
// recursive watcher on dist/ doesn't survive `rm -rf` of any
// subdirectory. The watcher rebuild path passes `clean: false`
// for the same reason.
await syncDemoTree({ clean: !WATCH });

// ---------------------------------------------------------------------
// 5. Publish the declared flatppl-examples collections at their original paths.
//    Sibling-clone first (fastest dev loop, no network), GitHub tarball
//    fallback otherwise (the CI workflow path — actions/checkout only
//    fetches flatppl-js, so the sibling is absent there).

const exampleManifest = await syncExampleCollections({
  siblingDir: examplesSibling, archive: examplesArchive, distDir, clean: !WATCH,
  learnDir: process.env.FLATPPL_LEARN_DIR || (existsSync(learnExamples) ? learnExamples : undefined),
});

// ---------------------------------------------------------------------
// 5b. Render the site overlay's pages and bake their footer links into
//     build-flags.js (the shell renders the footer from
//     __FLATPPL_CONFIG__.footerLinks at boot; no page lists them twice).

await syncSite();

// ---------------------------------------------------------------------
// 6. Generate dist/models.json from demo and the declared collections.
//    Demo entries first, then catalog order; each root sorted alphabetically.
//    Title falls back to the file basename without the .flatppl
//    extension. Future enhancement: allow a sidecar metadata file
//    (e.g. demo-meta.json) to override titles for hand-curated content.

await generateManifest();

// ---------------------------------------------------------------------
// 7. Bundle the FlatPPL engine and sampler-worker for browser loading.

const engineBuildOpts: esbuild.BuildOptions = {
  entryPoints: [join(enginePkg, 'index.ts')],
  outfile: join(vendorDir, 'engine.min.js'),
  bundle: true,
  minify: true,
  format: 'iife',
  globalName: 'FlatPPLEngine',
  platform: 'browser',
  target: ['es2020'],
  // Keep the license notices alongside the bundle. Inline mode repeats
  // hundreds of the same notices in the engine's critical download.
  legalComments: WATCH ? 'inline' : 'linked',
  footer: {
    js: 'if(typeof module!=="undefined"&&module.exports){module.exports=FlatPPLEngine;}'
       + 'if(typeof globalThis!=="undefined"){globalThis.FlatPPLEngine=FlatPPLEngine;}',
  },
};

const samplerWorkerBuildOpts: esbuild.BuildOptions = {
  entryPoints: [join(enginePkg, 'worker-entry.ts')],
  outfile: join(vendorDir, 'sampler-worker.min.js'),
  bundle: true,
  minify: true,
  format: 'iife',
  platform: 'browser',
  target: ['es2020'],
  legalComments: WATCH ? 'inline' : 'linked',
};

// CodeMirror runs both read-only and editable source views.
const codemirrorBuildOpts: esbuild.BuildOptions = {
  entryPoints: [join(here, 'src', 'codemirror-bundle-entry.ts')],
  outfile: join(vendorDir, 'codemirror.min.js'),
  bundle: true,
  minify: true,
  format: 'iife',
  platform: 'browser',
  target: ['es2020'],
  legalComments: 'inline',
};

// Bundle the vendored FlatPPL CodeMirror highlighter (from flatppl-grammars)
// into an IIFE that bundles vscode-textmate + vscode-oniguruma and publishes
// window.FlatPPLTextmate. CodeMirror is NOT bundled here — the module receives
// the editor's CM instance via window.FlatPPLEditorBundle at call time.
const textmateHighlightBuildOpts: esbuild.BuildOptions = {
  entryPoints: [join(srcVendorDir, 'textmate-highlight.ts')],
  outfile: join(vendorDir, 'textmate-highlight.js'),
  bundle: true,
  minify: true,
  format: 'iife',
  platform: 'browser',
  target: ['es2020'],
  legalComments: 'inline',
};

// Shared file-type / tree-bucket module, published as window.FlatPPLFileTypes
// for the runtime scripts (surfaces.ts, app.ts). Same logic build.mts imports
// directly above — one source, no drift. Loaded as a plain <script> before the
// web sub-modules in index.html.
const fileTypesBuildOpts: esbuild.BuildOptions = {
  entryPoints: [join(here, 'src', 'file-types.mts')],
  outfile: join(vendorDir, 'file-types.js'),
  bundle: true,
  minify: true,
  format: 'iife',
  globalName: 'FlatPPLFileTypes',
  platform: 'browser',
  target: ['es2020'],
  legalComments: 'inline',
};

// The VS Code extension's tree-shaken ECharts: the same viewer draws the
// same charts in both hosts, so one registration list serves both.
const echartsBuildOpts: esbuild.BuildOptions = {
  entryPoints: [join(repoRoot, 'packages', 'vscode-extension', 'echarts-entry.mts')],
  outfile: join(vendorDir, 'echarts.min.js'),
  bundle: true,
  minify: true,
  format: 'iife',
  globalName: 'echarts',
  platform: 'browser',
  target: ['es2020'],
  legalComments: 'inline',
};

const notebookDir = join(here, 'src/notebook');
const pdfAssets = await buildNotebookAssets(distDir);
const viewerBuildOpts: esbuild.BuildOptions = {
  // In the web host the notebook shares the viewer's sampler, table and statistics modules.
  entryPoints: [join(notebookDir, 'index.ts')],
  outfile: join(vendorDir, 'viewer.js'),
  bundle: true,
  // Keep the watch build readable. The production web host ships the
  // same viewer code as a minified classic script.
  minify: !WATCH,
  format: 'iife',
  // No globalName: src/index.js does an explicit
  // `window.FlatPPLViewer = window.FlatPPLViewer || {}` merge so a
  // host that pre-populates the namespace isn't clobbered.
  platform: 'browser',
  target: ['es2020'],
  legalComments: 'inline',
};

// All browser bundles, in emit order. The TextMate highlighter is only
// included when syncGrammars() vendored the CM module (hasCmHighlighter);
// otherwise a stub already sits at dist/vendor/textmate-highlight.js.
const BUNDLES: { opts: esbuild.BuildOptions; label: string }[] = [
  { opts: { entryPoints: [join(here, 'src/tables/table-editor.ts')], outdir: distDir,
      bundle: true, minify: !WATCH, format: 'esm', platform: 'browser', target: 'es2022' },
    label: 'table editor      -> dist/table-editor.js' },
  { opts: { entryPoints: ['notebook-worker.ts', 'notebook-paper.ts', 'notebook-latex.ts', 'notebook.css']
        .map(name => join(notebookDir, name)), outdir: distDir,
      define: { PDF_ASSETS: JSON.stringify(pdfAssets), 'process.versions.node': 'undefined' },
      bundle: true, minify: !WATCH, format: 'esm', platform: 'browser', target: 'es2022' },
    label: 'notebook exports   -> dist/' },
  { opts: { entryPoints: [join(here, 'src/analysis.ts')], outfile: join(distDir, 'analysis.js'),
      bundle: true, minify: true, format: 'esm', platform: 'browser', target: 'es2020' },
    label: 'portable analysis -> dist/analysis.js' },
  { opts: { entryPoints: [join(here, 'src/share-codec.ts')], outdir: distDir,
      bundle: true, minify: true, format: 'esm', splitting: true, chunkNames: 'share-chunk-[hash]',
      platform: 'browser', target: 'es2020' }, label: 'share-codec -> dist/share-codec.js' },
  { opts: { entryPoints: [join(here, 'src/share-worker.ts')], outfile: join(distDir, 'share-worker.js'),
      bundle: true, minify: true, format: 'esm', platform: 'browser', target: 'es2020',
      loader: { '.zdict': 'binary' } },
    label: 'share-worker -> dist/share-worker.js' },
  { opts: fileTypesBuildOpts,     label: 'file-types         -> dist/vendor/file-types.js' },
  { opts: engineBuildOpts,        label: 'engine             -> dist/vendor/engine.min.js' },
  { opts: samplerWorkerBuildOpts, label: 'sampler-worker     -> dist/vendor/sampler-worker.min.js' },
  { opts: codemirrorBuildOpts,    label: 'codemirror         -> dist/vendor/codemirror.min.js' },
  ...(hasCmHighlighter
    ? [{ opts: textmateHighlightBuildOpts, label: 'textmate-highlight -> dist/vendor/textmate-highlight.js' }]
    : []),
  { opts: echartsBuildOpts,       label: 'echarts            -> dist/vendor/echarts.min.js' },
  { opts: viewerBuildOpts,        label: 'viewer             -> dist/vendor/viewer.js' },
];

await writeFile(join(distDir, 'zstd.wasm'), await readZstdWasm(nm));

if (WATCH) {
  const ctxs = await Promise.all(BUNDLES.map(b => esbuild.context(b.opts)));
  await Promise.all(ctxs.map(c => c.rebuild()));
  for (const b of BUNDLES) console.log(`  bundled ${b.label}`);
  await Promise.all(ctxs.map(c => c.watch()));

  // esbuild's context.watch() only re-fires the bundles above.
  // The src/ transpile-or-copy loop and the demo/ tree copy run ONCE
  // at startup, so without these additional fs.watch handlers edits
  // to index.html, style.css, src/*.ts, demo/*.flatppl, etc. would
  // not propagate to dist/ — and the dev server (which serves dist/)
  // would keep showing stale content. We watch src/ non-recursively
  // (src/vendor/ exists but its vendored contents are re-bundled by
  // esbuild's watch context above; transpileOrCopySrcFile skips
  // directories, so a 'vendor' event is a safe no-op) and demo/
  // recursive (it contains the curated .flatppl programs). Both are
  // debounced with a tiny coalescing window because fs.watch can fire
  // multiple events per save (rename + change, editor swap-file
  // pattern, etc.).
  watchDirDebounced(join(here, 'src'), { recursive: false }, (filename) => {
    if (!filename) return;
    transpileOrCopySrcFile(filename).catch((err) => {
      console.error(`  ! src/${filename} rebuild failed:`, err instanceof Error ? err.message : err);
    });
  });
  if (siteDir) watchDirDebounced(siteDir, { recursive: false }, async () => {
    // Overlay changed (a notice edited, a page added to site.json) —
    // re-render the pages and the footer links.
    try {
      await syncSite();
    } catch (err) {
      console.error('  ! site overlay resync failed:', err instanceof Error ? err.message : err);
    }
  });
  watchDirDebounced(join(here, 'demo'), { recursive: true }, async () => {
    // demo/ tree changed — re-sync the whole tree (it's small and
    // hand-curated) and regenerate models.json since the manifest
    // lists every .flatppl file under demo/. `clean: false` skips
    // the rm step so serve.mts's recursive watcher on dist/demo
    // doesn't see its target vanish mid-rebuild. Stale files
    // wouldn't be pruned this way, but the dev workflow doesn't
    // create them often, and a full `npm run build` always starts
    // from a clean slate.
    try {
      await syncDemoTree({ clean: false });
      await generateManifest();
    } catch (err) {
      console.error('  ! demo/ resync failed:', err instanceof Error ? err.message : err);
    }
  });
  console.log('  watching for changes (Ctrl+C to exit)…');
} else {
  // esbuild leaves the share chunks of earlier builds in place; they would
  // be deployed and precached.
  for (const name of await readdir(distDir)) {
    if (/^share-chunk-[A-Z0-9]+\.js$/.test(name)) await rm(join(distDir, name));
  }
  // The engine imports ZIP support only on archive operations. Preserve
  // that split in its classic script and keep the module available offline.
  const zip = await esbuild.build({ entryPoints: ['@zip.js/zip.js'], absWorkingDir: enginePkg,
    bundle: true, minify: true, format: 'esm', target: 'es2020', write: false });
  const bytes = zip.outputFiles[0].contents;
  const name = hashedName('zip.js', contentHash(bytes));
  await removeStaleCopies(vendorDir, 'zip.js');
  await writeFile(join(vendorDir, name), bytes);
  engineBuildOpts.plugins = [{
    name: 'on-demand-zip',
    setup(build) {
      build.onResolve({ filter: /^@zip\.js\/zip\.js$/ }, () => ({ path: './' + name, external: true }));
    },
  }];
  await Promise.all(BUNDLES.map(b => esbuild.build(b.opts)));
  for (const b of BUNDLES) console.log(`  bundled ${b.label}`);
  await bundlePageScripts();
  await writeOfflineCache('vendor/' + name);
}

// ---------------------------------------------------------------------
// Helpers

// Preserve the script order declared in index.html. Collapse the small
// classic host scripts to a single request on one-shot builds only.
// Separate libraries keep their own cache keys and pane.html stays independent.
async function bundlePageScripts() {
  const page = join(distDir, 'index.html');
  const html = await readFile(page, 'utf8');
  const tags = [...html.matchAll(/<script defer src="([^"]+)"><\/script>/g)];
  const start = tags.findIndex(tag => tag[1] === 'vendor/file-types.js');
  const host = tags.slice(start);
  if (start < 0 || !host.some(tag => tag[1] === 'app.js')) throw new Error('Missing Playground entry scripts');
  const sources = await Promise.all(host.map(tag => readFile(join(distDir, tag[1]), 'utf8')));
  const result = await esbuild.transform(sources.join('\n;\n'), {minify:true, target:'es2020', legalComments:'inline'});
  await writeFile(join(distDir, 'app.js'), result.code);
  let pageHtml = html;
  const pane = await readFile(join(distDir, 'pane.html'), 'utf8');
  for (const [tag, path] of host) {
    if (path === 'app.js') continue;
    pageHtml = pageHtml.replace(tag, '');
    // Do not precache a second copy of scripts used only in the main page.
    if (!pane.includes(tag)) {
      await rm(join(distDir, path));
      await removeStaleCopies(distDir, path);
    }
  }
  await writeFile(page, pageHtml);
}

// One-shot builds only: content-hash the page assets, then write the
// service worker that precaches dist/ (build-cache.mts). Watch builds keep
// fixed names for the live-reload loop and register no worker.
async function writeOfflineCache(zip: string) {
  buildFlags.serviceWorker = true;
  await writeBuildFlags();
  const site = siteDir ? await loadSiteConfig(siteDir) : { url: null };
  const renames = await hashAssets({
    distDir,
    configs: ['config.js', 'build-flags.js'],
    assets: [...LIBRARIES.graph, ...LIBRARIES.plot, 'vendor/sampler-worker.min.js'],
    base: site.url ? new URL(site.url).pathname : '/',
  });
  const immutable = new Set([...renames.values(), zip, ...pdfAssets]);
  for (const name of await readdir(distDir)) {
    if (/^share-chunk-[A-Z0-9]+\.js$/.test(name)) immutable.add(name);
  }
  const workerJs = (await esbuild.transform(await readFile(join(here, 'src', 'sw.ts'), 'utf8'), {
    loader: 'ts', target: 'es2020', sourcefile: 'sw.ts',
  })).code;
  // Load the convert and math Wasm and the analysis codec on first use.
  const sw = await writeServiceWorker({ distDir, workerJs, immutable, skip: ['vendor/' + WASM_BIN, 'analysis.js',
    'notebook-worker.js', ...pdfAssets] });
  console.log(`  hashed ${renames.size} assets; wrote dist/sw.js (version ${sw.version}, ${sw.precache.length} precached)`);
}

// Wrap fs.watch with a small per-path debounce. fs.watch on Linux can
// emit two events (rename + change) for a single save; editors that
// swap files via tmp + rename can emit even more. Coalescing into a
// single trailing-edge callback keeps the rebuild log readable and
// avoids racing transpile/copy operations on the same file.
function watchDirDebounced(dir: string, options: { recursive: boolean }, onChange: (filename: string | null) => void) {
  if (!existsSync(dir)) return;
  const timers = new Map<string, NodeJS.Timeout>();
  const DELAY_MS = 40;
  fsWatch(dir, options, (_eventType, filename) => {
    // filename can be null on some platforms; we still dispatch with
    // null so directory-scope handlers (like demo/) re-sync wholesale.
    const key = filename || '';
    const existing = timers.get(key);
    if (existing) clearTimeout(existing);
    timers.set(key, setTimeout(() => {
      timers.delete(key);
      try {
        onChange(filename);
      } catch (err) {
        console.error(`  ! watcher error for ${dir}/${filename}:`, err instanceof Error ? err.message : err);
      }
    }, DELAY_MS));
  });
}

// flatppl-wasm-api artifact provisioning (Convert command + the viewer's
// math pane). The source precedence, the no-magic toolchain stance and the
// FLATPPL_CONVERT=off opt-out live in provision-wasm-api.mts, shared with
// the VS Code extension build so both hosts ship the SAME artifact the same
// way. The page reads the resulting flags from the generated build-flags.js
// (no runtime probe): `convert` and `wasmApiUrl` are produced together with
// the artifact, so the UI never promises a feature the build didn't ship.
async function provisionWasmConvert() {
  const on = await provisionWasmApi({ destDir: vendorDir, repoRoot });
  if (on) buildFlags.numerics = await numericalBuild(repoRoot, join(vendorDir, WASM_BIN));
  await writeConvertFlag(on);
}

// Bake the build-time feature flags into the page (no runtime probe):
// dist/build-flags.js merges { convert, hideTestExamples, footerLinks }
// into __FLATPPL_CONFIG__.
//
//   convert          — whether the convert (pyhf/hs3 → FlatPPL) command is
//                      wired in (set by provisionWasmConvert).
//   hideTestExamples — hide the gallery's "Test cases" folder (demo/ +
//                      test-cases/). On when FLATPPL_HIDE_TEST_EXAMPLES is a
//                      truthy value other than '0'/'off'/'false'; unset by
//                      default so local dev keeps the feature tests visible.
//                      CI (pages.yml) sets it for the public deploy.
//   footerLinks      — [{ label, href }] additions or replacements for the
//                      shared footer, derived from the site overlay's page
//                      list (set by syncSite; empty without an overlay).
//
// The flags accumulate in `buildFlags` (declared up top, before the
// first producer runs); each producer sets its field and rewrites the
// file, so the last write always carries every flag.
async function writeConvertFlag(convertOn: boolean) {
  buildFlags.convert = convertOn;
  // The same artifact carries render_math for the viewer's math pane;
  // the viewer resolves the glue URL against the page and loads it
  // lazily, and leaves the pane unavailable when the field is absent.
  if (convertOn) buildFlags.wasmApiUrl = 'vendor/' + WASM_GLUE;
  else delete buildFlags.wasmApiUrl;
  await writeBuildFlags();
}

async function writeBuildFlags() {
  await writeFile(join(distDir, 'build-flags.js'),
    '// Generated by build.mts — build-time feature flags. Do not edit.\n'
    + 'window.__FLATPPL_CONFIG__ = Object.assign(window.__FLATPPL_CONFIG__ || {}, '
    + JSON.stringify(buildFlags) + ');\n');
}

// Render the site overlay's pages into dist/ and publish their footer
// links through build-flags.js.
async function syncSite() {
  if (!siteDir) {
    buildFlags.footerLinks = [];
    await writeBuildFlags();
    console.log('  site: no overlay (FLATPPL_SITE_DIR unset); shared footer only');
    return;
  }
  buildFlags.footerLinks = await buildSite({ siteDir, distDir, themeDir });
  await writeBuildFlags();
  const n = buildFlags.footerLinks.length;
  console.log(n
    ? `  site: rendered ${n} page(s) from ${siteDir} -> dist/ (${buildFlags.footerLinks.map(l => l.href).join(', ')})`
    : `  site: no pages (no site.json under ${siteDir}); shared footer only`);
}

async function syncGrammars() {
  // Vendor flatppl.tmLanguage.json -> dist/vendor/ (fetched at runtime) and
  // codemirror/textmate-highlight.ts -> src/vendor/ (esbuild entry below).
  // Clean the vendored drop dir so an upstream rename can't leave a stale file
  // that esbuild's pinned entryPoint would keep bundling. Safe: this runs once
  // at startup before any watcher attaches.
  //
  // Source resolution mirrors syncExamples: GRAMMARS_DIR / sibling clone (no
  // tarball, no network), else the pinned GitHub tarball. The tmLanguage JSON
  // is always required (throws if missing). The CM highlighter module is
  // optional; when absent we emit a no-op stub at dist/vendor/textmate-
  // highlight.js so index.html's unconditional <script> never 404s, and
  // return false so the caller skips the (now pointless) esbuild bundle.
  await rm(srcVendorDir, { recursive: true, force: true });
  await mkdir(srcVendorDir, { recursive: true });
  const tmDst = join(vendorDir, 'flatppl.tmLanguage.json');
  const modDst = join(srcVendorDir, 'textmate-highlight.ts');
  const stubDst = join(vendorDir, 'textmate-highlight.js');

  // Resolve `top` — the directory holding textmate/ and codemirror/.
  let top, cleanup = () => {};
  if (existsSync(grammarsSibling)) {
    top = grammarsSibling;
    console.log(`  grammars: using ${process.env.GRAMMARS_DIR ? 'GRAMMARS_DIR' : 'sibling'} at ${grammarsSibling}`);
  } else {
    console.log(`  grammars: fetching pinned ref '${grammarsPin}' from GitHub`);
    ({ topLevel: top, cleanup } = await fetchArchiveTree({ ...grammarsArchive, prefix: 'flatppl-grammars-', log: (m) => console.log('  ' + m) }));
  }

  try {
    const tmSrc = join(top, 'textmate', 'flatppl.tmLanguage.json');
    const modSrc = join(top, 'codemirror', 'textmate-highlight.ts');
    if (!existsSync(tmSrc)) throw new Error(`grammars: required ${tmSrc} not found`);
    await copyFile(tmSrc, tmDst);
    if (existsSync(modSrc)) {
      await copyFile(modSrc, modDst);
      console.log('  grammars: copied tmLanguage + CM highlighter');
      return true;
    }
    await writeFile(stubDst,
      '/* FlatPPL TextMate highlighter unavailable: the grammars source lacks '
      + 'codemirror/textmate-highlight.ts. Editor degrades to plain text + '
      + 'binding overlay. Stub kept so index.html\'s <script> tag does not 404. */\n');
    console.warn('  grammars: CM highlighter (codemirror/textmate-highlight.ts) absent; wrote stub, editor degrades to plain text + binding overlay');
    return false;
  } finally {
    await cleanup();
  }
}

async function generateManifest() {
  const demoFiles     = await listModelFiles(join(distDir, 'demo'));

  // `type` is carried for the gallery (surface routing / future icons +
  // model→representations grouping). The runtime still derives type from
  // the path via surfaces.ts `typeForPath`, so a hand-written manifest
  // without `type` keeps working.
  const entries = [];
  for (const path of demoFiles) {
    entries.push(await manifestEntry('demo/' + path, join(distDir, 'demo', path)));
  }
  entries.push(...exampleManifest.entries);

  const manifest = {
    title: 'FlatPPL examples',
    collections: exampleManifest.collections,
    entries: entries,
  };
  await writeFile(
    join(distDir, 'models.json'),
    JSON.stringify(manifest, null, 2) + '\n'
  );
  console.log(`  wrote dist/models.json (${entries.length} entries: ${demoFiles.length} demo, ${exampleManifest.entries.length} examples)`);
}
