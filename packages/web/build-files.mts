// @flatppl/web — static corpus publication. The sibling checkout and archive
// share one catalog, copy, and manifest path. File helpers also serve demo,
// grammar, and theme assets in build.mts.

import { copyFile, mkdir, readdir, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { fetchArchiveTree, type Archive, type Fetch } from './scripts/github-download.mts';
import { DATA_EXTENSIONS, MODEL_EXTENSIONS, isCollectionPath, normalizeCollections, typeForPath } from './src/file-types.mts';

/** Include the source path in malformed JSON diagnostics as well as I/O errors. */
async function readJson(path: string) {
  try { return JSON.parse(await readFile(path, 'utf8')); }
  catch (error) { throw new Error(`${path}: ${error instanceof Error ? error.message : error}`); }
}

/** Publish only catalog roots, after validating the whole catalog. Full builds
 * prune previously published roots too, so a removed collection cannot survive
 * in a reused dist. Watch startup preserves directories held by serve.mts. */
export async function syncExampleCollections({
  siblingDir, archive, distDir, learnDir, clean = true, log = console.log, fetchImpl = globalThis.fetch, env = process.env,
}: {
  siblingDir: string; archive: Archive; distDir: string; learnDir?: string; clean?: boolean;
  log?: (message: string) => void; fetchImpl?: Fetch; env?: NodeJS.ProcessEnv;
}) {
  let sourceDir = siblingDir;
  let cleanup = async () => {};
  if (existsSync(siblingDir)) {
    log(`  examples: using sibling clone at ${siblingDir}`);
  } else {
    log(`  examples: fetching ${archive.owner}/${archive.repo}@${archive.ref} from GitHub`);
    ({ topLevel: sourceDir, cleanup } = await fetchArchiveTree({ ...archive, prefix: 'flatppl-examples-', fetchImpl, env, log }));
  }
  try {
    const catalog = join(sourceDir, 'collections.json');
    const declared = await readJson(catalog);
    const collections = normalizeCollections(learnDir && Array.isArray(declared)
      ? [...declared, { path: 'learn', title: 'Cheatsheets', exclude: ['NOTICE.md'] }] : declared, catalog);
    const source = (root: string) => learnDir && root === 'learn' ? learnDir : join(sourceDir, root);
    for (const { path } of collections) {
      const directory = source(path);
      if (!existsSync(directory) || !(await stat(directory)).isDirectory()) {
        throw new Error(`${catalog}: collection ${path}: directory not found at ${directory}`);
      }
    }
    const ownershipPath = join(distDir, '.example-roots.json');
    let oldRoots;
    if (existsSync(ownershipPath)) {
      oldRoots = await readJson(ownershipPath);
      if (!Array.isArray(oldRoots) || !oldRoots.every(isCollectionPath)) {
        throw new Error(`${ownershipPath}: invalid collection output paths`);
      }
    } else {
      const manifestPath = join(distDir, 'models.json');
      const previous = existsSync(manifestPath) ? await readJson(manifestPath) : {};
      // Validate old paths before deleting anything. Minimal manifests predate
      // collection metadata and only owned the examples/ output directory.
      oldRoots = previous.collections === undefined ? ['examples']
        : normalizeCollections(previous.collections, manifestPath).map(entry => entry.path);
    }
    const roots = collections.map(entry => entry.path);
    const owned = new Set([...oldRoots, ...roots]);
    await mkdir(distDir, { recursive: true });
    // Keep output ownership separate from the visible manifest: watch startup
    // rewrites models.json without pruning directories. Record intended roots
    // before copying too, so a failed copy cannot leave an untracked output.
    await writeFile(ownershipPath, JSON.stringify([...owned]));
    if (clean) {
      for (const path of owned) await rm(join(distDir, path), { recursive: true, force: true });
    }
    const entries = [];
    for (const { path: root, exclude = [] } of collections) {
      const destination = join(distDir, root);
      if (learnDir && root === 'learn') {
        // The cheatsheets also ship Python drivers and CLI fixtures. Only the
        // FlatPPL programs belong in the Playground, with their notices.
        await mkdir(destination, { recursive: true });
        for (const file of await readdir(learnDir)) {
          if (file.endsWith('.flatppl') || file === 'LICENSE.txt' || file === 'NOTICE.md') {
            await copyFile(join(learnDir, file), join(destination, file));
          }
        }
      } else {
        await copyDirRecursive(source(root), destination);
      }
      for (const file of await listModelFiles(destination)) {
        if (exclude.includes(file)) continue;
        const path = root + '/' + file;
        entries.push(await manifestEntry(path, join(destination, file)));
      }
    }
    if (clean) await writeFile(ownershipPath, JSON.stringify(roots));
    return { collections, entries };
  } finally {
    await cleanup();
  }
}

/** One gallery row. A model carries its module doc line, so the file list
 * can show it without fetching every model. */
export async function manifestEntry(path: string, file: string) {
  const entry: { path: string; title: string; type: ReturnType<typeof typeForPath>; doc?: string } = { path, title: path.slice(path.lastIndexOf('/') + 1), type: typeForPath(path) };
  if (entry.type === 'flatppl') {
    const doc = moduleDocLine(await readFile(file, 'utf8'));
    if (doc) entry.doc = doc;
  }
  return entry;
}

/** The first line of the module documentation: the doc-comment attached to
 * the `flatppl_compat` binding (spec 04, "Module-level documentation"). A
 * Markdown heading marker is dropped. Returns null when there is none. */
export function moduleDocLine(text: string) {
  const lines = text.split(/\r?\n/);
  let doc = null;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (/^%%%(md|typ)?$/.test(line)) {
      const end = lines.findIndex((l, j) => j > i && l.trim() === '%%%');
      if (end < 0) return null;
      doc = lines.slice(i + 1, end);
      i = end;
    } else if (line.startsWith('%')) {
      doc = [line.replace(/^%(md|typ)?/, '')];
    } else if (/^flatppl_compat\s*=/.test(line)) {
      const first = (doc || []).map(l => l.trim()).find(Boolean);
      return first ? first.replace(/^#+\s+/, '') : null;
    } else if (line !== '' && line !== ';' && !line.startsWith('#')) {
      doc = null;
    }
  }
  return null;
}

/** Keep support assets at their source-relative paths alongside model files. */
export async function copyDirRecursive(srcDir: string, dstDir: string) {
  if (!existsSync(srcDir)) return;
  await mkdir(dstDir, { recursive: true });
  const entries = await readdir(srcDir, { withFileTypes: true });
  for (const ent of entries) {
    const src = join(srcDir, ent.name);
    const dst = join(dstDir, ent.name);
    if (ent.isDirectory()) {
      await copyDirRecursive(src, dst);
    } else {
      await copyFile(src, dst);
    }
  }
}

/** Recursively list models, documents and data under rootDir, sorted
    alphabetically. Paths are relative to rootDir (forward slashes).
    Other support assets are copied but have no inspectable surface. */
export async function listModelFiles(rootDir: string) {
  const out: string[] = [];
  const extensions = [...MODEL_EXTENSIONS, ...DATA_EXTENSIONS];
  async function walk(dir: string, prefix: string) {
    if (!existsSync(dir)) return;
    const entries = await readdir(dir, { withFileTypes: true });
    for (const ent of entries) {
      const childRelPath = prefix ? prefix + '/' + ent.name : ent.name;
      if (ent.isDirectory()) {
        await walk(join(dir, ent.name), childRelPath);
      } else if (ent.isFile()
          && extensions.some((e) => ent.name.toLowerCase().endsWith(e))) {
        out.push(childRelPath);
      }
    }
  }
  await walk(rootDir, '');
  out.sort();
  return out;
}
