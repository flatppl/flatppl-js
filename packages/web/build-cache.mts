// @flatppl/web — content-hashed asset names and the service worker.
//
// GitHub Pages sends `cache-control: max-age=600` for every file and the
// header cannot change. So a one-shot build renames each script and
// stylesheet the pages load to `<name>.<hash>.<ext>` and rewrites every
// reference, and the service worker serves those names cache-first. The
// pages, the data and the models stay under fixed names and go
// network-first, so a deploy reaches the user on the next load and the
// last copy serves offline.

import { createHash } from 'node:crypto';
import { readdir, readFile, rename, unlink, writeFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { basename, dirname, extname, join, relative, sep } from 'node:path';

const HASH_LENGTH = 10;

export function contentHash(bytes: string | Uint8Array) {
  return createHash('sha256').update(bytes).digest('hex').slice(0, HASH_LENGTH);
}

/** `vendor/engine.min.js` → `vendor/engine.min.<hash>.js`. */
export function hashedName(path: string, hash: string) {
  const ext = extname(path);
  return path.slice(0, path.length - ext.length) + '.' + hash + ext;
}

function escapeRegExp(s: string) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

/** A quoted reference to `path`: relative, `./`-relative or rooted at the
    deployment's path (404.html). */
export function referencePattern(path: string) {
  return new RegExp(`(?<=["'](?:[^"'\\s]*/)?)${escapeRegExp(path)}(?=["'])`, 'g');
}

export function rewriteReferences(text: string, renames: ReadonlyMap<string, string>) {
  for (const [from, to] of renames) text = text.replace(referencePattern(from), to);
  return text;
}

/** Local script and stylesheet references of an HTML page, relative to
    the dist root. `base` is the deployment path a page may root them at. */
export function pageAssets(html: string, base = '/') {
  const out = new Set<string>();
  const tags = html.match(/<script\b[^>]*\bsrc="[^"]+"[^>]*>|<link\b[^>]*\brel="stylesheet"[^>]*>/g) || [];
  for (const tag of tags) {
    const m = tag.match(/\b(?:src|href)="([^"]+)"/);
    if (!m) continue;
    let ref = m[1];
    if (/^(?:[a-z]+:|\/\/)/i.test(ref)) continue;
    if (ref.startsWith(base)) ref = ref.slice(base.length);
    else if (ref.startsWith('./')) ref = ref.slice(2);
    out.add(ref);
  }
  return out;
}

async function listFiles(dir: string, root = dir): Promise<string[]> {
  const out = [];
  for (const ent of await readdir(dir, { withFileTypes: true })) {
    if (ent.name.startsWith('.')) continue;
    const p = join(dir, ent.name);
    if (ent.isDirectory()) out.push(...await listFiles(p, root));
    else if (ent.isFile()) out.push(relative(root, p).split(sep).join('/'));
  }
  return out;
}

/** Remove copies a previous build hashed, so they are neither deployed
    nor precached. */
export async function removeStaleCopies(distDir: string, path: string) {
  const dir = join(distDir, dirname(path));
  const ext = extname(path);
  const stem = basename(path, ext);
  const stale = new RegExp(`^${escapeRegExp(stem)}\\.[0-9a-f]{${HASH_LENGTH}}${escapeRegExp(ext)}$`);
  for (const name of await readdir(dir)) {
    if (stale.test(name)) await unlink(join(dir, name));
  }
}

async function hashFile(distDir: string, path: string) {
  await removeStaleCopies(distDir, path);
  const to = hashedName(path, contentHash(await readFile(join(distDir, path))));
  await rename(join(distDir, path), join(distDir, to));
  return to;
}

/**
 * Hash the scripts and stylesheets of every top-level page, the extra
 * `assets` (files the config names, such as on-demand libraries), and
 * the `configs` that name them. Configs are rewritten first, then hashed;
 * pages are rewritten last. Throws if any quoted reference to an old
 * name survives in a page, script or stylesheet.
 */
export async function hashAssets({ distDir, configs, assets, base = '/' }: {
  distDir: string; configs: string[]; assets: string[]; base?: string;
}) {
  const pages = (await readdir(distDir)).filter((n) => n.endsWith('.html'));
  const leaves = new Set(assets);
  for (const page of pages) {
    for (const ref of pageAssets(await readFile(join(distDir, page), 'utf8'), base)) leaves.add(ref);
  }
  for (const c of configs) leaves.delete(c);
  for (const p of leaves) {
    if (!existsSync(join(distDir, p))) throw new Error(`hash: ${p} is referenced but not built`);
  }
  const renames = new Map<string, string>();
  for (const p of leaves) renames.set(p, await hashFile(distDir, p));
  for (const c of configs) {
    const file = join(distDir, c);
    await writeFile(file, rewriteReferences(await readFile(file, 'utf8'), renames));
  }
  for (const c of configs) renames.set(c, await hashFile(distDir, c));
  for (const page of pages) {
    const file = join(distDir, page);
    await writeFile(file, rewriteReferences(await readFile(file, 'utf8'), renames));
  }
  // sw.js is regenerated after hashing. Any existing manifest belongs to the previous build.
  const text = (await listFiles(distDir)).filter((p) => p !== 'sw.js' && /\.(?:html|js|css)$/.test(p));
  for (const p of text) {
    const body = await readFile(join(distDir, p), 'utf8');
    for (const from of renames.keys()) {
      if (referencePattern(from).test(body)) throw new Error(`hash: ${p} still references ${from}`);
    }
  }
  return renames;
}

/**
 * Write dist/sw.js: the worker source with its manifest. `precache` holds
 * every file except `skip` (fetched on demand and cached on first use);
 * `immutable` holds the content-hashed names. The version covers every
 * precached byte, so any change installs a new worker.
 */
export async function writeServiceWorker({ distDir, workerJs, immutable, skip = [] }: {
  distDir: string; workerJs: string; immutable: ReadonlySet<string>; skip?: string[];
}) {
  const files = (await listFiles(distDir)).filter((p) => p !== 'sw.js' && !skip.includes(p)).sort();
  const version = createHash('sha256');
  for (const p of files) version.update(p + '\0').update(await readFile(join(distDir, p)));
  const manifest = {
    version: version.digest('hex').slice(0, HASH_LENGTH),
    precache: ['./', ...files],
    immutable: files.filter((p) => immutable.has(p)),
  };
  await writeFile(join(distDir, 'sw.js'),
    '// Generated by build.mts from src/sw.ts. Do not edit.\n'
    + 'const SW_MANIFEST = ' + JSON.stringify(manifest) + ';\n' + workerJs);
  return manifest;
}
