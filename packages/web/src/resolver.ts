// @flatppl/web — async resolver for .flatppl sources.
//
// `resolveBundle(primaryPath)` fetches the primary `.flatppl` file and
// then recursively walks its `load_module("dep")` dependencies (spec §04
// Module composition), pre-fetching every transitive `.flatppl` source
// into a bundle:
//   { primaryPath, primaryUrl, primarySource, sources: { [resolvedPath]: text } }
// The engine pipeline stays synchronous; this resolver does the async I/O
// (the host's job). Dependency paths resolve relative to their importer
// via the engine's `moduleResolve.resolveModulePath`, keyed by the same
// resolved path the engine's bundle compiler expects.
//
// Source resolution is three-tier per file (ephemeral in-memory → user
// store → network fetch), so a user-overridden module never falls through
// to its read-only origin. A missing/broken dependency is left out of the
// bundle (not fatal) — the engine then surfaces the precise "module source
// not found" diagnostic at the `load_module` call. A network error on the
// PRIMARY still rejects (nothing to show).
//
// Lives on globalThis as window.FlatPPLWebResolver. Plain global is
// the simplest pattern for an IIFE-free build pipeline (no bundler,
// no module loader); when complexity warrants, this becomes an ES
// module.

'use strict';

(function (globalScope: any) {
  // URL → fetched text. Conservative cache: never expires within a
  // session (the user reloads the page if they edit a file on disk).
  // The browser's HTTP cache backs this for cross-page reuse.
  const sourceCache = new Map();
  const runFiles = new Map<string, Uint8Array>();
  const trustedUrls = new Set<string>();
  const imageDecisions = new Map<string, boolean>();
  // The host seeds this with the selected manifest entry. Shared links have
  // no published files and can only read their in-memory archive.
  const embedFiles = globalScope.__FLATPPL_CONFIG__?.embed ? new Set<string>() : undefined;

  function canonicalUrl(url: string): string {
    const parsed = new URL(url, document.baseURI);
    const packaged = globalScope.FlatPPLDesktop && parsed.href.startsWith('flatppl://app/');
    if (!packaged && !/^https?:$/.test(parsed.protocol)) throw new Error('Browser sources require an http or https URL');
    parsed.hash = '';
    return parsed.href;
  }

  /** Spec §04 Remote file caching: approve an external URL before fetching.
   *  Browser trust markers use localStorage, with a session fallback when
   *  storage is unavailable. Same-origin gallery assets need no prompt. */
  async function approveSource(url: string) {
    const parsed = new URL(url, document.baseURI);
    if (!/^https?:$/.test(parsed.protocol)
        || parsed.origin === new URL(document.baseURI).origin) return;
    const key = canonicalUrl(url);
    if (trustedUrls.has(key)) return;
    if (embedFiles) {
      if (!await globalScope.__FLATPPL_CONFIG__.approveEmbed('Load this remote model input?\n' + key, 'Load resource')) {
        throw new Error('Remote module not trusted: ' + key);
      }
      trustedUrls.add(key);
      return;
    }
    const storageKey = 'flatppl-web:trusted-url:' + key;
    let trusted = false;
    try { trusted = globalScope.localStorage.getItem(storageKey) === '1'; } catch (_) {}
    if (!trusted) {
      if (typeof globalScope.confirm !== 'function'
          || !globalScope.confirm('FlatPPL: fetch and trust the remote module?\n' + key)) {
        throw new Error('Remote module not trusted: ' + key);
      }
      try { globalScope.localStorage.setItem(storageKey, '1'); } catch (_) {}
    }
    trustedUrls.add(key);
  }

  /** Native images need no CORS permission. Ask before assigning their src,
   *  including the fact that the browser may follow redirects to other hosts. */
  function approveImage(url: string): boolean {
    if (embedFiles) return false;
    const key = canonicalUrl(url);
    if (!imageDecisions.has(key)) imageDecisions.set(key, !!globalScope.confirm?.(
      'Load this document image? The server and any redirect destinations will receive a request.\n' + key));
    return imageDecisions.get(key)!;
  }

  /**
   * Fetch a single .flatppl source by URL.
   * Returns the text on success; throws on network/HTTP error.
   * Cached on first success.
   */
  async function fetchBytes(url: string, byteLimit?: number): Promise<Uint8Array> {
    url = canonicalUrl(url);
    const limits = globalScope.FlatPPLEngine?.DEFAULT_LIMITS;
    const maxBytes = byteLimit ?? (/\.zip(?:[?#]|$)/i.test(url) ? (limits?.maxArchiveBytes ?? 64 * 1024 ** 2)
      : (limits?.maxMemberBytes ?? 128 * 1024 ** 2));
    if (sourceCache.has(url)) {
      const bytes = sourceCache.get(url);
      if (bytes.byteLength > maxBytes) throw new Error('File exceeds the browser size limit: ' + url);
      return bytes;
    }
    await approveSource(url);

    let response;
    try {
      // Browsers hide redirect destinations in manual mode. Refuse redirects
      // rather than fetch a hop whose scheme and trust cannot be checked.
      response = await fetch(url, { redirect: 'error' });
    } catch (e: any) {
      throw new Error('Network error fetching ' + url + ': ' + (e && e.message || e));
    }
    if (!response.ok) {
      throw new Error(response.status + ' ' + response.statusText + ' at ' + url);
    }
    const reader = response.body?.getReader();
    const chunks: Uint8Array[] = [];
    let size = 0;
    if (reader) {
      try {
        for (;;) {
          const { value, done } = await reader.read();
          if (done) break;
          size += value.byteLength;
          if (size > maxBytes) throw new Error('File exceeds the browser size limit: ' + url);
          chunks.push(value);
        }
      } catch (error) {
        await reader.cancel().catch(() => {});
        throw error;
      } finally { reader.releaseLock(); }
    }
    const bytes = new Uint8Array(size);
    let offset = 0;
    for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.byteLength; }
    sourceCache.set(url, bytes);
    return bytes;
  }

  /**
   * Resolve one `.flatppl` source by path through the three-tier order
   * (ephemeral in-memory → user store → network fetch). Returns
   * `{ source, url }` (url is the path itself for in-memory tiers).
   * Throws on a network/HTTP error.
   */
  async function readBytes(path: string, drafts: Record<string, string> = {}, byteLimit?: number): Promise<Uint8Array | null> {
    const bundles = globalScope.FlatPPLWebBundles;
    if (embedFiles && !embedFiles.has(path) && !bundles?.has(path)) {
      throw new Error('File is outside this embed: ' + path);
    }
    const display = bundles?.displayPath(path) || path;
    const draft = bundles?.draftFor ? await bundles.draftFor(path, drafts) : drafts[display];
    if (draft !== undefined) return new TextEncoder().encode(draft);
    if (path.startsWith('run/')) {
      const file = runFiles.get(path);
      if (!file) throw new Error('Open the run folder first.');
      return file;
    }
    if (globalScope.FlatPPLDesktop && path.startsWith('disk/')) {
      const file = await globalScope.FlatPPLDesktop.read(path);
      return new Uint8Array(file.data);
    }
    if (bundles?.has(path)) return bundles.read(path);
    if (bundles?.local?.has(path)) {
      const bytes = bundles.local.read(path);
      if (!bytes) throw new Error('File is not available: ' + path);
      return bytes;
    }
    const eph = globalScope.FlatPPLWebEphemeral;
    if (eph?.has(path)) return new TextEncoder().encode(eph.get(path));
    const userStore = globalScope.FlatPPLWebUserStore;
    if (userStore?.has(path)) return new TextEncoder().encode(userStore.getSource(path));
    if (path.startsWith('flatppl-zip:')) return null;
    if (/^(?:new\/|user\/)/.test(path)) throw new Error('File is not available: ' + display);
    // An absolute http(s) URL dependency uses browser trust markers and the
    // HTTP/session caches. The shared on-disk cache is a Node-host concern.
    if (/^https?:\/\//i.test(path)) {
      return fetchBytes(path, byteLimit);
    }
    const url = new URL(path, document.baseURI).href;
    return fetchBytes(url, byteLimit);
  }

  /** Only the original example can discover inputs. Resolve local paths
   * within its published collection. External modules need frame consent. */
  function exampleInput(primary: string, dep: string) {
    if (dep.startsWith('flatppl-zip:')) return null; // Engine reads the imported ZIP.
    const root = primary.slice(0, primary.indexOf('/') + 1);
    const url = new URL(dep, document.baseURI);
    if (url.origin === new URL(document.baseURI).origin &&
        (!dep.startsWith(root) || /[\\%?#]/.test(dep) || !url.href.startsWith(new URL(root, document.baseURI).href))) {
      throw new Error('File is outside this example: ' + dep);
    }
    if (/\.html?$/i.test(decodeURIComponent(url.pathname))) throw new Error('Invalid model input: ' + dep);
    return fetchBytes(url.href);
  }

  /**
   * Resolve a primary FlatPPL source by path AND every transitive
   * `.flatppl` dependency it loads via `load_module(...)` (spec §04).
   * Returns `{ primaryPath, primaryUrl, primarySource, sources }` where
   * `sources` maps each dependency's RESOLVED path to its text — the
   * canonical key the engine's bundle compiler expects.
   */
  async function resolveBundle(primaryPath: string, sourceOverride?: string | null,
      options: { drafts?: Record<string, string>; strict?: boolean; onSource?: (source: string) => void } = {}) {
    const drafts = { ...options.drafts };
    if (typeof sourceOverride === 'string') drafts[primaryPath] = sourceOverride;
    const disk = globalScope.FlatPPLDesktop && primaryPath.startsWith('disk/') && drafts[primaryPath] === undefined
      ? await globalScope.FlatPPLDesktop.read(primaryPath) : null;
    const bytes = disk ? new Uint8Array(disk.data) : await readBytes(primaryPath, drafts);
    if (!bytes) throw new Error('File is not available: ' + primaryPath);
    const path = globalScope.FlatPPLWebBundles?.canonical(primaryPath) || primaryPath;
    const FE = globalScope.FlatPPLEngine;
    const limits = globalScope.FlatPPLWebBundles?.limits?.(primaryPath);
    const fileType = globalScope.FlatPPLFileTypes?.typeForPath(primaryPath);
    if (FE?.resolveBundleBytes && (!fileType || fileType === 'flatppl' || /\.zip$/i.test(path))) {
      // Expose the initial document before dependency discovery parses it.
      if (options.onSource && fileType === 'flatppl') {
        options.onSource(new TextDecoder('utf-8', { fatal: true }).decode(bytes));
      }
      const discover = embedFiles && embedFiles.has(primaryPath) && !Object.keys(drafts).length;
      const graph = await FE.resolveBundleBytes(path, bytes,
        (dep: string) => discover ? exampleInput(primaryPath, dep) : readBytes(dep, drafts, limits?.maxMemberBytes),
        { strict: !!options.strict, limits,
          preview: !!globalScope.FlatPPLWebBundles?.previewFolders?.has(globalScope.FlatPPLWebBundles.folder(primaryPath)) });
      if (discover) for (const id of Object.keys(graph.files)) embedFiles.add(id);
      return { ...graph, primaryUrl: path, diskVersion: disk?.version };
    }
    let source: string, binary = false;
    try {
      source = new TextDecoder('utf-8', { fatal: true }).decode(bytes);
      if (source.includes('\0')) throw new Error('binary');
    } catch (_) {
      binary = true;
      source = 'Binary file · ' + bytes.byteLength.toLocaleString() + ' bytes\n\n'
        + Array.from(bytes.subarray(0, 256), byte => byte.toString(16).padStart(2, '0')).join(' ')
        + (bytes.length > 256 ? '\n…' : '');
    }
    return { primaryPath: path, primaryUrl: path, primarySource: source, binary, diskVersion: disk?.version,
      sources: Object.create(null), files: { [path]: bytes }, resolutions: Object.create(null) };
  }

  /** Resolve the unfiltered folder, including imports and data outside its tree.
   * Keep sibling names stable so two models can still edit the same input. */
  async function folderFiles(key: string, paths: string[], drafts: Record<string, string>) {
    // A local download is a copy of the folder as it stands. Unfinished
    // models and missing dependencies must not prevent a backup.
    const local = globalScope.FlatPPLWebBundles?.local?.has(key);
    const members: Record<string, string> = Object.create(null);
    const graph = { files: Object.create(null), sources: Object.create(null), resolutions: Object.create(null) };
    for (const path of paths) {
      const name = path.startsWith(key + '/') ? path.slice(key.length + 1) : path;
      if (!local && /\.flatppl$/i.test(path)) {
        const part = await resolveBundle(path, undefined, { drafts, strict: true });
        Object.assign(graph.files, part.files);
        Object.assign(graph.sources, part.sources);
        Object.assign(graph.resolutions, part.resolutions);
        members[part.primaryPath] = name;
      } else {
        const id = globalScope.FlatPPLWebBundles.canonical(path);
        const bytes = await readBytes(path, drafts);
        if (!bytes) throw new Error('File is not available: ' + path);
        graph.files[id] = bytes;
        members[id] = name;
      }
    }
    return globalScope.FlatPPLEngine.bundleFiles(graph, members);
  }

  /** A single analysis uses the same layout as a folder, with only the files
   * it reads. Preserve relative names where they already fit under the model. */
  function modelFiles(path: string, graph: any) {
    const name = path.slice(path.lastIndexOf('/') + 1);
    const members: Record<string, string> = { [graph.primaryPath]: name };
    const root = path.slice(0, path.lastIndexOf('/') + 1);
    if (root && !globalScope.FlatPPLWebBundles.has(path)) {
      for (const id of Object.keys(graph.files)) if (id.startsWith(root)) members[id] = id.slice(root.length);
    }
    return globalScope.FlatPPLEngine.bundleFiles(graph, members);
  }

  /** Only a ZIP download needs an entry module. Browser folders do not. */
  async function folderArchive(files: Record<string, Uint8Array>, selected: string) {
    const models = Object.keys(files).filter(name => /\.flatppl$/i.test(name));
    const entry = models.includes(selected) ? selected : models[0];
    const contents = { ...files };
    const symlinks = [];
    if (!contents['main.flatppl'] && entry) {
      contents['main.flatppl'] = new TextEncoder().encode(entry);
      symlinks.push('main.flatppl');
    }
    return globalScope.FlatPPLEngine.writeArchive(contents, { compression: 'deflate', symlinks });
  }

  /**
   * Drop the cached text for a path/URL so the next resolveBundle
   * re-fetches. Useful when something on the host signals that a
   * file has changed (e.g. a future "reload" button).
   */
  function invalidate(pathOrUrl: any) {
    let url;
    try { url = canonicalUrl(pathOrUrl); }
    catch (_) { url = pathOrUrl; }
    sourceCache.delete(url);
  }

  globalScope.FlatPPLWebResolver = {
    runFiles, embedFiles,
    resolveBundle: resolveBundle,
    folderArchive, folderFiles, modelFiles,
    readBytes: readBytes,
    invalidate: invalidate,
    approveImage: approveImage,
  };
})(typeof window !== 'undefined' ? window : globalThis);
