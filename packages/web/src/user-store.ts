// @flatppl/web — persistent store for user files.
//
// Companion to FlatPPLWebEphemeral: where the ephemeral store keeps
// session-only buffers (in-memory, lost on reload), this store
// holds FlatPPL files the user has explicitly saved — either by
// editing a read-only example/test-case under a fresh name, or by
// creating a new file and saving it, or by uploading a file. All
// entries live under the conceptual `user/` folder in the sidebar
// and are independent of any read-only origin. The on-disk schema
// keeps a nullable `parent` field for forward-compatibility but
// no current caller writes a non-null value.
//
// Backing storage is `localStorage`. Each entry is one key/value
// pair; an index key lists every entry path in insertion order so
// the sidebar can render them stably. Schema:
//
//   flatppl-web:user-files         → JSON array of paths
//                                    ['user/foo.flatppl', 'user/bar.flatppl', ...]
//   flatppl-web:user-file:<path>   → JSON {
//                                      source:     string,
//                                      parent:     string | null,  // forked-from path or null
//                                      modifiedAt: ISO string,
//                                      version:    1
//                                    }
//
// The `version` field reserves room for future schema migrations
// without touching every key on read.
//
// localStorage can fail in two ways we care about:
//   1. Private-browsing modes that throw on write (Safari ≤ 11,
//      some embedded WebViews).
//   2. Quota exceeded (5–10 MB depending on browser). Source files
//      are KB-scale, but a math export — an HTML page with a data
//      appendix — can reach a few hundred kB, so a full store is
//      reachable.
// Every read and write is wrapped in try/catch so a failure
// degrades gracefully — the store stays usable for the rest of
// the session via an in-memory fallback. `save` and `updateSource`
// report whether the entry reached localStorage. Pending entries
// stay distinct from the last saved copy for warnings and Revert.
//
// Lives on globalThis as window.FlatPPLWebUserStore.

'use strict';

(function (globalScope: any) {
  const STORAGE_VERSION = 1;
  const INDEX_KEY        = 'flatppl-web:user-files';
  const ENTRY_KEY_PREFIX = 'flatppl-web:user-file:';
  /** Prefix that marks a path as belonging to the user folder.
   *  Paths in this store start with `user/`. The URL hash and the
   *  router round-trip the full path, so callers usually deal with
   *  the prefixed form throughout. */
  const USER_PREFIX = 'user/';

  type Entry = {
    source: string;
    parent: string | null;
    modifiedAt: string;
  };

  // In-memory mirror of localStorage state. Two roles:
  //   - Read fast path (parsing JSON on every render would be wasteful).
  //   - Fallback for environments where localStorage is unavailable
  //     or throws — the store still works for the session.
  const entries  = new Map<string, Entry>();
  const savedEntries = new Map<string, Entry>();
  let   pathOrder: string[] = [];
  const listeners = new Set<() => void>();

  function emit() {
    listeners.forEach(function (fn) {
      try { fn(); }
      catch (e) { console.error('[FlatPPLWebUserStore] listener threw:', e); }
    });
  }

  function lsAvailable(): boolean {
    if (globalScope.__FLATPPL_CONFIG__?.embed) return false;
    try {
      return typeof globalScope.localStorage !== 'undefined'
        && globalScope.localStorage !== null;
    } catch (_) { return false; }
  }

  function lsGetItem(k: string): string | null {
    try { return lsAvailable() ? globalScope.localStorage.getItem(k) : null; }
    catch (_) { return null; }
  }

  function lsSetItem(k: string, v: string): boolean {
    if (!lsAvailable()) return false;
    try { globalScope.localStorage.setItem(k, v); return true; }
    catch (_) { return false; }
  }

  function lsRemoveItem(k: string) {
    if (!lsAvailable()) return;
    try { globalScope.localStorage.removeItem(k); }
    catch (_) {}
  }

  function readIndex(): string[] {
    const raw = lsGetItem(INDEX_KEY);
    if (!raw) return [];
    try {
      const parsed = JSON.parse(raw);
      if (!Array.isArray(parsed)) return [];
      return parsed.filter(function (x: any) { return typeof x === 'string'; });
    } catch (_) { return []; }
  }

  function writeIndex(arr: string[]): boolean {
    return lsSetItem(INDEX_KEY, JSON.stringify(arr));
  }

  function readEntry(path: string): Entry | null {
    const raw = lsGetItem(ENTRY_KEY_PREFIX + path);
    if (!raw) return null;
    try {
      const obj = JSON.parse(raw);
      if (!obj || typeof obj.source !== 'string') return null;
      return {
        source:     obj.source,
        parent:     typeof obj.parent === 'string' ? obj.parent : null,
        modifiedAt: typeof obj.modifiedAt === 'string' ? obj.modifiedAt : new Date(0).toISOString(),
      };
    } catch (_) { return null; }
  }

  function writeEntry(path: string, entry: Entry): boolean {
    return lsSetItem(ENTRY_KEY_PREFIX + path, JSON.stringify({
      source:     entry.source,
      parent:     entry.parent,
      modifiedAt: entry.modifiedAt,
      version:    STORAGE_VERSION,
    }));
  }

  // Boot: replay every entry from localStorage into the in-memory
  // mirror. Path order is taken from the index key; entries whose
  // body is missing or unparseable get dropped silently (the index
  // is repaired by the next save).
  function loadFromStorage() {
    entries.clear();
    savedEntries.clear();
    pathOrder = [];
    const ix = readIndex();
    const repaired: string[] = [];
    for (let i = 0; i < ix.length; i++) {
      const p = ix[i];
      const e = readEntry(p);
      if (e) {
        entries.set(p, e);
        savedEntries.set(p, e);
        pathOrder.push(p);
        repaired.push(p);
      }
    }
    if (repaired.length !== ix.length) writeIndex(repaired);
  }

  /** True iff `path` is in the user store. */
  function has(path: string): boolean { return entries.has(path); }

  /** True when the current entry is the last durable copy. */
  function isPersisted(path: string): boolean {
    return entries.has(path) && entries.get(path) === savedEntries.get(path);
  }

  /** Pending saves need an unload warning even when another file is open. */
  function hasUnpersisted(): boolean {
    for (const path of pathOrder) {
      if (!isPersisted(path)) return true;
    }
    return false;
  }

  /** Full entry record, or null. Use `getSource` when you only
   *  need the text. */
  function get(path: string): Entry | null {
    return entries.has(path) ? Object.assign({}, entries.get(path)!) : null;
  }

  /** Source text of `path`, or null. Resolver-facing convenience. */
  function getSource(path: string): string | null {
    const e = entries.get(path);
    return e ? e.source : null;
  }

  /** Snapshot of every entry, in insertion (= sidebar render) order. */
  function list() {
    return pathOrder.map(function (p) {
      const e = entries.get(p)!;
      return { path: p, source: e.source, parent: e.parent, modifiedAt: e.modifiedAt };
    });
  }

  /** Keep failed drafts out of the durable index. Write the index first:
   *  failure then leaves an existing file's last saved body untouched.
   *  A failed body write rolls the index back and leaves the draft in memory. */
  function persist(path: string, entry: Entry): boolean {
    const nextOrder = pathOrder.filter(function (p) { return p === path || savedEntries.has(p); });
    if (!writeIndex(nextOrder)) return false;
    if (!writeEntry(path, entry)) {
      writeIndex(pathOrder.filter(function (p) { return savedEntries.has(p); }));
      return false;
    }
    savedEntries.set(path, entry);
    return true;
  }

  /** Persist `path` ← `source`. `opts.parent` records the read-only
   *  path this was forked from, for the sidebar's "from examples/X"
   *  affordance and the "Reset to original" action. Pass `null` for
   *  fresh user-created files. Returns whether the entry and index
   *  reached localStorage; false retains the new source in memory
   *  without replacing its last durable copy. */
  function save(path: string, source: string, opts?: { parent?: string | null }): boolean {
    if (path.indexOf(USER_PREFIX) !== 0) {
      throw new Error('FlatPPLWebUserStore.save: path must start with "user/", got: ' + path);
    }
    const parent = opts && typeof opts.parent === 'string' ? opts.parent : null;
    const entry: Entry = {
      source: source,
      parent: parent,
      modifiedAt: new Date().toISOString(),
    };
    const isNew = !entries.has(path);
    entries.set(path, entry);
    if (isNew) pathOrder.push(path);
    const persisted = persist(path, entry);
    emit();
    return persisted;
  }

  /** Update source while preserving parent metadata. An unchanged pending
   *  source still retries both writes after storage becomes available. */
  function updateSource(path: string, source: string): boolean {
    const existing = entries.get(path);
    if (!existing) return false;
    if (existing.source === source && isPersisted(path)) return true;
    const entry: Entry = {
      source: source,
      parent: existing.parent,
      modifiedAt: new Date().toISOString(),
    };
    entries.set(path, entry);
    // No emit() — text edits shouldn't redraw the tree. Sidebar
    // listeners only care about add/remove.
    return persist(path, entry);
  }

  /** Drop `path`. The original read-only file (if any) becomes the
   *  only copy again — the resolver next sees the unmodified text. */
  function remove(path: string) {
    if (!entries.has(path)) return;
    entries.delete(path);
    savedEntries.delete(path);
    pathOrder = pathOrder.filter(function (p) { return p !== path; });
    lsRemoveItem(ENTRY_KEY_PREFIX + path);
    writeIndex(pathOrder.filter(function (p) { return savedEntries.has(p); }));
    emit();
  }

  /** Restore the last durable source. A failed new save has no saved copy,
   *  so Revert removes it. Returns whether the path still has a saved entry. */
  function revert(path: string): boolean {
    const saved = savedEntries.get(path);
    if (!saved) {
      remove(path);
      return false;
    }
    entries.set(path, saved);
    emit();
    return true;
  }

  /** Rename `oldPath` → `newPath`, preserving source + parent and the
   *  sidebar position (swap-in-place, so the entry doesn't jump to the
   *  end). Returns false (no-op) when `oldPath` is absent, `newPath`
   *  isn't user/-prefixed, `newPath` already exists, or the durable rename
   *  fails. Session-only files can still rename in memory when storage
   *  is unavailable. */
  function rename(oldPath: string, newPath: string): boolean {
    if (!entries.has(oldPath)) return false;
    if (newPath.indexOf(USER_PREFIX) !== 0) return false;
    if (newPath === oldPath) return true;
    if (entries.has(newPath)) return false;
    const existing = entries.get(oldPath)!;
    const entry: Entry = {
      source: existing.source,
      parent: existing.parent,
      modifiedAt: new Date().toISOString(),
    };
    const nextOrder = pathOrder.map(function (p) { return p === oldPath ? newPath : p; });
    const saved = savedEntries.has(oldPath);
    const wroteEntry = writeEntry(newPath, entry);
    const persisted = wroteEntry && writeIndex(nextOrder.filter(function (p) {
      return p === newPath || savedEntries.has(p);
    }));
    if (!persisted) {
      if (wroteEntry) lsRemoveItem(ENTRY_KEY_PREFIX + newPath);
      // Retain the last durable copy and its index if either write fails.
      if (saved) return false;
    }
    entries.set(newPath, entry);
    entries.delete(oldPath);
    pathOrder = nextOrder;
    if (persisted) {
      savedEntries.delete(oldPath);
      savedEntries.set(newPath, entry);
      lsRemoveItem(ENTRY_KEY_PREFIX + oldPath);
    }
    emit();
    return true;
  }

  /** Decide a user/-prefixed path for a freshly-uploaded or
   *  freshly-promoted file. Suffix bumps avoid collisions with
   *  unrelated existing entries (e.g. an upload of `foo.flatppl`
   *  while `user/foo.flatppl` already exists lands at
   *  `user/foo-2.flatppl`). */
  function pathForUpload(filename: string): string {
    return uniquePath(USER_PREFIX + filename);
  }

  /** Subscribe to add / remove events. Returns an unsubscribe
   *  function. Text-only changes (updateSource) do NOT fire. */
  function subscribe(fn: () => void) {
    listeners.add(fn);
    return function () { listeners.delete(fn); };
  }

  // ---------- helpers ----------

  function basename(path: string): string {
    const i = path.lastIndexOf('/');
    return i < 0 ? path : path.slice(i + 1);
  }

  function uniquePath(candidate: string): string {
    const taken = (path: string) => entries.has(path) || globalScope.FlatPPLWebBundles?.has(path)
      || globalScope.FlatPPLWebBundles?.local?.has(path);
    if (!taken(candidate)) return candidate;
    // Split off any existing extension so suffixes land before it:
    //   user/foo.flatppl + collision → user/foo-2.flatppl
    const dot = candidate.lastIndexOf('.');
    const stem = dot > 0 ? candidate.slice(0, dot) : candidate;
    const ext  = dot > 0 ? candidate.slice(dot)    : '';
    let n = 2;
    for (;;) {
      const tryPath = stem + '-' + n + ext;
      if (!taken(tryPath)) return tryPath;
      n += 1;
    }
  }

  loadFromStorage();

  globalScope.FlatPPLWebUserStore = {
    USER_PREFIX:   USER_PREFIX,
    has:           has,
    isPersisted:   isPersisted,
    hasUnpersisted: hasUnpersisted,
    get:           get,
    getSource:     getSource,
    list:          list,
    save:          save,
    updateSource:  updateSource,
    remove:        remove,
    revert:        revert,
    rename:        rename,
    pathForUpload: pathForUpload,
    subscribe:     subscribe,
  };
})(typeof window !== 'undefined' ? window : globalThis);
