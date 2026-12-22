// Browser bundle storage. Opening is ephemeral; Save is one IndexedDB transaction.
'use strict';

(function (scope: any) {
  interface Mounted {
    folder: string;
    id: string;
    bytes: Uint8Array;
    archive: any;
    standalone: boolean;
    saved: boolean;
    budget: { bytes: number; entries: number };
    limits?: Record<string, number>;
    /** An unlisted preview stays out of the file tree and the unsaved-work warning. */
    listed: boolean;
  }
  interface ArchiveScope {
    id: string;
    archive: any;
    owner: Mounted;
    prefix: string;
    aliases: Map<string, string>;
    depth: number;
  }
  const mounts = new Map<string, Mounted>();
  const previewFolders = new Set<string>();
  /** Folders being mounted or checked for saved reuse. */
  const reserved = new Set<string>();
  const scopes = new Map<string, ArchiveScope>();
  const pendingScopes = new Map<string, Promise<ArchiveScope>>();
  const listeners = new Set<() => void>();
  const embedded = !!scope.__FLATPPL_CONFIG__?.embed;
  let database: Promise<IDBDatabase> | undefined;
  const engine = () => scope.FlatPPLEngine;
  const changed = () => listeners.forEach(fn => fn());
  const isStandalone = (archive: any) => Object.keys(archive.entries).length === 1
    && archive.entries['main.flatppl'] && !archive.entries['main.flatppl'].directory
    && !archive.entries['main.flatppl'].symlink;
  const entryPath = (m: Mounted) => m.standalone ? m.folder + '.flatppl' : m.folder + '/' + m.archive.entryPath;
  const memberPath = (s: ArchiveScope, path: string) => s.owner.standalone && s.id === s.owner.id && path === 'main.flatppl'
    ? entryPath(s.owner) : s.prefix + '/' + path;
  const relativePath = (s: ArchiveScope, path: string) => path === entryPath(s.owner) && s.owner.standalone
    ? 'main.flatppl' : path.slice(s.prefix.length + 1);
  // URL previews have a smaller budget than deliberate local ZIP uploads.
  // Reserve 1 MiB for ZIP headers around at most 8 MiB of expanded members.
  const LINK_LIMITS = { maxArchiveBytes: 9 * 1024 ** 2, maxMemberBytes: 2 * 1024 ** 2,
    maxTotalBytes: 8 * 1024 ** 2, maxEntries: 256, maxDepth: 4, maxPathBytes: 1024 };

  function db(): Promise<IDBDatabase> {
    if (embedded) return Promise.reject(new Error('Open in Playground to save files.'));
    if (!database) database = new Promise((resolve, reject) => {
      const request = scope.indexedDB.open('flatppl-bundles', 1);
      request.onupgradeneeded = () => request.result.createObjectStore('bundles', { keyPath: 'folder' });
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
      request.onblocked = () => reject(new Error('Close other FlatPPL tabs, then retry saving.'));
    });
    return database;
  }

  // Start the connection while the engine downloads. init() still owns
  // reading the records, opening archives and reporting storage failures.
  if (scope.document && !embedded) void db().catch(() => {});

  // A local folder shares the IndexedDB store with uploaded ZIPs, but has no
  // entry module. File operations work on paths and preserve sibling bytes.
  type FolderFiles = Record<string, Uint8Array>;
  const folders = new Map<string, FolderFiles>();
  const rootOf = (path: string) => path.split('/').slice(0, 2).join('/');
  const relative = (path: string) => path.split('/').slice(2).join('/');
  const within = (name: string, dir: string) => !dir || name === dir || name.startsWith(dir + '/');
  function localPaths(path: string): string[] {
    const root = rootOf(path);
    return Object.keys(folders.get(root) || {}).filter(name => !name.endsWith('/') && within(name, relative(path)))
      .map(name => root + '/' + name);
  }

  function checkName(name: string) {
    if (!name || name === '.' || name === '..' || /[\\/\0]/.test(name)) throw new Error('Choose a valid name.');
  }

  /** Read and commit in one transaction so saves to different files compose. */
  async function changeFolder(root: string, update: (files: FolderFiles) => void, dest: string | null = root, create = false) {
    const connection = await db();
    const files: FolderFiles = Object.create(null);
    await new Promise<void>((resolve, reject) => {
      const tx = connection.transaction('bundles', 'readwrite');
      const store = tx.objectStore('bundles');
      const request = store.get(root);
      request.onsuccess = () => {
        try {
          if (!create) {
            const record = request.result;
            const source = record?.files ?? (record?.folderEntry && folders.get(root));
            if (!source) throw new Error('The folder no longer exists.');
            Object.assign(files, source);
          }
          update(files);
          if (!dest) store.delete(root);
          else if (create || root !== dest) {
            store.add({ folder: dest, files });
            if (!create) store.delete(root);
          } else store.put({ folder: root, files });
        } catch (error) { reject(error); tx.abort(); }
      };
      tx.oncomplete = () => resolve();
      tx.onabort = () => reject(tx.error || new Error('The folder could not be saved.'));
    });
    if (root !== dest) folders.delete(root);
    if (dest) folders.set(dest, files);
    changed();
  }

  /** Renaming within a folder changes references to the item. Moving the
   * whole folder keeps its relative paths intact. Apply this to drafts too. */
  function renameReferences(text: string, file: string, from: string, to: string) {
    if (rootOf(from) === from || rootOf(file) !== rootOf(from) || !/\.flatppl$/i.test(file)) return text;
    const dest = within(file, from) ? to + file.slice(from.length) : file;
    return engine().rewriteLoadPaths(text, dest, (spec: string) => {
      let target;
      try { target = engine().moduleResolve.resolveModulePath(file, spec); }
      catch { return; }
      if (within(target, from)) return to + target.slice(from.length);
    });
  }

  const local = {
    renameReferences,
    has: (path?: string) => !!path && folders.has(rootOf(path)),
    read(path: string) {
      const files = folders.get(rootOf(path));
      return files && Object.hasOwn(files, relative(path)) ? files[relative(path)] : null;
    },
    paths: localPaths,
    list: () => [...folders].flatMap(([root, files]) => {
      const names = Object.keys(files);
      return (names.length ? names : ['']).map(name => ({ path: root + '/' + name }));
    }),
    async add(name: string, contents: FolderFiles) {
      checkName(name);
      const root = 'user/' + name;
      if (!available(root)) throw new Error('A file or folder already uses that name.');
      await changeFolder(root, files => Object.assign(files, contents), root, true);
      return root;
    },
    async create(parent: string, name: string, folder: boolean) {
      checkName(name);
      const dest = parent + '/' + name;
      if (parent === 'user') {
        if (folder) return local.add(name, {});
        const store = scope.FlatPPLWebUserStore;
        if (store.pathForUpload(name) !== dest || mounts.has(dest)) throw new Error('That name is already in use.');
        store.save(dest, '');
        return dest;
      }
      await changeFolder(rootOf(parent), files => {
        if (Object.keys(files).some(key => within(key, relative(dest)))) throw new Error('That name is already in use.');
        files[relative(dest) + (folder ? '/' : '')] = new Uint8Array();
      });
      return dest;
    },
    async duplicate(path: string, drafts: Record<string, string>) {
      const root = rootOf(path);
      const from = relative(path);
      const base = path.split('/').pop()!;
      const ext = local.read(path) ? base.match(/(?:\.(?:hs3|pyhf))?\.[^.]+$/i)?.[0] || '' : '';
      const stem = base.slice(0, base.length - ext.length).replace(/-copy(?:-\d+)?$/, '') + '-copy';
      const source = folders.get(root)!;
      const copy: FolderFiles = Object.create(null);
      for (const [key, bytes] of Object.entries(source)) if (within(key, from)) {
        const draft = drafts[root + '/' + key];
        copy[key.slice(from.length)] = draft === undefined ? bytes : new TextEncoder().encode(draft);
      }
      if (!from) return local.add(copyName(path), copy);
      let dest = path;
      await changeFolder(root, files => {
        for (let i = 1; ; i++) {
          dest = path.slice(0, -base.length) + stem + (i > 1 ? '-' + i : '') + ext;
          if (!Object.keys(files).some(key => within(key, relative(dest)))) break;
        }
        for (const [suffix, bytes] of Object.entries(copy)) files[relative(dest) + suffix] = bytes;
      });
      return dest;
    },
    save(path: string, source: string | Uint8Array) {
      return changeFolder(rootOf(path), files => {
        const name = relative(path);
        if (!Object.hasOwn(files, name)) throw new Error('The file no longer exists.');
        files[name] = typeof source === 'string' ? new TextEncoder().encode(source) : source;
      });
    },
    remove(path: string) {
      return changeFolder(rootOf(path), files => {
        const key = relative(path);
        for (const name of Object.keys(files)) if (within(name, key)) delete files[name];
        const parent = key.slice(0, key.lastIndexOf('/') + 1);
        if (parent && !Object.keys(files).some(name => name.startsWith(parent))) files[parent] = new Uint8Array();
      }, path === rootOf(path) ? null : rootOf(path));
    },
    async rename(path: string, name: string) {
      checkName(name);
      const root = rootOf(path);
      const dest = path.slice(0, path.lastIndexOf('/') + 1) + name;
      if (dest === path) return dest;
      if (path === root && !available(dest)) throw new Error('That name is already in use.');
      await changeFolder(root, files => {
        if (path === root) return;
        const from = relative(path), to = relative(dest);
        if (Object.keys(files).some(key => within(key, to))) throw new Error('That name is already in use.');
        for (const key of Object.keys(files)) {
          if (/\.flatppl$/i.test(key)) {
            const source = new TextDecoder('utf-8', { fatal: true }).decode(files[key]);
            const next = renameReferences(source, root + '/' + key, path, dest);
            if (next !== source) files[key] = new TextEncoder().encode(next);
          }
          if (within(key, from)) {
            files[to + key.slice(from.length)] = files[key];
            delete files[key];
          }
        }
      }, rootOf(dest));
      return dest;
    },
    copyName, freshName,
  };

  /** Nested archives inherit the limits of their mount. */
  async function mount(folder: string, bytes: Uint8Array, saved: boolean,
    limits?: Record<string, number>, listed = true): Promise<Mounted> {
    const id = folder + '.flatppl.zip';
    const budget = { bytes: 0, entries: 0 };
    const archive = await engine().readArchive(bytes, { id, budget, limits });
    const entry = { folder, id, bytes, archive, standalone: !!isStandalone(archive), saved, budget, limits, listed };
    mounts.set(folder, entry);
    try { await addScope(id, archive, entry, folder); }
    catch (error) { mounts.delete(folder); await archive.close(); throw error; }
    return entry;
  }

  function checkLinkPaths(archive: any, prefix: string) {
    // The web tree stores full prefixes and renders folders recursively.
    // Bound URL-supplied names before any tree construction.
    for (const name of Object.keys(archive.entries)) {
      if ((prefix + '/' + name).split('/').length > 32) {
        throw new Error('Shared bundle paths exceed the browser folder depth limit.');
      }
    }
  }

  /** Cache link identities without decoding regular members. */
  async function addScope(id: string, archive: any, owner: Mounted, prefix: string, depth = 1): Promise<ArchiveScope> {
    const result = { id, archive, owner, prefix, depth, aliases: new Map<string, string>() };
    if (owner.limits) checkLinkPaths(archive, prefix);
    for (const [name, meta] of Object.entries(archive.entries) as [string, any][]) {
      if (meta.symlink) result.aliases.set(name, await archive.resolve(name));
    }
    if (mounts.get(owner.folder) !== owner) {
      await archive.close();
      throw new Error('The bundle preview is no longer open.');
    }
    scopes.set(id, result);
    return result;
  }

  /** Restore bytes without reading or decoding every member. */
  async function init() {
    if (embedded) return;
    try {
      const connection = await db();
      const records = await new Promise<any[]>((resolve, reject) => {
        const request = connection.transaction('bundles').objectStore('bundles').getAll();
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);
      });
      for (const record of records) {
        try {
          if (record.files) folders.set(record.folder, record.files);
          else if (record.folderEntry) {
            // Earlier copies used a ZIP with an extra entry pointing to the model.
            const archive = await engine().readArchive(record.bytes, { id: record.folder + '.zip' });
            const files: FolderFiles = Object.create(null);
            try {
              for (const [name, meta] of Object.entries(archive.entries) as [string, any][]) {
                if (meta.directory || (meta.symlink && name === 'main.flatppl' && record.folderEntry !== name)) continue;
                files[name] = await archive.read(name);
              }
              folders.set(record.folder, files);
            } finally { await archive.close(); }
          } else {
            await mount(record.folder, record.bytes, true, record.previewLimits);
            if (record.previewLimits) previewFolders.add(record.folder);
          }
        }
        catch (error) { console.warn('Cannot open saved bundle ' + record.folder, error); }
      }
      changed();
    } catch (error) {
      // Storage failures must not prevent unsaved previews and downloads.
      console.warn('Bundle storage is unavailable', error);
    }
  }

  function owner(path: string | null | undefined): Mounted | undefined {
    if (!path) return undefined;
    let current = path;
    for (;;) {
      const found = Array.from(mounts.values()).find(m => current === m.id || current === entryPath(m)
        || current.startsWith(m.folder + '/'));
      if (found) return found;
      const member = engine().parseArchiveMemberId(current);
      if (!member) return undefined;
      current = member.archiveId;
    }
  }

  function relativeMember(archive: any, path: string): string {
    if (!archive.root) return path;
    if (!path.startsWith(archive.root + '/')) throw new Error('Member lies outside the bundle root.');
    return path.slice(archive.root.length + 1);
  }

  function memberId(s: ArchiveScope, path: string): string {
    return engine().archiveMemberId(s.id, (s.archive.root ? s.archive.root + '/' : '') + path);
  }

  function displayedScope(path: string): ArchiveScope | undefined {
    return Array.from(scopes.values()).filter(s => path.startsWith(s.prefix + '/')
      || (s.owner.standalone && s.id === s.owner.id && path === entryPath(s.owner)))
      .sort((a, b) => b.prefix.length - a.prefix.length)[0];
  }

  /** Nested ZIPs and directory bundles retain their own roots and identities. */
  async function ensureScope(id: string, graph?: any): Promise<ArchiveScope> {
    if (scopes.has(id)) return scopes.get(id)!;
    if (pendingScopes.has(id)) return pendingScopes.get(id)!;
    const pending = (async () => {
      const member = engine().parseArchiveMemberId(id);
      if (!member) throw new Error('Bundle is not open: ' + id);
      const outer = await ensureScope(member.archiveId, graph);
      if (outer.depth >= (outer.owner.limits?.maxDepth ?? engine().DEFAULT_LIMITS.maxDepth)) {
        throw new Error('Bundle exceeds the archive nesting limit');
      }
      const path = await outer.archive.resolve(relativeMember(outer.archive, member.path));
      const directory = (await outer.archive.stat(path))?.directory;
      if (!directory && previewFolders.has(outer.owner.folder)) throw new Error('Run the model to open ZIP imports.');
      const archive = directory ? await outer.archive.subdirectory(path)
        : await engine().readArchive(graph?.files?.[id] || await outer.archive.read(path),
          { id, budget: outer.owner.budget, limits: outer.owner.limits });
      try { return await addScope(id, archive, outer.owner, outer.prefix + '/' + path, outer.depth + 1); }
      catch (error) { await archive.close(); throw error; }
    })();
    pendingScopes.set(id, pending);
    try { return await pending; } finally { pendingScopes.delete(id); }
  }

  /** Expose reached nested scopes after the engine resolves its byte graph. */
  async function registerGraph(graph: any) {
    let added = false;
    for (const id of Object.keys(graph.archives || {})) {
      if (owner(id) && !scopes.has(id)) { await ensureScope(id, graph); added = true; }
    }
    if (added) changed();
  }

  /** Restore a selected member before its nested archives have been visited. */
  async function select(folder: string, relativePath: string): Promise<string | null> {
    const m = mounts.get(folder);
    if (!m || !relativePath || /[\\\0]/.test(relativePath)
        || relativePath.split('/').some(part => !part || part === '.' || part === '..')) return null;
    let s = scopes.get(m.id)!;
    let path = relativePath;
    let links = 0;
    for (;;) {
      let boundary: { path: string; symlink: boolean } | undefined;
      // Check actual entries once, not every growing prefix of a deep path.
      for (const [name, meta] of Object.entries(s.archive.entries) as [string, any][]) {
        const candidate = !meta.directory && name.endsWith('/main.flatppl') ? name.slice(0, name.lastIndexOf('/'))
          : (meta.symlink || (!meta.directory && /\.zip$/i.test(name))) ? name : null;
        if (candidate && path.startsWith(candidate + '/')
            && (!boundary || candidate.length < boundary.path.length)) {
          boundary = { path: candidate, symlink: candidate === name && meta.symlink };
        }
      }
      if (!boundary) {
        const meta = await s.archive.stat(path);
        return !meta || meta.directory ? null : memberPath(s, await s.archive.resolve(path));
      }
      const resolved = await s.archive.resolve(boundary.path);
      const suffix = path.slice(boundary.path.length + 1);
      if (boundary.symlink) {
        if (++links > 40) throw new Error('Cyclic or excessive ZIP symbolic links');
        path = resolved + '/' + suffix;
      } else {
        // A route into an unopened ZIP falls back to the outer entry point.
        if (previewFolders.has(folder) && !(await s.archive.stat(resolved))?.directory) return null;
        s = await ensureScope(memberId(s, resolved));
        path = suffix;
        changed();
      }
    }
  }

  function canonical(path: string): string {
    const parsed = engine().parseArchiveMemberId(path);
    const s = parsed ? scopes.get(parsed.archiveId) : displayedScope(path);
    if (!s) return path;
    const relative = parsed ? relativeMember(s.archive, parsed.path) : relativePath(s, path);
    return memberId(s, s.aliases.get(relative) || relative);
  }

  function displayPath(path: string): string {
    const member = engine().parseArchiveMemberId(path);
    const s = member && scopes.get(member.archiveId);
    return s ? memberPath(s, relativeMember(s.archive, member.path)) : path;
  }

  async function read(path: string): Promise<Uint8Array | null> {
    const m = owner(path);
    if (!m) return null;
    if (path === m.id) return m.bytes;
    const member = engine().parseArchiveMemberId(path);
    const s = member ? await ensureScope(member.archiveId) : displayedScope(path);
    if (!s) return null;
    const relative = member ? relativeMember(s.archive, member.path) : relativePath(s, path);
    const resolved = await s.archive.resolve(relative);
    if (relative !== resolved) s.aliases.set(relative, resolved);
    return s.archive.read(resolved);
  }

  function list(saved: boolean) {
    const files = new Map<string, any>();
    for (const s of scopes.values()) if (s.owner.saved === saved && s.owner.listed) {
      for (const [name, meta] of Object.entries(s.archive.entries) as [string, any][]) {
        if (!meta.directory) {
          const path = memberPath(s, name);
          files.set(path, { path, title: path.split('/').pop(), bundle: !s.owner.standalone });
        }
      }
    }
    return [...files.values()];
  }

  /** A draft opened through a link belongs to the link's canonical target. */
  function draftFor(path: string, drafts: Record<string, string>): string | undefined {
    const target = displayPath(canonical(path));
    let result: string | undefined;
    for (const [name, text] of Object.entries(drafts)) if (displayPath(canonical(name)) === target) {
      if (result !== undefined && result !== text) throw new Error('Conflicting drafts refer to the same bundle member.');
      result = text;
    }
    return result;
  }

  function nameOf(name: string): string {
    const stem = name.split('/').pop()!.replace(/(?:\.flatppl)?\.zip$/i, '').replace(/\.flatppl$/i, '');
    return stem.replace(/[^\p{L}\p{N}_. -]/gu, '-').replace(/^\.+/, '').trim() || 'model';
  }

  /** Reserve both display forms until decoding determines whether this is a file or folder. */
  function available(folder: string): boolean {
    const loose = scope.FlatPPLWebUserStore?.list() || [];
    const unsaved = scope.FlatPPLWebEphemeral?.list() || [];
    const occupied = [...loose, ...unsaved].map(e => e.path).concat(
      [...folders.keys()], [...mounts.keys()], [...mounts.values()].filter(m => m.standalone).map(entryPath),
      [...reserved], [...reserved].map(name => name + '.flatppl'));
    return !occupied.some(path => [folder, folder + '.flatppl'].some(name =>
      path === name || path.startsWith(name + '/') || name.startsWith(path + '/')));
  }

  function copyName(name: string): string {
    const stem = nameOf(name).replace(/-copy(?:-\d+)?$/, '') + '-copy';
    return freshName(stem);
  }

  function freshName(stem: string): string {
    let candidate = stem;
    for (let n = 2; !available('user/' + candidate); n++) candidate = stem + '-' + n;
    return candidate;
  }

  /** Equality compares every member, independent of ZIP timestamps and compression. */
  async function equal(a: any, b: any): Promise<boolean> {
    if (a.root !== b.root) return false;
    const names = (archive: any) => Object.keys(archive.entries).sort();
    const left = names(a), right = names(b);
    if (left.length !== right.length || left.some((path, i) => path !== right[i])) return false;
    for (const path of left) {
      const am = a.entries[path], bm = b.entries[path];
      if (am.directory !== bm.directory || am.symlink !== bm.symlink || am.size !== bm.size) return false;
      if (am.directory) continue;
      if (am.symlink) {
        if (await a.readLink(path) !== await b.readLink(path)) return false;
        continue;
      }
      const x = await a.read(path), y = await b.read(path);
      if (x.length !== y.length || !x.every((byte: number, i: number) => byte === y[i])) return false;
    }
    return true;
  }

  /** Open a whole bundle without writes. Reuse only an unchanged saved copy. */
  async function open(bytes: Uint8Array, name: string, canReuse: (folder: string) => boolean = () => true,
    options: { limits?: Record<string, number>; listed?: boolean } = {}) {
    let folder = 'new/' + nameOf(name);
    for (let n = 2; !available(folder); n++) folder = 'new/' + nameOf(name) + '-' + n;
    reserved.add(folder);
    let m: Mounted;
    try { m = await mount(folder, bytes, false, options.limits, options.listed); }
    finally { reserved.delete(folder); }
    try {
      for (const existing of mounts.values()) {
        if (!existing.saved || reserved.has(existing.folder) || !canReuse(existing.folder)) continue;
        reserved.add(existing.folder);
        try {
          if (!await equal(existing.archive, m.archive)) continue;
          // Readers capture their limits. Replacing the field alone leaves
          // already-open nested archives using the local-upload budget.
          if (options.limits) {
            // Logical equality permits different ZIP compression. Reuse the
            // validated incoming representation, and keep old readers intact
            // until its replacement has mounted.
            try { await mount(existing.folder, m.bytes, true, options.limits); }
            catch (error) { mounts.set(existing.folder, existing); throw error; }
            await existing.archive.close();
            await release(existing);
          }
          mounts.delete(folder);
          scopes.delete(m.id);
          await m.archive.close();
          return { path: entryPath(existing), reused: true };
        } finally { reserved.delete(existing.folder); }
      }
    } catch (error) {
      mounts.delete(folder);
      scopes.delete(m.id);
      await m.archive.close();
      throw error;
    }
    changed();
    return { path: entryPath(m), reused: false };
  }

  /** Capture all members and current drafts before compression or asynchronous Save. */
  async function snapshot(path: string, drafts: Record<string, string>, compression = 'store') {
    const m = owner(path);
    if (!m) throw new Error('No bundle is open for ' + path);
    const frozen = { ...drafts };
    async function encodeScope(s: ArchiveScope): Promise<Uint8Array> {
      const files: Record<string, Uint8Array> = Object.create(null);
      const symlinks: string[] = [];
      for (const [name, meta] of Object.entries(s.archive.entries) as [string, any][]) {
        const output = (s.archive.root ? s.archive.root + '/' : '') + name;
        if (meta.directory) { files[output + '/'] = new Uint8Array(); continue; }
        if (meta.symlink) {
          files[output] = new TextEncoder().encode(await s.archive.readLink(name));
          symlinks.push(output);
          continue;
        }
        const nested = scopes.get(memberId(s, name));
        const hasNestedDraft = nested && Object.keys(frozen)
          .some(path => displayPath(canonical(path)).startsWith(nested.prefix + '/'));
        const draft = draftFor(memberId(s, name), frozen);
        files[output] = draft !== undefined ? new TextEncoder().encode(draft)
          : hasNestedDraft ? await encodeScope(nested!) : await s.archive.read(name);
      }
      return engine().writeArchive(files, { compression, symlinks });
    }
    return encodeScope(scopes.get(m.id)!);
  }

  /** Add or explicitly replace a saved folder in one transaction. */
  async function save(bytes: Uint8Array, name: string, replaceFolder?: string, limits?: Record<string, number>) {
    const folder = 'user/' + nameOf(name);
    const previous = mounts.get(folder);
    const replace = replaceFolder === folder && previous?.saved;
    if (!replace && !available(folder)) throw new Error('Choose a different name. This folder already exists.');
    const budget = { bytes: 0, entries: 0 };
    const archive = await engine().readArchive(bytes, { id: folder + '.flatppl.zip', budget, limits });
    try {
      const connection = await db();
      await new Promise<void>((resolve, reject) => {
        const tx = connection.transaction('bundles', 'readwrite');
        // Saving before Run must not turn a reload into an implicit Run.
        const record = { folder, bytes, previewLimits: limits };
        if (replace) tx.objectStore('bundles').put(record);
        else tx.objectStore('bundles').add(record);
        tx.oncomplete = () => resolve();
        tx.onabort = () => reject(tx.error || new Error('The bundle was not saved.'));
        tx.onerror = () => reject(tx.error);
      });
    } catch (error) {
      await archive.close();
      throw error;
    }
    if (previous) await release(previous);
    const mounted = { folder, id: folder + '.flatppl.zip', bytes, archive,
      standalone: !!isStandalone(archive), saved: true, budget, limits, listed: true };
    mounts.set(folder, mounted);
    await addScope(mounted.id, archive, mounted, folder);
    changed();
    return entryPath(mounted);
  }

  async function discard(path: string) {
    const m = owner(path);
    if (!m || m.saved) return;
    mounts.delete(m.folder);
    await release(m);
    changed();
  }

  /** Delete a saved bundle only after its whole-folder transaction succeeds. */
  async function remove(path: string) {
    const m = owner(path);
    if (!m) return;
    if (!m.saved) return discard(path);
    const connection = await db();
    await new Promise<void>((resolve, reject) => {
      const tx = connection.transaction('bundles', 'readwrite');
      tx.objectStore('bundles').delete(m.folder);
      tx.oncomplete = () => resolve();
      tx.onabort = () => reject(tx.error || new Error('The bundle was not deleted.'));
      tx.onerror = () => reject(tx.error);
    });
    mounts.delete(m.folder);
    await release(m);
    changed();
  }

  async function release(m: Mounted) {
    for (const [id, s] of scopes) if (s.owner === m) {
      scopes.delete(id);
      await s.archive.close();
    }
  }

  scope.FlatPPLWebBundles = { init, open, save, snapshot, read, canonical, displayPath, list, LINK_LIMITS,
    registerGraph, select, draftFor, local, previewFolders,
    has: (path: string | null | undefined) => !!owner(path),
    isStandalone: (path: string | null | undefined) => !!owner(path)?.standalone,
    folder: (path: string | null | undefined) => owner(path)?.folder,
    /** The archive limits a path's bundle was opened with, if any. */
    limits: (path: string | null | undefined) => owner(path)?.limits,
    isSaved: (path: string | null | undefined) => !!owner(path)?.saved,
    hasUnsaved: () => Array.from(mounts.values()).some(m => !m.saved && m.listed), discard, remove,
    subscribe(fn: () => void) { listeners.add(fn); return () => listeners.delete(fn); },
  };
})(typeof window !== 'undefined' ? window : globalThis);
