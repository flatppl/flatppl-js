// @flatppl/web — gallery shell entry point.
//
// Step 1.4: manifest-driven file tree. On boot the manifest loader
// fetches `models.json`; entries populate the left-pane file tree.
// Clicking an entry sets the URL hash via the router, which fires
// the existing applyState path — selection, source pane, viewer all
// stay in sync with `#model=...`. The current selection is
// highlighted in the tree.
//
// If `models.json` is absent (404), the manifest loader fails
// gracefully: the file tree shows a "no manifest" placeholder, and
// the inline-fallback source from earlier steps still works for
// hash-less / arbitrary paths. This keeps the gallery functional
// before step 1.8 ships demo content + a real manifest.
//
// Subsequent steps add syntax highlighting (1.5), source ↔ DAG
// cross-pane navigation (1.6, 1.7), demo content (1.8), and the
// Pages deploy workflow (1.9).

'use strict';

(function () {
  const FALLBACK_SOURCE = [
    '# @flatppl/web — open with #model=path/to/file.flatppl to load a real model.',
    'mu = elementof(reals)',
    'sigma = elementof(interval(0.0, inf))',
    'x = draw(Normal(mu = mu, sigma = sigma))',
    'y = 2 * x + 1',
    '',
  ].join('\n');

  let welcomeLogo: Promise<void> | undefined;
  let sourceHeader: any = null;
  let fileTree:     any = null;
  let viewer:       any = null;
  // Pane breakout owner (pane-owner.ts): panels moved into other windows.
  let paneOwner:    any = null;
  let manifest:     any = null;
  let layout:       any = null;
  let fileFilter: HTMLInputElement | null = null;
  // Edited files keep their source and baseline across route changes.
  const drafts = new Map<string, { source: string; baseline: string | null }>();
  const bundleSaves = new Map<string, Map<string, { source: string; baseline: string | null }>>();
  let currentBundle: any = null;
  const shareOrigins = new Map<string, string>();
  const archiveOrigins = new Map<string, string>();
  const localFiles = window.FlatPPLWebBundles?.local;
  const desktop = window.FlatPPLDesktop;
  const embed = window.__FLATPPL_CONFIG__?.embed;
  const promptName = desktop?.promptName || ((label: string, value: string) => window.prompt(label, value));
  const projects = new Map<string, { id: string; label: string; paths: string[] }>();
  const versions = new Map<string, string>();
  const diskFile = (key?: string | null) => !!desktop && !!key?.startsWith('disk/');
  function shareBase() {
    if (desktop) return 'https://live.flatppl.org/';
    if (!embed) return document.baseURI;
    const url = new URL(document.baseURI);
    for (const option of ['embed', 'panel', 'edit', 'theme']) url.searchParams.delete(option);
    return url.href;
  }
  const previewFolders: Set<string> = window.FlatPPLWebBundles?.previewFolders ?? new Set<string>();
  let editRevision = 0;
  let shareScript: Promise<any> | null = null;

  /** Freeze every edited dependency before an asynchronous load or export. */
  function draftSnapshot(): Record<string, string> {
    const snapshot = Object.fromEntries(Array.from(drafts, ([path, draft]) => [path, draft.source]));
    if (lastModel && sourceEditor && !currentBundle?.binary) snapshot[lastModel] = sourceEditor.getSource();
    return snapshot;
  }

  function bundleOptions(bundle: any, extra: any = {}) {
    return { path: bundle?.primaryPath, bundleSources: bundle?.sources,
      bundleFiles: bundle?.files, bundleResolutions: bundle?.resolutions, ...extra };
  }

  function resolveSnapshot(path: string, strict = false) {
    return window.FlatPPLWebResolver.resolveBundle(path, undefined, { drafts: draftSnapshot(), strict });
  }

  /** Zstandard, WASM, and QR code load only when opening or creating a share. */
  async function loadShare() {
    shareScript ||= import('./share-codec.js').catch(error => { shareScript = null; throw error; });
    return shareScript;
  }

  async function bundleBytes(path: string, compression = 'store', snapshot = draftSnapshot(), graph?: any) {
    if (window.FlatPPLWebBundles?.has(path)) {
      return window.FlatPPLWebBundles.snapshot(path, snapshot, compression);
    }
    graph ||= await window.FlatPPLWebResolver.resolveBundle(path, undefined, { drafts: snapshot, strict: true });
    return window.FlatPPLEngine.packBundle(graph, { compression });
  }

  function downloadBytes(bytes: Uint8Array, filename: string, type = 'application/zip') {
    const url = URL.createObjectURL(new Blob([bytes as BlobPart], { type }));
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  async function archiveDownload(archive: any, bytes: Uint8Array, path: string) {
    const entries = Object.entries(archive.entries) as [string, any][];
    const standalone = entries.length === 1 && entries[0][0] === 'main.flatppl'
      && !entries[0][1].directory && !entries[0][1].symlink;
    return {
      bytes: standalone ? await archive.read('main.flatppl') : bytes,
      filename: basenameOf(path).replace(/\.flatppl$/i, '') + (standalone ? '.flatppl' : '.flatppl.zip'),
      type: standalone ? 'text/plain;charset=utf-8' : 'application/zip',
      standalone,
    };
  }

  async function downloadBundle(path: string) {
    try {
      const bytes = await bundleBytes(path, 'deflate');
      const archive = await window.FlatPPLEngine.readArchive(bytes, { id: 'download.zip' });
      try {
        const file = await archiveDownload(archive, bytes, path);
        downloadBytes(file.bytes, file.filename, file.type);
      } finally { await archive.close(); }
    }
    catch (error: any) { showToast('Bundle export failed: ' + error.message); }
  }

  /** Also recognizes a standalone archive's flat display path after its mount is removed. */
  function inBundle(path: string | null | undefined, folder: string) {
    return path === folder + '.flatppl' || !!path?.startsWith(folder + '/');
  }

  /** Save never runs as part of opening a share link. */
  async function saveBundle(path: string) {
    const folder = window.FlatPPLWebBundles.folder(path);
    if (bundleSaves.has(folder)) return;
    const standalone = window.FlatPPLWebBundles.isStandalone?.(path);
    const name = await promptName(standalone ? 'Save this file as:' : 'Save this bundle under folder:',
      standalone ? basenameOf(path) : basenameOf(folder || path).replace(/\.flatppl$/i, ''));
    if (!name) return;
    const changedDuringSave = new Map<string, { source: string; baseline: string | null }>();
    bundleSaves.set(folder, changedDuringSave);
    try {
      const snapshot = draftSnapshot();
      const bytes = await bundleBytes(path, 'deflate', snapshot);
      const saved = await window.FlatPPLWebBundles.save(bytes, name,
        window.FlatPPLWebBundles.isSaved(path) ? folder : undefined,
        previewFolders.has(folder) ? window.FlatPPLWebBundles.limits?.(path) : undefined);
      const savedFolder = window.FlatPPLWebBundles.folder(saved);
      if (previewFolders.delete(folder)) previewFolders.add(savedFolder);
      await window.FlatPPLWebBundles.discard(path);
      shareOrigins.delete(folder);
      archiveOrigins.delete(folder);
      let current, selection: string | null = null;
      // Selecting a nested member remounts its archive after the saved snapshot
      // replaces the old mount. Keep navigation made during that read intact.
      do {
        current = window.FlatPPLWebRouter.parseHash();
        if (!inBundle(current.model, folder)) { selection = null; break; }
        selection = standalone ? saved
          : await window.FlatPPLWebBundles.select(savedFolder, current.model.slice(folder.length + 1)) || saved;
      } while (window.FlatPPLWebRouter.parseHash().model !== current.model);
      // Edits made while compression or storage awaited remain unsaved.
      // Track edits separately: undoing to the old baseline removes a draft,
      // but still differs from the snapshot that has just been saved.
      const latest = new Map([...drafts, ...changedDuringSave]);
      notebook?.moveDraft(standalone ? path : folder, standalone ? saved : savedFolder);
      for (const [key, draft] of latest) if (inBundle(key, folder)) {
        drafts.delete(key);
        const baseline = snapshot[key] ?? draft.baseline;
        if (draft.source !== baseline) {
          drafts.set(standalone ? saved : savedFolder + key.slice(folder.length),
            { source: draft.source, baseline });
        }
      }
      if (selection) {
        lastModel = null;
        const next = { model: selection, target: window.FlatPPLWebRouter.parseHash().target, share: null, archive: null };
        window.FlatPPLWebRouter.navigateTo(next);
        if (selection === current.model) void applyState(next);
      }
      showToast((standalone ? 'File' : 'Bundle') + (desktop ? ' saved in FlatPPL.' : ' saved in this browser.'));
    } catch (error: any) {
      showToast('Save failed: ' + error.message + ' The preview remains unsaved.');
    } finally { bundleSaves.delete(folder); }
  }

  /** Reuse a gallery URL only if the selected source and every input still
   * match. Never substitute the published model for a local edit. */
  async function galleryMatch(path: string, graph: any): Promise<string | null> {
    if (corpusPaths.has(path) && !Object.keys(graph.files).some(key => isPathDirty(key))) return path;
    if (!localFiles?.has(path) && !diskFile(path)) return null;
    const root = path.split('/').slice(0, 2).join('/') + '/';
    const suffix = path.slice(root.length);
    const candidates = Array.from(corpusPaths.keys()).filter(key => key.endsWith('/' + suffix));
    if (candidates.length !== 1) return null;
    const original = candidates[0];
    const base = original.slice(0, -suffix.length);
    for (const [member, bytes] of Object.entries(graph.files) as [string, Uint8Array][]) {
      if (!member.startsWith(root)) return null;
      const published = base + member.slice(root.length);
      if (!corpusPaths.has(published)) return null;
      const source = await window.FlatPPLWebResolver.readBytes(published).catch(() => null);
      if (!source || source.length !== bytes.length || !bytes.every((b, i) => b === source[i])) return null;
    }
    return original;
  }

  function modelLink(model: string, target: string | null, share?: string, archive?: string) {
    const url = new URL(shareBase());
    url.hash = window.FlatPPLWebRouter.serialize({ model, target, share, archive });
    return url.href;
  }

  /** A packed model becomes main.flatppl. Existing bundles retain the selected member. */
  function shareView(path: string, target: string | null) {
    const folder = window.FlatPPLWebBundles?.folder(path);
    const model = folder && !window.FlatPPLWebBundles.isStandalone?.(path)
      ? path.slice(folder.length + 1) : 'main.flatppl';
    return { model, target: target ?? undefined };
  }

  /** Reuse the token without even resolving imports until Run. Once edited,
   * freeze the same complete bundle as Share, including sibling data drafts. */
  async function playgroundLink(path: string, target: string | null, snapshot: Record<string, string>) {
    const folder = window.FlatPPLWebBundles?.folder(path);
    if (!drafts.size) {
      if (!folder) return modelLink(path, target);
      const share = shareOrigins.get(folder);
      const archive = archiveOrigins.get(folder);
      const requested = pendingMembers.get(folder)?.member;
      if (share || archive) return modelLink(requested ? folder + '/' + requested : path, target, share, archive);
    }
    if (previewFolders.has(folder)) throw Error('Run the preview before exporting edits.');
    let bytes: Uint8Array;
    const view = shareView(path, target);
    if (publishedModel && publishedModel !== path && !folder) {
      // Keep the entire edited example even when an imported module has focus.
      // Name that module explicitly so the link can open it after relocation.
      const graph = await window.FlatPPLWebResolver.resolveBundle(publishedModel, undefined, { drafts: snapshot, strict: true });
      if (graph.sources[path] === undefined) throw Error('This module is no longer imported by the example.');
      view.model = 'modules/' + basenameOf(path);
      const files = window.FlatPPLEngine.bundleFiles(graph, { [publishedModel]: 'main.flatppl', [path]: view.model });
      bytes = await window.FlatPPLEngine.writeArchive(files, { compression: 'store' });
    } else bytes = await bundleBytes(path, 'store', snapshot);
    const api = await loadShare();
    const codec = api.createShareCodec();
    try {
      const tokens = await codec.encode(bytes, view);
      if (!tokens) throw Error('The edited model and its inputs do not fit a share link.');
      return api.makeShareLinks(tokens, shareBase()).url;
    } finally { codec.dispose(); }
  }

  /** Reserve a tab during the click, before a long encode loses user activation.
   * A browser may refuse a long navigation silently, leaving the blank page. */
  async function openInPlayground() {
    const path = embeddedModel;
    if (!path) return;
    const target = embeddedTarget;
    const finished = notebook?.finish() !== false;
    const snapshot = draftSnapshot();
    let tab: Window | null = null;
    let link: string;
    try {
      if (!finished) throw Error('Finish the notebook edit before opening the playground.');
      try {
        tab = window.open('about:blank', '_blank');
        if (tab) {
          tab.opener = null;
          tab.document.body.textContent = 'Opening FlatPPL Playground…';
        }
      } catch { tab?.close(); tab = null; }
      link = await playgroundLink(path, target, snapshot);
    } catch (error: any) {
      tab?.close();
      const { button, copy } = shareDialog('Could not open in Playground', error.message + ' Your edits are still here.');
      if (lastModel && snapshot[lastModel] !== undefined) copy('Source', snapshot[lastModel], 'Copy source');
      button('Download with dependencies', () => void downloadBundle(path));
      return;
    }
    const help = 'If the browser rejects the link, paste it into Find models in the playground.';
    if (tab && !tab.closed) {
      try {
        const field = tab.document.createElement('textarea');
        field.readOnly = true;
        field.setAttribute('aria-label', 'Playground link');
        field.value = link;
        tab.document.body.append(' ' + help, field);
        tab.location.replace(link);
        return;
      } catch { tab.close(); }
    }
    shareDialog('Open in Playground', 'Could not open a new tab. ' + help).copy('Playground link', link, 'Copy link');
  }

  function shareDialog(heading: string, message: string) {
    const dialog = document.createElement('dialog');
    dialog.className = 'share-dialog';
    const title = document.createElement('h2');
    title.id = 'share-dialog-title';
    title.textContent = heading;
    dialog.setAttribute('aria-labelledby', title.id);
    const status = document.createElement('p');
    status.textContent = message;
    status.setAttribute('role', 'status');
    const actions = document.createElement('div');
    actions.className = 'share-actions';
    const close = document.createElement('button');
    close.className = 'fp-btn';
    close.textContent = 'Close';
    close.onclick = () => dialog.close();
    actions.append(close);
    dialog.append(title, status, actions);
    document.body.append(dialog);
    dialog.addEventListener('close', () => dialog.remove(), { once: true });
    dialog.showModal();
    function button(label: string, action: () => void) {
      const node = document.createElement('button');
      node.className = 'fp-btn';
      node.textContent = label;
      node.onclick = action;
      actions.insertBefore(node, close);
    }
    function copy(label: string, text: string, action: string) {
      const field = document.createElement('textarea');
      field.className = 'share-url';
      field.readOnly = true;
      field.value = text;
      field.setAttribute('aria-label', label);
      dialog.insertBefore(field, actions);
      button(action, async () => {
        try {
          await navigator.clipboard.writeText(text);
          showToast(action === 'Copy link' ? 'Link copied.' : 'Source copied.');
        } catch {
          field.focus(); field.select(); showToast('Copy the selected text.');
        }
      });
    }
    return { dialog, title, status, actions, button, copy };
  }

  /** Share an immutable snapshot. Large bundles remain downloadable without a service. */
  async function shareModel() {
    const state = window.FlatPPLWebRouter.parseHash();
    if (!state.model) return;
    const { dialog, title, status, actions, button, copy } =
      shareDialog('Share model', 'Collecting source, imports, and data…');
    let codec: any = null;
    dialog.addEventListener('close', () => codec?.dispose(), { once: true });
    try {
      const snapshot = draftSnapshot();
      const graph = await window.FlatPPLWebResolver.resolveBundle(state.model, undefined, { drafts: snapshot, strict: true });
      const builtin = await galleryMatch(state.model, graph);
      // Capture both formats before awaiting either, so Download and the link
      // contain the same members even if a pending Save replaces the mount.
      const [download, transport] = await Promise.allSettled([
        bundleBytes(state.model, 'deflate', snapshot, graph),
        builtin ? Promise.resolve(null) : bundleBytes(state.model, 'store', snapshot, graph),
      ]);
      if (!dialog.open) return;
      if (download.status === 'rejected') throw download.reason;
      const archive = await window.FlatPPLEngine.readArchive(download.value, { id: 'share.zip' });
      let file;
      try {
        file = await archiveDownload(archive, download.value, state.model);
        const contents = document.createElement('details');
        const heading = document.createElement('summary');
        heading.textContent = file.standalone ? 'Included file' : window.FlatPPLWebBundles?.has(state.model)
          ? 'Included files (whole bundle)' : 'Included files (model, imports and data)';
        const files = document.createElement('ul');
        for (const [path, entry] of Object.entries(archive.entries) as [string, any][]) {
          if (entry.directory) continue;
          const item = document.createElement('li');
          item.textContent = displayName(file.standalone ? file.filename : path) + ' — ' + entry.size + ' bytes';
          files.appendChild(item);
        }
        contents.append(heading, files);
        dialog.insertBefore(contents, actions);
      } finally { await archive.close(); }
      if (!dialog.open) return;
      button(file.standalone ? 'Download file' : 'Download ZIP', () => {
        // This is the same snapshot as the link, even if the editor changes later.
        downloadBytes(file.bytes, file.filename, file.type);
      });
      if (transport.status === 'rejected') {
        status.textContent = 'Could not create a link: ' + transport.reason.message + '. Use the download to share it.';
        return;
      }
      const api = await loadShare();
      if (!dialog.open) return;
      let links: any;
      if (builtin) {
        const url = modelLink(builtin, state.target);
        links = { url, qrUrl: url };
        status.textContent = 'This model and its inputs match the published example. The link and QR code open that example.';
      } else {
        codec = api.createShareCodec();
        const tokens = await codec.encode(transport.value, shareView(state.model, state.target));
        codec.dispose();
        if (!tokens) { status.textContent = 'This model does not fit a share link. Use the download to share it.'; return; }
        links = api.makeShareLinks(tokens, shareBase());
        status.textContent = 'This link includes the model, imports and data. It opens an unsaved preview.';
      }
      if (!dialog.open) return;
      copy('Share link', links.url, 'Copy link');
      if (!desktop && !embed) {
        const toggle = document.createElement('button');
        toggle.className = 'fp-btn embed-toggle';
        toggle.textContent = 'Embed';
        dialog.insertBefore(toggle, title);
        toggle.onclick = async () => {
          try {
            if (!dialog.querySelector('.embed-editor')) {
              toggle.disabled = true;
              const generator = await import('./embed-share.js');
              if (!dialog.open) return;
              generator.mount(dialog, links.url, displayName(basenameOf(state.model)));
            }
            const active = dialog.classList.toggle('embedding');
            toggle.textContent = active ? 'Back to link' : 'Embed';
            title.textContent = active ? 'Embed model' : 'Share model';
            if (active) dialog.querySelector<HTMLElement>('#embed-view')?.focus();
          } catch (error: any) {
            status.textContent = 'Could not open the embed generator. ' + error.message;
          } finally { toggle.disabled = false; }
        };
      }
      const qr = await api.createShareQr(links);
      if (!dialog.open) return;
      if (qr) {
        const image = document.createElement('img');
        image.className = 'share-qr';
        image.width = qr.displaySize;
        image.src = qr.png;
        image.alt = 'QR code for this model';
        dialog.insertBefore(image, actions);
        button('Download QR', () => downloadBytes(new TextEncoder().encode(qr.svg), 'flatppl-model-qr.svg', 'image/svg+xml'));
      } else {
        const note = document.createElement('p');
        note.textContent = 'Too large for a QR code. If the browser rejects the link, paste it into Find models in the playground.';
        dialog.insertBefore(note, actions);
      }
    } catch (error: any) {
      if (dialog.open) status.textContent = 'Sharing failed: ' + error.message;
    }
  }

  // Unified source surface: one CodeMirror instance, eagerly mounted
  // at boot, toggled between view-only (readOnly + non-editable) and
  // edit (writable) via the source-pane edit button when allowEdit
  // is true. Replaces the old dual surface (`<pre>` + lazy
  // CodeMirror) so syntax highlighting, hover, find, decorations,
  // and virtual scrolling work uniformly at any file size.
  let sourceEditor: any = null;
  let notebook: ReturnType<NonNullable<Window['FlatPPLWebNotebook']>['mount']> | undefined;
  // The CodeMirror editor in this window. While the source pane lives in
  // another window, sourceEditor is a stand-in (remote-editor.ts) instead.
  let localEditor: any = null;
  let remoteEditor: any = null;
  let editorCallbacks: any = null;
  // Whether the editor is currently in writable mode. Mirrors the
  // toggle button's aria-pressed state and is the gate for the
  // viewer host's `canPersist` / `editSource` hooks (persist is
  // legal only while the user is in edit mode).
  let editEnabled = false;

  // Fallback for hosts without an editor and the active draft's saved baseline.
  let lastRenderedSource: string | null = null;
  let lastSavedSource: string | null = null;

  // The currently loaded model path, so we can short-circuit when a
  // navigation event only changes the focus target. Critical in
  // playground mode: rewriting the editor's content on every target-
  // change would wipe user edits and reset the cursor to the start
  // of the file.
  let lastModel: string | null = null;
  // Every route change supersedes earlier dependency reads, including a
  // target-only change or a return to the fallback source.
  let navigationSeq = 0;

  // Keep the model selected when the reader visits a data file. An edited
  // gallery model must travel with its imports, even while one is in focus.
  let publishedModel: string | null = null;
  let embeddedModel: string | null = null;
  let embeddedTarget: string | null = null;
  const pendingMembers = new Map<string, { root: string; member: string }>();

  // Preview may inspect only the outer ZIP. Retain the requested inner
  // member for Run, without opening it to learn whether it exists.
  async function previewMember(folder: string, root: string, member?: string) {
    previewFolders.add(folder);
    const path = member && await window.FlatPPLWebBundles.select(folder, member);
    pendingMembers.delete(folder);
    if (!path && member && !window.FlatPPLWebBundles.isStandalone?.(root)) pendingMembers.set(folder, { root, member });
    return path || root;
  }

  function frameNotice(message: string, run?: () => void) {
    const notice = document.getElementById('embed-notice')!;
    notice.hidden = !message;
    notice.replaceChildren(message);
    if (run) {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'fp-btn';
      button.textContent = 'Run preview';
      button.onclick = run;
      notice.append(button);
    }
  }

  // Keep consent in the frame. The browser may suppress window.confirm()
  // inside an iframe, and more than one imported file may need approval.
  let approval = Promise.resolve(false);
  function approveEmbed(message: string, label: string) {
    approval = approval.then(() => new Promise<boolean>(resolve => {
      revealPlayground();
      const dialog = document.createElement('dialog');
      dialog.className = 'share-dialog';
      dialog.setAttribute('aria-label', label);
      const text = document.createElement('p');
      text.textContent = message;
      const actions = document.createElement('div');
      actions.className = 'share-actions';
      for (const name of [label, 'Cancel']) {
        const button = document.createElement('button');
        button.className = 'fp-btn';
        button.textContent = name;
        button.onclick = () => dialog.close(name);
        actions.append(button);
      }
      dialog.append(text, actions);
      document.body.append(dialog);
      dialog.onclose = () => {
        dialog.remove();
        resolve(dialog.returnValue === label);
      };
      dialog.showModal();
    }));
    return approval;
  }

  function frameSelection(path: string, target: string | null, source?: string) {
    if (!embed) return;
    if (/\.flatppl$/i.test(path)) embeddedModel = path;
    if (path === embeddedModel) embeddedTarget = target;
    const name = document.getElementById('embed-name')!;
    name.textContent = displayName(basenameOf(path));
    name.title = displayName(path);
    (document.getElementById('embed-open') as HTMLButtonElement).disabled = !embeddedModel;
    if (source !== undefined) {
      const missing = target && !window.FlatPPLWebEditor?.hasBinding(source, target);
      frameNotice(missing ? 'Binding “' + displayName(target) + '” is missing from this model.' : '');
      if (embed.view === 'plots') {
        const select = document.getElementById('embed-quantity') as HTMLSelectElement;
        const bindings: string[] = window.FlatPPLWebEditor.bindingNames(source);
        select.replaceChildren(new Option('Automatic', ''), ...bindings.map(id => new Option(id, id)));
        select.value = missing ? '' : target || '';
        select.hidden = !bindings.length;
        select.onchange = () => window.FlatPPLWebRouter.navigateTo({ model: path, target: select.value || null });
      }
    }
  }

  /** Reveal control characters without changing the path used to open a file. */
  function displayName(text: string): string {
    text = text.replace(/^(?:disk|run)\/[^/]+(?:\/M1\/model)?/, id =>
      projects.get(id.split('/').slice(0,2).join('/'))?.label ?? id);
    return text.replace(/[\u0000-\u001f\u007f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]/g,
      char => '\\u' + char.charCodeAt(0).toString(16).padStart(4, '0'));
  }

  /** Set source silently, restoring a retained draft's baseline when supplied. */
  function showSource(text: any, label?: any, baseline: string | null = text, preview = false) {
    if (sourceHeader) sourceHeader.textContent = displayName(label || 'Source');
    if (!sourceEditor) return;
    // Drop semantic extensions before replacing a possibly inert source.
    // Reconfiguring to FlatPPL first would analyze the previous document.
    sourceEditor.setLanguage?.('unknown');
    sourceEditor.setSource(text);
    // Pick the editor language pack from the active model's path so a
    // .md / .json buffer is highlighted (and folded) on its own terms,
    // not as FlatPPL. The router's model path is authoritative for the
    // file type; `label` is the path on real loads but can be a transient
    // status string ("# Loading …", "error"), so prefer the router.
    if (typeof sourceEditor.setLanguage === 'function') {
      const S = window.FlatPPLWebSurfaces;
      const cur = window.FlatPPLWebRouter
        ? window.FlatPPLWebRouter.parseHash() : { model: null };
      const p = (cur && cur.model) || label;
      if (!preview) sourceEditor.setLanguage(S ? S.typeForPath(p) : 'flatppl');
    }
    // The router sets lastModel after it adopts the resolved bundle.
    window.queueMicrotask(() => {
      notebook?.changeFile();
      if (!embed) tableFileChanged();
    });
    lastRenderedSource = text;
    lastSavedSource = baseline;
    updateDirtyMarker();
  }

  /** Drafts and failed saves remain dirty even while another file is open. */
  function isPathDirty(path: string): boolean {
    if (!path) return false;
    if (window.FlatPPLWebBundles?.has(path) && !window.FlatPPLWebBundles.isSaved(path)) return true;
    const eph = window.FlatPPLWebEphemeral;
    if (eph && eph.has && eph.has(path)) return !desktop || !!eph.get(path) || drafts.has(path);
    const store = window.FlatPPLWebUserStore;
    return drafts.has(path) || !!(store && store.has(path) && !store.isPersisted(path));
  }

  /** True iff anything in the gallery currently holds unsaved
   *  work. Drives the `beforeunload` warning — the browser only
   *  prompts on tab close / reload / external navigation when
   *  this returns true. */
  function hasUnsavedWork(): boolean {
    if (notebook?.hasUnsavedWork()) return true;
    const eph = window.FlatPPLWebEphemeral;
    if (eph && eph.list && eph.list().some((entry: { text: string }) => entry.text.length > 0)) return true;
    const store = window.FlatPPLWebUserStore;
    return drafts.size > 0 || !!(store && store.hasUnpersisted()) || !!window.FlatPPLWebBundles?.hasUnsaved();
  }

  /** Refresh visibility of the source-pane header buttons that
   *  depend on the currently-loaded model. Cheap; called from
   *  applyState (URL changes) and from the user-store subscriber
   *  (so deleting the open file from outside still hides the
   *  delete button). */
  function updateHeaderButtons() {
    if (embed) return;
    const cur = window.FlatPPLWebRouter
      ? window.FlatPPLWebRouter.parseHash() : { model: null };
    const userStore = window.FlatPPLWebUserStore;
    const isUserFile = !!(userStore && cur.model
      && cur.model.indexOf(userStore.USER_PREFIX) === 0
      && (userStore.has(cur.model) || localFiles?.has(cur.model)));
    const history = document.getElementById('desktop-history');
    if (history) history.hidden = !diskFile(cur.model) || !/\.flatppl$/i.test(cur.model);
    const downloadBtn = document.getElementById('download-btn');
    const deleteBtn   = document.getElementById('delete-btn');
    if (downloadBtn) downloadBtn.hidden = !cur.model;
    const shareBtn = document.getElementById('share-btn');
    if (shareBtn) shareBtn.hidden = !cur.model || window.FlatPPLWebSurfaces?.typeForPath(cur.model) !== 'flatppl';
    const saveBtn = document.getElementById('save-btn');
    if (saveBtn && window.FlatPPLWebBundles?.has(cur.model)) saveBtn.hidden = false;
    if (desktop && saveBtn) saveBtn.toggleAttribute('disabled', !!currentBundle?.binary);
    if (deleteBtn) {
      const bundles = window.FlatPPLWebBundles;
      const mounted = bundles?.has(cur.model);
      deleteBtn.hidden = !isUserFile && !mounted;
      const label = mounted
        ? (bundles.isSaved(cur.model) ? 'Delete ' : 'Discard ') + (bundles.isStandalone?.(cur.model) ? 'file' : 'bundle')
        : 'Delete file';
      deleteBtn.title = label;
      deleteBtn.setAttribute('aria-label', label);
    }
    // The whole-module graph view only makes sense for FlatPPL — hide it for
    // Markdown / hs3 / pyhf (and anything without a graph surface) so the
    // button doesn't promise a view those file types can't deliver.
    const showModuleBtn = document.getElementById('show-module-btn');
    if (showModuleBtn) {
      const type = window.FlatPPLWebSurfaces
        ? window.FlatPPLWebSurfaces.typeForPath(cur.model) : 'flatppl';
      showModuleBtn.hidden = !cur.model || type !== 'flatppl';
    }
    // Editor tools button (wrench): the file's tools (Convert to FlatPPL,
    // Export math as …) and the editor's soft wrap toggle.
    const toolsBtn = document.getElementById('tools-btn');
    if (toolsBtn) {
      toolsBtn.hidden = toolsMenuItems(cur.model).length === 0;
    }
    // The header filename is click/F2-renamable for user/ files only.
    if (sourceHeader) {
      sourceHeader.classList.toggle('renamable', isUserFile);
      sourceHeader.title = isUserFile ? 'Rename (F2)' : '';
    }
  }

  function onDownloadClick() {
    const cur = window.FlatPPLWebRouter.parseHash();
    if (cur && cur.model) return downloadFile(cur.model);
  }

  function onDeleteClick() {
    const cur = window.FlatPPLWebRouter.parseHash();
    if (!cur || !cur.model) return;
    if (window.FlatPPLWebBundles?.has(cur.model)) return deleteBundle(cur.model);
    return removeLocal(cur.model, false);
  }

  async function deleteBundle(path: string) {
    const bundles = window.FlatPPLWebBundles;
    const saved = bundles.isSaved(path);
    const label = bundles.isStandalone?.(path) ? 'file' : 'whole bundle';
    if (!window.confirm((saved ? 'Delete' : 'Discard') + ' this ' + label + '?')) return;
    const folder = bundles.folder(path);
    try {
      await (saved ? bundles.remove(path) : bundles.discard(path));
      shareOrigins.delete(folder);
      archiveOrigins.delete(folder);
      previewFolders.delete(folder);
      for (const key of drafts.keys()) if (inBundle(key, folder)) drafts.delete(key);
      if (inBundle(window.FlatPPLWebRouter.parseHash().model, folder)) {
        window.FlatPPLWebRouter.navigateTo({ model: manifest?.entries?.[0]?.path });
      }
    } catch (error: any) { showToast('Cannot remove ' + label + ': ' + error.message); }
  }

  async function saveLocal(path: string, text: string) {
    try {
      const baseline = drafts.get(path)?.baseline;
      await localFiles.save(path, text);
      const current = window.FlatPPLWebRouter.parseHash();
      const latest = editorBufferFor(path) ?? baseline;
      if (latest === text || latest == null) drafts.delete(path);
      else drafts.set(path, { source: latest, baseline: text });
      if (lastModel === path) lastSavedSource = text;
      renderTree(current.model);
      updateDirtyMarker();
    } catch (error: any) { showToast('Save failed: ' + error.message); }
  }

  function revealFolder(path: string) {
    if (fileFilter) fileFilter.value = '';
    revealFile(path + '/');
    const header = fileTree.querySelector('[data-folder="' + CSS.escape(path) + '"]');
    header?.focus();
  }

  /** Edit the name in place. Keep a file's extension outside the selection. */
  function renameRow(path: string, folder: boolean) {
    const row = fileTree.querySelector(folder ? '[data-folder="' + CSS.escape(path) + '"]'
      : '.file-list-link[data-path="' + CSS.escape(path) + '"]');
    if (!row) return;
    const input = document.createElement('input');
    input.type = 'text';
    input.className = 'rename-input';
    input.value = basenameOf(path);
    input.setAttribute('aria-label', folder ? 'Folder name' : 'File name');
    row.replaceWith(input);
    input.focus();
    const dot = input.value.lastIndexOf('.');
    input.setSelectionRange(0, !folder && dot > 0 ? dot : input.value.length);
    let done = false;
    function finish(commit: boolean) {
      if (done || !input.isConnected) return;
      done = true;
      const name = input.value.trim();
      input.replaceWith(row);
      if (commit && name && name !== basenameOf(path)) {
        if (folder) void renameLocal(path, name);
        else renameUserFile(path, name);
      }
    }
    input.addEventListener('keydown', ev => {
      if (ev.key !== 'Enter' && ev.key !== 'Escape') return;
      ev.preventDefault();
      ev.stopPropagation();
      finish(ev.key === 'Enter');
      row.focus();
    });
    input.addEventListener('blur', () => finish(true));
  }

  async function createLocal(parent: string, folder: boolean) {
    const name = (await promptName(folder ? 'New folder name' : 'New file name', folder ? 'Untitled' : 'untitled.flatppl'))?.trim();
    if (!name) return;
    try {
      const path = await localFiles.create(parent, name, folder);
      if (folder) revealFolder(path);
      else {
        if (!editEnabled) setEditMode(true);
        window.FlatPPLWebRouter.navigateTo({ model: path });
      }
    } catch (error: any) { showToast(error.message); }
  }

  async function renameLocal(path: string, name: string) {
    try {
      const dest = await localFiles.rename(path, name);
      if (dest === path) return;
      notebook?.moveDraft(path, dest);
      const moved = (key: string) => key === path || key?.startsWith(path + '/');
      const root = path.split('/').slice(0, 2).join('/') + '/';
      for (const [key, draft] of Array.from(drafts)) {
        if (!key.startsWith(root)) continue;
        const source = localFiles.renameReferences(draft.source, key, path, dest);
        const baseline = draft.baseline === null ? null : localFiles.renameReferences(draft.baseline, key, path, dest);
        const next = moved(key) ? dest + key.slice(path.length) : key;
        drafts.delete(key);
        if (source !== baseline) drafts.set(next, { source, baseline });
      }
      const current = window.FlatPPLWebRouter.parseHash();
      if (moved(current.model)) {
        window.FlatPPLWebRouter.navigateTo({ model: dest + current.model.slice(path.length), target: current.target });
      } else {
        if (current.model?.startsWith(root)) {
          lastModel = null;
          await applyState(current);
        }
        if (localFiles.read(dest)) revealFile(dest, true);
        else revealFolder(dest);
      }
    } catch (error: any) { showToast('Rename failed: ' + error.message); }
  }

  async function removeLocal(path: string, folder: boolean) {
    const loose = !folder && window.FlatPPLWebUserStore?.has(path);
    const paths = loose ? [path] : localFiles.paths(path);
    const count = paths.length;
    const label = folder ? 'folder "' + basenameOf(path) + '" and its ' + count + (count === 1 ? ' file' : ' files')
      : 'file "' + basenameOf(path) + '"';
    if (!window.confirm('Delete ' + label + '? This cannot be undone.')) return;
    if (loose) return deleteUserFile(path, null);
    try {
      await localFiles.remove(path);
      for (const file of paths) drafts.delete(file);
      const current = window.FlatPPLWebRouter.parseHash();
      if (paths.includes(current.model)) {
        const parent = path.slice(0, path.lastIndexOf('/'));
        const siblings = localFiles.paths(parent);
        const next = siblings.find((p: string) => p.endsWith('.flatppl')) || siblings[0]
          || localFiles.list().find((item: TreeEntry) => !item.path.endsWith('/'))?.path || window.FlatPPLWebUserStore?.list()[0]?.path || manifest?.entries?.[0]?.path;
        window.FlatPPLWebRouter.navigateTo({ model: next });
      } else if (paths.some((file: string) => currentBundle?.files?.[file])) {
        lastModel = null;
        await applyState(current);
      }
    } catch (error: any) { showToast('Delete failed: ' + error.message); }
  }

  /** Rename a user/ file to a new basename. The extension/type is kept
   *  (renaming user/x.flatppl → user/x.md would silently swap the surface),
   *  collisions are refused with a toast, and the active view follows the
   *  file if it was the one renamed. Entry point for the tree context
   *  menu, F2, and the inline-editable header. */
  function renameUserFile(oldPath: any, newBase: any) {
    const userStore = window.FlatPPLWebUserStore;
    const S = window.FlatPPLWebSurfaces;
    if (!userStore || !oldPath) return;
    newBase = (newBase == null ? '' : String(newBase)).trim();
    if (!newBase) return;
    if (localFiles?.has(oldPath)) {
      if (S && S.typeForPath(newBase) !== S.typeForPath(oldPath)) {
        showToast('Keep the same file extension when renaming.');
        return;
      }
      void renameLocal(oldPath, newBase);
      return;
    }
    const newPath = userStore.USER_PREFIX + newBase;
    if (newPath === oldPath) return;
    if (S && S.typeForPath(newPath) !== S.typeForPath(oldPath)) {
      showToast('Keep the same file extension when renaming.');
      return;
    }
    if (userStore.has(newPath) || window.FlatPPLWebBundles?.has(newPath) || localFiles?.has(newPath)) {
      showToast('"' + newBase + '" already exists.');
      return;
    }
    if (!userStore.rename(oldPath, newPath)) {
      showToast('Rename failed.');
      return;
    }
    const draft = drafts.get(oldPath);
    if (draft) { drafts.set(newPath, draft); drafts.delete(oldPath); }
    notebook?.moveDraft(oldPath, newPath);
    const cur = window.FlatPPLWebRouter.parseHash();
    if (cur && cur.model === oldPath) {
      window.FlatPPLWebRouter.navigateTo({ model: newPath, target: cur.target || null });
    }
  }

  /** Turn the source-pane header's filename into an inline editor for the
   *  active user/ file (triggered by F2 or a click on the header). Enter
   *  commits, Escape / blur cancels. No-op for read-only / non-user files.
   *  The `user/` prefix shows as static text; only the basename is edited. */
  function startHeaderRename() {
    if (!sourceHeader) return;
    const userStore = window.FlatPPLWebUserStore;
    const cur = window.FlatPPLWebRouter.parseHash();
    const model = cur && cur.model;
    if (!userStore || !model
        || model.indexOf(userStore.USER_PREFIX) !== 0 || (!userStore.has(model) && !localFiles?.has(model))) return;
    if (sourceHeader.querySelector('input')) return;  // already editing
    const base = basenameOf(model);
    const prevText = sourceHeader.textContent;
    sourceHeader.textContent = '';
    const prefix = document.createElement('span');
    prefix.className = 'rename-prefix';
    prefix.textContent = model.slice(0, -base.length);
    const input = document.createElement('input');
    input.type = 'text';
    input.setAttribute('aria-label', 'File name');
    input.className = 'rename-input';
    input.value = base;
    input.spellcheck = false;
    sourceHeader.appendChild(prefix);
    sourceHeader.appendChild(input);
    input.focus();
    const dot = base.lastIndexOf('.');
    input.setSelectionRange(0, dot > 0 ? dot : base.length);   // select the stem
    let done = false;
    function finish(commit: boolean) {
      if (done) return;
      done = true;
      const val = input.value;
      // Restore the static header; a successful rename re-navigates and
      // re-labels it anyway, so this only matters on cancel.
      if (sourceHeader) sourceHeader.textContent = prevText;
      if (commit) renameUserFile(model, val);
    }
    input.addEventListener('keydown', function (e: any) {
      if (e.key === 'Enter') { e.preventDefault(); finish(true); }
      else if (e.key === 'Escape') { e.preventDefault(); finish(false); }
    });
    input.addEventListener('blur', function () { finish(false); });
  }

  // --- The flatppl-wasm-api artifact (lazy wasm) --------------------------
  //
  // One artifact for Formula, Convert (pyhf / HS3 → FlatPPL), the viewer's
  // math pane (`render_math`, loaded by the viewer itself through
  // `__FLATPPL_CONFIG__.wasmApiUrl`) and the "Export math as …" tools
  // (`export_math`). It is provisioned into vendor/ by the build ONLY when
  // available (sibling wasm-pack build, or a CI-staged artifact). Absent ⇒
  // convertAvailable stays false and every affordance that needs it stays
  // hidden, so the gallery degrades cleanly with no broken button.
  let convertAvailable = false;
  let _wasmApi: any = null;
  let _wasmApiLoading: Promise<any> | null = null;
  // Glue path in a variable so tsc treats the import as runtime-only (no
  // compile-time resolution of the build-provisioned, possibly-absent glue).
  const _wasmGluePath = './vendor/flatppl_wasm_api.js';

  /** The initialised wasm API module (its exports: convert, render_math,
   *  export_math), imported once on first use. */
  async function loadWasmApi() {
    if (_wasmApi) return _wasmApi;
    // One init at a time: two first calls (Convert and an export, say) must
    // share the instantiation, not each run it.
    if (!_wasmApiLoading) {
      _wasmApiLoading = (async () => {
        // Dynamic ESM import of the wasm-pack `--target web` glue, resolved at
        // runtime against the page (app.js is a classic script; esbuild's
        // transform leaves import() untouched). default() runs the wasm init.
        const mod: any = await import(_wasmGluePath);
        if (mod && typeof mod.default === 'function') await mod.default();
        _wasmApi = mod;
        return mod;
      })().catch((e) => { _wasmApiLoading = null; throw e; });
    }
    return _wasmApiLoading;
  }

  const formulaFile = /\.(csv|tsv|wsv|txt|jsonl?|ndjson|arrows?|ipc|feather)$/i;

  function openFormula(path?: string) {
    try {
      const tables = fileRoots().flatMap(folderPaths)
        .filter(key => formulaFile.test(key) && !previewFolders.has(window.FlatPPLWebBundles?.folder(key))
          && !/\.(?:hs3|pyhf)\.json$|\/recipe\.json$/i.test(key))
        .map(key => new Option(displayName(key), key));
      window.FlatPPLWebFormula.open(loadWasmApi, {
        path, tables, read: key => window.FlatPPLWebResolver.readBytes(key, draftSnapshot()),
      }, async (name, files) => {
        const root = await localFiles.add(localFiles.freshName(name), files);
        if (fileFilter) fileFilter.value = '';
        revealFolder(root);
        if (!editEnabled) setEditMode(true);
        window.FlatPPLWebRouter.navigateTo({ model: root + '/model.flatppl', target: 'Pi_post' });
        showToast('Created ' + root + '.');
      });
    } catch (error: any) { showToast(error.message); }
  }

  // --- Export math as a document (via flatppl-wasm-api `export_math`) ------
  //
  // The model's mathematics as a whole document — HTML (MathML), Markdown,
  // LaTeX or Typst — saved into the user area and opened; design:
  // flatppl-dev/math-view-design.md §4 "Whole documents". The catalogue,
  // the request and the file name come from the viewer's contract layer
  // (FlatPPLViewer.mathExport) so this host and VS Code derive them alike.
  // The source is the editor buffer when the file is the one being edited
  // (what the math pane renders), else the stored text; the dependency
  // bundle is the same map the viewer gets.

  /** Text of `path` as the user sees it: the live editor buffer when
   *  `path` is the active file (edits included), null otherwise. */
  function editorBufferFor(path: string): string | null {
    const cur = window.FlatPPLWebRouter.parseHash();
    if (sourceEditor && cur && cur.model === path && lastModel === path) return sourceEditor.getSource();
    return drafts.get(path)?.source ?? null;
  }

  async function exportMathDocument(srcPath: string, format: string) {
    const userStore = window.FlatPPLWebUserStore;
    const mathExport = window.FlatPPLViewer && window.FlatPPLViewer.mathExport;
    if (!userStore || !mathExport) return;
    try {
      // The buffer as edited walks its own load_module deps; the stored text
      // tells whether those edits are unsaved.
      const buffer = editorBufferFor(srcPath);
      const bundle = await resolveSnapshot(srcPath);
      if (!bundle || typeof bundle.primarySource !== 'string') {
        showToast('Could not read ' + srcPath + '.');
        return;
      }
      const api = await loadWasmApi();
      if (typeof api.export_math !== 'function') {
        showToast('Math export is not available in this build.');
        return;
      }
      const request = mathExport.buildRequest({
        source: bundle.primarySource,
        path: bundle.primaryPath,
        bundleSources: bundle.sources,
        bundleFiles: bundle.files,
        bundleResolutions: bundle.resolutions,
        document: format,
      });
      const presentation = window.FlatPPLWebNotebook?.presentation(bundle.primaryPath);
      const out = api.export_math(JSON.stringify({ ...request, presentation }));
      // A derived file with a fixed name (`<stem>.<ext>`, as VS Code writes
      // beside the source): a repeat export replaces it after asking, it
      // never piles up numbered copies.
      const output = mathExport.fileName(srcPath, format);
      const dest = userStore.has('user/' + output) ? 'user/' + output : userStore.pathForUpload(output);
      if (userStore.has(dest) && !window.confirm('Replace "' + dest + '"?')) return;
      const persisted = userStore.save(dest, out, { parent: null });
      // Opening the result replaces the editor content. With unsaved edits in
      // the buffer that would throw them away, so then the file only appears
      // under User for the user to open.
      const dirty = buffer !== null && buffer !== (await window.FlatPPLWebResolver.resolveBundle(srcPath)).primarySource;
      let note = persisted ? '' : ' (for this session only: browser storage is full)';
      if (dirty) {
        showToast('Exported → ' + dest + note + '. Open it under User; your unsaved edits stay here.');
      } else {
        showToast('Exported → ' + dest + note + '.');
        window.FlatPPLWebRouter.navigateTo({ model: dest });
      }
    } catch (e: any) {
      console.error('[@flatppl/web] math export failed:', e);
      showToast('Export failed: ' + ((e && e.message) || e));
    }
  }

  function chooseConversion() {
    const picker = document.createElement('input');
    picker.type = 'file';
    picker.accept = '.json,.hs3,.pyhf';
    picker.onchange = () => {
      const file = picker.files?.[0];
      if (file) void convertToFlatppl(file.name, file);
    };
    picker.click();
  }

  /** Convert the selected local file directly, or use the current editor draft. */
  async function convertToFlatppl(srcPath: string, file?: File) {
    const type = window.FlatPPLWebSurfaces.typeForPath(srcPath);
    const name = basenameOf(srcPath).replace(/(?:\.(?:pyhf|hs3))?\.json$|\.(?:pyhf|hs3|flatppl)$/i, '');
    const store = window.FlatPPLWebUserStore;
    try {
      const input = file ?? editorBufferFor(srcPath)
        ?? (await window.FlatPPLWebResolver.resolveBundle(srcPath)).primarySource;
      showToast('Converting ' + basenameOf(srcPath) + '…');
      const result = await new Promise<{ archive: Uint8Array } | { source: string }>((resolve, reject) => {
        const worker = new Worker(new URL('convert-worker.js', document.baseURI), { type: 'module' });
        worker.onmessage = ({ data }) => {
          worker.terminate();
          if (data.error) reject(new Error(data.error));
          else resolve(data);
        };
        worker.onerror = event => { worker.terminate(); reject(new Error(event.message)); };
        worker.postMessage({ input, type });
      });
      if ('archive' in result) {
        const opened = await window.FlatPPLWebBundles.open(result.archive, name + '.zip',
          (folder: string) => !Array.from(drafts.keys()).some(path => inBundle(path, folder)));
        window.FlatPPLWebRouter.navigateTo({ model: opened.path });
        showToast(opened.reused ? 'Opened the matching saved model.' : 'Converted. Choose Save to keep the model.');
      } else {
        const dest = store.pathForUpload(name + '.flatppl');
        const persisted = store.save(dest, result.source, { parent: null });
        showToast('Converted → ' + dest + (persisted ? '.' : '. Save failed — draft kept in this tab.'));
        window.FlatPPLWebRouter.navigateTo({ model: dest });
      }
    } catch (e: any) {
      console.error('[@flatppl/web] convert failed:', e);
      showToast('Convert failed: ' + ((e && e.message) || e));
    }
  }

  function onEntrySaveClick(path: string) {
    if (window.FlatPPLWebBundles?.has(path)) { void saveBundle(path); return; }
    const text = editorBufferFor(path)
      ?? window.FlatPPLWebEphemeral?.get(path)
      ?? window.FlatPPLWebUserStore?.getSource(path);
    if (text != null) saveFile(path, text);
  }

  function onEntryRevertClick(path: string) {
    if (window.FlatPPLWebBundles?.has(path)) {
      const kind = window.FlatPPLWebBundles.isStandalone?.(path) ? 'file' : 'bundle';
      if (!window.confirm('Discard unsaved changes to this ' + kind + '?')) return;
      const folder = window.FlatPPLWebBundles.folder(path);
      for (const key of drafts.keys()) if (inBundle(key, folder)) drafts.delete(key);
      void window.FlatPPLWebBundles.discard(path).then(() => {
        shareOrigins.delete(folder);
        archiveOrigins.delete(folder);
        previewFolders.delete(folder);
        if (!inBundle(window.FlatPPLWebRouter.parseHash().model, folder)) return;
        lastModel = null;
        if (window.FlatPPLWebBundles.has(path)) void applyState(window.FlatPPLWebRouter.parseHash());
        else window.FlatPPLWebRouter.navigateTo({ model: manifest?.entries?.[0]?.path });
      });
      return;
    }
    if (!window.confirm('Discard unsaved changes to "' + basenameOf(path) + '"?')) return;
    const cur = window.FlatPPLWebRouter.parseHash();
    const eph = window.FlatPPLWebEphemeral;
    const store = window.FlatPPLWebUserStore;
    drafts.delete(path);
    if (eph?.has(path)) eph.remove(path);
    else if (store?.has(path)) store.revert(path);
    renderTree(cur.model);
    if (cur.model !== path) return;
    lastModel = null;
    if (path.startsWith('new/') || (path.startsWith('user/') && !store?.has(path) && !localFiles?.has(path))) {
      const fallback = manifest?.entries?.[0]?.path || null;
      window.FlatPPLWebRouter.navigateTo({ model: fallback });
    } else {
      applyState(cur);
    }
  }

  // Was the current model dirty on the previous keystroke? Used to
  // avoid redrawing the whole file tree on every keystroke — the
  // sidebar's save/revert icons only need to flip when the dirty
  // status changes, not when a single character ticks the
  // already-dirty buffer further.
  let _wasDirty = false;

  /** Keep save state visible even after leaving edit mode or changing files. */
  function updateDirtyMarker() {
    const cur = window.FlatPPLWebRouter.parseHash();
    const store = window.FlatPPLWebUserStore;
    const dirty = isPathDirty(cur.model);
    const failed = !!(cur.model && store?.has(cur.model) && !store.isPersisted(cur.model));
    if (sourceHeader) {
      const label = (sourceHeader.textContent || '').replace(/^\* /, '');
      sourceHeader.textContent = (dirty ? '* ' : '') + label;
    }
    const status = document.getElementById('source-status');
    if (status) status.textContent = failed ? 'Save failed — kept in this tab'
      : dirty ? 'Unsaved draft' : diskFile(cur.model) ? 'On disk' : store?.has(cur.model) || localFiles?.has(cur.model) || window.FlatPPLWebBundles?.isSaved(cur.model) ? (desktop ? 'Saved in FlatPPL' : 'Saved in this browser') : '';
    const error = document.getElementById('save-error');
    if (error) error.hidden = !failed;
    const message = document.getElementById('save-error-message');
    if (message && failed) message.textContent = 'Browser storage is full or unavailable. Download your draft or retry saving before closing this tab.';
    const saveBtn = document.getElementById('save-btn');
    if (saveBtn) saveBtn.setAttribute('data-dirty', String(dirty));
    const welcome = document.getElementById('welcome-actions');
    if (welcome) {
      welcome.hidden = !!embed || !sourceEditor || sourceEditor.getSource().trim().length > 0
        || !!(document.getElementById('surface-root')?.classList.contains('cp-open'));
      const logo = document.getElementById('welcome-logo');
      if (logo && !welcome.hidden) welcomeLogo ??= mountLogo(logo);
      const surface = document.getElementById('surface-root');
      if (surface) surface.hidden = !welcome.hidden;
    }
    if (dirty !== _wasDirty) {
      _wasDirty = dirty;
      renderTree(cur.model);
    }
  }

  /** Replace the text title with the logo drawing, chalk dust off. The text stays if the load fails. */
  async function mountLogo(el: HTMLElement): Promise<void> {
    try {
      const response = await fetch('theme/assets/logo-master.svg');
      if (!response.ok) return;
      const svg = new DOMParser()
        .parseFromString(await response.text(), 'image/svg+xml').documentElement;
      if (svg.nodeName !== 'svg') return;
      svg.setAttribute('data-chalk', 'off');
      svg.setAttribute('aria-hidden', 'true');
      el.replaceChildren(svg);
    } catch { /* keep the text title */ }
  }

  /** Tiny debounce: collapse rapid calls into one delayed call.
      Used by the playground's onChange path so the viewer re-renders
      after the user pauses typing rather than on every keystroke. */
  function debounce(fn: (...args: any[]) => void, ms: number): (...args: any[]) => void {
    let t: any = null;
    return function (...args: any[]) {
      if (t) clearTimeout(t);
      t = setTimeout(function () { t = null; fn.apply(null, args); }, ms);
    };
  }

  // Edit-mode state, persisted across reloads (only when the deploy
  // allows editing in the first place — see EDIT_STORAGE_KEY).
  const EDIT_STORAGE_KEY = 'flatppl-web-edit-on';
  function readEditPref() {
    try { return window.localStorage && window.localStorage.getItem(EDIT_STORAGE_KEY) === '1'; }
    catch (_) { return false; }
  }
  function writeEditPref(on: any) {
    try { if (window.localStorage) window.localStorage.setItem(EDIT_STORAGE_KEY, on ? '1' : '0'); }
    catch (_) {}
  }

  /** Wire the edit-toggle button. Called once at boot, after the
   *  editor has been mounted. The button stays hidden when the
   *  deploy config has allowEdit=false (read-only-only deploys).
   *  Restores the user's last edit-mode preference from
   *  localStorage so it survives reloads. */
  function setupEditToggle() {
    const cfg = window.__FLATPPL_CONFIG__ || {};
    if (embed) {
      setEditMode(!!cfg.allowEdit && embed.edit);
      return;
    }
    const toggleBtn = document.getElementById('edit-toggle');
    if (!toggleBtn) return;
    if (!cfg.allowEdit) return;
    toggleBtn.hidden = false;
    toggleBtn.addEventListener('click', function () {
      setEditMode(!editEnabled);
    });
    const saveBtn = document.getElementById('save-btn');
    if (saveBtn) {
      saveBtn.addEventListener('click', handleSave);
    }
    if (desktop || readEditPref()) setEditMode(true);
  }

  /** Switch the source editor between view (readOnly + non-editable)
   *  and edit (writable + editable). Same instance throughout — the
   *  doc, selection, history, and decorations all persist across the
   *  toggle. */
  function setEditMode(on: any) {
    if (!sourceEditor) return;
    const toggleBtn = document.getElementById('edit-toggle');
    const saveBtn   = document.getElementById('save-btn');
    editEnabled = !!on && (!embed || !!window.__FLATPPL_CONFIG__?.allowEdit);
    notebook?.readOnly(!editEnabled);
    sourceEditor.setReadOnly(!editEnabled || !lastModel || !!currentBundle?.binary);
    if (toggleBtn) toggleBtn.setAttribute('aria-pressed', editEnabled ? 'true' : 'false');
    // Save action only makes sense in edit mode. The Ctrl/Cmd-S
    // keymap binding stays installed at all times (it's a single
    // CodeMirror keymap entry) — handleSave's own guard turns
    // out-of-mode invocations into no-ops.
    if (saveBtn) saveBtn.hidden = !editEnabled && !window.FlatPPLWebBundles?.has(lastModel);
    if (!embed) writeEditPref(editEnabled);
    updateDirtyMarker();
  }

  /** Default user/ filename suggestion for forking a read-only
   *  file: `user/<stem>-modified.flatppl`, with a numeric suffix
   *  bumped (-modified2, -modified3, ...) until the result is
   *  free. The user can edit the suggestion in the save prompt. */
  function suggestForkName(origPath: string): string {
    const userStore = window.FlatPPLWebUserStore;
    if (!userStore) return 'user/' + basenameOf(origPath);
    const base = basenameOf(origPath);
    const dot  = base.lastIndexOf('.');
    const stem = dot > 0 ? base.slice(0, dot) : base;
    const ext  = dot > 0 ? base.slice(dot)    : '.flatppl';
    let candidate = userStore.USER_PREFIX + stem + '-modified' + ext;
    if (!userStore.has(candidate)) return candidate;
    let n = 2;
    for (;;) {
      candidate = userStore.USER_PREFIX + stem + '-modified' + n + ext;
      if (!userStore.has(candidate)) return candidate;
      n += 1;
    }
  }

  /** Name a saved copy, preserving its type and confirming an overwrite. */
  async function promptForUserPath(origPath: string): Promise<string | null> {
    const userStore = window.FlatPPLWebUserStore;
    if (!userStore) return null;
    const suggested = suggestForkName(origPath);
    const raw = await promptName(
      'Save your edits as (the original "' + origPath
      + '" stays unchanged):',
      basenameOf(suggested));
    if (raw == null) return null;
    let typed = raw.trim();
    if (!typed) return null;
    if (typed.indexOf(userStore.USER_PREFIX) !== 0) {
      typed = userStore.USER_PREFIX + typed;
    }
    const S = window.FlatPPLWebSurfaces;
    if (S && S.typeForPath(typed) !== S.typeForPath(origPath)) {
      window.alert('Keep the same file extension when saving a copy.');
      return null;
    }
    if (window.FlatPPLWebBundles?.has(typed) || localFiles?.has(typed)) {
      window.alert('A file or bundle already uses this name: ' + typed);
      return null;
    }
    if (userStore.has(typed)) {
      if (!window.confirm('"' + typed + '" already exists. Overwrite?')) {
        return null;
      }
    }
    return typed;
  }

  const pendingCopies = new Set<string>();

  /** Save an edited example as a complete, independent analysis. Explicit
   * Duplicate leaves even a dirty original alone. Never move a later edit. */
  async function copyFile(path: string, saveText?: string) {
    if (pendingCopies.has(path)) return;
    const bundles = window.FlatPPLWebBundles;
    const store = window.FlatPPLWebUserStore;
    const snapshot = draftSnapshot();
    const revision = editRevision;
    const seq = navigationSeq;
    pendingCopies.add(path);
    try {
      const saving = saveText !== undefined;
      const filename = basenameOf(path);
      const ext = filename.match(/(?:\.(?:hs3|pyhf))?\.[^.]+$/i)?.[0] || '';
      const stem = ext ? filename.slice(0, -ext.length) : filename;
      const name = saving ? (await promptName('Save the model, imports and data in a new folder:',
        localFiles.copyName(path)))?.trim() : localFiles.copyName(stem);
      if (!name) return;
      if (saving) snapshot[path] = saveText;
      const resolver = window.FlatPPLWebResolver;
      let target: string;
      let persisted = true;
      if (!saving && localFiles.has(path)) {
        target = await localFiles.duplicate(path, snapshot);
      } else if (/\.zip$/i.test(path)) {
        target = await bundles.save(await resolver.readBytes(path, snapshot), name);
      } else {
        const graph = await resolver.resolveBundle(path, undefined, { drafts: snapshot, strict: true });
        if (saving || graph.binary || (/\.flatppl$/i.test(path) && window.FlatPPLEngine.sourceDependencies(graph.primarySource).length)) {
          const root = await localFiles.add(name, resolver.modelFiles(path, graph));
          target = root + '/' + filename;
        } else {
          target = store.pathForUpload(name + ext);
          persisted = store.save(target, graph.primarySource);
        }
      }
      const current = window.FlatPPLWebRouter.parseHash();
      if (seq === navigationSeq && revision === editRevision) {
        if (saving) notebook?.moveDraft(path, target);
        if (saving && drafts.get(path)?.source === saveText) drafts.delete(path);
        if (saving && current.model !== path) revealFile(target);
        else {
          if (fileFilter) fileFilter.value = '';
          window.FlatPPLWebRouter.navigateTo({ model: target, target: current.model === path ? current.target : null });
        }
      }
      showToast(persisted ? (saving ? 'Saved ' : 'Copied to ') + target : 'Save failed. Copy kept in this tab.');
    } catch (error: any) {
      showToast((saveText !== undefined ? 'Save' : 'Copy') + ' failed: ' + error.message);
    } finally { pendingCopies.delete(path); }
  }

  /** Save explicitly. Failed writes remain in the store's in-memory fallback. */
  async function saveFile(path: string, text: string) {
    if (diskFile(path)) return saveToDisk(path, text);
    if (desktop && !path.startsWith('user/') && !window.FlatPPLWebBundles.has(path)) return saveAs(path, text);
    if (window.FlatPPLWebBundles?.has(path)) { void saveBundle(path); return; }
    const store = window.FlatPPLWebUserStore;
    if (!store || !(window.__FLATPPL_CONFIG__ || {}).allowEdit) return;
    const cur = window.FlatPPLWebRouter.parseHash();
    if (localFiles?.has(path)) { void saveLocal(path, text); return; }
    const fromTree = fileTree?.contains(document.activeElement);
    let target = path;
    if (path.startsWith('new/')) target = store.pathForUpload(basenameOf(path));
    else if (!path.startsWith(store.USER_PREFIX)) {
      if (/\.flatppl$/i.test(path) && window.FlatPPLEngine.sourceDependencies(text).length) {
        void copyFile(path, text);
        return;
      }
      const chosen = await promptForUserPath(path);
      if (chosen == null) return;
      target = chosen;
    }
    const persisted = store.has(target)
      ? store.updateSource(target, text) : store.save(target, text, { parent: null });
    notebook?.moveDraft(path, target);
    drafts.delete(path);
    drafts.delete(target);
    if (window.FlatPPLWebEphemeral?.has(path)) window.FlatPPLWebEphemeral.remove(path);
    if (cur.model === path) {
      if (target !== path) window.FlatPPLWebRouter.navigateTo({ model: target, target: cur.target });
      else {
        lastSavedSource = text;
        updateDirtyMarker();
      }
    } else if (cur.model === target) {
      lastModel = null;
      applyState(cur);
    }
    renderTree(cur.model === path ? target : cur.model);
    revealFile(target);
    if (fromTree) {
      const link = Array.from(fileTree.querySelectorAll('.file-list-link'))
        .find((el: any) => el.dataset.path === target) as HTMLElement | undefined;
      link?.focus({ preventScroll: true });
    }
    if (!persisted && cur.model !== path) showToast('Save failed for ' + basenameOf(target) + '. Draft kept in this tab.');
  }

  function handleSave() {
    if (embed) return;
    const cur = window.FlatPPLWebRouter.parseHash();
    if (!sourceEditor || !cur.model || lastModel !== cur.model) return;
    if (desktop && currentBundle?.binary) return showToast('This file is read-only.');
    if (notebook?.showSaveMenu()) return;
    saveFile(cur.model, sourceEditor.getSource());
  }

  function showError(label: any, err: any) {
    const msg = '# Error\n# ' + (err && err.message || String(err));
    if (embed) {
      lastModel = null;
      sourceEditor?.setReadOnly(true);
      layout?.setPreview(true);
      frameNotice(err?.message || String(err));
      showSource(msg, label || 'error', msg, true);
      return;
    }
    showSource(msg, label || 'error');
    if (viewer && typeof viewer.update === 'function') viewer.update(msg);
  }

  // localStorage key + helpers for folder open/closed state.
  // Default expansion: examples open, test-cases collapsed, user
  // open iff non-empty. Once the user toggles a folder we remember
  // their choice so reloads don't fight muscle memory.
  const FOLDER_STATE_KEY = 'flatppl-web:folder-open';
  function readFolderState(): Record<string, boolean | undefined> {
    if (embed) return Object.create(null);
    try {
      const raw = window.localStorage && window.localStorage.getItem(FOLDER_STATE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === 'object') {
          return Object.assign(Object.create(null), Object.fromEntries(
            Object.entries(parsed).filter(([, value]) => typeof value === 'boolean')
          ));
        }
      }
    } catch (_) {}
    return Object.create(null);
  }
  function writeFolderState(state: Record<string, boolean>) {
    if (embed) return;
    try {
      if (window.localStorage) {
        window.localStorage.setItem(FOLDER_STATE_KEY, JSON.stringify(state));
      }
    } catch (_) {}
  }
  function basenameOf(path: string): string {
    const i = path.lastIndexOf('/');
    return i < 0 ? path : path.slice(i + 1);
  }

  type TreeEntry = { path: string; title?: string; description?: string; doc?: string };
  type FileFolder = {
    key: string; label: string; kind: string; parent: FileFolder | null;
    folders: FileFolder[]; entries: TreeEntry[]; count: number; original?: FileFolder;
  };
  const folderState = readFolderState();
  let corpusFolders: FileFolder[] = [];
  const corpusPaths = new Map<string, { entry: TreeEntry; folder: FileFolder }>();
  let searchQuery = '';
  const searchOpen = new Map<string, boolean>();

  function makeFolder(key: string, label: string, kind: string, entries: TreeEntry[] = [], parent: FileFolder | null = null): FileFolder {
    return { key, label, kind, parent, entries, folders: [], count: entries.length };
  }

  /** Bundle members use the same folder tree as published collections. */
  function localFolder(key: string, label: string, entries: TreeEntry[]): FileFolder {
    const root = makeFolder(key, label, key);
    const folders = new Map([[key, root]]);
    const start = key.split('/').length + (key.startsWith('run/') ? 2 : 0);
    for (const entry of entries) {
      let parent = root;
      for (const part of entry.path.split('/').slice(start, -1)) {
        const childKey = parent.key + '/' + part;
        let child = folders.get(childKey);
        if (!child) {
          child = makeFolder(childKey, part, key, [], parent);
          folders.set(childKey, child);
          parent.folders.push(child);
        }
        parent = child;
      }
      if (entry.path.endsWith('/')) continue;
      parent.entries.push(entry);
      for (let node: FileFolder | null = parent; node; node = node.parent) node.count++;
    }
    return root;
  }

  /** The published corpus is immutable during a page visit. Index its paths
   * once so reveal walks ancestors, and redraw never rebuilds the hierarchy. */
  function buildCorpusTree() {
    corpusPaths.clear();
    const collections = manifest?.collections;
    const roots = (collections || [{ path: 'examples', title: 'Examples' }])
      .map((entry: any) => makeFolder(entry.path, entry.title, 'examples')) as FileFolder[];
    const testCases = makeFolder('test-cases', 'Test cases', 'test-cases');
    const folders = new Map<string, FileFolder>(roots.map(folder => [folder.key, folder]));
    for (const entry of manifest?.entries || []) {
      const parts = entry.path.split('/');
      const internal = parts[0] === 'demo' || parts[0] === 'test-cases';
      let parent = internal ? testCases : collections ? folders.get(parts[0])! : roots[0];
      if (collections && !internal) {
        for (const name of parts.slice(1, -1)) {
          const key = parent.key + '/' + name;
          let child = folders.get(key);
          if (!child) {
            child = makeFolder(key, name, parent.kind, [], parent);
            parent.folders.push(child);
            folders.set(key, child);
          }
          parent = child;
        }
      }
      parent.entries.push(entry);
      corpusPaths.set(entry.path, { entry, folder: parent });
      for (let ancestor: FileFolder | null = parent; ancestor; ancestor = ancestor.parent) ancestor.count++;
    }
    function sortFolder(folder: FileFolder) {
      folder.folders.sort((a, b) => a.key < b.key ? -1 : a.key > b.key ? 1 : 0);
      folder.entries.sort((a, b) => a.path < b.path ? -1 : a.path > b.path ? 1 : 0);
      folder.folders.forEach(sortFolder);
    }
    roots.forEach(sortFolder);
    corpusFolders = [...roots, testCases];
  }

  function currentFilter(): string {
    const query = (fileFilter?.value || '').trim().toLowerCase();
    if (query !== searchQuery) {
      searchQuery = query;
      searchOpen.clear();
    }
    return query;
  }

  function matchesFilter(entry: TreeEntry, query: string, collectionTitle = ''): boolean {
    return !query || [entry.path, entry.title, entry.description, collectionTitle]
      .join(' ').toLowerCase().includes(query);
  }

  /** One traversal produces the filtered tree and descendant counts. Filtered
   * expansion is transient, so searching never rewrites normal preferences. */
  function filterFolder(folder: FileFolder, query: string, collectionTitle: string): FileFolder {
    const entries = folder.entries.filter(entry => matchesFilter(entry, query, collectionTitle));
    const folders = folder.folders.map(child => filterFolder(child, query, collectionTitle))
      .filter(child => child.count > 0);
    return { ...folder, original: folder, entries, folders, count: entries.length + folders.reduce((sum, child) => sum + child.count, 0) };
  }

  // Same stroke icon set as the toolbar (index.html).
  const ROW_ICON_SAVE = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M2.5 2.5h9l2 2v9h-11zm2 0v4h6v-4m-6 11v-5h7v5"/></svg>';
  const ROW_ICON_REVERT = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M2.5 8A5.5 5.5 0 1 0 4.1 4.1L2.5 5.7M2.5 2.5v3.2h3.2"/></svg>';

  function fileRow(entry: any, currentModel: string, kind: string): HTMLElement {
    const li = document.createElement('li');
    li.className = 'file-list-item fp-nav-item';
    li.dataset.path = entry.path;
    if (kind === 'new') li.classList.add('file-list-item--ephemeral');
    if (entry.path === currentModel) li.classList.add('selected', 'is-active');
    const link = document.createElement('a');
    link.className = 'file-list-link';
    const route = window.FlatPPLWebRouter.parseHash();
    const bundleFolder = window.FlatPPLWebBundles?.folder(entry.path);
    const sameBundle = bundleFolder && bundleFolder === window.FlatPPLWebBundles?.folder(route.model)
      && !window.FlatPPLWebBundles.isSaved(entry.path);
    link.href = '#' + window.FlatPPLWebRouter.serialize({ model: entry.path,
      share: sameBundle ? route.share : undefined, archive: sameBundle ? route.archive : undefined });
    link.dataset.path = entry.path;
    link.dataset.action = 'open';
    link.title = (entry.doc ? displayName(entry.doc) + '\n' : '') + displayName(entry.path);
    link.setAttribute('aria-label', displayName((entry.title || basenameOf(entry.path)) + ' (' + entry.path + ')'));
    if (entry.path === currentModel) link.setAttribute('aria-current', 'page');
    const label = document.createElement('span');
    // Nearly every row is a model, so the suffix only adds noise. Other
    // types keep theirs, and the tooltip and the accessible name keep the path.
    label.textContent = displayName(entry.title || basenameOf(entry.path)).replace(/\.flatppl$/i, '');
    link.appendChild(label);
    if (entry.description) {
      const description = document.createElement('small');
      description.className = 'file-list-description';
      description.textContent = entry.description;
      link.appendChild(description);
    }
    link.addEventListener('click', onTreeClick);
    if (!embed) link.addEventListener('contextmenu', function (ev: MouseEvent) {
      ev.preventDefault();
      showTreeContextMenu(ev, { path: entry.path, isUser: kind === 'user', isEphemeral: kind === 'new' });
    });
    li.appendChild(link);
    if (!embed && isPathDirty(entry.path)) {
      li.classList.add('file-list-item--dirty');
      for (const [action, icon, handler] of [
        ['save', ROW_ICON_SAVE, onEntrySaveClick], ['discard', ROW_ICON_REVERT, onEntryRevertClick],
      ] as const) {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'file-list-action file-list-action-' + (action === 'discard' ? 'revert' : action);
        button.dataset.path = entry.path;
        button.dataset.action = action;
        button.innerHTML = icon;
        button.setAttribute('aria-label', (action === 'save' ? 'Save ' : 'Discard changes to ') + basenameOf(entry.path));
        button.title = button.getAttribute('aria-label')!;
        button.addEventListener('click', function () { handler(entry.path); });
        li.appendChild(button);
      }
    }
    return li;
  }

  /** Files available in this host, independent of search and collapsed folders. */
  function fileRoots() {
    const ephEntries = [...(window.FlatPPLWebEphemeral?.list() || []), ...(window.FlatPPLWebBundles?.list(false) || [])];
    // A bare visit opens one blank draft to type into. It holds no work, so
    // it gets no Unsaved group until it has text.
    const blankDraft = ephEntries.length === 1 && window.FlatPPLWebEphemeral?.get(ephEntries[0].path) === '';
    const userEntries = [...(window.FlatPPLWebUserStore?.list() || []), ...(localFiles?.list() || []),
      ...(window.FlatPPLWebBundles?.list(true) || [])];
    return embed ? [makeFolder('new', 'Model files', 'new', [
      ...Array.from(window.FlatPPLWebResolver.embedFiles as Set<string>)
        .filter(path => !/^(?:https?:|flatppl-zip:)|\.zip$/i.test(path)).map(path => ({ path })), ...ephEntries,
    ])] : [
      ...Array.from(projects.values(), p => localFolder(p.id, p.label, p.paths.map(path => ({path})))),
      ...(ephEntries.length && !blankDraft ? [localFolder('new', 'Unsaved', ephEntries)] : []),
      ...corpusFolders.filter(folder => folder.kind !== 'test-cases' || !(window.__FLATPPL_CONFIG__ || {}).hideTestExamples),
      localFolder('user', desktop ? 'Saved in FlatPPL' : 'Saved in this browser', userEntries),
    ];
  }

  /** Redraw only visible rows without losing file-list focus or scroll. */
  function renderTree(currentModel: any) {
    if (!fileTree) return;
    const active = document.activeElement as HTMLElement | null;
    const focus = active && fileTree.contains(active) ? { ...active.dataset } : null;
    const focusedFolders: string[] = [];
    for (let folder = active?.closest('.file-folder'); folder; folder = folder.parentElement?.closest('.file-folder')) {
      focusedFolders.push(folder.getAttribute('data-key')!);
    }
    const scrollTop = fileTree.scrollTop;
    fileTree.innerHTML = '';
    const roots = fileRoots();
    const query = currentFilter();
    const folders = query ? roots.map(folder => filterFolder(folder, query, folder.label)).filter(folder => folder.count > 0) : roots;
    const collapse = document.getElementById('collapse-files-btn');
    if (collapse) collapse.onclick = () => expandFolders(folders, false);
    for (const folder of folders) renderFolder(folder, fileTree, currentModel, query, 0);
    if (!folders.some(folder => folder.count > 0)) {
      const empty = document.createElement('p');
      empty.className = 'pane-placeholder';
      empty.textContent = query ? 'No models match your search.' : 'Open a file or create a model to begin.';
      fileTree.appendChild(empty);
    }
    if (focus) {
      const targets = Array.from(fileTree.querySelectorAll('a, button')) as HTMLElement[];
      const target = targets.find((el) =>
        focus.folder ? el.dataset.folder === focus.folder
          : el.dataset.path === focus.path && el.dataset.action === focus.action)
        || targets.find((el) => el.dataset.path === focus.path && el.dataset.action === 'open')
        || focusedFolders.map(key => targets.find(el => el.dataset.folder === key)).find(Boolean);
      target?.focus({ preventScroll: true });
    }
    fileTree.scrollTop = scrollTop;
  }

  /** Native disclosure buttons retain keyboard behavior at every depth. Only
   * expanded branches get descendant DOM, even when the manifest is large. */
  function renderFolder(node: FileFolder, parent: HTMLElement, currentModel: string, query: string, depth: number) {
    const { key, label, count } = node;
    const defaultOpen = key === 'new' || projects.has(key)
      || (window.FlatPPLFileTypes?.defaultFolderOpen(key, count) ?? key === 'examples');
    const open = query ? (searchOpen.get(key) ?? true) : (folderState[key] ?? defaultOpen);
    const folder = document.createElement(depth ? 'li' : 'div');
    folder.className = 'file-folder' + (open ? ' file-folder--open' : '');
    folder.dataset.key = key;
    folder.style.setProperty('--file-depth', String(Math.min(depth, 4)));
    const header = document.createElement('button');
    header.type = 'button';
    header.className = 'file-folder-header fp-nav-item';
    header.dataset.folder = key;
    header.setAttribute('aria-expanded', String(open));
    const id = 'folder-' + encodeURIComponent(key);
    header.setAttribute('aria-controls', id);
    const chev = document.createElement('span');
    chev.className = 'file-folder-chev';
    chev.innerHTML = '<svg viewBox="0 0 20 20"><path d="m7 4 6 6-6 6"/></svg>';
    chev.setAttribute('aria-hidden', 'true');
    const name = document.createElement('span');
    name.className = 'file-folder-name';
    name.textContent = displayName(label);
    const countLabel = document.createElement('span');
    countLabel.className = 'file-folder-count';
    countLabel.textContent = String(count);
    header.append(chev, name, countLabel);
    header.addEventListener('click', function () {
      if (query) searchOpen.set(key, !open);
      else {
        folderState[key] = !open;
        writeFolderState(folderState as Record<string, boolean>);
      }
      renderTree(currentModel);
    });
    if (!embed) header.addEventListener('contextmenu', ev => {
      ev.preventDefault();
      showFolderContextMenu(ev, node);
    });
    folder.appendChild(header);
    const list = document.createElement('ul');
    list.id = id;
    list.className = 'file-list';
    list.hidden = !open;
    if (open) {
      // A folder's introduction precedes both its subfolders and its models.
      const readmes = node.entries.filter(entry => /^readme\.(md|markdown)$/i.test(basenameOf(entry.path)));
      for (const entry of readmes) list.appendChild(fileRow(entry, currentModel, node.kind));
      for (const child of node.folders) renderFolder(child, list, currentModel, query, depth + 1);
      for (const entry of node.entries) {
        if (!readmes.includes(entry)) list.appendChild(fileRow(entry, currentModel, node.kind));
      }
    }
    folder.appendChild(list);
    parent.appendChild(folder);
  }

  /** Reveal on navigation/save, walking indexed parents instead of scanning
   * the corpus. Keystrokes and plot updates leave folder state alone. */
  function revealFile(path: string, focus = false) {
    if (!fileTree || !path) return;
    if (focus && fileFilter) fileFilter.value = '';
    const indexed = corpusPaths.get(path);
    const ancestors: FileFolder[] = [];
    for (let folder = indexed?.folder; folder; folder = folder.parent || undefined) ancestors.push(folder);
    if (!matchesFilter(indexed?.entry || { path }, currentFilter(), ancestors[ancestors.length - 1]?.label)) {
      if (fileFilter) fileFilter.value = '';
    }
    const query = currentFilter();
    const local = /^(new|user|disk|run)\//.test(path);
    const keys = ancestors.length ? ancestors.map(folder => folder.key)
      : local ? path.split('/').slice(0, -1).map((_, i, parts) => parts.slice(0, i + 1).join('/'))
        : [window.FlatPPLFileTypes?.bucketKeyForPath(path) || 'examples'];
    for (const key of keys) {
      if (query) searchOpen.set(key, true);
      else folderState[key] = true;
    }
    if (!query) writeFolderState(folderState as Record<string, boolean>);
    renderTree(window.FlatPPLWebRouter.parseHash().model);
    const link = Array.from(fileTree.querySelectorAll('.file-list-link'))
      .find((el: any) => el.dataset.path === path) as HTMLElement | undefined;
    if (!embed || focus) link?.scrollIntoView({ block: 'nearest' });
    if (focus) link?.focus({ preventScroll: true });
  }

  function expandFolders(folders: FileFolder[], open: boolean) {
    const query = currentFilter();
    function visit(node: FileFolder) {
      if (query) searchOpen.set(node.key, open);
      else folderState[node.key] = open;
      node.folders.forEach(visit);
    }
    folders.forEach(visit);
    if (!query) writeFolderState(folderState as Record<string, boolean>);
    renderTree(window.FlatPPLWebRouter.parseHash().model);
  }

  /** Arrow keys move focus through visible rows without loading a model. */
  function treeKeydown(ev: KeyboardEvent) {
    const row = ev.target as HTMLElement;
    const macDelete = ev.metaKey && ev.key === 'Backspace';
    if (ev.altKey || (ev.metaKey && !macDelete) || ev.ctrlKey || ev.shiftKey
        || !row.matches('.file-list-link, .file-folder-header')) return;
    const path = row.dataset.folder || row.dataset.path!;
    const editable = localFiles?.has(path) || window.FlatPPLWebUserStore?.has(path);
    if (ev.key === 'F2' && editable) {
      ev.preventDefault();
      ev.stopPropagation();
      renameRow(path, !!row.dataset.folder);
      return;
    }
    if ((ev.key === 'Delete' || macDelete) && editable) {
      ev.preventDefault();
      void removeLocal(path, !!row.dataset.folder);
      return;
    }
    const rows = Array.from(fileTree.querySelectorAll('.file-folder-header, .file-list-link')) as HTMLElement[];
    const index = rows.indexOf(row);
    const open = row.getAttribute('aria-expanded');
    let next: HTMLElement | null | undefined;
    switch (ev.key) {
      case 'ArrowDown': next = rows[index + 1]; break;
      case 'ArrowUp': next = rows[index - 1] || fileFilter; break;
      case 'Home': next = rows[0]; break;
      case 'End': next = rows.at(-1); break;
      case 'ArrowRight':
        if (open === 'false') row.click();
        else if (open) next = row.nextElementSibling?.querySelector('.file-folder-header, .file-list-link');
        break;
      case 'ArrowLeft':
        if (open === 'true') row.click();
        else next = row.parentElement?.parentElement?.closest('.file-folder')?.querySelector('.file-folder-header');
        break;
      default: return;
    }
    ev.preventDefault();
    next?.focus();
  }

  // -------------------- Tree context menu --------------------

  // Single floating menu element reused across right-clicks. Built
  // lazily on first show; closed on outside-click, Escape, or
  // pane scroll. Actions are computed per-entry from the same
  // metadata renderFolder already has.
  // Element to restore focus to when the floating menu closes (the
  // right-clicked tree row, or the tools button). Set on open.
  let _ctxMenuTrigger: HTMLElement | null = null;

  function menuItemEls(menu: HTMLElement): HTMLElement[] {
    return Array.prototype.slice.call(
      menu.querySelectorAll(':scope > .tree-ctx-item')) as HTMLElement[];
  }
  function focusMenuItemAt(menu: HTMLElement, idx: number): void {
    const rows = menuItemEls(menu);
    if (rows.length === 0) return;
    const n = ((idx % rows.length) + rows.length) % rows.length;  // wrap
    rows.forEach(function (r, i) { r.tabIndex = i === n ? 0 : -1; });
    rows[n].focus();
  }
  let _ctxMenu: HTMLElement | null = null;
  function getTreeContextMenu(): HTMLElement {
    if (_ctxMenu) return _ctxMenu;
    const m = document.createElement('div');
    m.id = 'tree-context-menu';
    m.setAttribute('role', 'menu');
    m.style.display = 'none';
    document.body.appendChild(m);
    document.addEventListener('mousedown', function (ev: any) {
      if (!_ctxMenu || _ctxMenu.style.display === 'none') return;
      if (_ctxMenu.contains(ev.target)) return;
      const toolsBtn = document.getElementById('tools-btn');
      if (toolsBtn?.contains(ev.target) || _ctxMenuTrigger?.contains(ev.target)) return;
      hideTreeContextMenu();
    });
    document.addEventListener('keydown', function (ev: any) {
      if (ev.key === 'Escape') hideTreeContextMenu();
    });
    m.addEventListener('keydown', function (ev: KeyboardEvent) {
      const level = (ev.target as HTMLElement).closest<HTMLElement>('[role="menu"]') || m;
      const rows = menuItemEls(level);
      if (rows.length === 0) return;
      const active = document.activeElement as HTMLElement;
      const cur = rows.indexOf(active);
      if (level !== m && (ev.key === 'ArrowLeft' || ev.key === 'Escape')) {
        ev.preventDefault();
        ev.stopPropagation();
        level.hidden = true;
        level.parentElement!.setAttribute('aria-expanded', 'false');
        level.parentElement!.focus();
      } else if (ev.key === 'ArrowRight' && active.hasAttribute('aria-haspopup')) {
        ev.preventDefault();
        active.click();
      } else if (ev.key === 'ArrowDown') {
        ev.preventDefault();
        focusMenuItemAt(level, cur < 0 ? 0 : cur + 1);
      } else if (ev.key === 'ArrowUp') {
        ev.preventDefault();
        focusMenuItemAt(level, cur < 0 ? rows.length - 1 : cur - 1);
      } else if (ev.key === 'Home') {
        ev.preventDefault();
        focusMenuItemAt(level, 0);
      } else if (ev.key === 'End') {
        ev.preventDefault();
        focusMenuItemAt(level, rows.length - 1);
      } else if (ev.key === 'Enter' || ev.key === ' ') {
        ev.preventDefault();
        if (active && rows.indexOf(active) >= 0) active.click();
      } else if (ev.key === 'Tab') {
        hideTreeContextMenu();  // let focus proceed naturally
      }
      // Escape is handled by the existing document-level keydown.
    });
    _ctxMenu = m;
    return m;
  }
  function hideTreeContextMenu() {
    if (_ctxMenu) _ctxMenu.style.display = 'none';
    if (_ctxMenuTrigger) {
      const t = _ctxMenuTrigger;
      if (t.id === 'tools-btn' || t.id === 'analysis-btn') t.setAttribute('aria-expanded', 'false');
      _ctxMenuTrigger = null;
      // Only pull focus back if it's still inside the (now-hidden) menu —
      // otherwise an outside-click that moved focus elsewhere keeps it.
      if (!_ctxMenu || _ctxMenu.contains(document.activeElement)
          || document.activeElement === document.body) {
        try { t.focus(); } catch (_) {}
      }
    }
  }
  // Tables work in the plain editor even without the math renderer.
  let tableDrawer: ReturnType<typeof import('./tables/table-editor.js').mount> | undefined;
  let pendingTable: string | null = null;
  let initialTable = window.location?.search ? new URLSearchParams(window.location.search).get('table') : null;
  async function editTable(path: string, name = '') {
    if (path?.endsWith('.flatppl') && path !== lastModel) {
      pendingTable = path;
      window.FlatPPLWebRouter.navigateTo({model:path});
      return;
    }
    if (previewFolders.has(window.FlatPPLWebBundles?.folder(path))) return showToast('Run the model before editing it as a table.');
    const module = await import(new URL('table-editor.js', document.baseURI).href);
    tableDrawer ??= module.mount({
      get path() { return !remoteEditor ? lastModel : null; },
      get source() { return localEditor?.getSource() || ''; },
      get context() { return bundleOptions(currentBundle); },
      read: (key:string) => window.FlatPPLWebResolver.readBytes(key, draftSnapshot()),
      change(key:string, changes:any[]) {
        if (key !== lastModel || remoteEditor || currentBundle?.binary) throw Error('Open the source here to edit it.');
        if (notebook && !notebook.finish()) throw Error('Finish the notebook edit before editing this table.');
        if (!editEnabled) setEditMode(true);
        localEditor.view.dispatch({changes, userEvent:'input.table', annotations: window.FlatPPLEditorBundle.isolateHistory.of('full')});
      },
      history(redo:boolean) {
        const cm = window.FlatPPLEditorBundle;
        (redo ? cm.redo : cm.undo)(localEditor.view);
      },
      save: handleSave,
      async saveFile(key:string, bytes:Uint8Array) {
        const name = key.split('/').pop()!;
        if (localFiles?.has(key)) {
          await localFiles.save(key, bytes);
          if (key === lastModel && !currentBundle?.binary) lastSavedSource = localEditor.getSource();
          drafts.delete(key);
          updateDirtyMarker();
          return key;
        }
        if (window.FlatPPLWebUserStore?.has(key) && !/\.(arrow|ipc|feather)$/i.test(key)) {
          const value = new TextDecoder().decode(bytes);
          if (!window.FlatPPLWebUserStore.save(key, value)) throw Error('This change only fits in memory.');
          if (key === lastModel) lastSavedSource = value;
          drafts.delete(key);
          updateDirtyMarker();
          return key;
        }
        const root = await localFiles.add(localFiles.freshName(name.replace(/\.[^.]+$/, '')), { [name]: bytes });
        return root + '/' + name;
      },
      notify: showToast,
    });
    try { await tableDrawer!.open(path, name); }
    catch (error:any) { showToast(error.message); }
  }
  function tableFileChanged() {
    tableDrawer?.fileChanged();
    if (!lastModel || !window.__FLATPPL_CONFIG__?.allowEdit) return;
    const restore = window.sessionStorage?.getItem('flatppl.table.open.' + lastModel);
    if (!tableDrawer && restore && (restore === lastModel || restore.startsWith('draft/'))) {
      initialTable = null;
      void editTable(restore);
      return;
    }
    if (pendingTable === lastModel || initialTable !== null) {
      const name = initialTable || '';
      pendingTable = initialTable = null;
      void editTable(lastModel, name);
    }
  }

  /** Both the file menu and the source toolbar use the same commands. */
  function toolsForFile(path: string): MenuItem[] {
    const tools: MenuItem[] = [];
    const t = window.FlatPPLWebSurfaces
      ? window.FlatPPLWebSurfaces.typeForPath(path) : 'unknown';
    if (window.__FLATPPL_CONFIG__?.allowEdit && (t === 'flatppl' || /\.(csv|tsv|wsv|jsonl?|ndjson|arrow|ipc|feather)$/i.test(path))) {
      tools.push({ label: 'Edit as table', action: () => { void editTable(path); } });
    }
    if (t === 'flatppl' || window.FlatPPLWebBundles?.has(path)) {
      tools.push({ label: 'Download with dependencies', action: () => { void downloadBundle(path); } });
    }
    if (convertAvailable && (t === 'pyhf' || t === 'hs3' || t === 'json'
        || (t === 'flatppl' && window.FlatPPLFileTypes?.isJsonDraft(path, editorBufferFor(path))))) {
      tools.push({
        label: 'Convert to FlatPPL',
        action: function () { convertToFlatppl(path); },
      });
    }
    const mathExport = window.FlatPPLViewer?.mathExport;
    if (path && convertAvailable && mathExport && t === 'flatppl') {
      tools.push({ label: 'Export math', children: mathExport.formats.map((f: { document: string; label: string }) => ({
        label: 'Export as ' + f.label, action: () => { void exportMathDocument(path, f.document); },
      })) });
    }
    return tools;
  }

  type MenuItem = { label: string; checked?: boolean; group?: boolean } &
    ({ action: () => void; children?: never } | { children: MenuItem[]; action?: never });

  /** The tools dropdown: the file's tools, then the editor's view options. */
  function toolsMenuItems(path: any): MenuItem[] {
    const items: MenuItem[] = toolsForFile(path);
    if (convertAvailable) items.push({ label: 'Convert HS³ or pyhf file…', action: chooseConversion });
    const editor = localEditor;
    const wrap = editor?.getLineWrapping?.();
    if (wrap != null && typeof editor.setLineWrapping === 'function') {
      items.push({ label: 'Soft wrap', checked: wrap, action: () => editor.setLineWrapping(!wrap) });
    }
    return items;
  }

  /** Render `items` as rows into the floating menu element; each row hides the
   *  menu and runs its action on click. Shared by the tree context menu and
   *  the editor tools dropdown. */
  function renderMenuItems(menu: HTMLElement, items: MenuItem[]) {
    menu.innerHTML = '';
    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      const row = document.createElement('div');
      row.className = 'tree-ctx-item' + (it.group ? ' tree-ctx-item--group' : '');
      row.setAttribute('aria-label', it.label);
      row.setAttribute('role', it.checked === undefined ? 'menuitem' : 'menuitemcheckbox');
      if (it.checked !== undefined) row.setAttribute('aria-checked', String(it.checked));
      row.tabIndex = -1;  // roving tabindex; opener focuses the first row
      row.textContent = it.label;
      if (it.children) {
        row.setAttribute('aria-haspopup', 'menu');
        row.setAttribute('aria-expanded', 'false');
        row.insertAdjacentHTML('afterbegin', '<svg aria-hidden="true" viewBox="0 0 16 16"><path d="M8 10V1m-3 3 3-3 3 3M5 6H2v8h12V6h-3"/></svg>');
        const sub = document.createElement('div');
        sub.hidden = true;
        sub.className = 'tree-ctx-submenu';
        sub.setAttribute('role', 'menu');
        sub.setAttribute('aria-label', it.label);
        renderMenuItems(sub, it.children);
        row.appendChild(sub);
        function open(focus: boolean) {
          sub.hidden = false;
          row.setAttribute('aria-expanded', 'true');
          const rect = row.getBoundingClientRect();
          const left = rect.right + sub.offsetWidth <= window.innerWidth - 4
            ? rect.right - 2 : rect.left - sub.offsetWidth + 2;
          sub.style.left = Math.max(4, left) + 'px';
          sub.style.top = Math.max(4, Math.min(rect.top - 4, window.innerHeight - sub.offsetHeight - 4)) + 'px';
          if (focus) focusMenuItemAt(sub, 0);
        }
        function close() {
          if (sub.contains(document.activeElement)) return;
          sub.hidden = true;
          row.setAttribute('aria-expanded', 'false');
        }
        row.addEventListener('pointerenter', ev => { if (ev.pointerType === 'mouse') open(false); });
        row.addEventListener('pointerleave', close);
        row.addEventListener('focusout', ev => {
          if (!row.contains(ev.relatedTarget as Node | null)) close();
        });
        row.addEventListener('click', () => open(true));
        menu.appendChild(row);
        continue;
      }
      row.addEventListener('click', function (ev) {
        ev.stopPropagation();
        hideTreeContextMenu();
        try { it.action(); }
        catch (e) { console.error('[@flatppl/web] menu action failed:', e); }
      });
      menu.appendChild(row);
    }
  }

  async function copyPath(path: string) {
    try {
      if (diskFile(path)) await desktop.copyPath(path);
      else await navigator.clipboard.writeText(path);
      showToast('Path copied.');
    } catch { showToast('Cannot copy the path to the clipboard.'); }
  }

  /** Include the complete subtree even when search shows only one match. */
  function folderPaths(folder: FileFolder) {
    const paths: string[] = [];
    function collect(node: FileFolder) {
      for (const entry of node.entries) paths.push(entry.path);
      node.folders.forEach(collect);
    }
    collect(folder.original || folder);
    return paths;
  }

  /** A mounted root already has its own layout, link metadata and nested ZIPs. */
  async function copyFolder(folder: FileFolder, download: boolean) {
    const { key } = folder;
    if (pendingCopies.has(key)) return;
    const paths = folderPaths(folder);
    if (!paths.length && (!localFiles?.has(key) || download)) return;
    if (paths.length > 10 && !localFiles?.has(key)) showToast('Collecting files from ' + folder.label + '…');
    const bundles = window.FlatPPLWebBundles;
    const seq = navigationSeq;
    const revision = editRevision;
    const current = window.FlatPPLWebRouter.parseHash();
    const relative = current.model?.startsWith(key + '/') ? current.model.slice(key.length + 1) : '';
    const snapshot = draftSnapshot();
    pendingCopies.add(key);
    try {
      if (download && bundles.folder(paths[0]) === key) {
        downloadBytes(await bundles.snapshot(paths[0], snapshot, 'deflate'), basenameOf(key) + '.flatppl.zip');
        return;
      }
      const resolver = window.FlatPPLWebResolver;
      if (localFiles?.has(key) && !download) {
        const dest = await localFiles.duplicate(key, snapshot);
        if (seq === navigationSeq && revision === editRevision) {
          if (relative) window.FlatPPLWebRouter.navigateTo({ model: dest + '/' + relative, target: current.target });
          else revealFolder(dest);
        }
        showToast('Folder copied to ' + dest + '.');
        return;
      }
      const files = await resolver.folderFiles(key, paths, snapshot);
      if (download) {
        const bytes = await resolver.folderArchive(files, relative);
        const suffix = Object.keys(files).some(path => /\.flatppl$/i.test(path)) ? '.flatppl.zip' : '.zip';
        downloadBytes(bytes, basenameOf(key) + suffix);
        return;
      }
      const dest = await localFiles.add(localFiles.copyName(key), files);
      const names = Object.keys(files);
      const target = dest + '/' + (relative || names.find(name => /\.flatppl$/i.test(name)) || names[0]);
      if (seq === navigationSeq && revision === editRevision) {
        if (fileFilter) fileFilter.value = '';
        window.FlatPPLWebRouter.navigateTo({ model: target, target: relative ? current.target : null });
      }
      showToast('Folder copied to ' + dest + '.');
    } catch (error: any) {
      showToast((download ? 'Download' : 'Copy') + ' failed: ' + error.message);
    } finally { pendingCopies.delete(key); }
  }

  function showFolderContextMenu(ev: MouseEvent, node: FileFolder) {
    const items: MenuItem[] = [];
    const { key } = node;
    const localRoot = key === 'user' || key === 'new';
    const mounted = window.FlatPPLWebBundles?.folder(key + '/');
    if (window.__FLATPPL_CONFIG__?.allowEdit && (key === 'user' || localFiles?.has(key))) {
      items.push({ label: 'New file', action: () => { void createLocal(key, false); } });
      items.push({ label: 'New folder', action: () => { void createLocal(key, true); } });
    }
    if (!localRoot && (node.count || localFiles?.has(key)) && (!previewFolders.has(mounted) || mounted === key)) {
      if (window.__FLATPPL_CONFIG__?.allowEdit && !previewFolders.has(mounted)) {
        items.push({ label: 'Duplicate folder', group: true, action: () => { void copyFolder(node, false); } });
      }
      if (node.count) items.push({ label: 'Download folder', action: () => { void copyFolder(node, true); } });
    }
    items.push({ label: 'Copy path', action: () => { void copyPath(key + '/'); } });
    if (node.folders.length) {
      items.push({ label: 'Expand all', action: () => expandFolders([node], true) });
      items.push({ label: 'Collapse all', action: () => expandFolders([node], false) });
    } else {
      const header = ev.currentTarget as HTMLElement;
      items.push({ label: header.getAttribute('aria-expanded') === 'true' ? 'Collapse' : 'Expand',
        action: () => header.click() });
    }
    if (diskFile(key)) {
      items.push({ label: desktop.revealLabel, action: () => revealOnDisk(key) });
    }
    if (projects.has(key)) {
      items.push({ label: 'Close folder', action: () => { void closeProject(key); } });
    }
    if (localFiles?.has(key)) {
      items.push({ label: 'Rename folder', group: true, action: () => renameRow(key, true) });
      items.push({ label: 'Delete folder', action: () => { void removeLocal(key, true); } });
    } else if (mounted === key) {
      const path = key + '/';
      const label = window.FlatPPLWebBundles.isSaved(path) ? 'Delete bundle' : 'Discard bundle';
      items.push({ label, group: true, action: () => { void deleteBundle(path); } });
    }
    showContextMenu(ev, items);
  }

  function showTreeContextMenu(ev: MouseEvent, info: { path: string; isUser: boolean; isEphemeral: boolean }) {
    const items: MenuItem[] = [];
    const { path } = info;
    const mount = window.FlatPPLWebBundles?.folder(path);
    if (diskFile(path)) {
      if (/\.flatppl$/i.test(path)) items.push({label:'Compare Git revisions…', action:() => { void desktopCommand('history', path); }});
      items.push({ label: desktop.revealLabel, action: () => revealOnDisk(path) });
    }
    if (window.__FLATPPL_CONFIG__?.allowEdit && !previewFolders.has(mount)) {
      if (convertAvailable && formulaFile.test(path)) {
        const recipe = /\/recipe\.json$/i.test(path);
        items.push({ label: recipe ? 'Open formula recipe…' : 'Model from formula…', action: () => { void openFormula(path); } });
      }
      items.push({ label: 'Duplicate file', action: () => { void copyFile(path); } });
    }
    items.push({ label: 'Copy path', action: () => { void copyPath(path); } });
    const active = window.FlatPPLWebRouter.parseHash().model;
    if (active && active !== path && active.startsWith(path.split('/')[0] + '/')
        && window.FlatPPLWebBundles?.folder(active) === mount) {
      const relative = window.FlatPPLEngine.relativeReference(active, path);
      items.push({ label: 'Copy relative path', action: () => { void copyPath(relative); } });
    }
    if (currentFilter()) items.push({ label: 'Show in folder', action: () => revealFile(path, true) });
    items.push({
      label: 'Download', group: true,
      action: function () { downloadFile(info.path); },
    });
    items.push(...toolsForFile(info.path));
    const bundleMember = window.FlatPPLWebBundles?.has(info.path);
    if (bundleMember) {
      const kind = window.FlatPPLWebBundles.isStandalone?.(info.path) ? 'file' : 'bundle';
      items.push({ label: 'Save ' + kind, action: () => { void saveBundle(info.path); } });
      const saved = window.FlatPPLWebBundles.isSaved(info.path);
      items.push({ label: (saved ? 'Delete ' : 'Discard ') + kind, action: () => { void deleteBundle(info.path); } });
    }
    if (info.isUser && !bundleMember) {
      items.push({ label: 'Rename', group: true, action: () => renameRow(path, false) });
      items.push({ label: 'Delete file', action: () => { void removeLocal(path, false); } });
    }
    if (info.isEphemeral && !bundleMember) {
      items.push({
        label: 'Discard',
        action: function () {
          if (!window.confirm('Discard "' + info.path + '"? It will be lost.')) return;
          if (window.FlatPPLWebEphemeral) {
            window.FlatPPLWebEphemeral.remove(info.path);
          }
          const cur = window.FlatPPLWebRouter.parseHash();
          if (cur.model === info.path) {
            const fallback = manifest && manifest.entries && manifest.entries[0]
              ? manifest.entries[0].path : null;
            if (fallback) window.FlatPPLWebRouter.navigateTo({ model: fallback });
          }
        },
      });
    }


    showContextMenu(ev, items);
  }

  function showContextMenu(ev: MouseEvent, items: MenuItem[]) {
    const menu = getTreeContextMenu();
    _ctxMenuTrigger = ev.currentTarget as HTMLElement;
    renderMenuItems(menu, items);

    // Position at the mouse, clamped so the menu doesn't fall off the edge.
    menu.style.display = 'block';
    const rect = menu.getBoundingClientRect();
    const anchor = _ctxMenuTrigger.getBoundingClientRect();
    const x = ev.clientX || anchor.left;
    const y = ev.clientY || anchor.bottom;
    menu.style.left = Math.max(4, Math.min(x, window.innerWidth - rect.width - 4)) + 'px';
    menu.style.top = Math.max(4, Math.min(y, window.innerHeight - rect.height - 4)) + 'px';
    focusMenuItemAt(menu, 0);
  }

  /** Open the editor's tools dropdown (the wrench button) anchored below
   *  `btn`, listing the tools applicable to the active file. No-op if none. */
  function showToolsMenu(btn: HTMLElement, tools = toolsMenuItems(window.FlatPPLWebRouter.parseHash()?.model)) {
    if (tools.length === 0) return;
    if (_ctxMenuTrigger) hideTreeContextMenu();
    const menu = getTreeContextMenu();
    renderMenuItems(menu, tools);
    _ctxMenuTrigger = btn;
    menu.style.display = 'block';
    btn.setAttribute('aria-expanded', 'true');
    const br = btn.getBoundingClientRect();
    const mr = menu.getBoundingClientRect();
    let x = br.left;
    let y = br.bottom + 2;
    if (x + mr.width  > window.innerWidth)  x = window.innerWidth - mr.width - 4;
    if (y + mr.height > window.innerHeight) y = br.top - mr.height - 2;  // flip above
    menu.style.left = x + 'px';
    menu.style.top  = y + 'px';
    focusMenuItemAt(menu, 0);
  }

  /** Download exact bytes, with current text drafts ahead of stored files. */
  async function downloadFile(path: string) {
    if (!path) return;
    try {
      const bytes = await window.FlatPPLWebResolver.readBytes(path, draftSnapshot());
      if (!bytes) throw new Error('File is not available: ' + path);
      downloadBytes(bytes, basenameOf(path), 'application/octet-stream');
    } catch (error: any) { showToast('Download failed: ' + error.message); }
  }

  /** Ingest a list of files (from an `<input type="file">` change
   *  or a drag-drop on the file tree) into the user store. Files of a
   *  recognised type (`.flatppl`, `.md`, `.hs3.json`, `.pyhf.json` — per
   *  surfaces.typeForPath; the last two render a placeholder for now) are
   *  accepted; everything else is silently skipped with a single combined
   *  toast at the end. JSON files over 1 MiB use IndexedDB.
   *  Collision-avoidance is delegated to userStore.pathForUpload
   *  so an existing `user/<basename>` doesn't get clobbered. The
   *  first accepted file becomes the new active model so the user
   *  sees their upload land. */
  async function ingestUploadedFiles(files: FileList | File[] | null) {
    if (!files) return;
    const userStore = window.FlatPPLWebUserStore;
    if (!userStore) return;
    const list = Array.from(files as any) as File[];
    if (list.some(file => window.FlatPPLWebNotebook?.isNotebook(file.name))) {
      if (!notebook) return showToast('Notebook view is unavailable.');
      try { await notebook.open(list); }
      catch (error: any) { showToast('Cannot open notebook. ' + error.message); }
      return;
    }
    const analyses = list.filter(file => /\.flatpplrun(?: \(\d+\))?(?:\.zip)?$/i.test(file.name));
    if (analyses.length) {
      if (analyses.length !== list.length) return showToast('Open analyses separately from model files.');
      return importAnalyses(analyses, analyses.length > 1);
    }
    const accepted: string[] = [];
    let skipped = 0;
    let oversized = 0;
    let unsaved = 0;
    for (let i = 0; i < list.length; i++) {
      const f = list[i];
      if (!f) { skipped += 1; continue; }
      if (/\.zip$/i.test(f.name)) {
        try {
          if (f.size > 64 * 1024 * 1024) throw new Error('ZIP exceeds the 64 MiB archive limit.');
          const opened = await window.FlatPPLWebBundles.open(new Uint8Array(await f.arrayBuffer()), f.name,
            (folder: string) => !Array.from(drafts.keys()).some(path => inBundle(path, folder)));
          accepted.push(opened.path);
          const kind = window.FlatPPLWebBundles.isStandalone?.(opened.path) ? 'file' : 'bundle';
          showToast(opened.reused ? 'Opened the matching saved ' + kind + '.' : 'Opened ' + kind + '. Choose Save to keep it.');
        } catch (error: any) { showToast('Cannot open ZIP: ' + error.message); }
        continue;
      }
      // Accept any file the gallery has a surface for. Single source of
      // truth is surfaces.typeForPath ('unknown' = no surface registered),
      // so upload acceptance tracks the surface registry automatically as
      // new types are added — no separate extension list to keep in sync.
      if (window.FlatPPLWebSurfaces.typeForPath(f.name) === 'unknown') { skipped += 1; continue; }
      try {
        if (f.size > 1024 * 1024) {
          // Store large model documents in an IndexedDB folder. localStorage
          // cannot hold even one typical HS3 workspace.
          if (!/\.(json|hs3|pyhf)$/i.test(f.name)) { oversized += 1; continue; }
          const root = await localFiles.add(localFiles.freshName(f.name.replace(/\.[^.]+$/, '')),
            { [f.name]: new Uint8Array(await f.arrayBuffer()) });
          accepted.push(root + '/' + f.name);
          continue;
        }
        // File.text() is widely supported (Chrome ≥ 76, Firefox ≥ 69,
        // Safari ≥ 14). For older browsers a FileReader fallback
        // would be needed; declining to add the polyfill until
        // a real user complains.
        const text = await f.text();
        const path = userStore.pathForUpload(f.name);
        if (!userStore.save(path, text, { parent: null })) unsaved += 1;
        accepted.push(path);
      } catch (e: any) {
        console.warn('[@flatppl/web] upload read failed for', f.name, e);
        skipped += 1;
      }
    }
    const notes: string[] = [];
    if (accepted.length > 0) notes.push('Opened ' + accepted.length + ' file' + (accepted.length > 1 ? 's' : ''));
    if (skipped > 0)         notes.push('skipped ' + skipped + ' unsupported');
    if (oversized > 0)       notes.push('skipped ' + oversized + ' over 1 MB');
    if (unsaved > 0)         notes.push(unsaved + ' kept only in this tab because saving failed');
    if (notes.length > 0) showToast(notes.join('; ') + '.');
    if (accepted.length > 0) {
      window.FlatPPLWebRouter.navigateTo({ model: accepted[0] });
    }
  }

  /** Open the browser's file picker via a transient hidden
   *  `<input type="file">`. Click is dispatched synchronously
   *  inside the user-initiated event handler so the picker
   *  actually opens (browsers reject programmatic .click() on a
   *  file input outside a user gesture). */
  function onUploadClick() {
    const input = document.createElement('input');
    input.type = 'file';
    // Everything the gallery has a surface for: the model types plus the
    // document types the math export writes (drag-drop accepts the same set
    // through typeForPath; the picker needs the list spelled out).
    const ft = window.FlatPPLFileTypes;
    input.accept = ft
      ? ft.MODEL_EXTENSIONS.concat(ft.DATA_EXTENSIONS, ft.DOCUMENT_EXTENSIONS, ['.flatnb', '.flatpplrun', '.zip']).join(',')
      : '.flatppl,.flatnb,.flatpplrun,.zip,.md,.markdown,.hs3.json,.pyhf.json,.json,.csv,.wsv,.html,.htm,.tex,.typ';
    input.multiple = true;
    input.style.display = 'none';
    document.body.appendChild(input);
    input.addEventListener('change', function () {
      try { ingestUploadedFiles(input.files); }
      finally {
        if (input.parentNode) input.parentNode.removeChild(input);
      }
    });
    input.click();
  }

  /** Wire drag-and-drop on the file tree. dragover sets dropEffect
   *  so the cursor shows a copy affordance; dragleave / drop clear
   *  the drag-target highlight. Multi-file drops are handled
   *  natively by FileList. */
  function installFileTreeDragDrop() {
    if (!fileTree) return;
    fileTree.addEventListener('dragenter', function (ev: any) {
      ev.preventDefault();
      fileTree.classList.add('file-tree--drop-target');
    });
    fileTree.addEventListener('dragover', function (ev: any) {
      ev.preventDefault();
      if (ev.dataTransfer) ev.dataTransfer.dropEffect = 'copy';
    });
    fileTree.addEventListener('dragleave', function (ev: any) {
      // Only clear when leaving the file-tree element itself, not
      // when crossing into a child. `relatedTarget` is the element
      // the pointer entered; if it's null (left the window) or not
      // a descendant, we're really leaving.
      if (!ev.relatedTarget || !fileTree.contains(ev.relatedTarget)) {
        fileTree.classList.remove('file-tree--drop-target');
      }
    });
    fileTree.addEventListener('drop', function (ev: any) {
      ev.preventDefault();
      fileTree.classList.remove('file-tree--drop-target');
      const dt = ev.dataTransfer;
      if (dt && dt.files) ingestUploadedFiles(dt.files);
    });
  }

  /** Minimal transient notification for upload/skip summaries.
   *  Single reusable div appended on first show; auto-fades after
   *  ~2.5 s. No queue — successive calls just overwrite the
   *  current message and reset the timer. */
  let _toastTimer: any = null;
  function showToast(msg: string) {
    let t = document.getElementById('gallery-toast');
    if (!t) {
      t = document.createElement('div');
      t.id = 'gallery-toast';
      // Announce transient outcomes (upload/convert summaries) to screen
      // readers. polite = wait for a pause; atomic = read the whole message.
      t.setAttribute('role', 'status');
      t.setAttribute('aria-live', 'polite');
      t.setAttribute('aria-atomic', 'true');
      document.body.appendChild(t);
    }
    t.textContent = desktop ? msg.replace(/^Error invoking remote method '[^']+': Error: /, '') : msg;
    t.style.display = 'block';
    t.style.opacity = '1';
    if (_toastTimer) clearTimeout(_toastTimer);
    _toastTimer = setTimeout(function () {
      if (!t) return;
      t.style.opacity = '0';
      _toastTimer = setTimeout(function () {
        if (t) t.style.display = 'none';
      }, 300);
    }, 2500);
  }

  /** Delete a user-store entry and optionally navigate the gallery
   *  to a fallback path (e.g. the original after a "Reset to
   *  original"). The store's subscribe fires automatically, which
   *  redraws the sidebar. */
  function deleteUserFile(path: string, navigateTo: string | null) {
    const userStore = window.FlatPPLWebUserStore;
    if (!userStore) return;
    drafts.delete(path);
    userStore.remove(path);
    if (navigateTo) {
      window.FlatPPLWebRouter.navigateTo({ model: navigateTo });
    } else {
      // No fallback — if the current model was just deleted, route
      // to whatever the next manifest entry is so the gallery
      // shows something. The user-store subscriber redraws the
      // tree separately.
      const cur = window.FlatPPLWebRouter.parseHash();
      if (cur.model === path) {
        const fallback = manifest && manifest.entries && manifest.entries[0]
          ? manifest.entries[0].path : null;
        if (fallback) window.FlatPPLWebRouter.navigateTo({ model: fallback });
      }
    }
  }

  /** Build the default starter source for a new ephemeral file.
      A one-line comment is friendlier than an empty buffer — the
      user can delete it or build from it. The variant comes from
      the file extension; the engine handles the rest. */
  function starterSourceFor(path: any) {
    return '# ' + basenameOf(path) + '\n';
  }

  /** Sanitize a user-supplied filename into a path the rest of the
      gallery accepts: strip surrounding whitespace, prepend `new/`
      if missing, append a default extension when none of the known
      model extensions (file-types.mts MODEL_EXTENSIONS) are present. */
  function normalizeEphemeralPath(raw: any) {
    let s = String(raw || '').trim();
    if (!s) return null;
    if (!s.startsWith('new/')) s = 'new/' + s;
    const FT = window.FlatPPLFileTypes;
    const exts: string[] = (FT && FT.MODEL_EXTENSIONS) || ['.flatppl'];
    const lower = s.toLowerCase();
    const hasKnownExt = exts.some(function (ext: string) { return lower.endsWith(ext); });
    if (!hasKnownExt) s = s + '.flatppl';
    return s;
  }

  /** "+ New file" handler. Prompt for a name (default = next
      auto-numerated untitled), stash a starter source in the
      ephemeral store, and navigate to the new path. Auto-enables
      edit mode so the user can start typing immediately. */
  async function onNewFileClick() {
    const eph = window.FlatPPLWebEphemeral;
    if (!eph) return;
    const defaultPath = eph.nextUntitled('.flatppl');
    const raw = await promptName(
      desktop ? 'New file name' : 'New file name. Save keeps it in this browser:', basenameOf(defaultPath));
    if (raw == null) return;
    const path = normalizeEphemeralPath(raw);
    if (!path) return;
    // Collision check across both the manifest and the ephemeral store.
    const collidesWithManifest = manifest && manifest.entries
      && manifest.entries.some(function (e: any) { return e.path === path; });
    if (eph.has(path) || window.FlatPPLWebBundles?.has(path) || collidesWithManifest) {
      window.alert('A file with this name already exists: ' + basenameOf(path));
      return;
    }
    eph.add(path, starterSourceFor(path));
    if (!editEnabled && (window.__FLATPPL_CONFIG__ || {}).allowEdit) {
      setEditMode(true);
    }
    window.FlatPPLWebRouter.navigateTo({ model: path });
    layout?.closeFiles();
    layout?.showPane('source');
  }

  function onTreeClick(ev: any) {
    if (ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
    ev.preventDefault();
    const path = ev.currentTarget.dataset.path;
    if (path) {
      window.FlatPPLWebRouter.navigateTo({ model: path });
      layout?.closeFiles();
    }
  }

  async function applyState(state: any, pasted = false) {
    const seq = ++navigationSeq;
    if (state.error) { showError('Link', new Error(state.error)); return; }
    if (embed && state.model !== lastModel) {
      (document.getElementById('embed-open') as HTMLButtonElement).disabled = true;
    }
    if (state.share && (shareOrigins.get(window.FlatPPLWebBundles?.folder(state.model)) !== state.share
        || !window.FlatPPLWebBundles?.has(state.model))) {
      lastModel = null;
      sourceEditor?.setReadOnly?.(true);
      showSource('# Opening shared model …', 'Shared model');
      try {
        const api = await loadShare();
        const decoder = api.createShareCodec();
        let shared: any;
        try { shared = await decoder.decode(state.share); }
        catch (error: any) {
          if (seq !== navigationSeq) return;
          if (!(error instanceof api.ShareApprovalRequired)) throw error;
          const approved = embed ? await approveEmbed(error.message, 'Open preview') : window.confirm(error.message);
          if (seq !== navigationSeq) return;
          if (!approved) {
            if (embed) frameNotice('Opening cancelled.');
            showSource('# Opening cancelled.', 'Shared model');
            return;
          }
          shared = await decoder.decode(state.share, error.bytes);
        } finally { decoder.dispose(); }
        if (seq !== navigationSeq) return;
        const opened = await window.FlatPPLWebBundles.open(shared.archive, 'shared-model',
          (folder: string) => !Array.from(drafts.keys()).some(path => inBundle(path, folder)),
          { limits: shared.limits });
        if (seq !== navigationSeq) {
          if (!opened.reused) await window.FlatPPLWebBundles.discard(opened.path);
          return;
        }
        const folder = window.FlatPPLWebBundles.folder(opened.path);
        // The shared view applies until the URL names a member, as after navigating and reloading.
        const view = state.model ? { model: state.model.replace(/^(?:new|user)\/[^/]+\//, ''), target: state.target }
          : { model: shared.model, target: state.target ?? shared.target };
        const selection = await previewMember(folder, opened.path, view.model);
        if (seq !== navigationSeq) {
          if (!opened.reused) await window.FlatPPLWebBundles.discard(opened.path);
          return;
        }
        // The address bar keeps the shorter link token, also after a QR code.
        shareOrigins.set(folder, shared.link);
        const next = { model: selection, target: view.target,
          share: opened.reused ? null : shared.link, archive: null };
        const router = window.FlatPPLWebRouter;
        if (router.serialize(next) === router.serialize(router.parseHash())) {
          return applyState(next);
        }
        if (router.navigateTo(next) === false || pasted) {
          showToast('Browsers can lose long links on reload. Save this preview to keep it.');
        }
      } catch (error) { if (seq === navigationSeq) showError('Shared model', error); }
      return;
    }
    const archive = state.archive || (state.model && /\.zip(?:[?#]|$)/i.test(state.model)
      && !window.FlatPPLWebBundles?.has(state.model) ? state.model : null);
    if (archive && (archiveOrigins.get(window.FlatPPLWebBundles?.folder(state.model)) !== archive
        || !window.FlatPPLWebBundles?.has(state.model))) {
      lastModel = null;
      sourceEditor?.setReadOnly?.(true);
      try {
        const bytes = await window.FlatPPLWebResolver.readBytes(archive, {},
          window.FlatPPLWebBundles.LINK_LIMITS?.maxArchiveBytes);
        if (seq !== navigationSeq) return;
        const opened = await window.FlatPPLWebBundles.open(bytes, basenameOf(archive),
          (folder: string) => !Array.from(drafts.keys()).some(path => inBundle(path, folder)),
          { limits: window.FlatPPLWebBundles.LINK_LIMITS });
        const requested = state.archive && state.model?.replace(/^(?:new|user)\/[^/]+\//, '');
        const folder = window.FlatPPLWebBundles.folder(opened.path);
        const selection = await previewMember(folder, opened.path, requested);
        if (seq !== navigationSeq) {
          if (!opened.reused) await window.FlatPPLWebBundles.discard(opened.path);
          return;
        }
        archiveOrigins.set(folder, archive);
        const next = { model: selection, target: state.target,
          archive: opened.reused ? null : archive, share: null };
        if (window.FlatPPLWebRouter.serialize(next) === window.FlatPPLWebRouter.serialize(state)) {
          return applyState(next);
        }
        window.FlatPPLWebRouter.navigateTo(next);
      } catch (error) { if (seq === navigationSeq) showError(state.model, error); }
      return;
    }
    // Repaint tree highlight even before the fetch completes.
    renderTree(state.model);
    updateHeaderButtons();
    if (state.model !== lastModel) revealFile(state.model);

    const previewFolder = window.FlatPPLWebBundles?.folder(state.model);
    if (previewFolders.has(previewFolder)) {
      // An explicit choice in Files supersedes the member from the link.
      if (pendingMembers.get(previewFolder)?.root !== state.model) pendingMembers.delete(previewFolder);
      try {
        // Read only this member. Module resolution also parses sources, so it
        // must wait alongside the editor's semantic analysis and the viewer.
        const bytes = await window.FlatPPLWebResolver.readBytes(state.model, draftSnapshot());
        if (seq !== navigationSeq) return;
        const source = new TextDecoder().decode(bytes);
        currentBundle = null;
        showSource(source, state.model, drafts.get(state.model)?.baseline ?? source, true);
        lastModel = state.model;
        sourceEditor?.setReadOnly?.(!!embed || !editEnabled);
        const run = async () => {
          if (seq !== navigationSeq || !previewFolders.delete(previewFolder)) return;
          lastModel = null;
          const member = pendingMembers.get(previewFolder)?.member;
          if (member) {
            pendingMembers.delete(previewFolder);
            try {
              const selected = await window.FlatPPLWebBundles.select(previewFolder, member);
              if (seq !== navigationSeq) return;
              if (selected && selected !== state.model) {
                window.FlatPPLWebRouter.navigateTo({ ...state, model: selected });
                return;
              }
            } catch (error) {
              if (seq === navigationSeq) showError(state.model, error);
              return;
            }
          }
          void applyState(window.FlatPPLWebRouter.parseHash());
        };
        if (embed) {
          viewer.dispose();
          layout.setPreview(true);
          frameSelection(state.model, state.target);
          frameNotice('Inspect the source before running this shared model.', run);
        } else viewer?.update(source, null, { preview: true, run });
        document.title = 'FlatPPL: ' + displayName(state.model) + ' (preview)';
      } catch (error) { if (seq === navigationSeq) showError(state.model, error); }
      return;
    }

    // Ephemeral files have no on-disk source — they're meaningless
    // outside edit mode. Auto-enable edit mode when navigating to
    // one (gated by allowEdit so a strictly read-only deploy still
    // can't unlock editing through a hash-link).
    const ephRef = window.FlatPPLWebEphemeral;
    if (ephRef && state.model && ephRef.has(state.model)
        && !editEnabled
        && (window.__FLATPPL_CONFIG__ || {}).allowEdit) {
      setEditMode(true);
    }

    // Same model, target-only change: skip the fetch and the source-
    // pane rewrite entirely. The editor IS the source of truth now —
    // rewriting it with the cached original would wipe any user edits
    // and reset the cursor. Read the live text directly out of the
    // editor; fall back to the last rendered text only if the editor
    // hasn't mounted yet (boot race).

    if (state.model && state.model === lastModel) {
      frameSelection(state.model, state.target, sourceEditor?.getSource());
      if (viewer) {
        const liveText = sourceEditor
          ? sourceEditor.getSource()
          : (lastRenderedSource || '');
        // pushHistory: true — target-only navigation within one model
        // (source-pane click, cursor-driven onNavigate from the
        // editor, file-tree re-click on the current entry). Treat it
        // as a user-initiated step so the viewer's in-pane back button
        // becomes useful for "where was I before I jumped to X". Has
        // the side-effect that browser back/forward through the same
        // model will also grow the viewer history; that's acceptable
        // (history is capped, and the viewer's back-btn just walks
        // whatever's on the stack).
        viewer.update(liveText, state.target || null, bundleOptions(currentBundle, { pushHistory: true }));
      }
      document.title = state.model
        ? ('FlatPPL: ' + displayName(state.model) + (state.target ? ' / ' + state.target : ''))
        : 'FlatPPL';
      return;
    }

    if (!state.model) {
      currentBundle = null;
      showSource(FALLBACK_SOURCE, 'untitled');
      if (viewer) viewer.update(FALLBACK_SOURCE, state.target || null);
      document.title = 'FlatPPL';
      lastModel = null;
      return;
    }
    // The loading placeholder is no longer the last model's source. A
    // return to that model must reload it rather than reuse this buffer.
    lastModel = null;
    sourceEditor?.setReadOnly?.(true);
    const placeholder = '# Loading ' + state.model + ' …';
    showSource(placeholder, state.model, placeholder, true);
    try {
      const draft = drafts.get(state.model);
      const onSource = !embed && document.getElementById('playground-loading') ? (text: string) => {
        if (seq !== navigationSeq) return;
        // Render the text without semantic extensions until the bundle is
        // ready. Imports, parsing, charts and sampling run outside startup.
        showSource(text, state.model, draft ? draft.baseline : text, true);
        if (text.trim()) revealPlayground();
        else void welcomeLogo?.then(() => { if (seq === navigationSeq) revealPlayground(); });
      } : undefined;
      const bundle = await window.FlatPPLWebResolver.resolveBundle(state.model, draft?.source,
        { drafts: draftSnapshot(), onSource });
      if (seq !== navigationSeq) return;
      currentBundle = bundle;
      if (bundle.diskVersion) versions.set(state.model, bundle.diskVersion);
      await window.FlatPPLWebBundles?.registerGraph(bundle);
      if (seq !== navigationSeq) return;
      const entry = window.FlatPPLWebBundles?.displayPath(bundle.primaryPath);
      if (entry && entry !== state.model && window.FlatPPLWebBundles?.has(entry)) {
        window.FlatPPLWebRouter.navigateTo({ model: entry, target: state.target });
        return;
      }
      if (embed) {
        layout.setPreview(false);
        frameSelection(state.model, state.target, bundle.primarySource);
        renderTree(state.model);
      }
      showSource(bundle.primarySource, state.model, draft ? draft.baseline : bundle.primarySource);
      sourceEditor?.setReadOnly?.(!editEnabled || !!bundle.binary);
      const saved = openedRuns.get(state.model);
      const savedRun = saved && !Object.keys(bundle.files || {}).some(p => drafts.has(p))
        && state.target === saved.item.name && saved.item.source === bundle.primarySource ? saved : undefined;
      if (viewer) viewer.update(bundle.primarySource, state.target || null,
        bundleOptions(bundle, savedRun ? {savedRun} : {}));
      document.title = 'FlatPPL: ' + displayName(state.model) + (state.target ? ' / ' + state.target : '');
      lastModel = state.model;
      updateHeaderButtons();
    } catch (err) {
      if (seq !== navigationSeq) return;
      console.error('[@flatppl/web] resolveBundle failed:', err);
      showError(state.model, err);
      sourceEditor?.setReadOnly?.(true);
      document.title = 'FlatPPL: ' + displayName(state.model) + ' (error)';
      // Leave lastModel null so a successful retry triggers the
      // full fetch + source-rewrite path.
    }
  }

  // The desktop host retains all file handles. Drafts and navigation still
  // belong to this editor, just as they do for a bundled example.
  const revealOnDisk = (key: string) => desktop.reveal(key).catch((e: Error) => showToast(e.message));

  async function closeProject(key: string) {
    const inside = (p: string) => p.startsWith(key + '/');
    if ([...drafts.keys()].some(inside)) return showToast('Save or revert your edits before closing this folder.');
    try {
      if (diskFile(key)) await desktop.closeProject(key);
      else {
        for (const path of projects.get(key)?.paths || []) {
          window.FlatPPLWebResolver.runFiles.delete(path);
          openedRuns.delete(path);
        }
      }
      projects.delete(key);
      for (const path of versions.keys()) if (inside(path)) versions.delete(path);
      const current = window.FlatPPLWebRouter.parseHash().model;
      if (!current || !inside(current)) return renderTree(current);
      const eph = window.FlatPPLWebEphemeral;
      const next = [...projects.values()].find(p => p.paths.length)?.paths[0] || eph.list()[0]?.path;
      const model = next || eph.nextUntitled('.flatppl');
      if (!next) eph.add(model, '');
      window.FlatPPLWebRouter.navigateTo({ model });
    } catch (e: any) { showToast(e.message); }
  }

  async function saveToDisk(path: string, text: string) {
    try {
      const version = await desktop.save(path, text, versions.get(path));
      versions.set(path, version);
      const latest = editorBufferFor(path);
      if (latest == null || latest === text) drafts.delete(path);
      else drafts.set(path, { source: latest, baseline: text });
      if (lastModel === path) lastSavedSource = text;
      renderTree(window.FlatPPLWebRouter.parseHash().model);
      updateDirtyMarker();
      showToast('Saved ' + basenameOf(path) + '.');
    } catch (e: any) { showToast(e.message); }
  }

  function showProject(data: any, target?: string) {
    if (!data) return;
    projects.set(data.listing.id, data.listing);
    if (fileFilter) fileFilter.value = '';
    if (!data.active) return revealFolder(data.listing.id);
    const current = window.FlatPPLWebRouter.parseHash();
    if (current.model === data.active) {
      renderTree(current.model);
      revealFile(data.active, true);
      return;
    }
    window.FlatPPLWebRouter.navigateTo({ model: data.active, target });
  }

  async function saveAs(path: string, text: string) {
    try {
      const cur = window.FlatPPLWebRouter.parseHash();
      let members;
      if (/\.flatppl$/i.test(path) && window.FlatPPLEngine.sourceDependencies(text).length) {
        const resolver = window.FlatPPLWebResolver;
        const graph = await resolver.resolveBundle(path, text, { drafts: draftSnapshot(), strict: true });
        members = resolver.modelFiles(path, graph);
      }
      const result = await desktop.saveAs(basenameOf(path), text, members);
      if (!result) return;
      if (editorBufferFor(path) === text) {
        if (result.active) notebook?.moveDraft(path, result.active);
        drafts.delete(path);
        if (window.FlatPPLWebEphemeral?.has(path)) window.FlatPPLWebEphemeral.remove(path);
      }
      showProject(result, cur.model === path ? cur.target : undefined);
    } catch (e: any) { showToast('Save failed. ' + e.message); }
  }

  // A run has its own file namespace. Opened results cannot read through
  // to the live project and editing a copy never overwrites the saved run.
  const openedRuns = new Map<string, {item:any; plot:any}>();
  let comparePanel: () => any;
  const desktopUI = () => import('./desktop-ui.js');

  async function activePanel() {
    if (!viewer?.viewerHandle?.()) {
      const eph = window.FlatPPLWebEphemeral;
      const model = eph.nextUntitled('.flatppl');
      eph.add(model, '');
      window.FlatPPLWebRouter.navigateTo({model});
      await applyState({model});
    }
    const panel = comparePanel();
    if (!panel) throw new Error('Open a model first.');
    return panel;
  }

  async function importAnalyses(files: File[], append: boolean) {
    try {
      const {decodeAnalysis} = await import('./analysis.js');
      const runs = [];
      for (const file of files) {
        if (file.size > 64 * 1024 * 1024) throw Error('Analysis exceeds the 64 MiB archive limit.');
        runs.push(await decodeAnalysis(new Uint8Array(await file.arrayBuffer()), file.name));
      }
      if (append || runs.length > 1) await compareRuns(runs);
      else if (runs.length) await openRun(runs[0]);
    } catch (e: any) { showToast('Cannot open analysis. ' + e.message); }
  }

  function pickAnalysis(append: boolean) {
    const input = document.createElement('input');
    input.type = 'file';
    input.accept = '.flatpplrun,.zip';
    input.multiple = append;
    input.onchange = () => { if (input.files?.length) void importAnalyses([...input.files], append); };
    input.click();
  }

  async function downloadAnalysis(mode: 'setup' | 'results') {
    try {
      const panel = comparePanel();
      if (!panel) throw Error('Open a model first.');
      const snapshot = panel.runSnapshot(mode);
      const stem = snapshot.summary.kind === 'comparison' ? 'comparison'
        : snapshot.summary.models[0].file.replace(/\.flatppl$/i, '');
      const {encodeAnalysis} = await import('./analysis.js');
      downloadBytes(await encodeAnalysis(snapshot), stem + (mode === 'setup' ? '-setup' : '') + '.flatpplrun.zip');
    } catch (e: any) { showToast('Cannot export analysis. ' + e.message); }
  }

  function analysisMenu(btn: HTMLElement) {
    if (_ctxMenuTrigger === btn) return hideTreeContextMenu();
    const scope = comparePanel()?.comparing() ? 'comparison' : 'model';
    showToolsMenu(btn, [
      {label:'Open analysis…', action:() => pickAnalysis(false)},
      {label:'Add analyses to Compare…', action:() => pickAnalysis(true)},
      {label:'Download ' + scope + ' with draws', group:true, action:() => { void downloadAnalysis('results'); }},
      {label:'Download setup without draws', action:() => { void downloadAnalysis('setup'); }},
    ]);
  }

  async function openRun(run: any) {
    if (!run) return;
    const panel = await activePanel();
    const snapshot = await panel.unpackRun(run);
    if (snapshot.kind === 'comparison') {
      if (panel.hasModels() && !window.confirm('Replace the current comparison with “' + run.name + '”?')) return;
      await panel.restoreModels(snapshot, run.name, false);
      return;
    }
    const item = snapshot.models[0];
    if ((!item.measure && !run.snapshot) || !snapshot.plot) throw new Error('Missing draws or plot settings.');
    panel.closeCompare();
    const paths = Object.keys(item.opts.bundle.files);
    for (const path of paths) window.FlatPPLWebResolver.runFiles.set(path, item.opts.bundle.files[path]);
    projects.set(snapshot.id, {id:snapshot.id, label:run.name, paths});
    openedRuns.set(item.path, {item, plot:snapshot.plot});
    fileFilter!.value = '';
    window.FlatPPLWebRouter.navigateTo({model:item.path, target:item.name});
    layout?.showPane('viewer');
    const toggle = document.getElementById('plot-toggle');
    if (toggle?.getAttribute('aria-pressed') === 'false') toggle.click();
  }

  async function compareRuns(runs: any[]) {
    const panel = await activePanel();
    const data = await Promise.all(runs.map(run => panel.unpackRun(run)));
    await panel.restoreModels({models:data.flatMap(d => d.models), wanted:data[0].wanted}, '', true);
  }

  async function analyzeRuns(runs: any[], ids: string[]) {
    const panel = await activePanel();
    const {openAnalysis} = await import('./run-analysis.js');
    const models = [];
    const selected = new Set<string>();
    let qs;
    try {
      for (const run of runs) {
        const data = await panel.unpackRun(run);
        if (!qs && data.quantiles?.length) qs = data.quantiles;
        for (const key of data.wanted || []) selected.add(key);
        for (const model of data.models) models.push(await panel.analyzeRun(model));
      }
      openAnalysis(models, panel.analysisTools, selected, ids, qs);
    } catch (e) {
      for (const model of models) model.close();
      throw e;
    }
  }

  async function compareHistory(path: string) {
    if (!diskFile(path) || !/\.flatppl$/i.test(path)) throw new Error('Open a FlatPPL file in a local Git project first.');
    const ui = await desktopUI();
    const panel = await activePanel();
    const project = displayName(path).split('/')[0];
    await ui.history(path, async refs => {
      const drafts = draftSnapshot();
      const models = [];
      for (const ref of refs) {
        const revision = ref === 'working' ? undefined : ref;
        const graph = revision
          ? await window.FlatPPLEngine.resolveBundleBytes(path, await desktop.gitFile(path, revision, path),
              (key: string) => key.startsWith('flatppl-zip:') ? null : desktop.gitFile(path, revision, key), {strict:true})
          : await window.FlatPPLWebResolver.resolveBundle(path, undefined, {strict:true, drafts});
        const {sources, files, resolutions} = graph;
        models.push({source:graph.primarySource, path, revision, project, opts:{
          path, variant:'flatppl', bundle:{sources, files, resolutions},
        }});
      }
      await panel.restoreModels({models}, '', true);
    });
  }

  async function desktopCommand(command: string, value?: any) {
    const current = window.FlatPPLWebRouter.parseHash();
    const path = current.model;
    try {
      switch (command) {
        case 'new': return onNewFileClick();
        case 'save':
          if (document.activeElement?.closest('.cp-source')) return comparePanel()?.applySourceEdit();
          return handleSave();
        case 'save-as':
          if (path && path === lastModel && !currentBundle?.binary) return saveAs(path, sourceEditor.getSource());
          return showToast('Open a text file first.');
        case 'reveal':
          if (diskFile(path)) return revealOnDisk(path);
          return showToast('Save a file to disk first.');
        case 'save-run': {
          if (!viewer?.viewerHandle?.()) return showToast('Open a sampled model first.');
          const {summary, files} = comparePanel().runSnapshot();
          const name = await desktop.saveRun(path, summary, files);
          if (name) showToast('Saved ' + name + '.');
          return;
        }
        case 'history': await compareHistory(value || path); return;
        case 'runs': await (await desktopUI()).runs(openRun, compareRuns, analyzeRuns); return;
        case 'open-run': await openRun(await desktop.openRun()); return;
        case 'folder': case 'file': case 'opened': {
          const data = command === 'opened' ? value : await desktop.pick(command === 'folder');
          if (data?.archive) {
            const {bytes, name} = data.archive;
            await ingestUploadedFiles([new File([bytes], name)]);
          } else if (data?.run) await openRun(data.run);
          else showProject(data);
          return;
        }
        case 'notice': return showToast(value);
        case 'changed': {
          if (value.error) return showToast(value.error);
          if (!projects.has(value.listing.id)) return;
          projects.set(value.listing.id, value.listing);
          renderTree(path);
          if (!diskFile(path) || !value.changed.some((key: string) => key === path || currentBundle?.files?.[key])) return;
          if (value.changed.includes(path)) {
            if (!value.listing.paths.includes(path)) return showToast('File removed from disk. Use Save As to keep a copy.');
            const file = await desktop.read(path);
            if (versions.get(path) === file.version && value.changed.length === 1) return;
          }
          if (path !== lastModel) return;
          if (drafts.has(path)) return showToast('The project changed on disk. Your unsaved edits are still here.');
          lastModel = null;
          await applyState(current);
          showToast('Reloaded changes from disk.');
          return;
        }
      }
    } catch (error: any) { showToast(error.message); }
  }

  async function startDesktop(panel: () => any) {
    const buttons = document.querySelector('.fp-product-nav');
    const upload = document.getElementById('upload-btn');
    if (upload) upload.title = 'Import a ZIP archive or copy files into FlatPPL. Drop files here to open them on disk.';
    const save = document.getElementById('save-btn');
    if (save) save.title = 'Save file';
    if (buttons) {
      buttons.querySelectorAll('a').forEach(a => a.remove());
      for (const [command, label] of [['save-run','Save run…'], ['runs','Run library'], ['history','Git history'], ['folder', 'Open folder…'], ['file', 'Open file…']]) {
        const button = document.createElement('button');
        button.type = 'button';
        button.id = 'desktop-' + command;
        if (command === 'history') button.hidden = true;
        button.className = 'fp-btn';
        button.textContent = label;
        button.onclick = () => { void desktopCommand(command); };
        buttons.prepend(button);
      }
    }
    const welcome = document.getElementById('welcome-upload-btn');
    if (welcome) {
      welcome.removeEventListener('click', onUploadClick);
      welcome.textContent = 'Saved comparisons…';
      welcome.onclick = () => panel()?.openSaved();
    }
    for (const p of await desktop.ready(desktopCommand)) projects.set(p.id, p);
    updateHeaderButtons();
    renderTree(window.FlatPPLWebRouter.parseHash().model);
  }

  function installFileSearch() {
    if (embed && fileFilter) {
      fileFilter.placeholder = fileFilter.title = 'Find files';
    }
    fileTree?.addEventListener('keydown', treeKeydown);
    document.getElementById('reveal-file-btn')?.addEventListener('click', () => {
      revealFile(window.FlatPPLWebRouter.parseHash().model, true);
    });
    fileFilter?.addEventListener('input', function () {
      renderTree(window.FlatPPLWebRouter.parseHash().model);
    });
    // Decode the fragment directly. A browser can reject a long URL before
    // navigating, even when the complete model fits in the preview.
    if (!embed) fileFilter?.addEventListener('paste', function (ev: ClipboardEvent) {
      const text = ev.clipboardData?.getData('text/plain').trim() || '';
      const hash = text.indexOf('#');
      if (hash < 0 || (hash > 0 && !/^https?:\/\//i.test(text))) return;
      const state = window.FlatPPLWebRouter.parseHash(text.slice(hash));
      if (!state.share || state.archive || state.error) return;
      ev.preventDefault();
      this.value = '';
      layout?.showPane('source');
      void applyState(state, true);
    });
    fileFilter?.addEventListener('keydown', function (ev: KeyboardEvent) {
      if (ev.key === 'ArrowDown') {
        ev.preventDefault();
        fileTree?.querySelector('.file-folder-header, .file-list-link')?.focus();
      } else if (ev.key === 'Enter') {
        ev.preventDefault();
        fileTree?.querySelector('.file-list-link')?.click();
      } else if (ev.key === 'Escape' && fileFilter?.value) {
        ev.preventDefault();
        ev.stopPropagation();
        fileFilter.value = '';
        renderTree(window.FlatPPLWebRouter.parseHash().model);
      }
    });
    document.addEventListener('keydown', function (ev: KeyboardEvent) {
      if ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === 'k') {
        ev.preventDefault();
        layout?.revealFiles();
        fileFilter?.focus();
        fileFilter?.select();
      }
    });
  }

  function installPageActions() {
    document.getElementById('retry-save-btn')?.addEventListener('click', handleSave);
    document.getElementById('save-error-download-btn')?.addEventListener('click', onDownloadClick);
    document.getElementById('try-model-btn')?.addEventListener('click', function () {
      window.FlatPPLWebRouter.navigateTo({ model: 'examples/linear-regression.flatppl' });
    });
    document.getElementById('browse-examples-btn')?.addEventListener('click', function () {
      layout?.revealFiles();
      fileFilter?.focus();
    });
    const welcomeUpload = document.getElementById('welcome-upload-btn');
    if (welcomeUpload) {
      welcomeUpload.hidden = !(window.__FLATPPL_CONFIG__ || {}).allowEdit;
      welcomeUpload.addEventListener('click', onUploadClick);
    }

    // Inline rename of the active user/ file: click the header filename, or
    // press F2 anywhere outside a form field. Both no-op for read-only /
    // non-user files (gated inside startHeaderRename).
    if (sourceHeader) {
      sourceHeader.addEventListener('click', function () { startHeaderRename(); });
    }
    document.addEventListener('keydown', function (ev: any) {
      if (ev.key !== 'F2') return;
      const tag = ev.target && ev.target.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA') return;
      ev.preventDefault();
      startHeaderRename();
    });

    // Back / forward navigate through the browser's URL-hash
    // history. Hash navigation pushes entries automatically on every
    // router.navigateTo, so binding clicks, cursor moves onto a
    // binding, file-tree clicks, and DAG node selections all
    // become history entries the user can walk through. The
    // browser controls the history cap (~50 entries on most
    // browsers); we don't try to override it.
    const backBtn = document.getElementById('nav-back');
    const fwdBtn  = document.getElementById('nav-forward');
    if (backBtn) backBtn.addEventListener('click', function () { window.history.back(); });
    if (fwdBtn)  fwdBtn.addEventListener('click',  function () { window.history.forward(); });

    // "Visualize whole module" button in the shared source toolbar.
    // Drops the focused target so the DAG renders every binding.
    // Routes purely through the hash router — the viewer's
    // host.setTarget hook keeps URL = viewer focus in sync, so
    // there's no longer a divergent-state case that needed an
    // explicit viewer.update fallback.
    const showModuleBtn = document.getElementById('show-module-btn');
    if (showModuleBtn) {
      showModuleBtn.addEventListener('click', function () {
        const cur = window.FlatPPLWebRouter.parseHash();
        window.FlatPPLWebRouter.navigateTo({ model: cur.model, target: null });
      });
    }

    // Editor tools button (wrench): toggles a dropdown of tools for the active
    // file (currently Convert to FlatPPL). Visibility is set by
    // updateHeaderButtons; the menu is reused from the tree context menu.
    const toolsBtn = document.getElementById('tools-btn');
    if (toolsBtn) {
      toolsBtn.addEventListener('click', function () {
        if (_ctxMenuTrigger === toolsBtn) { hideTreeContextMenu(); return; }
        showToolsMenu(toolsBtn);
      });
    }

    // Convert availability is decided at BUILD TIME — build-flags.js sets
    // __FLATPPL_CONFIG__.convert (true when the build provisioned the wasm
    // artifact; false for a FLATPPL_CONVERT=off build). No runtime probe: the
    // flag and the artifact are produced together, so the UI never promises a
    // command the build didn't ship.
    const convertFile = document.getElementById('convert-file-btn');
    if (convertFile && convertAvailable && window.__FLATPPL_CONFIG__?.allowEdit) {
      convertFile.hidden = false;
      convertFile.addEventListener('click', chooseConversion);
    }

    // Source-pane header buttons for the currently-loaded file:
    //   Download — always visible when a file is loaded; same
    //              action as the tree context-menu's Download.
    //   Delete   — user files and opened bundles; same action as
    //              the tree context-menu's Delete or Discard.
    // Both buttons read the current model from the router on
    // click rather than holding a reference, so they stay correct
    // across navigation. Visibility is refreshed by
    // updateHeaderButtons on URL changes and user-store events.
    const downloadBtn = document.getElementById('download-btn');
    const deleteBtn   = document.getElementById('delete-btn');
    if (downloadBtn) downloadBtn.addEventListener('click', onDownloadClick);
    document.getElementById('share-btn')?.addEventListener('click', () => { void shareModel(); });
    if (deleteBtn)   deleteBtn.addEventListener('click',   onDeleteClick);

    // Tab-close / reload / external-navigation guard. Standard
    // beforeunload pattern: setting returnValue to a non-empty
    // value triggers the browser's native "Leave site? Changes
    // you made may not be saved" prompt. Modern browsers ignore
    // the actual string and show a generic message; the gate is
    // what matters. Only fires when something would actually be
    // lost (per hasUnsavedWork), so unmodified sessions reload
    // silently as before.
    window.addEventListener('beforeunload', function (ev: BeforeUnloadEvent) {
      if (!hasUnsavedWork()) return;
      ev.preventDefault();
      // Required for the prompt to fire in older Chromium-based
      // browsers; ignored by current Chrome / Firefox / Safari
      // but harmless to set.
      ev.returnValue = '';
    });

  }

  async function boot() {
    const config = window.__FLATPPL_CONFIG__ ||= {};
    config.approveDocumentImage = window.FlatPPLWebResolver.approveImage;
    config.maxMathDataBytes = 8 * 1024 ** 2;
    convertAvailable = !!config.convert;
    sourceHeader = document.getElementById('source-header');
    if (!embed || embed.view === 'full') {
      fileTree = document.getElementById('file-tree');
      fileFilter = document.getElementById('file-filter') as HTMLInputElement | null;
      installFileSearch();
    }
    if (embed) {
      config.approveEmbed = approveEmbed;
      const open = document.getElementById('embed-open') as HTMLButtonElement;
      open.disabled = true;
      open.onclick = () => { void openInPlayground(); };
      // Links in prose must leave this frame's edits and the article's Back
      // history alone. Files navigation stays inside the scoped workspace.
      document.addEventListener('click', event => {
        const link = event.target instanceof Element && event.target.closest<HTMLAnchorElement>('a[href]');
        if (!link || link.hasAttribute('download') || fileTree?.contains(link)) return;
        const href = link.getAttribute('href')!;
        if (href.startsWith('#')) link.href = new URL(href, shareBase()).href;
        link.target = '_blank';
        link.rel = 'noopener noreferrer';
      }, true);
    } else installPageActions();

    if (!window.FlatPPLViewer || typeof window.FlatPPLViewer.mount !== 'function') {
      throw new Error('FlatPPLViewer.mount is not available');
    }
    const missing: string[] = [];
    if (!window.FlatPPLWebResolver) missing.push('resolver');
    if (!window.FlatPPLWebSurfaces) missing.push('surfaces');
    if (!window.FlatPPLWebRouter)   missing.push('router');
    if (!window.FlatPPLWebManifest) missing.push('manifest');
    if (missing.length) {
      throw new Error('Missing modules: ' + missing.join(', '));
    }

    // Install the layout manager (collapsible file pane + drag-to-
    // resize handles between every pair of adjacent panes). The
    // manager owns #app's grid-template-columns and persists the
    // user's chosen widths + collapse state in localStorage.
    if (window.FlatPPLWebLayout) {
      layout = window.FlatPPLWebLayout.install({
        toggleButton: document.getElementById('toggle-files'),
        onDockSource: () => paneOwner?.redock('source'),
      });
    }

    // Retarget matching shared-footer links when this deployment provides a
    // local page through its site overlay.
    if (!embed && window.FlatPPLWebFooter) {
      window.FlatPPLWebFooter.install(window.__FLATPPL_CONFIG__ || {});
    }

    // Mount the source editor eagerly. The editor is the only
    // source surface now (no read-only <pre>) — it lives in view-
    // only mode by default and the edit toggle flips it to writable.
    const editorContainer = document.getElementById('source-editor');
    if (editorContainer && window.FlatPPLWebEditor) {
      // Debounced viewer refresh — every keystroke triggering a
      // full DAG rebuild would be wasteful. 250ms collapses bursts
      // into one render after the user pauses typing.
      const debouncedViewerUpdate = debounce(async function (target: string, path: string, seq: number, revision: number) {
        const stale = () => seq !== navigationSeq || path !== lastModel || revision !== editRevision;
        if (!viewer || stale() || previewFolders.has(window.FlatPPLWebBundles?.folder(path))) return;
        try {
          const bundle = await resolveSnapshot(path);
          if (stale()) return;
          await window.FlatPPLWebBundles?.registerGraph(bundle);
          if (stale()) return;
          currentBundle = bundle;
          if (embed) frameSelection(path, path === embeddedModel ? embeddedTarget : target, bundle.primarySource);
          viewer.update(bundle.primarySource, target || null, bundleOptions(bundle));
        } catch (error: any) { if (!stale()) showToast('Cannot resolve model: ' + error.message); }
      }, 250);
      // Named, because the source window (pane breakout) calls them too.
      editorCallbacks = {
        onChange: function (text: any) {
          notebook?.sourceChanged();
          tableDrawer?.sourceChanged();
          // Retain edits in memory. Only an explicit Save writes browser storage.
          if (!editEnabled) return;
          const cur = window.FlatPPLWebRouter.parseHash();
          if (!cur.model || lastModel !== cur.model) return;
          ++editRevision;
          webHost.comparison?.panel?.sourceEdited();
          for (const [folder, changes] of bundleSaves) {
            if (inBundle(cur.model, folder)) changes.set(cur.model, { source: text, baseline: lastSavedSource });
          }
          if (window.FlatPPLWebEphemeral?.has(cur.model)) {
            window.FlatPPLWebEphemeral.update(cur.model, text);
          } else if (text !== lastSavedSource) {
            drafts.set(cur.model, { source: text, baseline: lastSavedSource });
          } else {
            drafts.delete(cur.model);
          }
          updateDirtyMarker();
          // A workspace pasted into an untitled model has no FlatPPL graph.
          if (window.FlatPPLFileTypes?.isJsonDraft(cur.model, text)) {
            viewer?.update(text, null);
          } else {
            debouncedViewerUpdate(cur.target, cur.model, navigationSeq, editRevision);
          }
        },
        onSave: handleSave,
        lintBundle: async function (text: string) {
          const path = lastModel;
          if (!path || currentBundle?.binary || previewFolders.has(window.FlatPPLWebBundles?.folder(path))) return null;
          const revision = editRevision;
          // An imported draft can change while the primary text stays equal.
          const graph = await window.FlatPPLWebResolver.resolveBundle(path, text, { drafts: draftSnapshot() });
          const diagnostics = await viewer?.viewerHandle?.()?.sourceDiagnosticsFor?.(text, bundleOptions(graph));
          if (path !== lastModel || revision !== editRevision) return [];
          return diagnostics ?? graph;
        },
        onNavigate: function (name: any) {
          const cur = window.FlatPPLWebRouter.parseHash();
          if (!lastModel || cur.model !== lastModel) return;
          window.FlatPPLWebRouter.navigateTo({ model: cur.model, target: name });
        },
      };
      localEditor = window.FlatPPLWebEditor.mountEditor(editorContainer, {
        initialSource: '',
        initialReadOnly: true,
        onTable: !embed && config.allowEdit ? (name:string) => editTable(lastModel!, name) : null,
        ...editorCallbacks,
      });
      sourceEditor = localEditor;
    }

    // Wire the edit-toggle button (visible only when allowEdit is
    // true) and restore the user's last edit-mode preference. The
    // editor is already mounted above so there's nothing async to
    // wait for — toggling is a synchronous Compartment reconfigure.
    setupEditToggle();
    if (convertAvailable && (config.allowEdit || embed) && localEditor?.view) {
      notebook = window.FlatPPLWebNotebook?.mount({
        editor: localEditor,
        draftSnapshot,
        get path() {
          return remoteEditor || currentBundle?.binary || previewFolders.has(window.FlatPPLWebBundles?.folder(lastModel))
            ? null : lastModel;
        },
        get context() { return bundleOptions(currentBundle); },
        get editing() { return editEnabled; },
        setEditMode, loadWasmApi, save: handleSave,
        loadAnalysis: () => import('./analysis.js'),
        download: downloadBytes,
        pickNotebook: onUploadClick,
        navigate(model) {
          window.FlatPPLWebRouter.navigateTo({ model });
          layout?.closeFiles();
          layout?.showPane('source');
        },
      });
    }

    // "+ New file" button: only visible when allowEdit is on. Same
    // gate as edit mode, since creating a file is meaningless when
    // editing is disabled. Subscribing to ephemeral changes here
    // keeps the file tree in sync as entries get added.
    const newFileBtn = document.getElementById('new-file-btn');
    const uploadBtn  = document.getElementById('upload-btn');
    if (!embed && config.allowEdit) {
      const formulaBtn = document.getElementById('formula-btn');
      if (formulaBtn && convertAvailable) {
        formulaBtn.hidden = false;
        formulaBtn.addEventListener('click', () => { void openFormula(); });
      }
      if (newFileBtn) {
        newFileBtn.hidden = false;
        newFileBtn.addEventListener('click', onNewFileClick);
      }
      if (uploadBtn) {
        uploadBtn.hidden = false;
        uploadBtn.addEventListener('click', onUploadClick);
      }
      installFileTreeDragDrop();
    }
    if (window.FlatPPLWebEphemeral && window.FlatPPLWebEphemeral.subscribe) {
      window.FlatPPLWebEphemeral.subscribe(function () {
        const cur = window.FlatPPLWebRouter.parseHash();
        renderTree(cur.model);
        updateHeaderButtons();
      });
    }
    if (window.FlatPPLWebUserStore && window.FlatPPLWebUserStore.subscribe) {
      window.FlatPPLWebUserStore.subscribe(function () {
        const cur = window.FlatPPLWebRouter.parseHash();
        renderTree(cur.model);
        updateHeaderButtons();
      });
    }
    window.FlatPPLWebBundles?.subscribe(() => {
      renderTree(window.FlatPPLWebRouter.parseHash().model);
      updateHeaderButtons();
    });

    const surfaceRoot = document.getElementById('surface-root');

    // Web host adapter for the viewer. The viewer calls these
    // host-side hooks for IDE-only concerns it can't perform itself
    // (cross-pane source navigation, panel-title updates, persisted
    // UI state). Each method is optional from the viewer's
    // standpoint; we implement only what makes sense for a web
    // gallery.
    //
    //   revealSourceLine(line, name, opts)
    //                          — Ctrl+click on a DAG node or a math-pane
    //                            row fires this with the binding's
    //                            source line: we move the caret there,
    //                            scroll and flash-highlight it, and the
    //                            caret move routes through onNavigate
    //                            like a click in the code would. The
    //                            math pane's PLAIN click passes
    //                            preserveFocus: the caret follows
    //                            silently (no onNavigate, no focus), so
    //                            the pane and the code stay in step
    //                            without re-targeting the DAG. The line
    //                            is zero-indexed, matching the tokenizer
    //                            (and the data-line attributes the
    //                            highlighter writes).
    //   setTitle(name)         — viewer requests a panel-title
    //                            update; we mirror it into the
    //                            document.title so the browser-tab
    //                            label reflects the focused binding.
    //
    // saveState / loadState are intentionally omitted — the URL hash
    // is the source of truth for navigation state, no per-tab storage
    // needed yet.
    const webHost = {
      startRun: desktop?.startRun,
      mountScratch(ctx: any, measure: any, controls: HTMLElement, header: HTMLElement) {
        const editable = window.__FLATPPL_CONFIG__?.allowEdit && !currentBundle?.binary && !remoteEditor;
        window.FlatPPLWebNotebook?.mountScratch(ctx, measure, controls, header,
          editable ? { editor: sourceEditor, setEditMode } : undefined);
      },
      comparison: !embed && localEditor && {
        async analysisFile(model?: string) {
          if (!model?.endsWith('.flatppl')) return;
          const path=model.slice(0,-8)+'.analysis.json';
          if (!localFiles?.has(path) && !diskFile(path) && !corpusPaths.has(path)
            && !window.FlatPPLWebResolver.runFiles.has(path)
            && !window.FlatPPLWebUserStore?.has(path) && !window.FlatPPLWebEphemeral?.has(path)) return;
          try {
            const file=await window.FlatPPLWebResolver.readBytes(path,draftSnapshot());
            if (file) return new TextDecoder().decode(file);
          } catch { return; }
        },
        promptName: desktop?.promptName,
        updateWelcome: updateDirtyMarker,
        savedFiles(path: string) {
          return openedRuns.get(path)?.item.opts.bundle.files;
        },
        savedSetup(path: string, name: string, source: string) {
          const item = openedRuns.get(path)?.item;
          return item?.name === name && item.source === source ? item.setup : undefined;
        },
        displayPath: (path: string) => displayName(window.FlatPPLWebBundles?.displayPath(path) ?? path),
        panel: null as { sourceEdited(): void; select(name: string | null): void; openSaved(): void } | null,
        current: () => sourceEditor.getSource(),
        // The viewer keys bundled inputs by member ID. The editor route uses the visible path.
        file: () => lastModel && (currentBundle?.primaryPath ?? lastModel),
        canEdit: (scope?: 'branch') => !!window.__FLATPPL_CONFIG__?.allowEdit && (scope === 'branch' || !currentBundle?.binary),
        async openCopy({ path, source, opts, letter, name }: {
          path: string; source: string; opts: { bundle?: object }; letter: string; name: string;
        }) {
          if (!window.__FLATPPL_CONFIG__?.allowEdit) throw new Error('Editing is disabled.');
          // Use the frozen inputs, even when the editor or disk now holds a newer revision.
          const bytes = await window.FlatPPLEngine.packBundle({
            sources: {}, files: {}, resolutions: {}, ...opts.bundle, primaryPath: path, primarySource: source,
          });
          const filename = basenameOf(window.FlatPPLWebBundles.displayPath(path)).replace(/\.flatppl$/i, '') + '-' + letter;
          const copy = await window.FlatPPLWebBundles.open(bytes, filename, () => false);
          if (!editEnabled) setEditMode(true);
          window.FlatPPLWebRouter.navigateTo({ model: copy.path, target: name });
          layout?.closeFiles();
          layout?.showPane('source');
        },
        enable: () => setEditMode(true),
        reveal: (line: number) => sourceEditor.revealLine(line),
        replace(from: number, to: number, text: string) {
          setEditMode(true);
          sourceEditor.replaceRange(from, to, text);
        },
        mountEditor: window.FlatPPLWebEditor?.mountEditor,
      },
      compactInfo: true,
      bindingHelp: window.FlatPPLWebEditor?.bindingHelp,
      revealSourceLine: function (line: any, _name: any, opts: any) {
        if (!opts?.preserveFocus) layout?.showPane('source');
        if (notebook?.reveal(line, !!opts?.preserveFocus)) return;
        if (sourceEditor && typeof sourceEditor.revealLine === 'function') {
          sourceEditor.revealLine(line, { silent: !!(opts && opts.preserveFocus) });
        }
      },
      setTitle: function (name: any) {
        // Reflect the focused binding in the browser tab; the model
        // name still leads the title.
        const cur = window.FlatPPLWebRouter.parseHash();
        const modelLabel = cur.model ? ('FlatPPL: ' + displayName(cur.model)) : 'FlatPPL';
        document.title = name ? (modelLabel + ' / ' + name) : modelLabel;
      },
      /** Mirror the viewer's internal focus into the URL so the
          hash always reflects the actual current target. DAG-side
          navigations (node clicks, double-clicks, the whole-module
          toolbar) call this; without it those internal moves
          diverged from the URL and the next source-update read a
          stale target out of the hash. The router de-dupes
          identical hashes, so the call is a no-op when no state
          change is needed. */
      setTarget: function (name: any) {
        const cur = window.FlatPPLWebRouter.parseHash();
        if (!lastModel || cur.model !== lastModel) return;
        window.FlatPPLWebRouter.navigateTo({
          model: cur.model,
          target: name || null,
        });
      },
      /** Open a loaded module's file (spec §04 cross-module navigation).
          Fired by double-clicking a `load_module` node (whole module) or a
          member / member-alias node (focused on that member). `path` is the
          resolved module path (already the gallery-root-relative key the
          router uses); `member`, when present, is the binding inside the
          module to focus the DAG on. The router change also swaps the source
          editor to the module file (source-sync, spec §04). */
      // Pane breakout: graph, plots and math can move into their own
      // windows (pane-owner.ts). The viewer shows Pop out because these exist.
      detachPanel: embed ? undefined : (panel: any) => paneOwner?.detach(panel),
      redockPanel: embed ? undefined : (panel: any) => paneOwner?.redock(panel),
      onSelect: function (name: any) {
        if (embed && lastModel === embeddedModel) embeddedTarget = name;
        webHost.comparison?.panel?.select(name);
        paneOwner?.selected(name);
      },
      // Source sits beside the viewer panels in the Pop out menu while it is here.
      extraDetachTargets: function () {
        return localEditor && paneOwner && !remoteEditor ? [{ id: 'source', label: 'Source' }] : [];
      },
      openModule: function (path: any, member?: any) {
        if (!path) return;
        path = window.FlatPPLWebBundles?.displayPath(path) || path;
        window.FlatPPLWebRouter.navigateTo({ model: path, target: member || null });
      },
      /** Whether the gallery can write to source right now. True
       *  when the source editor is in edit mode; false in view
       *  mode. The unified CodeMirror surface is always present,
       *  but persist is only legal when the user has explicitly
       *  flipped the toggle to edit. */
      canPersist: function () { return editEnabled; },
      /** Prompt the user for a new binding name; loop until valid
          or cancelled. Returns Promise<string|null>. Validation
          uses the engine's isValidBindingName (shared with the
          extension host) so the rules don't drift. */
      promptForName: async function (args: any) {
        const FE = window.FlatPPLEngine;
        const existing = new Set(args.existingNames || []);
        let current = args.suggested || 'preset';
        for (;;) {
          const raw = await promptName('Save current values as a new preset. Name:', current);
          if (raw == null) return Promise.resolve(null);
          const name = raw.trim();
          if (!name) { current = raw; continue; }
          if (FE && typeof FE.isValidBindingName === 'function'
              && !FE.isValidBindingName(name)) {
            window.alert('Invalid binding name: ' + name);
            current = raw;
            continue;
          }
          if (existing.has(name)) {
            window.alert('"' + name + '" is already a binding in this module.');
            current = raw;
            continue;
          }
          return Promise.resolve(name);
        }
      },
      /** Apply an edit to the source. range = { start, end } in
          (line, col) → replace; range = null → append at end-of-
          source. The editor's docChanged fires onChange, which
          re-renders the viewer via the debounced refresh; the
          rebuildDerivations reconciliation drops any matching
          override on the next pass. */
      editSource: function (args: any) {
        if (!sourceEditor || !editEnabled) return Promise.resolve(false);
        const src = sourceEditor.getSource();
        if (args.range) {
          const lineStarts = [0];
          for (let i = 0; i < src.length; i++) {
            if (src.charCodeAt(i) === 10) lineStarts.push(i + 1);
          }
          function offsetOf(loc: any) {
            const ls = lineStarts[loc.line];
            return (typeof ls === 'number' ? ls : 0) + (loc.col || 0);
          }
          const from = offsetOf(args.range.start);
          const to   = offsetOf(args.range.end);
          sourceEditor.replaceRange(from, to, args.newText);
        } else {
          const sep = src.length === 0 || src.charAt(src.length - 1) === '\n' ? '' : '\n';
          sourceEditor.replaceRange(src.length, src.length,
            sep + args.newText + '\n');
        }
        return Promise.resolve(true);
      },
    };

    // Right-pane surface dispatch (surfaces.ts): the FlatPPL viewer is
    // ONE registered surface, not the default. The controller derives the
    // active file type from the router (the source of truth for "what's
    // shown"), disposes-and-remounts on a cross-type switch (e.g.
    // .flatppl ↔ .md), and keeps a same-type switch a cheap update().
    // Every `viewer.update(source, target, opts)` call site stays
    // unchanged — the controller preserves that signature.
    viewer = window.FlatPPLWebSurfaces.createPaneController(
      surfaceRoot,
      { host: webHost, config: window.__FLATPPL_CONFIG__ || {} },
      function () {
        const cur = window.FlatPPLWebRouter.parseHash();
        return (cur && cur.model) || null;
      }
    );
    // The source editor in another window (pane breakout). The playground
    // keeps calling sourceEditor; while the pane is away that is a stand-in
    // forwarding to the source window, whose edits come back through the
    // same callbacks the local editor uses.
    const sourceWindow = {
      detach(send: (type: string, body: any) => void) {
        if (remoteEditor) return remoteEditor.state();
        const path = window.FlatPPLWebRouter.parseHash().model || null;
        const S = window.FlatPPLWebSurfaces;
        const initial = {
          text: localEditor.getSource(),
          readOnly: !editEnabled || !lastModel || !!currentBundle?.binary,
          language: S ? S.typeForPath(path) : 'flatppl',
        };
        const view = localEditor.getViewState ? localEditor.getViewState() : null;
        remoteEditor = window.FlatPPLWebRemoteEditor.create({
          send, initial, path: () => window.FlatPPLWebRouter.parseHash().model || null,
        });
        sourceEditor = remoteEditor;
        notebook?.changeFile();
        localEditor.setReadOnly(true);
        layout?.setSourceDetached(true);
        return { ...remoteEditor.state(), view };
      },
      state() { return remoteEditor ? remoteEditor.state() : null; },
      /** at: the window's revision of `text` ({ epoch, rev }). */
      receiveEdit(text: string, path: string | null, at: any) {
        // An edit typed for a file the playground no longer shows is dropped.
        if (path && path !== window.FlatPPLWebRouter.parseHash().model) return;
        if (remoteEditor && remoteEditor.receiveEdit(text, at)) editorCallbacks.onChange(text);
      },
      save() { handleSave(); },
      setEdit(on: boolean) { setEditMode(on); },
      resolve(text: string) { return editorCallbacks.lintBundle(text); },
      redock(state: any) {
        if (!remoteEditor) return;
        // The window's last text, if it sent one; else what the stand-in holds.
        if (state && typeof state.text === 'string') sourceWindow.receiveEdit(state.text, state.path ?? null, state);
        const text = remoteEditor.getSource();
        remoteEditor.destroy();
        remoteEditor = null;
        sourceEditor = localEditor;
        localEditor.setSource(text);
        notebook?.changeFile();
        if (state && state.view && localEditor.setViewState) localEditor.setViewState(state.view);
        setEditMode(editEnabled);
        layout?.setSourceDetached(false);
      },
    };
    const paneStatus = document.getElementById('pane-status');
    paneOwner = !embed && window.FlatPPLPaneOwner ? window.FlatPPLPaneOwner.install({
      controller: viewer,
      activePath: () => window.FlatPPLWebRouter.parseHash().model || null,
      navigate: (model: string, target: string | null) => window.FlatPPLWebRouter.navigateTo({ model, target }),
      host: webHost,
      announce: (msg: string, visible?: boolean) => {
        if (visible) showToast(msg);
        else if (paneStatus) paneStatus.textContent = msg;
      },
      source: localEditor && window.FlatPPLWebRemoteEditor ? sourceWindow : undefined,
    }) : null;

    // The source editor handles its own click navigation:
    //   - Plain click: caret placement → cursor-driven onNavigate
    //     fires onNavigate(name) if the new caret lands on a
    //     defined-binding identifier.
    //   - Ctrl/Cmd-click: jump-to-definition (also via onNavigate).
    // No delegated `<pre>` click handler needed.

    // A frame starts with either a self-contained share or one published
    // entry. Only that entry may discover inputs in the gallery.
    const initial = window.FlatPPLWebRouter.parseHash();
    if (embed) {
      try {
        if (embed.error || initial.error) throw Error(embed.error || initial.error);
        if (embed.view === 'notebook' && !notebook) throw Error('This build does not include Notebook.');
        if (!initial.share) {
          const path = initial.archive || initial.model;
          if (!path || !/\.(?:flatppl|zip)$/i.test(path)) throw Error('Choose a published model or a share link.');
          const catalog = await window.FlatPPLWebManifest.load();
          if (!catalog.entries.some((entry: TreeEntry) => entry.path === path)) {
            throw Error('This model is not in the published examples.');
          }
          window.FlatPPLWebResolver.embedFiles.add(path);
          if (/\.flatppl$/i.test(path)) publishedModel = path;
        }
        if (initial.share || initial.archive || !publishedModel) layout.setPreview(true);
      } catch (error) {
        showError('Embed', error);
        revealPlayground();
        return;
      }
    } else await loadWorkspace();

    window.FlatPPLWebRouter.onChange(async (state: any) => {
      const route = location.hash;
      try {
        await applyState(state);
        // Non-model surfaces, blank documents and startup errors.
        if (document.getElementById('playground-loading')) {
          if (!document.getElementById('welcome-actions')?.hidden) await welcomeLogo;
          if (route === location.hash) revealPlayground();
        }
      } catch (error) {
        startupFailed(error);
      }
    });

    // First render: a bare visit starts with an empty buffer.
    const ephBoot = !embed && window.FlatPPLWebEphemeral;
    if (!initial.model && !initial.share && !initial.archive && ephBoot) {
      const scratch = ephBoot.nextUntitled('.flatppl');
      ephBoot.add(scratch, '');
      window.FlatPPLWebRouter.navigateTo({ model: scratch });
      layout?.showPane('viewer');
    } else if (!initial.share && !initial.archive && initial.model?.startsWith('new/') && ephBoot
        && !ephBoot.has(initial.model) && !window.FlatPPLWebBundles?.has(initial.model)) {
      ephBoot.add(initial.model, '');
    }

    viewer.mountCurrent();
    window.FlatPPLWebRouter.emitInitial();
    window.FlatPPLWeb = { viewer: viewer, manifest: manifest };
    comparePanel = () => webHost.comparison?.panel;
    const analysis = document.getElementById('analysis-btn');
    if (analysis && webHost.comparison) {
      analysis.hidden = false;
      analysis.addEventListener('click', () => analysisMenu(analysis));
    }
    if (desktop) await startDesktop(comparePanel);
  }

  async function loadWorkspace() {
    // IndexedDB and the example catalog are independent. Wait for both
    // before resolving routes into a saved folder.
    const savedBundles = window.FlatPPLWebBundles?.init();
    // Manifest is non-fatal: a missing/broken models.json leaves the
    // tree empty and the gallery still works for hash-driven navigation.
    try {
      manifest = await window.FlatPPLWebManifest.load();
      buildCorpusTree();
    } catch (err: any) {
      console.warn('[@flatppl/web] manifest load failed (non-fatal):', err.message);
      manifest = null;
      buildCorpusTree();
    }

    await savedBundles;
  }

  function revealPlayground() {
    const loading = document.getElementById('playground-loading');
    if (!loading) return;
    const app = document.getElementById('app')!;
    app.inert = false;
    app.removeAttribute('aria-busy');
    loading.remove();
    window.dispatchEvent(new Event('flatppl-ready'));
  }

  function startupFailed(error: unknown) {
    console.error('[@flatppl/web]', error);
    const loading = document.getElementById('playground-loading');
    if (loading) loading.textContent = 'The Playground could not start. Reload the page to try again.';
  }

  const start = () => boot().catch(startupFailed);
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', start);
  } else {
    start();
  }
})();
