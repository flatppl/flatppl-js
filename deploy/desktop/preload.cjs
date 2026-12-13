// Sandboxed bridge. No Node objects, generic IPC, or host paths reach a model.
const {contextBridge, ipcRenderer, webUtils} = require('electron');
function promptName(label, initial) {
  return new Promise(resolve => {
    const dialog = document.createElement('dialog');
    dialog.className = 'share-dialog';
    dialog.innerHTML = '<form method="dialog"><label><span></span><input class="fp-input" style="width:100%;margin:1em 0" required></label><div class="share-actions"><button class="fp-btn fp-btn--primary" value="ok">OK</button><button class="fp-btn" value="cancel" formnovalidate>Cancel</button></div></form>';
    dialog.querySelector('span').textContent = label;
    const input = dialog.querySelector('input');
    input.value = initial || '';
    dialog.addEventListener('close', () => {
      resolve(dialog.returnValue === 'ok' ? input.value : null);
      dialog.remove();
    }, {once:true});
    document.body.append(dialog);
    dialog.showModal();
    input.select();
  });
}

if (process.isMainFrame && location.host === 'app' && location.protocol === 'flatppl:') {
  // A DOM File can only supply a native path when the user has selected
  // or dropped it. Keep ZIP imports with the Playground's archive reader.
  document.addEventListener('drop', event => {
    if (!event.isTrusted || !event.target.closest?.('#file-tree')) return;
    const files = Array.from(event.dataTransfer.files);
    if (!files.length || files.some(file => /\.zip$/i.test(file.name))) return;
    const paths = files.map(file => webUtils.getPathForFile(file));
    if (paths.some(path => !path)) return;
    event.preventDefault();
    event.stopPropagation();
    document.getElementById('file-tree').classList.remove('file-tree--drop-target');
    void ipcRenderer.invoke('drop', paths);
  }, true);

  const jobs = new Map();
  let percent = -1;
  function startRun() {
    const id = Symbol();
    const update = fraction => {
      if (fraction === null) jobs.delete(id);
      else jobs.set(id, fraction);
      const total = [...jobs.values()].reduce((a, b) => a + b, 0);
      const value = jobs.size ? Math.round(total * 100 / jobs.size) : -1;
      if (value === percent) return;
      percent = value;
      void ipcRenderer.invoke('progress', percent);
    };
    update(0);
    return update;
  }
  contextBridge.exposeInMainWorld('FlatPPLDesktop', {
    startRun,
    promptName,
    revealLabel: process.platform === 'darwin' ? 'Reveal in Finder' : 'Show in File Manager',
    ready: callback => {
      ipcRenderer.on('desktop', (_event, command, value) => callback(command, value));
      return ipcRenderer.invoke('ready');
    },
    saveRun: (key, summary, files) => ipcRenderer.invoke('save-run', key, summary, files),
    exportRun: (format, bytes, dpi) => ipcRenderer.invoke('export-run', format, bytes, dpi),
    listRuns: () => ipcRenderer.invoke('list-runs'),
    forgetRun: id => ipcRenderer.invoke('forget-run', id),
    showRun: id => ipcRenderer.invoke('show-run', id),
    openRun: id => ipcRenderer.invoke('open-run', id),
    history: (key, offset) => ipcRenderer.invoke('history', key, offset),
    revision: (key, ref) => ipcRenderer.invoke('revision', key, ref),
    gitFile: (key, sha, file) => ipcRenderer.invoke('git-file', key, sha, file),
    closeProject: key => ipcRenderer.invoke('close-project', key),
    pick: folder => ipcRenderer.invoke('pick', folder),
    read: key => ipcRenderer.invoke('read', key),
    save: (key, text, version) => ipcRenderer.invoke('save', key, text, version),
    saveAs: (name, data, members) => ipcRenderer.invoke('save-as', name, data, members),
    copyPath: key => ipcRenderer.invoke('copy-path', key),
    reveal: key => ipcRenderer.invoke('reveal', key),
  });
}
