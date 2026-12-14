// FlatPPL desktop host. Serve only the packaged Playground and keep the
// native file picker, disk paths and filesystem access in the main process.
const {app, BrowserWindow, Menu, clipboard, dialog, ipcMain, net, powerSaveBlocker, protocol, shell} = require('electron');
const path = require('node:path');
const fs = require('node:fs/promises');
const {pathToFileURL} = require('node:url');
const {Project, writeAnalysis, visible} = require('./project.cjs');

const git = require('./history.cjs');
const {RunLibrary, readRun, writeRun, suffix} = require('./runs.cjs');
const library = new RunLibrary(app.getPath('userData'));

const mac = process.platform === 'darwin';
const base = 'flatppl://app/';
const web = app.isPackaged ? path.join(__dirname, 'web') : path.resolve(__dirname, '../../packages/web/dist');
const projects = new Map();
const pending = [];
let main, ready = false, started = false;
const send = (command, data) => {
  if (ready && main && !main.isDestroyed()) main.webContents.send('desktop', command, data);
};
function showError(error) {
  dialog.showErrorBox('FlatPPL', error.message || String(error));
}
const project = key => {
  const root = projects.get(key.split('/').slice(0, 2).join('/'));
  if (!root) throw new Error('Open the project first.');
  return root;
};

protocol.registerSchemesAsPrivileged([{
  scheme:'flatppl', privileges:{standard:true, secure:true, supportFetchAPI:true, corsEnabled:true},
}]);

async function asset(request) {
  const url = new URL(request.url);
  if (!url.href.startsWith(base)) return new Response(null, {status:403});
  let name;
  try { name = decodeURIComponent(url.pathname.slice(1)) || 'index.html'; }
  catch { return new Response(null, {status:400}); }
  if (name.split('/').includes('..') || name.includes('\\') || name.includes('\0')) {
    return new Response(null, {status:403});
  }
  try {
    const response = await net.fetch(pathToFileURL(path.join(web, name)).href);
    if (!name.endsWith('.html')) return response;
    const headers = new Headers(response.headers);
    headers.set('Content-Security-Policy', [
      "default-src 'self'", "script-src 'self' 'wasm-unsafe-eval'", "worker-src 'self' blob:",
      "style-src 'self' 'unsafe-inline'", "font-src 'self' data:", "img-src 'self' data: blob: https: http:",
      "connect-src 'self' https: http: blob:", "frame-src 'self' blob: data:", "object-src 'none'", "base-uri 'none'",
    ].join('; '));
    return new Response(response.body, {status:response.status, headers});
  } catch { return new Response(null, {status:404}); }
}

async function openPath(file, select) {
  const full = await fs.realpath(file);
  const stat = await fs.stat(full);
  const isDir = stat.isDirectory();
  if (stat.isFile() && /\.zip$/i.test(full)) {
    if (stat.size > 64 * 1024 * 1024) throw Error('ZIP exceeds the 64 MiB archive limit.');
    return {archive:{name:path.basename(full), bytes:await fs.readFile(full)}};
  }
  if (isDir && full.endsWith(suffix)) return {run:await openRun(full)};
  if (!isDir && path.basename(full) === 'run.json' && path.dirname(full).endsWith(suffix)) {
    return {run:await openRun(path.dirname(full))};
  }
  if (!isDir && !visible.test(full)) throw new Error('Choose a FlatPPL model, document or data file.');
  const dir = isDir ? full : path.dirname(full);
  let root = [...projects.values()].find(p => p.directory === dir || (p.full && full.startsWith(p.directory + '/') && !isDir));
  if (!root) {
    root = new Project(dir, (listing, changed, error) => send('changed', {listing, changed, error}));
    projects.set(root.id, root);
  }
  if (isDir && !root.full) { root.close(); root.full = true; }
  const rel = path.relative(root.directory, full);
  if (rel) root.opened.add(rel);
  const listing = await root.list();
  const active = rel ? root.id + '/' + rel : select ? root.id + '/' + select
    : listing.paths.find(p => p.endsWith('/main.flatppl')) || listing.paths.find(p => /\.flatppl$/i.test(p)) || listing.paths[0];
  if (mac) app.addRecentDocument(full);
  try { root.observe(); }
  catch (error) { send('notice', 'File watching unavailable. ' + error.message); }
  return {listing, active};
}
async function pick(folder) {
  const result = await dialog.showOpenDialog(main, {
    properties: [folder ? 'openDirectory' : 'openFile'],
    ...(!folder && {filters:[{name:'FlatPPL and data', extensions:['flatppl','zip','json','csv','tsv','wsv','md','markdown','tex','html','htm','typ','txt','npy','bin','dat']}]}),
  });
  if (!result.canceled) return openPath(result.filePaths[0]);
}
function deliver(file) {
  if (!ready) { pending.push(file); return; }
  openPath(file).then(data => send('opened', data)).catch(showError);
  if (!main.webContents.isOffscreen()) main.show();
}
function handle(command, action) {
  ipcMain.handle(command, (event,...args) => {
    if (!main || event.sender !== main.webContents || event.senderFrame !== main.webContents.mainFrame
        || !event.senderFrame.url.startsWith(base)) throw new Error('Open the main FlatPPL window first.');
    return action(...args);
  });
}
handle('ready', async () => {
  ready = true;
  const listings = await Promise.all([...projects.values()].map(p => p.list()));
  for (const file of pending.splice(0)) deliver(file);
  return listings;
});
let blocker;
function progress(percent) {
  if (percent < 0 && blocker != null) {
    powerSaveBlocker.stop(blocker);
    blocker = undefined;
  } else if (percent >= 0 && blocker == null) {
    blocker = powerSaveBlocker.start('prevent-app-suspension');
  }
  if (main && !main.isDestroyed()) main.setProgressBar(percent < 0 ? -1 : percent / 100);
}
handle('progress', progress);
handle('drop', async paths => {
  for (const file of paths) {
    try { send('opened', await openPath(file)); }
    catch (error) { send('notice', error.message); }
  }
});
async function openRun(directory) {
  const run = await readRun(directory);
  await library.remember(directory, run.summary);
  if (mac) app.addRecentDocument(directory);
  return {...run, name:path.basename(directory, suffix)};
}

handle('list-runs', () => library.list());
handle('forget-run', id => library.forget(id));
handle('show-run', id => shell.showItemInFolder(library.directory(id)));
handle('open-run', async id => {
  if (id) return openRun(library.directory(id));
  const result = await dialog.showOpenDialog(main, {title:'Open run folder', properties:['openDirectory']});
  if (!result.canceled) return openRun(result.filePaths[0]);
});
handle('save-run', async (key, summary, members) => {
  const folder = key && projects.get(key.split('/').slice(0, 2).join('/'))?.directory;
  const stamp = new Date().toISOString().slice(0, 19).replaceAll(':','-');
  const label = summary.kind === 'comparison' ? 'Comparison' : path.parse(summary.models[0].file).name;
  const out = await dialog.showSaveDialog(main, {title:'Save run in a new folder',
    defaultPath:path.join(folder || app.getPath('documents'), label + ' ' + stamp + suffix),
    properties:['createDirectory']});
  if (out.canceled) return;
  const directory = out.filePath.endsWith(suffix) ? out.filePath : out.filePath + suffix;
  const info = {...summary, appVersion:app.getVersion(), createdAt:new Date().toISOString()};
  await writeRun(directory, info, members);
  await library.remember(directory, info);
  if (mac) app.addRecentDocument(directory);
  return path.basename(directory);
});
// Chromium's canvas omits the physical pixel size. Insert the PNG pHYs
// chunk after IHDR so page layout tools retain the chosen print dimensions.
function printPng(bytes, dpi) {
  if (![300,600].includes(dpi)) throw new Error('Unsupported resolution.');
  const chunk = Buffer.alloc(21);
  chunk.writeUInt32BE(9);
  chunk.write('pHYs', 4);
  const perMeter = Math.round(dpi / 0.0254);
  chunk.writeUInt32BE(perMeter, 8);
  chunk.writeUInt32BE(perMeter, 12);
  chunk[16] = 1;
  chunk.writeUInt32BE(require('node:zlib').crc32(chunk.subarray(4,17)), 17);
  return Buffer.concat([bytes.subarray(0,33), chunk, bytes.subarray(33)]);
}

handle('export-run', async (format, data, dpi) => {
  if (!['svg','pdf','png','csv'].includes(format)) throw new Error('Unsupported export format.');
  const name = format === 'csv' ? 'analysis' : 'figure';
  const options = {title:'Export ' + name, defaultPath:name + '.' + format,
    filters:[{name:format.toUpperCase(), extensions:[format]}], properties:['createDirectory', 'showOverwriteConfirmation']};
  const out = await dialog.showSaveDialog(main, options);
  if (out.canceled) return;
  const dest = out.filePath.toLowerCase().endsWith('.' + format) ? out.filePath : out.filePath + '.' + format;
  // The renderer supplies a print stylesheet with only the figure and
  // its physical page size. Preserve paths and selectable text in PDF.
  const bytes = format === 'pdf'
    ? await main.webContents.printToPDF({preferCSSPageSize:true, printBackground:true, pageRanges:'1'})
    : format === 'png' ? printPng(data, dpi) : data;
  await fs.writeFile(dest, bytes, {flag:dest === out.filePath ? 'w' : 'wx'});
  return path.basename(dest);
});
handle('history', (key, offset) => git.history(project(key).directory, offset));
handle('revision', (key, ref) => git.revision(project(key).directory, ref));
handle('git-file', (key, sha, file) => {
  const root = project(key);
  if (!file.startsWith(root.id + '/')) throw new Error('This input is outside the Git project.');
  return git.readRevision(root.directory, sha, file.slice(root.id.length + 1));
});
handle('pick', pick);
handle('close-project', key => {
  const root = project(key);
  root.close();
  projects.delete(root.id);
});
handle('read', key => project(key).read(key));
handle('save', (key, text, version) => project(key).save(key, text, version));
async function filePath(key) {
  key = key.replace(/\/$/, '');
  const root = project(key);
  return key === root.id ? root.directory : root.resolve(key, true);
}
handle('reveal', async key => shell.showItemInFolder(await filePath(key)));
handle('copy-path', async key => clipboard.writeText(await filePath(key)));
handle('save-as', async (name, data, members) => {
  const folder = members && Object.keys(members).length > 1;
  name = path.basename(name);
  const dialogTitle = folder ? 'Save model and inputs in a new folder' : 'Save As';
  const out = await dialog.showSaveDialog(main, {
    title: dialogTitle, defaultPath: folder ? path.parse(name).name : name,
    properties: ['createDirectory', 'showOverwriteConfirmation'],
  });
  if (out.canceled) return;
  if (folder) {
    await writeAnalysis(out.filePath, members);
    return openPath(out.filePath, name);
  }
  const dest = path.extname(out.filePath) ? out.filePath : out.filePath + path.extname(name);
  await fs.writeFile(dest, data, {flag:dest === out.filePath ? 'w' : 'wx'});
  return openPath(dest);
});

function menu() {
  const item = (label, accelerator, command) => ({label, accelerator, click:()=>send(command)});
  return Menu.buildFromTemplate([
    ...(mac ? [{role:'appMenu'}] : []),
    {label:'File', submenu:[
      item('New Model', 'CommandOrControl+N', 'new'),
      item('Open File…', 'CommandOrControl+O', 'file'),
      item('Open Folder…', 'CommandOrControl+Shift+O', 'folder'),
      ...(mac ? [{role:'recentDocuments', submenu:[{role:'clearRecentDocuments'}]}] : []),
      {type:'separator'},
      item('Save', 'CommandOrControl+S', 'save'),
      item('Save As…', 'CommandOrControl+Shift+S', 'save-as'),
      {type:'separator'},
      item('Save Run Folder…', 'CommandOrControl+Alt+S', 'save-run'),
      item('Open Run Folder…', 'CommandOrControl+Alt+O', 'open-run'),
      item('Run Library…', 'CommandOrControl+Shift+L', 'runs'),
      item('Compare Git Revisions…', 'CommandOrControl+Shift+G', 'history'),
      {type:'separator'},
      item(mac ? 'Reveal in Finder' : 'Show in File Manager', 'CommandOrControl+Shift+R', 'reveal'),
      {type:'separator'}, {role:'close'}, ...(!mac ? [{role:'quit'}] : []),
    ]},
    {role:'editMenu'},
    {label:'View', submenu:[{role:'resetZoom'}, {role:'zoomIn'}, {role:'zoomOut'}, {role:'togglefullscreen'}]},
    {role:'windowMenu'},
    {role:'help', submenu:[
      {label:'Language specification',click:()=>shell.openExternal('https://spec.flatppl.org/')},
      {label:'Learn FlatPPL',click:()=>shell.openExternal('https://learn.flatppl.org/')},
    ]},
  ]);
}

function configure(contents) {
  const external = url => { if (/^https?:\/\//.test(url)) void shell.openExternal(url); };
  const localPage = url => url.startsWith(base + 'pane.html?') || url === base + 'legal-notice.html';
  contents.on('will-navigate', (event, url) => {
    // Electron also emits this for the first load of a detached window.
    if (contents !== main?.webContents && localPage(url)) return;
    event.preventDefault();
    external(url);
  });
  contents.setWindowOpenHandler(({url}) => {
    if (localPage(url)) {
      const offscreen = contents.isOffscreen();
      return {action:'allow', overrideBrowserWindowOptions:{show:!offscreen,
        webPreferences:{offscreen, sandbox:true, contextIsolation:true, nodeIntegration:false}}};
    }
    external(url);
    return {action:'deny'};
  });
}
function createWindow() {
  const offscreen = require('electron').screen.getPrimaryDisplay().size.width === 0;
  main = new BrowserWindow({
    show: !offscreen,
    ...(!mac && {icon:path.join(web, 'theme/assets/android-chrome-512x512.png')}),
    width:1440, height:910, minWidth:860, minHeight:560, title:'FlatPPL', backgroundColor:'#202836',
    webPreferences:{offscreen, backgroundThrottling:false, preload:path.join(__dirname, 'preload.cjs'), sandbox:true, contextIsolation:true, nodeIntegration:false},
  });
  const session = main.webContents.session;
  session.setPermissionCheckHandler((_wc, permission) => permission === 'clipboard-sanitized-write');
  session.setPermissionRequestHandler((_wc, permission, callback) => callback(permission === 'clipboard-sanitized-write'));
  main.webContents.on('will-prevent-unload', event => {
    const answer = dialog.showMessageBoxSync(main, {type:'question', message:'Discard unsaved changes?',
      buttons:['Keep editing','Discard and close'], cancelId:0, defaultId:0});
    if (answer === 1) event.preventDefault();
  });
  main.webContents.on('render-process-gone', () => progress(-1));
  main.on('closed', () => {
    progress(-1);
    ready = false;
    for (const root of projects.values()) root.close();
    projects.clear();
    main = null;
  });
  main.loadURL(base).catch(showError);
}
app.on('web-contents-created', (_event, contents) => configure(contents));
app.on('open-file', (event, file) => {
  event.preventDefault();
  if (started && !main) createWindow();
  deliver(file);
});
app.on('activate', () => { if (!main && started) createWindow(); });
app.on('window-all-closed', () => { if (!mac) app.quit(); });
const inputs = argv => argv.slice(1).filter(a => !a.startsWith('-') && !a.startsWith('flatppl://')
  && (app.isPackaged || path.resolve(a) !== app.getAppPath()));
if (!app.requestSingleInstanceLock()) app.quit();
else {
  app.on('second-instance', (_e, argv, cwd) => {
    if (!main && started) createWindow();
    main?.show();
    for (const file of inputs(argv)) deliver(path.resolve(cwd,file));
  });
  for (const arg of inputs(process.argv)) pending.push(path.resolve(arg));
  app.whenReady().then(async () => {
    await library.load().catch(error => console.warn('Run library:', error.message));
    protocol.handle('flatppl', asset);
    Menu.setApplicationMenu(menu());
    started = true;
    createWindow();
  }).catch(showError);
}
