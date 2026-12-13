// Files are addressed by project-relative keys. The main process alone knows
// the directory granted by Finder, the command line, or the native picker.
const fs = require('node:fs/promises');
const {watch} = require('node:fs');
const path = require('node:path');
const {createHash, randomUUID} = require('node:crypto');

const visible = /\.(flatppl|md|markdown|json|csv|tsv|wsv|txt|npy|bin|dat|tex|typ|html?)$/i;
const digest = data => createHash('sha256').update(data).digest('hex');
const ignored = new Set(['node_modules', 'target', '__pycache__']);

function relativeName(name) {
  if (typeof name !== 'string' || name.includes('\0') || name.includes('\\')
      || name.split('/').some(part => !part || part === '..' || part === '.')) {
    throw new Error('Choose a file inside the project folder.');
  }
  return name;
}

class Project {
  constructor(directory, onChange) {
    this.directory = directory;
    this.label = path.basename(directory) || directory;
    this.id = 'disk/' + digest(directory).slice(0, 16);
    this.onChange = onChange;
    this.allowed = new Set();
    this.pending = new Set();
    this.full = false;
    this.opened = new Set();
  }
  async list() {
    const paths = [];
    const visit = async dir => {
      const entries = await fs.readdir(path.join(this.directory, dir), {withFileTypes: true});
      for (const entry of entries) {
        if (entry.name.startsWith('.') || ignored.has(entry.name)) continue;
        const name = dir + entry.name;
        if (entry.isDirectory() && !name.endsWith('.flatpplrun')) await visit(name + '/');
        else if (entry.isFile() && visible.test(name)) paths.push(this.id + '/' + name);
      }
    };
    if (this.full) await visit('');
    else for (const name of this.opened) paths.push(this.id + '/' + name);
    return {id:this.id, label:this.label, paths:paths.sort()};
  }
  async resolve(key, allowDirectory = false) {
    if (!key.startsWith(this.id + '/')) throw new Error('Unknown project.');
    const name = relativeName(key.slice(this.id.length + 1));
    const file = path.join(this.directory, name);
    const real = await fs.realpath(file);
    const rel = path.relative(this.directory, real);
    const info = await fs.stat(real);
    if (!rel || rel.startsWith('../') || rel === '..' || (!info.isFile() && !(allowDirectory && info.isDirectory()))) {
      throw new Error('The file is outside the project.');
    }
    return real;
  }
  async read(key) {
    const file = await this.resolve(key);
    const data = await fs.readFile(file);
    this.allowed.add(key);
    return {data:new Uint8Array(data), version:digest(data)};
  }
  async save(key, text, version) {
    if (!this.allowed.has(key)) throw new Error('Open the file before saving.');
    const file = await this.resolve(key);
    const temporary = path.join(path.dirname(file), '.flatppl-' + randomUUID());
    await fs.access(file, fs.constants.W_OK);
    const mode = (await fs.stat(file)).mode & 0o777;
    try {
      await fs.writeFile(temporary, text, {flag:'wx', mode});
      if (digest(await fs.readFile(file)) !== version) {
        throw new Error('This file changed on disk. Save As to keep your edits, or reload the file.');
      }
      await fs.rename(temporary, file);
      return digest(text);
    } finally { await fs.rm(temporary, {force:true}); }
  }
  observe() {
    if (this.watcher) return;
    this.watcher = watch(this.directory, {recursive:this.full, persistent:false}, (kind, name) => {
      if (name?.split('/').some(part => part.startsWith('.') || ignored.has(part))) return;
      if (name) this.pending.add(this.id + '/' + name);
      clearTimeout(this.timer);
      this.timer = setTimeout(async () => {
        const changed = [...this.pending];
        this.pending.clear();
        try { this.onChange(await this.list(), changed); }
        catch (error) { this.onChange(null, [], error.message); }
      }, 300);
    });
    this.watcher.on('error', error => this.onChange(null, [], error.message));
  }
  close() {
    clearTimeout(this.timer);
    this.watcher?.close();
    this.watcher = null;
  }
}

// A model with inputs gets a new directory. Never overwrite another analysis.
async function writeAnalysis(directory, files) {
  const members = Object.entries(files);
  for (const [name] of members) relativeName(name);
  await fs.mkdir(directory);
  for (const [name, bytes] of members) {
    const file = path.join(directory, name);
    await fs.mkdir(path.dirname(file), {recursive:true});
    await fs.writeFile(file, bytes, {flag:'wx'});
  }
}

module.exports = {Project, writeAnalysis, visible, relativeName, digest};
