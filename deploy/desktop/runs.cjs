// Run folders travel with the analysis. Only the recent-folder index lives
// in the app profile. A missing or moved folder never removes any results.
const fs = require('node:fs/promises');
const path = require('node:path');
const {writeDraws, readDraws} = require('./arrow.cjs');
const {Project, writeAnalysis, digest, relativeName} = require('./project.cjs');

const suffix = '.flatpplrun';
function runMember(name) {
  relativeName(name);
  if (name !== 'state.json' && !/^M[1-9]\d*\/(model\/.+|draws\.(?:arrow|csv)|values-\d+\.bin)$/.test(name)) {
    throw new Error('Unrecognised run file: ' + name);
  }
  return name;
}

async function writeRun(directory, summary, members) {
  const sha256 = {};
  const files = {};
  for (const [name, data] of Object.entries(members)) {
    runMember(name);
    files[name] = /^M\d+\/draws\.arrow$/.test(name) ? writeDraws(data) : data;
    sha256[name] = digest(files[name]);
  }
  const manifest = {format:'flatppl-run', version:2, summary, sha256};
  files['run.json'] = JSON.stringify(manifest, null, 2) + '\n';
  await writeAnalysis(directory, files);
}

async function readRun(directory) {
  const root = new Project(await fs.realpath(directory));
  const read = async name => fs.readFile(await root.resolve(root.id + '/' + name));
  const manifest = JSON.parse(await read('run.json'));
  if (manifest.format !== 'flatppl-run' || ![1,2].includes(manifest.version) || !manifest.sha256?.['state.json']) {
    throw new Error('Choose a FlatPPL run folder with a supported run.json.');
  }
  const models = manifest.summary?.models;
  if (!Array.isArray(models) || !models.length || !models.every(m =>
      typeof m?.target === 'string' && (m.commit == null || typeof m.commit === 'string'))) {
    throw new Error('Invalid run summary.');
  }
  const members = {};
  for (const [name, hash] of Object.entries(manifest.sha256)) {
    const bytes = await read(runMember(name));
    if (digest(bytes) !== hash) throw new Error(name + ' changed since this run was saved. The saved draws cannot be restored.');
    members[name] = /^M\d+\/draws\.arrow$/.test(name) ? readDraws(bytes) : new Uint8Array(bytes);
  }
  return {summary:manifest.summary, members};
}

class RunLibrary {
  constructor(profile) {
    this.file = path.join(profile, 'run-library.json');
    this.folders = new Map();
  }
  async load() {
    try {
      for (const item of JSON.parse(await fs.readFile(this.file, 'utf8'))) {
        this.folders.set(digest(item.directory), item);
      }
    } catch (e) { if (e.code !== 'ENOENT') throw e; }
  }
  list() {
    return [...this.folders].reverse().map(([id, {directory, summary}]) =>
      ({id, name:path.basename(directory, suffix), summary}));
  }
  directory(id) {
    const item = this.folders.get(id);
    if (!item) throw new Error('Open the run folder first.');
    return item.directory;
  }
  async remember(directory, summary) {
    const id = digest(directory);
    this.folders.delete(id);
    this.folders.set(id, {directory, summary});
    await this.persist();
  }
  async forget(id) {
    this.folders.delete(id);
    await this.persist();
  }
  async persist() {
    await fs.writeFile(this.file, JSON.stringify([...this.folders.values()]), {mode:0o600});
  }
}

module.exports = {RunLibrary, readRun, writeRun, suffix};
