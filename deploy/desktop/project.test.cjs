const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const {join} = require('node:path');
const {tmpdir} = require('node:os');
const {Project, writeAnalysis} = require('./project.cjs');

async function workspace(t) {
  const parent = await fs.mkdtemp(join(tmpdir(), 'flatppl-project-'));
  t.after(() => fs.rm(parent, {recursive:true, force:true}));
  return join(await fs.realpath(parent), 'Gallium study');
}

test('saving an example preserves its relative paths and raw input bytes', async t => {
  const dir = await workspace(t);
  const files = {'main.flatppl':'# source', 'inputs/μ.bin':Uint8Array.of(0, 255, 17)};
  await writeAnalysis(dir, files);
  await assert.rejects(writeAnalysis(dir, files), {code:'EEXIST'});
  const p = new Project(dir);
  p.full = true;
  const listing = await p.list();
  assert.equal(listing.label, 'Gallium study');
  assert.deepEqual(listing.paths, [p.id + '/inputs/μ.bin', p.id + '/main.flatppl']);
  assert.deepEqual((await p.read(listing.paths[0])).data, files['inputs/μ.bin']);
});

test('reject paths and symlinks that leave the selected project', async t => {
  const dir = await workspace(t);
  await assert.rejects(writeAnalysis(dir, {'../outside':'escape'}), /inside/);
  await writeAnalysis(dir, {'main.flatppl':'# source'});
  const outside = join(dir, '..', 'outside');
  await fs.writeFile(outside, 'private');
  await fs.symlink(outside, join(dir, 'link.json'));
  const p = new Project(dir);
  await assert.rejects(p.read(p.id + '/../outside'), /inside/);
  await assert.rejects(p.read(p.id + '/link.json'), /outside/);
  await assert.rejects(p.read('disk/other/main.flatppl'), /Unknown project/);
});

test('save checks the opened revision and keeps concurrent edits intact', async t => {
  const dir = await workspace(t);
  await writeAnalysis(dir, {'main.flatppl':'# original'});
  const p = new Project(dir);
  const key = p.id + '/main.flatppl';
  const file = join(dir, 'main.flatppl');
  await assert.rejects(p.save(key, 'bad', ''), /Open the file/);
  const {version} = await p.read(key);
  const saved = await p.save(key, '# saved', version);
  assert.equal((await p.read(key)).version, saved);
  await fs.writeFile(file, '# external');
  await assert.rejects(p.save(key, '# stale', saved), /changed on disk/);
  assert.equal(await fs.readFile(file, 'utf8'), '# external');
  assert.deepEqual(await fs.readdir(dir), ['main.flatppl']);
});

const {RunLibrary, readRun, writeRun} = require('./runs.cjs');
const {history, revision, readRevision} = require('./history.cjs');

test('portable runs retain exact bytes and stay separate from the library index', async t => {
  const parent = await workspace(t);
  await fs.mkdir(parent);
  const dir = join(parent, 'Fit.flatpplrun');
  const summary = {models:[{target:'Pi_post'}]};
  const members = {'state.json':Buffer.from('{}'), 'M1/model/a.flatppl':Buffer.from('# model'),
    'M1/values-1.bin':Uint8Array.of(0, 255, 0, 42)};
  await writeRun(dir, summary, members);
  await assert.rejects(writeRun(dir, summary, members), {code:'EEXIST'});
  const p = new Project(parent);
  p.full = true;
  assert.deepEqual((await p.list()).paths, []);
  const index = new RunLibrary(parent);
  await index.remember(dir, summary);
  const copy = new RunLibrary(parent);
  await copy.load();
  const [{id, name}] = copy.list();
  assert.equal(name, 'Fit');
  assert.equal(copy.directory(id), dir);
  await copy.forget(id);
  assert.deepEqual(copy.list(), []);
  const run = await readRun(dir);
  assert.deepEqual(run.summary, summary);
  assert.deepEqual(run.members['M1/values-1.bin'], members['M1/values-1.bin']);
  await fs.writeFile(join(dir, 'M1/model/a.flatppl'), '# changed');
  await assert.rejects(readRun(dir), /changed since/);
  await assert.rejects(writeRun(dir, summary, {'M1/model/../../other':'x'}), /inside/);
});

test('run folders store Arrow IPC streams with unrounded log weights', async t => {
  const parent = await workspace(t);
  const dir = join(parent, 'Weighted.flatpplrun');
  const summary = {models:[{target:'Pi_post'}]};
  const table = 'M1/draws.arrow';
  const columns = {'β[1]':Float64Array.of(-0, Math.PI, 1e-300),
    __log_weight:Float64Array.of(-Infinity, -1234, 0), __draw:Int32Array.of(1,2,3)};
  await fs.mkdir(parent);
  await writeRun(dir, summary, {'state.json':Buffer.from('{}'), [table]:columns});
  const bytes = await fs.readFile(join(dir, table));
  const reader = require('apache-arrow').RecordBatchReader.from(bytes);
  assert.equal(reader.isFile(), false);
  assert.deepEqual(reader.open().schema.fields.map(field => field.name), Object.keys(columns));
  assert.deepEqual({...((await readRun(dir)).members[table])}, columns);
  await assert.rejects(fs.stat(join(dir,'M1/draws.csv')), {code:'ENOENT'});
  await fs.writeFile(join(dir,table), 'corrupt');
  await assert.rejects(readRun(dir), /changed since/);
  await assert.rejects(writeRun(dir, summary, {[table]:{...columns, bad:Int32Array.of(1)}}), /number of rows/);
});

test('Git history reads input-only commits beneath a project without changing edits', async t => {
  const cwd = await workspace(t);
  const dir = join(cwd, 'model');
  await fs.mkdir(dir, {recursive:true});
  const env = {...process.env, GIT_AUTHOR_NAME:'Test', GIT_AUTHOR_EMAIL:'test@example.invalid',
    GIT_COMMITTER_NAME:'Test', GIT_COMMITTER_EMAIL:'test@example.invalid'};
  const git = (...args) => require('node:child_process').execFileSync('git', args, {cwd, env, encoding:'utf8'}).trim();
  git('init', '-q', '-b', 'main');
  const name = '[input] μ.json';
  await fs.symlink('../data', join(dir, 'outside'));
  for (const i of [1,2]) {
    await fs.writeFile(join(dir, name), String(i));
    git('add', 'model');
    const commit = git('commit-tree', git('write-tree'), ...(i === 1 ? [] : ['-p', 'HEAD']), '-m', 'Data ' + i);
    git('update-ref', 'refs/heads/main', commit);
  }
  await fs.writeFile(join(dir, name), 'unsaved');
  const before = git('status', '--porcelain');
  const {commits} = await history(dir);
  assert.deepEqual(commits.map(c => c.subject), ['Data 2', 'Data 1']);
  const sha = await revision(dir, 'HEAD~1');
  assert.equal(sha, commits[1].sha);
  assert.equal(Buffer.from(await readRevision(dir, sha, name)).toString(), '1');
  await assert.rejects(readRevision(dir, sha, '../data'), /inside/);
  await assert.rejects(readRevision(dir, sha, 'outside'), /regular file/);
  await assert.rejects(revision(dir, '--help'), /commit/);
  assert.equal(git('status', '--porcelain'), before);
  assert.equal(await fs.readFile(join(dir, name), 'utf8'), 'unsaved');
});
