// Read local Git objects without switching branches, staging or running filters.
const {execFile} = require('node:child_process');
const {promisify} = require('node:util');
const exec = promisify(execFile);
const {relativeName} = require('./project.cjs');

async function git(directory, ...args) {
  try {
    const {stdout} = await exec('git', ['--no-pager', '--literal-pathspecs', ...args], {
      cwd:directory, encoding:'buffer', maxBuffer:128 * 1024 * 1024,
      env:{...process.env, GIT_OPTIONAL_LOCKS:'0', GIT_NO_LAZY_FETCH:'1', GIT_TERMINAL_PROMPT:'0'},
    });
    return stdout;
  } catch (error) {
    if (error.code === 'ENOENT') throw new Error('Install Git to compare local revisions.');
    const reason = error.stderr?.toString().trim();
    if (reason?.includes('not a git repository')) throw new Error('Open a model in a local Git repository.');
    throw new Error(reason || 'Git could not read this revision.');
  }
}

// Include data-only and module-only commits. A file log would hide them.
async function history(directory, offset = 0) {
  if (!Number.isSafeInteger(offset) || offset < 0) throw new Error('Invalid history offset.');
  const result = await git(directory, 'log', '--all', '--date-order', '--no-show-signature',
    '--skip=' + offset, '-n', '51', '-z', '--format=%H%x00%cs%x00%s%x00%D');
  const fields = result.toString().split('\0');
  const commits = [];
  for (let i = 0; i + 3 < fields.length; i += 4) {
    const [sha, date, subject, refs] = fields.slice(i, i + 4);
    commits.push({sha, date, subject, refs});
  }
  return {commits:commits.slice(0, 50), more:commits.length > 50};
}

async function revision(directory, ref) {
  if (typeof ref !== 'string' || !ref.trim() || /[:\s\0]/.test(ref) || ref.startsWith('-')) {
    throw new Error('Enter a commit, tag or branch name.');
  }
  const sha = (await git(directory, 'rev-parse', '--verify', '--end-of-options', ref + '^{commit}')).toString().trim();
  if (!/^(?:[a-f0-9]{40}|[a-f0-9]{64})$/.test(sha)) throw new Error('Unknown Git revision.');
  return sha;
}

async function readRevision(directory, sha, name) {
  relativeName(name);
  if (!/^(?:[a-f0-9]{40}|[a-f0-9]{64})$/.test(sha)) throw new Error('Choose a commit first.');
  const entry = await git(directory, 'ls-tree', '-z', sha, '--', name);
  const match = /^100(?:644|755) blob ([a-f0-9]+)\t/.exec(entry.toString());
  if (!match) throw new Error(name + ' is missing or is not a regular file at ' + sha.slice(0, 9) + '.');
  return new Uint8Array(await git(directory, 'cat-file', 'blob', match[1]));
}

module.exports = {history, revision, readRevision};
