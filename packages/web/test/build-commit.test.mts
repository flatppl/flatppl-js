import { test } from 'node:test';
import assert from 'node:assert/strict';
import { buildCommit, commitStamp } from '../build-commit.mts';

const SHA = '0123456789abcdef0123456789abcdef01234567';
const fakeGit = (head: string, status = '') => (args: string[]) => {
  if (args[0] === 'rev-parse') return head + '\n';
  if (args[0] === 'status') return status;
  throw new Error('unexpected git ' + args.join(' '));
};
const noGit = () => { throw new Error('not a git checkout'); };

test('CI uses GITHUB_SHA and does not ask git', () => {
  assert.equal(buildCommit({ GITHUB_SHA: SHA.toUpperCase() }, '.', noGit), SHA);
  assert.equal(buildCommit({ GITHUB_SHA: 'main' }, '.', noGit), null);
});

test('a local build uses HEAD only when the tree is clean', () => {
  assert.equal(buildCommit({}, '.', fakeGit(SHA)), SHA);
  assert.equal(buildCommit({}, '.', fakeGit(SHA, ' M src/app.ts\n')), 'dev');
  assert.equal(buildCommit({}, '.', fakeGit(SHA, '?? new.ts\n')), 'dev');
  assert.equal(buildCommit({}, '.', fakeGit('fatal: not a sha')), null);
  assert.equal(buildCommit({}, '.', noGit), null);
});

test('the stamp shows the short hash and links the full commit', () => {
  assert.equal(commitStamp(SHA),
    `<a href="https://github.com/flatppl/flatppl-js/commit/${SHA}" target="_blank" rel="noopener" title="Build commit ${SHA}">0123456</a>`);
  assert.equal(commitStamp('dev'), '<span>dev</span>');
  assert.equal(commitStamp(null), '');
  assert.equal(commitStamp('<script>'), '');
});
