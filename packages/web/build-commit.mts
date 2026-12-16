// @flatppl/web — the commit stamp on the welcome screen.

import { execFileSync } from 'node:child_process';

const REPO = 'https://github.com/flatppl/flatppl-js';
const SHA = /^[0-9a-f]{40}$/;

/** The commit a build serves: a full sha, 'dev' for local edits, or null.
 * A wrong hash is worse than none, so a dirty tree gives 'dev'. */
export function buildCommit(env: NodeJS.ProcessEnv = process.env, cwd = process.cwd(),
  git = (args: string[]) => execFileSync('git', args, { cwd, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] })): string | null {
  const ci = env.GITHUB_SHA?.trim().toLowerCase();
  if (ci) return SHA.test(ci) ? ci : null;
  try {
    const sha = git(['rev-parse', 'HEAD']).trim().toLowerCase();
    if (!SHA.test(sha)) return null;
    return git(['status', '--porcelain']).trim() ? 'dev' : sha;
  } catch {
    return null;
  }
}

/** The stamp markup. The empty box keeps its height, so the layout is the same in every build. */
export function commitStamp(commit: string | null): string {
  if (commit === 'dev') return '<span>dev</span>';
  if (!commit || !SHA.test(commit)) return '';
  return `<a href="${REPO}/commit/${commit}" target="_blank" rel="noopener" title="Build commit ${commit}">${commit.slice(0, 7)}</a>`;
}
