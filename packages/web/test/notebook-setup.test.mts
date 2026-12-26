import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { settings } from '../src/notebook/setup.ts';

const engine = createRequire(import.meta.url)('../../engine/index.ts');
function found(lines: string[], modules: Record<string, string> = {}) {
  const a = engine.processSource(lines.join('\n'), { path: 'main.flatppl', bundle: { sources: modules } });
  assert.deepEqual(a.diagnostics.filter((d: any) => d.severity === 'error'), []);
  const { bindings } = engine.orchestrator.buildDerivations(a.linkedBindings, { moduleRegistry: a.linkedModuleRegistry });
  const cells = [...a.bindings.keys()].map((id) => ({ id, names: [id], refs: a.bindings.get(id).deps }));
  return [...settings(cells as any, bindings, engine.orchestrator)].sort();
}
const model = [
  'n = 2',
  'mu ~ Normal(0.0, 1.0)',
  'theta ~ iid(Normal(mu, 1.0), n)',
  'y ~ Normal(sum(theta), 1.0)',
  'prior = lawof(record(mu = mu, theta = theta))',
  'K = kernelof(record(y = y), mu, theta)',
  'data = record(y = 1.0)',
  'L = likelihoodof(K, data)',
  'Pi_post = bayesupdate(L, prior)',
];

test('domains and inputs that match a callable are settings, also when their values are expressions', () => {
  assert.deepEqual(
    found([
      ...model,
      'Pi_post_domain = cartprod(mu = reals, theta = cartpow(reals, n))',
      'Pi_post_input = record(theta = zeros(n), mu = 0.5)',
    ]),
    ['Pi_post_domain', 'Pi_post_input']
  );
});

test('the rule reads the shape, not the name', () => {
  assert.deepEqual(
    found([...model, 'start = record(mu = 0.5, theta = [1.0, 2.0])', 'other_input = record(mu = 0.5)', 'mu_domain = interval(0.0, 1.0)']),
    ['start']
  );
});

test('a record that the model reads stays in the model', () => {
  const start = 'Pi_post_input = record(mu = 0.5, theta = [1.0, 2.0])';
  assert.deepEqual(found([...model, start]), ['Pi_post_input']);
  assert.deepEqual(found([...model, start, 'shift = Pi_post_input.mu + 1.0']), []);
});
