// @ts-nocheck — display the sampler's original-chain diagnostics, not plot atoms.
import { registerHooks, createRequire } from 'node:module';
import { test } from 'node:test';
import assert from 'node:assert/strict';

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier.endsWith('.js') && context.parentURL?.includes('/packages/viewer/src/')) {
      return nextResolve(specifier.slice(0, -3) + '.ts', context);
    }
    return nextResolve(specifier, context);
  },
});

const { installTestDom } = await import('./test-dom.ts');
const { measureIsConstant, renderSampleStats } = await import('./render-record.ts');
const engine = createRequire(import.meta.url)('../../engine/index.ts');
const measure = diagnostics => ({ shape: 'record', logWeights: null, diagnostics,
  fields: { theta: { shape: 'scalar', samples: Float64Array.of(1, 2), logWeights: null } } });

function display(t, diagnostics) {
  const dom = installTestDom();
  const previous = globalThis.FlatPPLEngine;
  globalThis.FlatPPLEngine = engine;
  t.after(() => { globalThis.FlatPPLEngine = previous; dom.restore(); });
  return renderSampleStats({}, measure(diagnostics));
}

test('NUTS reports retained-chain quality and each chain final step separately from warmup', t => {
  const status = display(t, { method: 'nuts', nSamples: 1000, acceptRate: 0.81,
    perParam: { theta: { rHat: 1.007, essBulk: 730 }, other: { rHat: 1.003, essBulk: 900 } },
    chainStats: [
      { chainId: 0, acceptRate: 0.80, stepSize: 0.2, warmup: 1000, draws: 500, divergences: 1, depthLimitHits: 0 },
      { chainId: 1, acceptRate: 0.82, stepSize: 0.4, warmup: 1000, draws: 500, divergences: 0, depthLimitHits: 2 },
    ],
    samplingStats: [[{ energy: 1, treeDepth: 2, leapfrogCount: 3 }, { energy: 5, treeDepth: 4, leapfrogCount: 7 }], []],
  });
  assert.match(status.children[0].title, /1000 retained draws; warmup is excluded/);
  assert.match(status.textContent, /NUTS: accept 81%, R̂ 1.007, bulk ESS 730/);
  assert.match(status.textContent, /divergences 1, depth-limit hits 2/);
  const rows = status.querySelector('table').querySelectorAll('tr');
  assert.match(rows[0].textContent, /step sizewarmupretained draws/);
  assert.deepEqual(rows[1].querySelectorAll('td').slice(0, 5).map(cell => cell.textContent), ['1', '80%', '0.200', '1000', '500']);
  assert.deepEqual(rows[2].querySelectorAll('td').slice(0, 5).map(cell => cell.textContent), ['2', '82%', '0.400', '1000', '500']);
  assert.match(rows[1].textContent, /1.00…5.00/);
  assert.equal(status.querySelector('summary').className, 'is-quality is-bad');
});

test('direct discrete draws have no proposal acceptance rate', t => {
  const status = display(t, { method: 'enumeration', nSamples: 200 });
  assert.match(status.textContent, /Exact discrete probabilities/);
  assert.doesNotMatch(status.textContent, /accept/i);
});

test('MALA displays acceptance and adapted step size without NUTS tree diagnostics', t => {
  const status = display(t, { method: 'mala', nSamples: 400, acceptRate: 0.57,
    chainStats: [{ chainId: 0, acceptRate: 0.57, stepSize: 0.1, warmup: 1000, draws: 400 }],
  });
  assert.match(status.textContent, /MALA: accept 57%/);
  assert.match(status.textContent, /0.100/);
  assert.doesNotMatch(status.textContent, /depth|leapfrog/);
  assert.equal(status.querySelector('summary').className, 'is-quality is-unknown');
});

test('Pathfinder reports the ELBO and iteration count', t => {
  const status = display(t, { method: 'pathfinder', nSamples: 500, elbo: -4.5, iterations: 12 });
  assert.match(status.textContent, /500 draws/);
  assert.match(status.textContent, /Pathfinder: ELBO estimate -4.50, 12 iterations/);
  assert.doesNotMatch(status.textContent, /accept|R̂|ESS/);
});

test('a stuck chain keeps its infinite R-hat visible', t => {
  const status = display(t, { method: 'nuts', nSamples: 500, chainStats: [],
    perParam: { theta: { rHat: Infinity, essBulk: 10 } } });
  assert.match(status.textContent, /R̂ ∞/);
  assert.equal(status.querySelector('summary').className, 'is-quality is-unusable');
});

test('retained sampler draws stay plottable when their count differs from plot atom settings', () => {
  const sampled = measure({ method: 'nuts', nSamples: 2 });
  sampled.fields.theta.diagnostics = sampled.diagnostics;
  assert.equal(measureIsConstant({ SAMPLE_COUNT: 50000 }, sampled), false);
  sampled.fields.theta.samples.fill(1);
  assert.equal(measureIsConstant({ SAMPLE_COUNT: 50000 }, sampled), false,
    'a stuck chain keeps its diagnostics and method selector');
  for (const method of ['ram', 'amis']) {
    sampled.diagnostics.method = method;
    assert.equal(measureIsConstant({ SAMPLE_COUNT: 2 }, sampled), false);
  }
  assert.equal(measureIsConstant({ SAMPLE_COUNT: 50000 }, { samples: Float64Array.of(1, 2) }), true,
    'ordinary literal-array detection keeps its existing behavior');
});
