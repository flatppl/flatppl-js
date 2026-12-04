// @ts-nocheck — test file; compiled separately by node --test (not by tsc)
import { registerHooks } from 'node:module';
import { test } from 'node:test';
import assert from 'node:assert/strict';

// viewer/src uses bundler-style .js extensions in imports (resolved by esbuild
// at build time). Register a resolver hook so Node --test can load .ts source
// directly without a build step.
registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier.endsWith('.js') && context.parentURL?.includes('/packages/viewer/src/')) {
      return nextResolve(specifier.slice(0, -3) + '.ts', context);
    }
    return nextResolve(specifier, context);
  }
});

const { SAMPLING_BACKENDS, shouldDeferAutoSample, buildInferenceControl } = await import('./render-controls.ts');
const { installTestDom } = await import('./test-dom.ts');

// shouldDeferAutoSample is the gating predicate that keeps sampling
// (MCMC / nested / AMIS / SMC / ESS) starting only on the explicit Sample
// button, not on an automatic re-render triggered by a model/editor edit.
// Cheap non-sampling plots (IS / forward / tractable / array / matrix) must
// keep updating live regardless.

test('SAMPLING_BACKENDS is exactly the stateful-sampler set (excludes IS and forward)', () => {
  assert.deepEqual(
    SAMPLING_BACKENDS,
    ['mh', 'ram', 'slice', 'emcee', 'demcz', 'amis', 'smc', 'nested', 'elliptical-slice-sampler', 'nuts', 'mala', 'pathfinder'],
  );
  assert.equal(SAMPLING_BACKENDS.indexOf('is'), -1);
  assert.equal(SAMPLING_BACKENDS.indexOf('forward'), -1);
});

for (const backend of SAMPLING_BACKENDS) {
  test(`an editor/model-change auto-trigger defers a "${backend}" posterior (no auto sample run)`, () => {
    assert.equal(
      shouldDeferAutoSample({ autoTrigger: true, sampling: true, effectiveBackend: backend }),
      true,
    );
  });
}

test('gradient controls preserve legacy and gradient draw counts and only run on Sample', (t) => {
  const dom = installTestDom();
  t.after(() => dom.restore());
  const ctx = { inferenceOpts: { backend: 'is', draws: 4000, warmup: 1000, chains: 4, seed: null },
    SAMPLE_COUNT: 12345, rootSeed: 42 };
  let runs = 0;
  const control = buildInferenceControl(ctx, () => runs++);
  dom.document.body.appendChild(control);
  const selector = control.querySelectorAll('select').find(input => input.name === 'sampler');
  const number = name => control.querySelectorAll('input').find(input => input.name === name);
  const change = (input, value) => { input.value = value; input.dispatchEvent(new Event('change')); };
  assert.equal(selector.value, 'is');
  change(selector, 'nuts');
  assert.equal(ctx.inferenceOpts.draws, 1000);
  assert.equal(number('target acceptance').value, '0.8');
  assert.equal(ctx.SAMPLE_COUNT, 12345, 'IS draw count stays independent');
  change(number('draws'), '500');
  change(selector, 'mh');
  assert.equal(ctx.inferenceOpts.draws, 4000);
  change(number('draws'), '700');
  change(selector, 'mala');
  assert.equal(ctx.inferenceOpts.draws, 500);
  assert.equal(number('target acceptance').value, '0.57');
  assert.equal(number('maximum tree depth').parentNode.style.display, 'none');
  assert.equal(runs, 0);
  control.querySelectorAll('button').find(button => button.textContent.startsWith('Sample')).click();
  assert.equal(runs, 1);
  const rebuilt = buildInferenceControl(ctx, () => runs++);
  const nextSelector = rebuilt.querySelectorAll('select').find(input => input.name === 'sampler');
  change(nextSelector, 'mh');
  assert.equal(ctx.inferenceOpts.draws, 700, 'rebuilding the toolbar keeps both family counts');
});

test('initial values are model-coordinate JSON points and failures stay by the method selector', (t) => {
  const dom = installTestDom();
  t.after(() => dom.restore());
  const ctx = { inferenceOpts: { backend: 'nuts', draws: 1000, warmup: 1000, chains: 4, seed: null },
    inferenceError: { backend: 'nuts', message: 'No chart for latent count' }, SAMPLE_COUNT: 1000, rootSeed: 4 };
  let runs = 0;
  const control = buildInferenceControl(ctx, () => runs++);
  assert.match(control.textContent, /No chart for latent count/);
  const input = control.querySelectorAll('input').find(input => input.name === 'initPositions');
  const sample = control.querySelectorAll('button').find(button => button.textContent.startsWith('Sample'));
  input.value = '[{"sigma":1}, {"sigma":2}]';
  input.dispatchEvent(new Event('change'));
  assert.deepEqual(ctx.inferenceOpts.initPositions, [{ sigma: 1 }, { sigma: 2 }]);
  input.value = '{';
  input.dispatchEvent(new Event('change'));
  assert.equal(sample.disabled, true);
  sample.click();
  assert.equal(runs, 0);
  input.value = '';
  input.dispatchEvent(new Event('change'));
  assert.equal(ctx.inferenceOpts.initPositions, null);
  assert.equal(sample.disabled, false);
  const selector = control.querySelectorAll('select').find(input => input.name === 'sampler');
  selector.value = 'is'; selector.dispatchEvent(new Event('change'));
  assert.equal(ctx.inferenceError, null);
  assert.doesNotMatch(control.textContent, /No chart for latent count/);
});

test('the position and gradient metric is an explicit NUTS setting and MALA keeps position adaptation', t => {
  const dom = installTestDom();
  t.after(() => dom.restore());
  const ctx = { inferenceOpts: { backend: 'nuts', draws: 1000, warmup: 1000, chains: 4 },
    SAMPLE_COUNT: 1000, rootSeed: 4 };
  let runs = 0;
  const control = buildInferenceControl(ctx, () => runs++);
  const selector = control.querySelectorAll('select').find(input => input.name === 'sampler');
  const metric = control.querySelectorAll('select').find(input => input.name === 'metric');
  const gradient = metric.querySelectorAll('option').find(option => option.value === 'gradient');
  const change = (input, value) => { input.value = value; input.dispatchEvent(new Event('change')); };
  assert.equal(metric.value, 'diagonal');
  assert.equal(gradient.disabled, false);
  change(metric, 'gradient');
  assert.equal(ctx.inferenceOpts.metric, 'gradient');
  assert.equal(runs, 0);
  control.querySelectorAll('button').find(button => button.textContent.startsWith('Sample')).click();
  assert.equal(runs, 1);
  change(selector, 'mala');
  assert.equal(metric.value, 'diagonal');
  assert.equal(ctx.inferenceOpts.metric, 'diagonal');
  assert.equal(gradient.disabled, true);
  change(selector, 'nuts');
  assert.equal(gradient.disabled, false);
});

test('an explicit trigger (Sample button / DAG click) is never deferred, even for a sampling backend', () => {
  assert.equal(
    shouldDeferAutoSample({ autoTrigger: false, sampling: true, effectiveBackend: 'nested' }),
    false,
  );
});

test('an auto-trigger on a non-sampling backend (IS) is never deferred — cheap plots stay live on edit', () => {
  assert.equal(
    shouldDeferAutoSample({ autoTrigger: true, sampling: true, effectiveBackend: 'is' }),
    false,
  );
});

test('an auto-trigger on a non-posterior plot (effectiveBackend "forward") is never deferred', () => {
  assert.equal(
    shouldDeferAutoSample({ autoTrigger: true, sampling: true, effectiveBackend: 'forward' }),
    false,
  );
});

test('array/matrix mode (sampling=false) is never deferred, even with a stale sampling-backend selection', () => {
  // Regression guard: ctx.inferenceOpts is a single shared object, so a
  // leftover 'nested'/'mh' selection from a previously-viewed posterior must
  // not gate an unrelated array/matrix binding that loads synchronously.
  assert.equal(
    shouldDeferAutoSample({ autoTrigger: true, sampling: false, effectiveBackend: 'nested' }),
    false,
  );
});
