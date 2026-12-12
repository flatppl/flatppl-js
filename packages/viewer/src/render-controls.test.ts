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

const { buildInferenceControl } = await import('./render-controls.ts');
const { installTestDom } = await import('./test-dom.ts');

test('sampler settings fit below the gear or open above it without covering it', (t) => {
  const dom = installTestDom();
  t.after(() => dom.restore());
  const control = buildInferenceControl({ inferenceOpts: { backend: 'nuts' }, rootSeed: 42 }, () => {});
  dom.document.body.appendChild(control);
  const gear = control.querySelectorAll('button').find(b => b.title === 'Sampler settings');
  const panel = control.querySelectorAll('div').find(el => el.getAttribute('role') === 'dialog');
  gear.getBoundingClientRect = () => ({ top: 550, bottom: 570, right: 700 });
  panel.getBoundingClientRect = () => ({ height: 600 });
  gear.click();
  assert.equal(panel.style.bottom, '254px');
  assert.equal(panel.style.maxHeight, '538px');
  assert.equal(panel.style.top, '');
  gear.click();
  panel.getBoundingClientRect = () => ({ height: 160 });
  gear.click();
  assert.equal(panel.style.top, '574px');
  assert.equal(panel.style.bottom, '');
  assert.equal(panel.style.maxHeight, '218px');
});

test('sampler settings stay with each method and only run on Sample', (t) => {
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
  const families = selector.querySelectorAll('optgroup');
  assert.equal(families.length, 4);
  const methods = families.flatMap(group => group.querySelectorAll('option').map(option => option.value));
  assert.equal(new Set(methods).size, 21);
  for (const method of ['balls', 'laplace', 'nested-laplace', 'inla']) assert.ok(methods.includes(method));
  change(selector, 'balls');
  assert.equal(number('candidates').value, '2');
  assert.equal(number('RMS radius').placeholder, 'adaptive');
  change(number('candidates'), '7');
  change(number('RMS radius'), '1.25');
  change(selector, 'nuts');
  assert.equal(ctx.inferenceOpts.radius, undefined);
  change(selector, 'balls');
  assert.equal(ctx.inferenceOpts.candidates, 7);
  assert.equal(ctx.inferenceOpts.radius, 1.25);
  assert.ok(control.querySelectorAll('button').some(b => b.textContent === 'Fit…'));
  change(selector, 'nested-laplace');
  assert.equal(number('integration axis').placeholder, 'Auto');
  change(number('integration axis'), '2');
  change(selector, 'inla');
  assert.equal(ctx.inferenceOpts.laplaceAxis, undefined);
  change(selector, 'nested-laplace');
  assert.equal(ctx.inferenceOpts.laplaceAxis, 2);
  change(selector, 'nuts');
  assert.equal(ctx.inferenceOpts.metric, 'auto');
  assert.equal(ctx.inferenceOpts.draws, 2000);
  assert.equal(number('target acceptance').value, '0.9');
  change(number('target acceptance'), '');
  assert.equal(ctx.inferenceOpts.targetAcceptance, 0.9);
  change(number('target acceptance'), '0.95');
  assert.equal(ctx.SAMPLE_COUNT, 12345, 'IS draw count stays independent');
  change(number('draws'), '500');
  change(selector, 'emcee');
  assert.equal(ctx.inferenceOpts.draws, 1000);
  change(number('walkers'), '16');
  change(selector, 'mh');
  assert.equal(ctx.inferenceOpts.walkers, null);
  assert.equal(ctx.inferenceOpts.draws, 2000);
  change(number('draws'), '700');
  change(selector, 'mala');
  assert.equal(ctx.inferenceOpts.draws, 2000);
  assert.equal(number('target acceptance').value, '0.7');
  assert.equal(number('maximum tree depth').parentNode.style.display, 'none');
  assert.equal(runs, 0);
  control.querySelectorAll('button').find(button => button.textContent.startsWith('Sample')).click();
  assert.equal(runs, 1);
  const rebuilt = buildInferenceControl(ctx, () => runs++);
  const nextSelector = rebuilt.querySelectorAll('select').find(input => input.name === 'sampler');
  change(nextSelector, 'mh');
  assert.equal(ctx.inferenceOpts.draws, 700);
  change(nextSelector, 'nuts');
  assert.equal(ctx.inferenceOpts.draws, 500);
  assert.equal(ctx.inferenceOpts.targetAcceptance, 0.95);
  change(nextSelector, 'pathfinder');
  assert.equal(ctx.inferenceOpts.draws, 8000);
  change(nextSelector, 'smc');
  assert.equal(ctx.inferenceOpts.smcParticles, 4800);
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

test('MALA keeps its dense metric when NUTS uses gradient or Fisher adaptation', t => {
  const dom = installTestDom();
  t.after(() => dom.restore());
  const ctx = { inferenceOpts: { backend: 'nuts', draws: 1000, warmup: 1000, chains: 4 },
    SAMPLE_COUNT: 1000, rootSeed: 4 };
  let runs = 0;
  const control = buildInferenceControl(ctx, () => runs++);
  const selector = control.querySelectorAll('select').find(input => input.name === 'sampler');
  const metric = control.querySelectorAll('select').find(input => input.name === 'metric');
  const gradient = metric.querySelectorAll('option').find(option => option.value === 'gradient');
  const fisher = metric.querySelectorAll('option').find(option => option.value === 'fisher');
  const change = (input, value) => { input.value = value; input.dispatchEvent(new Event('change')); };
  assert.equal(metric.value, 'diagonal');
  assert.equal(gradient.disabled, false);
  change(metric, 'gradient');
  assert.equal(ctx.inferenceOpts.metric, 'gradient');
  assert.equal(runs, 0);
  control.querySelectorAll('button').find(button => button.textContent.startsWith('Sample')).click();
  assert.equal(runs, 1);
  change(selector, 'mala');
  assert.equal(metric.value, 'dense');
  assert.equal(ctx.inferenceOpts.metric, 'dense');
  assert.equal(gradient.disabled, true);
  assert.equal(fisher.disabled, true);
  change(selector, 'balls');
  assert.equal(metric.value, 'auto');
  assert.equal(gradient.disabled, true);
  assert.equal(fisher.disabled, false);
  change(selector, 'nuts');
  assert.equal(metric.value, 'gradient');
  assert.equal(gradient.disabled, false);
  assert.equal(fisher.disabled, false);
  change(metric, 'fisher');
  assert.equal(ctx.inferenceOpts.metric, 'fisher');
  change(selector, 'mala');
  assert.equal(ctx.inferenceOpts.metric, 'dense');
});

test('fixed mass, Pathfinder and method-specific settings only affect their own runs', t => {
  const dom = installTestDom();
  t.after(() => dom.restore());
  const opts = { backend: 'nuts', draws: 1000, warmup: 1000, chains: 4 };
  const ctx = { inferenceOpts: opts, SAMPLE_COUNT: 1000, rootSeed: 4 };
  const control = buildInferenceControl(ctx, () => {});
  const sample = control.querySelectorAll('button').find(button => button.textContent.startsWith('Sample'));
  const field = name => [...control.querySelectorAll('select'), ...control.querySelectorAll('input')].find(el => el.name === name);
  const change = (name, value) => { field(name).value = value; field(name).dispatchEvent(new Event('change')); };
  change('metric', 'fixed');
  assert.equal(sample.disabled, true);
  change('inverseMetric', '[[2,1],[1,3]]');
  assert.deepEqual(opts.inverseMetric, [[2, 1], [1, 3]]);
  assert.equal(sample.disabled, false);
  change('inverseMetric', '{');
  assert.equal(sample.disabled, true);
  change('metric', 'pathfinder');
  assert.equal(sample.disabled, false);
  assert.equal(field('inverseMetric').parentNode.style.display, 'none');
  assert.equal(field('ELBO draws').parentNode.style.display, 'flex');
  change('integrator', 'yoshida');
  change('sampler', 'mclmc');
  assert.equal(field('ELBO draws').parentNode.style.display, 'none');
  assert.equal(field('mclmcIntegrator').value, 'minimal-norm');
  change('mclmcIntegrator', 'omelyan');
  assert.equal(opts.integrator, 'yoshida');
  change('sampler', 'smc');
  change('resampling', 'residual');
  assert.equal(ctx.inferenceOpts.smcResampling, 'residual');
});
