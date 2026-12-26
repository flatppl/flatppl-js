import { test } from 'node:test';
import assert from 'node:assert/strict';
import { column, fittedBindings, meanSd, quantity, rowQuantity } from '../src/notebook/published.ts';

test('a row needs exactly one name that the run knows', () => {
  const known = (q: any) => ['mu', 'np_50_deg'].includes(q.name) || (q.name === 'ability' && q.index <= 3);
  const pick = (...codes: string[]) => rowQuantity(codes, known);
  assert.deepEqual(pick('np_50_deg'), { name: 'np_50_deg' });
  assert.deepEqual(pick('ability[3]', 'table2'), { name: 'ability', index: 3 });
  assert.deepEqual(pick('mu', 'mu'), { name: 'mu' });
  assert.equal(pick('mu', 'ability[1]'), null);
  assert.equal(pick('ability[4]'), null);
  assert.equal(pick(), null);
});

test('only a name or a one-based element is a quantity', () => {
  assert.deepEqual(quantity('σ_1[12]'), { name: 'σ_1', index: 12 });
  for (const code of ['mu = 1', 'x[0]', 'x[i]', 'x[1, 2]', 'x.y', '2.5', 'f(x)', '']) assert.equal(quantity(code), null, code);
});

test('columns come from scalars and vector elements, never from a whole vector or a matrix', () => {
  const samples = Float64Array.from([1, 2, 3, 4, 5, 6]);
  assert.deepEqual(column({ samples }), samples);
  assert.equal(column({ samples }, 1), null);
  const vector = { shape: 'array', dims: [3], samples };
  assert.deepEqual([...column(vector, 2)!], [2, 5]);
  assert.equal(column(vector), null);
  assert.equal(column(vector, 4), null);
  assert.equal(column({ shape: 'array', dims: [3, 2], samples }, 2), null);
  assert.equal(column({ samples, im: samples }), null);
  assert.equal(column(null), null);
});

test('a renamed record field gives its draws to the binding, not to a namesake', () => {
  const [a, sigma] = [{ samples: 1 }, { samples: 2 }];
  const bindings = new Map(['mu', 'tau', 'sigma'].map((n) => [n, {}]));
  const fitted = fittedBindings({ fields: { a, sigma } }, { paramKwargs: ['a', 'sigma'], params: ['mu', 'tau'] }, bindings);
  assert.equal(fitted.get('mu'), a);
  assert.equal(fitted.get('tau'), sigma);
  assert.equal(fitted.has('sigma'), false);
  const scalar = { samples: 3 };
  assert.equal(fittedBindings(scalar, { paramKwargs: ['mu'], params: ['mu'] }, bindings).get('mu'), scalar);
});

test('the deviation sets the decimals of the mean', () => {
  assert.equal(meanSd(40.5432, 0.2789), '40.54 ± 0.28');
  assert.equal(meanSd(-0.3101, 0.18), '−0.31 ± 0.18');
  assert.equal(meanSd(1234.5, 98.7), '1235 ± 99');
  assert.equal(meanSd(3.2e-7, 4.1e-8), '(3.20 ± 0.41) × 10^−7');
  assert.equal(meanSd(2.5, 0), '2.5 ± 0');
  assert.equal(meanSd(0, 0), '0 ± 0');
  assert.equal(meanSd(NaN, 1), '—');
});
