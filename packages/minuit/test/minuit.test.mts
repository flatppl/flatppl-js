// SPDX-License-Identifier: LGPL-2.1-or-later
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Minuit, type Problem } from '../src/index.ts';

function near(actual: number, expected: number, tol = 1e-6) {
  assert.ok(Math.abs(actual - expected) < tol, `${actual} differs from ${expected}`);
}

test('MIGRAD reproduces the bounded Minuit2 6.24 strategy 0 fit', () => {
  const m = new Minuit({ initial: [.3, .3], steps: [.1, .1], strategy: 0,
    limits: [[0, 1], [-Infinity, Infinity]], objective: ([x, y]) => (x - .5) ** 2 + (y - .5) ** 2 });
  const result = m.migrad();
  assert.ok(result.valid, result.status);
  near(result.position[0], .49918797264648185, 1e-8);
  near(result.position[1], .499082362904202, 1e-8);
  near(result.errors[0], .724412735849979, 1e-8);
  near(result.errors[1], 1.0132678525963954, 1e-8);
  assert.equal(m.minos(0).lower.status, 'limit');
  assert.equal(m.minos(0).upper.status, 'limit');
});

const normal: Problem = {
  initial: [0, 0, 1], steps: [1, 1, 0], fixed: [false, false, true], errordef: .5,
  objective: ([x, y, z]) => .5 * ((x + y - 3) ** 2 + 4 * (y - z) ** 2),
  gradient: ([x, y, z]) => [x + y - 3, x + y - 3 + 4 * (y - z), -4 * (y - z)],
};
for (const analytic of [false, true]) {
  test('Correlated likelihood, fixed offset and profiled contour, analytic = ' + analytic, () => {
    const fit = new Minuit({ ...normal, gradient: analytic ? normal.gradient : undefined, strategy: 2 });
    const m = fit.migrad();
    assert.ok(m.valid, m.status);
    near(m.position[0], 2);
    near(m.position[1], 1);
    assert.equal(m.position[2], 1);
    const h = fit.hesse();
    assert.equal(h.quality, 'accurate');
    for (const [k, v] of [1.25, -.25, 0, -.25, .25, 0, 0, 0, 0].entries()) near(h.covariance![k], v);
    near(fit.correlation()[1], -1 / Math.sqrt(5));
    const { lower, upper } = fit.minos(0, 2);
    near(lower.error, -Math.sqrt(5));
    near(upper.error, Math.sqrt(5));
    assert.throws(() => fit.minos(2), /free/);
    const rise = -Math.log(.05), c = fit.contour(0, 1, rise, 24);
    assert.ok(c.valid, c.status);
    assert.equal(c.points.length, 24);
    for (const [x, y] of c.points) near(normal.objective(Float64Array.of(x, y, 1)), rise, 2e-5);
  });
}

test('MINOS brackets both asymmetric Poisson errors in likelihood units', () => {
  const fit = new Minuit({ objective: ([x]) => x - 4 * Math.log(x), gradient: ([x]) => [1 - 4 / x],
    initial: [2], steps: [1], limits: [[0, Infinity]], errordef: .5, tolerance: 1e-6 });
  const m = fit.migrad();
  near(m.position[0], 4, .0001);
  near(fit.hesse().errors[0], 2, .02);
  const { lower, upper } = fit.minos(0);
  assert.ok(lower.error < 0 && upper.error > -lower.error);
  near(lower.value - m.value, .5);
  near(upper.value - m.value, .5);
});

test('A profile updates its metric even when the starting step is small', () => {
  const fit = new Minuit({ initial: [0, .1], objective: ([x, y]) => x * x + (y - .1 - x * x) ** 2,
    gradient: ([x, y]) => [2 * x - 4 * x * (y - .1 - x * x), 2 * (y - .1 - x * x)] });
  fit.migrad();
  near(fit.profile(0, [1])[0], 1);
  near(fit.minos(0).lower.error, -1);
  near(fit.minos(0).upper.error, 1);
});

test('MINOS follows a curved nuisance valley on the Minuit2 Rosenbrock reference', () => {
  const m = new Minuit({ initial: [-1.2, 1], steps: [.1, .1],
    objective: ([x, y]) => (1 - x) ** 2 + 100 * (y - x * x) ** 2 });
  assert.ok(m.migrad().valid);
  const { lower, upper } = m.minos(1);
  near(lower.error, -1.0324967612, 1e-4);
  near(upper.error, 3.0023552896, 1e-4);
  const c = m.contour(0, 1);
  assert.equal(c.valid, false);
  assert.equal(c.points.length, 4);
  near(c.points[2][1], 4.0000064572, 1e-5);
});

test('Negative curvature and a saddle cannot pass as a minimum', () => {
  const fit = new Minuit({ initial: [0], objective: ([x]) => (x * x - 1) ** 2, gradient: ([x]) => [4 * x * (x * x - 1)] });
  near(Math.abs(fit.migrad().position[0]), 1, .001);
  const saddle = new Minuit({ initial: [0, 0], objective: ([x, y]) => (x * y - 1) ** 2 + .1 * (x * x + y * y) });
  assert.equal(saddle.migrad().valid, false);
  assert.equal(saddle.hesse().quality, 'forced');
});

test('HESSE evaluates the fitted point at a bound', () => {
  const m = new Minuit({ initial: [.1], limits: [[0, 1]], objective: ([x]) => 1e6 * x });
  const fit = m.migrad();
  assert.deepEqual(fit.atLimit, [0]);
  near(m.hesse().value, fit.value, 1e-9);
});

test('SCAN starts the next fit at its best value and SIMPLEX requires no gradients', () => {
  const fit = new Minuit({ initial: [.1], objective: ([x]) => (x - 2) ** 2,
    gradient: () => { throw new Error('unexpected gradient'); } });
  const data = fit.scan(0, [1, 3], 5);
  assert.equal(data.length, 6);
  near(fit.simplex().position[0], 2);
  // Minuit2 stops on the spread of two successive simplexes. With a
  // step of .001 both lie within the default tolerance after expansion.
  const problem = { initial: [.1], steps: [.001], objective: ([x]: Float64Array) => (x - 2) ** 2 };
  const loose = new Minuit(problem).simplex();
  near(loose.position[0], .108);
  near(loose.edm, .026537);
  assert.equal(loose.calls, 6);
  near(new Minuit({ ...problem, tolerance: 1e-6 }).simplex().position[0], 2);
});

test('SIMPLEX keeps the final centroid independent of the working buffer', () => {
  const objective = ([a, b, s]: Float64Array) => {
    const residual = (x: number, y: number) => (y - a - b * x) ** 2;
    return 4 * Math.log(s) + (residual(1.1, 3.2) + residual(1.5, 4.1)
      + residual(1.3, 3.4) + residual(1.4, 3.9)) / (2 * s * s);
  };
  const fit = new Minuit({ objective, initial: [0, 0, 1], errordef: .5, steps: [.1, .1, .1],
    limits: [[-Infinity, Infinity], [-Infinity, Infinity], [0, Infinity]] }).simplex();
  assert.ok(fit.valid);
  near(objective(fit.position), fit.value);
});

test('MINIMIZE distinguishes a SIMPLEX fallback from an accurate MIGRAD error matrix', () => {
  // The objective is independent of the second parameter.
  const fit = new Minuit({ initial: [0, 0], objective: ([x]) => (x - 2) ** 2 });
  const result = fit.minimize();
  assert.ok(result.valid, result.status);
  // Minuit2 6.24 returns the SIMPLEX estimate after the failed retry.
  near(result.position[0], 1.99625);
  near(result.edm, .0035859375);
  assert.equal(result.criterion, 'spread');
  assert.equal(result.covariance, undefined);
  assert.equal(result.goal, .1);
  assert.equal(fit.hesse().valid, false);
});

test('MINIMIZE respects the call budget and keeps the best finite point', () => {
  let best = Infinity, calls = 0;
  const fit = new Minuit({ initial: [1, -3], maxCalls: 9, objective: ([x, y]) => {
    calls++;
    const score = (x - y) ** 2 + (y + 6) ** 2;
    best = Math.min(score, best);
    return score;
  } });
  const m = fit.minimize();
  assert.equal(m.valid, false);
  assert.match(m.status, /limit/);
  assert.equal(calls, 9);
  assert.equal(m.value, best);
  assert.equal(new Minuit({ initial: [0], objective: () => NaN }).minimize().valid, false);
});

test('The numerical seed resolves nuisance directions with different scales', () => {
  const fit = new Minuit({ initial: [0, 0, 0], steps: [.1, .1, .1], errordef: .5,
    objective: ([x, y, z]) => .5 * (x * x + (y - x) ** 2 + (z / 50 - x) ** 2),
    gradient: ([x, y, z]) => [3 * x - y - z / 50, y - x, (z / 50 - x) / 50] });
  assert.ok(fit.migrad().valid);
  const x = Array.from({ length: 10 }, (_, i) => (i + 1) / 10);
  // At fixed x the minimum is y = x, z = 50x.
  fit.profile(0, x).forEach((value, i) => near(value, .5 * x[i] ** 2));
  near(fit.minos(0).upper.error, 1);
  const joint = new Minuit({ initial: [0, 0, 0, 0], steps: [.1, .1, .1, .1], errordef: .5,
    objective: ([a, b, y, z]) => .5 * (a * a + b * b + (y - a - b) ** 2 + (z / 50 - a - b) ** 2),
    gradient: ([a, b, y, z]) => {
      const t = 2 * (a + b) - y - z / 50;
      return [a + t, b + t, y - a - b, (z / 50 - a - b) / 50];
    } });
  assert.ok(joint.migrad().valid);
  const contour = joint.contour(0, 1);
  assert.ok(contour.valid, contour.status);
  for (const [a, b] of contour.points) near(a * a + b * b, 1, 1e-4);
});

test('MnPosDef flags a nearly singular positive Hessian', () => {
  const rho = .9999985;
  const fit = new Minuit({ initial: [0, 0], steps: [1, 1], errordef: .5,
    objective: ([x, y]) => .5 * (x * x + y * y + 2 * rho * x * y),
    gradient: ([x, y]) => [x + rho * y, y + rho * x] });
  assert.equal(fit.hesse().quality, 'forced');
});

test('HESSE preserves the SIMPLEX spread that determined convergence', () => {
  const fit = new Minuit({ initial: [1], steps: [.3], objective: ([x]) => x * x });
  const simplex = fit.simplex();
  assert.ok(fit.hesse().valid);
  assert.equal(fit.minimum!.criterion, 'spread');
  assert.equal(fit.minimum!.edm, simplex.edm);
  assert.equal(fit.minimum!.quality, 'accurate');
});

test('Changing Up in MINOS preserves the first displacement for sparse Poisson counts', () => {
  // Minuit2 6.24, MIGRAD at Up = .5 followed by a 95% profile.
  const reference = [[.0570589710951, 4.40302006603], [.332552439189, 6.17614278201], [.746075366639, 7.77927302878]];
  for (const [i, [lo, hi]] of reference.entries()) {
    const n = i + 1;
    const fit = new Minuit({ initial: [1], steps: [.1], limits: [[0, Infinity]], errordef: .5,
      objective: ([x]) => x - n * Math.log(x), gradient: ([x]) => [1 - n / x] });
    assert.ok(fit.migrad().valid);
    const { lower, upper } = fit.minos(0, 1.92072941);
    assert.ok(lower.valid && upper.valid);
    near(lower.position[0], lo);
    near(upper.position[0], hi);
  }
});
