# Minuit for TypeScript

This package implements the numerical core of [Minuit2](https://root.cern/doc/master/Minuit2Page.html).
It uses only TypeScript and the standard JavaScript runtime.
Copy this directory into another project or import its entry point directly.

```ts
import { Minuit } from './src/index.ts';

// Negative log likelihood of a Poisson count of four.
const fit = new Minuit({
  objective: ([rate]) => rate - 4 * Math.log(rate),
  gradient: ([rate]) => [1 - 4 / rate],
  initial: [2],
  steps: [1],
  limits: [[0, Infinity]],
  errordef: 0.5,
});
const minimum = fit.migrad();
if (!minimum.valid) throw new Error(minimum.status);
const curvature = fit.hesse();
const { lower, upper } = fit.minos(0);
console.log(minimum.position[0], curvature.errors[0], lower.error, upper.error);
```

The analytic estimate is 4 with a curvature error of 2. The bounded
parameter transform gives a symmetric error of about 1.99. MINOS finds
the signed displacements at which the objective rises by 0.5.

## Interface

The objective receives a borrowed `Float64Array` in the original coordinates.
Read it during the call. Copy it to retain a point. Omit `gradient` for numerical
differences. Use `Infinity` and `-Infinity` for absent limits. Specify positive
`steps` on the scale of the expected errors and a Boolean `fixed` mask to hold
parameters at their initial values. Indices start at zero.

- `migrad()` minimizes with a variable metric and a line search.
  Minuit2 estimates the starting curvature from objective values even with
  an analytic gradient. `strategy` selects low (0), normal (1) or high (2) effort.
  The nominal EDM goal is `0.002 * tolerance * errordef`.
  The default tolerance is 0.1. `maxCalls` bounds objective calls per search.
- `simplex()` uses objective values alone. Its stopping test uses the spread
  of the objective over two successive simplexes. Tiny starting steps can
  satisfy this test far from a minimum. Set steps on the scale of the errors.
- `minimize()` runs MIGRAD and retries failed searches with SIMPLEX and MIGRAD.
- `scan(i, [lo, hi], count)` samples a coordinate with its neighbours fixed.
  It returns the starting point and the grid. The next fit starts at the best point.
- `hesse()` estimates the covariance at the current point. Check `valid` and
  `quality` before using errors. `correlation()` normalizes the fitted covariance.
  Both matrices use row-major order with zero rows and columns for fixed parameters.
- `minos(i, rise)`, `profile(i, values)` and `contour(i, j, rise, count)`
  refit the remaining free parameters. The rise sets the target. MINOS starts
  with the fitted errors. Check each MINOS side for a bound, and
  the contour status before connecting its endpoints. A contour can be partial.

Each search returns its location, objective, EDM, call counts and status.
Use `errordef: 1` (the default) for chi-square and `0.5` for negative log
likelihood. The optional profile rise defaults to `errordef`. For a joint
likelihood contour of probability `p`, use `-Math.log1p(-p)`.

## Source and licence

See [NOTICE](NOTICE) and [LICENSE](LICENSE) for the upstream versions and LGPL terms.
The numerical reference is Minuit2 6.24.0. Floating-point rounding can change
the search path. The TypeScript interface enforces a strict function call budget
and reports gradient calls separately.

To replace the library in [FlatPPL](https://github.com/flatppl/flatppl-js),
replace `packages/minuit/src` in the matching source tree, keep the exported
interface and run `npm ci` and `npm run build` from the repository root with Node 24.
