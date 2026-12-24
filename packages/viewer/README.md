# FlatPPL viewer

A web/JS-based viewer for FlatPPL, the Flat Portable Probabilistic Language.

The viewer visualizes and allows the user to explore the directed acyclic
graph (DAG) of FlatPPL modules. The viewer can also show plots of the
deterministic and stochastic values of graph nodes.

> Note: The FlatPPL viewer is in early development and may be
> unstable. It is not yet published to the npm registry; it currently
> ships only as part of the [`flatppl-js`](https://github.com/flatppl/flatppl-js)
> monorepo and is consumed via npm workspace symlinks by sibling packages.

## About FlatPPL

FlatPPL is a minimal, inference-agnostic stochastic language for specifying
probabilistic models.

## Testing

```sh
# from the flatppl-js workspace root, first time only (or after a clean):
npm install

# then in this package:
cd packages/viewer
npm run build  # populates ./vendor/ with all assets
npm run serve  # http://localhost:8000/  (defaults to embed-test.html)
```

If 8000 is busy the server auto-bumps to the next free port and
prints the URL it actually picked. Pin a specific port with
`PORT=<n> npm run serve` (single attempt; clean error if busy).

`npm run watch` keeps esbuild in watch mode for the engine + sampler-
worker bundles, so edits to `packages/engine/` re-bundle automatically.

## Embedding in your own page

Mirror what `embed-test.html` does:

1. Drop a container element where the viewer should render:

   ```html
   <div id="flatppl-viewer-root" style="width: 100vw; height: 100vh;"></div>
   ```

2. Load cytoscape, dagre extensions, echarts, the engine bundle, and
   the viewer (in that order). The `vendor/` directory after
   `npm run build` contains everything you need:

   ```html
   <script src="vendor/cytoscape.min.js"></script>
   <script src="vendor/dagre.min.js"></script>
   <script src="vendor/cytoscape-dagre.js"></script>
   <script src="vendor/cytoscape-layers.min.js"></script>
   <script src="vendor/cytoscape-bubblesets.min.js"></script>
   <script src="vendor/echarts.min.js"></script>
   <script src="vendor/engine.min.js"></script>
   ```

3. Tell the viewer where the sampler-worker bundle lives, then load
   the viewer itself:

   ```html
   <script>
     window.__FLATPPL_CONFIG__ = {
       samplerWorkerUrl: new URL('vendor/sampler-worker.min.js', document.baseURI).href,
     };
   </script>
   <script src="vendor/viewer.js"></script>
   ```

4. The viewer auto-mounts inside `#flatppl-viewer-root` on
   `DOMContentLoaded`. Feed it source by `postMessage`:

   The standalone listener accepts messages from the same window and origin.
   To control an embedded viewer, use its mount/update handle in that window.
   VS Code uses its separate webview host channel.

   ```html
   <script>
     document.addEventListener('DOMContentLoaded', function() {
       window.postMessage({
         type: 'sourceUpdate',
         source: '<your FlatPPL source>',
         targetName: '<binding to focus>',
       }, '*');
     });
   </script>
   ```

   Or call `FlatPPLViewer.mount(container, opts)` directly (with
   `opts.source`, `opts.target`, and optionally `opts.host`) and
   ignore the auto-mount marker.

### ZIP bundles

Resolve ZIP bytes through the engine before mounting the viewer. Loading and
decompression never run in the sampling path.

```js
const graph = await FlatPPLEngine.resolveBundleBytes(
  'model.flatppl.zip', new Uint8Array(await file.arrayBuffer()), async () => null,
);
const view = FlatPPLViewer.mount(container, {
  source: graph.primarySource,
  path: graph.primaryPath,
  bundleSources: graph.sources,
  bundleFiles: graph.files,
  bundleResolutions: graph.resolutions,
});
```

Pass the same bundle fields to `view.update(source, target, options)` when
switching modules. The host owns file selection, URL trust, and source navigation.

## Point fits and intervals

Select a posterior and choose **Fit…** next to **Sample**. Set the starting
values, check **Fix** for parameters to hold constant, then press **Fit**.
The table reports the fitted point. The status shows the stopping condition,
log score and number of evaluations, including any interval calculations.
For a record of fitted parameters, **Generated at MAP** or **Generated at MLE**
shows a derived scalar or vector evaluated at that point. For example, select
`means` in the linear regression to see the four fitted responses.
Choose **Plot curves** to plot them by index. Set **X** to `observations.x`.
Choose **Add curve** and set **Y** to `observations.response` for the data.
Each curve can use its own X vector of the same length. Lines follow model
order, including when X turns back on itself. Choose **Step** for bins
with known centers or **Bars** for counts. **Points with errors** draws
symmetric vertical errors. **Residuals** subtracts a reference from Y.
**Pulls** divides that difference by the chosen positive uncertainty.
**Ratio** divides Y by the reference and skips undefined ratios.
References and uncertainties accept a scalar or one value per point.
**Values** restores the readout.
Use **Sample** for posterior intervals.

**MAP** maximizes the posterior density in model coordinates. A Bayesian
update also offers **Maximum likelihood**, which keeps the parameter bounds
and scores only the likelihood. A standalone likelihood `L` needs a declared
`L_domain` for its search bounds. The fit table lets you edit the starts.
On structured domains, the table uses free coordinates and the result includes
the corresponding model point. The objective excludes the chart Jacobian.

L-BFGS searches for a local maximum. **Fisher scoring** uses expected
information for supported likelihoods. Try a different start if the model
has several modes.

[**Minuit**](../minuit/) works with both objectives. **MIGRAD** uses the
model gradient. **SIMPLEX** uses scores alone. **MINIMIZE** retries a failed
MIGRAD fit with SIMPLEX followed by MIGRAD. All three use the usual Fit
preparation. The **Step** column sets the scale of each free parameter.
Leave a step blank for an automatic scale.

In **Minuit settings**, choose a strategy, tolerance and call limit.
A smaller tolerance tightens the target for the estimated distance to the
minimum (EDM). SIMPLEX uses the spread of scores at its vertices.
**Numerical gradient** switches MIGRAD to finite differences.
**SCAN before fit** tries a grid on each free axis in turn.

**HESSE errors** includes the covariance and correlation matrices.
For maximum likelihood, **MINOS** estimates separate lower and upper
errors by refitting the other parameters. For example, open the linear
regression posterior, choose **Fit… → Maximum likelihood → Minuit · MIGRAD**
and select **MINOS interval** for `beta`. The 68.27% interval is about
[1.94, 2.74]. A bound can cut an interval short.

| Uncertainty | Result |
| --- | --- |
| Curvature errors | Standard errors from the inverse observed information at a smooth interior maximum. All free nuisance parameters contribute. |
| Profile likelihood | A confidence interval for one parameter. Each trial value refits the remaining free parameters. |
| Multiple profiles | Separate confidence intervals for the checked parameters. Select an interval in the table to see its profile. |
| Joint contour | A confidence region for two selected parameters. The diamond marks the maximum likelihood estimate. |
| Contour with profiles | Filled joint regions with a profile above and to the right. The cross shows the two separate 1σ intervals. |
| Profile grid | Contours from a rectangular scan. The diamond marks the best grid point. |
| Nested Laplace | An approximate marginal and equal-tailed interval. Each conditional posterior mode contributes its log density and a correction for the volume of the other free parameters. |
| INLA | An integrated nested Laplace approximation for a conditional Gaussian field. The viewer integrates over all free hyperparameters together. |

Choose **Custom…** to enter a percentage between 0 and 100. For joint contours,
enter several levels separated by commas, such as `68.27, 90, 95`.
The **1σ, 2σ and 3σ** preset uses joint probabilities of approximately
68.27%, 95.45% and 99.73%. The corresponding Δχ² cutoffs are 2.30,
6.18 and 11.83. Each side plot refits the other axis and all remaining
free parameters. Its 1σ endpoints use Δχ² = 1.

For **Profile grid**, choose **L-BFGS** or **Minuit** with **MAP** or **Maximum likelihood**.
Each grid point uses the selected optimizer. Set the tolerance under
**Minuit settings** for Minuit. **SCAN before fit** applies only to the initial joint fit.
Enter increasing comma-separated values or a fixed model vector for each axis.
The viewer selects `name_grid` automatically for a parameter called `name`.
To display a transformed axis, supply a fixed record with two vectors.
Use the parameter name for the scan values and the axis label for the
display values. For example, `theta_grid = record(theta = angles, amplitude = sin.(2.0 .* angles) .^ 2)`
scans the angles and interpolates contours in amplitude. Both vectors need
the same length. Display values must increase or decrease strictly.

Each grid point refits the remaining free parameters. All levels share the
same scan. The table shows the continuous maximum. Contours use twice the
log score difference from the grid maximum and interpolate between points.
MAP includes prior penalties. The χ² thresholds do not give posterior
credible regions.

Profile intervals use the asymptotic χ² cutoff for one degree of freedom.
Each interval has the stated coverage individually. A joint contour uses two
degrees of freedom and follows the region around the fitted maximum.
The default contour method assumes a single interval on each vertical slice.
Minuit follows crossings between profiled extrema and reports an error if
the contour cannot close. Physical bounds can limit a profile and change
its coverage.

Profile and marginal curves use model coordinates with scalar or array bounds.
The Laplace methods assume one dominant mode and smooth, locally Gaussian
conditional densities. The table shows the joint mode when the fit converges.

INLA works best with a few hyperparameters. For one it uses adaptive quadrature
when the joint fit converges. For several it scales the grid by the curvature
of their joint marginal. A grid with a fixed number of points replaces the full
product grid in higher dimensions, so accuracy can fall as the dimension grows.
If the joint MAP search fails, observed INLA can still estimate the marginal from the
conditional fits. With all hyperparameters fixed, it returns the local Gaussian
marginal.

**Auto** selects **Fixed Poisson Fisher** for more than 32 free Gaussian
coordinates when the likelihood supplies Poisson rates and the fit has an
interior MAP. Otherwise it selects **Observed**, which refits the field
and evaluates its curvature at each point.
For independent Poisson observations, **Fixed Poisson Fisher** uses the
expected count information and the remaining curvature at the joint MAP.
It keeps the field covariance fixed and takes one scoring step at each
grid point. This approximation requires an interior MAP.

For example, open `examples/linear-regression.flatppl` and select `Pi_post`.
Choose **Fit… → MAP → INLA**, select `beta` and **95%**, then press **Fit**.
The viewer integrates over `sigma`. The slope interval is approximately
[−1.122, 4.869], in agreement with the analytic Student t marginal.

## Prior sampling

Select a prior for a 1,000-draw preview in the Playground. Enter a count in
**Draws** or choose a preset under **Prior**. **Sample** replaces the draws.
**+ Add** appends the chosen count when the draws have equal weights and
a fixed shape. **Stop** keeps the last completed run.

**Fixed seed** repeats the same run. **Fresh seed** picks a new seed on each
**Sample**. The plot shows the seed and total draw count. To repeat an
extended run, use the same seed and add the same counts in order.
Each model keeps its settings while the Playground is open.

Select **Generated** to include derived quantities. Open **Prior predictive**
to simulate observations from the current draws through a linked observation model.

## Comparing posteriors

To compare two posteriors in one file, use **Add to compare** twice.
In **Compare**, choose a posterior on each card. Each card keeps its own
sampler. Changing the posterior clears that card's results. Select shared
parameters or generated quantities, then press **Sample pending**.

## Posterior inference

Select a posterior binding, choose a method, then press **Sample**.
The menu groups methods by gradient MCMC, gradient-free MCMC,
importance and population sampling, and posterior approximations.
Each method keeps its own settings while the viewer is open. A blank seed
uses the viewer seed.

| Method | Default run |
| --- | --- |
| NUTS, MALA, BaLLS, MCLMC, MH, RAM, slice, ESS | 4 chains, each with 1,000 warmup iterations and 2,000 retained draws |
| emcee, DEMCz | One ensemble with 1,000 warmup iterations and 1,000 draws per walker. The dimension sets the walker count. |
| Laplace | 2,000 draws from the local Gaussian in free coordinates |
| Nested Laplace | 2,000 draws from one integrated coordinate and the conditional Gaussian for the others |
| INLA | 2,000 joint draws of the hyperparameters and their conditional Gaussian field |
| Pathfinder | 8,000 draws from the fitted Gaussian |
| MGVI | Up to 12 metric updates and 2,000 Gaussian draws |
| geoVI | Up to 12 metric updates and 2,000 nonlinear draws |
| AMIS | 30 rounds of 300 samples |
| SMC | 4,800 particles, with 12 states per ancestor |
| SVGD | Two clouds of 100 particles, each with 1,000 updates |
| Nested sampling | 400 live points and a stopping tolerance of 0.5 in log evidence |
| IS | 50,000 draws in the Playground |

For a posterior with switches or counts, the samplers sum up to 256
joint states when the support is known. Each continuous draw gets a
discrete state from its conditional probabilities. With only discrete
parameters, the chain methods draw directly from the exact table.

NUTS and other gradient methods need a continuous parameter and a
differentiable score for each state. Choose a diagonal or dense metric
for NUTS, or L-BFGS for MGVI. For a Bernoulli switch, write
`ifelse(k == 1, a, b)` so the compiler sees a Boolean condition.
Nested sampling needs a continuous prior
transform that can omit the discrete states.

For larger or unbounded supports, choose MH, RAM, slice, an ensemble
method or SMC. They add integer proposals. AMIS assigns each integer a
unit interval and weights the proposals. Importance sampling still draws
from the full prior.

Under **Posterior approximations**, **Nested Laplace** integrates one free
coordinate. Auto chooses the bounded coordinate with the least local
curvature in the free chart. It uses the first coordinate if none have
bounds. Set **integration axis** to override this choice. Numbering starts
at 1. In Eight Schools, integrating the scale `tau` (axis 2) leaves Gaussian
location effects. The conditional modes can exist even when the joint
density has no finite maximum.

**INLA** identifies the
Gaussian field from the prior. With several hyperparameters it samples
whole grid points by their integrated mass, so hyperparameter values can
repeat. Each draw uses a fresh joint Gaussian field.

For the full Daya Bay example, select `Pi_post`, choose **INLA** and press
**Sample**. Auto selects fixed Poisson Fisher for the 171 Gaussian coordinates.
Select `delta_m2_32` under **Generated** to see the mass splitting.

In **Overview**, open a plot for one quantity or tick rows for **Marginals**
or **Table**. Both show all quantities when no rows are checked.
Tick two rows for **Scatter**. The first sets X and the second sets Y.
**Swap X/Y** moves the scales and bounds with the quantities.
Use **Quantiles** to change the levels across plots. **Contours** sets the
probability masses on Scatter.

**Overview** gives each vector component the same peak violin height.
When a shared axis compresses a violin, each row gets its own labelled axis.
Click **Per-row scales** in the vector header to compare values on one axis.
Setting either bound also gives the vector a shared axis.

**Axes** sets a linear, base-10 log or symmetric log scale for each numeric
axis. Enter either bound in the original units. Clear a bound for automatic
limits. Log shows positive values only. Summary statistics and probabilities
still use all weighted draws. Drag a threshold in **Single** or type its value.

For **Intervals by index**, select one or more vectors or generated quantities
under **Curves**. A scalar has one index. **Show** controls points, lines,
quantile bands and standard deviations around the mean. The default levels
are 0.05, 0.5 and 0.95. Open **Posterior predictive** to draw replicated
observations and compare them by index, mean or standard deviation.

**Sampler settings** controls the target acceptance (NUTS 0.90, MALA 0.70),
initial step size and divergence threshold. NUTS defaults to a maximum tree
depth of 10. Set warmup to zero to keep a supplied step size fixed. Optional
initial values are a JSON array with one point per chain in model coordinates.
Without initial values, each NUTS chain with warmup starts at the highest
finite log density among eight random points in unconstrained coordinates.
Both Fisher metrics and Pathfinder supply their own starts.

NUTS and BaLLS default to **Automatic**. Both learn a dense metric for
2–32 free coordinates. Above 32, NUTS uses a diagonal metric and BaLLS
can also learn a few directions of high curvature. Select **Adaptive dense**
or **Adaptive diagonal** to override this choice.
MALA defaults to **Adaptive dense**.
**Unit** keeps the identity matrix.
To supply an inverse mass, enter a variance vector such as `[1,2]` or a
symmetric positive definite covariance matrix such as `[[1,0.5],[0.5,2]]`
in unconstrained coordinate order. Use **Adaptive dense** to refine a matrix
during warmup or **Fixed inverse mass** to keep it. **Pathfinder** fits a
starting point and a fixed covariance separately for each chain.

For NUTS and BaLLS, **Fisher in prior coordinates** uses the same prior
transformation and likelihood information as MGVI. Both fix the metric at the first
explicit initial point or a seeded prior draw.
All chains share the factor and tune their own step sizes or radii. **Poisson Fisher**
uses independent counts in the usual unconstrained coordinates.
For NUTS, **Position + gradient** estimates each diagonal inverse mass as
`sqrt(Var(position) / Var(gradient))` from paired warmup states, following
[Seyboldt et al., equation 6](https://arxiv.org/html/2603.18845v1#S2.SS4.SSS1).
A coordinate keeps its scale if either variance estimate is zero or nonfinite.
The metric and step size freeze before retained draws.

NUTS and MCLMC offer Leapfrog, McLachlan, Yoshida and Omelyan integrators.
A step costs one, two, three or five gradient evaluations, respectively.
MCLMC also accepts a fixed step size, decoherence length and energy error target.

Expand the sampler readout for each chain's final step size, acceptance, warmup
and retained draw counts. NUTS also reports divergences, depth-limit hits, energy
range, maximum depth and mean steps per draw. Split R-hat and bulk ESS describe
the original chains, before resampling for plots. Target-preparation failures
appear beside the method selector; another method can use the same model.

**BaLLS** (Ball-augmented Local Linearisation Sampler) uses importance weights
to choose between the current point and new candidates. Each step adds one
unweighted state to the chain, including repeats.

A local step uses one gradient at a random centre to propose points on
an ellipsoid. With the default warmup, a short L-BFGS search supplies a
start. BaLLS then learns a covariance and a reference point for local
BFGS updates. Supplying a covariance or a fixed metric disables these updates.

Above 32 free coordinates, **Automatic** links balls into a path when
warmup has at least two adaptation windows and the radius is adaptive.
Gradients turn the path at successive centres. This costs more evaluations
per draw but lets candidates travel farther in correlated models. Warmup
stores at most 12 gradient directions alongside the diagonal scales.
Both the geometry and the radius setting stay fixed during sampling.

- **Candidates** sets the number of new points per step. The default is two.
- **RMS radius** sets the root mean square radius in whitened coordinates.
  Leave it blank for warmup tuning. A fixed value selects local steps.
- **Moved** counts the fraction of retained steps that changed position.
  **Candidate ESS** measures weight balance within a step. With two new
  points it reaches three when all weights agree. Check split R-hat and bulk
  ESS for mixing across the chains. Local moves can mix slowly in many dimensions.

**Laplace** finds the mode of the posterior in free coordinates, including
the volume of the transformation. It fits a Gaussian using the observed
curvature, maps draws to model coordinates and supports generated quantities.
The mode in free coordinates can differ from the model-space MAP.

**Pathfinder** fits a Gaussian along one optimization path and
transforms its draws back to model coordinates. It accepts one optional initial
point inside a JSON array. The viewer reports the iteration count and the
estimated evidence lower bound (ELBO). Adding a constant to the target log
density shifts the ELBO by the same amount. Set the iteration limit, L-BFGS
history size and number of ELBO draws in the settings.

**MGVI** (metric Gaussian variational inference) uses **Prior Fisher** by
default. It maps the prior to independent standard Normal coordinates and
fits a Gaussian there. Each update uses four pairs of opposite Gaussian
draws and up to eight L-BFGS steps. The number of pairs doubles after
six updates.

MGVI and geoVI stop after two successive shifts below the **shift tolerance**
or at the update limit. The default tolerance is 0.1 posterior standard
deviations. The viewer reports the RMS shift before damping, using the
current metric. A stalled search resets the count. Set the tolerance to
zero to use all updates. Raising the draw count samples the same fit
more densely.

The automatic solver uses dense Cholesky for small problems and conjugate
gradients for large ones. The latter uses Jacobian products and reports
the largest relative residual. If the first residuals give a nonfinite
objective or gradient norm, MGVI tries a Pathfinder start once and rebuilds
the Fisher metric. The final draws come from the fitted Gaussian
and return to model coordinates. A single Gaussian can miss separate modes.

The prior-coordinate Fisher metric requires explicit continuous
priors and independent observation factors. Supported likelihoods include
Normal and LogNormal with fixed or inferred scale, MvNormal with fixed
covariance, Poisson, Bernoulli, Binomial, Categorical, Multinomial and
Exponential. Student t observations can have unknown location, scale and
degrees of freedom. For finite mixtures of Binomial and point masses the
metric sums over outcomes. For mixtures of fixed Normal components it
integrates over the marginal density by quadrature. Both use the original
likelihood for the fit.

Choose **L-BFGS (approximate)** for a differentiable posterior that lacks
an explicit observation law, such as a likelihood given by a log weight.
This option fits a Gaussian in unconstrained coordinates. It starts with
Pathfinder and estimates curvature from posterior gradients. The estimate
can miss weakly explored directions. Check important intervals against
**NUTS** with **Automatic**.

Nonlinear predictions can magnify small errors in a Gaussian fit. In
EpiNow2, compare infection trajectories under **L-BFGS (approximate)**
and **NUTS**. **Prior Fisher** can give very wide intervals late in the series.

[**geoVI**](https://arxiv.org/abs/2105.10470) uses nonlinear changes in the
observation model. It starts with up to two linear updates and inverts
the coordinate map separately for opposite noise draws. **Local metric**
marks terms with weights fixed during each update or coordinates that use
the observed data. The inverse residual measures numerical accuracy.
A folded map can have multiple solutions or none. By default, geoVI stops
if the inverse fails. Under **if inverse fails**, **Use MGVI (hybrid)**
takes the linear MGVI step for the same noise. The viewer counts these
steps separately during fitting and in the final draws. The reported
residual covers only successful inverses.

**Importance correction** is off by default. Pathfinder and MGVI score
fresh draws from their fitted Gaussians. For geoVI this option uses a
Gaussian at the fitted center with the final metric. The nonlinear inverse
has no general proposal density. The viewer reports the weight ESS and
largest normalized weight before systematic resampling. A small ESS means
few proposals account for most of the result.

SVGD accepts a path count and kernel bandwidth. MH and RAM accept a proposal
scale, target acceptance and initial covariance. Elliptical slice sampling
accepts a Gaussian reference mean and covariance and a shrink limit. SMC
offers systematic, stratified, multinomial and residual resampling.

Rust WASM prepares the selected posterior once. Changing sampler settings reuses
that target. JS workers evaluate each sampling step.

## Host adapter

Markdown documents and doc comments render GFM and math. Raw HTML displays as
text. Links accept HTTP, HTTPS, mailto, and relative destinations. Images accept
HTTP, HTTPS, and relative destinations. An HTML entity in a destination's
scheme or leading path segment is refused. This applies to uploaded and
URL-loaded content as well as bundled examples.

The viewer delegates IDE-only concerns to an optional host adapter
(`opts.host`):

```js
{
  revealSourceLine?(line)  // jump editor to source line
  setTitle?(name)          // host updates surrounding panel title
  saveState?(state)        // persist viewer state across reloads
  loadState?()             // load previously-persisted state
}
```

All methods are optional; missing methods are no-ops at the call site.
A standalone embed can pass `{}` (or omit `host` entirely) and the
viewer renders fine — just without the cross-pane navigation niceties.

When no `host` is supplied AND the page is inside a VS Code webview
(`acquireVsCodeApi` is defined), a default adapter bridges to VS Code's
`postMessage` / `setState` / `getState`, which is how the existing
extension wrapper continues to work without per-call branching.

## Public API

```js
var view = FlatPPLViewer.mount(container, {
  source: '...flatppl source...',
  target: 'someBinding',           // optional initial focus
  host: { revealSourceLine, ... }, // optional; see above
});

view.update(newSource, newTarget);  // re-parse and re-render
view.dispose();                      // teardown placeholder (currently a no-op)
```

## License

[MIT](LICENSE)
