'use strict';

// Gauss–Kronrod 7/15. Splitting the initial domain limits oscillations per
// panel. The local error includes a roundoff floor; failure never passes as
// a converged value. Nodes and weights are the standard 15-point rule.
const X = [0.9914553711208126, 0.9491079123427585, 0.8648644233597691,
  0.7415311855993945, 0.5860872354676911, 0.4058451513773972, 0.2077849550078985, 0];
const W = [0.02293532201052922, 0.06309209262997855, 0.1047900103222502,
  0.1406532597155259, 0.1690047266392679, 0.1903505780647854, 0.2044329400752989, 0.2094821410847278];
const G = [0.1294849661688697, 0.2797053914892767, 0.3818300505051189, 0.4179591836734694];

function integral(f: (x: number) => number, a: number, b: number, panels = 1,
    rtol = 2e-13, abstol = 2e-15, failure = () => new Error('Scalar quadrature did not converge')): number {
  function panel(lo: number, hi: number, depth: number, atol: number): number {
    const mid = (lo + hi) / 2, half = (hi - lo) / 2, center = f(mid);
    let fine = W[7] * center, coarse = G[3] * center, magnitude = W[7] * Math.abs(center);
    for (let k = 0; k < 7; k++) {
      const left = f(mid - half * X[k]), right = f(mid + half * X[k]);
      fine += W[k] * (left + right); magnitude += W[k] * (Math.abs(left) + Math.abs(right));
      if (k % 2 === 1) coarse += G[(k - 1) / 2] * (left + right);
    }
    fine *= half; coarse *= half; magnitude *= half;
    const tolerance = Math.max(atol, rtol * Math.abs(fine), 32 * Number.EPSILON * magnitude);
    if (Math.abs(fine - coarse) <= tolerance) return fine;
    if (depth === 0) throw failure();
    return panel(lo, mid, depth - 1, atol / 2) + panel(mid, hi, depth - 1, atol / 2);
  }
  let sum = 0;
  for (let k = 0; k < panels; k++) {
    sum += panel(a + (b - a) * k / panels, a + (b - a) * (k + 1) / panels, 20, abstol / panels);
  }
  return sum;
}

// Estimate the scale of a smooth piece before exponentiating. At a
// boundary mode even a short final bracket can span many log units.
function logPeak(score: (x: number) => number, l: number, r: number, left = score(l), right = score(r)) {
  let low = l, high = r;
  for (let j = 0; j < 80; j++) {
    const d = (high - low) / 3;
    if (low + d === low || high - d === high) break;
    const a = score(low + d), b = score(high - d);
    if (a < b || a === b && left < right) low += d;
    else high -= d;
  }
  const centre = (low + high) / 2, h = Math.max(score(centre), left, right);
  return { low, high, h, mid: h === left ? l : h === right ? r : centre };
}

/**
 * §06. Integrate towards a possible singularity at zero. On the dyadic
 * panels [h,2h], a power u^(-a) contributes a geometric sequence with
 * ratio q = 2^(a-1). Twice the panel minus its predecessor cancels a
 * constant background, leaving the same ratio even for a tiny pole.
 * A logarithmic singularity gives q = 1/2 after the subtraction.
 *
 * The remaining integral is panel + difference * q/(1-q). Smooth
 * factors introduce corrections in h. Richardson extrapolation removes
 * successive powers. Require agreement across refinements and reject
 * unresolved ratios instead of assigning the last float a finite mass.
 */
function endpointIntegral(f: (u: number) => number, tol: number, finite: boolean, failure: () => Error,
    relativeTo = 0, zeroEnd = false, logScale = 0, regularEnd = false): number {
  // For exp(logDensity - logScale), rounding the two logs gives a
  // relative error on the scale of their ulps. Subdivision cannot
  // remove it. Only the embedded rule compares two such estimates.
  const panelTol = Math.max(tol / 4, 8 * Number.EPSILON * Math.abs(logScale));
  let sum = 0, last = 0, diff = 0, ratio = NaN;
  let previous: number[] = [];
  let stable = 0;
  let evals = 0;
  const sample = (u: number) => {
    if (++evals > 200000) throw failure();
    return f(u);
  };
  // At zero, a small dx/x term can be masked by a larger integrable
  // pole long after its mass estimate has stabilized. Check that the
  // log-coordinate integrand still decays near the end of the numeric
  // range. Over many dyadic steps expect at least one step of decay.
  const logDensity = (s: number) => {
    const u = Math.exp(-s);
    return u * sample(u);
  };
  const checkDecay = (q: number) => {
    const step = -Math.log(Number.EPSILON);
    const end = Math.log(Number.MAX_VALUE) - step;
    // A single node can coincide with a zero of a periodic factor.
    // Compare the masses on equally long log-distance intervals.
    const panel = (s: number) => integral(logDensity, s-step, s, 1, tol/4, tol*sum/16, failure);
    const a = panel(end - step), b = panel(end);
    if (!(b <= q * a)) throw failure();
  };
  // Establish an integral scale across the panels before asking for
  // accuracy on an underflowing flank of a narrow peak.
  if (!Number.isFinite(relativeTo)) relativeTo = 0;
  let scale = 0;
  if (finite) {
    for (let h = 0.5; h >= tol; h /= 2) scale = Math.max(scale, h * sample(h));
    // The entire pilot grid may underflow on the outer flank. At u=1
    // the two halves meet at an interior point of the original piece.
    if (scale === 0) relativeTo = Math.max(relativeTo, sample(1));
  }
  // A cut just short of a pole mimics a singular endpoint until the
  // panel is narrower than the gap. If the endpoint is regular, follow
  // the displacement below machine epsilon until that gap is resolved.
  const limit = regularEnd ? Number.MIN_VALUE : Number.EPSILON;
  for (let h = 0.5; h >= limit; h /= 2) {
    const panel = integral(sample, h, h*2, 1, panelTol, tol * Math.max(sum, scale, relativeTo) / 16, failure);
    const delta = 2 * panel - last, q = delta / diff;
    last = panel;
    diff = delta;
    sum += panel;
    if (!Number.isFinite(sum)) throw failure();
    // For a regular endpoint the last panel estimates the remaining
    // mass. Use it only once the contribution is negligible and the
    // average integrand has stopped increasing.
    if (h <= tol && panel <= tol * (sum + relativeTo) && delta <= tol * panel) return sum + panel;
    const estimates: number[] = [];
    if (q > 0 && q < 1 && Math.abs(q - ratio) < 1 - q) {
      estimates.push(sum + panel + delta * q / (1 - q));
      for (let j = 0; j < previous.length && j < 3; j++) {
        const r = q / 2**(j + 1);
        estimates.push((estimates[j] - r * previous[j]) / (1 - r));
      }
      const estimate = estimates[estimates.length - 1];
      // For a finite cut keep refining past the apparent convergence of
      // the background. Only a settled singular term (q ≥ 1/2) may be
      // extrapolated before the ordinary endpoint panels are negligible.
      const singular = delta > 0 && q >= 0.5 && ratio >= 0.5;
      if ((!finite || (singular ? !regularEnd : h <= tol)) && estimate >= Math.max(sum, scale)
          && Math.abs(estimate - previous[previous.length - 1]) <= tol * estimate) {
        if (++stable >= 2) {
          if (zeroEnd && singular) checkDecay(q);
          return estimate;
        }
      } else stable = 0;
    } else stable = 0;
    if (!finite && h < Math.sqrt(tol) && panel === 0) return sum;
    ratio = q;
    previous = estimates;
  }
  // At x = 0 distances below epsilon are still representable. Power
  // singularities modulated by log(x) may have no geometric ratio, but
  // after t = -log(u) their integrals decay exponentially. Double the
  // log distance, requiring both decay and negligible remaining mass.
  if (zeroEnd && !regularEnd) {
    for (let t = -Math.log(Number.EPSILON); 2*t < Math.log(Number.MAX_VALUE); t *= 2) {
      const part = integral(logDensity, t, 2*t, 1, tol / 4, tol * sum / 16, failure);
      sum += part;
      if (!Number.isFinite(sum)) throw failure();
      if (part <= tol * sum) {
        checkDecay(0.5);
        return sum;
      }
    }
  }
  throw failure();
}

module.exports = { integral, endpointIntegral, logPeak };
