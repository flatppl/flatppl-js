'use strict';

// BaLLS — Ball-augmented Local Linearisation Sampler.
// π is the §06 posterior in free coordinates, including the chart volume.
// Freeze the base geometry B and scale σ after warmup. For a local step,
// draw a centre c | x ~ N(x, σ² B Bᵀ). Then x | c has density proportional to
//   h(x) = π(x) exp(−‖B⁻¹(x−c)‖² / (2σ²)).
//
// At c choose an invertible local shape R(c), or I for a fixed metric.
// Write x = c + r B R(c) u, where ‖u‖ = 1. Hold c and r fixed. The polar
// Jacobian |det(B R)| r^(d−1) is constant across directions. The conditional
// density of u is therefore proportional to h(x) relative to uniform direction.
// A shape chosen at x instead of c would invalidate this cancellation.
//
// Linearising log h at c gives the von Mises–Fisher proposal
// q(v) ∝ exp(aᵀv), a = r Rᵀ Bᵀ∇log π(c). Every slot uses the same q.
// For a Gaussian with covariance B Bᵀ, R = I and the omitted quadratic
// is constant on the sphere. Then q is exact and all K+1 weights agree.
//
// Why keep the old direction? Imagine hiding it uniformly among K fresh
// proposals. The joint density if slot i holds it is proportional to
//   h(c + r B R vᵢ) ∏_{j≠i} q(vⱼ).
// Divide by ∏ⱼ q(vⱼ) to get the conditional index weights h(c+r B R vᵢ)/q(vᵢ).
// Any index update preserving these weights preserves the law of u and hence π.
// The choice is symmetric in the slots, so we can skip the shuffle. Weights
// belong to this transition only. Keep one unweighted state, including repeats.

import type { ScaleBlock, ValueGrad } from './gradient-types';
const { scaleStep } = require('./balls-scales.ts');
const { REGISTRY } = require('./sampler-registry.ts');
const { dot, addScaled, lbfgsStep, inverseBfgsFactor } = require('./lbfgs.ts');
const { whitening, matrixData } = require('./sampler-whitening.ts');
const { metricWindows, covarianceWindow, solveFisherTranspose, fisherPullback, integratorWeights } = require('./gradient-mcmc.ts');
const { kick } = require('./mclmc.ts');

type Vector = Float64Array;
type Anchor = { position: Vector; grad: Vector };
type Options = {
  draws?: number; warmup?: number; candidates?: number; radius?: number;
  metric?: 'auto' | 'unit' | 'fixed' | 'dense' | 'diagonal' | 'fisher';
  inverseMetric?: number[] | number[][]; fisherFactor?: Vector;
  onProgress?: (p: { phase: string; iteration: number; total: number }) => void;
};

/** Wood's axial rejection sampler (doi:10.1080/03610919408813161).
 * Rationalise b and use t = (1−x₀w)/(1−x₀²) − 1 in the log test to
 * avoid subtracting two terms of order κ at high concentration. */
function axialCosine(d: number, kappa: number, beta: () => number, random: () => number) {
  const m = d - 1;
  const b = m / (2 * kappa + Math.hypot(m, 2 * kappa));
  for (;;) {
    const z = beta(), den = 1 - z + b * z;
    const t = (1 - b) * (z - 0.5) / den;
    if (Math.log(random()) <= m * (Math.log1p(t) - t)) return 1 - 2 * b * z / den;
  }
}

/** With no axis, normalise an isotropic Gaussian for a uniform direction.
 * Otherwise sample w = cos(angle to axis) and a uniform perpendicular t.
 * The unit vector w axis + √(1−w²) t has the requested directional law. */
function directions(d: number, random: () => number, normal: () => number) {
  const beta = d > 1 && REGISTRY.Beta.randFn.factory((d - 1) / 2, (d - 1) / 2, { prng: random });
  return (v: Vector, axis?: Vector, kappa = 0) => {
    if (d === 1) {
      // The zero-sphere has two points with probabilities proportional to exp(±a).
      v[0] = random() < 1 / (1 + Math.exp(-2 * kappa * (axis?.[0] ?? 0))) ? 1 : -1;
      return;
    }
    let norm;
    do {
      for (let i = 0; i < d; i++) v[i] = normal();
      if (axis) {
        const projection = dot(v, axis);
        for (let i = 0; i < d; i++) v[i] -= projection * axis[i];
      }
      norm = Math.sqrt(dot(v, v));
    } while (norm === 0);
    const w = axis ? axialCosine(d, kappa, beta, random) : 0;
    const scale = Math.sqrt((1 - w) * (1 + w)) / norm;
    for (let i = 0; i < d; i++) v[i] = scale * v[i] + (axis ? w * axis[i] : 0);
  };
}

/** Map sphere displacements by B and free-coordinate scores by Bᵀ. */
function geometry(d: number, options: Options) {
  const { metric, inverseMetric, fisherFactor } = options;
  if (metric === 'fisher') {
    if (fisherFactor?.length !== d * d) throw new Error('BaLLS needs a Fisher factor matching the free coordinates.');
    return {
      toX: (v: Vector) => solveFisherTranspose(fisherFactor, v),
      pullback: (g: ArrayLike<number>) => fisherPullback(fisherFactor, g),
    };
  }
  if (!inverseMetric) {
    if (metric === 'fixed') throw new Error('Specify a covariance for the fixed BaLLS metric.');
    return whitening(new Float64Array(d), new Float64Array(d).fill(1), false);
  }
  const dense = Array.isArray(inverseMetric[0]);
  if (metric === 'unit' || (dense && metric === 'diagonal')) {
    throw new Error('The supplied covariance does not match the BaLLS metric.');
  }
  const values = dense ? matrixData(inverseMetric, d, 'Covariance') : Float64Array.from(inverseMetric as number[]);
  if (values.length !== (dense ? d * d : d)) throw new Error('Supply one variance per free coordinate.');
  const map = whitening(new Float64Array(d), values, dense);
  if (dense && !map.dense) throw new Error('BaLLS needs a positive definite covariance.');
  return map;
}

/** Estimate local curvature from a fixed warmup point and the gradient at c.
 * In base coordinates s is the displacement and y the change in ∇(−log π).
 * The Gaussian centre adds precision λI, so the secant for −log h is y+λs.
 * The base precision is (1+λ)I. Divide the secant by 1+λ to start BFGS at I.
 * A common scale cancels when we recover r. Nonpositive curvature leaves R = I.
 * This uses one BFGS pair. Carrying a rolling history between retained
 * draws would make the shape depend on the old slot. */
function localShape(map: ReturnType<typeof geometry>, anchor: Anchor, centre: Vector,
  grad: ArrayLike<number>, lambda: number) {
  const s: Vector = map.toZ(centre.map((q, i) => q - anchor.position[i]));
  const y: Vector = map.pullback(anchor.grad.map((g, i) => g - grad[i]));
  for (let i = 0; i < s.length; i++) y[i] = (y[i] + lambda * s[i]) / (1 + lambda);
  const sy = dot(s, y);
  if (!(sy > Number.EPSILON * dot(y, y))) return null;
  const root = Math.sqrt(sy);
  return inverseBfgsFactor(s.map(x => x / root), y.map(x => x / root));
}

/** One Markov transition. Each chain owns its scratch arrays. Only the chosen
 * point and log density carry over. Other outputs serve tuning and diagnostics. */
function ballStep(valueGrad: ValueGrad, score: (x: Vector) => number, d: number,
  candidates: number, random: () => number) {
  const normal = REGISTRY.Normal.randFn.factory(0, 1, { prng: random });
  const direction = directions(d, random, normal);
  const u = new Float64Array(d), v = new Float64Array(d);
  const slots = new Array<Vector>(candidates + 1);
  const scores = new Float64Array(slots.length), weights = new Float64Array(slots.length);
  return (x: Vector, logp: number, radius: number, map: ReturnType<typeof geometry>, anchor?: Anchor) => {
    // 1. The setting is the RMS distance to c in base coordinates. A random
    // distance is essential in one dimension, where a fixed radius traps
    // the chain on a lattice. Initially u holds the offset B⁻¹(x−c).
    const sigma = radius / Math.sqrt(d), lambda = 1 / (sigma * sigma);
    if (!Number.isFinite(lambda) || !lambda) throw new Error('BaLLS radius gives an invalid centre variance.');
    let offsetSq;
    do {
      for (let i = 0; i < d; i++) u[i] = sigma * normal();
      offsetSq = dot(u, u);
    } while (offsetSq === 0);
    const centre: Vector = map.toX(u);
    for (let i = 0; i < d; i++) centre[i] = x[i] - centre[i];
    const { value, grad } = valueGrad(centre);
    const a: Vector = map.pullback(grad);
    const shape = anchor && Number.isFinite(value) ? localShape(map, anchor, centre, grad, lambda) : null;
    if (shape) {
      // R = I + u vᵀ. Apply R⁻¹ to the displacement and Rᵀ to the score.
      addScaled(u, shape.u, -dot(shape.v, u) / shape.det);
      addScaled(a, shape.v, dot(shape.u, a));
    }
    const r = Math.sqrt(shape ? dot(u, u) : offsetSq);
    for (let i = 0; i < d; i++) u[i] /= r;
    const norm = Math.sqrt(dot(a, a));
    // The centre need not be in the support. A uniform proposal there is
    // valid because this choice depends on c alone, never on the old slot.
    const tilted = norm > 0 && Number.isFinite(value) && Number.isFinite(r * norm);
    const kappa = tilted ? r * norm : 0;
    const axis = tilted ? a : undefined;
    if (axis) for (let i = 0; i < d; i++) axis[i] /= norm;

    // 2. Slot zero is the current state. Measure every log weight relative
    // to it, so its weight stays finite even if every proposal misses support.
    // Keep offsetSq from before R⁻¹ and compute each tilt before applying R.
    let evaluations = 0;
    slots[0] = x;
    scores[0] = logp;
    weights[0] = 0;
    const oldTilt = axis ? kappa * dot(axis, u) : 0;
    let peak = 0;
    let opposite = 0;
    for (let j = 1; j <= candidates; j++) {
      direction(v, axis, kappa);
      if (d === 1 && (v[0] === u[0] || opposite)) {
        // Keep duplicate slots, but score each distinct endpoint only once.
        const k = v[0] === u[0] ? 0 : opposite;
        slots[j] = slots[k];
        scores[j] = scores[k];
        weights[j] = weights[k];
        continue;
      }
      if (d === 1) opposite = j;
      const tilt = axis ? kappa * dot(axis, v) : 0;
      let centreRatio = 0;
      if (shape) {
        // Convert v to Rv in place. When R = I the centre likelihood
        // cancels because the distance to c is the same for every slot.
        addScaled(v, shape.u, dot(shape.v, v));
        centreRatio = 0.5 * lambda * (offsetSq - r * r * dot(v, v));
      }
      const y: Vector = map.toX(v);
      for (let i = 0; i < d; i++) y[i] = centre[i] + r * y[i];
      slots[j] = y;
      scores[j] = score(y);
      evaluations++;
      // log(wⱼ/w₀) = log h(yⱼ) − log h(x) − aᵀ(vⱼ − u).
      // The directional normalizer is common to all slots.
      weights[j] = Number.isFinite(scores[j])
        ? (scores[j] - logp) + centreRatio + (oldTilt - tilt) : -Infinity;
      peak = Math.max(peak, weights[j]);
    }

    // 3. Update the index with a single uniform draw.
    const { index, moveProbability, candidateEss } = selectSlot(slots, weights, peak, random());
    return { position: slots[index], logp: scores[index], centre, grad, tilted, evaluations,
      gradients: 1, moveProbability, candidateEss };
  };
}

/** The event of moving combines all indices that change the position. */
function selectSlot(slots: Vector[], weights: Vector, peak: number, draw: number, current = 0, jumps?: Vector) {
  // Convert log weights to relative masses. The peak slot has mass one.
  let sum = 0, squares = 0;
  for (let j = 0; j < weights.length; j++) {
    const w = weights[j] = Math.exp(weights[j] - peak);
    sum += w;
    squares += w * w;
  }

  // Liu's Metropolized Gibbs update on the index. Propose another slot
  // proportional to its weight, then apply the reverse proposal correction.
  // Combining both probabilities gives, for i ≠ j and S = sum(w),
  //   P(i → j) = wⱼ / (S − min(wᵢ,wⱼ)).
  // Detailed balance follows from symmetry of wᵢ P(i → j). For K=1 this
  // is min(1,w₁/w₀). Equal weights always select a fresh slot.
  // See Neal, https://glizen.com/radfordneal/ftp/gibbs-self.pdf#page=7 (13).
  // A repeated endpoint in one dimension also counts as staying at x.
  let index = current, moveProbability = 0;
  for (let j = 0; j < weights.length; j++) {
    if (slots[j] === slots[current]) continue;
    const probability = weights[j] / (sum - Math.min(weights[current], weights[j]));
    moveProbability += probability;
    if (jumps && probability > 0) {
      for (let i = 0; i < jumps.length; i++) jumps[i] += probability * (slots[j][i] - slots[current][i]) ** 2;
    }
    if (index === current && draw < moveProbability) index = j;
  }
  return { index, moveProbability, candidateEss: sum * sum / squares };
}

// A short warmup cannot identify d(d+1)/2 covariance entries. Start with
// diagonal scales D and use a few warmup scores to find stiff
// combinations of coordinates. Each retained score g adds ggᵀ/d to the
// precision. With u = Bᵀg, the new covariance factor is B(I − vvᵀ), where
// (I − vvᵀ)² = (I + uuᵀ/d)⁻¹. Only the vectors v need storage.
const SCORE_COUNT = 12;
const BASE_TRAVEL_LIMIT = 3;

function scoreGeometry(variances: Vector, scores: Vector[]) {
  const d = variances.length;
  // Compare marginal variance v to the inverse mean squared score.
  // For a diagonal Gaussian they agree. If the score detects a narrower
  // conditional, use the geometric mean of the two variances.
  let information = 0;
  const sd = variances.map((v, i) => {
    if (!scores.length) return Math.sqrt(v);
    const power = scores.reduce((s, g) => s + g[i] * g[i], 0) / scores.length;
    information += v * power;
    return Math.sqrt(v) * Math.max(1, v * power) ** (-0.25);
  });
  const factors: Vector[] = [];
  // These maps serve a single path. Each drift and turn consumes its
  // result immediately, so no per-gradient vector allocation is needed.
  const pulled = new Float64Array(d), x = new Float64Array(d);
  function pullback(g: ArrayLike<number>) {
    for (let i = 0; i < d; i++) pulled[i] = sd[i] * g[i];
    for (const v of factors) addScaled(pulled, v, -dot(pulled, v));
    return pulled;
  }
  function toX(u: Vector) {
    x.set(u);
    for (let i = factors.length - 1; i >= 0; i--) {
      const v = factors[i];
      addScaled(x, v, -dot(x, v));
    }
    for (let i = 0; i < d; i++) x[i] *= sd[i];
    return x;
  }
  for (const g of scores) {
    const u = pullback(g), n2 = dot(u, u);
    // A matched Gaussian already has E[‖Bᵀg‖²] = d. Ignore ordinary
    // fluctuations rather than fitting a new direction to each draw.
    if (n2 > 2 * d && Number.isFinite(n2)) {
      const a = Math.sqrt((1 - 1 / Math.sqrt(1 + n2 / d)) / n2);
      factors.push(u.map(x => a * x));
    }
  }
  // For a Gaussian, Var(xᵢ) E[gᵢ²] is the marginal variance divided by
  // the conditional variance. It is one on independent axes. Shorten
  // the path there, keeping longer paths for correlated directions.
  // Only warmup estimates this ratio. Both ends must use the same path.
  const travel = scores.length ? Math.min(BASE_TRAVEL_LIMIT, 1.5 * Math.sqrt(Math.max(1, information / d))) : BASE_TRAVEL_LIMIT;
  return { toX, pullback, travel };
}

/** When the radius is small compared with √d, fresh directions give a
 * slow random walk. Link balls by carrying a unit direction u from one
 * centre to the next. A drift x ← x + h Bu preserves volume. At a centre
 * turn u towards Bᵀ∇log π using the sphere flow in mclmc.ts. Its negative
 * log Jacobian is the value returned by kick (arXiv:2503.01707).
 *
 * Hide (x,u) at a uniformly chosen index i on a path of K+1 slots. The
 * same radius and length apply on both sides. The symmetric drift/turn
 * sequence runs backwards by negating u. Measured from slot i, slot j
 * has mass π(xⱼ) |∂(xⱼ,uⱼ)/∂(xᵢ,uᵢ)|. A change of reference slot multiplies
 * every mass by the same constant. This gives the same conditional index
 * update as on a single ball. Discard the direction after selecting x.
 */
function linkedStep(valueGrad: ValueGrad, score: (x: Vector) => number, d: number,
  candidates: number, random: () => number) {
  const normal = REGISTRY.Normal.randFn.factory(0, 1, { prng: random });
  const slots = new Array<Vector>(candidates + 1);
  const scores = new Float64Array(slots.length), weights = new Float64Array(slots.length);
  const [b] = integratorWeights('minimal-norm');
  const start = new Float64Array(d), u = new Float64Array(d), q = new Float64Array(d);
  // The inverse turn loses precision when exp(−2δ) approaches roundoff.
  // This bound depends only on the centre and step, so it blocks both ways.
  const maxTurn = -Math.log(Number.EPSILON) / 4;
  return (x: Vector, logp: number, radius: number, map: ReturnType<typeof scoreGeometry>,
    travel = map.travel, jumps?: Vector) => {
    const current = Math.floor(random() * slots.length);
    // A range of radii lets the chain leave regions of high curvature.
    // Uniform(0, √3 R) has RMS R. The path length and the cap on
    // gradient evaluations scale together.
    const r = Math.sqrt(3) * radius * random();
    for (let i = 0; i < d; i++) start[i] = normal();
    const norm = Math.sqrt(dot(start, start));
    const distance = (0.5 + random()) * travel * Math.sqrt(d);
    const limit = Math.round(16 * travel / BASE_TRAVEL_LIMIT);
    const steps = Math.min(limit, Math.max(1, Math.round(distance / (4 * r))));
    slots[current] = x;
    scores[current] = logp;
    weights.fill(-Infinity);
    weights[current] = 0;
    let peak = 0, evaluations = 0, gradients = 0;
    for (const sign of [-1, 1]) {
      if (current + sign < 0 || current + sign >= slots.length) continue;
      q.set(x);
      for (let i = 0; i < d; i++) u[i] = sign * start[i] / norm;
      let velocity = map.toX(u), logJacobian = 0;
      side: for (let j = current + sign; j >= 0 && j < slots.length; j += sign) {
        // Two half turns per step. Merge adjacent drifts at the same u.
        addScaled(q, velocity, 4 * b * r);
        for (let k = 0; k < 2 * steps; k++) {
          const { value, grad } = valueGrad(q);
          gradients++;
          if (!Number.isFinite(value)) break side;
          logJacobian -= kick(u, map.pullback(grad), null, 2 * r, maxTurn);
          if (!Number.isFinite(logJacobian)) break side;
          velocity = map.toX(u);
          const drift = k + 1 === 2 * steps ? b : k % 2 ? 2 * b : 1 - 2 * b;
          addScaled(q, velocity, 4 * r * drift);
        }
        slots[j] = q.slice();
        scores[j] = score(q);
        evaluations++;
        if (!Number.isFinite(scores[j])) continue;
        weights[j] = scores[j] - logp + logJacobian;
        peak = Math.max(peak, weights[j]);
      }
    }
    const { index, moveProbability, candidateEss } = selectSlot(slots, weights, peak, random(), current, jumps);
    return { position: slots[index], logp: scores[index], evaluations, gradients, moveProbability, candidateEss };
  };
}

// Compare lengths during the last covariance window. Use all endpoints
// with their actual transition probabilities, including rejected paths in
// the cost. Minimise the RMS cost to move one marginal variance. This
// puts more weight on slow axes. A common variance divisor cancels.
function pathLengths(d: number, travel: number) {
  const trials = [1, 0.75, 1.5].map(factor => ({
    travel: travel * factor, jumps: new Float64Array(d), gradients: 0,
  }));
  return {
    at: (i: number) => trials[i % trials.length],
    best(variances: Vector) {
      let choice = travel, best = Infinity;
      for (const trial of trials) {
        let cost = 0;
        for (let i = 0; i < d; i++) cost += (variances[i] * trial.gradients / trial.jumps[i]) ** 2;
        if (cost < best) {
          best = cost;
          choice = trial.travel;
        }
      }
      return choice;
    },
  };
}

function usesLinkedBalls(d: number, options: Options) {
  return d > 32 && (options.metric ?? 'auto') === 'auto' && options.radius === undefined
    && !options.inverseMetric && metricWindows(options.warmup ?? 1000).length > 1;
}

// A start deep in a tail can reach a better region than the highest
// scoring raw start. Give each its own short search before comparing.
// Longer searches can shrink group scales into the neck of a funnel.
function refineStart(evaluate: ValueGrad, position: Vector, iterations: number) {
  const start = evaluate(position);
  const grad = Float64Array.from(start.grad);
  if (!Number.isFinite(start.value) || !grad.every(Number.isFinite)) return null;
  let point = { position, value: start.value, grad };
  const step = lbfgsStep(evaluate);
  for (let i = 0; i < iterations; i++) {
    const update = step(point);
    if (!update) break;
    point = update.next;
  }
  return point;
}

/** Warmup tunes the geometry and the RMS radius. Freeze both before sampling. */
async function sampleBallsChain(valueGrad: ValueGrad, score: (x: Vector) => number,
  initial: Vector, random: () => number, options: Options = {}, drawStart?: () => Vector,
  blocks: ScaleBlock[] = []) {
  const d = initial.length, { warmup = 1000, draws = 2000, candidates = 2, metric = 'auto' } = options;
  if (!Number.isInteger(warmup) || warmup < 0 || !Number.isInteger(draws) || draws < 1
      || !Number.isInteger(candidates) || candidates < 1 || !d) throw new Error('Invalid BaLLS dimensions or counts.');
  if (!['auto', 'unit', 'diagonal', 'dense', 'fixed', 'fisher'].includes(metric)) throw new Error('Unknown BaLLS metric.');
  const dense = metric === 'dense' || (options.metric === 'auto' && d >= 2 && d <= 32);
  let map = geometry(d, options);
  const windows = metric === 'auto' || metric === 'diagonal' || dense ? metricWindows(warmup) : [];
  let moments = covarianceWindow(d, dense);
  const automatic = windows.length > 1 && !options.inverseMetric;
  let gradients = automatic ? covarianceWindow(d, false) : null;
  let scales: Vector | undefined;
  let radius = options.radius ?? Math.sqrt(d);
  if (!(radius > 0 && Number.isFinite(radius))) throw new Error('BaLLS needs a finite positive radius.');
  const link = usesLinkedBalls(d, options);
  const scores: Vector[] = [];
  let logRadius = 0;
  let x = initial, logp: number;
  let anchor: Anchor | undefined;
  let evaluations = 0, gradientEvaluations = 0;
  const evaluate = (q: Vector) => { gradientEvaluations++; return valueGrad(q); };
  // Keep the first covariance window out of the tails. The search only
  // chooses a start and need not converge to a mode.
  if (automatic) {
    const iterations = link ? 5 : 25;
    let point = refineStart(evaluate, initial, iterations);
    if (link && drawStart) {
      for (let i = 1; i < 8; i++) {
        const trial = refineStart(evaluate, drawStart(), iterations);
        if (trial && (!point || trial.value > point.value)) point = trial;
      }
    }
    if (!point) throw new Error('BaLLS needs a finite initial log density and gradient.');
    if (d > 1) anchor = point;
    x = point.position;
    logp = point.value;
  } else {
    logp = score(x);
    evaluations++;
  }
  if (!Number.isFinite(logp)) throw new Error('BaLLS needs a finite initial log density.');
  // Draw all starts before constructing the kernels. The beta generator
  // consumes a random number at construction time.
  const transition = ballStep(valueGrad, score, d, candidates, random);
  const path = link ? linkedStep(valueGrad, score, d, candidates, random) : null;
  let lengths: ReturnType<typeof pathLengths> | undefined;
  let rescale: ReturnType<typeof scaleStep> | undefined;
  let moves = 0, ess = 0, uniformCentres = 0;
  const retained: Vector[] = [];
  const total = warmup + draws;
  for (let iteration = 0; iteration < total; iteration++) {
    const linked = gradients ? null : path;
    const window = windows[0];
    let next;
    if (linked) {
      const trial = lengths?.at(iteration);
      next = linked(x, logp, radius, map, trial?.travel, trial?.jumps);
      if (trial) trial.gradients += next.gradients;
    } else {
      next = transition(x, logp, radius, map, anchor);
      if (window && iteration >= window.start && gradients && next.tilted) {
        // When one narrow coordinate limits motion, the random centres still
        // vary. On a diagonal Gaussian, sd(cᵢ)/sd(∂ᵢ log π(c)) is its variance.
        moments.add(next.centre);
        gradients.add(next.grad);
      }
      if (iteration >= warmup && !next.tilted) uniformCentres++;
    }
    evaluations += next.evaluations;
    gradientEvaluations += next.gradients;
    const state = rescale ? rescale(next.position, next.logp) : next;
    const moved = state.position !== x;
    x = state.position;
    logp = state.logp;
    if (iteration < warmup) {
      // Tune on the conditional probability of moving. For two equiprobable
      // signs half the new slots repeat x on average. Aim for 70% of the
      // equal-weight move rate in each case.
      if (options.radius === undefined) {
        const target = linked ? 0.85 : d === 1 ? 0.35 : 0.7;
        const gain = path ? 1.6 / Math.sqrt(1 + iteration / 8) : 2 / Math.sqrt(1 + iteration / 10);
        radius = Math.min(2 * Math.sqrt(d), radius * Math.exp(gain * (next.moveProbability - target)));
        // The last window ends 50 steps before sampling. Average the
        // final log radii so one difficult path cannot set the scale.
        if (linked && iteration >= warmup - 40) {
          logRadius += Math.log(radius);
          if (iteration + 1 === warmup) radius = Math.exp(logRadius / 40);
        }
      }
      if (window && iteration >= window.start) {
        if (!gradients) moments.add(x);
        if (linked && (iteration - window.start) % Math.ceil((window.end - window.start) / SCORE_COUNT) === 0) {
          const g = Float64Array.from(evaluate(x).grad);
          if (g.every(Number.isFinite)) scores.push(g);
        }
        if (iteration + 1 === window.end) {
          if (gradients) {
            const g2 = gradients.m2;
            const estimate: Vector = moments.m2.map((m: number, i: number) => {
              const v = Math.sqrt(m) / Math.sqrt(g2[i]);
              if (!Number.isFinite(v) || v <= 0) return 1;
              // Nearly constant scores in a tail can give an enormous
              // variance. Keep a single axis from outweighing all d
              // unit axes until we have actual path displacements.
              return path ? Math.min(d, v) : v;
            });
            scales = estimate;
            map = path ? scoreGeometry(estimate, []) : whitening(new Float64Array(d), estimate, false);
            radius = options.radius ?? Math.sqrt(d);
            gradients = null;
          } else if (linked) {
            map = scoreGeometry(moments.regularized(scales), scores);
            if (lengths) {
              map.travel = lengths.best(moments.m2);
              lengths = undefined;
            } else if (windows.length === 2 && blocks.length && scores.length && map.travel === BASE_TRAVEL_LIMIT) {
              // Only spend a score on a scale move when curvature has
              // exhausted the usual path budget. Use the last window to
              // learn this kernel's path length, then freeze both choices.
              rescale = scaleStep(blocks, (q: Vector) => { evaluations++; return score(q); }, random);
              lengths = pathLengths(d, map.travel);
            }
            scores.length = 0;
          } else {
            // Later windows use the chain covariance. Scale its diagonal
            // regularisation in the units estimated by the first window.
            map = whitening(new Float64Array(d), moments.regularized(scales), dense);
            // The mode can sit in the neck of a funnel. Prefer the window
            // mean when it lies in support and has a finite gradient.
            if (anchor) {
              const { value, grad } = evaluate(moments.mean);
              const g = Float64Array.from(grad);
              if (Number.isFinite(value) && g.every(Number.isFinite)) anchor = { position: moments.mean, grad: g };
            }
          }
          windows.shift();
          moments = covarianceWindow(d, dense);
        }
      }
    } else {
      moves += +moved;
      ess += next.candidateEss;
      retained.push(x.slice());
    }
    if ((iteration + 1) % 25 === 0 || iteration + 1 === warmup || iteration + 1 === total) {
      options.onProgress?.({ phase: iteration < warmup ? 'warmup' : 'sampling', iteration: iteration + 1, total });
    }
  }
  return { draws: retained, diagnostics: { warmup, radius, candidates, moveRate: moves / draws,
    candidateEss: ess / draws, uniformCentres, gradientEvaluations, scoreEvaluations: evaluations } };
}

module.exports = { sampleBallsChain, ballStep, linkedStep, usesLinkedBalls };
