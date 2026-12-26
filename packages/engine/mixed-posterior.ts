'use strict';

// §06 Posterior construction uses the product of the component references.
// A discrete coordinate contributes a sum of masses, never a real Jacobian.
const { MAX_ATOMS } = require('./linear-gaussian.ts');
const { logSumExp, multinomialResample } = require('./empirical.ts');
const rng = require('./rng.ts');

type Site = { lo: number; hi: number; labels?: number[]; name: string };
type Point = Record<string, number>;
type Random = () => number;

/** Use the engine's exact marginalisation budget for the whole Cartesian
 * product. The output columns stay in their original order in either case. */
function countingPlan(latents: any[]) {
  const sites: Site[] = [];
  let size = 1;
  for (const l of latents) {
    if (l.support.kind !== 'integer') continue;
    const { lo, hi } = l.support;
    if (lo > hi) throw Error(`The integer support of '${l.name}' is empty.`);
    const scalar = l.shape.kind === 'scalar';
    for (let i = 0; i < (scalar ? 1 : l.shape.dims[0]); i++) {
      sites.push({ lo, hi, labels: l.support.labels, name: scalar ? l.name : `${l.name}[${i}]` });
      size *= hi - lo + 1;
    }
  }
  if (!sites.length) return null;
  const atoms: Point[] = [];
  if (size <= MAX_ATOMS) {
    for (let i = 0; i < size; i++) {
      const row: Point = {};
      let index = i;
      for (const { name, lo, hi, labels } of sites) {
        const n = hi - lo + 1;
        row[name] = labels ? labels[index % n] : lo + index % n;
        index = Math.floor(index / n);
      }
      atoms.push(row);
    }
  }
  return { sites, atoms };
}

/** For a large or infinite product, lift each integer k to [k,k+1).
 * Each cell has unit volume, so integrating its constant density gives
 * exactly the original mass. The fractional part is private to the kernel.
 * Prior initialisation must be uniform within each occupied cell for SMC. */
function integerTransform({ lo, hi, labels }: Omit<Site, 'name'>, importance: boolean) {
  // AMIS retains even zero-weight proposals. Use its usual chart so
  // a Gaussian proposal cannot emit negative counts or invalid categories.
  const support = !importance || !Number.isFinite(lo) ? { kind: 'real' }
    : Number.isFinite(hi) ? { kind: 'interval', a: lo, b: hi + 1 }
    : { kind: 'greaterThan', lo };
  const t = require('./transforms.ts').transformFor(support);
  return {
    constrain(y: number) {
      const i = importance ? Math.min(hi, Math.floor(t.constrain(y))) : Math.floor(y);
      return labels ? labels[i] : i;
    },
    unconstrain(k: number, random?: Random) {
      const i = labels ? labels.indexOf(k) : k;
      if (labels && i < 0) throw Error('A prior draw lies outside the discrete support.');
      return t.unconstrain(i + (random ? random() : 0.5));
    },
    logDetJ: t.logDetJ,
  };
}

function integerMove(sites: Site[], offsets: number[]) {
  function inside(y: Float64Array) {
    return offsets.every((i, j) => y[i] >= sites[j].lo && y[i] < sites[j].hi + 1);
  }
  // Random-scan Metropolis within Gibbs. Each proposal is symmetric, including
  // at the boundary: reject out-of-range moves rather than clipping them.
  // Local steps explore a count distribution. Occasional longer jumps can
  // cross gaps, and a uniform proposal can reach any finite category.
  function propose(y: Float64Array, random: Random) {
    const j = Math.floor(random() * offsets.length);
    const i = offsets[j], { lo, hi } = sites[j];
    const next = y.slice();
    let k = Math.floor(y[i]);
    if (Number.isFinite(lo) && Number.isFinite(hi) && random() < 0.5) k = lo + Math.floor(random() * (hi - lo + 1));
    else {
      const step = Math.floor(1 / (1 - random()));
      k += random() < 0.5 ? -step : step;
    }
    next[i] = k + random();
    return next;
  }
  return { inside, propose };
}

/** Sum the joint, including the conditional prior of every discrete site.
 * SMC starts from the continuous marginal of the prior. Its likelihood
 * is therefore the ratio of the two marginal densities. */
function collapsedPosterior(atoms: Point[], toPoint: (flat: Point) => any, scorer: any, dim: number) {
  function scores(flat: Point, split: boolean) {
    const joint = new Float64Array(atoms.length);
    const prior = split ? new Float64Array(atoms.length) : null;
    for (let i = 0; i < atoms.length; i++) {
      const point = toPoint(Object.assign(flat, atoms[i]));
      if (prior) {
        const p = scorer.priorOf(point);
        prior[i] = p;
        joint[i] = p === -Infinity ? -Infinity : p + scorer.likOf(point);
      } else joint[i] = scorer.logPi(point);
    }
    return { joint, logMass: logSumExp(joint), logPrior: prior && logSumExp(prior) };
  }
  // With no continuous coordinates, all draws use one exact probability table.
  const table = dim ? null : scores({}, true);
  function score(flat: Point, split: boolean) {
    return table ?? scores(flat, split);
  }
  function draw(flat: Point, random: Random, zeroWeight = false) {
    // A retained zero-weight proposal has no conditional. Do not retry
    // a parameter-domain error rejected during proposal scoring.
    if (zeroWeight) return Object.assign(flat, atoms[0]);
    const { joint, logMass } = score(flat, false);
    if (!Number.isFinite(logMass)) {
      throw Error('The discrete posterior has no finite positive mass.');
    }
    const index = multinomialResample(joint, 1, random)[0];
    return Object.assign(flat, atoms[index]);
  }
  return { score, draw };
}

/** Use a separate Philox stream for conditional draws after population
 * sampling, independent of both proposals and resampling. */
function conditionalRandom(seed: number) {
  const [a, b] = rng.foldIn(rng.keyFromSeed(seed), 0x64697363);
  return require('./sampler.ts').makePhiloxPrngAdapter(rng.stateFromKey(a, b));
}

module.exports = { countingPlan, integerTransform, integerMove, collapsedPosterior, conditionalRandom };
