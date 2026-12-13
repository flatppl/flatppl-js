'use strict';

const { systematicResample, importanceSamplingQuality } = require('./empirical.ts');

/** A single fitted proposal, scored in exactly the same chart as the target.
 * Resample whole points so all fields and generated quantities stay aligned. */
function importanceResample(samples: Float64Array[], logProposal: Float64Array,
  score: (x: Float64Array) => number, random: () => number, retainDraws = false) {
  let anchor: number | undefined;
  const logWeights = logProposal.map((logQ, i) => {
    const value = score(samples[i]);
    if (value === -Infinity) return -Infinity;
    if (!Number.isFinite(value) || !Number.isFinite(logQ)) throw new Error('Nonfinite importance ratio.');
    anchor ??= value;
    return value - anchor - logQ;
  });
  const indices = retainDraws ? null : systematicResample(logWeights, samples.length, random);
  const { ess, wmax } = importanceSamplingQuality({ samples, logWeights }, samples[0].length);
  return {
    draws: indices ? Array.from(indices, (i: number) => samples[i]) : samples,
    logWeights: retainDraws ? logWeights : undefined,
    diagnostics: { importanceEss: ess, maxWeight: wmax },
  };
}

module.exports = { importanceResample };
