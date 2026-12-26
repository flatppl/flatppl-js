// The viewer's samplerDefaults includes inactive controls and omits optional
// ones. Match the controls for each method in viewer/src/render-controls.ts.
const chain = ['draws', 'chains', 'warmup'];
const walk = [...chain, 'proposalScale', 'proposalAcceptance', 'proposalCovariance'];
const ensemble = ['draws', 'walkers', 'warmup'];
const gradient = [...chain, 'initPositions', 'metric', 'inverseMetric'];
const hamiltonian = [...gradient, 'targetAcceptance', 'stepSize', 'maxEnergyError'];
const fit = ['draws', 'initPositions', 'maxIterations'];
const variational = [
  'draws', 'initPositions', 'importance', 'mgviSteps', 'meanTolerance', 'residualPairs', 'meanSteps',
  'solver', 'cgTolerance', 'cgSteps',
];
const controls: Record<string, string[]> = {
  is: ['draws'],
  mh: walk,
  ram: walk,
  slice: chain,
  emcee: ensemble,
  demcz: ensemble,
  'elliptical-slice-sampler': [...chain, 'essMaxShrink', 'essMean', 'essCovariance'],
  nuts: [...hamiltonian, 'integrator', 'maxTreeDepth'],
  mala: hamiltonian,
  balls: [...gradient, 'candidates', 'radius'],
  mclmc: [...chain, 'initPositions', 'mclmcIntegrator', 'mclmcMetric', 'mclmcStep', 'momentumDecay', 'energyErrorTarget'],
  amis: ['amisIters', 'amisSamples'],
  smc: ['smcParticles', 'smcSteps', 'smcCESS', 'smcResampling'],
  nested: ['nLive', 'dlogz', 'regionMetric'],
  laplace: fit,
  'nested-laplace': [...fit, 'laplaceAxis'],
  inla: [...fit, 'inlaCurvature'],
  pathfinder: [...fit, 'historySize', 'elboDraws', 'importance'],
  mgvi: [...variational, 'mgviMetric'],
  geovi: [...variational, 'linearFallback'],
  svgd: ['particles', 'iterations', 'svgdStep', 'bandwidth', 'svgdPaths', 'noise'],
};

export function mergeSettings(
  backend: string,
  defaults: Record<string, unknown>,
  saved: Record<string, unknown>,
  overrides: Record<string, unknown>
) {
  const settings = { ...saved, ...overrides };
  for (const [key, value] of Object.entries(settings)) {
    if (key === 'seed' || controls[backend].includes(key)) continue;
    if (backend !== 'is' && (key === 'rootSeed' || key === 'sampleCount')) continue;
    // Browser recipes store the complete defaults, even for hidden fields.
    if (key !== 'backend' && !Object.hasOwn(overrides, key) && Object.hasOwn(defaults, key) && defaults[key] === value)
      continue;
    throw Error('Unknown setting for ' + backend + ': ' + key);
  }
  return { ...defaults, ...settings, backend };
}
