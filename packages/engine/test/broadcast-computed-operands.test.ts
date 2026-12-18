'use strict';

// A broadcast operand may be an array literal with computed entries (§04).
// Each expected value comes from the same draws through the closed form.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { ctxFor } = require('./_ctx-factory.ts');

const N = 64;
const PRELUDE = 'f(t) = 2.0*t\nh(a, b) = a*b\nx ~ Normal(0.0,1.0)\ny ~ Normal(0.0,1.0)\n';

async function values(ctx: any, name: string) {
  return (await ctx.getMeasure(name)).value;
}

function rows(value: any, count: number): number[][] {
  const width = value.data.length / count;
  return Array.from({ length: count }, (_, i) => Array.from(value.data.slice(i * width, (i + 1) * width)));
}

const OPERANDS: [string, (x: number, y: number) => number[]][] = [
  ['v = f.([x, x+1.0])', x => [2 * x, 2 * x + 2]],
  ['v = fn(_ * 2.0).([x, x+1.0])', x => [2 * x, 2 * x + 2]],
  ['v = f.(t=[x, x+1.0])', x => [2 * x, 2 * x + 2]],
  ['v = broadcast(f, t=[x, x+1.0])', x => [2 * x, 2 * x + 2]],
  ['v = h.([x, x+1.0], 2.0)', x => [2 * x, 2 * x + 2]],
  ['v = h.(a=[x, x+1.0], b=2.0)', x => [2 * x, 2 * x + 2]],
  ['v = h.([x, x+1.0], b=2.0)', x => [2 * x, 2 * x + 2]],
  ['v = h.([x, x+1.0], [y, y+1.0])', (x, y) => [x * y, (x + 1) * (y + 1)]],
  ['v = [x, x+1.0] ./ 2.0', x => [x / 2, (x + 1) / 2]],
  ['v = f.(t=([x, x+1.0] ./ 2.0))', x => [x, x + 1]],
  ['g = fn(f.(t=[_, _ + 1.0]))\nv = g(x, x)', x => [2 * x, 2 * x + 2]],
  ['k(s) = f.([s, s+1.0])\nv = k(x)', x => [2 * x, 2 * x + 2]],
];

for (const [source, expected] of OPERANDS) {
  test(`computed broadcast operand: ${source.replace(/\n/g, '; ')}`, async () => {
    const { ctx } = ctxFor(PRELUDE + source + '\n', N);
    const x = (await values(ctx, 'x')).data, y = (await values(ctx, 'y')).data;
    const v = await values(ctx, 'v');
    assert.deepEqual(Array.from(v.shape), [N, 2]);
    rows(v, N).forEach((row, i) => {
      const want = expected(x[i], y[i]);
      row.forEach((got, k) => assert.ok(Math.abs(got - want[k]) <= 1e-12, `${source} row ${i}: ${got} vs ${want[k]}`));
    });
  });
}

for (const source of ['w ~ Normal.([x, x+1.0], 0.000001)', 'w ~ Normal.(mu=[x, x+1.0], sigma=0.000001)']) {
  test(`kernel broadcast over a computed mean: ${source}`, async () => {
    const { ctx } = ctxFor(PRELUDE + source + '\n', N);
    const x = (await values(ctx, 'x')).data;
    rows(await values(ctx, 'w'), N).forEach((row, i) => {
      // Six standard deviations of the kernel.
      assert.ok(Math.abs(row[0] - x[i]) < 6e-6 && Math.abs(row[1] - (x[i] + 1)) < 6e-6, `row ${i}: ${row}`);
    });
  });
}

test('an array of draws keeps its joint derivation', async () => {
  const { ctx } = ctxFor(PRELUDE + 'v = f.([x, y])\nld = logdensityof(lawof(record(v=[x, y])), record(v=[0.3, -0.2]))\n', N);
  const operand = ctx.derivations.v.ir.args[1].name;
  assert.equal(ctx.derivations.v.kind, 'evaluate');
  assert.equal(ctx.derivations[operand].kind, 'tuple');
  // log N(0.3; 0, 1) + log N(-0.2; 0, 1) = -log(2π) - (0.09 + 0.04)/2.
  const want = -Math.log(2 * Math.PI) - 0.065;
  for (const got of (await values(ctx, 'ld')).data) assert.ok(Math.abs(got - want) < 1e-12, `${got} vs ${want}`);
});

test('a rank-2 computed operand still has no derivation', async () => {
  const { ctx } = ctxFor(PRELUDE + 'v = f.([[x, x+1.0], [x, x]])\n', N);
  await assert.rejects(() => ctx.getMeasure('v'), /no derivation for 'v'/);
});

// Radiative Z line shape at three scan energies, reduced from the ALEPH
// light-neutrino example. Per energy E with s = E², β = (2α/π)(log(s/mₑ²) − 1),
// x_j = u_j^(1/β) on 64 midpoints u_j, the prediction is the mean over j of
//   [1 + δ_V(β) + H(x_j, β) x_j / (β u_j)] · σ_Born(s(1 − x_j); m, Γ),
// σ_Born(s) = 12π c Γ_ℓ Γ_h / m² · s / ((s − m²)² + (sΓ/m)²), m = 91, Γ = Γ_h + 3Γ_ℓ + 3Γ_ν.
// Values computed in double precision from this formula outside the engine.
const LINE_SHAPE = `alpha = 1.0 / 137.035999
electron_mass_gev = 0.00051099895
charged_lepton_width_gev = 0.0835
neutrino_width_gev = 0.1665
hadronic_width_gev = 1.737
gev_inverse_squared_to_nb = 389379.3656
nodes = linspace(0.5 / 64.0, 63.5 / 64.0, 64)
beta_isr(s) = (2.0 * alpha / pi) * (log(s / electron_mass_gev ^ 2) - 1.0)
virtual_correction(beta) = 0.75 * beta + (alpha / pi) * (pi ^ 2 / 3.0 - 0.5) +
  beta ^ 2 * (9.0 / 32.0 - pi ^ 2 / 12.0)
hard_radiator(x, beta) = -beta * (1.0 - x / 2.0) + (beta ^ 2 / 8.0) *
  (-4.0 * (2.0 - x) * log(x) - (1.0 + 3.0 * (1.0 - x) ^ 2) * log1p(-x) / x - 6.0 + x)
quadrature_weight(u, x, beta) = 1.0 + virtual_correction(beta) + hard_radiator(x, beta) * x / (beta * u)
born_cross_section(s, mass, width) = (gev_inverse_squared_to_nb * 12.0 * pi *
  charged_lepton_width_gev * hadronic_width_gev / mass ^ 2) .* s ./
  ((s .- mass ^ 2) .^ 2 .+ (s .* (width / mass)) .^ 2)
folded_cross_section(s, beta, x, mass, width) = mean(
  quadrature_weight.(nodes, x, beta) .* born_cross_section(s .* (1.0 .- x), mass, width),
)
radiative_cross_section(s, beta, mass, width) = folded_cross_section(s, beta, nodes .^ (1.0 / beta), mass, width)
predict_at(s, mass, width) = radiative_cross_section(s, beta_isr(s), mass, width)
mass_offset_gev ~ Dirac(1.0)
light_neutrinos ~ Dirac(3.0)
luminosity_scale ~ LogNormal(0.0, 0.02)
z_mass_gev = 90.0 + mass_offset_gev
z_width_gev = hadronic_width_gev + 3.0 * charged_lepton_width_gev + light_neutrinos * neutrino_width_gev
expected_cross_section = luminosity_scale .* [
  predict_at(89.263 ^ 2, z_mass_gev, z_width_gev),
  predict_at(91.020 ^ 2, z_mass_gev, z_width_gev),
  predict_at(93.264 ^ 2, z_mass_gev, z_width_gev),
]
`;
const LINE_SHAPE_NB = [10.026792781109005, 30.572095931499877, 11.175371806546575];

test('a line shape scaled by a sampled luminosity', async () => {
  const { ctx } = ctxFor(LINE_SHAPE, 8);
  const scale = (await values(ctx, 'luminosity_scale')).data;
  rows(await values(ctx, 'expected_cross_section'), 8).forEach((row, i) => {
    row.forEach((got, k) => {
      const want = scale[i] * LINE_SHAPE_NB[k];
      assert.ok(Math.abs(got - want) <= 1e-12 * want, `row ${i} energy ${k}: ${got} vs ${want}`);
    });
  });
});

// Brightness modes reduced from the Event Horizon Telescope ring example. For
// each pair (a, b) of mode coordinates, s(a, b) = −expm1(−r²/2) / (2r) with
// r² = a² + b², and each coordinate is scaled by its pair's s.
const MODES = `mode_center = [-1.082, 0.236, 0.710, 0.078, -0.532, -0.938]
mode_coordinates = mode_center .+ 0.4 .* mode_offset
mode_scale(x, y) = 0.5 * (-expm1(-0.5 * (x^2 + y^2))) / sqrt(max(x^2 + y^2, 1e-40))
mode1_scale = mode_scale(mode_coordinates[1], mode_coordinates[2])
mode2_scale = mode_scale(mode_coordinates[3], mode_coordinates[4])
mode3_scale = mode_scale(mode_coordinates[5], mode_coordinates[6])
brightness_modes = mode_coordinates .* [mode1_scale, mode1_scale, mode2_scale, mode2_scale, mode3_scale, mode3_scale]
`;
const CENTER = [-1.082, 0.236, 0.710, 0.078, -0.532, -0.938];

function modes(c: number[]) {
  const s = (a: number, b: number) => 0.5 * -Math.expm1(-0.5 * (a * a + b * b)) / Math.sqrt(a * a + b * b);
  const pair = [s(c[0], c[1]), s(c[2], c[3]), s(c[4], c[5])];
  return c.map((v, i) => v * pair[Math.floor(i / 2)]);
}

test('brightness modes at the mode centre', async () => {
  const { ctx } = ctxFor('mode_offset ~ iid(Dirac(0.0), 6)\n' + MODES, 4);
  // Computed in double precision from the formula above at the centre.
  const want = [-0.2239305015183331, 0.04884251234595805, 0.11190413346047785,
    0.012293693535094751, -0.10875780119335075, -0.1917571757882763];
  for (const row of rows(await values(ctx, 'brightness_modes'), 4)) {
    row.forEach((got, k) => assert.ok(Math.abs(got - want[k]) <= 1e-15, `mode ${k}: ${got} vs ${want[k]}`));
  }
});

test('brightness modes follow sampled offsets', async () => {
  const { ctx } = ctxFor('mode_offset ~ iid(Normal(0.0, 1.0), 6)\n' + MODES, N);
  const offsets = rows(await values(ctx, 'mode_offset'), N);
  rows(await values(ctx, 'brightness_modes'), N).forEach((row, i) => {
    const want = modes(CENTER.map((c, k) => c + 0.4 * offsets[i][k]));
    row.forEach((got, k) => assert.ok(Math.abs(got - want[k]) <= 1e-14, `row ${i} mode ${k}: ${got} vs ${want[k]}`));
  });
});
