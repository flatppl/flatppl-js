'use strict';

// Catalogs of known FlatPPL names: constants, sets, functions, distributions,
// special operations, and measure algebra operations.

// Predefined constants (scalar values). `true`/`false` are handled by
// the parser as BoolLiteral AST nodes (variant-aware: `true`/`false`
// in FlatPPL/FlatPPJ; `True`/`False` in FlatPPY), so they don't sit
// in CONSTANTS — keeping them out also means a FlatPPY source that
// types bare `true` gets the right "Undefined variable" hint rather
// than being silently classified as a ConstantRef.
const CONSTANTS = new Set([
  'pi', 'inf', 'im',
]);

// Spellings of boolean literals across all variants — useful as a
// "would this name spell a boolean somewhere" check. The parser
// decides which spelling is active for a given variant.
const BOOL_LITERALS = new Set(['true', 'false', 'True', 'False']);

// Predefined sets
const SETS = new Set([
  'reals', 'posreals', 'nonnegreals', 'unitinterval',
  'posintegers', 'nonnegintegers', 'integers',
  'booleans', 'complexes',
  'rngstates', 'anything',
  // Axis selector keywords (spec §05 reserved words; surface forms
  // `:` and `!` lower to these). `all` selects an entire axis; `only`
  // selects the unique element of a length-1 axis.
  'all', 'only',
]);

// Set constructors (callables that build sets)
const SET_CONSTRUCTORS = new Set([
  'interval', 'cartprod', 'cartpow', 'stdsimplex', 'ordered', 'zerosum',
]);

// Reserved names (not bindable as ordinary names)
const RESERVED_NAMES = new Set([
  'self', 'base',
]);

// Reserved binding names with special meaning at the module level
const SPECIAL_BINDINGS = new Set([
  'flatppl_compat',
]);

const DERIVATIVE_PRODUCTS = ['gradient', 'jvp', 'vjp'];
const TANGENT_FUNCTIONS = ['tangent', 'cotangent', 'untangent', 'tangentset', 'cotangentset'];
const DERIVATIVE_OPERATIONS = new Set([...DERIVATIVE_PRODUCTS, ...TANGENT_FUNCTIONS]);

// Special operations — not ordinary function calls, have custom syntax rules
const SPECIAL_OPERATIONS = new Set([
  // Variates and reification
  'draw', 'lawof', 'functionof', 'kernelof', 'fn',
  ...DERIVATIVE_PRODUCTS,
  // Inputs
  'elementof', 'external', 'valueset',
  // Module operations. `load_data` is NOT here — see BUILTIN_FUNCTIONS.
  'load_module', 'standard_module',
  // Higher-order
  'broadcast', 'broadcasted', 'reduce', 'scan',
  // Multi-axis aggregation (spec §04 §sec:aggregate): three distinguished
  // inputs (reduction function, output_axes array, expr). Not an ordinary
  // function — the second arg contains symbolic axis labels and the third
  // contains expressions that bind those labels lexically. Its own
  // derivation kind in derivations.ts; materialiser dispatches via a
  // pattern table with a general nested-loop interpreter as fallback.
  'aggregate',
  // Metric-aware Einstein summation (spec §04 §sec:metricsum): metric +
  // variance-marked output axes + body expression. Surface shorthand
  // `metric: result[output_indices] := expr` desugars to a metricsum
  // call in the parser. The lift pass rewrites every metricsum() call
  // to `aggregate(sum, ...)` with metric / inv(metric) factor
  // insertions; nothing downstream of lift sees `metricsum` directly.
  'metricsum',
  // Engine-internal runtime guard emitted by lift.inlineMetricsumLift
  // to validate the metric argument is approximately symmetric (spec
  // §sec:metricsum requires symmetric metrics). Validating passthrough:
  // returns its input unchanged on success, throws a metricsum-
  // attributed error on failure. Not user-facing — the leading
  // underscore signals it's a private engine-internal built-in.
  '_ms_check_symmetric',
  // Function composition / annotation
  'fchain', 'bijection',
  // Tuple/record/table constructors with structural meaning
  'record', 'table', 'tuple', 'vector', 'fixed',
  // Engine-internal: tuple_get(tuple_expr, slot_lit) — projects the
  // i-th element of a tuple-typed expression. Emitted by the analyzer's
  // multi-LHS rewriter (`a, b = rand(m, s)` → each name becomes a
  // tuple_get call) and never appears in user source. Listed here so
  // the lowerer treats it as a built-in op rather than routing through
  // the user-defined-function path.
  'tuple_get',
]);

// Built-in functions (with defined argument order — positional calling allowed)
const BUILTIN_FUNCTIONS = new Set([
  ...TANGENT_FUNCTIONS,
  'checked',
  // Identity
  'identity',
  // Array/table generation
  'array', 'fill', 'zeros', 'ones', 'eye', 'onehot',
  'linspace', 'extlinspace',
  // Data loading (spec §07 "Data loading"). An ORDINARY builtin with two named
  // inputs, source and valueset, so both call spellings are legal. It sat in
  // SPECIAL_OPERATIONS until spec PR flatppl/flatppl-design#110 deleted the §04
  // "Calling conventions" bullet that declared it one distinguished input plus
  // variadic named inputs — it has no template, no binding scope and no variadic
  // part, so that classification was wrong.
  'load_data',
  // Access and reshaping. `get` is FlatPPL/FlatPPJ's 1-based
  // indexing op; `get0` is FlatPPY's 0-based variant emitted by
  // the parser when xs[i] is lowered under the FlatPPY surface.
  // Semantically `get0(xs, i)` ≡ `get(xs, i + 1)`.
  'get', 'get0', 'scatter', 'scatter0', 'cat', 'rowstack', 'colstack', 'partition', 'reverse', 'addaxes', 'relabel',
  // Reshaping additions (spec §07)
  'tile', 'splitblocks', 'joinblocks',
  // Scalar restrictions/constructors
  'boolean', 'integer', 'real', 'complex', 'string', 'imag',
  // Elementary math
  'exp', 'log', 'log2', 'log10', 'log1p', 'expm1', 'log1mexp', 'softplus', 'logaddexp',
  'pow', 'sqrt', 'abs', 'abs2',
  'sin', 'cos', 'tan',
  'asin', 'acos', 'atan', 'atan2',
  'sinh', 'cosh', 'tanh',
  'asinh', 'acosh', 'atanh',
  'min', 'max', 'floor', 'ceil', 'round',
  'div', 'mod',
  'conj', 'cis',
  'gamma', 'loggamma',
  'logit', 'invlogit', 'probit', 'invprobit',
  // Operator-equivalent functions
  'add', 'sub', 'mul', 'divide', 'neg',
  'equal', 'unequal', 'lt', 'le', 'gt', 'ge', 'in',
  // Predicates
  'isfinite', 'isinf', 'isnan', 'iszero',
  // Linear algebra
  'transpose', 'adjoint', 'det', 'logabsdet', 'inv', 'trace',
  'linsolve', 'qr', 'lower_cholesky',
  'row_gram', 'col_gram', 'self_outer', 'cross', 'diagmat',
  'quadform',
  // Diagonal extract / block-matrix constructors (spec §07)
  'diag', 'blockdiagmat', 'bandedmat',
  // Signal-processing 1-D ops (spec §07)
  'conv', 'crosscorr',
  // Reductions
  'sum', 'mean', 'var', 'std', 'prod', 'maximum', 'minimum', 'lengthof', 'sizeof',
  // Order statistics (spec §07). `median` is order-invariant and joins
  // the aggregate / table reductions; `quantile(xs, p)` is two-argument
  // and joins neither.
  'median', 'quantile',
  // Axis-index helpers (spec §07). `indicesof(x)` returns 1-based
  // axis indices; `indicesof0(x)` is the 0-based variant. Vector
  // input → integer vector; multi-axis array → tuple of per-axis
  // index vectors; table → row indices.
  'indicesof', 'indicesof0',
  'cumsum', 'cumprod', 'cummax', 'cummin',
  // Norms and normalization
  'l1norm', 'l2norm', 'linfnorm', 'l1unit', 'l2unit',
  'logsumexp', 'softmax', 'logsoftmax',
  // Logic and conditionals
  'land', 'lor', 'lnot', 'lxor', 'ifelse',
  // Boolean reductions (spec §07): the lor- and land-reduction of a
  // boolean array. Named lany / lall because bare `all` collides with
  // the axis-slicing keyword.
  'lany', 'lall',
  // Membership and filtering
  'filter', 'selectbins',
  // Binning
  'bincounts',
  // Approximation functions
  'polynomial', 'bernstein', 'stepwise',
  // Random value generation
  'rngstate', 'rnginit', 'rand',
  // FlatPDL measure-eval primitives (spec §07 §sec:measure-eval-prims).
  // Per-kernel log-density, sampling, and canonical transports to/from
  // the standard uniform / standard normal references.
  'builtin_logdensityof',
  'builtin_sample',
  'builtin_touniform', 'builtin_fromuniform',
  'builtin_tonormal',  'builtin_fromnormal',
]);

// Built-in distribution constructors (kernels)
const DISTRIBUTIONS = new Set([
  // Continuous
  'Uniform', 'Normal', 'GeneralizedNormal', 'Cauchy', 'StudentT',
  'Logistic', 'LogNormal', 'Exponential', 'Gamma', 'Weibull', 'Rayleigh',
  'Pareto', 'InverseGamma', 'Beta', 'ChiSquared', 'VonMises', 'Laplace',
  // Discrete
  'Bernoulli', 'Categorical', 'Categorical0', 'Binomial', 'Poisson',
  'Geometric', 'NegativeBinomial', 'NegativeBinomial2',
  // Multivariate
  'MvNormal', 'Wishart', 'InverseWishart',
  'LKJ', 'LKJCholesky', 'Dirichlet', 'Multinomial',
  // Composite
  'PoissonProcess', 'BinnedPoissonProcess',
  // Fundamental measures
  'Dirac', 'Lebesgue', 'Counting',
]);

// Kernel TAGS a FlatPDL `builtin_*` primitive may name, which is a wider set
// than `DISTRIBUTIONS` — that one is the §08 base namespace, the names a
// FlatPPL SOURCE may write unqualified.
//
// A determinised module names its kernel by the bare constructor symbol, and
// for a §09 standard-module member (`hep.CrystalBall(m0 = …)`) that symbol is
// the member name with the module qualification already discharged. The tag is
// therefore not a source-level name, and §09 "Standard modules" gives a member
// no unqualified spelling: `CrystalBall(...)` written directly in FlatPPL is an
// undefined variable, and must stay one. That is why the §09 names live HERE
// and not in `DISTRIBUTIONS` — which also feeds `ALL_KNOWN` and the analyzer's
// bare-name resolution.
//
// The §09 densities themselves are REGISTRY-resident (`sampler-registry.ts`),
// not in `standard-modules.ts`, so `builtinLogdensityof` already resolves every
// name below. `test/flatpdl-kernel-tags.test.ts` pins that this set covers the
// whole REGISTRY plus `DISTRIBUTIONS`, so a newly registered density cannot
// evaluate while still failing to lower.
// §09 `particle-physics` (spec §09 "Distributions").
const PARTICLE_PHYSICS_PARAMS = {
  CrystalBall: ['m0', 'sigma', 'alpha', 'n'],
  DoubleSidedCrystalBall: ['m0', 'sigmaL', 'sigmaR', 'alphaL', 'alphaR', 'nL', 'nR'],
  Argus: ['resonance', 'slope', 'power'],
  RelativisticBreitWigner: ['mean', 'width'],
  Voigtian: ['mean', 'width', 'sigma'],
  Landau: ['loc', 'scale'],
  BifurcatedNormal: ['mean', 'sigmaL', 'sigmaR'],
  ContinuedPoisson: ['rate'],
};
const PARTICLE_PHYSICS_DISTRIBUTIONS: ReadonlySet<string> = new Set(Object.keys(PARTICLE_PHYSICS_PARAMS));
const REGRESSION_DISTRIBUTIONS: ReadonlySet<string> = require('./regression.ts').NAMES;
const FLATPDL_KERNEL_TAGS = new Set([...DISTRIBUTIONS, ...PARTICLE_PHYSICS_DISTRIBUTIONS, ...REGRESSION_DISTRIBUTIONS]);

// Measure algebra operations
const MEASURE_OPS = new Set([
  // Reweighting
  'weighted', 'logweighted', 'bayesupdate',
  // Normalization and mass
  'normalize', 'totalmass', 'tilt',
  // Composition
  'superpose', 'joint', 'iid', 'kchain', 'jointchain', 'markovchain', 'kscan',
  // Direct weighted superposition (spec §06 `ksuperpose`). Expanded in the
  // analyzer to `superpose(weighted(w[i], K(θᵢ)), …)` before derivation
  // classification, so — like `restrict` and `locscale` — it carries no
  // derivation kind of its own; listed here only to be a known name.
  'ksuperpose',
  // Restriction and transformation
  'truncate', 'pushfwd',
  // Affine pushforward sugar (spec §06 "locscale"). Expanded in the
  // analyzer to `pushfwd(<affine bijection>, m)` before classification,
  // so — like `restrict` — it carries no derivation kind of its own;
  // listed here only to be a known name.
  'locscale',
  // Likelihoods
  'likelihoodof', 'joint_likelihood',
  'densityof', 'logdensityof',
  // Disintegration
  'disintegrate',
  // Measure restriction (spec §06; lowers in the analyzer to
  // disintegrate + bayesupdate + likelihoodof, so no derivation kind
  // of its own).
  'restrict',
]);

// Built-in callables that produce a measure-typed value. Used to decide
// whether `functionof(expr, ...)` reifies a function (value expr) or a
// kernel (measure expr), and IR-side whether a binding/node is measure-
// typed (classifyJointchain components, isMeasureBinding, clm._isMeasureNode).
// `lawof` belongs here: `lawof(x)` reifies the law of a variate — a measure
// (audit Phase 9: its absence made `jointchain(<disintegrate-prior>, …)`
// unclassifiable, since the destructured prior's IR head is `lawof`).
// NB: `totalmass`, `densityof`, `logdensityof`, `likelihoodof`,
// `joint_likelihood`, and `disintegrate` are excluded —
// they return scalars, density functions, or tuples, not measures.
//
// CO-MAINTENANCE NOTE: any measure-producing op added to MEASURE_OPS above
// must also appear here. lift.ts `inlineRelabel` calls `isMeasureLikeArg`,
// which gates on MEASURE_PRODUCING, to decide whether `relabel(<op>(...), [...])`
// stays as a `relabel` node (measure-relabel, correct — density walkers peel it)
// or is rewritten to a `record` (scalar-relabel). Omitting an op here silently
// converts a measure-relabel into a record and reintroduces the runtime bug
// that the iid-accepts-relabel fix was designed to close.
const MEASURE_PRODUCING = new Set([
  ...DISTRIBUTIONS,
  'lawof',
  'weighted', 'logweighted', 'bayesupdate', 'normalize', 'tilt',
  'superpose', 'ksuperpose', 'joint', 'iid', 'kchain', 'jointchain', 'markovchain', 'kscan',
  'truncate', 'pushfwd',
]);

// All known names (union of everything that is a built-in callable, set, or constant)
const ALL_KNOWN = new Set([
  ...CONSTANTS, ...SETS, ...SET_CONSTRUCTORS,
  ...SPECIAL_OPERATIONS, ...BUILTIN_FUNCTIONS, ...DISTRIBUTIONS, ...MEASURE_OPS,
  ...RESERVED_NAMES, ...SPECIAL_BINDINGS,
]);

function isKnownName(name: string) {
  return ALL_KNOWN.has(name);
}

function isConstant(name: string) {
  return CONSTANTS.has(name);
}

function isBoolLiteral(name: string) {
  return BOOL_LITERALS.has(name);
}

function isSet(name: string) {
  return SETS.has(name);
}

function isSpecialOperation(name: string) {
  return SPECIAL_OPERATIONS.has(name);
}

function isReserved(name: string) {
  return RESERVED_NAMES.has(name);
}

module.exports = {
  CONSTANTS, BOOL_LITERALS, SETS, SET_CONSTRUCTORS,
  RESERVED_NAMES, SPECIAL_BINDINGS, SPECIAL_OPERATIONS,
  DERIVATIVE_OPERATIONS,
  BUILTIN_FUNCTIONS, DISTRIBUTIONS, FLATPDL_KERNEL_TAGS, PARTICLE_PHYSICS_DISTRIBUTIONS, PARTICLE_PHYSICS_PARAMS, REGRESSION_DISTRIBUTIONS,
  MEASURE_OPS, MEASURE_PRODUCING, ALL_KNOWN,
  isKnownName, isConstant, isBoolLiteral, isSet, isSpecialOperation, isReserved,
};
