// An identity weight or lawof(draw(M)) preserves the law at every depth.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { makeMatCtx } = require('./_materialise-helpers.ts');
const { orchestrator } = require('../index.ts');

const wrap = (m: string, k: number) => 'weighted(1.0,'.repeat(k) + m + ')'.repeat(k);
const normal = 'Normal(0.0,1.0)';
const logPhi = (x: number) => -(Math.log(2 * Math.PI) + x * x) / 2;

async function score(src: string) {
  const { ctx } = makeMatCtx(src, { sampleCount: 4 });
  return (await ctx.getMeasure('s')).value.data[0];
}

async function check(src: string, expected: number) {
  const actual = await score(src);
  assert.ok(Math.abs(actual - expected) < 1e-12, `${actual} vs ${expected}`);
}

test('named bijections annotate the forward map once at any depth', async () => {
  const links = Array.from({ length: 1000 }, (_, i) => 'b'+(i+1)+'=bijection(b'+i+',f,g)');
  for (const n of [650, 1000]) {
    const source = ['f=fn(neg(_))', 'g=fn(0.0*sum(_))', 'b0=f', ...links.slice(0, n),
      's=logdensityof(pushfwd(b'+n+',iid(Normal(1.0,1.0),2)),[0.3,0.3])'];
    await check(source.join('\n'), 2 * logPhi(-1.3));
  }
  // Nested annotations neither repeat nor discard a nonzero log-volume.
  await check('f=fn(2.0*_)\ni=fn(_/2.0)\nb=bijection(f,i,log(2.0))\n'
    + 'c=bijection(b,i,log(2.0))\ns=logdensityof(pushfwd(c,Normal(0.0,1.0)),1.0)',
    logPhi(0.5) - Math.log(2));
});

test('named lawof and draw links preserve an exact selector marginal', async () => {
  const links = Array.from({ length: 1000 }, (_, i) => 'm'+(i+1)+'=lawof(draw(m'+i+'))');
  const source = ['m0=Bernoulli(0.5)', ...links, 'i~m1000',
    'x~ifelse(i,Normal(0.0,1.0),Normal(1.0,1.0))', 's=logdensityof(lawof(x),0.3)'];
  await check(source.join('\n'), Math.log((Math.exp(logPhi(0.3)) + Math.exp(logPhi(0.7))) / 2));
});

test('a map keeps the marginal of its input law', async () => {
  const model = 'r~Uniform(interval(0.5,1.0))\nz~Uniform(interval(r,r+1.0))\n';
  // p(z) = 2 times the overlap length of [0.5,1] and [z-1,z].
  // At z=1.75, p(2z) under doubling is 0.25, never a conditional 0 or 0.5.
  const plain = await score(model+'s=densityof(lawof(z),1.75)').catch(e => e.message);
  assert.match(plain, /marginalises the stochastic ancestor\(s\) r.*no exact answer/);
  for (const [map, point] of [
    ['2.0*_','3.5'], ['2.0*_','1.2'], ['exp(_)','exp(1.75)'], ['exp(_)','exp(0.6)'],
    ['log(_)','0.0'], ['log(_)','log(1.75)'], ['log(_)','log(0.75)'], ['sqrt(_)','1.0'],
  ]) {
    await assert.rejects(score(model+`L=pushfwd(fn(${map}),lawof(z))\ns=densityof(L,${point})`),
      { message: plain });
  }
  await assert.rejects(score(model+'L=lawof(z)\ns=densityof(superpose(pushfwd(fn(2.0*_),L),Normal(0,1)),3.5)'),
    { message: plain });
  // A sum of two independent standard normals, doubled, has variance eight.
  await check('r~Normal(0,1)\nz~Normal(r,1)\ns=densityof(pushfwd(fn(2.0*_),lawof(z)),0.0)',
    1 / Math.sqrt(16 * Math.PI));
});

test('a sum scores each marginal before combining the branches', async () => {
  const model = 'r~Normal(0,1)\nz~Normal(r,1)\nL=lawof(z)\n';
  // z = r + independent standard noise, so z has variance two.
  const phi = Math.exp(logPhi(0));
  const p = 1 / Math.sqrt(4 * Math.PI);
  await check(model + `s=densityof(superpose(lawof(z),${normal}),0.0)`, p + phi);
  await check(model + 's=densityof(superpose(lawof(z),lawof(z)),0.0)', 2 * p);
  await check(model + `s=densityof(superpose(pushfwd(fn(2.0*_),L),${normal}),0.0)`, p / 2 + phi);
  await check(model + `S=superpose(L,${normal})\ns=densityof(superpose(pushfwd(fn(2.0*_),S),L),0.0)`,
    (p + phi) / 2 + p);
  await check(model + 's=densityof(normalize(superpose(L,L)),0.0)', p);
  await check(model + `S=superpose(L,${normal})\nA=lawof(draw(normalize(S)))\ns=densityof(superpose(A,A),0.0)`,
    p + phi);
  await check(model + `S=superpose(joint(a=L,b=L),joint(a=${normal},b=${normal}))\n`
    + 's=densityof(S,record(a=0.0,b=0.0))', p * p + phi * phi);
  await check(model + 's=densityof(superpose(L,Dirac(0.0)),0.0)', 1);
  // Only the law integrates r. The adjacent constructor still reads it.
  await check(model + 'M=Normal(r,1)\ns=densityof(superpose(L,M),0.0)-densityof(M,0.0)', p);

  const discrete = 'r~Binomial(1,0.5)\nz~Normal(r,1)\n';
  await check(discrete + `s=densityof(superpose(lawof(z),${normal}),0.0)`,
    (phi + Math.exp(logPhi(1))) / 2 + phi);
  await check('r~Binomial(1,0.25)\nz~Normal(r,1)\n'
    + `s=densityof(superpose(pushfwd(fn(2.0*_),lawof(z)),${normal}),2.0)`,
    (0.75 * Math.exp(logPhi(1)) + 0.25 * phi) / 2 + Math.exp(logPhi(2)));
});

test('unsupported marginal densities keep the source refusal through sums and weights', async () => {
  const model = 'r~Uniform(interval(0.5,1.0))\nz~Uniform(interval(r,r+1.0))\nL=lawof(z)\n';
  // At z=1 every conditional happens to have density one. The query
  // still needs the same marginal as at any other observation.
  const message = await score(model + 's=densityof(L,1.0)').catch(e => e.message);
  assert.match(message, /marginalises the stochastic ancestor\(s\) r.*no exact answer/);
  for (const [law, point] of [
    ['weighted(2.0,L)', '1.0'], ['pushfwd(fn(2.0*_),L)', '2.0'], ['pushfwd(exp,L)', 'exp(1.0)'],
    ['superpose(L,L)', '1.75'], [`pushfwd(fn(2.0*_),superpose(L,${normal}))`, '3.5'],
  ]) {
    await assert.rejects(score(model + `s=densityof(${law},${point})`), { message });
  }
});

test('a constant weight scales a Gaussian marginal and cancels after normalization', async () => {
  const model = 'r~Normal(0,1)\nz~Normal(r,1)\nW=weighted(2.0,lawof(z))\n';
  await check(model + 's=densityof(W,0.0)', 1 / Math.sqrt(Math.PI));
  await check(model + 's=densityof(normalize(W),0.0)', 0.5 / Math.sqrt(Math.PI));
});

test('the simplex and the square disagree on their intersection through weights', async () => {
  for (const k of [63, 64]) {
    const d = wrap('Dirichlet([1.0,1.0])', k);
    await assert.rejects(score(`s=densityof(superpose(${d},weighted(4.0,Uniform(cartpow(unitinterval,2)))),[0.25,0.75])`),
      /no common reference.*disagree on the overlap/);
  }
});

test('one or two atoms exclude the continuous density at their location', async () => {
  for (const k of [64, 65]) {
    const atom = wrap('Dirac(0.0)', k);
    await check(`s=densityof(superpose(${atom},${normal}),0.0)`, 1);
    await check(`s=densityof(superpose(${atom},Dirac(0.0),${normal}),0.0)`, 2);
  }
});

test('a weight sees a one-vector even under nested weights', async () => {
  for (const k of [16, 17]) {
    const box = wrap('Lebesgue(cartpow(interval(0.0,1.0),1))', k);
    await check(`s=densityof(weighted(x -> x[1],${box}),[0.25])`, 0.25);
  }
});

test('negating a correlation matrix preserves the uniform law of its free entry', async () => {
  for (const k of [0, 64, 65]) {
    const law = wrap('LKJ(2,1.0)', k);
    await check(`s=densityof(pushfwd(neg,${law}),-eye(2))`, 1 / 2);
  }
});

test('a Bernoulli or categorical selector uses its exact probabilities', async () => {
  const expected = Math.log((Math.exp(logPhi(0.3)) + Math.exp(logPhi(-0.7))) / 2);
  for (const k of [31, 32]) {
    const law = (m: string) => 'lawof(draw('.repeat(k) + m + '))'.repeat(k);
    await check(`i ~ ${law('Bernoulli(0.5)')}
x ~ ifelse(i,${normal},Normal(1.0,1.0))
s=logdensityof(lawof(x),0.3)`, expected);
    await check(`i ~ ${law('Categorical([0.5,0.5])')}
a ~ ${normal}
b ~ Normal(1.0,1.0)
w=[a,b]
y=w[i]
s=logdensityof(lawof(y),0.3)`, expected);
  }
});

test('nested weights keep the posterior likelihood and prior', async () => {
  for (const k of [16, 17]) {
    await check(`mu ~ ${normal}
y ~ Normal(mu,1.0)
prior = lawof(record(mu=mu))
K = kernelof(record(y=y),mu=mu)
L = likelihoodof(K,record(y=0.5))
post = bayesupdate(L,prior)
s=logdensityof(${wrap('post', k)},record(mu=0.3))`, logPhi(0.3) + logPhi(0.2));
  }
});

test('each transport layer divides the output by two', () => {
  const fixture = require('node:fs').readFileSync(__dirname + '/fixtures/simple-transport1.flatppl', 'utf8');
  for (const k of [63, 64]) {
    const src = fixture.replace('post.(ys)', 'post.('.repeat(k) + 'ys' + ')'.repeat(k));
    const { built } = makeMatCtx(src, { sampleCount: 2 });
    const expand = (name: string) => orchestrator.expandMeasure(name, built);
    const form = require('../mc-recipe.ts').buildMcMarginalForm(expand('zs'), built.bindings, expand);
    const marginal = form.args[0];
    assert.equal(marginal.op, 'mcmarginal');
    // x = b = 0, a = 1, u = 1/2 give y = (2u + 1)^3 = 8.
    const env = { x: 0, b: 0, a: 1, [marginal.outName]: 8 * 2 ** -k };
    const u = require('../sampler.ts').evaluateExpr(marginal.inverseIR, env);
    assert.ok(Math.abs(u - 0.5) < 1e-12);
  }
});

test('nested annotations preserve the forward map and a scalar log-volume', async () => {
  for (const k of [16, 17]) {
    const map = 'bijection('.repeat(k) + 'f' + ',f,g)'.repeat(k);
    await check(`f=fn(neg(_))
g=fn(0.0*sum(_))
s=logdensityof(pushfwd(${map},iid(Normal(1.0,1.0),2)),[0.3,0.3])`, 2 * logPhi(-1.3));
  }
});

test('all noise roots count in the static singularity check', () => {
  const query = (b: string) => `y ~ ${normal}
z ~ ${normal}
s=logdensityof(lawof(record(a=y,b=${b})),record(a=0.0,b=0.0))`;
  for (const k of [63, 64]) makeMatCtx(query('y + (z' + ' + 0.5'.repeat(k) + ')'));
  for (const k of [64, 65]) {
    assert.throws(() => makeMatCtx(query('y' + ' + 0.5'.repeat(k))), /singular joint/);
  }
});

test('static bin edge order follows negations and aliases', () => {
  for (const k of [64, 65]) {
    const edges = '[' + '-'.repeat(k) + '0.0,-1.0]';
    const aliases = Array.from({ length: k }, (_, i) => `e${i}=` + (i ? `e${i - 1}` : '[0.0,-1.0]')).join('\n');
    for (const src of [`s=bincounts(${edges},[0.2])`, `${aliases}\ns=bincounts(e${k - 1},[0.2])`]) {
      assert.throws(() => makeMatCtx(src), /bin edges must be strictly increasing/);
    }
  }
});

test('matrix images count each free entry once', async () => {
  // At I the Wishart and inverse Wishart density with three degrees
  // of freedom is exp(-1)/(8 Γ₂(3/2)), with Γ₂(3/2) = π/2.
  for (const law of ['Wishart','InverseWishart']) {
    for (const scale of [2,3]) for (const depth of [0,65]) {
      const m = wrap(law + '(3.0,eye(2))', depth);
      await check('s=densityof(pushfwd(fn('+scale+'.0 .* _),'+m+'),'+scale+'.0 .* eye(2))',
        Math.exp(-1)/(4*Math.PI*scale**3));
    }
  }
  await check('s=densityof(pushfwd(fn(2.0 .* _),Wishart(4.0,eye(3))),2.0 .* eye(3))',
    Math.exp(-1.5)/(32*Math.PI**2 * 2**6));
  // LKJ(3,2) at I has normalizer B(1/2,5/2)^2 B(1/2,2) = 3π²/16.
  for (const law of ['LKJ','LKJCholesky']) {
    await check('s=densityof(pushfwd(x -> 2.0 .* x,'+law+'(3,2.0)),2.0 .* eye(3))', 16/(3*Math.PI**2 * 8));
  }
  await check('s=densityof(pushfwd(neg,Wishart(3.0,eye(2))),-eye(2))', Math.exp(-1)/(4*Math.PI));
});

test('a transformed draw with no distribution head reports an unsupported broadcast', async () => {
  const law = 'Wishart(3.0,eye(2))';
  await assert.rejects(score('X~'+law+'\nY=2.0 .* X\ns=densityof(lawof(Y),2.0 .* eye(2))'),
    /unsupported broadcast density/);
  await check('s=densityof(pushfwd(fn(2.0 .* _),'+law+'),2.0 .* eye(2))', Math.exp(-1)/(32*Math.PI));
});

test('sum constraints distinguish a corner, a gap and an overlap through an alias', async () => {
  const box = 'Uniform(cartpow(interval(2.0,4.0),2))';
  await check('s=densityof(superpose(Dirichlet([1.0,1.0]),'+box+'),[0.25,0.75])', 1);
  await check('s=densityof(superpose(Uniform(stdsimplex(2)),'+box+','+box+'),[3.0,3.0])', 2/4);
  await check('s=densityof(superpose(Lebesgue(zerosum(2)),'+box+'),[3.0,3.0])', 1/4);
  await check('s=densityof(superpose(Uniform(stdsimplex(2)),Uniform(cartpow(interval(0.5,1.0),2))),[0.25,0.75])',1);
  // Three copies of this lower bound add to 1 - 2^-54.
  const thin = 'Uniform(cartpow(interval(0.3333333333333333,1.0),3))';
  await assert.rejects(score('s=densityof(superpose(Uniform(stdsimplex(3)),'+thin+'),[0.2,0.3,0.5])'),
    /no common reference.*disagree on the overlap/);
  await assert.rejects(score(`S0=stdsimplex(2)
S1=S0
s=densityof(superpose(Lebesgue(S1),Uniform(cartpow(unitinterval,2))),[0.25,0.75])`),
    /no common reference.*disagree on the overlap/);
});

test('a change of variables needs valid scales and a volume for each summand', async () => {
  await assert.rejects(score('v=[1.0,0.0]\ns=densityof(pushfwd(x -> v .* x,Dirichlet([1.0,1.0])),[0.25,0.0])'),
    /zero scale or divisor/);
  const sum = 'superpose(Uniform(stdsimplex(2)),Uniform(cartpow(interval(2.0,4.0),2)))';
  // The box divides by 2². The simplex divides by 2.
  await check('s=densityof(pushfwd(fn(2.0 .* _),'+sum+'),[6.0,6.0])',1/16);
  await check('s=densityof(pushfwd(fn(2.0 .* _),'+sum+'),[0.5,1.5])',1/2);
  const conflict = 'superpose(Uniform(stdsimplex(2)),Uniform(cartpow(unitinterval,2)))';
  await assert.rejects(score('s=densityof(pushfwd(fn(2.0 .* _),'+conflict+'),[0.5,1.5])'),
    /no common reference.*disagree on the overlap/);
});

test('normalizing a selector preserves the exact marginal', async () => {
  const expected = Math.log(0.3*Math.exp(logPhi(0.3))+0.7*Math.exp(logPhi(0.7)));
  await check(`i ~ normalize(Bernoulli(0.3))
x ~ ifelse(i,Normal(0.0,1.0),Normal(1.0,1.0))
s=logdensityof(lawof(x),0.3)`, expected);
  await check(`i ~ normalize(normalize(Categorical([0.3,0.7])))
a ~ Normal(0.0,1.0)
b ~ Normal(1.0,1.0)
w=[a,b]
y=w[i]
s=logdensityof(lawof(y),0.3)`, expected);
});

test('a binding cycle stops singularity analysis', () => {
  assert.throws(() => makeMatCtx('y ~ '+normal+'\nv=w+0.5\nw=v+y\ns=logdensityof(lawof(record(a=y,b=v)),record(a=0.0,b=0.0))'),
    /cyclic binding dependency/);
});


test('a selector needs a marginal law when its draw is absent', async () => {
  const x = 'x ~ ifelse(i,Normal(0.0,1.0),Normal(1.0,1.0))\ns=logdensityof(lawof(x),0.3)';
  const logMix = Math.log(0.3*Math.exp(logPhi(0.3)) + 0.7*Math.exp(logPhi(0.7)));
  await check('i ~ normalize(weighted(2.0,Bernoulli(0.3)))\n' + x, logMix);
  await check('i ~ normalize(logweighted(2.0,Categorical([0.3,0.7])))\n'
    + 'a ~ Normal(0.0,1.0)\nb ~ Normal(1.0,1.0)\nw=[a,b]\ny=w[i]\ns=logdensityof(lawof(y),0.3)', logMix);
  for (const law of [
    'normalize(superpose(Bernoulli(0.3),Bernoulli(0.5)))',
    'normalize(superpose(weighted(0.3,Dirac(true)),weighted(0.7,Dirac(false))))',
    'ifelse(j,Bernoulli(0.2),Bernoulli(0.9))',
  ]) {
    await assert.rejects(score('j ~ Bernoulli(0.3)\ni ~ ' + law + '\n' + x), /unsupported marginal.*selector/);
  }
});

test('a matrix map must preserve the chart before a cellwise volume uses it', async () => {
  const pre = 't=fn(transpose(_))\ng=fn(0.0*sum(_))\nT=bijection(t,t,g)\n';
  const base = 'LKJCholesky(2,1.0)';
  const lower = 'rowstack([[1.0,0.0],[0.6,0.8]])';
  await check(pre+'s=densityof(pushfwd(T,'+base+'),transpose('+lower+'))',0.5);
  await check('s=densityof(pushfwd(fn(exp.(_)),'+base+'),exp.('+lower+'))',0.5*Math.exp(-0.6));
  // Transposition moves the free entry to the upper triangle.
  await check(pre+'s=densityof(pushfwd(fn(exp.(_)),pushfwd(T,'+base+')),exp.(transpose('+lower+')))',0.5*Math.exp(-0.6));
  await check(pre+'s=densityof(pushfwd(fn(exp.(_)),pushfwd(T,pushfwd(T,'+base+'))),exp.('+lower+'))',0.5*Math.exp(-0.6));
});

test('a matrix product has one operator inverse, even with zero entries', async () => {
  for (const L of ['[[2.0,0.0],[0.0,3.0]]','[[0.0,1.0],[1.0,0.0]]']) {
    await assert.rejects(score('s=densityof(pushfwd(fn(rowstack('+L+') * _),MvNormal([0.0,0.0],eye(2))),[2.0,3.0])'),
      /unsupported matrix/);
  }
  await check('s=densityof(locscale(iid(Normal(0.0,1.0),2),[0.0,0.0],rowstack([[2.0,0.0],[0.0,3.0]])),[2.0,3.0])',
    Math.exp(-1)/(12*Math.PI));
});

test('simplex cell maps use the first n-1 coordinates', async () => {
  const d = 'Dirichlet([1.0,1.0])';
  for (const [op, value] of [['log',0.25],['sqrt',1]] as const) {
    await check('s=densityof(pushfwd(fn('+op+'.(_)),'+d+'),'+op+'.([0.25,0.75]))',value);
  }
  await check('s=densityof(pushfwd(fn(sqrt.(_)),Dirichlet([1.0,1.0,1.0])),sqrt.([0.2,0.3,0.5]))',8*Math.sqrt(0.06));
});

test('nested sums and trimmed boxes use their exact intersections', async () => {
  const d = 'Dirichlet([1.0,1.0])';
  const box = 'Uniform(cartpow(interval(2.0,4.0),2))';
  const sum = 'superpose(superpose('+d+','+box+'),'+box+')';
  await check('s=densityof('+sum+',[0.25,0.75])',1);
  await check('s=densityof('+sum+',[3.0,3.0])',0.5);
  await check('s=densityof(superpose('+d+',truncate(Uniform(cartpow(unitinterval,2)),cartpow(interval(0.6,1.0),2))),[0.25,0.75])',1);
  await check('s=densityof(superpose(Uniform(stdsimplex(2)),Uniform(cartprod(interval(0.0,0.25),interval(0.0,0.75)))),[0.5,0.5])',1);
});

test('a corner or gap stays null under powers, shifts and products', async () => {
  const d = 'Uniform(stdsimplex(2))', b = 'Uniform(cartpow(interval(0.5,1.0),2))';
  await check('s=densityof(superpose('+d+',Uniform(cartprod(cartpow(interval(0.5,1.0),1),cartpow(interval(0.5000000000000001,1.0),1)))),[0.5,0.5])',1);
  await check('s=densityof(superpose('+d+',pushfwd(fn(0.5 .* _ .+ 0.5),Uniform(cartpow(unitinterval,2)))),[0.25,0.75])',1);
  await check('s=densityof(superpose(iid('+d+',2),iid('+b+',2)),[[0.25,0.75],[0.5,0.5]])',1);
  await check('s=densityof(superpose(pushfwd(fn(-2.0 .* _),'+d+'),Uniform(cartpow(interval(-1.0,0.0),2))),[-0.5,-0.5])',1);
  await check('s=densityof(superpose(locscale(Uniform(stdsimplex(3)),zeros(3),3.0),Uniform(cartpow(interval(1.0,2.0),3))),[0.5,1.0,1.5])',2/9);
});

test('named weights preserve the matrix law through a long chain', async () => {
  const weights = Array.from({length:1000}, (_,i) => 'm'+(i+1)+'=weighted(1.0,m'+i+')');
  await check(['m0=LKJ(2,1.0)', ...weights, 's=densityof(pushfwd(neg,m1000),-eye(2))'].join('\n'),0.5);
});

test('a fixed coordinate and a diffuse factor meet a sum constraint on a null set', async () => {
  const axis = 'joint(Uniform(interval(-1.0,1.0)),Dirac(0.0))';
  // The two limits differ. Score both sides away from the intersection.
  await check('s=densityof(superpose('+axis+',Uniform(stdsimplex(2))),[0.5,0.0])',0.5);
  await check('s=densityof(superpose('+axis+',Uniform(stdsimplex(2))),[0.5,0.5])',1);
  const sum = 'superpose(Dirichlet([1.0,1.0]),joint(Dirac(0.25),Uniform(unitinterval)))';
  await check('s=densityof('+sum+',[0.25,0.75])',1);
  await check('s=densityof('+sum+',[0.25,0.5])',1);
  await check('s=densityof('+sum+',[0.5,0.5])',1);
  const line = 'superpose(joint(Normal(0.0,1.0),Dirac(0.0)),Lebesgue(zerosum(2)))';
  await check('s=densityof('+line+',[1.0,0.0])',Math.exp(logPhi(1)));
  await check('s=densityof('+line+',[1.0,-1.0])',1);
  const face = 'joint(Uniform(unitinterval),Dirac(0.5),Uniform(unitinterval))';
  await check('s=densityof(superpose('+face+',Uniform(stdsimplex(3))),[0.25,0.5,0.5])',1);
  await check('s=densityof(superpose('+face+',Uniform(stdsimplex(3))),[0.25,0.25,0.5])',2);
});

test('a transpose preserves symmetric free cells and moves triangular cells', async () => {
  const prefix = 't=fn(transpose(_))\nT=bijection(t,t,fn(0.0*sum(_)))\n';
  for (const n of [2,3]) {
    const rows = Array.from({length:n}, (_,i) => Array.from({length:n}, (_,j) => 1+i*n+j));
    const scale = 'rowstack(['+rows.map(row => '['+row.map(x=>x+'.0').join(',')+']').join(',')+'])';
    const corr = n === 2 ? 0.5 : 2 / Math.PI**2;
    // At I the Wishart and inverse Wishart with nu=n+1 have identical density.
    const wishart = Math.exp(-n/2)/(n===2 ? 4*Math.PI : 32*Math.PI**2);
    for (const name of ['LKJ','LKJCholesky','Wishart','InverseWishart']) {
      const covariance = name.endsWith('Wishart');
      const law = name+'('+(covariance ? (n+1)+'.0,eye('+n+')' : n+',1.0')+')';
      for (const transposed of [false,true]) {
        let volume = 1;
        for (let i=0;i<n;i++) for (let j=0;j<i+Number(covariance);j++) {
          volume *= transposed && name==='LKJCholesky' ? rows[j][i] : rows[i][j];
        }
        const base = transposed ? 'pushfwd(T,'+law+')' : law;
        await check(prefix+'L='+scale+'\ns=logdensityof(pushfwd(fn(L .* _),'+base+'),L .* eye('+n+'))',
          Math.log((covariance ? wishart : corr)/volume));
      }
    }
  }
});

test('a forward image of a symmetric matrix survives independent cell rounding', async () => {
  await check('t=fn(transpose(_))\nT=bijection(t,t,fn(0.0*sum(_)))\nL=rowstack([[1.0,2.0],[4.0,8.0]])\n'
    + 's=densityof(pushfwd(fn(L .* _),pushfwd(T,pushfwd(fn(exp.(_)),LKJ(2,1.0)))),L .* exp.(eye(2)))',1/8);
  const src = 't=fn(transpose(_))\nT=bijection(t,t,fn(0.0*sum(_)))\n'
    + 'S=rowstack([[1.0,2.0,3.0],[4.0,5.0,6.0],[7.0,8.0,9.0]])\n'
    + 'X=rowstack([[2.0,0.5,0.2],[0.5,1.5,0.3],[0.2,0.3,1.0]])\n'
    + 'Y=pushfwd(fn(S .* _),pushfwd(T,Wishart(4.0,eye(3))))\n';
  await check(src+'s=logdensityof(Y,S .* X)',-2.25-Math.log(32*Math.PI**2 * 4*5*7*8*9));
  await check(src+'s=densityof(Y,S .* rowstack([[2.0,0.6,0.2],[0.5,1.5,0.3],[0.2,0.3,1.0]]))',0);
});

test('each step of a map uses the image of the preceding step', async () => {
  const prefix = 'delta=0.2\nD=Dirichlet([1.0,1.0])\nU=Uniform(unitinterval)\nZ=Lebesgue(zerosum(2))\n';
  for (const [map,law] of [
    ['log.(_ .- 0.2)','D'], ['sqrt.(_ .- 0.2)','D'], ['log.(2.0 .* _ .- 0.5)','D'],
    ['log.(_ .+ [0.2,-0.2])','D'], ['log.(_ .- delta)','D'],
    ['log.(_ .- 0.2)','iid(U,2)'], ['log.(_ .+ 1.0)','Z'], ['logit.(_ .+ 0.2)','D'],
  ]) {
    await assert.rejects(score(prefix+'s=densityof(pushfwd(fn('+map+'),'+law+'),[0.0,0.0])'),
      /pushfwd: forward function uses/);
  }
  await assert.rejects(score(prefix+'s=densityof(pushfwd(fn(log(_-0.2)),U),log(0.3))'),/forward function uses 'log'/);
  await check(prefix+'s=densityof(pushfwd(fn(log.(_ .+ 0.2)),D),log.([0.45,0.95]))',0.45);
  await check(prefix+'s=densityof(pushfwd(fn(log(_+0.2)),U),log(0.5))',0.5);
  for (const [op,want] of [['atan',2],['tanh',Math.cosh(1)**2]] as const) {
    const model = 'pushfwd(fn('+op+'.(_ .+ 1.0)),Z)';
    await check(prefix+'s=densityof('+model+','+op+'.([1.0,1.0]))',want);
    await check(prefix+'s=densityof('+model+','+op+'.([1.0,1.01]))',0);
  }
  await assert.rejects(score('s=densityof(pushfwd(fn([2.0,0.0] .* _),iid('+normal+',2)),[0.0,0.0])'),
    /no density exists.*zero scale/);
});

test('compare fixed sums at their actual coordinate offsets', async () => {
  const z = 'Lebesgue(zerosum(2))';
  const joint = 'joint('+z+','+z+')';
  const box = 'joint(Uniform(cartpow(interval(1.0,2.0),1)),Uniform(cartpow(interval(-3.0,3.0),3)))';
  const face = 'joint(Dirac([0.0]),Dirichlet([1.0,1.0]))';
  const simplex = 'Uniform(stdsimplex(3))';
  for (const [p,q] of [[joint,box],[box,joint]]) {
    await assert.rejects(score('s=densityof(superpose('+p+','+q+'),[1.5,-1.5,0.5,-0.5])'),
      /no common reference.*overlap/);
  }
  for (const [p,q] of [[face,simplex],[simplex,face]]) {
    await assert.rejects(score('s=densityof(superpose('+p+','+q+'),[0.0,0.25,0.75])'),
      /unsupported.*overlap|no common reference.*overlap/);
  }
  await check('s=densityof('+joint+',[1.5,-1.5,0.5,-0.5])',1);
  await check('s=densityof('+face+',[0.0,0.25,0.75])',1);
});

test('relabel and truncation retain the reference at a crossing', async () => {
  const prefix = 'D=Uniform(stdsimplex(2))\nN=Normal(0.0,1.0)\n';
  const named = 'superpose(joint(a=Uniform(interval(-1.0,1.0)),b=Dirac(0.0)),relabel(D,["a","b"]))';
  await check(prefix+'s=densityof('+named+',record(a=0.5,b=0.0))',0.5);
  await check(prefix+'s=densityof('+named+',record(a=0.5,b=0.5))',1);
  const clipped = 'superpose(joint(Dirac(0.0),truncate(N,interval(-1.0,2.0))),D)';
  await check(prefix+'s=densityof('+clipped+',[0.0,0.5])',Math.exp(logPhi(0.5)));
  await check(prefix+'s=densityof('+clipped+',[0.5,0.5])',1);
  const x = 'joint(D,iid(Uniform(unitinterval),1))';
  const y = 'joint(Uniform(cartpow(unitinterval,2)),iid(Uniform(interval(2.0,3.0)),1))';
  for (const pair of [x+','+y,y+','+x]) {
    await check(prefix+'s=densityof(superpose('+pair+'),[0.25,0.75,0.5])',1);
  }
  const cut = 'truncate(D,cartpow(interval(0.0,0.5),2))';
  await check(prefix+'s=densityof(superpose('+cut+',Uniform(cartpow(interval(0.6,1.0),2))),[0.5,0.5])',1);
  const both = 'superpose(Uniform(cartpow(interval(2.0,4.0),2)),Uniform(cartpow(interval(-3.0,-2.0),2)))';
  await check(prefix+'s=densityof(superpose(D,truncate('+both+',cartpow(interval(-4.0,5.0),2))),[3.0,3.0])',0.25);
  for (const law of ['truncate(iid(N,2),cartpow(interval(0.6,1.0),2))','iid(truncate(N,interval(0.6,1.0)),2)']) {
    await check(prefix+'s=densityof(superpose(D,'+law+'),[0.25,0.75])',1);
    await check(prefix+'s=densityof(superpose('+law+',D),[0.8,0.8])',Math.exp(2*logPhi(0.8)));
    await assert.rejects(score(prefix+'s=densityof(superpose(D,'+law.replace('0.6,1.0','0.0,0.9')+'),[0.25,0.75])'),
      /no common reference.*overlap/);
  }
});

test('a common map uses each summand volume through a wrapper', async () => {
  const prefix = 'S=superpose(Uniform(stdsimplex(2)),Uniform(cartpow(interval(2.0,4.0),2)))\n';
  for (const [law,x,want] of [
    ['normalize(S)','[6.0,6.0]',1/32], ['weighted(2.0,S)','[6.0,6.0]',1/8],
    ['pushfwd(fn(3.0 .* _),S)','[18.0,18.0]',1/144], ['pushfwd(fn(3.0 .* _),S)','[1.5,4.5]',1/6],
  ] as const) await check(prefix+'s=densityof(pushfwd(fn(2.0 .* _),'+law+'),'+x+')',want);
});

test('a selector cannot use an unobserved draw as a marginal probability', async () => {
  const branch = '\nx~ifelse(i,Normal(0.0,1.0),Normal(1.0,1.0))\n';
  for (const [condition, p] of [['y~Normal(0.0,1.0)\ni=y>0.0', 0.5], ['j~Bernoulli(0.3)\ni=!j', 0.7]] as const) {
    const density = p * Math.exp(logPhi(0.3)) + (1 - p) * Math.exp(logPhi(-0.7));
    await check(condition+branch+'s=logdensityof(lawof(x),0.3)', Math.log(density));
  }
  await assert.rejects(score('p~Beta(2.0,2.0)\ni~Bernoulli(p)'+branch+'s=logdensityof(lawof(x),0.3)'),
    /unsupported marginal.*selector/);
  await check('i~Bernoulli(0.3)'+branch+'s=logdensityof(lawof(record(i=i,x=x)),record(i=true,x=0.3))',
    Math.log(0.3)+logPhi(0.3));
});

test('a guarded step needs the image of every input branch', async () => {
  const prefix = 'D=Dirichlet([1.0,1.0])\nh=fn(_ .- 0.2)\nN=Normal(0.0,1.0)\n';
  for (const [map, law, point] of [
    ['sqrt(tanh(_))','N','0.5'], ['log(atan(_))','N','0.5'], ['log(_ ^ 3)','N','0.5'],
    ['log(1.0 / _)','N','0.5'], ['log.(tanh.(_))','iid(N,2)','[0.0,0.0]'],
    ['sqrt.(log.(_))','Uniform(cartpow(interval(0.5,3.0),2))','[0.5,0.5]'],
    ['log.(h(_))','D','[0.0,0.0]'], ['log.(_)','superpose(D,pushfwd(h,D))','[0.0,0.0]'],
    ['log.(atan.(_ .+ 1.0))','Lebesgue(zerosum(2))','[0.0,0.0]'],
    ['log.(exp.(_) .- 1.5)','D','[0.0,0.0]'], ['log(exp(_) - 1.5)','Uniform(unitinterval)','0.0'],
    ['log(_)','superpose(Dirac(0.0),Exponential(1.0))','0.0'],
  ]) {
    await assert.rejects(score(prefix+'s=densityof(pushfwd(fn('+map+'),'+law+'),'+point+')'),
      /pushfwd: (forward function uses|unsupported domain check)/);
  }
  await check('s=densityof(pushfwd(fn(log(_ ^ 3)),Exponential(1.0)),log(0.125))',Math.exp(-0.5)/6);
  await check('s=densityof(pushfwd(fn(log(exp(_) - 0.5)),Uniform(unitinterval)),log(exp(0.8)-0.5))',
    1-0.5*Math.exp(-0.8));
});

test('a zero scale collapses a diffuse coordinate in each product spelling', async () => {
  const prefix = 'N=Normal(0.0,1.0)\n';
  for (const law of ['joint(N,N)','iid(N,2)','MvNormal([0.0,0.0],eye(2))',
    'Uniform(cartpow(unitinterval,2))','iid(Exponential(1.0),2)','Lebesgue(cartpow(reals,2))']) {
    await assert.rejects(score(prefix+'s=densityof(pushfwd(fn([2.0,0.0] .* _),'+law+'),[0.5,0.0])'),
      /no density exists.*zero scale/);
  }
  await assert.rejects(score(prefix+'s=densityof(pushfwd(fn(0.0 * _),N),0.0)'),/no density exists.*zero scale/);
  const model = prefix+'mu ~ Normal(0,10)\ntau ~ Exponential(1)\n'
    + 'obs ~ locscale(iid(N,2),fill(mu,2),tau)\n'
    + 'K=kernelof(record(obs=obs),mu=mu,tau=tau)\nL=likelihoodof(K,record(obs=[1.0,2.0]))\n';
  await assert.rejects(score(model+'s=logdensityof(L,record(mu=0.5,tau=0.0))'),
    /no density exists.*locscale.*nonzero scale/);
  for (const scale of ['0.0 .* eye(2)','rowstack([[1.0,2.0],[2.0,4.0]])']) {
    await assert.rejects(score(prefix+'s=densityof(locscale(iid(N,2),[0.0,0.0],'+scale+'),[0.0,0.0])'),
      /no density exists.*singular matrix/);
  }
});

test('a symmetric preimage must reproduce the observation through every step', async () => {
  const prefix = 't=fn(transpose(_))\nT=bijection(t,t,fn(0.0*sum(_)))\n'
    + 'S=rowstack([[1.5,2.5,0.7],[3.0,1.25,4.5],[0.6,-2.2,1.9]])\n'
    + 'X=rowstack([[2.0,0.3,0.1],[0.3,1.5,0.2],[0.1,0.2,1.0]])\n'
    + 'W=pushfwd(fn(S .* _),Wishart(4.0,eye(3)))\n';
  // The six free entries are the images of the lower triangle.
  const want = -2.25-Math.log(32*Math.PI**2 * 1.5*3*1.25*0.6*2.2*1.9)-(3+0.9+1.875+0.06-0.44+1.9);
  for (const [law,x] of [['W','S .* X'],['pushfwd(T,W)','transpose(S .* X)']]) {
    await check(prefix+'s=logdensityof(pushfwd(fn(exp.(_)),'+law+'),exp.('+x+'))',want);
  }
});

test('continuous images admit roundoff on dependent entries but reject off-support points', async () => {
  const relative = async (src:string, expected:number) => {
    const actual = await score(src);
    if (expected === 0) assert.equal(actual, 0, src);
    else assert.ok(Math.abs(actual/expected-1) < 1e-10, src+' gave '+actual);
  };
  let seed = 193;
  const rand = () => (seed = (Math.imul(seed,1664525) + 1013904223) >>> 0) / 2**32;
  const m = (a:number,b:number,c:number,d:number) => `rowstack([[${a},${b}],[${c},${d}]])`;
  for (let i=0; i<24; i++) {
    // Strict diagonal dominance keeps both matrix oracles well conditioned.
    const a=1+rand(), b=rand()-0.5, d=1+rand(), det=a*d-b*b;
    const p=0.25+rand(), q=0.25+rand(), r=-0.25-rand(), t=0.25+rand();
    const prefix = 'S='+m(p,q,r,t)+'\nX='+m(a,b,b,d)+'\n';
    const scale = 4*Math.PI*Math.abs(p*r*t);
    for (const [law,want] of [
      ['Wishart',Math.exp(-(a+d)/2)/scale],
      ['InverseWishart',Math.exp(-(a+d)/(2*det))/(scale*det**3)],
    ] as const) {
      const src = prefix+'L=pushfwd(fn(S .* _),'+law+'(3.0,eye(2)))\ns=densityof(L,';
      await relative(src+'S .* X)',want);
      if (!i) await relative(src+'S .* '+m(a,b+1e-8,b,d)+')',0);
    }
    const x=(rand()-0.5)/32;
    const law = `B=[${p},${q}]\nL=pushfwd(fn(log.(_)),pushfwd(fn(_ .+ B),pushfwd(fn(exp.(_)),Lebesgue(zerosum(2)))))\n`;
    await relative(law+`s=densityof(L,log.(exp.([${x},${-x}]) .+ B))`,1+p*Math.exp(-x));
    if (!i) await relative(law+`s=densityof(L,log.(exp.([${x},${1e-8-x}]) .+ B))`,0);
  }
});

test('guarded maps follow kernel arguments and the law of a bound draw', async () => {
  await check('m=elementof(reals)\nK=functionof(Exponential(m),m)\ns=densityof(pushfwd(fn(log(_)),K(0.5)),log(0.5))',
    0.25*Math.exp(-0.25));
  await check('a=elementof(posreals)\nK=functionof(Gamma(a,1.0),a)\ns=densityof(pushfwd(fn(sqrt(_)),K(2.0)),0.5)',
    0.25*Math.exp(-0.25));
  await check('r~Exponential(1.0)\nz~Exponential(r)\nK=kernelof(z,r=r)\ns=densityof(pushfwd(fn(log(_)),K(0.5)),log(1.5))',
    0.75*Math.exp(-0.75));
  const prefix='m=elementof(reals)\nK=functionof(locscale(Uniform(unitinterval),-m,1.0),m)\n';
  await check(prefix+'s=densityof(pushfwd(fn(log(_)),K(-0.5)),0.0)',1);
  await assert.rejects(score(prefix+'s=densityof(pushfwd(fn(log(_)),K(0.2)),log(0.5))'),/forward function uses 'log'/);
});

test('an unproved domain affects only the query that uses the map', async () => {
  const unrelated = 's=densityof(Normal(0.0,1.0),0.0)';
  const prefix = 'x~Uniform(unitinterval)\ny=x+0.5\nL=pushfwd(fn(log(_)),lawof(y))\n';
  await check(prefix+unrelated,Math.exp(logPhi(0)));
  const unknown = 'L=pushfwd(fn(log(1.0 / _)),Uniform(interval(-1.0,1.0)))\n';
  await check(unknown+unrelated,Math.exp(logPhi(0)));
  await assert.rejects(score(unknown+'s=densityof(L,log(2.0))'),/cannot prove/);
  await assert.rejects(score('L=pushfwd(fn(log(_)),Normal(0.0,1.0))\n'+unrelated),/forward function uses 'log'/);
});

test('the domain check tests every axis and charged endpoint', async () => {
  await check('s=densityof(pushfwd(fn(log.(_)),joint(Exponential(1.0),Exponential(1.0))),log.([0.5,0.5]))',
    Math.exp(-1)/4);
  await check('s=densityof(pushfwd(fn(log.(_ .+ 1.0)),Uniform(cartprod(interval(0.0,1.0),interval(2.0,3.0)))),log.([1.5,3.5]))',5.25);
  await check('s=densityof(pushfwd(fn(log(_ + 1)),Poisson(2.0)),log(3.0))',2*Math.exp(-2));
  await check('s=densityof(pushfwd(fn(log(_ + 0.5)),superpose(Uniform(unitinterval),Uniform(interval(2.0,3.0)))),log(3.0))',3);
  const matrix = 'A=rowstack([[-0.4,-0.4],[0.0,1.0]])\nL=locscale(Uniform(cartpow(unitinterval,2)),[0.5,0.5],A)\n';
  await assert.rejects(score(matrix+'s=densityof(pushfwd(fn(log.(_)),L),log.([0.3,1.0]))'),/unsupported domain check for 'log': cannot prove/);
  await assert.rejects(score('s=densityof(pushfwd(fn(log(_)),Poisson(2.0)),0.0)'),/forward function uses 'log'/);
  await assert.rejects(score('s=densityof(pushfwd(fn(log.(_)),joint(Exponential(1.0),Normal(0.0,1.0))),[0.0,0.0])'),/forward function uses 'log'/);
});

test('fixed sums reconstruct the coordinate that lost precision', async () => {
  // The beta integral B(2,3,3/2) is 64/10395.
  const dir = 0.2 * 0.5**2 * Math.sqrt(0.3) * 10395/64;
  for (const [law,x,want] of [
    ['Lebesgue(zerosum(3))','[0.2,0.5,-0.7]',1],
    ['Dirichlet([2.0,3.0,1.5])','[0.2,0.5,0.3]',dir],
    ['Uniform(stdsimplex(3))','[0.2,0.5,0.3]',2],
  ] as const) {
    for (const [scales,det] of [['0.001,1.0,1.0',0.001],['0.0001,1.0,1.0',0.0001],
      ['1.0,0.00001,2.0',0.00001],['0.001,2.0,3.0',0.002],['1.0,1.0,0.000001',1]] as const) {
      const defs = 'S=['+scales+']\nB=[5.0,-1.0,0.5]\nX='+x+'\n';
      for (const image of ['pushfwd(fn(S .* _ .+ B),'+law+')','pushfwd(fn(_ .+ B),pushfwd(fn(S .* _),'+law+'))']) {
        const actual = await score(defs+'s=densityof('+image+',S .* X .+ B)');
        assert.ok(Math.abs(actual * det/want-1) < 1e-8, image+' at '+scales+' gave '+actual);
      }
    }
  }
});

test('the correlation diagonal is fixed before mapping back to the observation', async () => {
  const defs = 'S=rowstack([[0.001,1.0],[1.0,1.0]])\nX=rowstack([[1.0,0.3],[0.3,1.0]])\n';
  await check(defs+'s=densityof(pushfwd(fn(log.(exp.(S .* _))),LKJ(2,1.0)),log.(exp.(S .* X)))', 0.5);
});

test('the image band follows each cell down to zero', async () => {
  const y = 'rowstack([[10686474581524.463,6.948972107474903e-13],[6.914400106940203e-13,10686474581524.463]])';
  for (const law of ['Wishart','InverseWishart']) {
    assert.equal(await score('s=densityof(pushfwd(fn(exp.(_)),'+law+'(3.0,eye(2))),'+y+')'),0);
  }
  assert.equal(await score('s=densityof(Dirichlet([2.0,3.0,1.5]),[0.2,0.5,0.30000000000004])'),0);
  await check('s=densityof(Wishart(3.0,eye(2)),rowstack([[1.7,0.3],[0.30000000000000004,0.8]]))',
    Math.exp(-1.25)/(4*Math.PI));
});

test('a pole cannot discard a charged point in a component, product or count law', async () => {
  const mix='superpose(weighted(0.5,Dirac(0.0)),weighted(0.5,Exponential(1.0)))';
  for (const m of [mix,'truncate('+mix+',interval(-1.0,5.0))','Poisson(1.5)','Binomial(5,0.3)','Dirac(0.0)']) {
    for (const f of ['1.0/_','2.0/_','_ ^ -1.0','_ ^ -3','exp(1.0/_)']) {
      await assert.rejects(score('s=densityof(pushfwd(fn('+f+'),'+m+'),2)'),/unsupported non-finite image of a point mass/);
    }
  }
  await assert.rejects(score('s=densityof(pushfwd(fn(1.0/(_-1.0)),Poisson(1.5)),2.0)'),/unsupported non-finite image of a point mass/);
  await assert.rejects(score('s=densityof(pushfwd(fn(1.0 ./ _),joint(Dirac(0.0),Normal(0.0,1.0))),[1.0,1.0])'),/unsupported non-finite image of a point mass/);
  await check('s=densityof(pushfwd(fn(1.0/(_-0.5)),Poisson(1.5)),2.0)',1.5*Math.exp(-1.5));
  await check('s=densityof(pushfwd(fn(1.0/_),truncate('+mix+',interval(0.5,5.0))),2.0)',Math.exp(-0.5)/8);
});

test('charged endpoints distinguish domain errors from infinite images', async () => {
  const scaled = 'pushfwd(fn(_/5.0),Binomial(5,0.3))';
  await assert.rejects(score(`s=densityof(pushfwd(fn(log(1.0-_)),${scaled}),0.0)`),
    /requires its input to be positive.*point mass at 0/);
  for (const [map, law] of [
    ['logit(_)', scaled], ['probit(_)', 'Dirac(1.0)'], ['log1p(_)', 'Dirac(-1.0)'],
    ['1.0/_', 'truncate(pushfwd(fn(0.3*_ - 0.6),Poisson(2.0)),interval(-0.65,2.0))'],
  ]) {
    const def = `L=pushfwd(fn(${map}),${law})\n`;
    assert.equal(await score(def+'s=densityof(Uniform(unitinterval),0.5)'),1);
    await assert.rejects(score(def+'s=densityof(L,0.5)'), /unsupported .*image of a point mass/);
  }
});

test('domain guards use evaluated interval bounds and applied inputs', async () => {
  await check('s=densityof(pushfwd(fn(log(_)),Uniform(interval(0.5,0.5+1.0))),0.0)',1);
  await check('a=0.5\ns=densityof(pushfwd(fn(log(_)),Uniform(interval(a,a+1.0))),0.0)',1);
  await check('s=densityof(pushfwd(fn(sqrt(_)),Uniform(interval(1.0-0.5,2.0))),1.0)',4/3);
  const defs='m=elementof(reals)\nK=functionof(Uniform(interval(m,m+1.0)),m)\n';
  await check(defs+'s=densityof(pushfwd(fn(log(_)),K(0.0)),log(0.5))',0.5);
  await assert.rejects(score(defs+'s=densityof(pushfwd(fn(log(_)),K(-0.5)),log(0.25))'),/forward function uses 'log'/);
  await check(defs.replace('m,m+1.0','ifelse(m>0.0,m,1.0),2.0')+'s=densityof(pushfwd(fn(log(_)),K(0.5)),0.0)',2/3);
});

test('explicit bijections also require a domain proof at evaluation', async () => {
  const src = 'b=bijection(fn(log(1.0/_)),fn(1.0/exp(_)),fn(-log(_)))\n';
  await assert.rejects(score(src+'s=densityof(pushfwd(b,Uniform(interval(-1.0,1.0))),log(2.0))'),/cannot prove/);
  await check(src+'s=densityof(pushfwd(b,Uniform(interval(0.0,1.0))),log(2.0))',0.5);
});

test('discrete endpoints and zero weights determine which locations carry mass', async () => {
  await check('s=densityof(pushfwd(fn(log(6 - _)),Binomial(5,0.3)),log(4.0))',10*0.3**2*0.7**3);
  await check('s=densityof(pushfwd(fn(log(4 - _)),Categorical([0.2,0.3,0.5])),log(2.0))',0.3);
  const src='L=pushfwd(fn(log(_)),superpose(weighted(0.0,Dirac(0.0)),Uniform(unitinterval)))\n';
  await check(src+'s=densityof(Normal(0.0,1.0),0.0)',Math.exp(logPhi(0)));
  await check(src+'s=densityof(L,log(0.5))',0.5);
});

test('a point retains its whole vector under an elementwise map', async () => {
  await check('s=densityof(pushfwd(fn(exp.(_)),Dirac([0.4,0.6])),exp.([0.4,0.6]))',1);
});

test('a cancelled cell retains the rounding error of its operands', async () => {
  const scale = 0.0001;
  for (const [t,u,x,y,z] of [
    [2.226900241287944,1.8406434938659122,0.36776030917251123,0.19831338093743436,0.43392630989005443],
    [2.667429962392242,2.2005529249876696,0.5083594743668594,0.39292811716140397,0.09871240847173668],
  ]) {
    const prefix = `S=[${scale},${t},${u}]\nX=[${x},${y},${z}]\nB=[1.0,exp(S[2]*X[2]),0.0]\n`;
    const volume = scale*t*Math.exp(scale*x+t*y);
    for (const [law,density] of [['Uniform(stdsimplex(3))',2],
      ['Dirichlet([2.0,3.0,1.5])',x*y*y*Math.sqrt(z)*10395/64]] as const) {
      for (const image of [`pushfwd(fn(exp.(S .* _) .- B),${law})`,
        `pushfwd(fn(_ .- B),pushfwd(fn(exp.(_)),pushfwd(fn(S .* _),${law})))`]) {
        const at = prefix+'s=densityof('+image+',exp.(S .* X) .- B';
        const got = await score(at+')');
        assert.ok(Math.abs(got*volume/density-1) < 1e-9, String(got));
        assert.equal(await score(at+' .+ [0.0,0.00001,0.0])'),0);
      }
    }
  }
  const r = 0.6261002102118277, t = 0.8939868758076365;
  const src = `S=rowstack([[0.0001,${t}],[${t},1.0]])
X=rowstack([[1.0,${r}],[${r},1.0]])
B=rowstack([[0.0,exp(S[1,2]*X[1,2])],[exp(S[2,1]*X[2,1]),0.0]])
s=densityof(pushfwd(fn(exp.(S .* _) .- B),LKJ(2,1.0)),exp.(S .* X) .- B)`;
  await check(src,0.5/(t*Math.exp(t*r)));
});

test('a cut keeps the integer indices and their mapped locations', async () => {
  const cut = (expr:string,lo:string,hi:string,rate='2.0') =>
    `truncate(pushfwd(fn(${expr}),Poisson(${rate})),interval(${lo},${hi}))`;
  const shifted = cut('_ - 0.5','0.0','3.0');
  await check(`s=densityof(pushfwd(fn(log(_)),${shifted}),log(1.5))`,2*Math.exp(-2));
  await check(`L=pushfwd(fn(log(_)),${shifted})\ns=densityof(${normal},0.0)`,Math.exp(logPhi(0)));
  for (const [expr,y] of [['_ - 0.5','2.0'],['2.0*_ - 1.0','1.0'],['1.0 - 2.0*_','-1.0']]) {
    const m = cut(expr,'-1.0','1.0','1.5');
    await check(`s=densityof(pushfwd(fn(1.0/_),${m}),${y})`,1.5*Math.exp(-1.5));
  }
  const radical = cut('sqrt(_)','0.0','1.5');
  await assert.rejects(score(`s=densityof(pushfwd(fn(log(1.2 - _)),${radical}),log(1.2))`),/forward function uses 'log'/);
  await check(`s=densityof(pushfwd(fn(log(1.2 - _)),${cut('sqrt(_)','0.0','1.3')}),log(1.2))`,Math.exp(-2));
});

test('normalization checks mass before an inverse misses a point', async () => {
  for (const [f,x,y] of [['log(_)','0.0','0.0'],['log(_)','1.0','1.0'],['exp(_)','0.0','2.0'],['2.0*_','0.0','1.0']]) {
    const law = `weighted(0.0,Dirac(${x}))`;
    await assert.rejects(score(`s=densityof(pushfwd(fn(${f}),normalize(${law})),${y})`),/ZERO total mass/);
    await check(`s=densityof(pushfwd(fn(${f}),${law}),${y})`,0);
  }
});

test('shared computed bounds retain their values inside a guarded map', async () => {
  const prefix = 'b=2.0*0.25\nL=pushfwd(fn(log(_)),Uniform(interval(b,b+1.0)))\n';
  await check(prefix+'s=densityof(L,0.0)',1);
  await check(prefix+'s=densityof(L,log(1.25))',1.25);
  await check(prefix+'s=densityof('+normal+',0.0)',Math.exp(logPhi(0)));
});

test('a sum compares whole product sets when the factors conflict', async () => {
  const prefix = 'D=Dirichlet([1.0,1.0])\nU=iid(Uniform(unitinterval),2)\n';
  for (const [a,b] of [['D','U'],['U','D']]) {
    const law = `superpose(joint(a=${a},b=${b}),joint(a=${b},b=${a}))`;
    for (const x of ['[0.3,0.3]','[0.25,0.75]']) {
      await check(prefix+`s=densityof(${law},record(a=[0.25,0.75],b=${x}))`,1);
    }
  }
  const mixed = 'superpose(Uniform(stdsimplex(2)),Uniform(cartpow(interval(2.0,4.0),2)))';
  const moved = 'pushfwd(fn(_ .+ 2.5),Uniform(stdsimplex(2)))';
  const product = (m:string) => `joint(${m},iid(Uniform(unitinterval),1))`;
  await assert.rejects(score(`s=densityof(superpose(${product(mixed)},${product(moved)}),[3.0,3.0,0.5])`),/disagree on the overlap/);
  const pair = 'joint(a=D,b=Dirac(0.5)),joint(a=U,b=Dirac(0.75))';
  const at = 'record(a=[0.25,0.75],b=0.5)';
  await check(prefix+`s=densityof(superpose(${pair}),${at})`,1);
  await assert.rejects(score(prefix+`s=densityof(superpose(${pair.replace('0.75','0.5')}),${at})`),/disagree on the overlap/);
});

test('a zero summand contributes no support to a reference comparison', async () => {
  const prefix = 'D=Uniform(stdsimplex(2))\nU=Uniform(cartpow(unitinterval,2))\n';
  for (const sum of ['weighted(0.0,D),U','U,weighted(0.0,D)','logweighted(-inf,D),U','weighted(0.0,U),D']) {
    await check(prefix+`s=densityof(superpose(${sum}),[0.25,0.75])`,1);
  }
  await check('s=densityof(superpose(weighted(0.0,Dirac(0.5)),Uniform(unitinterval)),0.5)',0);
});

test('images check nested normalizers even when the point misses the image', async () => {
  const zero = 'normalize(weighted(0.0,Dirac(1.0)))';
  const image = (m:string) => `s=densityof(pushfwd(fn(2.0*_),${m}),0.5)`;
  for (const src of [
    image(`truncate(${zero},interval(0.0,2.0))`),
    image(`weighted(2.0,${zero})`),
    image(`pushfwd(fn(_ + 1.0),${zero})`),
    `N=${zero}\nM=pushfwd(fn(_ + 1.0),N)\n${image('M')}`,
    's=densityof(pushfwd(fn(log(_)),pushfwd(fn(exp(_)),normalize(weighted(0.0,Dirac(0.0))))),5.0)',
  ]) await assert.rejects(score(src), /ZERO total mass/);
  const two = 'weighted(2.0,normalize(weighted(3.0,Dirac(1.0))))';
  await check(image(two),0);
  await check(`s=densityof(pushfwd(fn(2.0*_),${two}),2.0)`,2);
});

test('the limit of an infinite lattice is not a charged endpoint', async () => {
  const pmf = 2 * Math.exp(-2);
  const reciprocal = 'pushfwd(fn(1.0/(_ + 1.0)),Poisson(2.0))';
  const exp = 'pushfwd(fn(exp(-_)),Poisson(2.0))';
  const cut = `truncate(${reciprocal},interval(0.0,0.4))`;
  for (const m of [reciprocal, cut]) {
    await check(`s=densityof(pushfwd(fn(log(_)),${m}),log(1.0/3.0))`,pmf);
    await check(`s=densityof(pushfwd(fn(1.0/_),${m}),3.0)`,pmf);
  }
  for (const m of [exp, ...['0.0','-1.0'].map(x => `truncate(${exp},interval(${x},0.5))`)]) {
    await check(`s=densityof(pushfwd(fn(log(_)),${m}),-2.0)`,pmf);
  }
  await check(`L=pushfwd(fn(log(_)),${cut})\ns=densityof(${normal},0.0)`, Math.exp(logPhi(0)));
  await assert.rejects(score(`s=densityof(pushfwd(fn(log(_)),Poisson(2.0)),0.0)`), /positive/);
});

test('computed scalar locations coincide with the same literal point', async () => {
  for (const c of ['det(eye(2))*0.25','trace(eye(2))*0.125','logabsdet(eye(2))+0.25','det(0.5 .* eye(2))']) {
    await check(`s=densityof(superpose(Dirac(${c}),Uniform(unitinterval)),0.25)`,1);
    await check(`p=${c}\ns=densityof(superpose(Dirac(p),Dirac(0.25)),0.25)`,2);
    const law = `pushfwd(fn(2.0*_),superpose(Dirac(${c}),Uniform(unitinterval)))`;
    await check(`s=densityof(${law},0.5)`,1);
    await check(`s=densityof(${law},0.75)`,0.5);
  }
});

test('a point cuts a null slice from a diffuse product factor', async () => {
  const defs = 'D=Dirichlet([1.0,1.0])\nU=iid(Uniform(unitinterval),2)\n';
  for (const [law,point,off] of [['U','[0.25,0.75]','[0.3,0.3]'], ['Uniform(unitinterval)','0.5','0.3']]) {
    const p = `joint(a=D,b=${law})`, q = `joint(a=U,b=Dirac(${point}))`;
    for (const pair of [p+','+q,q+','+p]) {
      await check(defs+`s=densityof(superpose(${pair}),record(a=[0.25,0.75],b=${off}))`,1);
      await check(defs+`s=densityof(superpose(${pair}),record(a=[0.3,0.3],b=${point}))`,1);
    }
  }
  await assert.rejects(score(defs+'s=densityof(superpose(joint(a=D,b=Dirac(0.5)),joint(a=U,b=Dirac(0.5))),record(a=[0.25,0.75],b=0.5))'),/disagree on the overlap/);
});

test('a sum rejects an invalid weight before comparing references', async () => {
  const simple = 'Uniform(stdsimplex(2))', box = 'Uniform(cartpow(unitinterval,2))';
  for (const op of ['weighted','logweighted']) {
    await assert.rejects(score(`s=densityof(superpose(${op}(0.0*inf,${simple}),${box}),[0.25,0.75])`),/weight evaluated to NaN/);
  }
});

test('open cuts remove a charged endpoint before a logarithmic map', async () => {
  const poisson = 'Poisson(1.0)';
  const log = (law:string) => score(`s=densityof(pushfwd(fn(log(_)),${law}),0.0)`);
  const logPair = (law:string) => score(`s=densityof(pushfwd(fn(log.(_)),${law}),[0.0,0.0])`);
  for (const cut of ['posreals', 'interval(1.0,inf)']) {
    const law = `truncate(${poisson},${cut})`;
    assert.equal(await log(law), Math.exp(-1));
    for (const pair of [
      `iid(${law},2)`,
      `truncate(iid(${poisson},2),cartpow(${cut},2))`,
      `truncate(joint(${poisson},${poisson}),cartprod(${cut},posreals))`,
    ]) assert.equal(await logPair(pair), Math.exp(-2));
  }
  // With spacing 1/2 the first retained atom is 1/2, not 1.
  const scaled = `truncate(pushfwd(fn(0.5*_),${poisson}),posreals)`;
  assert.equal(await score(`s=densityof(pushfwd(fn(log(_)),${scaled}),log(0.5))`), Math.exp(-1));
  assert.equal(await log('truncate(Dirac(0.0),posreals)'), 0);
  await assert.rejects(log(`truncate(${poisson},nonnegreals)`), /point mass at 0/);
  await assert.rejects(logPair(`truncate(iid(${poisson},2),cartprod(posreals,nonnegreals))`), /point mass at 0/);
});
