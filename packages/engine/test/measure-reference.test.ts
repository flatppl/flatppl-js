// §06. Expected values use the reference at the observation, before taking logs.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { makeMatCtx } = require('./_materialise-helpers.ts');

const A = 'Dirac(0.25)', U = 'Uniform(unitinterval)', S = `superpose(${A},${U})`;
const simplex = 'Uniform(stdsimplex(2))';
const phi = (x: number) => Math.exp(-x*x/2) / Math.sqrt(2*Math.PI);
const conflict = /no common reference.*disagree on the overlap/;
async function density(m: string, x: string, src = ''): Promise<number> {
  const { ctx } = makeMatCtx(`${src}\ns=densityof(${m},${x})`, { sampleCount: 2 });
  return (await ctx.getMeasure('s')).value.data[0];
}
function close(actual: number, expected: number, tol = 1e-12) {
  assert.ok(Math.abs(actual - expected) < tol, `${actual} vs ${expected}`);
}

const prior = `p ~ Dirichlet([1.0,1.0])
y ~ Normal(p[1],1.0)
prior = lawof(record(p=p))
K = kernelof(record(y=y),p=p)
L = likelihoodof(K,record(y=0.5))
post = bayesupdate(L,prior)`;
test('a posterior keeps its simplex reference and uses one free entry under exp', async () => {
  await assert.rejects(density('superpose(post,F)','record(p=[0.25,0.75])',prior + `
u ~ Uniform(cartpow(unitinterval,2))
F = weighted(4.0,lawof(record(p=u)))`), conflict);
  close(await density('pushfwd(r -> record(p=exp.(r.p)),post)', 'record(p=exp.([0.25,0.75]))', prior),
    Math.exp(-0.25)*phi(0.25));
});

test('record priors retain locations through likelihoods, truncation and zero weights', async () => {
  for (const [m, at] of [[S,1], [`truncate(${S},interval(0.5,1.0))`,0],
    [`superpose(weighted(0.0,${A}),${U})`,0], [`normalize(${S})`,0.5]] as const) {
    const src = `mu=elementof(reals)
L=likelihoodof(functionof(Normal(mu,1.0),mu),0.5)
P=joint(mu=${m})
B=joint(mu=${U})
post=bayesupdate(L,P)`;
    close(await density(`superpose(${m},${U})`, '0.25'), at);
    close(await density('superpose(post,B)', 'record(mu=0.25)',src), at*phi(0.25));
    if (m === S) close(await density('superpose(post,B)', 'record(mu=0.75)',src), 1+phi(0.25));
  }
});

test('joint, relabel and iid use the same factor conversion', async () => {
  for (const [x, n] of [['0.25',1],['0.75',2]] as const) {
    const point = `record(mu=${x})`;
    close(await density(`superpose(joint(mu=${S}),joint(mu=${U}))`,point), n);
    close(await density(`superpose(relabel(joint(${S}),["mu"]),relabel(joint(${U}),["mu"]))`,point), n);
    close(await density(`superpose(joint(a=${S},b=N),joint(a=${U},b=N))`, `record(a=${x},b=0.0)`,
      'N=Normal(0.0,1.0)'), n*phi(0));
    for (const [y, k] of [['0.25',1],['0.75',2]] as const) {
      close(await density(`superpose(joint(a=${S},b=${U}),joint(a=${U},b=${S}))`,
        `record(a=${x},b=${y})`), n+k-2);
    }
  }
  const iid = `superpose(iid(${S},2),iid(${U},2))`;
  for (const x of ['[0.25,0.75]','[0.25,0.25]']) close(await density(iid, x), 1);
  close(await density(iid,'[0.75,0.6]'), 2);
});

test('a sum of sums groups matching references before the disjoint line', async () => {
  const src = `P=joint(a=${A},b=${U})
Q=joint(a=${U},b=${A})
H=relabel(pushfwd(x -> 5.0 .* x,${simplex}),["a","b"])`;
  for (const args of ['P,Q', 'P,Q,H','superpose(P,Q),H','superpose(P,H),Q','P,superpose(Q,H)']) {
    close(await density(`superpose(${args})`,'record(a=0.25,b=0.25)',src),0);
  }
  const m = 'superpose(P,relabel(MvNormal([0.0,0.0],rowstack([[1.0,0.6],[0.6,1.0]])),["a","b"]))';
  close(await density(m,'record(a=0.25,b=0.5)',src),1);
  close(await density(m,'record(a=0.0,b=0.0)',src),5/(8*Math.PI));
});

test('a product point and a disjoint square each extend a simplex reference', async () => {
  close(await density(`superpose(joint(${A},Dirac(0.75)),${simplex})`,'[0.25,0.75]'),1);
  close(await density('superpose(Dirac([0.0,1.0]),Dirichlet([0.5,2.0]))','[0.0,1.0]'),1);
  close(await density(`superpose(Dirac(2.0),${U})`,'2.0'),1);
  const m = `superpose(${simplex},Uniform(cartpow(interval(2.0,4.0),2)))`;
  close(await density(m,'[0.25,0.75]'),1);
  close(await density(m,'[3.0,3.0]'),1/4);
  close(await density(m,'[1.5,1.5]'),0);
  await assert.rejects(density(`superpose(${simplex},Uniform(cartpow(unitinterval,2)))`,'[0.25,0.75]'),conflict);
});

test('an intensity uses one density per point', async () => {
  close(await density(`PoissonProcess(superpose(weighted(2.0,${A}),weighted(3.0,${U})))`,
    '[0.25,0.75]'),6*Math.exp(-5));
});

test('a Boolean kernel retains both locations. A moving real location has no density', async () => {
  const src = `z=elementof(booleans)
K=functionof(superpose(Dirac(ifelse(z,0.25,0.75)),${U}),z)`;
  close(await density('K(true)','0.75',src),0);
  close(await density('K(false)','0.75',src),1);
  close(await density(`superpose(Dirac(ifelse(true,0.25,0.75)),${U})`,'0.75'),1);
  close(await density('K(2)','2','n=elementof(integers)\nK=functionof(Dirac(n),n)'),1);
  await assert.rejects(density('L','record(mu=0.5)',`mu=elementof(reals)
L=likelihoodof(functionof(superpose(Dirac(mu),${U}),mu),0.25)`), /no density exists/);
});

test('a mapped atom has zero log-volume and a free coordinate contributes once', async () => {
  for (const [x,p] of [[0.5,1],[1.5,0.5]]) {
    close(await density(`pushfwd(x -> 2.0*x,${S})`,String(x)),p);
    close(await density(`locscale(joint(${S},${U}),[0.0,0.0],2.0 .* eye(2))`,`[${x},1.0]`),p/2);
  }
  for (const scale of ['2.0','2.0 .* eye(2)']) {
    close(await density(`locscale(${simplex},[0.0,0.0],${scale})`,'[0.5,1.5]'),0.5);
  }
  close(await density(`locscale(${simplex},[0.0,0.0],rowstack([[0.0,1.0],[1.0,0.0]]))`,'[0.25,0.75]'),1);
  await assert.rejects(density('locscale(Lebesgue(zerosum(2)),[0.0,0.0],rowstack([[2.0,1.0],[1.0,2.0]]))',
    '[0.25,-0.25]'), /unsupported matrix map/);
  close(await density('pushfwd(x -> 2.0 .* x .+ 1.0,Uniform(stdsimplex(3)))','[1.4,1.6,2.0]'),2/4);
});

test('the strict lower triangle is free. The other entries still constrain support', async () => {
  for (const law of ['LKJ','LKJCholesky']) {
    const m = `pushfwd(x -> 2.0 .* x,${law}(2,1.0))`;
    close(await density(m,'2.0 .* eye(2)'),1/4);
    close(await density(m,'eye(2)'),0);
    close(await density(`pushfwd(x -> 2.0 .* x,iid(${law}(2,1.0),2))`,'[T,T]','T=2.0 .* eye(2)'),1/16);
  }
});

test('a likelihood built from the image density varies as exp(-p[1])', async () => {
  const src = `p ~ ${simplex}
y ~ Bernoulli(densityof(pushfwd(x -> exp.(x),${simplex}),exp.(p)))
prior=lawof(record(p=p))
K=kernelof(record(y=y),p=p)
L=likelihoodof(K,record(y=true))
post=bayesupdate(L,prior)`;
  const f = async (x: number) => density('post',`record(p=[${x},${1-x}])`,src);
  const h = 1e-5;
  close((Math.log(await f(0.25+h))-Math.log(await f(0.25-h)))/(2*h), -1, 1e-9);
  // Midpoints in two half intervals. The exponential gives a geometric
  // progression, so the quadrature errors cancel in the ratio.
  const a = await f(0.25), b = await f(0.75);
  close(a/(a+b),(1-Math.exp(-0.5))/(1-Math.exp(-1)));
});

test('broadcasts and fixed conditions retain the correct point locations', async () => {
  const src = `z=elementof(booleans)
K=functionof(superpose(Dirac(ifelse(z,0.25,0.75)),${U}),z)
J=functionof(${U},z)`;
  for (const other of ['J.([true,false])', `iid(${U},2)`]) {
    const m = `superpose(K.([true,false]),${other})`;
    close(await density(m,'[0.25,0.75]',src),1);
    close(await density(m,'[0.5,0.5]',src),2);
  }
  close(await density(`superpose(Dirac(ifelse(flag,0.25,0.75)),${U})`,'0.75','flag=1<2'),1);
  close(await density('K(true)','0.75',src.replace('ifelse(z,0.25,0.75)','0.25 + ifelse(z,0.0,0.5)')),0);
});

test('applied kernels use all locations, including a translated integer lattice', async () => {
  const kernel = (set: string, f: string) => `n=elementof(${set})
K=functionof(superpose(Dirac(${f}),${U}),n)`;
  for (const f of ['n','1.0 - 2.0*n']) {
    await assert.rejects(density('K(0.25)','0.75',kernel('reals',f)), /no density exists.*uncountably/);
  }
  close(await density('K(2)','0.5',kernel('integers','0.5*n')),0);
  close(await density('K(2)','0.625',kernel('integers','0.125 + 0.5*n')),0);
  close(await density('K(2)','0.5',kernel('integers','0.125 + 0.5*n')),1);
  await assert.rejects(density('K(2)','0.5',kernel('integers','0.5*n*n')), /unsupported.*locations/);
  const { common } = require('../measure-reference.ts');
  const unknown = { kind: 'unknown', atoms: null };
  const pair = { kind: 'real', atoms: [], parts: [{kind:'point',atoms:[0]},unknown] };
  for (const r of [unknown,pair]) assert.throws(() => common([r,r]),/unsupported.*unknown/);
});

test('translated diagonal scales use only the free entries', async () => {
  close(await density(`pushfwd(x -> [1.0,2.0] .* x .+ 1.0,${simplex})`,'[1.25,2.5]'),1);
  const pdf = 40320/(1*2*6) * 0.2 * 0.3**2 * 0.5**3;
  for (const b of ['1.0','[1.0,1.0,1.0]']) {
    close(await density(`pushfwd(x -> [1.0,2.0,3.0] .* x .+ ${b}, Dirichlet([2.0,3.0,4.0]))`,
      '[1.2,1.6,2.5]'),pdf/2);
  }
  close(await density('pushfwd(x -> 2.0 .* x,Dirichlet(fill(1.0,3)))','[0.4,0.6,1.0]'),2/4);
  close(await density(`pushfwd(x -> 2.0 .* x,iid(${simplex},2))`,'[[0.5,1.5],[1.5,0.5]]'),1/4);
  close(await density('pushfwd(x -> 2.0 .* x,Uniform(cartpow(cartpow(unitinterval,2),2)))',
    '[[1.0,1.0],[1.0,1.0]]'),1/16);
});

test('posterior and ordinary field maps move the reference with the observation', async () => {
  const src = `mu=elementof(reals)
L=likelihoodof(functionof(Normal(mu,1.0),mu),0.5)
P=joint(mu=${S})
post=bayesupdate(L,P)`;
  for (const name of ['mu','x']) {
    const image = `pushfwd(r -> record(${name}=2.0*r.mu),post)`;
    const m = `superpose(${image},joint(${name}=Uniform(interval(0.0,2.0))))`;
    close(await density(m,`record(${name}=0.5)`,src),phi(0.25));
    close(await density(m,`record(${name}=0.25)`,src),0.5+phi(0.375)/2);
  }
  close(await density(`pushfwd(r -> record(mu=2.0*r.mu),joint(mu=${S}))`,'record(mu=0.5)'),1);
});

test('overlap uses transformed intervals and all cells of each factor', async () => {
  const box = (a: number,b: number) => `Uniform(cartpow(interval(${a},${b}),2))`;
  for (const [m,x] of [
    [`${simplex},pushfwd(x -> x .- 2.0,${box(2,4)})`,'[0.25,0.75]'],
    [`pushfwd(x -> exp.(x),${simplex}),${box(1.5,3)}`,'exp.([0.5,0.5])'],
    ['Uniform(stdsimplex(3)),Uniform(cartprod(cartpow(interval(0.0,0.4),2),cartpow(interval(0.0,0.4),1)))','[0.3,0.3,0.4]'],
    [`Dirac([0.25,0.75]),${simplex},${box(0,1)}`,'[0.3,0.7]'],
    ['Normal(0.0,1.0),Poisson(1.0)','1.0']
  ]) await assert.rejects(density(`superpose(${m})`,x),conflict);
  close(await density(`superpose(${simplex},${box(0.5,1)})`,'[0.25,0.75]'),1);
  close(await density(`superpose(Lebesgue(zerosum(2)),${box(2,4)})`,'[3.0,3.0]'),1/4);
  close(await density(`superpose(${simplex},${box(2,4)},${box(2,4)})`,'[3.0,3.0]'),1/2);
  close(await density('superpose(LKJ(2,1.0),LKJCholesky(2,1.0))','eye(2)'),0.5);
});

test('whole atoms and products convert against the same reference', async () => {
  const source = 'relabel(iid(Dirichlet([1.0,1.0]),2),["a","b"])';
  const projected = 'pushfwd(fn(get(_,["a"])),'+source+')';
  await assert.rejects(density('superpose('+projected+',joint(a=iid('+U+',2)))','record(a=[0.25,0.75])'),conflict);
  close(await density(`superpose(Dirac.([0.25,0.75]),iid(${U},2))`,'[0.25,0.75]'),1);
  close(await density(`superpose(Dirac(record(a=0.25)),joint(a=${U}))`,'record(a=0.25)'),1);
  close(await density('superpose(Dirac(eye(2)),LKJ(2,1.0))','eye(2)'),1);
  close(await density(`superpose(iid(${S},[2,2]),iid(${U},[2,2]))`,'rowstack([[0.25,0.75],[0.75,0.75]])'),1);
  close(await density(`superpose(joint(a=${A},b=${U}),Uniform(cartprod(a=unitinterval,b=unitinterval)))`,
    'record(a=0.25,b=0.5)'),1);
  close(await density(`superpose(Dirac([0.25,0.75]),joint(${A},${U}))`,'[0.25,0.75]'),1);
});

test('dense scales solve every row and use the full determinant', async () => {
  const N = 'Normal(0.0,1.0)';
  for (const m of [`joint(${N},${N})`,`iid(${N},2)`]) {
    close(await density(`locscale(${m},[0.0,0.0],rowstack([[1.0,2.0],[3.0,4.0]]))`,'[1.0,2.0]'),phi(0)*phi(0.5)/2);
    close(await density(`locscale(${m},[0.0,0.0],rowstack([[0.0,2.0],[3.0,0.0]]))`,'[1.0,0.0]'),phi(0)*phi(0.5)/6);
  }
  const image = 'locscale(Uniform(cartpow(unitinterval,2)),[0.0,0.0],rowstack([[1.0,1.0],[0.0,1.0]]))';
  close(await density(image,'[1.5,0.75]'),1);
  close(await density(image,'[0.5,0.75]'),0);
});

test('unsupported inverses and singular scales give distinct errors', async () => {
  for (const scale of ['[0.0,1.0]','[1.0,0.0]']) {
    await assert.rejects(density(`pushfwd(fn(${scale} .* _),${simplex})`,'[0.25,0.75]'),/zero scale or divisor/);
  }
  for (const map of ['fn([1.0,2.0] .* _)','fn(exp.(_))']) {
    const m = `locscale(pushfwd(${map},${simplex}),[0.0,0.0],rowstack([[0.0,1.0],[1.0,0.0]]))`;
    await assert.rejects(density(m,'[1.0,0.5]'), /unsupported permutation/);
  }
  await assert.rejects(density('pushfwd(reverse,Dirichlet([2.0,3.0,4.0]))','[0.5,0.3,0.2]'),/unsupported inverse/);
  await assert.rejects(density('pushfwd(x -> rowstack([[2.0,1.0],[1.0,2.0]]) * x,Lebesgue(zerosum(2)))',
    '[0.25,-0.25]'),/unsupported matrix/);
  await assert.rejects(density(`pushfwd(x -> x ./ 0.0,${simplex})`,'[0.25,0.75]'),/zero scale or divisor/);
});

test('each mapped summand uses its own chart and exact image locations', async () => {
  const m = `pushfwd(fn(2.0 .* _),superpose(${simplex},Uniform(cartpow(interval(2.0,4.0),2))))`;
  close(await density(m,'[0.5,1.5]'),1/2);
  close(await density(m,'[6.0,6.0]'),1/16);
  const x = 'superpose(weighted(0.5,Dirac(1.2)),weighted(0.5,Normal(0.0,1.0)))';
  const joint = `pushfwd(r -> record(x=0.1+0.3*r.x),joint(x=${x}))`;
  close(await density(joint,'record(x=0.46)'),phi(1.2)/0.6);
  close(await density(joint,'record(x=0.1+0.3*1.2)'),1/2);
  await assert.rejects(density(`pushfwd(x -> v .* x,${simplex})`,'[0.25,0.0]','v=[1.0,0.0]'),/zero scale/);
});

test('all product spellings suppress a continuous law on each point factor', async () => {
  const N = 'Normal(0.0,1.0)';
  const gauss = phi(0.25)*phi(0.5);
  for (const [q, off] of [
    ['joint('+U+','+U+')',1],['iid('+U+',2)',1],['Uniform(cartpow(unitinterval,2))',1],
    ['Lebesgue(cartpow(unitinterval,2))',1],['iid('+N+',2)',gauss],['MvNormal([0.0,0.0],eye(2))',gauss],
  ] as const) {
    for (const p of ['joint('+A+',Dirac(0.75))','Dirac.([0.25,0.75])']) {
      close(await density('superpose('+p+','+q+')','[0.25,0.5]'),0);
      close(await density('superpose('+q+','+p+')','[0.25,0.75]'),1);
    }
    close(await density('superpose(Dirac([0.25,0.75]),'+q+')','[0.25,0.5]'),off);
  }
  for (const p of ['joint(a='+A+',b=Dirac(0.75))','relabel(joint('+A+',Dirac(0.75)),["a","b"])']) {
    close(await density('superpose('+p+',joint(a='+U+',b='+U+'))','record(a=0.25,b=0.5)'),0);
  }
  close(await density('superpose(joint('+A+',Dirac(0.5)),'+simplex+')','[0.25,0.75]'),1);
  close(await density('superpose(iid('+A+',2),iid('+U+',2))','[0.25,0.5]'),0);
  const p = 'iid(joint('+A+',Dirac(0.75)),2)';
  for (const q of ['iid('+U+',2)','joint('+U+','+U+')']) {
    const m = 'superpose('+p+',iid('+q+',2))';
    close(await density(m,'[[0.25,0.5],[0.25,0.75]]'),0);
    close(await density(m,'[[0.4,0.5],[0.25,0.5]]'),0);
    close(await density(m,'[[0.4,0.5],[0.4,0.5]]'),1);
    close(await density(m,'[[0.25,0.75],[0.25,0.75]]'),1);
  }
  close(await density('superpose(Dirac([0.25,0.75]),joint('+A+','+U+'),iid('+U+',2))','[0.25,0.5]'),1);
});

test('factor locations travel with their scales, shifts and permutations', async () => {
  const N = 'Normal(0.0,1.0)';
  const m = 'superpose(pushfwd(x -> 2.0 .* x,joint('+S+','+N+')),iid('+N+',2))';
  close(await density(m,'[0.5,0.3]'),phi(0.15)/2);
  close(await density(m,'[0.25,0.3]'),phi(0.15)/4 + phi(0.25)*phi(0.3));
  const vector = 'superpose(pushfwd(x -> [2.0,1.0] .* x,joint('+S+','+N+')),iid('+N+',2))';
  close(await density(vector,'[0.5,0.3]'),phi(0.3));
  close(await density(vector,'[0.25,0.3]'),(0.5+phi(0.25))*phi(0.3));
  const exp = 'superpose(pushfwd(fn(exp.(_)),joint('+S+','+U+')),iid(Uniform(interval(0.0,4.0)),2))';
  close(await density(exp,'exp.([0.25,0.5])'),Math.exp(-0.5));
  close(await density('superpose(pushfwd(x -> 2.0 .* x,iid('+S+',2)),iid('+U+',2))','[0.5,0.75]'),0.5);
  const swap = 'superpose(locscale(joint('+S+','+U+'),[0.0,0.0],rowstack([[0.0,1.0],[1.0,0.0]])),iid('+U+',2))';
  close(await density(swap,'[0.5,0.25]'),1);
  close(await density(swap,'[0.25,0.5]'),2);
  const shift = 'superpose(locscale(joint('+S+','+U+'),[0.0,0.25],rowstack([[0.0,2.0],[2.0,0.0]])),iid('+U+',2))';
  close(await density(shift,'[0.5,0.75]'),0.5);
});

test('value calls can compute an atom without introducing a kernel input', async () => {
  const defs = 'f(a)=a+a\ng(a,b)=b-a\nc=f(0.125)';
  for (const x of ['c','f(0.125)','fn(f(_))(0.125)','(a -> 2.0*a)(0.125)','g(record(b=0.5,a=0.25))']) {
    const m = 'superpose(Dirac('+x+'),Uniform(interval(0.0,2.0)))';
    close(await density(m,'0.25',defs),1);
    close(await density(m,'0.5',defs),0.5);
  }
  await assert.rejects(density('K(0.125)','0.25',
    defs+'\nmu=elementof(reals)\nK=functionof(Dirac(f(mu)),mu)'),/no density exists.*uncountably/);
});

test('a kernel keeps its input locations in isolation and in sums of points', async () => {
  const src = 'mu=elementof(reals)\nK=functionof(Dirac(mu),mu)';
  for (const m of ['K(0.25)','superpose(K(0.25),Dirac(0.5))','superpose('+U+',K(0.25))']) {
    await assert.rejects(density(m,'0.25',src),/no density exists.*uncountably/);
  }
  for (const law of ['Dirac(exp(mu))','Dirac(mu*mu)','iid(Dirac(mu),2)']) {
    await assert.rejects(density('K(0.25)',law.startsWith('iid') ? '[0.25,0.25]' : '0.25',
      'mu=elementof(interval(0.0,1.0))\nK=functionof('+law+',mu)'),/no density exists.*uncountably/);
  }
  close(await density('K(0.25)','0.5','mu=elementof(reals)\nK=functionof(Dirac(0.5),mu)'),1);
  for (const x of ['-mu','mu+mu','mu*1.0e-320*1.0e-10','1.0e-320*mu/1.0e10']) {
    await assert.rejects(density('K(0.25)','0.5','mu=elementof(reals)\nK=functionof(Dirac('+x+'),mu)'),
      /no density exists.*uncountably/);
  }
  for (const x of ['mu-mu','mu+(-mu)']) {
    close(await density('K(0.25)','0.0','mu=elementof(reals)\nK=functionof(Dirac('+x+'),mu)'),1);
  }
  for (const x of ['0.25*n+m','m+0.25*n']) {
    await assert.rejects(density('K(1,0.25)','0.5',
      'n=elementof(integers)\nm=elementof(reals)\nK=functionof(Dirac('+x+'),n,m)'), /no density exists.*uncountably/);
  }
});

test('an interval with an input endpoint still has a real reference', async () => {
  const u = 'Uniform(interval(0.0,t))', n = 'Normal(0.0,1.0)';
  const cases: [string,string,number][] = [
    ['superpose(weighted(0.5,'+u+'),weighted(0.5,'+n+'))','0.5',1/3+phi(0.5)/2],
    ['superpose(weighted(0.5,'+u+'),weighted(0.5,'+A+'))','0.5',1/3],
    ['superpose('+u+',Uniform(interval(0.0,2.0*t)))','0.5',1],
    ['superpose(joint(a=Dirac(0.0),b='+u+'),joint(a=Dirac(0.0),b='+n+'))','record(a=0.0,b=0.5)',2/3+phi(0.5)],
    ['superpose(superpose('+u+','+n+'),'+A+')','0.5',2/3+phi(0.5)],
  ];
  for (const [law,x,w] of cases) {
    const src = 't=elementof(posreals)\nL=likelihoodof(functionof('+law+',t),'+x+')';
    close(await density('L','record(t=1.5)',src),w);
  }
  const plane = 't=elementof(posreals)\nL=likelihoodof(functionof(superpose(iid('+u+',2),'+simplex+'),t),[0.25,0.75])';
  close(await density('L','record(t=0.25)',plane),1);
  await assert.rejects(density('L','record(t=1.5)',plane),conflict);
  const src = 't=elementof(posreals)\nL=likelihoodof(functionof('+cases[0][0]+',t),0.5)';
  close(await density('bayesupdate(L,joint(t=Uniform(interval(1.0,2.0))))','record(t=1.5)',src),1/3+phi(0.5)/2);
});

test('a null intersection stays null under products', async () => {
  const sum = (interval: string) => 'superpose(iid('+simplex+',2),iid(Uniform(cartpow('+interval+',2)),2))';
  const point = '[[0.25,0.75],[0.5,0.5]]';
  for (const box of ['interval(2.0,4.0)','interval(0.5,1.0)']) close(await density(sum(box),point),1);
  await assert.rejects(density(sum('unitinterval'),point),conflict);
});

test('compare exact shifted bounds in the image of a fixed sum', async () => {
  for (const [n,map,lo,x] of [
    [2,'9.1 .* x .- 0.64','3.9099999999999997','[0.27,7.55]'],
    [5,'14.38 .* x .- 1.6','1.276','[7.028,-0.162,-0.162,-0.162,-0.162]'],
  ] as const) {
    const sum = 'superpose(pushfwd(x -> '+map+',Uniform(stdsimplex('+n+'))),Uniform(cartpow(interval('+lo+',20.0),'+n+')))';
    await assert.rejects(density(sum,x),conflict);
  }
  for (const n of [3,6]) {
    const sum = 'superpose(pushfwd(x -> '+n+'.0 .* x,Uniform(stdsimplex('+n+'))),Uniform(cartpow(interval(1.0,2.0),'+n+')))';
    close(await density(sum,n === 3 ? '[0.5,1.0,1.5]' : '[0.5,0.5,0.5,0.5,2.0,2.0]'),(n===3?2:120)/n**(n-1));
  }
});

test('matrix constants retain their rank and the free triangle', async () => {
  const p = Math.exp(-1)/(4*Math.PI);
  close(await density('pushfwd(x -> x .+ eye(2),Wishart(3.0,eye(2)))','2.0 .* eye(2)'),p);
  close(await density('pushfwd(x -> rowstack([[2.0,3.0],[3.0,4.0]]) .* x,Wishart(3.0,eye(2)))',
    'rowstack([[2.0,0.0],[0.0,4.0]])'),p/24);
  close(await density('pushfwd(neg,superpose(LKJ(2,1.0)))','-eye(2)'),0.5);
  await assert.rejects(density('locscale(iid(Normal(0.0,1.0),2),[0.0,0.0],rowstack([[1.0,2.0],[2.0,4.0]]))',
    '[1.0,2.0]'),/unsupported affine inverse.*singular matrix/);
});

test('normal product spellings agree on a point, a line and the continuous part', async () => {
  const N = 'Normal(0.0,1.0)';
  for (const q of ['joint('+N+','+N+')', 'iid('+N+',2)', 'Normal.([0.0,0.0],1.0)',
    'Normal.([0.0,0.0],[1.0,1.0])', 'MvNormal([0.0,0.0],eye(2))']) {
    const m = 'superpose(iid('+A+',2),'+q+')';
    close(await density(m,'[0.25,0.25]'),1);
    close(await density(m,'[0.25,0.5]'),0);
    close(await density(m,'[0.0,0.5]'),phi(0)*phi(0.5));
  }
});

test('a coordinate swap without a known inverse reports the missing operation', async () => {
  const base = 'Dirichlet([2.0,3.0])';
  const swap = 'x -> [x[2],x[1]]';
  const point = '[0.75,0.25]';
  await assert.rejects(density('pushfwd('+swap+','+base+')',point), /unsupported inverse/);
  const src = 'swap='+swap+'\ng=fn(0.0*sum(_))\nT=bijection(swap,swap,g)';
  close(await density('pushfwd(T,'+base+')',point,src),12*0.25*0.75**2);
});

test('a zero-dimensional coordinate reference already charges its point', async () => {
  for (const [law,v] of [['Uniform(stdsimplex(1))','[1.0]'],['Lebesgue(zerosum(1))','[0.0]']]) {
    const point = 'Dirac('+v+')';
    close(await density('superpose('+law+','+point+')',v),2);
    close(await density('superpose('+point+','+law+')',v),2);
  }
});

test('a flat product uses coordinate offsets for every factor', async () => {
  for (const n of [1,2,3]) {
    const hit = Array(n+1).fill('0.5');
    hit[n-1] = '0.25';
    const block = 'joint(iid('+S+','+n+'),iid('+U+',1))';
    const flat = 'joint('+[...Array(n).fill(S),U].join(',')+')';
    for (const base of ['iid('+U+','+(n+1)+')','Uniform(cartpow(unitinterval,'+(n+1)+'))',
      'joint(iid('+U+',1),iid('+U+','+n+'))']) {
      for (const law of [block, flat]) {
        for (const terms of [base+','+law,law+','+base]) {
          close(await density('superpose('+terms+')','['+hit.join(',')+']'),1);
          close(await density('superpose('+terms+')','['+Array(n+1).fill('0.5').join(',')+']'),2);
        }
      }
    }
  }
  const last = 'iid('+U+',1)';
  const point = 'joint(Dirac([0.25,0.75]),'+last+')';
  const face = 'joint('+simplex+','+last+')';
  for (const terms of [point+','+face,face+','+point]) {
    close(await density('superpose('+terms+')','[0.25,0.75,0.5]'),1);
    close(await density('superpose('+terms+')','[0.75,0.25,0.5]'),1);
  }
});

test('a relabelled vector atom still occupies only one point', async () => {
  const p = 'relabel(Dirac([0.25,0.75]),["a","b"])', q = 'joint(a='+U+',b='+U+')';
  for (const terms of [p+','+q,q+','+p]) {
    for (const y of ['0.75','0.5']) close(await density('superpose('+terms+')','record(a=0.25,b='+y+')'),1);
  }
});

test('integer kernel locations survive positional products', async () => {
  const src = 'n=elementof(integers)\nK=functionof(superpose('+U+',Dirac(0.5*n)),n)';
  for (const law of ['joint(K(2),'+U+')','iid(K(2),2)']) {
    close(await density(law,'[1.0,0.3]',src),1);
    close(await density(law,'[0.5,0.3]',src),0);
    close(await density(law,'[0.3,0.3]',src),1);
  }
  close(await density('joint('+U+',K(2))','[0.3,1.0]',src),1);
});

test('a null factor precedes a conflicting factor in either product order', async () => {
  const a = 'joint('+simplex+',iid('+U+',1))';
  const b = 'Uniform(interval(2.0,3.0))';
  for (const law of ['joint(iid('+U+',2),iid('+b+',1))','joint(Uniform(cartpow(unitinterval,2)),iid('+b+',1))',
    'joint('+U+','+U+','+b+')','Uniform(cartprod(unitinterval,unitinterval,interval(2.0,3.0)))',
    'joint(iid('+U+',1),'+simplex+')']) {
    for (const terms of [a+','+law,law+','+a]) close(await density('superpose('+terms+')','[0.25,0.75,0.5]'),1);
  }
  close(await density('superpose(joint('+A+','+U+'),joint(Dirac(0.5),'+U+'),'+simplex+')','[0.25,0.75]'),1);
  const p = 'joint(iid(Dirac(0.0),1),'+simplex+',iid('+U+',1))', q = 'Uniform(stdsimplex(4))';
  for (const terms of [p+','+q,q+','+p]) {
    close(await density('superpose('+terms+')','[0.0,0.25,0.75,0.5]'),1);
    close(await density('superpose('+terms+')','[0.25,0.25,0.25,0.25]'),6);
  }
});

test('a whole-set crossing takes one common limit after adding coincident terms', async () => {
  const axis = 'joint('+A+','+U+')';
  for (const terms of [simplex+','+simplex+',weighted(2.0,'+axis+')',
    'weighted(2.0,'+axis+'),'+simplex+','+simplex]) {
    close(await density('superpose('+terms+')','[0.25,0.75]'),2);
  }
  close(await density('superpose('+U+',Uniform(interval(1.0,2.0)))','1.0'),1);
  close(await density('superpose('+U+','+U+')','0.5'),2);
  close(await density('superpose(LKJ(1,1.0),LKJCholesky(1,1.0))','eye(1)'),2);
  for (const x of ['0.5','1.0','1.5']) {
    close(await density('superpose('+U+',Uniform(interval(1.0,2.0)),Uniform(interval(0.0,2.0)))',x),1.5);
  }
  close(await density('superpose('+axis+','+simplex+',Dirac([0.25,0.75]))','[0.25,0.75]'),1);
});

test('iid keeps factor conversion at a shared endpoint', async () => {
  const V = 'Uniform(interval(1.0,2.0))';
  for (const n of [1,2]) {
    const terms = `iid(${U},${n}),iid(${V},${n})`;
    const point = '['+Array(n).fill('1.0').join(',')+']';
    close(await density(`superpose(${terms})`,point),2);
    close(await density(`superpose(${terms},iid(Normal(0.0,1.0),${n}))`,point),2+phi(1)**n);
  }
});

test('a uniform set meets another along one face, regardless of its layout', async () => {
  const right = 'Uniform(cartprod(interval(1.0,2.0),unitinterval))';
  for (const left of ['Uniform(cartpow(unitinterval,2))','Uniform(cartprod(unitinterval,unitinterval))']) {
    close(await density(`superpose(${left},${right})`,'[1.0,0.5]'),1);
    close(await density(`superpose(${left},${left})`,'[1.0,0.5]'),2);
    close(await density(`superpose(${left},locscale(${left},[1.0,0.0],eye(2)))`,'[1.0,0.5]'),1);
    close(await density(`superpose(${left},pushfwd(fn(exp.(_)),${left}))`,'[1.0,1.0]'),1);
  }
  // The transformed density is 1/y on [1,e].
  close(await density(`superpose(${U},pushfwd(fn(exp(_)),${U}))`,'1.0'),1);
  close(await density(`superpose(Uniform(interval(1.0,2.0)),pushfwd(fn(exp(_)),${U}))`,'1.0'),2);
});

test('a common limit requires a null intersection in the free coordinates', async () => {
  for (const [shift,scale,point,value] of [
    ['[0.0,1.0]','rowstack([[1.0,0.0],[0.0,-1.0]])','[0.5,0.5]',1],
    ['[1.0,-1.0]','1.0','[1.0,0.0]',1],
    ['[2.0,0.0]','-1.0','[1.0,0.0]',1],
    ['[0.5,-0.5]','1.0','[1.0,0.0]',2],
    ['[1.0,1.0]','-1.0','[0.5,0.5]',2],
  ] as const) {
    const image = `locscale(${simplex},${shift},${scale})`;
    close(await density(`superpose(${simplex},${image})`,point),value);
  }
  const reflected = `pushfwd(x -> [1.0,-1.0] .* x .+ [0.0,1.0],${simplex})`;
  close(await density(`superpose(${reflected},${simplex})`,'[0.5,0.5]'),1);
  // The coordinate intervals overlap, but x1,x2 >= 1/2 leaves just a vertex.
  const triangle = 'Uniform(stdsimplex(3))';
  const shifted = `locscale(${triangle},[0.5,0.5,-1.0],1.0)`;
  close(await density(`superpose(${triangle},${shifted})`,'[0.5,0.5,0.0]'),2);
});

test('zero weights remove density poles before summation and change of variables', async () => {
  const pole = 'Beta(0.5,0.5)';
  for (const weight of ['weighted(0.0', 'weighted(a-1.0', 'weighted(exp(0.5)-exp(0.5)',
    'logweighted(-inf', 'logweighted(log(0.0)', 'logweighted(fn(log(abs(_)))']) {
    const zero = `${weight},${pole})`;
    const sum = `superpose(${zero},${U})`;
    const src = 'a=1.0';
    assert.equal(await density(zero,'0.0',src),0);
    close(await density(sum,'0.0',src),1);
    close(await density(`pushfwd(fn(2.0*_),${sum})`,'0.0',src),1/2);
  }
  const { ctx } = makeMatCtx('s=logdensityof(superpose(weighted(1.0-1.0,Gamma(0.5,1.0)),Exponential(1.0)),0.0)');
  assert.equal((await ctx.getMeasure('s')).value.data[0],0);
  close(await density(`superpose(logweighted(-inf,${pole}),Beta(1.0,1.0))`,'1.0'),1);
  assert.equal(await density(`logweighted(-1000.0,${pole})`,'0.0'),Infinity);
  await assert.rejects(density(`weighted(fn(_-1.0),${pole})`,'0.0'),/non-negative weight/);
});

test('a constant NaN log weight cannot define a measure', async () => {
  const law = 'logweighted(inf-inf,Normal(0.0,1.0))';
  for (const m of [law,'superpose('+law+',Normal(0.0,1.0))']) {
    await assert.rejects(density(m,'0.0'), /weight evaluated to NaN/);
  }
});

test('the image selects atoms before rounding the inverse', async () => {
  const m = 'superpose(Dirac(0.508),'+U+')';
  const neighbor = 1.661963940919106;
  assert.equal(Math.log(neighbor),0.508);
  assert.notEqual(neighbor,Math.exp(0.508));
  for (const base of ['joint('+m+','+U+')','iid('+m+',2)']) {
    const law = 'pushfwd(fn(exp.(_)),'+base+')';
    close(await density(law,'['+neighbor+',exp(0.5)]'),Math.exp(-0.5)/neighbor);
    close(await density(law,'exp.([0.508,0.5])'),Math.exp(-0.5));
    close(await density(law,'[exp(0.5),'+neighbor+']'),Math.exp(-0.5)/neighbor);
  }
});

test('a matrix scale uses the volume of each summand', async () => {
  const sum = 'superpose('+simplex+',Uniform(cartpow(interval(2.0,4.0),2)))';
  const law = 'locscale('+sum+',[0.0,0.0],2.0 .* eye(2))';
  close(await density(law,'[6.0,6.0]'),1/16);
  close(await density(law,'[0.5,1.5]'),1/2);
});

test('a product checks each alternative of a mixture factor', async () => {
  const box = 'Uniform(cartpow(interval(2.0,4.0),2))';
  const cubes = ['joint(iid('+U+',1),iid('+U+',2))',
    'joint(Uniform(cartpow(unitinterval,2)),iid('+U+',1))'];
  for (const pair of [box+','+simplex,simplex+','+box]) {
    const p = 'joint(superpose('+pair+'),iid('+U+',1))';
    for (const cube of cubes) for (const sum of [p+','+cube,cube+','+p]) {
      await assert.rejects(density('superpose('+sum+')','[0.25,0.75,0.5]'),conflict);
    }
    const away = 'joint('+box+',iid(Uniform(interval(2.0,3.0)),1))';
    close(await density('superpose('+p+','+away+')','[3.0,3.0,0.5]'),1/4);
  }
});

test('a single label keeps whole vector points and factor locations', async () => {
  const point = 'relabel(Dirac([0.25]),["a"])';
  close(await density(point,'record(a=0.25)'),1);
  close(await density(point,'record(a=0.5)'),0);
  for (const law of [U,'Normal(0.0,1.0)']) {
    close(await density('superpose(weighted(3.0,'+point+'),joint(a='+law+'))','record(a=0.25)'),3);
    close(await density('superpose(relabel(iid('+S+',1),["a"]),joint(a='+law+'))','record(a=0.25)'),1);
  }
});

test('a field guard sees the image of the earlier operation in either spelling', async () => {
  for (const [law,src] of [
    ['pushfwd(r -> record(x=log(tanh(r.x))),joint(x=Normal(0.0,1.0)))',''],
    ['lawof(record(x=log(tanh(z))))','z ~ Normal(0.0,1.0)'],
  ]) {
    await assert.rejects(density(law,'record(x=-1.0)',src),/preceding map reaches/);
    close(await density(law.replace('tanh','exp'),'record(x=0.0)',src),phi(0));
  }
});

test('a field map checks scales before evaluating its inverse', async () => {
  const hit = 'record(x=0.0)';
  const law = 'joint(x=Normal(0.0,1.0))';
  for (const scale of ['0.0','c']) {
    await assert.rejects(density('pushfwd(r -> record(x='+scale+'*r.x),'+law+')',hit,'c=0.0'),
      /no density exists.*zero scale/);
  }
  await assert.rejects(density('lawof(record(x=0.0*z))',hit,'z ~ Normal(0.0,1.0)'),
    /no density exists.*zero scale/);
  close(await density('pushfwd(r -> record(x=c*r.x),'+law+')',hit,'c=2.0'),phi(0)/2);
});

test('a matrix with no free entries charges its sole point', async () => {
  for (const law of ['LKJ(1,1.0)','LKJCholesky(1,1.0)']) {
    close(await density('superpose('+law+',Dirac(eye(1)))','eye(1)'),2);
  }
});

test('truncate keeps the reference when both cuts include the endpoint', async () => {
  const N = 'Normal(0.0,1.0)', wide = 'Uniform(interval(0.0,2.0))';
  const upper = 'interval(1.0,2.0)', right = 'Uniform('+upper+')';
  const left = 'truncate('+wide+',unitinterval)';
  const halves = (m:string) => `truncate(${m},unitinterval),truncate(${m},${upper})`;
  for (const [terms,want] of [
    [halves(N),2*phi(1)], [halves(wide),1], [halves('Lebesgue(reals)'),2],
    [`truncate(Lebesgue(reals),unitinterval),Lebesgue(${upper})`,2],
    [`weighted(0.5,${U}),weighted(0.5,${right})`,0.5],
    [halves('Exponential(1.0)'),2/Math.E], [left+','+right,1.5],
    [left+',weighted(0.5,'+right+')',1], [halves(wide)+','+N,1+phi(1)],
    [halves(wide)+',Dirac(1.0)',1],
  ] as const) close(await density('superpose('+terms+')','1.0'),want);
  close(await density(`superpose(truncate(${N},interval(-inf,0.0)),truncate(${N},interval(0.0,inf)))`,'0.0'),2*phi(0));
  close(await density(`superpose(${halves(wide)})`,'0.5'),0.5);
  // Restricting a set whose reference already ends at 1 keeps the crossing.
  close(await density(`superpose(truncate(${U},interval(0.5,1.5)),${right})`,'1.0'),1);
  for (const terms of [U+','+right,right+','+U]) {
    const mixture = `truncate(superpose(${terms}),unitinterval)`;
    close(await density(`superpose(${mixture},${right})`,'1.0'),2);
  }
});

test('an image maps the base reference through a cut', async () => {
  const wide = 'Uniform(interval(0.0,2.0))';
  const a = 'truncate('+wide+',unitinterval)', b = 'truncate('+wide+',interval(1.0,2.0))';
  for (const [map,x,expected] of [['2.0*_','2.0',0.5],['exp(_)','exp(1.0)',1/Math.E]] as const) {
    close(await density(`superpose(pushfwd(fn(${map}),${a}),pushfwd(fn(${map}),${b}))`,x),expected);
  }
  const beta = 'Beta(1.0,1.0)';
  for (const m of [`pushfwd(fn(_+1.0),${beta})`,`locscale(${beta},1.0,1.0)`,'Uniform(interval(1.0,2.0))']) {
    close(await density(`superpose(${beta},${m})`,'1.0'),2);
    close(await density(`superpose(truncate(${beta},interval(0.5,1.0)),${m})`,'1.0'),2);
  }
});

test('cut boxes retain the base volume and product factors', async () => {
  const cube = 'cartpow(unitinterval,2)';
  const a = `truncate(Uniform(cartpow(interval(0.0,2.0),2)),${cube})`;
  const b = 'weighted(0.25,Uniform(cartpow(interval(1.0,2.0),2)))';
  close(await density(`superpose(${a},${b})`,'[1.0,1.0]'),0.5);
  const N = 'iid(Normal(0.0,1.0),2)';
  const cut = 'cartprod(interval(1.0,2.0),unitinterval)';
  close(await density(`superpose(truncate(${N},${cube}),truncate(${N},${cut}))`,'[1.0,0.5]'),2*phi(1)*phi(0.5));
  const plane = `truncate(Lebesgue(cartpow(reals,2)),${cube})`;
  close(await density(`superpose(${plane},Lebesgue(${cut}))`,'[1.0,0.5]'),2);
});

test('truncation intersects each summand support and retains its volume', async () => {
  const box = 'Uniform(cartpow(interval(2.0,4.0),2))';
  const cut = 'cartpow(interval(0.0,3.5),2)';
  const sum = 'superpose('+simplex+','+box+')';
  close(await density('pushfwd(fn(2.0 .* _),truncate('+sum+','+cut+'))','[6.0,6.0]'),1/16);
  close(await density('pushfwd(fn(2.0 .* _),truncate('+sum+','+cut+'))','[0.5,1.5]'),1/2);
  close(await density('superpose(truncate('+simplex+','+cut+'),'+box+')','[3.0,3.0]'),1/4);
  for (const r of [0,0.6]) {
    const cov = 'rowstack([[1.0,'+r+'],['+r+',1.0]])';
    const law = 'superpose('+simplex+',truncate(MvNormal([0.0,0.0],'+cov+'),cartpow(interval(0.6,1.0),2)))';
    close(await density(law,'[0.8,0.8]'),Math.exp(-0.64/(1+r))/(2*Math.PI*Math.sqrt(1-r*r)));
    close(await density(law,'[0.25,0.75]'),1);
  }
});

test('repeated nonlinear terms cancel before the kernel location test', async () => {
  const prefix = 'mu=elementof(reals)\nK=functionof(Dirac(0.25+exp(mu)-exp(mu)),mu)';
  close(await density('K(0.4)','0.25',prefix),1);
  close(await density('K(0.4)','0.5',prefix),0);
  await assert.rejects(density('K(0.4)','0.25',prefix.replace('-exp(mu)','-exp(0.4)')),
    /uncountably/);
});

test('a proved overlap conflict takes precedence over an unresolved pair', async () => {
  const laws = ['Uniform(cartpow(interval(2.0,4.0),[2,2]))','LKJ(2,1.0)','Uniform(cartpow(interval(-1.0,1.0),[2,2]))'];
  for (const [a,b,c] of [laws,laws.slice().reverse()]) {
    await assert.rejects(density(`superpose(${a},${b},${c})`,'eye(2)'),/no common reference/);
    await assert.rejects(density(`superpose(superpose(${a},${b}),${c})`,'eye(2)'),/no common reference/);
  }
});
