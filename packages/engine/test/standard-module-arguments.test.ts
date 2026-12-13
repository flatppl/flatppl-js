'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const T = require('../types.ts');
const stdmod = require('../standard-modules.ts');
const V = require('../value.ts');
const { makeMatCtx } = require('./_materialise-helpers.ts');

// A small external descriptor exercises argument binding without depending
// on any particular standard-module numerical algorithm.
const mat = T.array(2, ['%dynamic', '%dynamic'], T.COMPLEX);
stdmod.registerStandardModule({ name: 'binding-test', compat: '0.1', bindings: new Map<string, any>([
  ['add', { kind: 'function', sig: T.funcType([
    { name: 'x', type: T.REAL }, { name: 'y', type: T.REAL, fixed: true }, { name: 'b', type: T.REAL },
    { name: 'c', type: T.REAL },
  ], T.REAL), impl: (x: number, y: number, b: number, c: number) => x + y + b + c }],
  ['basis', { kind: 'function', sig: T.funcType([
    { name: 'x', type: T.REAL }, { name: 'degree', type: T.INTEGER, fixed: true },
    { name: 'order', type: T.INTEGER, fixed: true },
  ], T.REAL), impl: (x: any, degree: any, order: number) => V.asValue(x).data[0] + V.asValue(degree).data[0] + V.asValue(order).data[0] }],
  ['solve', { kind: 'function', sig: { ...T.funcType([
    { name: 'A', type: mat }, { name: 'b', type: T.any() },
  ], T.array(1, ['%dynamic'], T.COMPLEX)), rhsResult: { input: 'b' } },
  realResult: T.array(1, ['%dynamic'], T.REAL), impl: (_a: any, b: any) => V.asValue(b) }],
]) });
const HEAD = 'm=standard_module("binding-test","0.1")\n';

test('standard functions require explicit flags, cutoffs, orders and extrapolation', () => {
  const prelude = `
e=standard_module("ext-linear-algebra","0.1")
s=standard_module("splines","0.1")
A=eye(2)
b=[0.,1.]
`;
  for (const call of [
    'e.solve_triangular(A,b)', 'e.solve_triangular(A=A,b=b,lower=true)',
    'e.solve_triangular.(A=[A],b=[b],lower=true)', 'e.pinv(A,-1.)',
    'e.rank((A=A,rtol=-1.))', 'e.lstsq(A,b)', 's.bspline_derivative(0.,b,0)',
    's.bspline_penalty(b,0)', 's.interp_linear(0.,b,b)',
    's.interp_cubic(0.,b,b)', 's.interp_pchip(0.,b,b)',
  ]) {
    const { diagnostics } = require('..').processSource(prelude + 'result=' + call);
    assert.ok(diagnostics.some((d: any) => d.severity === 'error'), call);
  }
});

test('module inputs bind through aliases, records and broadcasts', async () => {
  const { ctx } = makeMatCtx(HEAD + `
f=m.add
a=f(1,0,2,3)
b=f(x=1,y=0,c=10,b=2)
c=f(record(x=1,y=0,c=10,b=2))
d=f.([1,2],0,2,3)
e=f.(x=[1,2],y=0,c=10,b=2)
r=load_module("binding.flatppl")
g=r.add
h=g(1,0,2,3)
`, { sampleCount: 1, bundle: { sources: { 'binding.flatppl': HEAD + 'add=m.add' } } });
  const invalid = require('..').processSource(HEAD + 't=elementof(reals)\na=m.add(1,t,2,3)');
  assert.ok(invalid.diagnostics.some((d: any) => d.message.includes('argument "y" must be fixed')));
  for (const [name, expected] of Object.entries({ a: [6], b: [13], c: [13], d: [6, 7], e: [13, 14], h: [6] })) {
    assert.deepEqual(Array.from((await ctx.getMeasure(name)).samples), expected);
  }
});

test('module RHS refinement preserves matrix shape and numeric promotion through exports', async () => {
  const { ctx } = makeMatCtx(HEAD + `
A=rowstack([[1,0],[0,1]])
B=rowstack([[1,2],[3,4]])
f=m.solve
X=f(A,B)
y=linsolve(X,[1.0,2.0])
r=load_module("binding.flatppl")
z=r.solve(A,[1,2])
`, { sampleCount: 1, bundle: { sources: { 'binding.flatppl': HEAD + 'solve=m.solve' } } });
  assert.deepEqual(Array.from((await ctx.getMeasure('X')).samples), [1, 2, 3, 4]);
  assert.deepEqual(Array.from((await ctx.getMeasure('y')).samples), [0, .5]);
  assert.deepEqual(Array.from((await ctx.getMeasure('z')).samples), [1, 2]);
});


test('fixed spline-style degree/order fields keep their phase through record and broadcast normalization', async () => {
  const { ctx } = makeMatCtx(HEAD + `
t~Normal(0,1)
args=record(x=t,degree=2,order=1)
alias=args
a=m.basis(alias)
b=m.basis.([t,t],2,0)
c=m.basis.(table(x=[1,2],degree=[2,2],order=[0,0]))
d=m.basis.(x=[t,t],degree=[2,2],order=1)
`, { sampleCount: 1 });
  const t = (await ctx.getMeasure('t')).samples[0];
  assert.deepEqual(Array.from((await ctx.getMeasure('a')).samples), [t + 3]);
  assert.deepEqual(Array.from((await ctx.getMeasure('b')).samples), [t + 2, t + 2]);
  assert.deepEqual(Array.from((await ctx.getMeasure('c')).samples), [3, 4]);
  assert.deepEqual(Array.from((await ctx.getMeasure('d')).samples), [t + 3, t + 3]);
  for (const [call, input] of [
    ['m.basis(record(x=1,degree=n,order=0))', 'degree'],
    ['m.basis(record(x=1,degree=2,order=n))', 'order'],
    ['m.basis.([1],[n],0)', 'degree'],
    ['m.basis.(x=[1],degree=[n],order=0)', 'degree'],
    ['m.basis.(table(x=[1],degree=[2],order=[n]))', 'order'],
  ]) {
    const result = require('..').processSource(HEAD + 'n=elementof(integers)\nbad=' + call);
    assert.ok(result.diagnostics.some((d: any) => d.message.includes('argument "' + input + '" must be fixed')), call);
  }
});
