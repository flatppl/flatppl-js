import {test} from 'node:test';
import assert from 'node:assert/strict';
import {analyze, association, diagnostics, paired, shortest} from '../src/run-statistics.ts';
import type {Series, Slice, Run, AnalysisTools} from '../src/run-statistics.ts';

test('shortest intervals include the requested empirical mass and preserve tied atoms', () => {
  const s = {x:Float64Array.of(-10,1,1,2,12),weight:(i:number) => [.1,.35,.2,.3,.05][i]} as Series;
  assert.deepEqual(shortest(s,.55),[1,1]);
  assert.deepEqual(shortest(s,.8),[1,2]);
  assert.deepEqual(shortest(s,1),[-10,12]);
  assert.throws(()=>shortest(s,0),/mass/);
});

test('within-run contrasts and correlations respect row alignment and nonuniform weights', () => {
  const a = Float64Array.of(0,1,2), b = Float64Array.of(2,1,0);
  assert.deepEqual(paired(a,b,'−'),Float64Array.of(-2,0,2));
  assert.throws(()=>paired(a,b,'÷'),/row 3/);
  const summary = {mean:1,sd:Math.sqrt(.5)} as Series;
  const slice = {weights:Float64Array.of(.25,.5,.25),columns:new Map([['a',a],['b',b]]),
    stats:new Map([['a',summary],['b',summary]])} as Slice;
  assert.equal(association(slice,'a','b',true),-.5);
  assert.ok(Math.abs(association(slice,'a','b')+1)<1e-14);
});

test('conditioning retains the weighted mass, with a separate empty result when no rows match', async () => {
  const run = {n:3, keys:['a'], generated:[], column:async()=>Float64Array.of(2,1,3),
    weights:Float64Array.of(.5,.4,.1),diagnostics:{nSamples:8}} as unknown as Run;
  const filter = {key:'a',op:'between' as const,cut:1,high:2};
  const slice = await analyze(run,0,[],filter,new Map(),{} as AnalysisTools);
  assert.equal(slice.mass,.9);
  assert.deepEqual(slice.weights,Float64Array.of(.5/.9,.4/.9,0));
  const empty = await analyze(run,0,['a'],{...filter,cut:4,high:5},new Map(),{} as AnalysisTools);
  assert.equal(empty.mass,0);
  assert.equal(empty.stats.size,0);
  assert.equal(diagnostics(run)['Sampler draws'],8);
  assert.equal(diagnostics(run)['Saved rows'],3);
});
