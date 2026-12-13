'use strict';

// Interweave a scale update with a BaLLS path. The graph suggests useful
// changes of variables. It never substitutes for the full posterior score.
import type { ScaleBlock } from './gradient-types';
const { forEachIRChild } = require('./ir-walk.ts');
const { REGISTRY } = require('./sampler-registry.ts');

type Vector = Float64Array;
type Scale = Pick<ScaleBlock, 'index' | 'bounded'>;

/** Find disjoint s .* z products in the value graph. Follow multiplicative
 * factors so that (s * a ./ b) .* z also works after module expansion. */
function scaleBlocks(graph: any, input: string, point: any, value: any): ScaleBlock[] {
  const resolve = (x: any) => x?.ns === 'self' ? graph.bindings.get(x.name)?.ir : x;
  const scales = new Map<string, Scale>(), vectors = new Map<string, number[]>();
  const indexOf = (x: any) => x?.op === 'get' && x.args[0].name === input ? x.args[1] : null;
  for (const { value: ref } of resolve(point)?.fields ?? []) {
    if (ref.ns !== 'self') continue;
    const x = resolve(ref);
    const indices = graph.fixedValues.get(indexOf(x)?.name)?.data;
    if (indices?.length > 1) {
      vectors.set(ref.name, Array.from(indices, (i: number) => i - 1));
      continue;
    }
    // The free coordinate is log(s) or logit(s / upper).
    const product = x?.op === 'add' && x.args[0].value === 0 ? resolve(x.args[1]) : x;
    const transform = product?.op === 'mul' ? resolve(product.args[1]) : product;
    if (transform?.op !== 'exp' && transform?.op !== 'invlogit') continue;
    const index = indexOf(resolve(transform.args[0]))?.value;
    if (Number.isInteger(index)) scales.set(ref.name, { index: index - 1, bounded: transform.op === 'invlogit' });
  }
  if (!vectors.size || !scales.size) return [];

  const blocks: ScaleBlock[] = [], used = new Set<number>();
  const products = new Map<any, ScaleBlock>();
  const seen = new Map<any, Scale | undefined>();
  function visit(x: any): Scale | undefined {
    if (!x || seen.has(x)) return seen.get(x);
    seen.set(x, undefined);
    let scale: Scale | undefined;
    if (x.ns === 'self') {
      scale = scales.get(x.name) ?? visit(resolve(x));
    } else {
      forEachIRChild(x, visit);
      if (x.op === 'mean') {
        const block = products.get(resolve(x.args[0]));
        if (block && block.coefficients.length > 2) block.centered = true;
      }
      const op = x.op === 'broadcast' ? x.args[0].body?.op : x.op;
      const a = x.args?.at(-2), b = x.args?.at(-1);
      if (op === 'divide') scale = seen.get(a);
      if (op === 'mul' && !(seen.get(a) && seen.get(b))) {
        const factor = seen.get(a) ?? seen.get(b);
        const vector = seen.get(a) ? b : a;
        const coefficients = vector?.ns === 'self' ? vectors.get(vector.name) : undefined;
        if (factor && coefficients) {
          const axes = [factor.index, ...coefficients];
          if (new Set(axes).size !== axes.length || axes.some(i => used.has(i))) return;
          const block = { ...factor, coefficients };
          blocks.push(block);
          products.set(x, block);
          for (const i of axes) used.add(i);
        } else scale = factor;
      }
    }
    seen.set(x, scale);
    return scale;
  }
  visit(value);
  return blocks;
}

/** Keep b = s z fixed. For k standard normal coefficients and a flat
 * scale prior, p(s | b) ∝ s⁻ᵏ exp(−‖b‖²/(2s²)). Hence ‖z‖² | b is χ²(k−1),
 * restricted to the scale support. A draw outside the support leaves
 * that block unchanged. For centered effects use the k−1 contrasts
 * instead, so the squared radius has k−2 degrees of freedom. Draw the
 * remaining mean independently from N(0, 1/k) in variance notation.
 *
 * Other priors and uses of s or z need a Metropolis correction. In
 * (b, log s) coordinates the volume factor is s⁻ᵏ dq/dlog s, where q is
 * the free scale coordinate. The proposal density in log s is proportional
 * to ‖z‖^(k−1) exp(−‖z‖²/2). Multiplying by the reverse/forward ratio
 * leaves a single factor s/s′ and the change in Gaussian energy. Combine
 * all disjoint blocks before scoring the joint proposal once. */
function scaleStep(blocks: ScaleBlock[], score: (x: Vector) => number, random: () => number) {
  const normal = REGISTRY.Normal.randFn.factory(0, 1, { prng: random });
  const proposals = blocks.map(block => {
    const df = block.coefficients.length - (block.centered ? 2 : 1);
    return { ...block, gamma: REGISTRY.Gamma.randFn.factory(df / 2, 1, { prng: random }) };
  });
  return (x: Vector, logp: number) => {
    let y: Vector | undefined;
    let correction = 0;
    for (const { index, bounded, coefficients, gamma, centered } of proposals) {
      const k = coefficients.length;
      let mean = 0;
      if (centered) {
        // Equal coefficients have zero contrast, even away from zero.
        const first = x[coefficients[0]];
        for (const i of coefficients) mean += x[i] - first;
        mean = first + mean / k;
      }
      let before = 0;
      for (const i of coefficients) before += (x[i] - mean) ** 2;
      const after = 2 * gamma();
      if (!(before > 0 && after > 0)) continue;
      const ratio = Math.sqrt(before / after);
      // For a bounded scale the ratio of dq/dlog s is
      // (1 − s/upper) / (1 − s'/upper). A negative denominator is outside.
      const chart = bounded ? -Math.log1p((1 - ratio) * Math.exp(x[index])) : 0;
      if (!Number.isFinite(chart)) continue;
      const delta = Math.log(ratio);
      y ??= x.slice();
      y[index] += delta + chart;
      // When the model takes the mean of the product, keep its contrasts
      // fixed and refresh the orthogonal constant direction from its prior.
      const shift = centered ? normal() / Math.sqrt(k) : 0;
      for (const i of coefficients) y[i] = (x[i] - mean) / ratio + shift;
      correction += chart - delta + 0.5 * (after - before + k * (shift * shift - mean * mean));
    }
    if (!y) return { position: x, logp };
    const value = score(y);
    return Number.isFinite(value) && Math.log(random()) < value - logp + correction
      ? { position: y, logp: value } : { position: x, logp };
  };
}

module.exports = { scaleBlocks, scaleStep };
