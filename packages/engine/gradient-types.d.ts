export type ValueGrad = (position: Float64Array) => { value: number; grad: ArrayLike<number> };
export type Point = { position: Float64Array; value: number; grad: Float64Array };
export type Pair = { s: Float64Array; y: Float64Array; sy: number };

/** Products with the likelihood Jacobian weighted by the square root of its information. */
export type Response = {
  dimension: number;
  observations: number;
  forward: (v: Float64Array) => Float64Array;
  transpose: (v: Float64Array) => Float64Array;
};
