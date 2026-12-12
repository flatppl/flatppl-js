export type ValueGrad = (position: Float64Array) => { value: number; grad: ArrayLike<number> };
export type Point = { position: Float64Array; value: number; grad: Float64Array };
export type Pair = { s: Float64Array; y: Float64Array; sy: number };

/** Products with the likelihood Jacobian weighted by the square root of its information. */
export type Response = {
  dimension: number;
  observations: number;
  // Finite response and its adjoint away from the expansion point, for geoVI.
  geometry?: {
    at: (q: Float64Array) => Float64Array;
    forward: (q: Float64Array, v: Float64Array) => Float64Array;
    transpose: (q: Float64Array, v: Float64Array) => Float64Array;
    local: boolean;
    reject?: (error: unknown, q: Float64Array) => number;
  };
  forward: (v: Float64Array) => Float64Array;
  transpose: (v: Float64Array) => Float64Array;
};
