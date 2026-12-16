import type { Response, ValueGrad } from './gradient-types';

export type MinuitOptions = {
  method: 'migrad' | 'minimize' | 'simplex';
  numerical?: boolean;
  scan?: boolean;
  strategy?: 0 | 1 | 2;
  steps?: (number | undefined)[];
  tolerance?: number;
  maxCalls?: number;
};

export type Problem = {
  initial: Float64Array;
  lower: Float64Array;
  upper: Float64Array;
  valueGrad: ValueGrad;
  fisher?: (q: Float64Array) => Response;
  poisson?: {
    factor: (mode: Float64Array, order: number[]) => Float64Array;
    score: (q: Float64Array) => number;
  };
  maxIterations?: number;
  tolerance?: number;
  preconditioner?: Float64Array;
};
export type Mode = {
  position: Float64Array;
  value: number;
  converged: boolean;
  status: string;
  iterations: number;
  evaluations: number;
};
export type Curvature = {
  free: number[];
  factor: Float64Array;
  logDet: number;
  covariance: Float64Array;
};
export type Curve = {
  x: number[];
  y: number[];
  lower: number;
  upper: number;
  note?: string;
};
export type Contour = {
  mass: number;
  limit: number;
  points: number[][];
  note?: string;
};
export type Profile = { index: number; curve?: Curve; warning?: string };
export type ContourProfile = { curve: Curve; lower: number; upper: number; note?: string };
export type ProfileGrid = {
  x: Float64Array;
  y: Float64Array;
  deviance: Float64Array;
  best: [number, number];
};
