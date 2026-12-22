'use strict';

// §06. Pull the box back to the coordinates of the constrained law.
// A single corner has zero mass in positive dimension.
type Bounds = [number, number];
type Relation = 'disjoint' | 'agree' | 'conflict' | 'unknown';

// Compare the bounds to the constraint without rounding a thin slice
// to one point. FastTwoSum retains each residual below the leading part.
function boundDifference(terms: number[], total: number): number {
  const parts = [-total];
  for (let x of terms) {
    if (!Number.isFinite(x)) return x;
    let n = 0;
    for (let y of parts) {
      if (Math.abs(x) < Math.abs(y)) [x, y] = [y, x];
      const sum = x + y;
      if (!Number.isFinite(sum)) return NaN;
      const residual = y - (sum - x);
      if (residual !== 0) parts[n++] = residual;
      x = sum;
    }
    parts.length = n;
    if (x !== 0) parts.push(x);
  }
  return parts[parts.length - 1] ?? 0;
}

function sliceInBox(sum: number, lower: number, upper: number, box: Bounds[], shift?: number[]): Relation {
  if (!box.length || !Number.isFinite(sum)) return 'unknown';
  const lows: number[] = [], highs: number[] = [];
  for (const [i, [a, b]] of box.entries()) {
    const offset = shift?.[i] ?? 0;
    if (Number.isNaN(a) || Number.isNaN(b)) return 'unknown';
    const l = Math.max(a, lower + offset), h = Math.min(b, upper + offset);
    if (l > h) return 'disjoint';
    if (l === h && box.length > 1) return 'agree';
    // Keep the translations as separate terms. Dividing by the scale
    // or rounding a translated bound may turn a slice into a corner.
    lows.push(l, -offset);
    highs.push(h, -offset);
  }
  const lo = boundDifference(lows, sum), hi = boundDifference(highs, sum);
  if (Number.isNaN(lo) || Number.isNaN(hi)) return 'unknown';
  if (lo > 0 || hi < 0) return 'disjoint';
  if ((lo === 0 || hi === 0) && box.length > 1) return 'agree';
  return 'conflict';
}

// An annotated inverse does not say where the free entries went.
// Transposition is a known permutation. Derived cell maps keep the axes.
function matrixAction(bij: any) {
  const f = bij?.fForward;
  if (f?.body?.op === 'transpose' && f.body.args?.[0]?.kind === 'ref'
      && f.body.args[0].name === f.paramName) return 'transpose';
  if (bij?.derived) {
    // A common scalar function preserves symmetry, even when broadcast.
    const uniform = (x:any):boolean => x?.kind === 'lit' || (x?.kind === 'ref' && x.name === f?.paramName)
      || (x?.op === 'broadcast' && x.args.slice(1).every(uniform));
    return uniform(f?.body) ? 'same' : 'cell';
  }
  if (bij?.registryName === 'diagonal_affine') return bij.paramIRs?.shiftVector ? 'cell' : 'same';
  if (f?.body?.kind === 'ref' && f.body.name === f.paramName) return 'same';
  return 'unknown';
}

function triangle(n: number, diagonal: boolean, transposed = false): number[] {
  if (!Number.isInteger(n) || n < 1) throw new Error('density: unsupported matrix coordinate layout');
  const indices = [];
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < i + Number(diagonal); j++) indices.push(transposed ? j * n + i : i * n + j);
  }
  return indices;
}

module.exports = { sliceInBox, triangle, matrixAction };
