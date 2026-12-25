'use strict';

// §06. A location augments a reference even when its weight is zero.
// Keep product factors separate. A coordinate slice need not be a point.
const support = require('./reference-support.ts');
const sampler = require('./sampler.ts');
const primitives = require('./density-prims.ts');
const values = require('./value.ts');
const coordinates = require('./coordinate-reference.ts');
const shared = require('./ir-shared.ts');

type Reference = {
  kind: 'real' | 'count' | 'point' | 'stdsimplex' | 'zerosum' | 'LKJ' | 'LKJCholesky' | 'symmetric' | 'unknown';
  atoms: any[] | null; // null means the locations depend on an unresolved input
  parts?: Reference[];
  product?: boolean; // independent factors, distinct from the layout of a single set
  keys?: string[];
  size?: number;
  lower?: number;
  upper?: number;
  shape?: number[];
  box?: [number, number][] | null;
  restriction?: Box | null;
  uncut?: Reference; // reference before restricting the nonzero density
  pullback?: (intervals: number[][]) => number[][] | null;
  alternatives?: Reference[];
  empty?: boolean;
  crossing?: number[][];
  moved?: boolean;
  transposed?: boolean;
  asymmetric?: boolean;
  plane?: { scale: number[]; shift: number[] };
};

const real: Reference = { kind: 'real', atoms: [] };
const line: Reference = { ...real, lower: -Infinity, upper: Infinity };
const count: Reference = { kind: 'count', atoms: [] };
const unknown: Reference = { kind: 'unknown', atoms: null };

// Only these two analyses depend on the expression alone. A full reference
// can move with the current parameter or the surrounding kernel.
function byExpression<T>(read: (node: any) => T) {
  const cache = new WeakMap<object,T>();
  return (node:any):T => {
    if (!node || typeof node !== 'object') return read(node);
    if (cache.has(node)) return cache.get(node)!;
    const result = read(node);
    cache.set(node,result);
    return result;
  };
}

const constant = byExpression((node: any): any => {
  if (node?.kind === 'lit') return node.value;
  if (node?.kind === 'ref' || node?.op === 'functionof') return null;
  const x = shared.resolveConstant(node, new Map(), new Set());
  if (x != null) return x;
  // A parameter expression is not closed. Evaluating it in the empty
  // environment would throw on every likelihood evaluation.
  if (shared.collectSelfRefs(node, true, true).size) return null;
  try {
    const value = sampler.evaluateExpr(node, {});
    return values.isValue(value) && value.shape.length
      ? Array.from(values._logicalDense(value).data) : plain(value);
  } catch {
    return null;
  }
});

// Retain the identity of a kernel input throughout an expression.
// Repeated occurrences of the same input must take the same value.
const locations = byExpression(readLocations);
function readLocations(node: any): any[] | null {
  const inputs = new Map<string, string>();
  const bounds = new Map<string, number[]>();
  const walk = require('./ir-walk.ts');
  const input = (n: any) => n.kernelInput;
  walk.walkIR(node, (n: any) => {
    const p = input(n);
    if (p) inputs.set(p.name, p.domain);
    if (p?.bounds) bounds.set(p.name, p.bounds);
  });
  const point = (n: any): any[] | null => {
    if (n?.op === 'record') {
      const pairs = n.fields.map((f: any) => [f.name,constant(f.value)]);
      return pairs.every(([,v]: any) => v != null) ? [Object.fromEntries(pairs)] : null;
    }
    const x = constant(n);
    return Number.isFinite(x) || typeof x === 'boolean' || Array.isArray(x) ? [x] : null;
  };
  if (!inputs.size) return point(node);
  // A vector is fixed exactly when every coordinate has a singleton image.
  // Never take a Cartesian product of ranges that may share an input.
  if (!input(node) && node.op === 'vector') {
    const parts = node.args.map(locations);
    if (parts.every((a: any) => a?.length === 1 && !a[0]?.lattice)) {
      return [parts.map((a: any) => a[0])];
    }
  }
  // One real input can already supply uncountably many locations.
  // Check these before returning an unresolved lattice for another input.
  const continuous = (domain:string) => ['reals','nonnegreals','posreals','unitinterval','interval','nontrivialInterval'].includes(domain);
  // A point law alone needs countability. Comparing its reference with a
  // continuous summand additionally needs the exact set of attained points.
  const rounding: any[] = [];
  const bare = new Set<string>();
  const scan = (n: any) => {
    if (input(n)) bare.add(input(n).name);
    else if (['floor', 'ceil', 'round'].includes(n.op) && n.args?.length === 1) rounding.push(n);
    // A predicate has two possible results. A conditional selects from
    // the union of its branch images, regardless of the predicate's inputs.
    else if (n.op === 'ifelse') n.args.slice(1).forEach(scan);
    else if (!['lt', 'le', 'gt', 'ge', 'equal', 'unequal', 'in'].includes(n.op)) walk.forEachIRChild(n, scan);
  };
  scan(node);
  const ordered = [...inputs].sort((a,b) => Number(continuous(b[1])) - Number(continuous(a[1])));
  let choices = [node];
  for (const [name, domain] of ordered) {
    const isInput = (n: any) => input(n)?.name === name;
    let range: any[];
    if (domain === 'booleans') range = [false,true];
    else if (domain === 'integers' && ['get','get0'].includes(node.op) && isInput(node.args[1])
        && node.args[0]?.op === 'vector') {
      range = node.args[0].args.map((_: any, i: number) => i + Number(node.op === 'get'));
    } else {
      const linear = (n: any, variable = isInput): [number,number] | null => {
        if (variable(n)) return [1,0];
        // Hold the other arguments fixed. A nonzero slope on even
        // one such slice suffices. Combine repeated uses of this input.
        let depends = false;
        walk.walkIR(n, (other:any) => { if (variable(other)) depends = true; });
        if (!depends) {
          const v = constant(n);
          return Number.isFinite(v) ? [0,v] : null;
        }
        if (n.op === 'mul' && n.args.some((arg: any) =>
          arg.kind === 'lit' && !input(arg) && arg.value === 0)) return [0, 0];
        if (n.op === 'neg') {
          const a = linear(n.args[0], variable);
          return a && [-a[0],-a[1]];
        }
        if (!['add','sub','mul','divide'].includes(n.op)) return null;
        const a = linear(n.args[0], variable), b = linear(n.args[1], variable);
        if (!a || !b) return null;
        if (n.op === 'add') return [a[0]+b[0],a[1]+b[1]];
        if (n.op === 'sub') return [a[0]-b[0],a[1]-b[1]];
        if (n.op === 'mul' && (!a[0] || !b[0])) return [a[0]*b[1]+a[1]*b[0],a[1]*b[1]];
        if (n.op === 'divide' && !b[0] && b[1]) return [a[0]/b[1],a[1]/b[1]];
        return null;
      };
      if (continuous(domain)) {
        if (rounding.length && !ordered.some(([id, type]) => continuous(type) && bare.has(id))) {
          // A single affine image of a rounded affine argument is a lattice.
          // Its index range follows from monotonicity on the input interval.
          if (rounding.length !== 1 || bare.size) return null;
          const round = rounding[0], arg = round.args[0];
          const image = linear(node, n => n === round);
          if (!image) return null;
          if (!image[0]) return [image[1]];
          const affine = linear(arg);
          if (domain === 'reals' && affine?.[0] && Number.isFinite(affine[1])) return [{ lattice: image }];
          if (!affine || inputs.size !== 1) return null;
          if (!affine[0]) return point(node);
          const limits = bounds.get(name) ?? (domain === 'unitinterval' ? [0, 1]
            : domain === 'posreals' || domain === 'nonnegreals' ? [0, Infinity] : null);
          if (!limits) return null;
          const op = round.op === 'round' ? require('./value-ops.ts')._roundEven
            : round.op === 'floor' ? Math.floor : Math.ceil;
          const [a, b] = limits.map((x: number) => affine[0]*x + affine[1]);
          let lo = op(Math.min(a,b)), hi = op(Math.max(a,b));
          if (domain === 'posreals') {
            // At the excluded endpoint take the one-sided limit.
            if (b > a) lo = round.op === 'round' ? Math.floor(a + 0.5) : Math.floor(a) + Number(round.op === 'ceil');
            else hi = round.op === 'round' ? Math.ceil(a - 0.5) : Math.ceil(a) - Number(round.op === 'floor');
          }
          return [{ lattice: image, lo, hi }];
        }
        // Countable-to-one maps preserve an uncountable set of locations.
        // A finite choice between constants may move but stays countable.
        const varies = (n:any): boolean => {
          // A supplied expression stands for one whole kernel input.
          if (isInput(n)) return true;
          // A countable shift cannot make an uncountable image countable.
          if (n.op === 'add' || n.op === 'sub') {
            if (rounding.includes(n.args[0])) return varies(n.args[1]);
            if (rounding.includes(n.args[1])) return varies(n.args[0]);
          }
          if (domain === 'reals' && n.op === 'ifelse') {
            const [cond, yes, no] = n.args;
            // A nonconstant affine comparison splits the real line into
            // two intervals, each with nonempty interior.
            if (['gt','ge','lt','le'].includes(cond.op)) {
              const a = linear(cond.args[0]), b = linear(cond.args[1]);
              if (!a || !b || a[0] === b[0]) return false;
              return !!linear(yes)?.[0] || !!linear(no)?.[0];
            }
          }
          // A sequence of nonzero scales stays injective even when
          // multiplying its coefficients would underflow to zero.
          if (n.op === 'mul' || n.op === 'divide') {
            for (const i of n.op === 'mul' ? [1,0] : [1]) {
              const factor = n.args[i];
              if (factor.kind === 'lit' && !input(factor) && Number.isFinite(factor.value) && factor.value !== 0) {
                return varies(n.args[1-i]);
              }
            }
          }
          const a = linear(n);
          if (a) return a[0] !== 0;
          if (n.op === 'vector') return n.args.some(varies);
          if (n.op === 'record') return n.fields.some((f:any) => varies(f.value));
          if (n.args?.length === 1 && (n.op === 'abs'
              || require('./bijection-registry.ts').ELEMENTARY_BIJECTIONS[n.op])) return varies(n.args[0]);
          if (n.op === 'mul' && n.args.every(isInput)) return true;
          if (n.op === 'pow') {
            const p = constant(n.args[1]);
            return Number.isFinite(p) && p !== 0 && varies(n.args[0]);
          }
          return false;
        };
        if (domain !== 'interval' && varies(node)) {
          throw new Error('density: no density exists for a kernel with uncountably many point locations');
        }
        const fixed = linear(node);
        if (fixed && !fixed[0] && inputs.size === 1) return [fixed[1]];
        // Equal nonlinear terms with opposite signs cancel as functions,
        // even when a single term has an uncountable range.
        if (!fixed && ['add','sub','neg'].includes(node.op)) {
          const { irStructuralEq } = require('./typeinfer.ts');
          const terms: {expr:any, sign:number}[] = [];
          const pending = [{expr:node,sign:1}];
          let offset = 0;
          while (pending.length) {
            const {expr,sign} = pending.pop()!;
            if (expr.op === 'add' || expr.op === 'sub') {
              pending.push({expr:expr.args[0],sign},{expr:expr.args[1],sign:expr.op==='sub' ? -sign : sign});
            } else if (expr.op === 'neg') {
              pending.push({expr:expr.args[0],sign:-sign});
            } else {
              const affine = linear(expr);
              if (affine?.[0] === 0) {
                offset += sign*affine[1];
                continue;
              }
              const i = terms.findIndex(t => t.sign === -sign && irStructuralEq(t.expr,expr));
              if (i < 0) terms.push({expr,sign});
              else terms.splice(i,1);
            }
          }
          if (!terms.length && Number.isFinite(offset) && inputs.size === 1) return [offset];
          if (domain !== 'interval' && terms.length === 1 && varies(terms[0].expr)) {
            throw new Error('density: no density exists for a kernel with uncountably many point locations');
          }
        }
        // No real input reaches the result except through a map with a
        // countable image. The exact support may still be unknown.
        if (!ordered.some(([id, type]) => continuous(type) && bare.has(id))) return null;
        throw new Error('density: unsupported kernel with unresolved point locations');
      }
      const a = linear(node);
      if (a && inputs.size === 1) {
        if (!a[0]) return [a[1]];
        if (domain === 'integers') return [{ lattice: a }];
      }
      return null;
    }
    choices = choices.flatMap(n => range.map(value => walk.mapIR(n, (v: any) =>
      isInput(v) ? { kind: 'lit', value } : v)));
  }
  const points = choices.map(point);
  return points.every(Boolean) ? points.flat() : null;
}

function product(parts: Reference[], keys?: string[]): Reference {
  if (parts.length === 1 && !keys) return { ...parts[0], product:true };
  const uncut = parts.some(p => p.uncut) ? product(parts.map(p => p.uncut ?? p),keys) : undefined;
  return { kind: 'real', product:true, parts, keys, atoms: [], uncut, empty:parts.some(p => p.empty) };
}

function power(ref: Reference, n: number): Reference {
  const shape = [n, ...(ref.shape ?? (ref.size != null ? [width(ref)] : []))];
  // A homogeneous product of scalar Lebesgue factors needs no per-cell storage.
  if (!ref.parts && !hasAtoms(ref) && !constrained(ref)) return {
    ...ref, shape, product:true, size: n * width(ref), box: ref.box ? Array(n).fill(ref.box).flat() : ref.box,
    uncut: ref.uncut && power(ref.uncut,n),
  };
  return { ...product(Array(n).fill(ref)), shape };
}

function supportReference(set: any): Reference {
  switch (set?.kind) {
    case 'interval': return { ...real, lower: set.lo, upper: set.hi };
    case 'power': return power(supportReference(set.elem), set.n);
    case 'record': return product(set.fields.map((f: any) => supportReference(f.support)),
      set.fields.map((f: any) => f.name));
    case 'product': return product(set.parts.map(supportReference));
    case 'vectorset': if (set.set === 'stdsimplex' || set.set === 'zerosum') {
      return { kind: set.set, size: set.n, atoms: [] };
    }
  }
  if (!set) return unknown;
  return real;
}

// A structural projection retains the selected factors. Repeated indices
// do not create independent copies, and a coupled base needs a marginal.
function projection(fn: any, resolve?: (name: string) => any) {
  const d = require('./derivations.ts');
  const map = fn?.kind === 'ref' ? resolve?.(fn.name) : fn;
  return d.fieldProjectionSelector(map) ?? d.indexProjectionSelector(map);
}

function retained(base: Reference, sel: any): Reference {
  const { parts, keys } = base;
  if (!parts || base.pullback || sel.prefix?.length) return unknown;
  const indices: number[] = sel.names
    ? sel.names.map((name: string) => keys?.indexOf(name) ?? -1)
    : sel.indices.map((i: number) => i - 1);
  if (new Set(indices).size !== indices.length || indices.some(i => !parts[i])) return unknown;
  if (sel.bare) return parts[indices[0]];
  return product(indices.map(i => parts[i]), sel.names);
}

function describe(ir: any, resolve?: (name: string) => any, env: any = {}, columns?: any): Reference {
  const fixed = (x: any): any => {
    if (x?.kind === 'ref') {
      if (env[x.name] != null) return plain(env[x.name]);
      // A likelihood may supply the same endpoint in every row.
      // A varying column cannot establish a single box for the batch.
      const col = columns?.[x.name];
      if (Number.isFinite(col?.[0]) && col.every?.((v:number) => v === col[0])) return col[0];
    }
    return constant(x);
  };
  // Long chains of named weights keep one reference.
  while (ir) {
    if (ir.kind === 'ref') ir = resolve?.(ir.name);
    else if (ir.op === 'weighted' || ir.op === 'logweighted') {
      const weight = ir.fromNormalize ? null : fixed(ir.args[0]);
      if (Number.isNaN(weight)) throw new Error(ir.op + ': the weight evaluated to NaN');
      if (weight === (ir.op === 'weighted' ? 0 : -Infinity)) {
        return { ...describe(ir.args[1],resolve,env,columns), empty:true };
      }
      ir = ir.args[1];
    } else if (ir.op === 'tilt' || ir.op === 'bayesupdate') ir = ir.args[1];
    else if (['normalize','draw','lawof'].includes(ir.op)) ir = ir.args[0];
    else break;
  }
  if (!ir) return unknown;
  const recur = (n: any) => describe(n, resolve, env, columns);
  const args = ir.args || [];
  switch (ir.op) {
    case 'Dirac': {
      const node = ir.kwargs?.value ?? args[0];
      const atoms = locations(node);
      const size = Array.isArray(atoms?.[0]) ? atoms[0].length : undefined;
      return { kind: 'point', size, atoms };
    }
    case 'Dirichlet': {
      const alpha = ir.kwargs?.alpha ?? args[0];
      return { kind: 'stdsimplex', size: fixed(alpha)?.length ?? (alpha?.op === 'vector' ? alpha.args.length : undefined), atoms: [] };
    }
    case 'Wishart': case 'InverseWishart': {
      const shape = primitives.multivariateShape(ir.op);
      const params = primitives.bindMultivariateParams(ir.op,ir.args,ir.kwargs);
      try {
        const size = shape.sizeFrom(Object.fromEntries(Object.entries(params).map(([k,v]) => [k,sampler.evaluateExpr(v,env)])));
        return { kind: 'symmetric', size, atoms: [], shape: [size,size] };
      } catch { return unknown; }
    }
    case 'LKJ': case 'LKJCholesky':
      {
        const size = fixed(ir.kwargs?.n ?? args[0]);
        return size > 0 ? { kind: ir.op, size, atoms: [], shape: [size,size] } : unknown;
      }
    case 'Uniform': case 'Lebesgue': {
      const set = ir.vectorSet ? { kind: 'vectorset', ...ir.vectorSet } : support.resolveSupport(support.supportArg(ir), fixed,
        (n: any) => resolve?.(n.name));
      // A varying interval bound hides the endpoints, not the reference
      // family. It gives no evidence about overlap with a constrained set.
      if (!set && support.supportArg(ir)?.op === 'interval') return real;
      const ref = supportReference(set);
      return ref.product ? { ...ref, product:false } : ref;
    }
    case 'Counting': case 'Multinomial': case 'BinnedPoissonProcess': return count;
    case 'truncate': {
      const base = recur(args[0]);
      const cut = supportReference(support.resolveSupport(args[1], fixed, (n:any) => resolve?.(n.name)));
      return restrict(base, bounds(cut));
    }
    case 'pushfwd': case 'locscale': {
      const base = recur(args[ir.op === 'pushfwd' ? 1 : 0]);
      if (ir.op === 'pushfwd' && !ir.bijection) {
        const sel = projection(args[0], resolve);
        if (sel) return retained(base, sel);
      }
      return image(base, ir.bijection, env);
    }
    case 'relabel': {
      const base = recur(args[0]);
      const keys = args[1]?.op === 'vector' ? args[1].args.map(constant) : constant(args[1]);
      if (!Array.isArray(keys)) return base;
      if (base.kind === 'point') {
        // Relabel the location itself. Its projections are not atoms.
        const atoms = base.atoms?.map(x => Object.fromEntries(keys.map((k:string,i:number) => [k,Array.isArray(x) ? x[i] : x]))) ?? null;
        return { ...base, atoms, keys };
      }
      if (base.parts) {
        const parts = base.parts.length === keys.length ? base.parts : flatFactors(base).parts;
        return parts?.length === keys.length ? product(parts, keys) : unknown;
      }
      // A one-cell power can share its scalar descriptor. Keep its
      // point locations when attaching the field name.
      if (keys.length === 1 && width(base) === 1) return product([base], keys);
      if (base.kind === 'real') return product(keys.map(() => real), keys);
      return { ...base, keys };
    }
    case 'iid': {
      const base = recur(args[0]);
      const size = args[1]?.op === 'vector' ? args[1].args.map(constant) : constant(args[1]);
      const n = Array.isArray(size) ? size.reduce((a, b) => a * b, 1) : size;
      if (Number.isSafeInteger(n) && n >= 0) {
        const ref = power(base,n);
        return Array.isArray(size) ? { ...ref, shape: [...size, ...ref.shape!.slice(1)] } : ref;
      }
      if (base === real || base === count) return base;
      return unknown;
    }
    case 'record': case 'joint': return ir.fields
      ? product(ir.fields.map((f: any) => recur(f.value)), ir.fields.map((f: any) => f.name))
      : product(args.map(recur));
    case 'select': case 'superpose': return common((ir.branches ?? args).map(recur));
    case 'broadcast': {
      const head = args[0];
      const name = head?.name ?? head?.value;
      const column = fixed(args[1] ?? ir.kwargs?.value ?? ir.kwargs?.support);
      if (name === 'Uniform' && Array.isArray(column)) {
        return product(column.map(value => recur({ kind:'call', op:name, args:[{ kind:'lit', value }] })));
      }
      if (name === 'Dirac') {
        return column?.length ? product(Array.from(column, x => ({ kind: 'point', atoms: [x] }))) : { kind:'point', atoms:null };
      }
      if (head?.op === 'functionof') {
        const body = recur(head.body);
        if (body.kind === 'count') return count;
        return column?.length ? power(body,column.length) : unknown;
      }
      return name ? recur({ kind: 'call', op: name, args: args.slice(1), kwargs: ir.kwargs }) : unknown;
    }
  }
  if (sampler.isKnownDistribution(ir.op)) {
    if (sampler.lookupDistribution(ir)?.discrete) return count;
    if (require('./transforms.ts').SUPPORT_BY_DIST[ir.op]?.()?.kind === 'real') {
      return line;
    }
    return real;
  }
  return primitives.isBuiltinKernel(ir.op) ? real : unknown;
}

function atomic(r: Reference): boolean {
  return r.kind === 'point' || r.kind === 'count' || !!r.parts?.every(atomic);
}

function hasAtoms(r: Reference): boolean {
  return r.atoms === null || !!r.atoms.length || !!r.parts?.some(hasAtoms);
}

function sameShape(a: Reference, b: Reference): boolean {
  return !!a.parts && a.parts.length === b.parts?.length
    && (a.keys ? a.keys.every(k => b.keys?.includes(k)) : !b.keys)
    && a.parts.every((p,i) => width(p) === width(b.parts![a.keys ? b.keys!.indexOf(a.keys[i]) : i]));
}

function matrix(r: Reference) {
  return ['symmetric','LKJ','LKJCholesky'].includes(r.kind);
}

type Box = [number,number][];

function bounds(r: Reference): Box | null {
  if (r.box !== undefined) return r.box;
  if (r.parts) {
    const parts = r.parts.map(bounds);
    return parts.every(Boolean) ? (parts as Box[]).flat() : null;
  }
  if (r.lower == null || r.upper == null) return null;
  return Array(width(r)).fill([r.lower,r.upper]);
}

function intersect(a: Box | null, b: Box | null): Box | null {
  return a && b && a.length === b.length
    ? a.map(([l,h],i) => [Math.max(l,b[i][0]),Math.min(h,b[i][1])]) : null;
}

// The cut can prove that nonzero terms are disjoint. It does not change
// the reference against which a null intersection is measured (§06).
function restrict(base: Reference, cut: Box | null): Reference {
  const box = intersect(bounds(base), cut);
  const restriction = base.restriction ? intersect(base.restriction,cut) : cut;
  return { ...base, box, restriction: constrained(base) ? restriction : null, uncut:base.uncut ?? base,
    alternatives: base.alternatives?.map(r => restrict(r,cut)) };
}

function mapEndpoints(box: Box, fn: any, env: any): Box | null {
  if (!fn) return null;
  try {
    const endpoints = [0,1].map(j => {
      const arg = box.length === 1 ? box[0][j]
        : { shape:[box.length], data:Float64Array.from(box, x => x[j]) };
      const value = plain(sampler.evaluateExpr(fn.body, { ...env, [fn.paramName]:arg }));
      return typeof value === 'number' ? [value] : value;
    });
    const [a,b] = endpoints;
    if (a.length !== box.length || b.length !== box.length) return null;
    return box.map((_,i) => [a[i],b[i]]);
  } catch { return null; }
}

function mapBounds(box: Box, fn: any, env: any): Box | null {
  return mapEndpoints(box,fn,env)?.map(([a,b]) => [Math.min(a,b),Math.max(a,b)]) ?? null;
}

// One nonzero entry per row and column gives a product map. Share the
// input index and coefficients between the reference and the inverse.
function affineRows(params: any, n: number) {
  const scale = params.L && plain(params.L);
  const shift = plain(params.b ?? params.shiftVector ?? params.shift);
  const rows = [];
  const used = new Set<number>();
  for (let i=0; i<n; i++) {
    let source = i, factor = params.scale;
    if (scale) {
      if (scale.length !== n*n) return null;
      source = -1;
      for (let j=0; j<n; j++) {
        const entry = scale[i*n+j];
        if (entry === 0) continue;
        if (source !== -1) return null;
        source = j;
        factor = entry;
      }
    }
    const offset = shift?.[i] ?? shift;
    if (!Number.isFinite(offset) || !Number.isFinite(factor) || !factor || source < 0 || used.has(source)) return null;
    used.add(source);
    rows.push({source, factor, offset});
  }
  return rows;
}

function image(base: Reference, bij: any, env: any): Reference {
  // A general inverse has no interval extension. Only monotone
  // component maps carry a box to a box and allow the inverse test.
  const forward = bij?.fForward;
  const box = bounds(base);
  let rows: ReturnType<typeof affineRows> = null;
  if (bij?.registryName === 'affine' || bij?.registryName === 'diagonal_affine') {
    try {
      const params = Object.fromEntries(Object.entries(bij.paramIRs).map(([k,v]) => [k,sampler.evaluateExpr(v,env)]));
      rows = affineRows(params, width(base));
    } catch { /* A free input does not establish a fixed coordinate map. */ }
  }
  const separable = !!rows || bij?.derived && (bij.logVolume?.monotone || width(base) === 1);
  const transform = (box: Box, inverse: boolean): Box | null => {
    if (!rows) return mapBounds(box, inverse ? bij?.fInv : forward,env);
    if (rows.length !== box.length) return null;
    const result: Box = [];
    for (const [i,{source,factor,offset}] of rows.entries()) {
      const [a,b] = box[inverse ? i : source];
      const t = (x: number) => inverse ? (x-offset)/factor : factor*x+offset;
      result[inverse ? source : i] = factor > 0 ? [t(a),t(b)] : [t(b),t(a)];
    }
    return result;
  };
  // An absent image bound must not fall through to the source factors.
  const out: Reference = { ...base, lower: undefined, upper: undefined, restriction: null,
    uncut: base.uncut && image(base.uncut,bij,env),
    // An invertible affine map sends the full space onto itself even
    // when the rows mix coordinates.
    box: box && bij?.registryName === 'affine' && box.every(([a,b]) => a === -Infinity && b === Infinity)
      ? box : box && separable ? transform(box,false) : null,
    alternatives: base.alternatives?.map(r => image(r,bij,env)) };
  if (matrix(base)) {
    const action = coordinates.matrixAction(bij);
    if (action === 'unknown') out.moved = true;
    // A transpose on a symmetric input is the identity. Only a
    // triangular chart or a non-symmetric image moves the free cells.
    if (action === 'transpose' && (base.kind === 'LKJCholesky' || base.asymmetric)) {
      out.transposed = !base.transposed;
    }
    if (action === 'cell') out.asymmetric = true;
  }
  if (base.parts && hasAtoms(base)) {
    if (base.keys || base.parts.some(r => width(r) !== 1)) return unknown;
    const parts = base.parts;
    if (rows) {
      out.parts = rows.map(({source,factor,offset}) => {
        const part = parts[source];
        if (!part.atoms || part.atoms.some(x => !Number.isFinite(x))) return unknown;
        const map = (x:number) => factor*x + offset;
        const atoms = part.atoms.map(map);
        const box = bounds(part)?.map(([l,h]):[number,number] =>
          [Math.min(map(l),map(h)),Math.max(map(l),map(h))]) ?? null;
        return { ...part, atoms, box, alternatives: undefined };
      });
    } else if (separable && forward) {
      out.parts = parts.map((p,i) => {
        if (!p.atoms) return unknown;
        const atoms = p.atoms.map(x => mapBounds(Array(parts.length).fill([x,x]),forward,env)?.[i][0]);
        return atoms.every(Number.isFinite) ? { ...p, atoms, box:null, alternatives:undefined } : unknown;
      });
    } else return unknown;
  }
  if (constrained(base)) {
    // In a separable affine composition each image of 0 and 1 determines
    // one row. Preserve its sign before sorting the endpoints.
    if (!rows && bij?.derived && separable && forward && !base.parts && !matrix(base)) {
      let affine = true;
      require('./ir-walk.ts').walkIR(forward.body, (n:any) => {
        if (n.kind === 'call' && !['functionof','broadcast','vector','add','sub','mul','neg'].includes(n.op)) affine = false;
      });
      const endpoints = affine && mapEndpoints(Array(width(base)).fill([0,1]),forward,env);
      if (endpoints && endpoints.every(([a,b]) => Number.isFinite(b-a) && a !== b)) {
        rows = endpoints.map(([a,b],source) => ({source, factor:b-a, offset:a}));
      }
    }
    if (rows && (!base.pullback || base.plane) && ['stdsimplex','zerosum'].includes(base.kind)) {
      out.plane = {
        scale:rows.map(r => r.factor * (base.plane?.scale[r.source] ?? 1)),
        shift:rows.map(r => r.offset + r.factor * (base.plane?.shift[r.source] ?? 0)),
      };
    } else out.plane = undefined;
    out.pullback = (intervals: number[][]) => {
      if (bij?.registryName === 'diagonal_affine' && (base.pullback || matrix(base))) return null;
      const pulled = separable && transform(intervals as Box,true);
      return !pulled ? null : base.pullback ? base.pullback(pulled) : pulled;
    };
  }
  if (base.atoms?.length) {
    if (!forward || base.atoms.some(a => a?.lattice)) return { ...out, atoms: null };
    try {
      out.atoms = base.atoms.map(x => sampler.evaluateExpr(forward.body, { ...env, [forward.paramName]:x }));
    } catch { out.atoms = null; }
  }
  return out;
}

type Overlap = 'disjoint' | 'agree' | 'coincident' | 'conflict' | 'unknown';

function overlap(slice: Reference, other: Reference): Overlap {
  if (slice.kind === 'count') {
    const region = bounds(other);
    if (!region) return 'unknown';
    return region.every(([a,b]) => Math.ceil(a) <= b) ? 'conflict' : 'agree';
  }
  if (matrix(slice) && matrix(other)) {
    if (slice.pullback || other.pullback || slice.size !== other.size) return 'unknown';
    if (slice.kind === other.kind) return 'coincident';
    // The triangular factor and the correlation matrix share only I.
    if (slice.kind === 'LKJCholesky' || other.kind === 'LKJCholesky') return 'agree';
    return 'conflict';
  }
  const diffuse = (p:Reference):boolean => p.kind === 'real' && !p.parts && !hasAtoms(p)
    && (p.lower == null || p.upper == null || p.lower < p.upper)
    && (!p.alternatives || p.alternatives.every(diffuse));
  // A countable coordinate is null on a fixed-sum plane. Conversely,
  // fixing the sum determines a diffuse factor given all other entries.
  if ((slice.kind === 'stdsimplex' || slice.kind === 'zerosum') && (!slice.pullback || slice.plane)
      && other.parts?.some(atomic) && other.parts.some(diffuse)) return 'agree';
  const outer = bounds(other);
  const box = slice.restriction ? intersect(outer,slice.restriction) : outer;
  if (!box) return 'unknown';
  if (box.some(([lo,hi]) => lo > hi)) return 'agree';
  const plane = slice.plane;
  if (plane && plane.scale.every(s => s === plane.scale[0])) {
    const { shift } = plane;
    if (box.length !== shift.length) return 'unknown';
    const scale = plane.scale[0];
    const simplex = slice.kind === 'stdsimplex';
    return coordinates.sliceInBox(simplex ? scale : 0,
      simplex && scale > 0 ? 0 : -Infinity, simplex && scale < 0 ? 0 : Infinity, box, shift);
  }
  const region = slice.pullback ? slice.pullback(box) as Box | null : box;
  if (!region) return 'unknown';
  if (slice.parts) {
    let start = 0, conflict = false, unresolved = false;
    for (const part of slice.parts) {
      const sub = region.slice(start,start+width(part));
      start += width(part);
      if (constrained(part)) {
        const test = overlap(part, { ...real, box: sub });
        // A null intersection in one factor makes the product null.
        if (test === 'agree' || test === 'disjoint') return test;
        if (test === 'conflict') conflict = true;
        else unresolved = true;
      } else {
        const box = bounds(part);
        if (!box || box.length !== sub.length) unresolved = true;
        else if (sub.some(([l,h],i) => l >= box[i][1] || h <= box[i][0])) return 'agree';
      }
    }
    return unresolved || start !== region.length ? 'unknown' : conflict ? 'conflict' : 'agree';
  }
  if (matrix(slice)) {
    const n = slice.size!;
    if (region.length !== n*n) return 'unknown';
    // A box that excludes a fixed diagonal entry misses every correlation matrix.
    if (slice.kind === 'LKJ' && region.some(([a,b],i) => i % (n+1) === 0 && (a > 1 || b < 1))) return 'agree';
    // A neighbourhood of the identity within the constrained manifold
    // has positive measure. A generic intersection needs a separate proof.
    if (region.every(([a,b],i) => i % (n+1)
      ? a < 0 && b > 0
      : slice.kind === 'symmetric' ? a < 1 && b > 1
      : slice.kind === 'LKJCholesky' ? a < 1 && b >= 1 : a <= 1 && b >= 1)) return 'conflict';
    return 'unknown';
  }
  if (slice.kind === 'stdsimplex') return coordinates.sliceInBox(1,0,1,region);
  if (slice.kind === 'zerosum') return coordinates.sliceInBox(0,-Infinity,Infinity,region);
  return 'unknown';
}

function compare(a: Reference, b: Reference): Overlap {
  // At unequal block boundaries each alternative must be compared in
  // its original position. A disjoint first branch says nothing about the rest.
  for (const [source, other] of [[a,b],[b,a]]) {
    const index = source.parts?.findIndex(part => !!part.alternatives) ?? -1;
    if (index < 0) continue;
    let unresolved = false;
    for (const part of source.parts![index].alternatives!) {
      const parts = source.parts!.slice();
      parts[index] = part;
      const result = compare({ ...source, parts },other);
      if (result === 'conflict') return result;
      unresolved ||= result === 'unknown';
    }
    return unresolved ? 'unknown' : 'agree';
  }
  if ((atomic(a) && a.kind !== 'count') || (atomic(b) && b.kind !== 'count')) return 'agree';
  if (a.kind === 'count' && b.kind !== 'count') return overlap(a,b);
  if (b.kind === 'count' && a.kind !== 'count') return overlap(b,a);
  if (!constrained(a) && !constrained(b)) return 'agree';
  if (matrix(a) && matrix(b)) return overlap(a,b);
  if (['stdsimplex','zerosum'].includes(a.kind) && ['stdsimplex','zerosum'].includes(b.kind)) return 'agree';
  if (a.parts && b.parts && !a.keys && !b.keys && constrained(a) && constrained(b)) {
    // Different partitions impose different sum equations. If each
    // fixes a diffuse coordinate of the other, both give the crossing zero mass.
    const cuts = (r: Reference) => {
      let start = 0;
      const spans = new Set<string>();
      for (const p of r.parts!) {
        if (hasAtoms(p) || p.pullback || p.alternatives || p.parts || matrix(p)) return null;
        if (constrained(p)) {
          if (width(p)<2) return null;
          spans.add(start+'-'+(start+width(p)));
        }
        start += width(p);
      }
      return spans;
    };
    const x = cuts(a), y = cuts(b);
    if (x && y && [...x].some(k => !y.has(k)) && [...y].some(k => !x.has(k))) return 'agree';
  }
  if (b.kind === 'stdsimplex' || b.kind === 'zerosum') return overlap(b,a);
  return constrained(a) ? overlap(a,b) : overlap(b,a);
}

function constrained(r: Reference): boolean {
  return r.kind === 'stdsimplex' || r.kind === 'zerosum' || matrix(r)
    || !!r.parts?.some(constrained) || !!r.alternatives?.some(constrained);
}

// Split only genuine Cartesian factors. A simplex and a vector point
// both stay whole, even when the observation is a flat array.
function flatFactors(r: Reference): Reference {
  if (r.keys || r.pullback || r.alternatives || r.atoms?.length) return r;
  if (r.parts) return product(r.parts.flatMap(p => {
    const f = flatFactors(p);
    return f.parts && !f.keys && !f.atoms?.length ? f.parts : [f];
  }));
  if (r.kind !== 'real' || width(r) <= 1) return r;
  const b = bounds(r);
  return product(Array.from({length:width(r)},(_,i) =>
    ({ ...real, box: b ? [b[i]] : null })));
}

function nullOverlap(a: Reference, b: Reference): boolean {
  if (a.kind === 'point' && b.kind === 'point' && a.atoms && b.atoms
      && ![...a.atoms,...b.atoms].some(p => p?.lattice)) {
    return a.atoms.every(x => b.atoms!.every(y => !matches(x,y)));
  }
  // A union is null on the other support only if every alternative is null.
  if (a.alternatives) return a.alternatives.every(r => nullOverlap(r,b));
  if (b.alternatives) return b.alternatives.every(r => nullOverlap(a,r));
  if (sameShape(a,b)) return a.parts!.some((p,i) =>
    nullOverlap(p,b.parts![a.keys ? b.keys!.indexOf(a.keys[i]) : i]));
  if (hasAtoms(a) || hasAtoms(b)) return false;
  const x = bounds(a), y = bounds(b);
  if (x && y && x.length === y.length) return x.some(([l,h],i) => l >= y[i][1] || h <= y[i][0]);
  if (x && constrained(b)) return ['agree','disjoint'].includes(overlap(b,a));
  if (y && constrained(a)) return ['agree','disjoint'].includes(overlap(a,b));
  return false;
}

// A lower-dimensional factor cuts a null slice out of a diffuse
// factor. Two products can therefore meet on a null set of both,
// even when no individual pair of factors is disjoint.
function nullIn(a: Reference, b: Reference): boolean {
  if (a.alternatives) return a.alternatives.every(r => nullIn(r,b));
  if (b.alternatives) return b.alternatives.every(r => nullIn(a,r));
  if (sameShape(a,b)) return a.parts!.some((p,i) =>
    nullIn(p,b.parts![a.keys ? b.keys!.indexOf(a.keys[i]) : i]));
  return !constrained(a) && !hasAtoms(a) && a.kind === 'real' && !atomic(a)
    && (constrained(b) || atomic(b)) && width(a) === width(b);
}

class OverlapError extends Error {}

function zeroDimensional(r: Reference): boolean {
  return !r.parts && !r.alternatives && r.size != null && constrained(r)
    && !freeIndices(r, {length:width(r)}).length;
}

// A fixed sum in source coordinates gives a normal proportional to
// (1/scale[i]) in the image. Keep the coordinate inequalities separate:
// opposite scales can describe the same plane but opposite half-spaces.
function geometry(r: Reference) {
  if (r.kind === 'stdsimplex' || r.kind === 'zerosum') {
    const scale = r.plane?.scale ?? Array<number>(width(r)).fill(1);
    const extent: Box = scale.map((s,i) => {
      const offset = r.plane?.shift[i] ?? 0;
      if (r.kind === 'zerosum') return [-Infinity,Infinity];
      return s > 0 ? [offset,Infinity] : [-Infinity,offset];
    });
    return { normal:scale.map(s => scale[0]/s), box:r.restriction ? intersect(extent,r.restriction) : extent };
  }
  // Named factors align by key, not by their position in a flat box.
  return { normal:[], box:r.keys ? null : bounds(r) };
}

// Compare whole supports only after the factor rule. A charge at the
// point is never a null crossing. A rounding band cannot create a meeting
// of two supports whose exact bounds are disjoint.
function crosses(a: Reference, b: Reference): boolean {
  if (a.empty || b.empty || atomic(a) || atomic(b) || zeroDimensional(a) || zeroDimensional(b)) return false;
  // A wrapped sum carries the union of its references. Positive overlap
  // with any one of them rules out a null crossing for the union.
  if (a.alternatives || b.alternatives) {
    let meeting = false;
    for (const p of a.alternatives ?? [a]) for (const q of b.alternatives ?? [b]) {
      if (atomic(p) || atomic(q)) continue;
      if (crosses(p,q)) meeting = true;
      else if (!nullOverlap(p.uncut ?? p,q.uncut ?? q)) return false;
    }
    return meeting;
  }
  a = a.uncut ?? a;
  b = b.uncut ?? b;
  const x = geometry(a), y = geometry(b);
  const box = intersect(x.box,y.box);
  if (box) {
    if (box.some(([l,h]) => l > h)) return false;
    if (x.normal.length !== y.normal.length) return compare(a,b) === 'agree';
    if (x.normal.some((v,i) => v !== y.normal[i])) return true;
    if (!x.normal.length) return box.some(([l,h]) => l === h);
    return overlap(a,{ ...real, box }) === 'agree' || overlap(b,{ ...real, box }) === 'agree';
  }
  if (sameShape(a,b)) return nullOverlap(a,b) || (nullIn(a,b) && nullIn(b,a));
  return (constrained(a) || constrained(b)) && compare(a,b) === 'agree';
}

function common(refs: Reference[]): Reference {
  const result = join(refs);
  if (refs.length < 2 || (!result.alternatives && refs.every(r => r.product))) return result;
  // Retain original column indices even if the factor rule grouped
  // several products before comparing them to a different support.
  const crossing = refs.map(():number[] => []);
  // Compact products store no parts for join to combine. Their diffuse
  // factors already have a common reference in every coordinate.
  const compact = refs.map(r => r.product && !r.parts && !constrained(r));
  for (let i=0; i<refs.length; i++) for (let j=0; j<i; j++) {
    if (compact[i] && compact[j]) continue;
    if (crosses(refs[i],refs[j])) {
      crossing[i].push(j);
      crossing[j].push(i);
    }
  }
  return { ...result, crossing:crossing.some(xs => xs.length) ? crossing : undefined };
}

// Add coincident terms first. A term with no active crossing belongs to
// every limit. Average the incident limits, which agree when specified.
function crossingSum(r: Reference, term: (k:number) => number): number {
  const scores = r.crossing!.map((_,k) => term(k));
  const sides = new Set<string>();
  let shared = 0, incident = 0;
  for (const [k,value] of scores.entries()) {
    if (value === 0) continue;
    const peers = r.crossing![k].filter(j => scores[j] !== 0).join(',');
    if (peers) {
      sides.add(peers);
      incident += value;
    } else shared += value;
  }
  return shared + incident / (sides.size || 1);
}

function join(refs: Reference[]): Reference {
  // A zero measure has an empty support. Its named point locations
  // still belong to the reference.
  if (refs.some(r => r.empty)) {
    refs = refs.flatMap((r):Reference[] => {
      if (!r.empty) return [r];
      if (r.atoms?.length) return [{kind:'point',atoms:r.atoms,size:r.size}];
      return atomic(r) && hasAtoms(r) ? [r] : [];
    });
    if (!refs.length) return { ...real, empty:true };
  }
  // Match a compact Lebesgue power to the product layout before
  // treating a product of point masses as one location. The law still
  // contributes its joint score once, even for dependent coordinates.
  const products = refs.filter(r => r.parts && !r.keys);
  if (products.length > 1 && products.some(r => !sameShape(r,products[0])) && products.some(hasAtoms)) {
    refs = refs.map(r => r.parts ? flatFactors(r) : r);
  }
  const layout = refs.find(r => r.parts && !r.keys && !r.pullback && !r.atoms?.length);
  if (layout && !constrained(layout)) {
    const n = width(layout);
    refs = refs.map(r => {
      if (r.kind !== 'real' || r.parts || r.keys || r.alternatives || hasAtoms(r) || (r.size != null && r.size !== n)) return r;
      const box = bounds(r);
      let offset = 0;
      return product(layout.parts!.map(part => {
        const size = width(part);
        const cells = box?.length === n ? box.slice(offset,offset+size) : null;
        offset += size;
        return { ...real, size, box: cells };
      }));
    });
  }
  const first = refs[0];
  if (!first) return unknown;
  if (refs.length === 1) return first;
  const unresolved = (r: Reference): boolean => r.kind === 'unknown' || !!r.parts?.some(unresolved);
  if (refs.some(unresolved)) throw new Error('density: unsupported comparison: a summand has unknown coordinates or point locations');
  if (refs.some(r => r.atoms === null) && refs.some(r => !atomic(r))) {
    throw new Error('density: unsupported reference with unresolved point locations');
  }
  if (refs.every(r => sameShape(first, r))) {
    try {
      const result = product(first.parts!.map((_, i) => join(refs.map(r =>
        r.parts![first.keys ? r.keys!.indexOf(first.keys[i]) : i]))), first.keys);
      return { ...result, atoms: refs.flatMap(r => r.atoms ?? []) };
    } catch (error) {
      if (!(error instanceof OverlapError)) throw error;
      // Only a failed factor comparison calls for a whole-set test.
      for (const [i,a] of refs.entries()) {
        for (const b of refs.slice(0,i)) {
          if (nullOverlap(a,b) || (nullIn(a,b) && nullIn(b,a))) continue;
          a.parts!.forEach((p,k) => join([p,b.parts![a.keys ? b.keys!.indexOf(a.keys[k]) : k]]));
        }
      }
      return { ...first, alternatives:refs };
    }
  }
  // Combine matching products before comparing a product with another
  // reference. The density of a correlated law still scores as one term.
  for (const part of refs) {
    if (!part.parts) continue;
    const group = refs.filter(r => sameShape(r, part));
    if (group.length > 1) return join([join(group), ...refs.filter(r => !sameShape(r, part))]);
  }
  const bases = refs.filter(r => !atomic(r));
  if (!bases.length) {
    if (refs.some(r => r.kind === 'count')) return count;
    return { kind: 'point', atoms: refs.every(r => r.atoms) ? refs.flatMap(r => r.atoms!) : null };
  }
  const supports = refs.flatMap(r => r.alternatives ?? [r]);
  let uncertain = false;
  for (const [i,a] of supports.entries()) for (const b of supports.slice(0,i)) {
    const test = compare(a,b);
    uncertain ||= test === 'unknown';
    if (test === 'conflict') throw new OverlapError('density: no common reference: the references disagree on the overlap');
  }
  if (uncertain) throw new OverlapError('density: unsupported reference comparison: overlap is unresolved');
  // An unmatched product of point masses contributes a single point.
  const atoms: any[] = [];
  for (const r of refs) {
    if (r.parts && atomic(r)) {
      if (!r.parts.every(p => p.atoms?.length === 1)) throw new Error('density: unsupported comparison: product comparison requires exactly one point per factor');
      atoms.push(r.parts.map(p => p.atoms![0]));
    } else if (r.atoms) atoms.push(...r.atoms);
  }
  const base = bases.find(r => r.parts) ?? bases[0];
  return { ...base, atoms, alternatives: supports };
}

function plain(x: any): any {
  if (values.isValue(x)) return x.shape.length ? values._logicalDense(x).data : x.data[0];
  return x;
}

function matches(x: any, y: any): boolean {
  x = plain(x); y = plain(y);
  if (y?.lattice) {
    x = x?.[0] ?? x;
    const [a,b] = y.lattice;
    const k = Math.round((x-b)/a);
    return Number.isSafeInteger(k) && a*k+b === x
      && k >= (y.lo ?? -Infinity) && k <= (y.hi ?? Infinity);
  }
  if (y && typeof y === 'object' && y.length == null) {
    return Object.keys(y).every(k => x?.[k] != null && matches(x[k], y[k]));
  }
  if (typeof y === 'number' || typeof y === 'boolean') return (x?.[0] ?? x) === y;
  return y?.length != null && x?.length === y.length && Array.from(y).every((v, i) => matches(x[i], v));
}

// Product boundaries are coordinate offsets, not positions in the
// factor list. A record instead consumes a named field as one block.
function everyPart(r: Reference, point: any, visit: (part:Reference, x:any, i:number) => boolean): boolean {
  let offset = 0;
  return r.parts!.every((p,i) => {
    if (r.keys) return visit(p,point[r.keys[i]],i);
    if (point?.length === r.parts!.length && Array.isArray(point[i])) return visit(p,point[i],i);
    const start = offset;
    offset += width(p);
    return visit(p,offset === start+1 && !p.parts && p.size == null ? point?.[start] ?? point
      : point?.slice?.(start,offset) ?? point,i);
  });
}

function charged(r: Reference, point: any): boolean {
  const x = plain(point);
  // A zero-dimensional chart has no diffuse coordinate. Its own
  // density still checks whether the point belongs to the support.
  if (zeroDimensional(r)) return true;
  return !!r.atoms?.some(a => matches(x, a)) || r.kind === 'count'
    || !!r.parts && everyPart(r,x,charged);
}

function contributes(from: Reference, to: Reference, point: any): boolean {
  if (!hasAtoms(to)) return true;
  const x = plain(point);
  if (to.atoms?.some(a => matches(x,a))) return charged(from,x);
  if (to.parts && !from.parts && from.kind === 'real' && (from.size == null || from.size === width(to))) {
    return everyPart(to,x,(part,v) => contributes(real,part,v));
  }
  if (sameShape(from, to)) {
    return everyPart(from,x,(p,v,i) => contributes(p,
      to.parts![from.keys ? to.keys!.indexOf(from.keys[i]) : i], v));
  }
  if (to.parts && from.parts && !from.keys && !to.keys && width(from) === width(to)) {
    const a = flatFactors(from), b = flatFactors(to);
    if (sameShape(a,b)) return contributes(a,b,x);
  }
  return !charged(to, x) || charged(from, x);
}

function width(r: Reference): number {
  if (r.parts) return r.parts.reduce((n, p) => n + width(p), 0);
  if (matrix(r)) return (r.size ?? 0) ** 2;
  return r.size ?? 1;
}

// The free entries of an elementwise image retain their source indices.
function freeIndices(r: Reference, data: ArrayLike<number>): number[] {
  const free: number[] = [];
  function visit(ref: Reference, start: number, end: number) {
    if (ref.moved) throw new Error('density: unsupported matrix coordinates after a map that may move entries');
    if (ref.parts) {
      const widths = ref.parts.map(width);
      const total = widths.reduce((a, b) => a + b, 0);
      if (total !== end - start) throw new Error('density: unresolved product coordinate widths');
      for (const [i, part] of ref.parts.entries()) {
        visit(part, start, start + widths[i]);
        start += widths[i];
      }
      return;
    }
    if (atomic(ref) || (end === start + 1 && ref.atoms?.some(a => matches(data[start],a)))) return;
    if (matrix(ref)) {
      for (const index of coordinates.triangle(Math.sqrt(end - start),ref.kind === 'symmetric',ref.transposed)) free.push(start+index);
      return;
    }
    if (ref.kind === 'stdsimplex' || ref.kind === 'zerosum') end--;
    for (let i = start; i < end; i++) free.push(i);
  }
  visit(r, 0, data.length);
  return free;
}

function collapseError(ref: Reference, reason: string): Error {
  const diffuse = ref.kind === 'real' && !constrained(ref) && !atomic(ref) && !hasAtoms(ref);
  return new Error('density: ' + (diffuse
    ? 'no density exists for the collapsed image: ' : 'unsupported inverse on this support: ') + reason);
}

// The same scales occur in a standalone map and in a field of a record.
function checkScales(ref: Reference, volume: any, env: any) {
  const zero = (arg: any, product: boolean) => {
    let v;
    try { v = arg.kind === 'lit' ? arg.value : sampler.evaluateExpr(arg,env); }
    catch { return false; }
    if (!values.isValue(v)) return v === 0;
    if (product && v.shape.length) {
      throw new Error('density: unsupported matrix or vector product in an elementwise inverse');
    }
    return values._logicalDense(v).data.includes(0);
  };
  if (volume?.singular || volume?.scales?.some((x:any) => zero(x,false))
      || volume?.products?.some((x:any) => zero(x,true))) {
    throw collapseError(ref,'a zero scale or divisor is not a bijection of the ambient space');
  }
}

// A field map consumes each input once. Use the same decomposition
// for the inverse, the coordinate volume and the image locations.
function fieldMap(ref: Reference, fn: any, env: any) {
  const keys = ref.keys, parts = ref.parts;
  const hole = fn.params[0];
  if (!keys || !parts || keys.length !== fn.body.fields.length) throw new Error('density: unsupported record projection');
  const used = new Set<number>();
  const entries = fn.body.fields.map(({ name,value }: any) => {
    let source = -1;
    const body = require('./ir-walk.ts').mapIR(value, (n: any) => {
      if (n.op !== 'get_field' || n.args[0]?.name !== hole) return n;
      const index = keys.indexOf(n.args[1]?.value);
      if (index < 0 || (source !== -1 && source !== index)) throw new Error('density: unsupported coupled field map');
      source = index;
      return { kind:'ref', ns:'%local', name:hole };
    });
    if (source < 0 || used.has(source)) throw new Error('density: unsupported dependent record map');
    used.add(source);
    const inv = require('./bijection-registry.ts').invertExpr({
      outputExpr:body, freeRef:{ name:hole }, outputValue:{ kind:'ref', ns:'%local', name:hole },
    });
    if (!inv) throw new Error('density: unsupported inverse for this field map');
    checkScales(parts[source],inv,env);
    const logVolume = { kind:'fn', paramName:hole, elementwise:!inv.wholeMap, body:inv.ladjIR, cells:inv.cells, monotone:inv.monotone };
    const fForward = { body, paramName:hole }, fInv = { body:inv.inverseIR,paramName:hole };
    const from = parts[source];
    const bijection = { fForward, fInv, logVolume, derived:true };
    const to = image(from, bijection, env);
    return { name, key:keys[source], from, to, bijection };
  });
  return { entries, hole, reference:product(entries.map((e:any)=>e.to),entries.map((e:any)=>e.name)) };
}

module.exports = { line, checkScales, collapseError, affineRows, projection, matches, fieldMap, image, describe, common, crossingSum, contributes, atomic, charged, hasAtoms, constrained, freeIndices };
