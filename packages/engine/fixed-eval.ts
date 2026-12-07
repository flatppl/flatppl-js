'use strict';

// =====================================================================
// fixed-eval.ts — demand-driven const-evaluation for type/shape inference.
// =====================================================================
//
// Engine-concepts §17.1 ("resolve, don't rewrite"): type inference may
// need fixed-phase values to fold shape positions. This module is the
// adapter that lets typeinfer ask "what's the value of this IR?"
// without itself importing the value-mode evaluator.
//
// The resolver is **demand-driven** — equivalent to a query system
// (rustc / salsa), Haskell lazy evaluation, or Idris/Agda normal-order
// reduction. Bindings are NOT eagerly evaluated; they're only walked
// when a shape position transitively needs them. This matters when
// the module contains expensive fixed-phase work (`A =
// load_huge_matrix()`, `B = expensive_op(A)`) whose value isn't
// needed for any shape — we never run it.
//
// Shape-observer short-circuit: `length(x)` / `lengthof(x)` /
// `sizeof(x)` are intercepted *before* the operand is evaluated.
// When the operand is a binding whose inferredType carries a literal
// shape, the result is read off the TYPE — `sizeof(B)` returns
// `[m, n]` without ever materialising B. This is the load-bearing
// optimisation that keeps the const-eval cheap on real models.
//
// Why custom evaluator vs delegating everything to
// `sampler.evaluateExpr`: evaluateExpr walks an IR depth-first; we
// need to INTERCEPT the walk at shape-observer calls so the operand
// isn't materialised. Hybrid design: dispatch the recursive walk
// ourselves; rebuild a synthetic IR with already-evaluated operands
// as literals; hand THAT to evaluateExpr for the actual op
// computation. Best of both — evaluateExpr stays the single
// authority for per-op semantics; the short-circuits live where
// they're called.

const samplerLib = require('./sampler.ts');

// Distinguished resolver outcome (engine-concepts §17.1, demand-driven
// fixed-value model). The resolver has TWO failure modes, not one:
//
//   undefined    — the value isn't statically knowable: it depends on
//                  an input that has no value at inference time (an
//                  `external`/`elementof`/`draw` leaf, a measure, a ref
//                  to a non-fixed binding, load_data). A shape that
//                  needs it is legitimately `%dynamic` — NOT an error.
//
//   UNSUPPORTED  — every input resolved to a concrete value (so the
//                  computation is fixed-phase and computable in
//                  principle), but the op itself isn't implemented in
//                  this simple-eval mode. A shape that needs it should
//                  raise a clear "could not compute <name>" error rather
//                  than silently degrade to `%dynamic` — that's an engine
//                  gap or a value that only the materialiser can produce,
//                  and the user asked to surface it loudly.
//
// The sentinel is a unique symbol so it can't collide with any real
// resolved value; typeinfer compares against it by identity.
const UNSUPPORTED: unique symbol = Symbol('fixed-eval:unsupported-op');

/**
 * Build a demand-driven const-eval resolver typeinfer can use at
 * shape positions. Returns a callable `(ir, env?) → value | undefined`.
 * Undefined means "couldn't statically resolve" — typeinfer treats
 * that as %dynamic; nothing was rewritten in either case.
 *
 *   - `loweredModule` — bindings to follow self-refs through; the
 *     resolver also consults each binding's `inferredType` for the
 *     shape-observer short-circuit. Optional — without it, only
 *     self-contained IR (no self-refs) is resolvable.
 *   - `baseEnv` — atom-independent env (host's session env); merged
 *     in as the outermost lookup layer. Optional.
 */
function makeResolver(opts?: { loweredModule?: any; baseEnv?: any;
  resolveData?: (ir: any, resolve: (ir: any) => any) => any }) {
  const loweredModule = opts && opts.loweredModule;
  const baseEnv: any = Object.assign({
    __moduleRegistry: loweredModule && loweredModule.moduleRegistry,
  }, opts && opts.baseEnv);
  const cache = new Map<string, any>();        // binding name → resolved value (undefined ⇒ couldn't)
  const visiting = new Set<string>();          // cycle protection

  function evalIR(ir: any, env?: any): any | undefined {
    if (!ir) return undefined;
    if (ir.kind === 'lit') return ir.value;
    if (ir.kind === 'const') {
      try { return samplerLib.evaluateExpr(ir, baseEnv); }
      catch (_) { return undefined; } // Sets are not scalar values.
    }
    if (ir.kind === 'ref' && ir.ns === 'self') {
      const name = ir.name;
      // Ref lookup precedence: caller env > baseEnv > binding cache /
      // recursive resolution. Caller env wins so a local override
      // (e.g. axis vars within an aggregate body) is honoured if
      // typeinfer ever passes one.
      if (env && Object.prototype.hasOwnProperty.call(env, name)) return env[name];
      if (Object.prototype.hasOwnProperty.call(baseEnv, name)) return baseEnv[name];
      return resolveBinding(name);
    }
    if (ir.kind === 'call') {
      if (ir.op === 'load_data' && !ir.target && opts?.resolveData) {
        return opts.resolveData(ir, (child: any) => evalIR(child, env));
      }
      // Shape-observer short-circuit: read the result off the
      // operand's INFERRED TYPE without recursing into its value.
      // The single most important pattern for keeping const-eval
      // cheap (engine-concepts §17.1).
      const sc = _shapeObserverShortCircuit(ir);
      if (sc !== undefined) return sc;
      // General path: evaluate args (recursively, with short-circuits
      // firing for any sub-expression that hits them), then dispatch
      // the op via sampler.evaluateExpr on a synthesised IR with
      // literal operands.
      return _evalCall(ir, env);
    }
    return undefined;
  }

  function resolveBinding(name: string): any | undefined {
    if (cache.has(name)) return cache.get(name);
    if (visiting.has(name)) return undefined;   // cyclic
    if (!loweredModule || !loweredModule.bindings) return undefined;
    const b = loweredModule.bindings.get(name);
    if (!b || !b.rhs) return undefined;
    visiting.add(name);
    const v = evalIR(b.rhs);
    visiting.delete(name);
    cache.set(name, v);
    return v;
  }

  // Returns a value when the call is a shape-observer whose operand
  // has a statically-known shape; otherwise returns undefined and
  // the caller falls through to general evaluation.
  //
  // Two operand shapes both supported (engine-concepts §17.1 — the
  // short-circuit must apply uniformly):
  //  (a) Self-ref to a binding — read shape from binding's inferredType.
  //  (b) Inline call (e.g. `lengthof(rowstack(...))`) — typeinfer wrote
  //      the operand's type into its `meta.type` slot; read from there.
  // Either path avoids materialising the operand.
  function _shapeObserverShortCircuit(ir: any): any | undefined {
    if (!Array.isArray(ir.args) || ir.args.length !== 1) return undefined;
    if (ir.op !== 'lengthof' && ir.op !== 'sizeof') return undefined;
    const arg = ir.args[0];
    if (!arg) return undefined;
    const t = _operandType(arg);
    // §07: `lengthof` of a table is its row count. `sizeof` excludes tables.
    if (t && t.kind === 'table' && ir.op === 'lengthof'
        && Number.isInteger(t.nrows) && t.nrows >= 0) {
      return t.nrows;
    }
    if (!t || t.kind !== 'array' || !Array.isArray(t.shape)) return undefined;
    const allKnown = t.shape.every((d: any) => typeof d === 'number');
    if (!allKnown) return undefined;
    if (ir.op === 'sizeof') {
      // sizeof returns the dim vector as a rank-1 Value (engine
      // contract §2.1; matches sampler.ARITH_OPS.sizeof).
      const data = new Float64Array(t.shape.length);
      for (let i = 0; i < t.shape.length; i++) data[i] = t.shape[i];
      return { shape: [t.shape.length], data };
    }
    return t.shape[0];   // length / lengthof
  }

  // Resolve the static type of an operand IR. Ref → binding's
  // inferredType; any other expr → its meta.type (written by
  // typeinfer's per-op handlers during the inference pass).
  function _operandType(ir: any): any | undefined {
    if (ir.kind === 'ref' && ir.ns === 'self') {
      const b = loweredModule && loweredModule.bindings && loweredModule.bindings.get(ir.name);
      return b && b.inferredType;
    }
    return ir && ir.meta && ir.meta.type;
  }

  // True for an inline reification — the argument shape a higher-order op
  // (`filter`, `broadcast`, `reduce`, `scan`) takes in its callable slot.
  function _isReificationIR(ir: any): boolean {
    return !!ir && ir.kind === 'call' && !!ir.body && Array.isArray(ir.params)
      && (ir.op === 'functionof' || ir.op === 'kernelof' || ir.op === 'fn');
  }

  // A callable argument that is a self-ref to a reified binding — the named
  // spelling (`pred = fn(...)`, `filter(pred, xs)`).
  function _reificationBehindRef(ir: any): any | undefined {
    if (!ir || ir.kind !== 'ref' || ir.ns !== 'self') return undefined;
    const b = loweredModule && loweredModule.bindings && loweredModule.bindings.get(ir.name);
    return _isReificationIR(b && b.rhs) ? b.rhs : undefined;
  }

  function _callableArgIR(ir: any): any | undefined {
    if (_isReificationIR(ir)) return ir;
    return _reificationBehindRef(ir);
  }

  // Free self-refs a reification body reads. `_evalCall` cannot pre-evaluate
  // them into literals — the body IR is handed to evaluateExpr whole — so
  // they are resolved and seeded into the env it looks names up in.
  function _collectSelfRefs(ir: any, out: Set<string>): void {
    if (ir == null || typeof ir !== 'object') return;
    if (ir.kind === 'ref' && ir.ns === 'self') { out.add(ir.name); return; }
    if (Array.isArray(ir.args)) for (const a of ir.args) _collectSelfRefs(a, out);
    if (ir.kwargs) for (const k in ir.kwargs) _collectSelfRefs(ir.kwargs[k], out);
    if (ir.body) _collectSelfRefs(ir.body, out);
    if (Array.isArray(ir.terms)) for (const t of ir.terms) _collectSelfRefs(t, out);
  }

  function _evalCall(ir: any, env?: any): any | undefined {
    const args = ir.args || [];
    // Evaluate each positional arg recursively; short-circuit on
    // first failure (`undefined`).
    // A callable argument is the exception: it denotes a function, not a
    // value, so it is passed through as IR for evaluateExpr's own
    // `_resolveFn` to resolve. Evaluating it instead synthesised an
    // operand-less `functionof` call, which evaluateExpr rejects — that
    // reported every higher-order op as an unsupported fixed-phase
    // operation, so a size derived through `filter` could not be folded.
    const evaledArgs: any[] = new Array(args.length);
    const passthrough: any[] = new Array(args.length);
    const bodyRefs = new Set<string>();
    for (let i = 0; i < args.length; i++) {
      const callable = _callableArgIR(args[i]);
      if (callable) {
        passthrough[i] = callable;
        _collectSelfRefs(callable.body, bodyRefs);
        continue;
      }
      const v = evalIR(args[i], env);
      if (v === UNSUPPORTED) return UNSUPPORTED;   // op-gap dominates: propagate
      if (v === undefined) return undefined;
      evaledArgs[i] = v;
    }
    // Same for kwargs.
    let evaledKwargs: Record<string, any> | undefined;
    if (ir.kwargs) {
      evaledKwargs = {};
      for (const k in ir.kwargs) {
        if (!Object.prototype.hasOwnProperty.call(ir.kwargs, k)) continue;
        const v = evalIR(ir.kwargs[k], env);
        if (v === UNSUPPORTED) return UNSUPPORTED;   // op-gap dominates: propagate
        if (v === undefined) return undefined;
        evaledKwargs[k] = v;
      }
    }
    // Synthesise a literal-operand IR and dispatch through
    // sampler.evaluateExpr. evaluateExpr stays the single authority
    // for per-op semantics (ARITH_OPS, get/get_field/get0, record,
    // tuple, polynomial, rand, etc.); we just bypass its operand
    // walk because we've already done it.
    // Built with an index loop, not `map`: `evaledArgs` has a hole at every
    // passed-through callable slot and `map` skips holes.
    const synthArgs: any[] = [];
    for (let i = 0; i < args.length; i++) {
      synthArgs.push(passthrough[i] !== undefined
        ? passthrough[i] : { kind: 'lit', value: evaledArgs[i] });
    }
    const synthIR: any = { kind: 'call', op: ir.op, args: synthArgs };
    // Records/tables carry named operands in fields rather than kwargs.
    // Loaded records commonly supply the dimensions of another data value.
    if (ir.fields) {
      synthIR.fields = [];
      for (const field of ir.fields) {
        const v = evalIR(field.value, env);
        if (v === UNSUPPORTED || v === undefined) return v;
        synthIR.fields.push({ name: field.name, value: { kind: 'lit', value: v } });
      }
    }
    // §04 qualified calls carry a target instead of a builtin op. Keep it
    // when literalising operands so shape evaluation reaches the same member.
    if (ir.target) synthIR.target = ir.target;
    if (evaledKwargs) {
      const sk: Record<string, any> = {};
      for (const k in evaledKwargs) sk[k] = { kind: 'lit', value: evaledKwargs[k] };
      synthIR.kwargs = sk;
    }
    // Seed the lookup env for the passed-through callable bodies. A body ref
    // that will not resolve leaves the whole call statically unknown, which
    // is `undefined` (legitimately `%dynamic`), never an op gap.
    let evalEnv: any = baseEnv;
    if (bodyRefs.size > 0) {
      evalEnv = Object.assign({}, baseEnv);
      for (const name of bodyRefs) {
        if (Object.prototype.hasOwnProperty.call(evalEnv, name)) continue;
        if (env && Object.prototype.hasOwnProperty.call(env, name)) {
          evalEnv[name] = env[name];
          continue;
        }
        const v = resolveBinding(name);
        if (v === UNSUPPORTED) return UNSUPPORTED;
        if (v === undefined) return undefined;
        evalEnv[name] = v;
      }
    }
    // All inputs resolved to concrete values, so the call is
    // fixed-phase and computable in principle. If evaluateExpr can't
    // do it because the OP isn't implemented in this simple-eval mode,
    // that's the `UNSUPPORTED` case — surface it so a shape that needs
    // this value errors clearly rather than silently degrading to
    // `%dynamic`. Any other throw (a genuinely malformed call) stays
    // `undefined` — conservative; we only escalate the op-gap signal. The
    // throw is not lost: fixed-values.ts evaluates the same binding at run
    // time and reports it with the binding name and cause.
    try { return samplerLib.evaluateExpr(synthIR, evalEnv); }
    catch (e: any) {
      const msg = (e && e.message) || '';
      if (/not evaluable in sampler context/.test(msg)) return UNSUPPORTED;
      return undefined;
    }
  }

  // Test/inspection surface
  (evalIR as any).knownFixed = cache;
  // Carry the UNSUPPORTED sentinel ON the resolver so callers
  // (typeinfer) can recognise the op-gap outcome by identity without
  // importing this module (keeps fixed-eval → sampler out of the
  // main-bundle dependency graph of typeinfer's consumers).
  (evalIR as any).UNSUPPORTED = UNSUPPORTED;
  return evalIR as any;
}

module.exports = { makeResolver, UNSUPPORTED };
