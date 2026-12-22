// Bindings that configure a run or a plot and are no part of the model, such
// as `Pi_post_domain` and `Pi_post_input`. Spec §03 names them by shape: a
// fixed `record` whose fields match the inputs of a callable is a preset point,
// and such a `cartprod` is a preset domain. The Domain and Preset menus in
// Plots follow the same rule (findMatchingPresets and findMatchingDomains in
// engine/profile-plan.ts). Those menus also drop an entry that they cannot
// print, for example `zeros(n)`. Such an entry is still a setting here.
import type { Cell } from './notation.js';

type Orchestrator = { signatureOf(name: string, bindings: any): any };

export function settings(cells: Cell[], bindings: Map<string, any>, orchestrator: Orchestrator): Set<string> {
  const fields = new Map<string, string>();
  const key = (names: string[]) => JSON.stringify([...names].sort());
  for (const c of cells) {
    const b = c.names?.length === 1 && bindings.get(c.id);
    if (!b || b.phase !== 'fixed' || !['record', 'cartprod'].includes(b.ir?.op)) continue;
    if (b.ir.fields?.length) fields.set(c.id, key(b.ir.fields.map((f: any) => f.name)));
  }
  // A binding that the model reads belongs to the model.
  for (const c of cells) for (const ref of c.refs || []) if (ref !== c.id) fields.delete(ref);
  if (!fields.size) return new Set();
  const inputs = new Set<string>();
  const local = new Set(cells.map((c) => c.id));
  for (const [name, b] of bindings) {
    // A model can take its likelihood from a linked module. The functions and
    // kernels of that module have no presets here.
    if (!local.has(name) && ['function', 'kernel'].includes(b.inferredType?.kind)) continue;
    const signature = orchestrator.signatureOf(name, bindings);
    if (!signature?.inputs?.length) continue;
    inputs.add(key(signature.inputs.map((i: any) => i.kwargName)));
    const only = signature.inputs.length === 1 && signature.inputs[0].type;
    if (only?.kind === 'record' && only.fields) inputs.add(key(Object.keys(only.fields)));
  }
  return new Set([...fields].filter(([, names]) => inputs.has(names)).map(([name]) => name));
}
