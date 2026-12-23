import type { Code, Notebook } from './document.ts';

// Keep source locations in the original file stable, even when a variant
// replaces a multiline definition. Add notebook definitions in the same scope.
export function compose(doc: Notebook, source: string, variant: string, engine: any) {
  const branch = variant === 'baseline' ? undefined : doc.variants?.[variant];
  if (variant !== 'baseline' && !branch) throw Error('Unknown variant ' + variant + '.');
  const lines = source.split('\n');
  const owners = new Map<number, string>();
  const extra = Object.entries(doc.cells).filter((entry): entry is [string, Code] => {
    const cell = entry[1];
    return cell.kind === 'code' && !cell.base && (!cell.variant || cell.variant === variant);
  });
  for (const [id, cell] of extra) {
    for (const line of cell.lines) {
      owners.set(lines.length, id);
      lines.push(line);
    }
  }
  const issues = new Map<string, string>();
  if (branch && Object.keys(branch.overrides).length) {
    const { ast } = engine.parse(engine.tokenize(lines.join('\n')).tokens, engine.variants.resolveVariant());
    const statements = ast.body.filter((s: any) => s.names?.length);
    const masked = new Set<number>();
    for (const [name, id] of Object.entries(branch.overrides)) {
      const defs = statements.filter((s: any) => s.names.some((n: any) => n.name === name));
      const original = defs.filter((s: any) => {
        const owner = owners.get(s.loc.start.line);
        return !owner || !(doc.cells[owner] as Code).variant;
      });
      if (original.length !== 1 || !defs.some((s: any) => owners.get(s.loc.start.line) === id)) {
        issues.set(id, 'Expected one shared definition and a replacement for ' + name + '.');
        continue;
      }
      const { names, loc } = original[0];
      if (!names.every((n: any) => Object.hasOwn(branch.overrides, n.name))) {
        issues.set(id, 'Replace all outputs of the definition of ' + name + ' together.');
        continue;
      }
      // Keep neighbouring statements and their offsets, including when
      // several overrides share the same source line.
      for (let i = loc.start.line; i <= loc.end.line; i++) {
        masked.add(i);
        const first = i === loc.start.line ? loc.start.col : 0;
        const last = i === loc.end.line ? loc.end.col : lines[i].length;
        lines[i] = lines[i].slice(0, first) + ' '.repeat(last - first) + lines[i].slice(last);
      }
    }
    for (const i of masked) if (!lines[i].trim()) lines[i] = '';
  }
  return { source: lines.join('\n'), owners, issues };
}

export function runName(target: string, variant: string) {
  return variant === 'baseline' ? target : variant + '/' + target;
}
