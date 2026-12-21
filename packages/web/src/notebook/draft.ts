// Keep the editor's document intact. Use a second, line-aligned source for
// execution. Only the engine decides which of its bindings can run.
export function analyseDraft(engine: any, source: string, opts: any) {
  const full = engine.processSource(source, opts);
  const errors = new Map<number, { last: number; message: string }>();
  const lines = source.split('\n');
  const blocked = new Set<string>();
  const isError = (d: any) => d.severity === 'error';
  let executable = source,
    analysis = full;
  function hide(first: number, last: number, message: string) {
    last = Math.min(last, lines.length - 1);
    while (last > first && !lines[last].trim()) last--;
    if (!lines[first]?.trim()) return;
    errors.set(first, { last, message });
    for (const s of analysis.ast?.body || []) {
      if (s.loc.start.line >= first && s.loc.start.line <= last)
        for (const { name } of s.names || []) blocked.add(name);
    }
    for (let i = first; i <= last; ++i) lines[i] = '';
  }
  while (true) {
    let error = analysis.diagnostics.find(isError);
    const statements = analysis.ast?.body || [];
    if (!error) {
      // The linker also reports errors on the imported module itself.
      for (const module of analysis.modules?.values() || []) {
        const problem = module.diagnostics.find(isError);
        if (!problem) continue;
        for (const binding of analysis.bindings.values()) {
          if (binding.type !== 'module') continue;
          // Ask the linker which direct imports reach this error, including
          // nested bundles. A diagnostic in a sibling module has no effect.
          const last = binding.node.loc.end.line;
          const statement = lines.slice(binding.line, last + 1).join('\n');
          if (engine.processSource(statement, opts).modules?.has(module.path))
            hide(binding.line, last, module.path + ' · ' + problem.message);
        }
        error = { message: problem.message };
      }
    }
    if (error && lines.join('\n') === executable) {
      const loc = error.loc?.start;
      if (loc) {
        const { line, col } = loc;
        const s = statements.findLast((s: any) => s.loc.start.line <= line);
        const stray =
          s &&
          s.loc.end.line < line &&
          engine.tokenize(executable).diagnostics.some((d: any) => isError(d) && d.loc?.start.line === line);
        if (!s || stray) hide(line, line, error.message);
        else {
          const first = s.loc.start.line;
          let last = Math.max(s.loc.end.line, line);
          // The parser can consume the next assignment as an unfinished
          // RHS. Split only at the unexpected assignment token itself.
          if (
            line > first &&
            /^[=~]/.test(lines[line]?.slice(col)) &&
            /^\s*[\p{L}_][\p{L}\p{N}_]*(?:\s*,\s*\w+|\s*\([^)]*\))*\s*$/u.test(lines[line].slice(0, col))
          )
            last = line - 1;
          hide(first, last, error.message);
        }
      }
    }
    if (!error && !blocked.size) break;
    // A masked name may also denote a builtin (pi, exp, ...). Resolve
    // dependencies with those names in scope. Never evaluate this probe.
    if (blocked.size) {
      const names = [...blocked].filter((name) => !analysis.bindings.has(name));
      const scope = names.length
        ? engine.processSource(executable + '\n' + names.map((n) => n + ' = 0').join('\n'), opts)
        : analysis;
      for (const s of statements) {
        const first = s.loc.start.line;
        if (!lines[first]?.trim()) continue;
        for (const { name } of s.names || []) {
          const dep = scope.bindings.get(name)?.deps?.find((n: string) => blocked.has(n));
          if (blocked.has(name) || dep) {
            hide(
              first,
              s.loc.end.line,
              dep ? 'Cannot resolve ' + dep + '.' : 'Conflicting definition of ' + name + '.'
            );
            break;
          }
        }
      }
    }
    const next = lines.join('\n');
    if (next === executable) {
      if (!error) break;
      // The engine could not locate the problem. Keep the whole draft editable.
      errors.clear();
      errors.set(0, { last: lines.length - 1, message: error.message });
      executable = '';
      analysis = engine.processSource('', opts);
      break;
    }
    executable = next;
    analysis = engine.processSource(executable, opts);
  }
  return { full, analysis, executable, errors };
}
