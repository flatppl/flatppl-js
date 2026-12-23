const text = new TextEncoder();

// Keep original number tokens, including negative zero, until the engine
// decodes the JSON data. Older browsers expose only the parsed number.
export function parseInput(text: string) {
  return JSON.parse(text, (_key, value, context?: { source: string }) =>
    typeof value === 'number' && context && (JSON as any).rawJSON
      ? (JSON as any).rawJSON(context.source)
      : value
  );
}

// Turn supplied externals into ordinary data ports. Keep the original argument,
// comments and line breaks so notebook locations still refer to the same lines.
export function bindInputs(
  engine: any,
  source: string,
  inputs: Record<string, unknown>,
  dependencies: Record<string, Uint8Array> = {}
) {
  const { tokens } = engine.tokenize(source);
  const { ast } = engine.parse(tokens, engine.variants.resolveVariant());
  // §04 Binding names. A definition shadows the builtin throughout this module.
  const shadowed = ast.body.some((s: any) => s.names?.some((n: any) => n.name === 'external'));
  const files: Record<string, Uint8Array> = Object.create(null);
  const names: string[] = [];
  const starts = [0];
  for (const line of source.split('\n')) starts.push(starts.at(-1)! + line.length + 1);
  const offset = (loc: any) => starts[loc.line] + loc.col;
  let index = 0;
  let cursor = 0;
  let bound = '';
  for (const statement of ast.body) {
    const key = statement.names?.[0]?.name;
    const call = statement.value;
    const callee = call?.callee;
    const qualified = callee?.type === 'FieldAccess' && callee.object?.type === 'Identifier' &&
      callee.object.name === 'base' && callee.field === 'external';
    const builtin = callee?.type === 'Identifier' && callee.name === 'external' && !shadowed;
    if (!key || !(qualified || builtin) || call.args.length !== 1 || call.args[0].type === 'KeywordArg') continue;
    names.push(key);
    if (!Object.hasOwn(inputs, key)) continue;

    const value = inputs[key] as { bytes?: unknown; extension?: string } | null;
    const bytes = value?.bytes instanceof Uint8Array ? value.bytes : undefined;
    const extension = (bytes && value?.extension) ?? '.json';
    if (!/^\.(json|csv|wsv|arrow|arrows|safetensors)$/i.test(extension))
      throw Error('Unsupported input format.');
    let id: string;
    do {
      id = 'notebook-input-' + index++ + extension;
    } while (Object.hasOwn(dependencies, id) || source.includes(id));
    files[id] =
      bytes ??
      text.encode(
        JSON.stringify(value, (_key, v) =>
          Object.is(v, -0) && (JSON as any).rawJSON ? (JSON as any).rawJSON('-0') : v
        )
      );

    // The parser includes grouping parentheses in the callee span. Replace
    // just the identifier, preserving comments and multiline groups.
    const token = tokens.find((t: any) => t.type === 'IDENT' && t.value === 'external' &&
      offset(t.loc.start) >= offset(callee.loc.start));
    const argument = offset(call.args[0].loc.start);
    bound +=
      source.slice(cursor, offset(token.loc.start)) +
      (qualified ? 'load_data' : 'base.load_data') +
      source.slice(offset(token.loc.end), argument) +
      JSON.stringify(id) +
      ', ';
    cursor = argument;
  }
  return { source: bound + source.slice(cursor), files, names };
}
