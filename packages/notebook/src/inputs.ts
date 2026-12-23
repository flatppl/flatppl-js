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
export function bindInputs(engine: any, source: string, inputs: Record<string, unknown>) {
  const { ast } = engine.parse(engine.tokenize(source).tokens, engine.variants.resolveVariant());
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
    if (!key || call?.callee?.name !== 'external' || call.args.length !== 1) continue;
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
    } while (source.includes(id));
    files[id] =
      bytes ??
      text.encode(
        JSON.stringify(value, (_key, v) =>
          Object.is(v, -0) && (JSON as any).rawJSON ? (JSON as any).rawJSON('-0') : v
        )
      );

    const argument = offset(call.args[0].loc.start);
    bound +=
      source.slice(cursor, offset(call.callee.loc.start)) +
      'load_data' +
      source.slice(offset(call.callee.loc.end), argument) +
      JSON.stringify(id) +
      ', ';
    cursor = argument;
  }
  return { source: bound + source.slice(cursor), files, names };
}
