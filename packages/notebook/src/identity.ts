// The same Rust/WASM operation supplies structural identity in both hosts.
// Names and filenames locate ports. Only their selected values enter the key.
const text = new TextEncoder();
type Bundle = {
  files?: Record<string, Uint8Array>;
  sources?: Record<string, string>;
  resolutions?: Record<string, { data: Record<string, string> }>;
};
type Port = [string, string, string[]];
export function graphIdentity(
  api: any,
  engine: any,
  source: string,
  opts: { path?: string; bundle?: Bundle },
  targets?: string[]
) {
  const bundle = opts.bundle ?? {};
  const request = {
    source,
    targets,
    path: opts.path,
    sources: bundle.sources,
    resolutions: bundle.resolutions,
  };
  const graph: { hash: string; version: number; ports: Port[] } = JSON.parse(
    api.graph_hash(JSON.stringify(request))
  );
  const inputs = graph.ports.map(([path, literal, columns]) => {
    const key = bundle.resolutions?.[path]?.data[literal] ?? literal;
    const bytes = bundle.files?.[key];
    if (!bytes) throw Error('Missing input ' + literal);
    if (columns.length && /\.(csv|wsv)$/i.test(literal)) {
      // The loader retains decimal tokens before conversion to machine numbers.
      const table = engine.dataload.parseSource(literal, bytes);
      if (columns.every((c) => Object.hasOwn(table, c)))
        return api.input_digest(text.encode(JSON.stringify(columns.map((c) => [c, table[c]]))));
    }
    // Preserve all bits where the loader does not expose exact column tokens.
    return api.input_digest(bytes);
  });
  return { version: graph.version, hash: graph.hash, inputs };
}

export function stable(value: unknown): string {
  return JSON.stringify(value, (_, v) =>
    v && typeof v === 'object' && !Array.isArray(v)
      ? Object.fromEntries(
          Object.keys(v)
            .sort()
            .map((key) => [key, v[key]])
        )
      : v
  );
}
