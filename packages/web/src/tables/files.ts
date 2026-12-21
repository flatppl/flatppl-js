// File cells use text throughout editing. Keep the table's spelling of nulls,
// quoted fields and delimiters until the user asks for an encoded file.
import type { Column } from './source.js';

export const binary = /\.(arrow|ipc|feather)$/i;
export const formats = '.csv,.tsv,.wsv,.json,.jsonl,.ndjson,.arrow,.ipc,.feather';
const enc = new TextEncoder(),
  dec = new TextDecoder('utf-8', { fatal: true });
const int = /^[+-]?\d+$/,
  real = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;
function cellText(x: any) {
  if (x == null) return 'NA';
  if (typeof x === 'string' && (x === '' || x === 'NA' || x === '""' || /^".*"$/.test(x))) return JSON.stringify(x);
  if (!['boolean', 'string', 'number', 'bigint'].includes(typeof x)) throw Error('A table cell must be a scalar.');
  return String(x);
}
function infer(cells: string[]) {
  const vs = cells.filter((s) => s !== 'NA');
  if (!vs.length) return 'text';
  if (vs.every((s) => int.test(s))) return 'integer';
  if (vs.every((s) => real.test(s))) return 'real';
  return vs.every((s) => /^(true|false)$/.test(s)) ? 'boolean' : 'text';
}
export function problem(text: string, type: string) {
  if (text === 'NA') return '';
  if (text === '') return 'Enter a value, NA or "".';
  if (type === 'integer' && !int.test(text)) return 'Expected an integer.';
  if (type === 'real' && (!real.test(text) || !Number.isFinite(+text))) return 'Expected a finite real number.';
  if (type === 'boolean' && !/^(true|false)$/.test(text)) return 'Expected true or false.';
  return '';
}
function decode(s: string, type: string) {
  const err = problem(s, type);
  if (err) throw Error(err);
  if (s === 'NA') return null;
  if (type === 'boolean') return s === 'true';
  if (type === 'text') return s.startsWith('"') && s.endsWith('"') ? JSON.parse(s) : s;
  if (type === 'integer' && !Number.isSafeInteger(+s)) throw Error('This integer is outside the safe JSON range.');
  return Number(s);
}
function split(text: string, delimiter: string) {
  const records: string[][] = [];
  let row: string[] = [],
    start = 0,
    quoted = false;
  const wsv = delimiter === ' ';
  for (let i = 0; i <= text.length; ++i) {
    const c = text[i];
    if (c === '"') {
      if (quoted && text[i + 1] === '"') i++;
      else if (quoted || i === start) quoted = !quoted;
      continue;
    }
    const end = i === text.length || c === '\r' || c === '\n';
    if (quoted || !(end || c === delimiter || (wsv && c === '\t'))) continue;
    if (i > start || !wsv) row.push(text.slice(start, i));
    if (end) {
      if (row.length && (row.length > 1 || row[0] !== '' || start < text.length)) records.push(row);
      row = [];
      if (c === '\r' && text[i + 1] === '\n') i++;
    }
    start = i + 1;
  }
  if (quoted) throw Error('Unclosed quote in a delimited field.');
  return records;
}
function unquote(s: string) {
  return s.startsWith('"') && s.endsWith('"') ? s.slice(1, -1).replaceAll('""', '"') : s;
}
const quote = (s: string) => '"' + s.replaceAll('"', '""') + '"';
type Writer = (cols: Column[]) => Uint8Array;
export type FileTable = { columns: Column[]; write: Writer; format: string };
function fileColumns(names: string[], rows: string[][], types: string[] = []) {
  if (!names.length || new Set(names).size !== names.length || rows.some((r) => r.length !== names.length))
    throw Error('Expected a rectangular table with unique column names.');
  return names.map((name, field): Column => {
    const values = rows.map((r) => r[field]);
    return {
      name,
      field,
      type: types[field] || infer(values),
      cells: values.map((raw) => ({ raw, display: raw })),
    };
  });
}
function transpose(columns: Column[], read: (s: string, c: Column, i: number) => any) {
  return Array.from({ length: columns[0].cells.length }, (_, i) => columns.map((c) => read(c.cells[i].raw, c, i)));
}
function delimited(text: string, format: string): FileTable {
  const header = text.split(/\r?\n/)[0];
  const delimiter =
    format === 'tsv' ? '\t' : format === 'wsv' ? ' ' : header.includes(';') && !header.includes(',') ? ';' : ',';
  const sep = text.includes('\r\n') ? '\r\n' : '\n';
  const [labels, ...tokens] = split(text, delimiter);
  if (!labels) throw Error('The table needs a header.');
  const missing = (s: string) => s === '' || s === 'NA' || s === 'NULL' || s === 'null';
  const rows = tokens.map((row) => row.map((s) => (missing(s) ? 'NA' : cellText(unquote(s)))));
  const columns = fileColumns(labels.map(unquote), rows);
  const codes = columns.map((_, j) => tokens.find((r) => missing(r[j]))?.[j] ?? 'NA');
  const wrap = (s: string, quoted = false) =>
    quoted || s.includes(delimiter) || /["\r\n]/.test(s) || (delimiter === ' ' && /\s/.test(s)) || missing(s)
      ? quote(s)
      : s;
  return {
    columns,
    format,
    write(cols) {
      const head = cols.map((c) =>
        c.field != null && c.name === columns[c.field]?.name ? labels[c.field] : wrap(c.name)
      );
      const data = transpose(cols, (s, c, i) => {
        const j = c.field,
          old = j != null ? tokens[i]?.[j] : null;
        if (j != null && rows[i]?.[j] === s) return old;
        if (s === 'NA') return j != null ? codes[j] : 'NA';
        return wrap(c.type === 'text' ? decode(s, 'text') : s, old?.startsWith('"'));
      });
      return enc.encode([head, ...data].map((r) => r.join(delimiter)).join(sep) + (/\r?\n$/.test(text) ? sep : ''));
    },
  };
}
function json(text: string, format: string): FileTable {
  const lines = format !== 'json';
  const input = lines
    ? text
        .trim()
        .split(/\r?\n/)
        .map((s) => JSON.parse(s))
    : JSON.parse(text);
  const columnar = !Array.isArray(input),
    data = columnar ? Object.values(input) : input;
  const matrix = Array.isArray(data[0]) && !columnar;
  if (!data.length || (columnar && !data.every((c: any) => Array.isArray(c) && c.length === data[0].length)))
    throw Error('Expected an array of rows or an object of columns.');
  const names: string[] = matrix
    ? data[0].map((_: any, i: number) => 'Column ' + (i + 1))
    : Object.keys(columnar ? input : data[0]);
  const values = columnar
    ? data[0].map((_: any, i: number) => data.map((c: any) => c[i]))
    : data.map((r: any) => {
        if (matrix && Array.isArray(r)) return r;
        if (
          !r ||
          typeof r !== 'object' ||
          Object.keys(r).length !== names.length ||
          !names.every((n) => Object.hasOwn(r, n))
        )
          throw Error('Each row needs the same fields.');
        return names.map((n) => r[n]);
      });
  const types = names.map((n, j) => {
    const col = values.map((row: any) => row[j]).filter((v: any) => v != null);
    if (col.some((v: any) => typeof v !== typeof col[0])) throw Error(n + ' has mixed JSON types.');
    if (col.some((v: any) => Number.isInteger(v) && !Number.isSafeInteger(v)))
      throw Error(n + ' has an unsafe JSON integer.');
    return typeof col[0] === 'string' ? 'text' : '';
  });
  const columns = fileColumns(
    names,
    values.map((row: any[]) => row.map(cellText)),
    types
  );
  return {
    format,
    columns,
    write(cols) {
      const records = transpose(cols, (s, c) => decode(s, c.type));
      const result = columnar
        ? Object.fromEntries(cols.map((c, j) => [c.name, records.map((r) => r[j])]))
        : matrix
          ? records
          : records.map((row) => Object.fromEntries(cols.map((c, j) => [c.name, row[j]])));
      return enc.encode(
        (lines
          ? (result as any[]).map((r: any) => JSON.stringify(r)).join('\n')
          : JSON.stringify(result, null, 2)) + '\n'
      );
    },
  };
}
async function arrow(bytes: Uint8Array, format: string): Promise<FileTable> {
  const A = await import(new URL('analysis.js', document.baseURI).href);
  const table = A.tableFromIPC(bytes);
  const mode = enc.encode('ARROW1').every((b, i) => bytes[i] === b) ? 'file' : 'stream';
  const fields = table.schema.fields;
  const names = fields.map((f: any) => f.name);
  const types = fields.map((f: any) => {
    const type = String(f.type);
    if (/^(U?Int)/i.test(type)) return 'integer';
    if (/^Float/.test(type)) return 'real';
    if (type === 'Bool') return 'boolean';
    if (type.includes('Utf8')) return 'text';
    throw Error('Unsupported Arrow field ' + f.name + ' (' + type + ').');
  });
  const columns = fileColumns(
    names,
    Array.from({ length: table.numRows }, (_, i) =>
      names.map((_: any, j: number) => cellText(table.getChildAt(j).get(i)))
    ),
    types
  );
  return {
    format,
    columns,
    write(cols) {
      const vectors = cols.map((c) => {
        const j = c.field,
          field = j == null ? null : fields[j];
        const same = j != null && c.type === types[j];
        const type = same
          ? field.type
          : new ({ integer: A.Int64, real: A.Float64, boolean: A.Bool, text: A.Utf8 } as any)[c.type]();
        const values = c.cells.map(({ raw }) => {
          if (raw === 'NA') {
            if (field && !field.nullable) throw Error(c.name + ' does not allow nulls.');
            return null;
          }
          if (c.type === 'integer' && type.bitWidth === 64) return BigInt(raw);
          return decode(raw, c.type);
        });
        const vector = A.vectorFromArray(values, type);
        values.forEach((v, i) => {
          const x = vector.get(i);
          if ((c.type === 'integer' && x !== v) || (typeof x === 'number' && !Number.isFinite(x)))
            throw Error(c.name + ' is out of range at row ' + (i + 1) + '.');
        });
        return vector;
      });
      const schema = new A.Schema(
        cols.map(
          (c, j) =>
            new A.Field(
              c.name,
              vectors[j].type,
              c.field == null ? true : fields[c.field].nullable,
              c.field == null ? undefined : fields[c.field].metadata
            )
        ),
        table.schema.metadata
      );
      return A.tableToIPC(new A.Table(schema, Object.fromEntries(cols.map((c, j) => [c.name, vectors[j]]))), mode);
    },
  };
}
export async function readFile(path: string, bytes: Uint8Array): Promise<FileTable> {
  const format = path.split('.').at(-1)!.toLowerCase();
  if (binary.test(path)) return arrow(bytes, format);
  const text = dec.decode(bytes);
  return ['json', 'jsonl', 'ndjson'].includes(format) ? json(text, format) : delimited(text, format);
}
