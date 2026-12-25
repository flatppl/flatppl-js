// Local import for Playground and Desktop. The Rust Formula API owns model
// construction, prior resolution, row selection and prepared data.
'use strict';

(function () {
  type Cell = string | number | boolean | null;
  type Kind = 'int' | 'real32' | 'real64' | 'bool' | 'factor';
  type Values = { kind: 'int' | 'real32' | 'real64' | 'bool'; values: (number | boolean)[] }
    | { kind: 'factor'; values: { levels: string[]; codes: number[]; ordered: boolean } };
  interface Column { name: string; valid?: boolean[]; values: Values }
  interface Table { nrows: number; columns: Column[]; unreadable?: [string, string][] }
  interface Field { name: string; cells: Cell[]; original?: Column }
  type Format = 'text' | 'json' | 'jsonl' | 'arrow';
  type Override = { name?: string; kind?: Kind };
  const enc = new TextEncoder();
  const dec = new TextDecoder('utf-8', { fatal: true });
  const kinds = { real64:'Number', int:'Integer', bool:'Boolean', factor:'Category' };
  const families = ('gaussian student exgaussian lognormal hurdle_lognormal bernoulli binomial beta_binomial '
    + 'zero_inflated_binomial poisson hurdle_poisson zero_inflated_poisson negbinomial hurdle_negbinomial '
    + 'zero_inflated_negbinomial geometric gamma hurdle_gamma exponential weibull beta zero_inflated_beta '
    + 'von_mises cumulative acat categorical wiener').split(' ');
  const separators: Record<string,string> = { comma:',', tab:'\t', semicolon:';', pipe:'|' };

  function detect(bytes: Uint8Array, name: string): Format {
    if (/\.(arrows?|ipc|feather)$/i.test(name)
        || bytes.subarray(0, 6).join() === '65,82,82,79,87,49' || bytes.subarray(0,4).join() === '255,255,255,255') return 'arrow';
    if (/\.(ndjson|jsonl)$/i.test(name)) return 'jsonl';
    if (/\.json$/i.test(name)) return 'json';
    if (/\.(tsv|csv|wsv)$/i.test(name)) return 'text';
    const text = dec.decode(bytes).trimStart();
    if (text.startsWith('{') && /}\s*\n\s*{/.test(text)) return 'jsonl';
    return /^[\[{]/.test(text) ? 'json' : 'text';
  }

  function separator(text: string, name: string) {
    if (/\.wsv$/i.test(name)) return ' ';
    // Count only separators outside quoted cells in the first record.
    const counts = new Map(Object.values(separators).map(c => [c, 0]));
    let quoted = false;
    for (const c of text.replace(/^[\r\n]+/, '')) {
      if (c === '"') quoted = !quoted;
      if (!quoted && /[\r\n]/.test(c)) break;
      if (!quoted && counts.has(c)) counts.set(c, counts.get(c)! + 1);
    }
    let best = /\.tsv$/i.test(name) ? '\t' : ',';
    for (const [c, n] of counts) if (n > counts.get(best)!) best = c;
    return best;
  }

  function splitRows(text: string, sep: string): string[][] {
    // WSV files in the gallery use runs of spaces and tabs between values.
    if (sep === ' ') return text.split(/\r\n?|\n/).map(line => line.trim())
      .filter(line => line && !line.startsWith('#')).map(line => line.split(/\s+/));
    const rows: string[][] = [];
    let row: string[] = [], cell = '', quoted = false, closed = false;
    for (let i = 0; i <= text.length; i++) {
      const c = text[i];
      if (quoted) {
        if (c === '"' && text[i + 1] === '"') { cell += '"'; i++; }
        else if (c === '"') { quoted = false; closed = true; }
        else if (c === undefined) throw Error('Unclosed quote in row ' + (rows.length + 1) + '.');
        else cell += c;
      } else if (c === sep || c === '\n' || c === '\r' || c === undefined) {
        if (c === sep || row.length || cell || closed) row.push(cell);
        cell = ''; closed = false;
        if (c === sep) continue;
        if (c === '\r' && text[i + 1] === '\n') i++;
        if (row.length) rows.push(row);
        row = [];
      } else if (c === '"' && !cell && !closed) quoted = true;
      else if (closed && /\s/.test(c)) continue;
      else if (closed || c === '"') throw Error('Unexpected text near a quote in row ' + (rows.length + 1) + '.');
      else cell += c;
    }
    return rows;
  }

  function textFields(text: string, sep: string, header: boolean, missing: string): Field[] {
    const rows = splitRows(text, sep);
    if (!rows.length) throw Error('No rows found.');
    const names = header ? rows.shift()!.map(s => s.trim()) : rows[0].map((_, i) => 'V' + (i + 1));
    if (names.includes('') || new Set(names).size !== names.length) throw Error('Use distinct, non-empty column names or turn the header off.');
    const markers = new Set(['', ...missing.split(',').map(s => s.trim())]);
    rows.forEach((row, i) => {
      if (row.length !== names.length) throw Error('Data row ' + (i + 1) + ' has ' + row.length + ' cells. Expected ' + names.length + '.');
    });
    return names.map((name, j) => ({ name, cells:rows.map(row => markers.has(row[j].trim()) ? null : row[j]) }));
  }

  function typedFields(table: Table): Field[] {
    return table.columns.map(original => {
      const { name, values, valid } = original;
      const cells = Array.from({length:table.nrows}, (_, i) => {
        if (valid && !valid[i]) return null;
        const v = values.kind === 'factor' ? values.values.levels[values.values.codes[i]] : values.values[i];
        if (v == null || (values.kind === 'int' && !Number.isSafeInteger(v)))
          throw Error('Cannot represent ' + name + ' at row ' + (i + 1) + ' exactly.');
        return v;
      });
      return { name, cells, original };
    });
  }

  const numeric = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/;
  function infer(field: Field): Kind {
    if (field.original) return field.original.values.kind;
    const values = field.cells.filter(v => v !== null).map(v => String(v).trim());
    if (!values.length) return 'factor';
    if (values.every(v => /^(true|false)$/i.test(v))) return 'bool';
    if (!values.every(v => numeric.test(v) && !/^[+-]?0\d/.test(v) && Number.isFinite(Number(v)))) return 'factor';
    if (!values.every(v => /^[+-]?\d+$/.test(v))) return 'real64';
    return values.every(v => Number.isSafeInteger(Number(v))) ? 'int' : 'factor';
  }

  function column(field: Field, name: string, kind: Kind): Column {
    if (field.original?.values.kind === kind) return { ...field.original, name };
    const valid = field.cells.map(v => v !== null);
    const mask = valid.includes(false) ? {valid} : {};
    if (kind === 'factor') {
      const levels = [...new Set(field.cells.filter(v => v !== null).map(String))].sort();
      const index = new Map(levels.map((s,i) => [s,i]));
      const codes = field.cells.map(v => v === null ? 0 : index.get(String(v))!);
      return { name, ...mask, values:{kind, values:{levels, codes, ordered:false}} };
    }
    const values = field.cells.map((v, i) => {
      if (v === null) return kind === 'bool' ? false : 0;
      const s = String(v).trim();
      if (kind === 'bool') {
        if (/^(true|false|1|0)$/i.test(s)) return /^(true|1)$/i.test(s);
      } else if (numeric.test(s) && (kind === 'int' ? Number.isSafeInteger(Number(s)) : Number.isFinite(Number(s)))) return Number(s);
      throw Error('Invalid ' + (kind === 'real32' ? 'number' : kinds[kind].toLowerCase()) + ' in ' + name + ', row ' + (i + 1) + '.');
    });
    return { name, ...mask, values:{kind, values} };
  }

  function suggestedName(name: string) {
    let value = name.replace(/[^A-Za-z0-9_.]+/g, '_');
    if (!/^[a-zA-Z]/.test(value) || /^(Intercept|TRUE|FALSE|NULL|Inf|NaN|NA|NA_(integer|real|complex|character)_)$/.test(value)) value = 'v_' + value;
    return value;
  }

const markup = `
    <header class="fm-row">
      <span id="fm-title">Model from formula</span>
      <span class="fm-grow"></span>
      <button id="fm-recipe" class="fp-btn">Open recipe…</button>
      <button id="fm-close" class="fp-btn" aria-label="Close formula">×</button>
    </header>
    <div class="fm-main">
      <div id="fm-note" class="fm-muted" role="status"></div>
      <section id="fm-table">
        <div class="fm-row">
          <select id="fm-existing" class="fp-input fm-grow" aria-label="Existing table">
            <option value="" disabled selected>Choose from Files…</option>
          </select>
          <button id="fm-file" class="fp-btn">Upload table…</button>
          <span id="fm-file-name" class="fm-muted fm-grow">Or drop a file here</span>
          <label>Format <select id="fm-format" class="fp-input">
            <option value="">Auto</option><option value="text">Delimited text</option>
            <option value="json">JSON</option><option value="jsonl">JSON Lines</option><option value="arrow">Arrow IPC</option>
          </select></label>
        </div>
        <textarea id="fm-paste" class="fp-input" aria-label="Paste table" spellcheck="false"
          placeholder="Paste cells from a spreadsheet, CSV, TSV, JSON or JSON Lines" rows="5"></textarea>
        <div id="fm-text-options" class="fm-row">
          <label>Separator <select id="fm-sep" class="fp-input">
            <option value="">Auto</option><option value="comma">Comma</option><option value="tab">Tab</option>
            <option value="semicolon">Semicolon</option><option value="pipe">Pipe</option>
          </select></label>
          <label><input id="fm-header" type="checkbox" checked> First row has names</label>
          <label>Missing <input id="fm-missing" class="fp-input" size="11" value="NA" title="Separate missing values with commas" placeholder="NA, null"></label>
          <span class="fm-muted">Blank cells count as missing.</span>
        </div>
        <div id="fm-size" class="fm-muted">CSV, TSV, WSV, JSON, JSON Lines and Arrow IPC, including compatible Feather files. Files stay on this device.</div>
        <div id="fm-preview"></div>
      </section>
      <section id="fm-model" hidden>
        <div class="fm-row">
          <label class="fm-grow">Formula <input id="fm-expression" class="fp-input" spellcheck="false" placeholder="y ~ x + (1 | group)"></label>
          <label>Family <select id="fm-family" class="fp-input"></select></label>
          <label>Link <input id="fm-link" class="fp-input" size="9" placeholder="Default" list="fm-links"></label>
          <datalist id="fm-links"><option>identity</option><option>log</option><option>logit</option><option>probit</option><option>cloglog</option><option>inverse</option><option>sqrt</option></datalist>
        </div>
        <div class="fm-row">
          <label>Insert <select id="fm-term" class="fp-input">
            <option value="response">Response</option><option value="term">Predictor</option>
            <option value="*">Main effects and interaction (*)</option><option value=":">Interaction only (:)</option>
            <option value="group">Group intercept (1 | g)</option><option value="slope">Group slope (1 + x | g)</option>
            <option value="insert">At cursor</option>
          </select></label>
          <span id="fm-hint" class="fm-muted"></span>
        </div>
        <div class="fm-row" id="fm-columns"></div>
        <details id="fm-advanced">
          <summary>Advanced options</summary>
          <p>Use Formula API JSON for dpars, nlpars, paired responses and options.</p>
          <textarea id="fm-extra" class="fp-input" rows="3" spellcheck="false" aria-label="Advanced formula options"
            placeholder='{"dpars":{"sigma":{"formula":"sigma ~ x"}},"options":{"center":false}}'></textarea>
        </details>
        <div class="fm-row">
          <span>Priors</span>
          <span class="fm-muted fm-grow">API defaults apply until you add an override.</span>
          <button class="fp-btn" id="fm-add-prior">+ Override</button>
        </div>
        <datalist id="fm-classes"></datalist><datalist id="fm-coefs"></datalist><datalist id="fm-groups"></datalist>
        <div id="fm-priors"></div>
        <div id="fm-review">
          <div class="fm-row" id="fm-summary"></div>
          <div id="fm-warning" class="fm-warning"></div>
          <div id="fm-design" class="fm-muted"></div>
          <details id="fm-parameters"><summary>Parameters and priors</summary><pre></pre></details>
          <details><summary>Generated source</summary><pre id="fm-source"></pre></details>
          <label id="fm-omit" hidden><input type="checkbox" id="fm-consent"> <span></span></label>
        </div>
      </section>
      <div id="fm-error" role="alert"></div>
    </div>
    <footer class="fm-row">
      <button id="fm-back" class="fp-btn" hidden>← Table</button>
      <label id="fm-folder-label" hidden>Folder <input id="fm-folder" size="20" class="fp-input" value="regression"></label>
      <span class="fm-grow fm-muted" id="fm-output"></span>
      <button id="fm-next" class="fp-btn fp-btn--primary" disabled>Formula →</button>
    </footer>`;

  window.FlatPPLWebFormula = { open(load, files, save) {
    const dialog = document.createElement('dialog');
    dialog.id = 'formula-dialog';
    dialog.setAttribute('aria-labelledby', 'fm-title');
    dialog.innerHTML = markup;
    document.body.append(dialog);
    const get = <T extends HTMLElement = HTMLElement>(id: string) => dialog.querySelector<T>('#fm-' + id)!;
    const input = (id: string) => get<HTMLInputElement>(id);
    const select = (id: string) => get<HTMLSelectElement>(id);
    const paste = get<HTMLTextAreaElement>('paste');
    const existing = select('existing');
    existing.append(...files.tables);
    existing.hidden = !files.tables.length;
    const expr = input('expression');
    const next = get<HTMLButtonElement>('next');
    const family = select('family');
    const term = select('term');
    const err = get('error');
    const folder = input('folder');
    const consent = input('consent');
    const overrides = new Map<string, Override>();
    let bytes: Uint8Array = new Uint8Array(), filename = '', version = 0;
    let fields: Field[] = [], unreadable: [string,string][] = [];
    let api: any, data: Table | undefined, generated: any, spec: any;
    let first = '', timer = 0, saving = false;
    const onModel = () => !get('model').hidden;
    const setError = (e: unknown) => { err.textContent = e instanceof Error ? e.message : String(e); };
    const close = () => { if (!saving) dialog.close(); };
    get('close').onclick = close;
    dialog.oncancel = e => { if (saving) e.preventDefault(); };
    dialog.onclose = () => { version++; clearTimeout(timer); dialog.remove(); };
    family.replaceChildren(...families.map(f => new Option(f, f)));
    get('classes').replaceChildren(...'b Intercept sigma sd cor nu shape phi zi hu disc threshold'.split(' ').map(s => new Option(s,s)));

    function settings() {
      return {
        format:select('format').value, separator:select('sep').value,
        header:input('header').checked, missing:input('missing').value,
        columns:Object.fromEntries(overrides),
      };
    }

    function invalidate() {
      clearTimeout(timer);
      next.disabled = true;
      consent.checked = false;
      generated = undefined;
      get('review').hidden = true;
      get('review').style.visibility = '';
      err.textContent = '';
    }

    function validateTable() {
      invalidate();
      data = undefined;
      try {
        const used = new Set<string>();
        const columns = fields.map(field => {
          const override = overrides.get(field.name);
          const name = override?.name ?? suggestedName(field.name);
          if (!name || name !== suggestedName(name)) throw Error('Use a name that begins with a letter and contains letters, digits, dots or underscores.');
          if (used.has(name)) throw Error('Choose a distinct name for each column. Duplicate name “' + name + '”.');
          used.add(name);
          return column(field, name, override?.kind ?? infer(field));
        });
        if (!columns.length || !fields[0].cells.length) throw Error('The table needs at least one data row and one readable column.');
        data = {nrows:fields[0].cells.length, columns, unreadable};
        next.disabled = false;
      } catch (e) { setError(e); }
    }

    function preview(description: string) {
      const n = fields[0]?.cells.length || 0;
      const skipped = unreadable.map(([name,reason]) => name + ' (' + reason + ')');
      get('size').textContent = [description, n.toLocaleString() + ' rows', fields.length + ' columns',
        n > 8 ? 'First 8 shown' : '', skipped.length ? 'Unreadable columns ' + skipped.join(', ') : ''].filter(Boolean).join(' · ');
      const table = document.createElement('table');
      const head = table.createTHead().insertRow();
      const body = table.createTBody();
      const rows = Array.from({length:Math.min(8, n)}, () => body.insertRow());
      fields.forEach(field => {
        const th = document.createElement('th');
        const key = field.name;
        const rename = document.createElement('input');
        rename.value = overrides.get(key)?.name ?? suggestedName(key);
        rename.className = 'fp-input';
        rename.setAttribute('aria-label', 'Name for ' + key);
        rename.title = 'Source column · ' + key;
        rename.oninput = () => {
          overrides.set(key, {...overrides.get(key), name:rename.value.trim()});
          validateTable();
        };
        const type = document.createElement('select');
        type.className = 'fp-input';
        type.setAttribute('aria-label', 'Type for ' + key);
        const inferred = infer(field);
        type.add(new Option('Auto · ' + (inferred === 'real32' ? 'Float32' : kinds[inferred]), ''));
        for (const [k,v] of Object.entries(kinds)) type.add(new Option(v,k));
        type.value = overrides.get(key)?.kind ?? '';
        type.onchange = () => {
          overrides.set(key, {...overrides.get(key), kind:type.value as Kind || undefined});
          validateTable();
        };
        th.append(rename, type);
        if (key !== rename.value) th.append(document.createTextNode(key));
        head.append(th);
        rows.forEach((row,i) => {
          const td = row.insertCell(), v = field.cells[i];
          td.textContent = v === null ? 'Missing' : String(v);
          td.title = td.textContent;
          if (v === null) td.className = 'fm-muted';
        });
      });
      get('preview').replaceChildren(table);
      validateTable();
    }

    function clearTable() {
      fields = []; unreadable = []; data = undefined;
      get('preview').replaceChildren();
      get('text-options').hidden = false;
      get('size').textContent = '';
    }

    async function readTable() {
      const request = ++version;
      invalidate();
      clearTable();
      if (!bytes.length) { setError('Choose a table or paste rows.'); return; }
      let hint = '';
      try {
        const format = (select('format').value || detect(bytes, filename)) as Format;
        get('text-options').hidden = format !== 'text';
        get('size').textContent = 'Reading table…';
        const wasm = await load();
        if (request !== version) return;
        api = wasm;
        if (!api.formula_files || !api.formula_table) throw Error('This build needs the Formula API with table import.');
        let description: string;
        if (format === 'text') {
          const text = dec.decode(bytes);
          const sep = separators[select('sep').value] ?? separator(text,filename);
          fields = textFields(text, sep, input('header').checked, input('missing').value);
          description = ({ ',':'Comma', ';':'Semicolon', '\t':'Tab', '|':'Pipe', ' ':'Whitespace' } as Record<string,string>)[sep] + ' separator';
        } else {
          const lines = format === 'jsonl';
          const raw = lines ? enc.encode('[' + dec.decode(bytes).split(/\r?\n/).filter(s => s.trim()).join(',') + ']') : bytes;
          if (format === 'json') hint = 'Use a JSON array of row objects or an object of equal-length column arrays.';
          const table: Table = JSON.parse(api.formula_table(lines ? 'json' : format, raw));
          fields = typedFields(table);
          unreadable = table.unreadable || [];
          description = lines ? 'JSON Lines' : format === 'arrow' ? 'Arrow IPC' : 'JSON';
        }
        preview(description);
      } catch (e) {
        if (request !== version) return;
        get('size').textContent = hint;
        setError(e);
      }
    }

function addPrior(prior: Record<string,string | number> = {class:'b'}) {
      const row = document.createElement('div');
      row.className = 'fm-prior';
      const cell = (parent: HTMLElement, key: string, label: string, hint: string, list?: string) => {
        const el = document.createElement('input');
        el.name = key; el.className = 'fp-input'; el.spellcheck = false;
        el.value = String(prior[key] ?? ''); el.placeholder = hint;
        if (list) el.setAttribute('list', 'fm-' + list);
        const box = document.createElement('label');
        box.append(label,el);
        parent.append(box);
        return el;
      };
      const target = cell(row, 'class', 'Class', 'b', 'classes');
      cell(row, 'coef', 'Coefficient', 'All', 'coefs');
      cell(row, 'prior', 'Prior', 'normal(0, 1)');
      cell(row, 'lb', 'Lower', '—');
      cell(row, 'ub', 'Upper', '—');
      const more = document.createElement('details');
      more.innerHTML = '<summary>Scope</summary>';
      cell(more, 'group', 'Group', 'All', 'groups');
      cell(more, 'dpar', 'Response parameter', 'Default');
      cell(more, 'nlpar', 'Nonlinear parameter', 'Default');
      more.open = !!(prior.group || prior.dpar || prior.nlpar);
      const remove = document.createElement('button');
      remove.className = 'fp-btn'; remove.textContent = '×';
      remove.setAttribute('aria-label','Remove prior');
      remove.onclick = () => { row.remove(); schedule(); };
      row.append(remove,more);
      get('priors').append(row);
      return target;
    }

    function specification() {
      const extra = JSON.parse(input('extra').value.trim() || '{}');
      if (!extra || typeof extra !== 'object' || Array.isArray(extra)
        || ['formula','family','link','data','priors'].some(k => Object.hasOwn(extra,k)))
        throw Error('Use Advanced options for extra formulas and options only.');
      const priors = Array.from(get('priors').children, row => {
        const entry: Record<string,string|number> = {};
        for (const control of row.querySelectorAll('input')) {
          const key = control.name, value = control.value.trim();
          if (value) entry[key] = (key === 'lb' || key === 'ub') && numeric.test(value) ? Number(value) : value;
        }
        if (!entry.class || !entry.prior) throw Error('Enter a class and prior for each override.');
        return entry;
      });
      return { ...extra, formula:expr.value.trim(), family:family.value,
        link:input('link').value.trim() || undefined, priors };
    }

    function generate() {
      if (!data || !onModel()) return;
      if (!expr.value.trim()) { setError('Choose a response or type a formula.'); return; }
      try {
        spec = specification();
        const result = JSON.parse(api.formula_files(JSON.stringify({...spec,data}), 'data.json'));
        const info = result.info;
        const kept = new Set<number>(info.training_rows);
        const count = data.nrows - kept.size;
        const omitted: number[] = [];
        for (let i = 0; i < data.nrows && omitted.length < Math.min(10, count); i++)
          if (!kept.has(i)) omitted.push(i + 1);
        get('omit').hidden = !count;
        get('omit').querySelector('span')!.textContent = 'Omit ' + count + (count === 1 ? ' row' : ' rows')
          + ' with missing model data (' + omitted.join(', ') + (count > 10 ? ', …' : '') + ').';
        get('summary').textContent = [kept.size + ' of ' + data.nrows + ' rows', info.family + ' (' + info.link + ')',
          info.parameters.filter((p:any) => !p.derived).length + ' sampled parameters'].join(' · ');
        const slopes: string[] = info.design_columns ?? [];
        get('design').textContent = slopes.length ? 'Design columns · ' + slopes.join(', ') : '';
        get('coefs').replaceChildren(...slopes.map(s => new Option(s,s)));
        get('groups').replaceChildren(...Object.keys(info.group_levels ?? {}).map(s => new Option(s,s)));
        const improper = Object.keys(info.prior_factors ?? {}).filter(k => info.prior_factors[k].mass === 'locallyfinite');
        get('warning').textContent = info.has_improper_prior
          ? 'Improper prior' + (improper.length ? ' on ' + improper.join(', ') : '') + '. Prior sampling is unavailable.'
          : info.prior_sampling === 'unavailable' ? 'Prior sampling is unavailable for this model.' : '';
        const definitions = result.source.split('\n').filter((s:string) =>
          Object.hasOwn(info.prior_factors ?? {}, s.split(' ', 1)[0]));
        get('parameters').querySelector('pre')!.textContent = info.parameters.map((p:any) =>
          p.name + ' · ' + (p.derived ? 'derived' : p.binding + ' · ' + (info.prior_factors?.[p.binding]?.mass || p.role))
        ).join('\n') + '\n\n' + definitions.join('\n') + '\n\n' + info.default_prior_rule;
        result.source = '# Formula · ' + spec.formula.replace(/[\r\n]+/g,' ') + '\n' + result.source;
        get('source').textContent = result.source;
        generated = result;
        get('review').hidden = false;
        next.disabled = !!count;
        err.textContent = '';
      } catch (e) { setError(e); }
    }

    function schedule() {
      clearTimeout(timer);
      next.disabled = true;
      consent.checked = false;
      generated = undefined;
      // Preserve the dialog position while the user is still typing.
      get('review').style.visibility = 'hidden';
      timer = window.setTimeout(() => { invalidate(); generate(); }, 220);
    }

    function toolHint() {
      get('hint').textContent = first ? 'Selected ' + first + ' · choose ' + (term.value === 'slope' ? 'a group' : 'another column')
        : ({ response:'Choose the outcome.', term:'Choose one or more predictors.', group:'Choose a grouping column.',
          slope:'Choose a predictor, then a group.', insert:'Choose a column to insert.' } as Record<string,string>)[term.value]
          ?? 'Choose two columns.';
    }

    function insert(name: string) {
      const op = term.value;
      if (op === 'response') {
        expr.value = name + ' ~ ' + (expr.value.includes('~') ? expr.value.slice(expr.value.indexOf('~') + 1).trim() : '');
        term.value = 'term';
      } else if (op === 'insert') {
        expr.setRangeText(name,expr.selectionStart!,expr.selectionEnd!,'end');
        expr.focus();
      } else {
        const pair = op === '*' || op === ':' || op === 'slope';
        if (pair && !first) { first = name; toolHint(); return; }
        const value = op === 'group' ? '(1 | ' + name + ')' : op === 'slope' ? '(1 + ' + first + ' | ' + name + ')'
          : pair ? first + ' ' + op + ' ' + name : name;
        const before = expr.value.trimEnd();
        expr.value = before + (!before || /[~+*:\-]$/.test(before) ? ' ' : ' + ') + value;
      }
      first = ''; toolHint(); schedule();
    }

    function stage(model: boolean) {
      invalidate();
      get('table').hidden = model;
      for (const id of ['model','back','folder-label']) get(id).hidden = !model;
      next.textContent = model ? 'Create model' : 'Formula →';
      get('output').textContent = model ? 'New folder · model.flatppl, data.json and recipe.json. Prepared data can contain private values.' : '';
      dialog.querySelector('.fm-main')!.scrollTop = 0;
      if (!model || !data) { next.disabled = !data; return; }
      term.value = expr.value.includes('~') ? 'term' : 'response';
      first = ''; toolHint();
      get('columns').replaceChildren(...data.columns.map(c => {
        const button = document.createElement('button');
        button.textContent = c.name; button.className = 'fp-btn'; button.onclick = () => insert(c.name);
        return button;
      }));
      expr.focus();
      if (expr.value.trim()) generate();
    }

    function restore(recipe: any) {
      const setup = recipe?.playground;
      if (typeof setup?.spec?.formula !== 'string' || !setup.import || !families.includes(setup.spec.family))
        throw Error('Choose a recipe.json created by the Playground formula editor.');
      const {formula, family:response, link, priors, ...extra} = setup.spec;
      const options = setup.import;
      expr.value = formula; family.value = response; input('link').value = link ?? '';
      input('extra').value = Object.keys(extra).length ? JSON.stringify(extra,null,2) : '';
      get('priors').replaceChildren();
      for (const prior of priors) addPrior(prior);
      select('format').value = options.format;
      select('sep').value = options.separator;
      input('header').checked = options.header;
      input('missing').value = options.missing;
      folder.value = setup.folder;
      overrides.clear();
      for (const [k,v] of Object.entries(options.columns as Record<string,Override>)) overrides.set(k,v);
      stage(false);
      get('note').textContent = 'Recipe · ' + formula + ' · Choose a table to generate a new fit. Existing files stay intact.';
      if (bytes.length) void readTable();
    }

    /** Read only the chosen file. A later selection or paste supersedes a pending fetch. */
    async function readFile(file: File | string, recipe = false) {
      const current = ++version;
      invalidate();
      const name = typeof file === 'string' ? file.split('/').pop()! : file.name;
      const isRecipe = recipe || /^recipe\.json$/i.test(name);
      if (!isRecipe) {
        clearTable();
        bytes = new Uint8Array();
        get('size').textContent = 'Reading table…';
      }
      try {
        const raw = typeof file === 'string' ? await files.read(file) : new Uint8Array(await file.arrayBuffer());
        if (current !== version) return;
        if (!raw) throw Error('File is not available: ' + name);
        if (isRecipe) {
          const parsed = JSON.parse(dec.decode(raw));
          if (recipe || parsed?.playground?.spec) { restore(parsed); return; }
        }
        bytes = raw;
        filename = name;
        existing.value = typeof file === 'string' && !isRecipe ? file : '';
        paste.value = ''; paste.rows = 1;
        get('file-name').textContent = existing.value ? '' : name;
        if (!get('note').textContent) {
          folder.value = filename.replace(/\.[^.]+$/, '').replace(/[^a-zA-Z0-9._-]+/g,'-') || 'regression';
          overrides.clear();
        }
        await readTable();
      } catch (e) {
        if (current !== version) return;
        if (!isRecipe) { existing.value = ''; get('size').textContent = ''; }
        setError(e);
      }
    }

    function browse(recipe: boolean) {
      const picker = document.createElement('input');
      picker.type = 'file';
      if (recipe) picker.accept = '.json';
      picker.onchange = () => { if (picker.files?.[0]) void readFile(picker.files[0], recipe); };
      picker.click();
    }

    get('file').onclick = () => browse(false);
    existing.onchange = () => { void readFile(existing.value); };
    get('recipe').onclick = () => browse(true);
    get('table').ondragover = e => { e.preventDefault(); e.stopPropagation(); };
    get('table').ondrop = e => {
      e.preventDefault(); e.stopPropagation();
      const f = e.dataTransfer?.files[0];
      if (f) void readFile(f);
    };
    paste.oninput = () => {
      if (filename && !get('note').textContent) {
        folder.value = 'regression';
        overrides.clear();
      }
      existing.value = '';
      filename = ''; bytes = enc.encode(paste.value); paste.rows = paste.value ? 2 : 5;
      get('file-name').textContent = paste.value ? 'Pasted table' : 'Or drop a file here';
      void readTable();
    };
    for (const id of ['format','sep','header','missing']) get(id).oninput = () => { if (bytes.length) void readTable(); };
    get('back').onclick = () => stage(false);
    term.onchange = () => { first = ''; toolHint(); };
    get('add-prior').onclick = () => { addPrior().focus(); schedule(); };
    for (const id of ['expression','family','link','extra','priors']) get(id).oninput = () => {
      if (id === 'expression') {
        if (!expr.value.trim()) term.value = 'response';
        else if (term.value === 'response' && expr.value.includes('~')) term.value = 'term';
      }
      first = ''; toolHint(); schedule();
    };
    consent.onchange = () => { next.disabled = !generated || !consent.checked; };
    next.onclick = async () => {
      if (!onModel()) { stage(true); return; }
      if (!generated || saving || (!get('omit').hidden && !consent.checked)) return;
      const name = folder.value.trim();
      if (!name) { setError('Give the new folder a name.'); return; }
      saving = true; next.disabled = true;
      try {
        const recipe = { ...generated.recipe, playground:{spec,import:settings(),folder:name} };
        await save(name, {
          'model.flatppl':enc.encode(generated.source),
          'data.json':enc.encode(JSON.stringify(generated.data) + '\n'),
          'recipe.json':enc.encode(JSON.stringify(recipe,null,2) + '\n'),
        });
        dialog.close();
      } catch (e) { setError(e); next.disabled = false; }
      finally { saving = false; }
    };
    dialog.showModal();
    (existing.hidden ? get('file') : existing).focus();
    if (files.path) void readFile(files.path);
  }};
})();
