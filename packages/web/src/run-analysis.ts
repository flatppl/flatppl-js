// Desktop run library. Keep the editor, Compare and their linked windows
// alive while a separate view inspects the selected run folders.
import {analyze, association, diagnostics, shortest} from './run-statistics.js';
import type {Run, Filter, AnalysisTools, Contrast, Slice} from './run-statistics.js';
import {drawFigure, esc, palettes, plots, raster} from './run-figure.js';
import type {Figure, Panel} from './run-figure.js';

const number = (x:number) => Number.isFinite(x) ? String(+x.toPrecision(5)) : '—';
const pct = (x:number) => number(100*x) + '%';
const cell = (x:unknown) => typeof x === 'number' ? number(x) : esc(x ?? '—');
const table = (heads:string[], rows:unknown[][]) => `<div class="ra-scroll"><table><thead><tr>${heads.map(h => '<th>'+esc(h)+'</th>').join('')}</tr></thead>
  <tbody>${rows.map(row => '<tr>'+row.map(x => '<td>'+cell(x)+'</td>').join('')+'</tr>').join('')}</tbody></table></div>`;
const options = (keys:string[], selected = '') => keys.map(k =>
  `<option value="${esc(k)}" ${selected === k ? 'selected' : ''}>${esc(k)}</option>`).join('');
const choices = (labels:Record<string,string>) =>
  Object.entries(labels).map(([v,k]) => `<option value="${esc(v)}">${esc(k)}</option>`).join('');
const relations = '<option value=">">&gt;</option><option value="<">&lt;</option><option value="between">between</option>';
const bound = (name:string, label:string, value = '') =>
  `<input type="number" step="any" name="${name}" aria-label="${label}" value="${value}" placeholder="Auto">`;
const check = (name:string,label:string,on=false) => `<label><input type="checkbox" name="${name}" ${on?'checked':''}>${label}</label>`;
const button = (cmd:string,label:string,primary=false) =>
  `<button type="button" class="fp-btn ${primary?'fp-btn--primary':''}" data-action="${cmd}">${label}</button>`;

function inspector(runs:Run[], f:Figure) {
  return `<aside class="ra-inspector" hidden>
    <h3>Figure</h3>
    <div class="ra-line ra-layout">${button('store','Save layout')+button('recall','Load layout')}</div>
    <label>Plot<select name="plot">${choices(plots)}</select></label>
    <label>Title<input name="title" placeholder="Optional"></label>
    <label>Y label<input name="yLabel" placeholder="Automatic"></label>
    <label data-for="kde">Bandwidth${bound('bandwidth','Bandwidth')}</label>
    <label data-for="histogram">Bins${bound('bins','Bins','80')}</label>
    <label>Paper width<select name="preset">${choices({'178':'178 mm · double','89':'89 mm · single',custom:'Custom'})}</select></label>
    <div class="ra-two"><label>Width (mm)${bound('width','Width (mm)','178')}</label><label>Height (mm)${bound('height','Height (mm)','105')}</label></div>
    <div class="ra-two"><label>Columns${bound('columns','Columns','2')}</label><label>Type (pt)${bound('font','Type (pt)','9')}</label></div>
    <label>Palette<select name="palette">${options(Object.keys(palettes))}</select></label>
    <div class="ra-checks">${check('serif','Serif')+check('grid','Grid',true)+check('bands','Quantile band')+check('legend','Legend',true)}</div>
    <h3>Panel</h3>
    <label>Quantity<select name="panel"></select></label>
    <label>X label<input name="xlabel"></label>
    <div class="ra-two"><label>Lower${bound('min','Lower')}</label><label>Upper${bound('max','Upper')}</label></div>
    <label data-axis-y>Y maximum${bound('yMax','Y maximum')}</label>
    <label>Reference${bound('reference','Reference')}</label>
    ${check('log','Logarithmic x axis')}
    <h3>Legend labels</h3>
    ${runs.map((_,i) => `<label>M${i+1}<input name="label${i}" value="${esc(f.labels[i])}"></label>`).join('')}
  </aside>`;
}

export function openAnalysis(runs: Run[], tools: AnalysisTools, preferred:Set<string>, ids:string[], qs?: number[]) {
  if (!document.querySelector('link[href="run-analysis.css"]')) {
    const css = document.createElement('link');
    css.rel = 'stylesheet';
    css.href = 'run-analysis.css';
    document.head.append(css);
  }
  const view = document.createElement('dialog');
  view.className = 'run-analysis';
  view.setAttribute('aria-label','Run analysis');
  const keys = [...new Set(runs.flatMap(r => r.keys))];
  const generated = [...new Set(runs.flatMap(r => r.generated))].filter(k => !keys.includes(k));
  const fields = [...keys,...generated];
  const selected = new Set([...preferred].filter(k => fields.includes(k)));
  if (!selected.size) {
    const shared = fields.filter(k => runs.every(r => r.keys.includes(k) || r.generated.includes(k)));
    for (const k of (shared.length ? shared : fields).slice(0,4)) selected.add(k);
  }
  const enabled = new Set(runs.map((_,i) => i));
  const contrasts = new Map<string, Contrast>();
  const f:Figure = {title:'', plot:'kde', yLabel:'', width:178, height:105, font:9, columns:2, grid:true,
    bands:false, legend:true, serif:false, palette:'Ink', bins:80, panels:new Map(),
    labels:runs.map((r,i) => runs.some((a,j)=>j!==i && a.name===r.name) ? 'M'+(i+1)+' · '+r.name : r.name)};
  const tabs = {summary:'Summary', pairs:'Relationships', diagnostics:'Diagnostics', figure:'Figure'};
  let tab:keyof typeof tabs = 'summary';
  view.innerHTML = `<header><strong>Run analysis</strong>
    <nav>${Object.entries(tabs).map(([id,title]) => button(id,title)).join('')}</nav>
    <span class="ra-fill"></span>
    <span class="ra-export"><select aria-label="Export format" name="format">${options(['PDF','SVG','PNG'])}</select>
    <select aria-label="Print resolution" name="dpi">${choices({'300':'300 dpi','600':'600 dpi'})}</select></span>
    ${button('export','Export CSV',true)}${button('close','Close')}</header>
    <div class="ra-body">
      <aside class="ra-list">
        <h3>Runs</h3>
        ${runs.map((r,i) => `<label class="ra-run"><input type="checkbox" data-run="${i}" checked>
          <span><b>M${i+1} · ${esc(r.name)}</b><small>${esc(r.run)}</small><small>${esc(r.method)} · ${r.n.toLocaleString('en-US')} rows${r.revision?' · '+esc(r.revision.slice(0,9)):''}</small></span></label>`).join('')}
        <h3>Quantities</h3>
        <input type="search" aria-label="Find a quantity" name="search" placeholder="Find a quantity">
        <div class="ra-line">${button('all','All')+button('shared','Shared')+button('clear','Clear')}</div>
        <div class="ra-fields"></div>
        <details><summary>New contrast</summary>
          <label>First<select name="left">${options(fields)}</select></label>
          <label>Operation<select name="op">${options(['−','+','×','÷'])}</select></label>
          <label>Second<select name="right">${options(fields,fields[1])}</select></label>
          ${button('contrast','Add contrast')}
          <small>Pairs values within each saved row.</small>
        </details>
      </aside>
      <main>
        <section class="ra-controls">
          <div class="ra-line">
            <label class="ra-qs">Quantiles<input name="qs" value="${esc((qs || [.05,.25,.5,.75,.95]).join(', '))}"></label>
            <label data-tab="summary">Interval mass${bound('mass','Interval mass','0.9')}</label>
            <div class="ra-line" data-tab="summary">
              <label>Probability<select name="prob" aria-label="Probability">${relations}</select></label>
              ${bound('cut','Probability threshold','0')+bound('high','Probability upper bound','1')}
            </div>
            <label data-tab="pairs">Statistic<select name="statistic">${options(['Correlation','Covariance'])}</select></label>
          </div>
          <div class="ra-line ra-filter"><label>Condition<select name="filter">${options(['All draws',...fields])}</select></label>
          <span class="ra-line" data-condition><select name="cond" aria-label="Condition operator">${relations}</select>
            ${bound('limit','Condition threshold','0')+bound('upper','Condition upper bound','1')+button('reset','Clear condition')}</span>
          <small class="ra-mass"></small></div>
        </section>
        <p role="status"></p><div class="ra-results"></div>
      </main>
      ${inspector(runs,f)}
    </div>`;
  document.body.append(view);
  const el = (sel:string) => view.querySelector<HTMLElement>(sel)!;
  const field = (name:string) => el('[name="'+name+'"]') as HTMLInputElement;
  const val = (name:string) => field(name).value;
  const on = (name:string) => field(name).checked;
  const status = el('[role=status]'), results = el('.ra-results'), save = el('[data-action=export]') as HTMLButtonElement;
  const selectedRuns = () => runs.filter((_,i) => enabled.has(i));
  const numeric = (name:string, lo=-Infinity, hi=Infinity, integer=false) => {
    const v = Number(val(name));
    if (!val(name) || !Number.isFinite(v) || v < lo || v > hi || (integer && !Number.isInteger(v))) {
      const label = field(name).getAttribute('aria-label') || name;
      throw new Error('Check ' + label + (lo > -Infinity && hi < Infinity ? ' (' + lo + '–' + hi + ')' : '') + '.');
    }
    return v;
  };
  const maybe = (name:string) => val(name) ? numeric(name) : undefined;
  function rule(op:string, low:string, high:string) {
    const test = val(op) as Filter['op'];
    const a = numeric(low), b = test === 'between' ? numeric(high) : a;
    if (b < a) throw new Error('The upper bound must be at least the lower bound.');
    return {op:test, cut:a, high:b};
  }
  function showFields() {
    const query = val('search').toLowerCase();
    const list = (title:string, items:string[]) => {
      const rows = items.filter(k=>k.toLowerCase().includes(query));
      return rows.length ? `<small>${title}</small>` + rows.map(k =>
        `<label><input type="checkbox" data-key="${esc(k)}" ${selected.has(k)?'checked':''}><code>${esc(k)}</code></label>`).join('') : '';
    };
    el('.ra-fields').innerHTML = list('Contrasts',[...contrasts.keys()]) + list('Sampled',keys) + list('Generated',generated) || '<small>No matches</small>';
  }
  function loadPanel() {
    const key = val('panel');
    const config = f.panels.get(key) || {label:key, log:false} as Panel;
    if (key) f.panels.set(key,config);
    field('xlabel').value = config.label;
    for (const prop of ['min','max','reference','yMax'] as const) field(prop).value = String(config[prop] ?? '');
    field('log').checked = config.log;
  }
  function updatePanels() {
    const key = val('panel');
    field('panel').innerHTML = options([...selected],key);
    loadPanel();
    for (const name of selected) if (!f.panels.has(name)) f.panels.set(name,{label:name,log:false});
  }
  function figureOptions() {
    f.plot = val('plot') as Figure['plot'];
    f.width = numeric('width',60,420);
    f.height = numeric('height',40,600);
    f.font = numeric('font',5,24);
    f.columns = numeric('columns',1,6,true);
    f.palette = val('palette') as Figure['palette'];
    f.bins = f.plot === 'histogram' ? numeric('bins',1,10000,true) : 80;
    f.bandwidth = f.plot === 'kde' ? maybe('bandwidth') : undefined;
    if (f.bandwidth != null && f.bandwidth <= 0) throw new Error('Use a positive bandwidth or leave it blank for automatic bandwidth.');
    f.title = val('title');
    f.yLabel = val('yLabel');
    for (const prop of ['serif','grid','legend','bands'] as const) f[prop] = on(prop);
    f.labels = runs.map((r,i)=>val('label'+i) || r.name);
    const key = val('panel');
    if (key) f.panels.set(key,{label:val('xlabel') || key, log:on('log'), min:maybe('min'), max:maybe('max'), yMax:maybe('yMax'), reference:maybe('reference')});
  }

  // One editable layout per ordered selection. The app profile stores
  // labels and settings only. The run folders remain untouched.
  const layoutKey = 'flatppl.figure.1.'+ids.join('.');
  const recall = el('[data-action=recall]') as HTMLButtonElement;
  recall.disabled = !localStorage.getItem(layoutKey);
  recall.title = 'Load the layout for these runs in this order';
  el('[data-action=store]').title = 'Save the current layout for these runs on this computer';
  function storeLayout() {
    const controls = ['preset','width','height','columns','font','plot','palette','title','yLabel','bandwidth','bins',
      'format','dpi','qs','filter','cond','limit','upper',...runs.map((_,i)=>'label'+i)];
    const values = Object.fromEntries(controls.map(k=>[k,val(k)]));
    const checks = Object.fromEntries(['bands','grid','serif','legend'].map(k=>[k,on(k)]));
    localStorage.setItem(layoutKey, JSON.stringify({values,checks,
      enabled:[...enabled],selected:[...selected],panels:[...f.panels],contrasts:[...contrasts]}));
    recall.disabled = false;
    status.textContent = 'Saved the layout for this run selection.';
  }
  function loadLayout() {
    const plan = JSON.parse(localStorage.getItem(layoutKey)!);
    contrasts.clear();
    for (const [k,v] of plan.contrasts) contrasts.set(k,v);
    field('filter').innerHTML = options(['All draws',...fields,...contrasts.keys()]);
    for (const key of Object.keys(plan.values)) field(key).value = plan.values[key];
    for (const key of Object.keys(plan.checks)) field(key).checked = plan.checks[key];
    enabled.clear();
    for (const i of plan.enabled) enabled.add(i);
    for (const c of view.querySelectorAll<HTMLInputElement>('[data-run]')) c.checked = enabled.has(Number(c.dataset.run));
    f.panels = new Map(plan.panels);
    selected.clear();
    for (const k of plan.selected) selected.add(k);
    field('search').value = '';
  }
  let svg = '', csv: unknown[][] = [];
  function heading(i:number) {
    return `<h3><span class="ra-key">M${i+1}</span> ${esc(runs[i].name)} <small>${esc(runs[i].run)}</small></h3>`;
  }
  function summary(slices:Slice[], names:string[], quantiles:number[]) {
    const mass = numeric('mass',0,1);
    const test = rule('prob','cut','high');
    const event = test.op === 'between' ? test.cut+' ≤ x ≤ '+test.high : 'x '+test.op+' '+test.cut;
    const heads = ['Quantity','Run','Mean','SD', ...quantiles.map(q=>'q'+q),pct(mass)+' lower',pct(mass)+' upper','P('+event+')'];
    const rows = [];
    csv = [['Folder','Target','Method',...heads]];
    for (const key of names) for (const slice of slices) {
      const s = slice.stats.get(key);
      const row = [key,'M'+(slice.index+1),...(s ? [s.mean,s.sd,...quantiles.map(p=>s.q(p)),...shortest(s,mass),tools.prob(s,test)]
        : Array(heads.length-2).fill(null))];
      rows.push(row);
      csv.push([slice.run.run,slice.run.name,slice.run.method,...row]);
    }
    return table(heads,rows) + '<p>Each row uses one fit and its saved weights. The bounds give the shortest single interval with at least the chosen mass. A dash means no matching draws.</p>';
  }
  function relationships(slices:Slice[], names:string[]) {
    if (names.length < 2) throw new Error('Choose at least two quantities.');
    const cov = val('statistic') === 'Covariance';
    const html = slices.map(slice => {
      const columns = names.filter(k => slice.stats.has(k));
      if (columns.length < 2) return heading(slice.index)+'<p>Fewer than two matching quantities.</p>';
      const heads = [val('statistic'),...columns];
      const rows = columns.map(a => [a,...columns.map(b=>association(slice,a,b,cov))]);
      csv.push([slice.run.run,slice.run.name],heads,...rows,[]);
      return heading(slice.index)+table(heads,rows);
    }).join('');
    return html + '<p>Each matrix pairs values from the same saved row. Correlations use the weighted Pearson coefficient. Constant quantities have no defined correlation.</p>';
  }
  function report() {
    return '<p>Diagnostics describe the original run, before conditions. Weight ESS measures weight concentration. Chain diagnostics appear when the sampler reports them.</p>'+
      runs.map((r,i) => {
        if (!enabled.has(i)) return '';
        const d = r.diagnostics || {};
        const stats = diagnostics(r);
        csv.push([r.run,r.name,r.method],Object.keys(stats),Object.values(stats));
        let html = heading(i)+table(Object.keys(stats),[Object.values(stats)]);
        const params = Object.entries<any>(d.perParam || {});
        if (params.length) {
          const columns = ['Parameter','R̂','Bulk ESS'];
          const rows = params.map(([name,p])=>[name || r.name,p.rHat,p.essBulk]);
          html += table(columns,rows);
          csv.push(columns,...rows);
        }
        if (d.chainStats?.length) {
          const columns = ['Chain','Warmup','Draws','Acceptance','Step size','Divergences','Depth hits'];
          const rows = d.chainStats.map((c:any,j:number)=>[(c.chainId ?? j)+1,c.warmup,c.draws,c.acceptRate,c.stepSize,c.divergences,c.depthLimitHits]);
          html += table(columns,rows);
          csv.push(columns,...rows);
        }
        csv.push([]);
        return html;
      }).join('');
  }
  function visibility() {
    const figure = tab === 'figure';
    for (const btn of view.querySelectorAll('nav button')) btn.setAttribute('aria-pressed',String(btn.getAttribute('data-action')===tab));
    el('.ra-controls').hidden = tab === 'diagnostics';
    el('.ra-qs').hidden = tab === 'pairs';
    for (const c of view.querySelectorAll<HTMLElement>('[data-tab]')) c.hidden = c.dataset.tab !== tab;
    el('.ra-inspector').hidden = el('.ra-export').hidden = !figure;
    for (const c of view.querySelectorAll<HTMLElement>('[data-for]')) c.hidden = c.dataset.for !== val('plot');
    const intervals = val('plot') === 'intervals';
    el('[data-axis-y]').hidden = intervals;
    for (const prop of ['bands','yLabel','legend']) field(prop).closest('label')!.hidden = intervals;
    field('dpi').hidden = val('format') !== 'PNG';
    field('high').hidden = val('prob') !== 'between';
    field('upper').hidden = val('cond') !== 'between';
    el('[data-condition]').hidden = val('filter') === 'All draws';
    save.textContent = 'Export '+(figure ? val('format') : 'CSV');
  }
  let cacheKey = '', cache:Slice[] = [], request = 0;
  async function render() {
    const seq = ++request;
    visibility();
    status.textContent = '';
    const store = el('[data-action=store]') as HTMLButtonElement;
    store.disabled = true;
    save.disabled = true;
    svg = '';
    csv = [];
    try {
      if (!enabled.size) throw new Error('Select at least one run.');
      if (tab === 'diagnostics') results.innerHTML = report();
      else {
        const names = [...selected];
        if (!names.length) throw new Error('Select at least one quantity.');
        const qs = tab === 'pairs' ? [] : tools.parseQuantiles(val('qs'));
        if (!qs?.length && tab !== 'pairs') throw new Error('Enter quantiles between 0 and 1.');
        const filter = val('filter') === 'All draws' ? null : {key:val('filter'),...rule('cond','limit','upper')};
        const id = JSON.stringify([[...enabled],names,filter]);
        if (id !== cacheKey) {
          status.textContent = 'Reading saved rows…';
          const rows = await Promise.all([...enabled].sort((a,b)=>a-b).map(i=>analyze(runs[i],i,names,filter,contrasts,tools)));
          if (seq!==request) return;
          cacheKey = id;
          cache = rows;
          status.textContent = '';
        }
        const mass = cache.map(s=>'M'+(s.index+1)+' · '+pct(s.mass)).join('    ');
        el('.ra-mass').textContent = filter ? 'Retained mass   '+mass : '';
        if (tab === 'summary') results.innerHTML = summary(cache,names,qs!);
        if (tab === 'pairs') {
          results.innerHTML = relationships(cache,names);
          if (val('statistic') === 'Correlation') for (const td of results.querySelectorAll<HTMLElement>('td:not(:first-child)')) {
            const value = Number(td.textContent);
            if (Number.isFinite(value)) td.style.backgroundColor = 'color-mix(in srgb, '+(value>0?'#3486ad':'#bc4468')+' '+Math.round(Math.abs(value)*42)+'%, transparent)';
          }
        }
        if (tab === 'figure') {
          figureOptions();
          svg = drawFigure(f,names,cache,qs!,tools);
          store.disabled = false;
          results.innerHTML = `<div class="ra-paper">${svg}</div><p>${f.width} × ${f.height} mm · ${f.font} pt${f.plot==='intervals' || f.bands?' · Quantiles '+esc(qs!.join(', ')):''}</p>`;
          if (cache.some(s => s.stats.size < names.length)) status.textContent = 'Some runs lack matching values. Only available series appear.';
        }
        if (filter && tab!=='figure') csv.unshift(['Condition',filter.key,filter.op,filter.cut,filter.op==='between'?filter.high:''],['Retained mass',mass]);
      }
      save.disabled = false;
    } catch (e:any) {
      if (seq !== request) return;
      results.replaceChildren();
      status.textContent = e.message || String(e);
    }
  }

  async function exportFile() {
    save.disabled = true;
    const format = tab === 'figure' ? val('format').toLowerCase() : 'csv';
    const sheet = document.createElement('div');
    try {
      let data:Uint8Array | undefined;
      if (format==='pdf') {
        // The preview stays mounted. PDF clip paths must point at the
        // visible print copy, never at the hidden preview's definitions.
        const printSvg = svg.replaceAll('id="plot-', 'id="print-plot-')
          .replaceAll('clip-path="url(#plot-', 'clip-path="url(#print-plot-');
        sheet.id = 'run-print';
        sheet.innerHTML = `<style>@media print {
          @page {size:${f.width}mm ${f.height}mm; margin:0}
          html,body {display:block!important; overflow:visible!important; background:white!important; margin:0!important; padding:0!important}
          body > :not(#run-print), .run-analysis::backdrop {display:none!important}
          #run-print {display:block!important; print-color-adjust:exact}
          #run-print svg {display:block}
        }</style>${printSvg}`;
        sheet.hidden = true;
        document.body.append(sheet);
      } else if (format==='png') data = await raster(svg,f,Number(val('dpi')));
      else if (format==='svg') data = new TextEncoder().encode(svg);
      else {
        const value = (x:unknown) => typeof x === 'number' ? (Number.isFinite(x)? String(x) : '') :
          '"'+String(x??'').replaceAll('"','""')+'"';
        data = new TextEncoder().encode(csv.map(row=>row.map(value).join(',')).join('\r\n')+'\r\n');
      }
      const filename = await window.FlatPPLDesktop.exportRun(format,data,Number(val('dpi')));
      if (filename) status.textContent = 'Saved '+filename+'.';
    } catch (e:any) { status.textContent = e.message; }
    finally { sheet.remove(); save.disabled = false; }
  }

  view.onclick = e => {
    const action = (e.target as HTMLElement).closest('button')?.dataset.action;
    if (!action) return;
    if (action === 'close') return view.close();
    if (action === 'export') return void exportFile();
    try {
      if (action === 'store') return storeLayout();
      if (action === 'recall') loadLayout();
    } catch (e:any) { status.textContent = e.message; return; }
    if (action in tabs) tab = action as keyof typeof tabs;
    if (action === 'reset') field('filter').value = 'All draws';
    if (['all','shared','clear'].includes(action)) {
      selected.clear();
      if (action !== 'clear') for (const k of fields) {
        if (action === 'all' || selectedRuns().every(r=>r.keys.includes(k) || r.generated.includes(k))) selected.add(k);
      }
    }
    if (action === 'contrast') {
      const c = {left:val('left'), op:val('op') as Contrast['op'], right:val('right')};
      const key = c.left+' '+c.op+' '+c.right;
      contrasts.set(key,c);
      selected.add(key);
      field('filter').innerHTML = options(['All draws',...fields,...contrasts.keys()],val('filter'));
      field('search').value = '';
    }
    showFields();
    updatePanels();
    void render();
  };
  field('search').oninput = showFields;
  view.onchange = event => {
    const target = event.target as HTMLInputElement;
    const {key,run} = target.dataset;
    if (key) {
      if (target.checked) selected.add(key); else selected.delete(key);
      updatePanels();
    }
    if (run != null) {
      if (target.checked) enabled.add(+run); else enabled.delete(+run);
    }
    if (target.name === 'panel') loadPanel();
    if (target.name === 'preset' && target.value !== 'custom') {
      field('width').value = target.value;
      field('columns').value = target.value === '89' ? '1' : '2';
    }
    if (target.name === 'width') field('preset').value = 'custom';
    void render();
  };
  view.onkeydown = e => {
    if (e.key === 'Enter' && e.target instanceof HTMLInputElement) e.target.blur();
  };
  view.onclose = () => {
    ++request;
    for (const run of runs) run.close();
    view.remove();
  };
  showFields();
  updatePanels();
  field('preset').value = String(f.width);
  view.showModal();
  void render();
}
