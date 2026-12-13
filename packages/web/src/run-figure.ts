import type { AnalysisTools, Series, Slice } from './run-statistics.js';

export const plots = {kde:'KDE', histogram:'Histogram', ecdf:'ECDF', intervals:'Intervals'};
export const palettes = {
  Ink:['#006baa','#bb410f','#008363','#8e529c','#8c6100','#2c405b'],
  Rose:['#ae3357','#255d85','#357752','#7743a0','#b05c22','#26434c'],
  Mono:['#111111','#555555','#292929','#656565','#333333','#454545'],
};
const patterns = ['', '5 2', '1.2 2', '6 2 1 2', '3 2', '8 2 2 2 2 2'];
export const seriesColor = (f: Figure, i: number) => palettes[f.palette][i % 6];
export interface Panel {
  label:string;
  min?:number;
  max?:number;
  reference?:number;
  yMax?:number;
  log:boolean;
}
export interface Figure {
  plot:keyof typeof plots;
  title:string;
  yLabel:string;
  labels:string[];
  panels:Map<string,Panel>;
  columns:number;
  width:number;
  height:number;
  font:number;
  serif:boolean;
  palette:keyof typeof palettes;
  grid:boolean;
  bands:boolean;
  legend:boolean;
  bins:number;
  bandwidth?:number;
}
export const esc = (x:unknown) => String(x).replaceAll('&', '&amp;').replaceAll('<', '&lt;')
  .replaceAll('>', '&gt;').replaceAll('"','&quot;').replaceAll("'",'&apos;');
const num = (x:number) => {
  if (!Number.isFinite(x)) throw new Error('The axis range is too large to plot.');
  return String(+x.toFixed(3));
};
const tick = (x:number) => x === 0 ? '0' : String(+x.toPrecision(5)).replace(/-/g,'−').replace('e+','e');
function ticks(lo:number, hi:number, count:number, log = false) {
  if (log && hi / lo >= 10) {
    const first = Math.ceil(Math.log10(lo)), last = Math.floor(Math.log10(hi));
    const step = Math.max(1, Math.ceil((last - first + 1) / count));
    const values = [];
    for (let k = first; k <= last; k += step) values.push(10 ** k);
    return values;
  }
  const span = (hi - lo) / count;
  const power = 10 ** Math.floor(Math.log10(span));
  const step = ([1, 2, 2.5, 5, 10].find(v => v * power >= span) || 10) * power;
  const values = [];
  for (let i = 0, k = Math.ceil(lo / step - 1e-10); i < count + 2; i++) {
    const v = (k + i) * step;
    if (v > hi + step * 1e-10) break;
    values.push(v);
  }
  return values;
}

// Use a common axis for all fits in a panel. CDF and histogram heights
// refer to the full empirical measure even when the axis crops its tails.
function curve(s: Series, f: Figure, lo:number, hi:number, tools: AnalysisTools): number[][] {
  const lower = s.q(0), upper = s.q(1);
  if (f.plot === 'intervals') return [];
  if (f.plot === 'kde') {
    const points = tools.kde(s, lower, upper, f.bandwidth);
    if (!points) throw new Error('A constant has no smooth density. Choose ECDF, Histogram or Intervals.');
    return points;
  }
  if (f.plot === 'ecdf') {
    let last = s.below(lo);
    const points = [[lo, last]];
    for (let i = 0; i < s.x.length; i++) {
      const x = s.x[i];
      if (x < lo || x > hi || s.x[i+1] === x) continue;
      const weight = s.below(x, true);
      // Merge tiny adjacent jumps only below print resolution.
      if (s.x.length > 4096 && weight-last < 1/4096 && s.x[i+1] <= hi && s.x[i+1]-x < (hi-lo)/4096) continue;
      points.push([x, last], [x, weight]);
      last = weight;
    }
    return [...points, [hi, s.below(hi, true)]];
  }
  const dx = (hi - lo) / f.bins;
  const points = [[lo, 0]];
  let left = s.below(lo);
  for (let i = 1; i <= f.bins; i++) {
    const x = i === f.bins ? hi : lo + i * dx;
    const right = s.below(x, i === f.bins);
    const y = (right - left) / dx;
    points.push([lo + (i - 1) * dx, y], [x, y]);
    left = right;
  }
  return [...points, [hi, 0]];
}

export function drawFigure(f:Figure, keys:string[], slices:Slice[], qs:number[], tools:AnalysisTools) {
  const pt = 72 / 25.4, width = f.width * pt, height = f.height * pt, em = f.font;
  const family = f.serif ? 'Georgia, Times New Roman, serif' : 'Helvetica, Arial, sans-serif';
  const measure = document.createElement('canvas').getContext('2d')!;
  measure.font = em + 'px ' + family;
  const size = (label:string) => measure.measureText(label).width;
  const out:string[] = [];
  const text = (x:number, y:number, label:string, anchor='middle', more='') =>
    out.push(`<text x="${num(x)}" y="${num(y)}" text-anchor="${anchor}" ${more}>${esc(label)}</text>`);
  const line = (x:number,y:number,u:number,v:number,style='stroke="#222" stroke-width="0.6"') =>
    out.push(`<path d="M${num(x)} ${num(y)}L${num(u)} ${num(v)}" ${style}/>`);
  const style = (i:number) => `stroke="${seriesColor(f,i)}" stroke-width="1.15" ${patterns[i%6] ? 'stroke-dasharray="'+patterns[i%6]+'"' : ''}`;
  if (!keys.length) throw new Error('Select at least one quantity.');
  const used = slices.filter(s => s.stats.size);
  if (!used.length) throw new Error('No matching draws.');
  if (f.plot === 'intervals' && qs.length < 2) throw new Error('Intervals require two or more quantiles.');
  let top = em;
  if (f.title) {
    if (size(f.title)*1.2 > width - 2*em) throw new Error('Shorten the title or increase the width.');
    text(width/2, top+em*.8, f.title, 'middle', 'font-size="'+num(em*1.15)+'" font-weight="600"');
    top += 2*em;
  }
  const legend = f.legend && f.plot !== 'intervals';
  if (legend) {
    let x = em;
    for (const {index} of used) {
      const label = f.labels[index];
      const length = 3.25*em + size(label);
      if (length > width - 2*em) throw new Error('Shorten the legend labels or increase the width.');
      if (x + length > width - em) { x = em; top += 1.6*em; }
      line(x,top+.4*em,x+2*em,top+.4*em,style(index));
      text(x+2.55*em,top+.72*em,label,'start');
      x += length+em;
    }
    top += 1.9*em;
  }
  const ncol = Math.min(f.columns, keys.length), nrow = Math.ceil(keys.length / ncol);
  const w = width/ncol, h = (height-top)/nrow;
  const intervals = f.plot === 'intervals';
  const margin = intervals ? Math.max(...used.map(s => size(f.labels[s.index]))) + 1.75*em : 6.2*em;
  const pw = w-margin-1.9*em, ph = h-4.1*em;
  if (pw < em*8 || ph < em*(intervals ? Math.max(4,used.length*1.55) : 5)) {
    throw new Error('The panels need more space. Increase the figure size or select fewer quantities.');
  }
  keys.forEach((key, panel) => {
    const config = f.panels.get(key)!;
    const series = used.flatMap(s => s.stats.has(key) ? [{index:s.index, s:s.stats.get(key)!}] : []);
    if (!series.length) throw new Error('No matching draws for ' + key + '.');
    const start = panel%ncol*w+margin, bottom = top+Math.floor(panel/ncol)*h+ph+em*.6;
    const end = start+pw;
    const min = Math.min(...series.map(({s}) => s.q(intervals ? qs[0] : 0)));
    const max = Math.max(...series.map(({s}) => s.q(intervals ? qs[qs.length-1] : 1)));
    const pad = (max-min || Math.abs(min) || 1)*.04;
    const lo = config.min ?? (config.log ? min/1.05 : min-pad);
    const hi = config.max ?? (config.log ? max*1.05 : max+pad);
    if (!(hi > lo) || (config.log && lo <= 0)) throw new Error('Check the axis bounds for ' + key + '. Log scales require positive bounds.');
    const scale = config.log ? Math.log : (v:number) => v;
    const x = (v:number) => start + pw*(scale(v)-scale(lo))/(scale(hi)-scale(lo));
    const curves = series.map(({s}) => curve(s,f,lo,hi,tools));
    const peak = curves.reduce((a, points) => points.reduce((b,[,v]) => Math.max(b,v),a),0);
    const ymax = config.yMax ?? (f.plot === 'ecdf' ? 1 : peak*1.06 || 1);
    if (!(ymax > 0)) throw new Error('Choose a positive y maximum.');
    const y = (v:number) => bottom - ph*v/ymax;
    if (size(config.label) > pw + 2.8*em) throw new Error('Shorten the label for ' + key + '.');
    text((start+end)/2,bottom+2.55*em,config.label);
    if (keys.length > 1) text(start-.55*em,bottom-ph,'('+(panel < 26 ? String.fromCharCode(97+panel) : panel+1)+')','end','font-weight="600"');
    const gridStyle = 'stroke="#d9dde2" stroke-width="0.45"';
    let previous = -Infinity;
    for (const v of ticks(lo,hi,Math.max(3,Math.floor(pw/em/4.5)),config.log)) {
      if (config.log && v <= 0) continue;
      const label = tick(v), half = size(label)/2;
      if (x(v)-half < previous || x(v)+half > end+1.85*em) continue;
      if (f.grid) line(x(v),bottom,x(v),bottom-ph,gridStyle);
      line(x(v),bottom,x(v),bottom+.35*em);
      text(x(v),bottom+1.35*em,label);
      previous = x(v)+half+.7*em;
    }
    if (!intervals) {
      for (const v of ticks(0,ymax,Math.min(6, Math.floor(ph/em/1.8)))) {
        if (v !== 0 && y(v) < bottom-ph+.85*em && keys.length > 1) continue;
        if (f.grid) line(start,y(v),end,y(v),gridStyle);
        line(start-.35*em,y(v),start,y(v));
        const label = tick(v);
        text(start-.6*em,y(v)+.3*em,label,'end',size(label)>3.4*em ? 'textLength="'+num(3.4*em)+'" lengthAdjust="spacingAndGlyphs"' : '');
      }
      const yLabel = f.yLabel || (f.plot === 'ecdf' ? 'Probability' : 'Density');
      if (size(yLabel) > ph+em) throw new Error('Shorten the y label or increase the height.');
      text(0,0,yLabel,'middle',`transform="translate(${num(start-4.9*em)},${num(bottom-ph/2)}) rotate(-90)"`);
      line(start,bottom,start,bottom-ph);
    }
    line(start,bottom,end,bottom);
    const id = 'plot-' + panel;
    out.push(`<clipPath id="${id}"><rect x="${num(start)}" y="${num(bottom-ph)}" width="${num(pw)}" height="${num(ph)}"/></clipPath>`);
    if (intervals) series.forEach(({index},j) => {
      text(start-.65*em,bottom-ph+(j+.5)*ph/series.length+.32*em,f.labels[index],'end');
    });
    out.push(`<g clip-path="url(#${id})">`);
    if (config.reference != null && config.reference >= lo && config.reference <= hi) {
      line(x(config.reference), bottom, x(config.reference), bottom-ph, 'stroke="#575757" stroke-width="0.8" stroke-dasharray="3 2"');
    }
    series.forEach(({index,s},j) => {
      const color = seriesColor(f,index);
      if (intervals) {
        const cy = bottom-ph+(j+.5)*ph/series.length;
        const values = qs.map(p => s.q(p));
        const l = values[0], u = values[values.length-1];
        if (u < lo || l > hi) return;
        line(x(Math.max(lo,l)),cy,x(Math.min(hi,u)),cy,'stroke="'+color+'" stroke-width="1.25"');
        for (const [k,v] of values.entries()) {
          if (v < lo || v > hi) continue;
          if (qs[k] === .5) out.push(`<circle cx="${num(x(v))}" cy="${num(cy)}" r="${num(em*.3)}" fill="${color}"/>`);
          else line(x(v),cy-em*.32,x(v),cy+em*.32,'stroke="'+color+'" stroke-width="1.1"');
        }
        return;
      }
      if (f.bands && qs.length > 1) {
        const l = Math.max(lo,s.q(qs[0])), u = Math.min(hi,s.q(qs[qs.length-1]));
        if (l < u) out.push(`<rect x="${num(x(l))}" y="${num(bottom-ph)}" width="${num(x(u)-x(l))}" height="${num(ph)}" fill="${color}" opacity="0.09"/>`);
      }
      const path = curves[j].filter(([a]) => !config.log || a > 0)
        .map(([a,b],k) => (k?'L':'M')+num(x(a))+' '+num(y(b))).join('');
      out.push(`<path d="${path}" fill="none" stroke-linejoin="round" ${style(index)}/>`);
    });
    out.push('</g>');
  });
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${f.width}mm" height="${f.height}mm" viewBox="0 0 ${num(width)} ${num(height)}" font-family="${family}" font-size="${em}" fill="#1e2125"><title>${esc(f.title || keys.join(', '))}</title><rect width="100%" height="100%" fill="white"/>${out.join('')}</svg>`;
}

export async function raster(svg:string, f:Figure, dpi:number) {
  const canvas = document.createElement('canvas');
  canvas.width = Math.round(f.width / 25.4 * dpi);
  canvas.height = Math.round(f.height / 25.4 * dpi);
  if (canvas.width * canvas.height > 64e6) throw new Error('Choose a smaller figure or a lower resolution.');
  const url = URL.createObjectURL(new Blob([svg], {type:'image/svg+xml'}));
  try {
    const img = new Image();
    img.src = url;
    await img.decode();
    canvas.getContext('2d')!.drawImage(img, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve));
    if (!blob) throw new Error('The image is too large.');
    return new Uint8Array(await blob.arrayBuffer());
  } finally { URL.revokeObjectURL(url); }
}
