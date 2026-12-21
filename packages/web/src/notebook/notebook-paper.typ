// FlatPPL notebook • compile with Typst
#let ink = rgb("162b2a")
#let green = rgb("12614f")
#let slate = rgb("445e5b")
#let mist = rgb("cbdad4")
#let serif = ("Libertinus Serif", "Charter")
#let sans = ("Noto Sans", "Helvetica Neue", "Arial", "Libertinus Serif")
#let rail = 42mm
#let gap = 5mm

#set document(title: model-title, date: none)
#set text(font: serif, size: 11pt, fill: ink, lang: "en")
#set par(leading: 5pt, spacing: 9pt)
#show math.equation: set text(font: ("New Computer Modern Math", "STIX Two Math"))
#let small(body) = text(font: sans, size: 9.5pt, fill: slate, body)
#let kicker(body) = text(font: sans, weight: 600, tracking: 1.15pt, fill: green, size: 8pt, upper(body))
#let rule(color: mist, weight: 0.5pt) = line(length: 100%, stroke: weight + color)
#let fit(body) = layout(area => {
  let s = measure(body, width: 10000pt)
  let r = calc.min(1, area.width / calc.max(1pt, s.width), 217mm / calc.max(1pt, s.height))
  if r < 1 { scale(x: r * 100%, y: r * 100%, reflow: true, box(width: s.width + 0.1pt, body)) } else { body }
})
#set page(paper: "a4", margin: (x: 19mm, top: 28mm, bottom: 23mm),
  header: [
    #set text(font: sans, size: 10pt, fill: green)
    #grid(columns: (auto, 1fr), align: horizon,
      [#box(baseline: 3.6pt, image(bytes(mark), width: 15pt))#h(5pt)#text(weight: 700, size: 11pt)[FlatPPL]],
      align(right, kicker[Notebook]))
    #v(5pt)
    #rule(color: green, weight: 0.85pt)
  ],
  footer: [
    #rule()
    #v(3pt)
    #grid(columns: (1fr, auto), align: horizon,
      fit(small(model-file)), context {
        set text(font: sans, size: 9pt, fill: slate)
        text(weight: 700, fill: green, str(counter(page).get().first()))
        h(3pt)
        [/]
        h(3pt)
        str(counter(page).final().first())
      })
  ],
)
#let title(body) = block(above: 9pt, below: 14pt, sticky: true)[
  #set par(leading: 6pt)
  #heading(level: 1, outlined: true, text(font: serif, weight: 700, size: 25pt, tracking: -0.3pt, body))
]
#let section(n, body) = block(width: 100%, above: 23pt, below: 15pt, sticky: true)[
  #grid(columns: (auto, auto, 1fr), gutter: 9pt, align: horizon,
    kicker(n), heading(level: 2, text(font: serif, weight: 700, size: 16pt, body)),
    rule())
]
#let prose(body) = block(above: 9pt, below: 10pt, sticky: type(body) != str or body.len() < 130, body)
#let formula(label, lhs, rhs: none, keep: false) = block(
  width: 100%, above: if label == "" { 7pt } else { 13pt },
  below: if keep { 5pt } else if label == "" { 7pt } else { 13pt },
  sticky: keep, breakable: false, layout(area => {
    let eq = text(size: 13pt, if rhs == none { $display(#lhs)$ } else { $display(#lhs #rhs)$ })
    let w = measure(eq, width: 10000pt).width
    if w <= area.width - rail - gap - 1pt {
      grid(columns: (rail, 1fr), gutter: gap, align: left + horizon, small(label), eq)
    } else {
      if label != "" { small(label); v(5pt) }
      if w > area.width - 1pt and rhs != none {
        fit(text(size: 13pt, $display(#lhs)$))
        v(4pt)
        pad(left: 7mm, fit(text(size: 13pt, $display(#rhs)$)))
      } else {
        fit(eq)
      }
    }
  })
)
#let value(label, body) = block(width: 100%, breakable: false, above: 15pt, below: 15pt)[
  #set text(size: 12pt, fill: green)
  #grid(columns: (rail, 1fr), gutter: gap, align: left + horizon,
    small(label), fit($display(#body)$))
]
#let note(body) = block(above: 5pt, below: 5pt, text(size: 9pt, font: sans, fill: green, body))
#let warning(body) = block(text(font: sans, fill: rgb("984125"), size: 9.5pt, weight: 600, body))
#let figure(n, name, args, data, plane: false) = block(width: 100%, above: 20pt, below: 22pt, breakable: false, if plane [
  #grid(columns: (auto, auto, 1fr), gutter: 10pt, align: horizon,
    kicker("Figure " + n), text(weight: 700, size: 14pt, name),
    align(right, small(args.replace("\n", "     ·     "))))
  #v(10pt)
  #image(bytes(data), format: "svg", width: 100%)
] else [
  #grid(columns: (rail, 1fr), gutter: gap, align: left + horizon, [
    #kicker("Figure " + n)
    #v(1pt)
    #text(size: 14pt, weight: 700, name)
    #v(3pt)
    #set par(leading: 5pt)
    #small(args)
  ], image(bytes(data), format: "svg", width: 100%))
])
#let sample(name, info) = block(width: 100%, above: 13pt, below: 8pt, sticky: true)[
  #set text(font: sans, size: 9pt, fill: slate)
  #grid(columns: (auto, 1fr), align: (left + horizon, right + horizon), gutter: 9pt,
    text(fill: green, weight: 700, size: 10pt, name), info)
]
#let results(widths, head, ..cells) = block(width: 100%, breakable: cells.pos().len() > 5 * widths.len(), {
  set text(font: sans, size: if widths.len() > 7 { 9.5pt } else { 10pt }, number-width: "tabular")
  set par(leading: 2.5pt)
  table(
    columns: widths,
    align: (x, y) => if x == 0 { left + horizon } else if head.at(x) == "Distribution" { center + horizon } else { right + horizon },
    inset: (x: 3pt, y: if cells.pos().len() > 5 * widths.len() { 2.8pt } else { 6pt }), stroke: (x: none, y: 0.4pt + mist),
    table.header(
      table.hline(stroke: 0.8pt + green),
      ..head.map(x => text(font: sans, fill: green, size: 8.5pt, weight: 600, if x == "R̂" { $hat(R)$ } else { x })),
      table.hline(stroke: 0.5pt + green),
    ),
    ..cells,
    table.hline(stroke: 0.65pt + green),
  )
})
