# Share-link format

A share link carries a whole bundle in its URL fragment. Links end up in talks
and on posters, so the playground must open every released version forever.
Never change a released version or reuse its number.

## Links and QR codes

A link is `#share=` followed by a link token. A QR code holds `#` followed by a
QR token. Both tokens encode the same payload, which holds the bundle and the
member and binding to open.

- A **link token** is the payload in base64url (RFC 4648, section 5), without
  padding.
- A **QR token** is `~` followed by the payload, read as one unsigned
  big-endian integer, in decimal. QR codes store digits in numeric mode, which
  costs 8.03 bits per payload byte, against 8.8 for Base32 in alphanumeric
  mode. QR codes also upper-case scheme and host, which then fit alphanumeric
  mode.

The `share=` parameter accepts either token. The `~` decides the form, since
digits also belong to the base64url alphabet. Decoders accept only the
canonical spelling: base64url without padding and with zero unused bits,
decimal without leading zeros.

After opening, the playground shows its own route,
`#/files/<member>?target=<binding>&share=<link token>`. While the route names a
member, it takes precedence over the view in the payload.

FlatPPL sets no URL length limit. A browser or messaging app may reject or
truncate a long link. Paste the complete link into **Find models** in the
playground or **Open Share Link** in VS Code. The playground reads the
fragment directly. If the browser refuses the address, the preview opens at
a local path. Save the preview before reloading to keep it.

Both hosts size the QR grid in whole pixels, including its four-module quiet
zone, when the available width permits.

## Payload

The first payload byte selects the version. A single Zstandard frame
(RFC 8878) follows, compressed with that version's dictionary and stripped of
its four-byte magic number. The frame declares its content size and carries
neither a frame checksum nor a dictionary ID. It uses a single segment or
an explicit window of at most 8 MiB with a four-byte content size.

- Version 1 ends at the end of a single-segment frame of at most 8 MiB.
- Version 2 appends the CRC-32 of the entire uncompressed container as four
  little-endian bytes. It uses the same CRC as ZIP. A mismatch rejects the link.
- Version 3 packs digit pairs before compression. It uses the version 2
  dictionary and checks the original container after unpacking.
- Version 4 packs digit pairs for containers above 8 MiB. It appends the
  original container size as four little-endian bytes after the version 3
  checksum. The frame size alone describes only the packed bytes.

Both hosts try the eligible dictionaries at level 19. If level 19 exhausts
the 128 MiB WebAssembly heap, the newer formats retry at level 9.
If packing shrinks the input, they also try version 3 or 4. They choose the
shortest complete payload including the trailer. The earliest version wins ties.
The encoder decodes the chosen link and compares every byte.

| Limit | Value |
|---|---|
| QR token | 5,596 digits (QR version 40, medium error correction) |
| Automatic preview | 8 MiB |
| Decoded container with approval | 48 MiB |

Both hosts read the declared size before allocating the output. Above 8 MiB
they ask the recipient to open that size for this link. They reject sizes
above 48 MiB and require the actual output to match the declared size.
Approval opens the source preview. It never runs the model.

## Container

The content holds the view and the bundle members:

```text
container = length model length target length main { member }
member    = kind length name length data
kind      = 0 (file) | 1 (directory) | 2 (symbolic link)
length    = unsigned LEB128, at most four bytes, no redundant zero byte
```

Lengths count bytes. Text is UTF-8, decoded strictly and without removing a
leading byte-order mark. `model` is the member to open and empty for
`main.flatppl`. It never is `main.flatppl` and never ends in `/`. `target` is
the binding to show, or empty. `main` holds the bytes of `main.flatppl`, which
is always a file: a bundle whose `main.flatppl` is a link has no share link.
Names are paths relative to the bundle root, without a trailing slash. They
ascend strictly in JavaScript string order, by UTF-16 code units, and never
repeat `main.flatppl`. A directory has no data. A link's data is its target
and never empty. Decoders parse the whole container or reject it.

The wire decoder accepts at most 1,000 members, `main.flatppl` included. View fields,
names and link targets hold at most 1,024 bytes, a directory name counted with
a trailing slash. The playground then rebuilds a STORE ZIP and opens it like
any bundle. The [archive rules](bundles.md) allow 256 entries across nested
archives and four levels. The expanded byte budget is the larger of 8 MiB
and the approved container size. It covers the imported ZIPs too. A single
file can use the whole budget. The rebuilt ZIP gets 1 MiB extra for headers.
Before the playground
hands out a link, it opens the link this way itself, selects its view and resolves
the view's dependencies. A bundle that fails gets no link. Incoming links show
source until the visitor chooses **Run preview**. ZIP members stay opaque
until an explicit module import runs. A route into a ZIP starts at the outer
entry point. In VS Code, **Visualize** enables ZIP imports.
A container holding only the regular `main.flatppl` opens as one file. This
changes its presentation, not the archive rules or version-1 wire format.

## Hosts

The playground and the VS Code extension make and open links with the same
codec, `packages/share`, and the same limits. The extension runs the same check
before it hands out a link. It opens only links that carry the bundle, and
refuses example and gallery links.

## Versions

| Version | Stored dictionary | Bytes on disk | SHA-256 on disk |
|---|---|---|---|
| 1 | `../share/src/dictionaries/v1.zdict` | 65,533 | `25808cf2f2261b2012104ef3677bc7d70b38fdee3205c1b5f7ff9a89fb8d216e` |
| 2 | `../share/src/dictionaries/v2-compressed.zdict` | 190,052 | `561e2ac862fe13923ee039901ace8b252e2bb7e9c028e76eae8a84d77da64278` |

Add a version only for a gain measured on models the dictionary was not
trained on. Version 1 used leave-one-out over the gallery: each example
compressed with a dictionary trained without it.

### Versions 2, 3 and 4

The dictionary holds public source text. A small edit can reuse long stretches
of an example or imported library. The decoder needs no copy of the gallery
and fetches no dependencies. The dictionary contains no separate data files.

Concatenate the following files byte for byte, without separators. Sort paths
within each repository in ascending order.

1. From flatppl-examples `fe5f33f43cff22c629703fba8b661f92109ad4ce`, use the
   225 published `.flatppl` files up to 65,536 bytes under the roots in
   `collections.json`, respecting its exclusions.
2. Append `main.flatppl` and the `.flatppl` files under `src/` from each
   imported library in this order.

| Library | Commit |
|---|---|
| flatppl-astro-gamma | `4ef7f6a001d6bf2701741653fa34a6a56019fe18` |
| flatppl-stats-gaussianprocesses | `8b52f94598094cad995645bf1111bd573d41d250` |
| flatppl-numerics-ode | `8f9536fcc6724e14912575dc77e2bd95b95d6f3a` |

The resulting raw dictionary has 834,908 bytes and SHA-256
`4fa806140a9784f51f78c948b086eda76f01aa309fe0b1b4a618b2b14b1df009`.
Store it as a complete Zstandard frame using the version 1 dictionary and
level 19. Expand it once on first use.

Five grouped folds held back related models and models with identical inputs.
With the libraries also withheld, automatic selection saved 11.8% of total
payload bytes across the 203 bundles that already fit. QR coverage rose from
142 to 148. With the full dictionary, adding a comment to each of the 229
models gave 168 QR codes. All 229 produced links of unrestricted length at
`https://live.flatppl.org/`. These counts include all imports and data.

#### Digit packing in versions 3 and 4

The encoder separates runs of ASCII digits from the surrounding text. It
copies other bytes unchanged, escaping a literal `FF` as `FF 00` (hex).
It takes up to 510 digits at a time. Runs shorter than six stay literal.
For odd lengths the first digit stays literal too.

The encoder writes `FF` and the number of remaining pairs as one byte each.
It stores each pair as a byte from 0 to 99 at the back, working backwards
across the entire container. For example, `007199` becomes `FF 03 63 47 00`.
The decoder reads from the front and takes each marked run from the back.
It restores two digits per pair, including leading zeros. The cursors must
meet without crossing. Version 3 caps both sizes at 8 MiB. In version 4
the restored size must exceed the packed size and be at most twice as large.

### Version 1

The training corpus holds the committed `.flatppl` files of
flatppl-examples, flatppl-js, flatppl-rust and flatppl-testsuite, and the
`flatppl` code blocks of the specification in flatppl-design `docs/`, without
duplicates: 579 samples with 268,803 bytes. It leaves out the HS3 conversions
in flatppl-testsuite `corpora/hs3`, which made both the gallery and the HS3
files themselves compress worse.

1. `zstd --train -19 --maxdict=65536` (zstd 1.5.7) trained a dictionary on the
   corpus.
2. Vocabulary that the trained content lacks went in front of it, and the
   trained content lost as many bytes at its start, where the trainer puts its
   least useful segments. The vocabulary consists of the 124 keywords and
   builtin names of flatppl-grammars (`keyword-lists.json` and
   `cspell/flatppl-words.txt`) that the corpus never uses, each as `name(`, or
   as `name` and a newline for constants, predefined sets and reserved names.
   It also holds the member-name parts `modules/`, `.csv` and `.wsv`: bundle
   export puts imports in `modules/`, and `load_data` reads CSV and WSV files.
3. `ZDICT_finalizeDictionary` of libzstd 1.5.7 rebuilt the entropy tables for
   level 19 from the same samples.
4. The dictionary ID was set to 0, so frames carry none. The version byte
   selects the dictionary.

| Repository | Commit |
|---|---|
| flatppl-examples | `90867a12693b4db0bb5c3b654c0ec07153d0edb6` |
| flatppl-js | `d5cc8741f91bc724f78acb5903eaeb8c9eae11c3` |
| flatppl-rust | `3e60a0585dea70c801d1501e2b75085ca082d96a` |
| flatppl-testsuite | `358cb36a6246812960d98c3c893187c0633180bd` |
| flatppl-design | `0e550d6145d85b23f93f5401e1533b19f4f6638b` |
| flatppl-grammars | `0163345a74cffa24b4d10229155d8f7e4afa7cb1` |

The design study measured, leave-one-out over the 15 gallery examples with at
least 1,500 bytes, 12,133 compressed bytes where Brotli over a ZIP without a
dictionary needed 16,674. Links became 21% shorter, and QR tokens needed 28%
fewer bits. The grammar vocabulary of step 2 changed the gallery by −0.1% and
saved about 3.5 bytes on the first use of a builtin that the corpus never uses.
C Brotli with the same dictionary was 1.7% smaller, but browser builds of
Brotli either lack custom dictionaries or compress 3–5% worse.
