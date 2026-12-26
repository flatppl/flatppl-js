/**
 * Share-link wire format, specified in ../../web/share-links.md: token text,
 * payload versions and the member container. Pure functions for the codec.
 */

/** Only the recipient can raise the automatic preview budget. */
export const AUTO_SHARE_BYTES = 8 * 1024 ** 2;
export const MAX_SHARE_CONTENT_BYTES = 48 * 1024 ** 2;
/** Numeric capacity of a version-40 QR code with medium error correction. */
export const MAX_SHARE_DIGITS = 5596;
const MAX_QR_BYTES = Math.ceil(MAX_SHARE_DIGITS * Math.log2(10) / 8);
/** Marks a QR token, whose digits would otherwise also read as base64url. */
const QR_MARKER = '~';
/**
 * Envelope for rebuilding a ZIP from the versioned wire container. The
 * browser's LINK_LIMITS impose tighter member, nesting and expansion limits
 * when mounting it, including the outgoing link check.
 */
export const SHARE_ARCHIVE_LIMITS = Object.freeze({
  maxArchiveBytes: MAX_SHARE_CONTENT_BYTES + 1024 ** 2,
  maxMemberBytes: MAX_SHARE_CONTENT_BYTES,
  maxTotalBytes: MAX_SHARE_CONTENT_BYTES,
  maxEntries: 1000,
  maxDepth: 8,
  maxPathBytes: 1024,
});

/**
 * The browser limits for opening a share, in the playground and in VS Code.
 * Outgoing links must open under them too.
 */
export function shareLimits(bytes: number) {
  const budget = Math.max(AUTO_SHARE_BYTES, bytes);
  return {
    maxArchiveBytes: budget + 1024 ** 2, maxMemberBytes: budget,
    maxTotalBytes: budget, maxEntries: 256, maxDepth: 4, maxPathBytes: 1024,
  };
}
export const LINK_LIMITS = Object.freeze(shareLimits(AUTO_SHARE_BYTES));

export const ZSTD_MAGIC = Uint8Array.of(0x28, 0xb5, 0x2f, 0xfd);
const KINDS = ['file', 'directory', 'symlink'] as const;

export interface ShareMember {
  name: string;
  kind: typeof KINDS[number];
  bytes: Uint8Array;
}

/** The member and binding a share opens. Empty means `main.flatppl` and no target. */
export interface ShareView {
  model: string;
  target: string;
}

const invalid = () => new Error('Invalid share link.');

/** The bundle is well-formed but exceeds what a share may hold. */
export class ShareLimitError extends Error {
  constructor(message = 'The shared bundle exceeds the share-link limits. Open the ZIP bundle instead.') { super(message); }
}

export class ShareApprovalRequired extends Error {
  readonly bytes: number;
  constructor(bytes: number) {
    const mib = Math.ceil(bytes / 1024 ** 2 * 10) / 10;
    super(`This shared model expands to ${mib} MiB. Open it?`);
    this.bytes = bytes;
  }
}

/** RFC 4648 base64url without padding. */
function base64url(bytes: Uint8Array): string {
  let binary = '';
  for (let i = 0; i < bytes.length; i += 8192) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 8192));
  }
  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

function hexBytes(hex: string): Uint8Array {
  if (hex.length % 2) hex = '0' + hex;
  const bytes = new Uint8Array(hex.length / 2);
  for (let i = 0; i < bytes.length; i++) bytes[i] = parseInt(hex.slice(2 * i, 2 * i + 2), 16);
  return bytes;
}

export function linkToken(payload: Uint8Array): string {
  return base64url(payload);
}

/**
 * The marker and the payload as one decimal integer, for a QR numeric segment.
 * The nonzero version byte keeps leading zero bytes. Null when too long.
 */
export function qrToken(payload: Uint8Array): string | null {
  // Avoid converting a link-sized integer to decimal when it cannot fit.
  if (payload.length > MAX_QR_BYTES) return null;
  const digits = BigInt('0x' + Array.from(payload, byte => byte.toString(16).padStart(2, '0')).join('')).toString();
  return digits.length <= MAX_SHARE_DIGITS ? QR_MARKER + digits : null;
}

/** Accept only the single canonical spelling of either token form. */
export function tokenPayload(token: string): Uint8Array {
  if (token.startsWith(QR_MARKER)) {
    const digits = token.slice(QR_MARKER.length);
    if (digits.length > MAX_SHARE_DIGITS || !/^[1-9][0-9]*$/.test(digits)) throw invalid();
    return hexBytes(BigInt(digits).toString(16));
  }
  if (!/^[A-Za-z0-9_-]+$/.test(token) || token.length % 4 === 1) throw invalid();
  const binary = atob(token.replace(/-/g, '+').replace(/_/g, '/'));
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  if (base64url(bytes) !== token) throw invalid();
  return bytes;
}

/** LEB128, at most four bytes, without redundant trailing groups. */
function writeLength(out: number[], value: number) {
  do {
    out.push(value > 0x7f ? (value & 0x7f) | 0x80 : value);
    value >>>= 7;
  } while (value);
}

/**
 * The view comes first, then `main.flatppl` without a name. Each further member
 * is a kind byte, a name and its bytes, both length-prefixed, in ascending name
 * order.
 */
export function encodeContainer(view: ShareView, members: ShareMember[]): Uint8Array {
  const main = members.filter(m => m.name === 'main.flatppl');
  if (main.length !== 1 || main[0].kind !== 'file') throw new Error('A bundle needs one main.flatppl file.');
  const rest = members.filter(m => m.name !== 'main.flatppl').sort((a, b) => a.name < b.name ? -1 : a.name > b.name ? 1 : 0);
  const parts: Uint8Array[] = [];
  const utf8 = new TextEncoder();
  for (const field of [utf8.encode(view.model), utf8.encode(view.target), main[0].bytes]) {
    const length: number[] = [];
    writeLength(length, field.length);
    parts.push(Uint8Array.from(length), field);
  }
  for (const [i, member] of rest.entries()) {
    if (i && member.name === rest[i - 1].name) throw new Error(`Duplicate bundle member: '${member.name}'`);
    const name = utf8.encode(member.name);
    const header = [KINDS.indexOf(member.kind)];
    writeLength(header, name.length);
    const length: number[] = [];
    writeLength(length, member.bytes.length);
    parts.push(Uint8Array.from(header), name, Uint8Array.from(length), member.bytes);
  }
  const size = parts.reduce((n, part) => n + part.length, 0);
  if (size > MAX_SHARE_CONTENT_BYTES) throw new ShareLimitError('The bundle exceeds 48 MiB of content.');
  const out = new Uint8Array(size);
  let offset = 0;
  for (const part of parts) { out.set(part, offset); offset += part.length; }
  return out;
}

/**
 * Parse the whole container or nothing. The rebuilt ZIP passes the archive
 * reader, which validates names and links as for any other bundle. Lengths
 * count UTF-8 bytes, and the ZIP gives a directory name a trailing slash.
 */
export function decodeContainer(bytes: Uint8Array,
  limits: { maxEntries: number; maxPathBytes: number } = SHARE_ARCHIVE_LIMITS): { view: ShareView; members: ShareMember[] } {
  let offset = 0;
  const utf8 = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true });
  function length(): number {
    let value = 0;
    for (let shift = 0; shift < 28; shift += 7) {
      if (offset >= bytes.length) throw invalid();
      const byte = bytes[offset++];
      value |= (byte & 0x7f) << shift;
      if (!(byte & 0x80)) {
        if (!byte && shift) throw invalid();
        return value;
      }
    }
    throw invalid();
  }
  function take(n: number): Uint8Array {
    if (n > bytes.length - offset) throw invalid();
    return bytes.slice(offset, offset += n);
  }
  function text(raw: Uint8Array): string {
    try { return utf8.decode(raw); } catch (_) { throw invalid(); }
  }
  function field(): string {
    const raw = take(length());
    if (raw.length > limits.maxPathBytes) throw new ShareLimitError();
    return text(raw);
  }
  const view = { model: field(), target: field() };
  if (view.model === 'main.flatppl' || view.model.endsWith('/')) throw invalid();
  const members: ShareMember[] = [{ name: 'main.flatppl', kind: 'file', bytes: take(length()) }];
  let previous = '';
  while (offset < bytes.length) {
    if (members.length >= limits.maxEntries) throw new ShareLimitError();
    const kind = KINDS[bytes[offset++]];
    const raw = take(length());
    const name = text(raw);
    if (!kind || !raw.length || name <= previous || name === 'main.flatppl' || name.endsWith('/')) throw invalid();
    if (raw.length + (kind === 'directory' ? 1 : 0) > limits.maxPathBytes) throw new ShareLimitError();
    const data = take(length());
    if (kind === 'directory' && data.length) throw invalid();
    if (kind === 'symlink') {
      if (!data.length) throw invalid();
      if (data.length > limits.maxPathBytes) throw new ShareLimitError();
      text(data);
    }
    members.push({ name, kind, bytes: data });
    previous = name;
  }
  return { view, members };
}

// In versions 6 and 7 the front holds the text and the back holds pairs of digits.
// The decoder reads from both ends until the cursors meet.
const ESCAPE = 255;

/** Separate long runs of decimal digits without parsing or reprinting numbers. */
export function packDigits(input: Uint8Array): Uint8Array | null {
  const out = new Uint8Array(input.length);
  let front = 0, back = out.length;
  for (let i = 0; i < input.length;) {
    let end = i;
    while (end < input.length && end - i < 510 && input[end] >= 48 && input[end] <= 57) end++;
    // At least three pairs pay for the two-byte marker. Keep an odd leading digit.
    if (end - i >= 6) {
      if ((end - i) % 2) out[front++] = input[i++];
      out[front++] = ESCAPE;
      out[front++] = (end - i) / 2;
      for (; i < end; i += 2) out[--back] = (input[i] - 48) * 10 + input[i + 1] - 48;
    } else {
      const byte = input[i++];
      out[front++] = byte;
      if (byte === ESCAPE) out[front++] = 0;
    }
    if (front >= back) return null;  // Escapes consumed the savings.
  }
  out.copyWithin(front, back);
  return out.subarray(0, front + out.length - back);
}

export function unpackDigits(input: Uint8Array, limit = AUTO_SHARE_BYTES): Uint8Array {
  const out = new Uint8Array(Math.min(2 * input.length, limit));
  let front = 0, back = input.length, size = 0;
  while (front < back) {
    const byte = input[front++];
    if (byte === ESCAPE && front === back) throw invalid();
    const pairs = byte === ESCAPE ? input[front++] : 0;
    if (pairs > back - front || (pairs && pairs < 3)) throw invalid();
    if (size + (pairs ? 2 * pairs : 1) > out.length) throw new ShareLimitError();
    if (!pairs) out[size++] = byte;
    for (let i = 0; i < pairs; i++) {
      const pair = input[--back];
      if (pair > 99) throw invalid();
      out[size++] = 48 + Math.floor(pair / 10);
      out[size++] = 48 + pair % 10;
    }
  }
  return out.subarray(0, size);
}

export const CHECKSUM_BYTES = 4;

const crcTable = Uint32Array.from({ length: 256 }, (_, value) => {
  for (let bit = 0; bit < 8; bit++) value = (value >>> 1) ^ (value & 1 ? 0xedb88320 : 0);
  return value;
});

/** Check the original container, including the view and all member names. */
export function crc32(content: Uint8Array): number {
  let crc = 0xffffffff;
  for (const byte of content) crc = (crc >>> 8) ^ crcTable[(crc ^ byte) & 255];
  return ~crc >>> 0;
}

/** Separate any trailer and restore the magic number of the single frame. */
export function payloadFrame(payload: Uint8Array) {
  const version = payload[0];
  if (version === 2 || version === 3 || version === 4) {
    throw new Error('This share uses a retired FlatPPL dictionary. Ask the sender for a new link.');
  }
  if (version !== 1 && version !== 5 && version !== 6 && version !== 7) {
    throw new Error('This share link needs a newer version of the FlatPPL playground.');
  }
  const trailer = version === 1 ? 0 : version === 7 ? 8 : CHECKSUM_BYTES;
  const end = payload.length - trailer;
  if (end < 2) throw invalid();
  const frame = new Uint8Array(ZSTD_MAGIC.length + end - 1);
  frame.set(ZSTD_MAGIC);
  frame.set(payload.subarray(1, end), ZSTD_MAGIC.length);
  const tail = new DataView(payload.buffer, payload.byteOffset + end, trailer);
  const checksum = version === 1 ? undefined : tail.getUint32(0, true);
  // The frame only knows the packed size. Version 7 also names the restored
  // size so a large model needs consent before either allocation.
  const restored = version === 7 ? tail.getUint32(4, true) : undefined;
  return { version, frame, checksum, restored };
}

export function framePayload(version: 1 | 5 | 6 | 7, frame: Uint8Array, checksum?: number, restored?: number): Uint8Array {
  if ((version === 1) !== (checksum === undefined)) throw invalid();
  if ((version === 7) !== (restored !== undefined)) throw invalid();
  if (!ZSTD_MAGIC.every((byte, i) => frame[i] === byte)) throw new Error('Not a Zstandard frame.');
  const end = frame.length - ZSTD_MAGIC.length + 1;
  const payload = new Uint8Array(end + (checksum === undefined ? 0 : CHECKSUM_BYTES) + (restored === undefined ? 0 : 4));
  payload[0] = version;
  payload.set(frame.subarray(ZSTD_MAGIC.length), 1);
  if (checksum !== undefined) new DataView(payload.buffer).setUint32(end, checksum, true);
  if (restored !== undefined) new DataView(payload.buffer).setUint32(end + CHECKSUM_BYTES, restored, true);
  return payload;
}

/**
 * A share to open. A route member replaces the payload's view, and a route
 * binding replaces its binding. Undefined fields keep the payload's view.
 */
export interface ShareAddress {
  token: string;
  model?: string;
  target?: string | null;
}

/**
 * Read a share link, a fragment or a bare token, as the playground router
 * reads `location.hash`. Null when the input carries no share, such as an
 * example or gallery link, which names a model on the website.
 */
export function shareAddress(input: string): ShareAddress | null {
  let raw = input.trim();
  if (/^[a-z][a-z0-9+.-]*:/i.test(raw)) {
    let url: URL;
    try { url = new URL(raw); } catch (_) { return null; }
    raw = url.hash;
  } else if (!raw.startsWith('#') && /^~?[A-Za-z0-9_-]+$/.test(raw)) {
    return { token: raw };
  }
  if (raw.startsWith('#')) raw = raw.slice(1);
  const found: Record<string, string> = {};
  if (raw.startsWith(QR_MARKER)) {
    const end = raw.indexOf('&');
    found.share = raw.slice(0, end < 0 ? undefined : end);
    raw = end < 0 ? '' : raw.slice(end + 1);
  }
  if (raw.startsWith('/files/')) {
    const end = raw.indexOf('?');
    try { found.model = decodeURIComponent(raw.slice(7, end < 0 ? undefined : end)); }
    catch (_) { throw new Error('Invalid file path in link.'); }
    raw = end < 0 ? '' : raw.slice(end + 1);
  }
  for (const part of raw.split('&')) {
    const eq = part.indexOf('=');
    const key = part.slice(0, eq);
    if (eq <= 0 || !['model', 'target', 'share', 'archive'].includes(key)) continue;
    if (key in found) throw new Error('Duplicate parameter in link: ' + key);
    try { found[key] = decodeURIComponent(part.slice(eq + 1).replace(/\+/g, ' ')); }
    catch (_) { throw new Error('Invalid encoding in link.'); }
  }
  if (!found.share || 'archive' in found) return null;
  // The playground names members of an opened bundle under its own folder.
  if (found.model) return { token: found.share, model: found.model.replace(/^(?:new|user)\/[^/]+\//, ''), target: found.target ?? null };
  return 'target' in found ? { token: found.share, target: found.target } : { token: found.share };
}
