/**
 * Share-link codec for the playground's worker and the VS Code extension
 * host: token text, Zstandard and the member container, for untrusted input.
 * The format is described in ../../web/share-links.md.
 */
import dictionary from './dictionaries/v1.zdict';
import { frameContentSize, loadZstd, type Zstd } from './zstd.ts';
import {
  AUTO_SHARE_BYTES, MAX_SHARE_CONTENT_BYTES, ShareApprovalRequired, ShareLimitError,
  CHECKSUM_BYTES, crc32, decodeContainer, encodeContainer, framePayload, linkToken,
  packDigits, payloadFrame, qrToken, tokenPayload, unpackDigits,
  type ShareMember, type ShareView,
} from './format.ts';
import type { ShareTokens } from './links.ts';

/** Keep the same heap budget for both compression levels and decoding. */
const MAX_HEAP_BYTES = 128 * 1024 * 1024;

export interface DecodedShare {
  /** The link token for the same payload, also when a QR token was decoded. */
  link: string;
  contentBytes: number;
  view: ShareView;
  members: ShareMember[];
}

/** `wasm` supplies the libzstd binary on first use. */
export function createShareCore(wasm: () => Promise<BufferSource>) {
  let zstd: Promise<Zstd> | undefined;
  function codec(): Promise<Zstd> {
    return zstd ||= wasm().then(bytes => loadZstd(bytes, MAX_HEAP_BYTES));
  }

  async function contentOf(payload: Uint8Array, approvedBytes: number): Promise<Uint8Array> {
    const { version, frame, checksum, restored } = payloadFrame(payload);
    const frameLimit = version === 1 || version === 6 ? AUTO_SHARE_BYTES : MAX_SHARE_CONTENT_BYTES;
    const frameBytes = frameContentSize(frame, frameLimit);
    if (restored !== undefined && (restored <= AUTO_SHARE_BYTES || restored > MAX_SHARE_CONTENT_BYTES
        || restored <= frameBytes || restored > 2 * frameBytes)) throw new Error('Invalid restored share size.');
    const size = restored ?? frameBytes;
    if (size > AUTO_SHARE_BYTES && !(approvedBytes >= size)) throw new ShareApprovalRequired(size);
    const decoder = await codec();
    const bytes = decoder.decompress(frame, dictionary, frameBytes);
    const content = version === 6 || version === 7 ? unpackDigits(bytes, restored) : bytes;
    if (restored !== undefined && content.length !== restored) throw new Error('Invalid restored share size.');
    if (checksum !== undefined && crc32(content) !== checksum) throw new Error('The share link failed its checksum.');
    return content;
  }

  return {
    /** Throws ShareLimitError, naming the limit, when the bundle exceeds what a link can open. */
    async encode(view: ShareView, members: ShareMember[]): Promise<ShareTokens> {
      if (members.find(member => member.name === 'main.flatppl')?.kind !== 'file') {
        throw new ShareLimitError('A share link stores main.flatppl as a file, not as a link.');
      }
      const content = encodeContainer(view, members);
      try { decodeContainer(content); } catch (error) {
        if (error instanceof ShareLimitError) {
          throw new ShareLimitError('The bundle exceeds 1,000 members, or 1,024 bytes in a name, a link target or the view.');
        }
        throw error;
      }
      const encoder = await codec();
      // Level 19 can exhaust the heap with a large dataset. Retry within the same heap.
      const compress = (bytes: Uint8Array) =>
        encoder.compress(bytes, dictionary, 19) ?? encoder.compress(bytes, dictionary, 9);
      const large = content.length > AUTO_SHARE_BYTES;
      const plain = compress(content);
      const packed = packDigits(content);
      const digits = packed && compress(packed);
      // Version 1 requires a single segment. Level 9 can use a smaller window.
      const v1 = !large && plain !== null && (plain[4] & 0x20) !== 0;
      const plainSize = plain ? plain.length + (v1 ? 0 : CHECKSUM_BYTES) : Infinity;
      const packedSize = digits ? digits.length + CHECKSUM_BYTES + (large ? 4 : 0) : Infinity;
      let payload: Uint8Array;
      if (digits && packedSize < plainSize) {
        payload = framePayload(large ? 7 : 6, digits, crc32(content), large ? content.length : undefined);
      } else if (plain) {
        payload = v1 ? framePayload(1, plain) : framePayload(5, plain, crc32(content));
      } else {
        throw new Error('Zstandard ran out of memory while creating the share link.');
      }
      const link = linkToken(payload);
      // Hand out only links that this decoder opens.
      const opened = await contentOf(tokenPayload(link), content.length);
      if (opened.length !== content.length || opened.some((byte, i) => byte !== content[i])) {
        throw new Error('The share codec failed to reproduce this bundle.');
      }
      return { link, qr: qrToken(payload) };
    },
    async decode(token: string, approvedBytes = AUTO_SHARE_BYTES): Promise<DecodedShare> {
      const payload = tokenPayload(token);
      const content = await contentOf(payload, approvedBytes);
      const { view, members } = decodeContainer(content);
      return { link: linkToken(payload), view, members, contentBytes: content.length };
    },
  };
}

