/**
 * Share-link codec for the playground's worker and the VS Code extension
 * host: token text, Zstandard and the member container, for untrusted input.
 * The format is described in ../../web/share-links.md.
 */
import dictionary1 from './dictionaries/v1.zdict';
/*!
FlatPPL example and library source in the version 2 share dictionary. MIT License

Copyright (c) 2026 Oliver Schulz <oschulz@mpp.mpg.de> and Jessica Cox <bcox@mpp.mpg.de>
Copyright (c) 2026 Jessica Cox <bcox@mpp.mpg.de> and FlatPPL contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
import compressedDictionary2 from './dictionaries/v2-compressed.zdict';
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

  // The immutable v1 dictionary also compresses the public source text used
  // by v2. Reading a printed v1 link never needs to expand the second one.
  let dictionary2: Uint8Array | undefined;
  function sourceDictionary(zstd: Zstd) {
    return dictionary2 ??= zstd.decompress(compressedDictionary2, dictionary1, 834_908);
  }

  async function contentOf(payload: Uint8Array, approvedBytes: number): Promise<Uint8Array> {
    const { version, frame, checksum, restored } = payloadFrame(payload);
    const frameLimit = version === 1 || version === 3 ? AUTO_SHARE_BYTES : MAX_SHARE_CONTENT_BYTES;
    const frameBytes = frameContentSize(frame, frameLimit);
    if (restored !== undefined && (restored <= AUTO_SHARE_BYTES || restored > MAX_SHARE_CONTENT_BYTES
        || restored <= frameBytes || restored > 2 * frameBytes)) throw new Error('Invalid restored share size.');
    const size = restored ?? frameBytes;
    if (size > AUTO_SHARE_BYTES && !(approvedBytes >= size)) throw new ShareApprovalRequired(size);
    const decoder = await codec();
    const dictionary = version === 1 ? dictionary1 : sourceDictionary(decoder);
    const bytes = decoder.decompress(frame, dictionary, frameBytes);
    const content = version === 3 || version === 4 ? unpackDigits(bytes, restored) : bytes;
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
      // Compare complete payloads. Prefer v1 on ties so older clients can still open them.
      const encoder = await codec();
      // Level 19 can exhaust the heap with a large dataset. Retry within the same heap.
      const compress = (bytes: Uint8Array, dict: Uint8Array) =>
        encoder.compress(bytes, dict, 19) ?? encoder.compress(bytes, dict, 9);
      // Released version 1 only covers a single segment up to 8 MiB.
      const large = content.length > AUTO_SHARE_BYTES;
      const first = large ? null : encoder.compress(content, dictionary1, 19);
      const dictionary = sourceDictionary(encoder);
      const second = compress(content, dictionary);
      const packed = packDigits(content);
      const third = packed && compress(packed, dictionary);
      const packedSize = third ? third.length + (large ? 4 : 0) : Infinity;
      const plainSize = second?.length ?? Infinity;
      let payload: Uint8Array;
      if (first && first.length <= Math.min(plainSize, packedSize) + CHECKSUM_BYTES) {
        payload = framePayload(1, first);
      } else if (third && packedSize < plainSize) {
        payload = framePayload(large ? 4 : 3, third, crc32(content), large ? content.length : undefined);
      } else if (second) {
        payload = framePayload(2, second, crc32(content));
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

