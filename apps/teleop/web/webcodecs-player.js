/**
 * Ultra-low-latency browser H.264 WebCodecs player over an unordered WebRTC DataChannel.
 *
 * Bypasses the `<video>` element's playout/jitter buffer completely:
 * - Reassembles binary Annex-B Access Units from 13-byte header chunks
 * - Drops incomplete older frames immediately when a newer `frame_id` arrives (latest-wins)
 * - Decodes via `VideoDecoder` (`optimizeForLatency: true`) straight onto a `<canvas>`
 * - Seeds and recovers `VideoDecoder` strictly on real IDR keyframes (`isKey`)
 * - Recreates `VideoDecoder` cleanly after codec errors instead of leaving a closed decoder
 *
 * Exposes `window.RebotWebCodecsPlayer` (and `module.exports` in Node for unit tests).
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.RebotWebCodecsPlayer = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const HEADER_BYTES = 13;
  const MAX_CHUNKS_PER_FRAME = 512;
  const FLAG_KEYFRAME = 1 << 0;
  const FLAG_HAS_CONFIG = 1 << 1;

  function parseChunkHeader(bytes) {
    if (!bytes || bytes.byteLength < HEADER_BYTES) return null;
    const flags = bytes[0];
    const frameId = ((bytes[1] << 24) | (bytes[2] << 16) | (bytes[3] << 8) | bytes[4]) >>> 0;
    const chunkIdx = (bytes[5] << 8) | bytes[6];
    const chunkCount = (bytes[7] << 8) | bytes[8];
    const tsUs = ((bytes[9] << 24) | (bytes[10] << 16) | (bytes[11] << 8) | bytes[12]) >>> 0;
    if (chunkCount === 0 || chunkCount > MAX_CHUNKS_PER_FRAME || chunkIdx >= chunkCount) return null;
    return {
      flags,
      isKey: Boolean(flags & FLAG_KEYFRAME),
      hasConfig: Boolean(flags & FLAG_HAS_CONFIG),
      frameId,
      chunkIdx,
      chunkCount,
      tsUs,
      payload: bytes.subarray(HEADER_BYTES),
    };
  }

  function findAvcCodecInAnnexB(bytes) {
    const n = bytes.length;
    for (let i = 0; i < n - 6; i += 1) {
      let scLen = 0;
      if (bytes[i] === 0 && bytes[i + 1] === 0 && bytes[i + 2] === 1) {
        scLen = 3;
      } else if (bytes[i] === 0 && bytes[i + 1] === 0 && bytes[i + 2] === 0 && bytes[i + 3] === 1) {
        scLen = 4;
      }
      if (!scLen) continue;
      const nalIdx = i + scLen;
      if (nalIdx + 3 >= n) break;
      const nalType = bytes[nalIdx] & 0x1f;
      if (nalType === 7) {
        const hex = (b) => b.toString(16).padStart(2, "0");
        return `avc1.${hex(bytes[nalIdx + 1])}${hex(bytes[nalIdx + 2])}${hex(bytes[nalIdx + 3])}`;
      }
      i = nalIdx;
    }
    return null;
  }

  /**
   * Extract an `avc1.PPCCLL` codec string from an Annex-B buffer containing an SPS NALU (type 7).
   */
  function extractAvcCodecFromAnnexB(bytes) {
    return findAvcCodecInAnnexB(bytes) || "avc1.42e01f"; // Constrained Baseline L3.1 fallback
  }

  /**
   * Latest-wins Access Unit reassembler.
   * Immediately discards any older incomplete frame when a newer `frameId` arrives.
   */
  class FrameReassembler {
    constructor() {
      this._currentId = -1;
      this._chunks = null;
      this._received = 0;
      this._meta = null;
      this.droppedIncomplete = 0;
    }

    reset() {
      this._currentId = -1;
      this._chunks = null;
      this._received = 0;
      this._meta = null;
    }

    push(rawBytes) {
      const bytes = rawBytes instanceof Uint8Array ? rawBytes : new Uint8Array(rawBytes);
      const hdr = parseChunkHeader(bytes);
      if (!hdr) return null;

      const hasCurrent = this._currentId >= 0;
      const diff = hasCurrent ? ((hdr.frameId - this._currentId) | 0) : 1;
      const restarted = hasCurrent && hdr.isKey && hdr.frameId < 8 && this._currentId > 8;
      if (hasCurrent && diff < 0 && !restarted) {
        return null; // stale packet from an already-superseded frame
      }
      if (!hasCurrent || diff > 0 || restarted) {
        if (this._chunks !== null && this._received < this._meta.chunkCount) {
          this.droppedIncomplete += 1;
        }
        this._currentId = hdr.frameId;
        if (hdr.chunkCount === 1) {
          this._chunks = null;
          this._received = 0;
          this._meta = null;
          return {
            frameId: hdr.frameId,
            isKey: hdr.isKey,
            hasConfig: hdr.hasConfig,
            tsUs: hdr.tsUs,
            data: hdr.payload,
          };
        }
        this._chunks = new Array(hdr.chunkCount);
        this._received = 0;
        this._meta = hdr;
      }
      if (
        this._chunks &&
        hdr.chunkCount === this._meta.chunkCount &&
        hdr.chunkIdx < this._chunks.length &&
        !this._chunks[hdr.chunkIdx]
      ) {
        this._chunks[hdr.chunkIdx] = hdr.payload;
        this._received += 1;
      }
      if (this._chunks && this._received === this._meta.chunkCount) {
        let totalLen = 0;
        for (const c of this._chunks) totalLen += c.length;
        const assembled = new Uint8Array(totalLen);
        let offset = 0;
        for (const c of this._chunks) {
          assembled.set(c, offset);
          offset += c.length;
        }
        const meta = this._meta;
        this._chunks = null;
        this._received = 0;
        this._meta = null;
        return {
          frameId: meta.frameId,
          isKey: meta.isKey,
          hasConfig: meta.hasConfig,
          tsUs: meta.tsUs,
          data: assembled,
        };
      }
      return null;
    }
  }

  function isSupported() {
    return typeof VideoDecoder === "function" && typeof EncodedVideoChunk === "function";
  }

  class WebCodecsCanvasPlayer {
    constructor(canvas, { onFrame = null, onError = null } = {}) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d", { alpha: false, desynchronized: true });
      this._onFrame = onFrame;
      this._onError = onError;
      this._reassembler = new FrameReassembler();
      this._decoder = null;
      this._codec = null;
      this._waitingForKey = true;
      this._closed = false;
    }

    _resetDecoder() {
      if (this._decoder) {
        try {
          if (this._decoder.state !== "closed") {
            this._decoder.close();
          }
        } catch {
          // ignore already-closed decoder
        }
        this._decoder = null;
      }
      this._codec = null;
      this._waitingForKey = true;
    }

    _ensureDecoder(codec) {
      if (
        this._decoder &&
        this._decoder.state === "configured" &&
        this._codec === codec
      ) {
        return;
      }
      if (!isSupported()) {
        throw new Error("WebCodecs VideoDecoder is not supported in this browser");
      }
      if (this._decoder && this._decoder.state === "closed") {
        this._decoder = null;
      }
      if (!this._decoder) {
        let dec = null;
        dec = new VideoDecoder({
          output: (videoFrame) => {
            try {
              if (this._closed || this._decoder !== dec || !this.ctx) return;
              if (this.canvas.width !== videoFrame.displayWidth || this.canvas.height !== videoFrame.displayHeight) {
                this.canvas.width = videoFrame.displayWidth;
                this.canvas.height = videoFrame.displayHeight;
              }
              this.ctx.drawImage(videoFrame, 0, 0);
              if (this._onFrame) this._onFrame(videoFrame.displayWidth, videoFrame.displayHeight);
            } finally {
              videoFrame.close();
            }
          },
          error: (err) => {
            if (this._closed || this._decoder !== dec) return;
            // Per WebCodecs spec, an errored VideoDecoder transitions to "closed"
            // permanently; drop it so the next key/config frame creates a fresh one.
            this._decoder = null;
            this._codec = null;
            this._waitingForKey = true;
            if (this._onError) this._onError(err);
          },
        });
        this._decoder = dec;
      }
      this._decoder.configure({
        codec,
        optimizeForLatency: true,
        hardwareAcceleration: "no-preference",
      });
      this._codec = codec;
      this._waitingForKey = true;
    }

    feedPacket(rawBytes) {
      if (this._closed) return false;
      const au = this._reassembler.push(rawBytes);
      if (!au) return false;
      // Only genuine IDR keyframes may seed or recover VideoDecoder after configure(),
      // decoder error, or queue drop; hardware decoders (e.g. VideoToolbox) reject P-slices tagged "key".
      const canSeed = au.isKey;
      const needsConfig = !this._decoder || this._decoder.state !== "configured";
      try {
        if (needsConfig) {
          if (!canSeed) return false;
          this._ensureDecoder(extractAvcCodecFromAnnexB(au.data));
        } else if (au.hasConfig) {
          const nextCodec = findAvcCodecInAnnexB(au.data);
          if (nextCodec && nextCodec !== this._codec) {
            this._ensureDecoder(nextCodec);
          }
        }
        const chunkType = au.isKey ? "key" : "delta";
        if (this._waitingForKey) {
          if (!canSeed) return false;
          this._waitingForKey = false;
        }
        if (this._decoder.decodeQueueSize > 2) {
          // Never queue frames behind a stalled decode; drop until next IDR keyframe.
          this._waitingForKey = true;
          return false;
        }
        this._decoder.decode(
          new EncodedVideoChunk({
            type: chunkType,
            timestamp: au.tsUs,
            data: au.data,
          })
        );
      } catch (err) {
        this._resetDecoder();
        if (this._onError) this._onError(err);
        return false;
      }
      return true;
    }

    close() {
      this._closed = true;
      this._reassembler.reset();
      this._resetDecoder();
    }
  }

  return {
    HEADER_BYTES,
    FLAG_KEYFRAME,
    FLAG_HAS_CONFIG,
    parseChunkHeader,
    extractAvcCodecFromAnnexB,
    FrameReassembler,
    isSupported,
    WebCodecsCanvasPlayer,
  };
});
