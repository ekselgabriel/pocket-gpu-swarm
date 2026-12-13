export const PGSW_MAGIC = 0x50475357; // "PGSW"
export const TENSOR_HEADER_BYTES = 24;
export const DEFAULT_MAX_SCTP_CHUNK_BYTES = 16 * 1024;
export const MAX_TOTAL_CHUNKS = 16_384;

export const TensorDType = {
  FP16: 0,
  INT8_SCALED: 1,
  FP32: 2,
} as const;

export type TensorDTypeValue = (typeof TensorDType)[keyof typeof TensorDType];

export const TensorFlags = {
  IS_PREFILL: 1 << 0,
  IS_FINAL_CHUNK: 1 << 1,
} as const;

export interface TensorFrameHeader {
  magic: number;
  requestId: number;
  sequenceStep: number;
  seqLen: number;
  hiddenDim: number;
  dtype: TensorDTypeValue;
  flags: number;
  chunkIndex: number;
  totalChunks: number;
}

export interface EncodeTensorOptions {
  requestId: number;
  sequenceStep: number;
  seqLen: number;
  hiddenDim: number;
  dtype: TensorDTypeValue;
  isPrefill: boolean;
  data: Float32Array;
  maxChunkPayloadBytes?: number;
}

export interface ReassembledTensor {
  requestId: number;
  sequenceStep: number;
  seqLen: number;
  hiddenDim: number;
  dtype: TensorDTypeValue;
  isPrefill: boolean;
  data: Float32Array;
  rawBytes: number;
}

const _f32View = new Float32Array(1);
const _u32View = new Uint32Array(_f32View.buffer);

export function float32ToFloat16(val: number): number {
  _f32View[0] = val;
  const x = _u32View[0]!;

  const sign = (x >> 16) & 0x8000;
  let exp = ((x >> 23) & 0xff) - 127 + 15;
  let mant = x & 0x007fffff;

  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x00800000) >> (1 - exp);
    return sign | ((mant + 0x00001000) >> 13);
  }
  if (exp >= 31) {
    return sign | 0x7c00;
  }
  return sign | (exp << 10) | ((mant + 0x00001000) >> 13);
}

export function float16ToFloat32(h: number): number {
  const sign = (h & 0x8000) << 16;
  let exp = (h >> 10) & 0x1f;
  let mant = h & 0x03ff;

  if (exp === 0) {
    if (mant === 0) {
      _u32View[0] = sign;
      return _f32View[0]!;
    }
    while ((mant & 0x0400) === 0) {
      mant <<= 1;
      exp -= 1;
    }
    exp += 1;
    mant &= ~0x0400;
  } else if (exp === 31) {
    _u32View[0] = sign | 0x7f800000 | (mant << 13);
    return _f32View[0]!;
  }

  _u32View[0] = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  return _f32View[0]!;
}

export function float32ToFloat16Array(input: Float32Array): Uint16Array {
  const out = new Uint16Array(input.length);
  for (let i = 0; i < input.length; i++) {
    out[i] = float32ToFloat16(input[i]!);
  }
  return out;
}

export function float16ToFloat32Array(input: Uint16Array): Float32Array {
  const out = new Float32Array(input.length);
  for (let i = 0; i < input.length; i++) {
    out[i] = float16ToFloat32(input[i]!);
  }
  return out;
}

export function quantizeInt8Scaled(
  input: Float32Array,
  seqLen: number,
  hiddenDim: number,
): Uint8Array {
  if (input.length !== seqLen * hiddenDim) {
    throw new Error(
      `Tensor length mismatch: expected ${seqLen * hiddenDim}, got ${input.length}.`,
    );
  }
  const stride = 4 + hiddenDim;
  const out = new Uint8Array(seqLen * stride);
  const view = new DataView(out.buffer, out.byteOffset, out.byteLength);

  for (let row = 0; row < seqLen; row++) {
    const baseIn = row * hiddenDim;
    let maxAbs = 0;
    for (let c = 0; c < hiddenDim; c++) {
      const a = Math.abs(input[baseIn + c]!);
      if (a > maxAbs) maxAbs = a;
    }
    const scale = maxAbs > 0 ? maxAbs / 127 : 1;
    const invScale = maxAbs > 0 ? 127 / maxAbs : 0;

    const baseOut = row * stride;
    view.setFloat32(baseOut, scale, true);
    for (let c = 0; c < hiddenDim; c++) {
      const q = Math.max(-127, Math.min(127, Math.round(input[baseIn + c]! * invScale)));
      view.setInt8(baseOut + 4 + c, q);
    }
  }

  return out;
}

export function dequantizeInt8Scaled(
  packed: Uint8Array,
  seqLen: number,
  hiddenDim: number,
): Float32Array {
  const stride = 4 + hiddenDim;
  if (packed.byteLength !== seqLen * stride) {
    throw new Error(
      `INT8_SCALED payload mismatch: expected ${seqLen * stride} bytes, got ${packed.byteLength}.`,
    );
  }
  const out = new Float32Array(seqLen * hiddenDim);
  const view = new DataView(packed.buffer, packed.byteOffset, packed.byteLength);

  for (let row = 0; row < seqLen; row++) {
    const baseIn = row * stride;
    const scale = view.getFloat32(baseIn, true);
    const baseOut = row * hiddenDim;
    for (let c = 0; c < hiddenDim; c++) {
      out[baseOut + c] = view.getInt8(baseIn + 4 + c) * scale;
    }
  }

  return out;
}

function packPayload(
  data: Float32Array,
  seqLen: number,
  hiddenDim: number,
  dtype: TensorDTypeValue,
): Uint8Array {
  if (dtype === TensorDType.FP32) {
    const out = new Uint8Array(data.length * 4);
    const view = new DataView(out.buffer);
    for (let i = 0; i < data.length; i++) {
      view.setFloat32(i * 4, data[i]!, true);
    }
    return out;
  }
  if (dtype === TensorDType.FP16) {
    const fp16 = float32ToFloat16Array(data);
    const out = new Uint8Array(fp16.length * 2);
    const view = new DataView(out.buffer);
    for (let i = 0; i < fp16.length; i++) {
      view.setUint16(i * 2, fp16[i]!, true);
    }
    return out;
  }
  if (dtype === TensorDType.INT8_SCALED) {
    return quantizeInt8Scaled(data, seqLen, hiddenDim);
  }
  throw new Error(`Unsupported tensor dtype: ${String(dtype)}`);
}

function unpackPayload(
  payload: Uint8Array,
  seqLen: number,
  hiddenDim: number,
  dtype: TensorDTypeValue,
): Float32Array {
  const count = seqLen * hiddenDim;
  if (dtype === TensorDType.FP32) {
    if (payload.byteLength !== count * 4) {
      throw new Error(`FP32 payload size mismatch: expected ${count * 4}, got ${payload.byteLength}`);
    }
    const out = new Float32Array(count);
    const view = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
    for (let i = 0; i < count; i++) {
      out[i] = view.getFloat32(i * 4, true);
    }
    return out;
  }
  if (dtype === TensorDType.FP16) {
    if (payload.byteLength !== count * 2) {
      throw new Error(`FP16 payload size mismatch: expected ${count * 2}, got ${payload.byteLength}`);
    }
    const u16 = new Uint16Array(count);
    const view = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
    for (let i = 0; i < count; i++) {
      u16[i] = view.getUint16(i * 2, true);
    }
    return float16ToFloat32Array(u16);
  }
  if (dtype === TensorDType.INT8_SCALED) {
    return dequantizeInt8Scaled(payload, seqLen, hiddenDim);
  }
  throw new Error(`Unsupported tensor dtype: ${String(dtype)}`);
}

export function parseTensorHeader(frame: Uint8Array): TensorFrameHeader {
  if (frame.byteLength < TENSOR_HEADER_BYTES) {
    throw new Error(
      `Truncated tensor frame header: expected at least ${TENSOR_HEADER_BYTES} bytes, got ${frame.byteLength}.`,
    );
  }
  const view = new DataView(frame.buffer, frame.byteOffset, frame.byteLength);
  const magic = view.getUint32(0, false);
  if (magic !== PGSW_MAGIC) {
    throw new Error(
      `Invalid tensor frame magic: expected 0x${PGSW_MAGIC.toString(16)}, got 0x${magic.toString(16)}.`,
    );
  }
  const dtype = view.getUint8(16) as TensorDTypeValue;
  if (dtype !== TensorDType.FP16 && dtype !== TensorDType.INT8_SCALED && dtype !== TensorDType.FP32) {
    throw new Error(`Invalid tensor dtype byte: ${dtype}`);
  }
  const totalChunks = view.getUint16(20, false);
  const chunkIndex = view.getUint16(18, false);
  if (totalChunks === 0 || totalChunks > MAX_TOTAL_CHUNKS) {
    throw new Error(`Invalid totalChunks value: ${totalChunks}`);
  }
  if (chunkIndex >= totalChunks) {
    throw new Error(`Invalid chunkIndex ${chunkIndex} >= totalChunks ${totalChunks}`);
  }

  const seqLen = view.getUint16(12, false);
  const hiddenDim = view.getUint16(14, false);
  if (seqLen === 0 || hiddenDim === 0) {
    throw new Error(
      `Invalid tensor dimensions: seqLen (${seqLen}) and hiddenDim (${hiddenDim}) must be > 0.`,
    );
  }

  return {
    magic,
    requestId: view.getUint32(4, false),
    sequenceStep: view.getUint32(8, false),
    seqLen,
    hiddenDim,
    dtype,
    flags: view.getUint8(17),
    chunkIndex,
    totalChunks,
  };
}

export function encodeTensorToFrames(opts: EncodeTensorOptions): Uint8Array[] {
  const expectedElements = opts.seqLen * opts.hiddenDim;
  if (opts.data.length !== expectedElements) {
    throw new Error(
      `Tensor size mismatch: seqLen(${opts.seqLen}) * hiddenDim(${opts.hiddenDim}) = ${expectedElements}, got ${opts.data.length}.`,
    );
  }

  const rawPayload = packPayload(opts.data, opts.seqLen, opts.hiddenDim, opts.dtype);
  const maxPayload =
    opts.maxChunkPayloadBytes ?? DEFAULT_MAX_SCTP_CHUNK_BYTES - TENSOR_HEADER_BYTES;
  if (maxPayload < 64) {
    throw new Error("maxChunkPayloadBytes must be at least 64 bytes.");
  }

  const totalChunks = Math.max(1, Math.ceil(rawPayload.byteLength / maxPayload));
  if (totalChunks > MAX_TOTAL_CHUNKS) {
    throw new Error(`Tensor too large: requires ${totalChunks} chunks (max ${MAX_TOTAL_CHUNKS}).`);
  }

  const frames: Uint8Array[] = [];
  for (let idx = 0; idx < totalChunks; idx++) {
    const start = idx * maxPayload;
    const end = Math.min(rawPayload.byteLength, start + maxPayload);
    const slice = rawPayload.subarray(start, end);

    const frame = new Uint8Array(TENSOR_HEADER_BYTES + slice.byteLength);
    const view = new DataView(frame.buffer);
    let flags = opts.isPrefill ? TensorFlags.IS_PREFILL : 0;
    if (idx === totalChunks - 1) {
      flags |= TensorFlags.IS_FINAL_CHUNK;
    }

    view.setUint32(0, PGSW_MAGIC, false);
    view.setUint32(4, opts.requestId >>> 0, false);
    view.setUint32(8, opts.sequenceStep >>> 0, false);
    view.setUint16(12, opts.seqLen, false);
    view.setUint16(14, opts.hiddenDim, false);
    view.setUint8(16, opts.dtype);
    view.setUint8(17, flags);
    view.setUint16(18, idx, false);
    view.setUint16(20, totalChunks, false);
    view.setUint16(22, 0, false);

    frame.set(slice, TENSOR_HEADER_BYTES);
    frames.push(frame);
  }

  return frames;
}

interface PendingAssembly {
  header: TensorFrameHeader;
  chunks: Array<Uint8Array | undefined>;
  receivedCount: number;
  totalBytes: number;
}

export class TensorFrameReassembler {
  private readonly pending = new Map<string, PendingAssembly>();
  private readonly maxPending: number;

  constructor(maxPending = 32) {
    this.maxPending = maxPending;
  }

  push(frame: Uint8Array): ReassembledTensor | null {
    const header = parseTensorHeader(frame);
    const payloadSlice = frame.subarray(TENSOR_HEADER_BYTES);
    const key = `${header.requestId}:${header.sequenceStep}:${header.flags & TensorFlags.IS_PREFILL}`;

    if (header.totalChunks === 1) {
      const data = unpackPayload(
        payloadSlice,
        header.seqLen,
        header.hiddenDim,
        header.dtype,
      );
      return {
        requestId: header.requestId,
        sequenceStep: header.sequenceStep,
        seqLen: header.seqLen,
        hiddenDim: header.hiddenDim,
        dtype: header.dtype,
        isPrefill: (header.flags & TensorFlags.IS_PREFILL) !== 0,
        data,
        rawBytes: payloadSlice.byteLength,
      };
    }

    let entry = this.pending.get(key);
    if (!entry) {
      if (this.pending.size >= this.maxPending) {
        const oldestKey = this.pending.keys().next().value;
        if (oldestKey !== undefined) {
          this.pending.delete(oldestKey);
        }
      }
      entry = {
        header,
        chunks: new Array<Uint8Array | undefined>(header.totalChunks),
        receivedCount: 0,
        totalBytes: 0,
      };
      this.pending.set(key, entry);
    }

    if (entry.chunks[header.chunkIndex] === undefined) {
      entry.chunks[header.chunkIndex] = new Uint8Array(payloadSlice);
      entry.receivedCount += 1;
      entry.totalBytes += payloadSlice.byteLength;
    }

    if (entry.receivedCount < entry.header.totalChunks) {
      return null;
    }

    this.pending.delete(key);
    const combined = new Uint8Array(entry.totalBytes);
    let offset = 0;
    for (const chunk of entry.chunks) {
      if (!chunk) {
        throw new Error("Internal reassembly error: missing chunk.");
      }
      combined.set(chunk, offset);
      offset += chunk.byteLength;
    }

    const data = unpackPayload(
      combined,
      header.seqLen,
      header.hiddenDim,
      header.dtype,
    );

    return {
      requestId: header.requestId,
      sequenceStep: header.sequenceStep,
      seqLen: header.seqLen,
      hiddenDim: header.hiddenDim,
      dtype: header.dtype,
      isPrefill: (header.flags & TensorFlags.IS_PREFILL) !== 0,
      data,
      rawBytes: combined.byteLength,
    };
  }

  clear(requestId?: number): void {
    if (requestId === undefined) {
      this.pending.clear();
      return;
    }
    const prefix = `${requestId}:`;
    for (const key of this.pending.keys()) {
      if (key.startsWith(prefix)) {
        this.pending.delete(key);
      }
    }
  }
}
