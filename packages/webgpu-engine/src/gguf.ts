export const GGUF_MAGIC = 0x46554747; // "GGUF" little-endian

export interface GgufTensorInfo {
  name: string;
  dims: number[];
  ggmlType: number;
  relativeOffset: number;
  byteLength: number;
}

export interface GgufHeader {
  version: number;
  tensorCount: number;
  kvCount: number;
  tensorDataOffset: number;
  tensors: GgufTensorInfo[];
}

export interface LayerByteRange {
  name: string;
  start: number;
  end: number; // inclusive HTTP Range end byte
  byteLength: number;
}

function alignUp(offset: number, alignment = 32): number {
  const rem = offset % alignment;
  return rem === 0 ? offset : offset + (alignment - rem);
}

export function buildMinimalGgufBuffer(
  tensors: Array<{ name: string; dims: number[]; byteLength: number; ggmlType?: number }>,
): Uint8Array {
  const encoder = new TextEncoder();
  const parts: Uint8Array[] = [];

  // Header: magic (4) + version (4) + tensorCount (8) + kvCount (8) = 24 bytes
  const hdr = new Uint8Array(24);
  const hv = new DataView(hdr.buffer);
  hv.setUint32(0, GGUF_MAGIC, true);
  hv.setUint32(4, 3, true);
  hv.setBigUint64(8, BigInt(tensors.length), true);
  hv.setBigUint64(16, 0n, true);
  parts.push(hdr);

  let relOffset = 0;
  for (const t of tensors) {
    const nameBytes = encoder.encode(t.name);
    const entrySize = 8 + nameBytes.length + 4 + t.dims.length * 8 + 4 + 8;
    const buf = new Uint8Array(entrySize);
    const v = new DataView(buf.buffer);
    let pos = 0;
    v.setBigUint64(pos, BigInt(nameBytes.length), true);
    pos += 8;
    buf.set(nameBytes, pos);
    pos += nameBytes.length;
    v.setUint32(pos, t.dims.length, true);
    pos += 4;
    for (const d of t.dims) {
      v.setBigUint64(pos, BigInt(d), true);
      pos += 8;
    }
    v.setUint32(pos, t.ggmlType ?? 0, true); // 0 = F32
    pos += 4;
    v.setBigUint64(pos, BigInt(relOffset), true);
    parts.push(buf);
    relOffset += t.byteLength;
  }

  const headerSize = parts.reduce((s, p) => s + p.byteLength, 0);
  const dataOffset = alignUp(headerSize, 32);
  const totalBytes = dataOffset + relOffset;
  const out = new Uint8Array(totalBytes);

  let cursor = 0;
  for (const p of parts) {
    out.set(p, cursor);
    cursor += p.byteLength;
  }
  return out;
}

export function parseGgufHeader(buffer: Uint8Array): GgufHeader {
  if (buffer.byteLength < 24) {
    throw new Error("Invalid GGUF file: header smaller than 24 bytes.");
  }
  const view = new DataView(buffer.buffer, buffer.byteOffset, buffer.byteLength);
  const magic = view.getUint32(0, true);
  if (magic !== GGUF_MAGIC) {
    throw new Error(`Invalid GGUF magic: 0x${magic.toString(16)}`);
  }
  const version = view.getUint32(4, true);
  const tensorCount = Number(view.getBigUint64(8, true));
  const kvCount = Number(view.getBigUint64(16, true));
  const decoder = new TextDecoder();

  let pos = 24;
  const readU64 = (): number => {
    const val = Number(view.getBigUint64(pos, true));
    pos += 8;
    return val;
  };
  const readStr = (): string => {
    const len = readU64();
    const s = decoder.decode(buffer.subarray(pos, pos + len));
    pos += len;
    return s;
  };

  // Skip KV pairs safely if present
  const skipValue = (vtype: number): void => {
    switch (vtype) {
      case 0:
      case 1:
      case 7:
        pos += 1;
        break;
      case 2:
      case 3:
        pos += 2;
        break;
      case 4:
      case 5:
      case 6:
        pos += 4;
        break;
      case 8:
        readStr();
        break;
      case 9: {
        const elemType = view.getUint32(pos, true);
        pos += 4;
        const len = readU64();
        for (let i = 0; i < len; i++) skipValue(elemType);
        break;
      }
      case 10:
      case 11:
      case 12:
        pos += 8;
        break;
      default:
        throw new Error(`Unsupported GGUF metadata value type: ${vtype}`);
    }
  };

  for (let i = 0; i < kvCount; i++) {
    readStr();
    const vtype = view.getUint32(pos, true);
    pos += 4;
    skipValue(vtype);
  }

  const rawTensors: Array<{
    name: string;
    dims: number[];
    ggmlType: number;
    relativeOffset: number;
  }> = [];

  for (let i = 0; i < tensorCount; i++) {
    const name = readStr();
    const nDims = view.getUint32(pos, true);
    pos += 4;
    const dims: number[] = [];
    for (let d = 0; d < nDims; d++) {
      dims.push(readU64());
    }
    const ggmlType = view.getUint32(pos, true);
    pos += 4;
    const relativeOffset = readU64();
    rawTensors.push({ name, dims, ggmlType, relativeOffset });
  }

  const tensorDataOffset = alignUp(pos, 32);
  const tensors: GgufTensorInfo[] = rawTensors.map((t, idx) => {
    const nextOffset =
      idx < rawTensors.length - 1
        ? rawTensors[idx + 1]!.relativeOffset
        : Math.max(t.relativeOffset, buffer.byteLength - tensorDataOffset);
    return {
      ...t,
      byteLength: Math.max(0, nextOffset - t.relativeOffset),
    };
  });

  return {
    version,
    tensorCount,
    kvCount,
    tensorDataOffset,
    tensors,
  };
}

export function computeLayerByteRanges(
  header: GgufHeader,
  opts: {
    layerStart: number;
    layerEnd: number;
    includeEmbedding: boolean;
    includeLmHead: boolean;
  },
): LayerByteRange[] {
  const ranges: LayerByteRange[] = [];

  for (const t of header.tensors) {
    let needed = false;
    const blkMatch = /^blk\.(\d+)\./.exec(t.name);
    if (blkMatch) {
      const layerIdx = Number(blkMatch[1]);
      if (layerIdx >= opts.layerStart && layerIdx <= opts.layerEnd) {
        needed = true;
      }
    } else if (opts.includeEmbedding && t.name.includes("token_embd")) {
      needed = true;
    } else if (
      opts.includeLmHead &&
      (t.name.startsWith("output") || t.name.startsWith("lm_head"))
    ) {
      needed = true;
    }

    if (needed && t.byteLength > 0) {
      const start = header.tensorDataOffset + t.relativeOffset;
      ranges.push({
        name: t.name,
        start,
        end: start + t.byteLength - 1,
        byteLength: t.byteLength,
      });
    }
  }

  return ranges;
}

export async function fetchByteRangeWithOpfsCache(
  modelUrl: string,
  cacheKey: string,
  start: number,
  end: number,
  onProgress?: (loaded: number, total: number, cached: boolean) => void,
): Promise<Uint8Array> {
  const expectedLen = end - start + 1;
  const safeKey = cacheKey.replace(/[^a-zA-Z0-9._-]/g, "_");

  // Try OPFS (Origin Private File System) in browser
  const storageApi =
    typeof navigator !== "undefined"
      ? (navigator as unknown as {
          storage?: {
            getDirectory?: () => Promise<{
              getFileHandle: (
                name: string,
                opts?: { create?: boolean },
              ) => Promise<{
                getFile: () => Promise<{ arrayBuffer: () => Promise<ArrayBuffer> }>;
                createWritable: () => Promise<{
                  write: (data: Uint8Array) => Promise<void>;
                  close: () => Promise<void>;
                }>;
              }>;
            }>;
          };
        }).storage
      : undefined;

  if (storageApi?.getDirectory) {
    try {
      const dir = await storageApi.getDirectory();
      const fh = await dir.getFileHandle(safeKey, { create: false });
      const file = await fh.getFile();
      const buf = new Uint8Array(await file.arrayBuffer());
      if (buf.byteLength === expectedLen) {
        onProgress?.(expectedLen, expectedLen, true);
        return buf;
      }
    } catch {
      // Cache miss; fetch over HTTP Range
    }
  }

  const res = await fetch(modelUrl, {
    headers: { Range: `bytes=${start}-${end}` },
  });
  if (res.status !== 206 && res.status !== 200) {
    throw new Error(`Range request failed (${res.status}) for ${modelUrl}`);
  }
  const bytes = new Uint8Array(await res.arrayBuffer());
  onProgress?.(bytes.byteLength, expectedLen, false);

  if (storageApi?.getDirectory) {
    try {
      const dir = await storageApi.getDirectory();
      const fh = await dir.getFileHandle(safeKey, { create: true });
      const writable = await fh.createWritable();
      await writable.write(bytes);
      await writable.close();
    } catch {
      // OPFS write is best-effort
    }
  }

  return bytes;
}
