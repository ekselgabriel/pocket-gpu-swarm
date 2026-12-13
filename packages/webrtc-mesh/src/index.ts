import {
  DEFAULT_MAX_SCTP_CHUNK_BYTES,
  TENSOR_HEADER_BYTES,
  TensorFrameReassembler,
  encodeTensorToFrames,
  parseControlMessage,
  serializeControlMessage,
  type ControlMessage,
  type EncodeTensorOptions,
  type ReassembledTensor,
} from "@pgsw/protocol";

export interface DataChannelLike {
  readyState: string;
  bufferedAmount?: number;
  bufferedAmountLowThreshold?: number;
  binaryType?: string;
  send(data: string | Uint8Array | ArrayBuffer): void;
  close(): void;
  onmessage: ((ev: { data: string | ArrayBuffer | Uint8Array }) => void) | null;
  onopen?: (() => void) | null;
  onclose?: (() => void) | null;
  onerror?: ((err: unknown) => void) | null;
  onbufferedamountlow?: (() => void) | null;
}

export function isLanCandidate(candidateSdp: string): boolean {
  const lower = candidateSdp.toLowerCase();
  if (lower.includes("typ relay")) return false;
  if (lower.includes("typ host")) {
    if (
      /\b(192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(1[6-9]|2\d|3[01])\.\d+\.\d+|127\.0\.0\.1)\b/.test(
        lower,
      ) ||
      lower.includes(".local")
    ) {
      return true;
    }
    return true;
  }
  return false;
}

export function createLanRtcConfig(extraIceServers: Array<{ urls: string | string[] }> = []): {
  iceServers: Array<{ urls: string | string[] }>;
  iceCandidatePoolSize: number;
} {
  return {
    iceServers: extraIceServers,
    iceCandidatePoolSize: 4,
  };
}

export class SwarmPeerLink {
  public readonly peerId: string;
  private readonly controlCh: DataChannelLike;
  private readonly tensorCh: DataChannelLike;
  private readonly reassembler = new TensorFrameReassembler();
  private readonly controlListeners = new Set<(msg: ControlMessage) => void>();
  private readonly tensorListeners = new Set<(tensor: ReassembledTensor) => void>();
  private readonly closeListeners = new Set<() => void>();

  constructor(
    peerId: string,
    controlCh: DataChannelLike,
    tensorCh: DataChannelLike,
  ) {
    this.peerId = peerId;
    this.controlCh = controlCh;
    this.tensorCh = tensorCh;

    if ("binaryType" in this.tensorCh) {
      try {
        this.tensorCh.binaryType = "arraybuffer";
      } catch {
        // ignore read-only mock
      }
    }

    this.controlCh.onmessage = (ev) => {
      if (typeof ev.data !== "string") return;
      try {
        const msg = parseControlMessage(ev.data);
        for (const cb of this.controlListeners) cb(msg);
      } catch {
        // Ignore malformed untrusted control packets
      }
    };

    this.tensorCh.onmessage = (ev) => {
      const raw = ev.data;
      let bytes: Uint8Array;
      if (raw instanceof Uint8Array) {
        bytes = raw;
      } else if (raw instanceof ArrayBuffer) {
        bytes = new Uint8Array(raw);
      } else {
        return;
      }
      const assembled = this.reassembler.push(bytes);
      if (assembled) {
        for (const cb of this.tensorListeners) cb(assembled);
      }
    };

    const handleClose = () => {
      this.reassembler.clear();
      for (const cb of this.closeListeners) cb();
    };
    this.controlCh.onclose = handleClose;
    this.tensorCh.onclose = handleClose;
  }

  onControl(cb: (msg: ControlMessage) => void): () => void {
    this.controlListeners.add(cb);
    return () => this.controlListeners.delete(cb);
  }

  onTensor(cb: (tensor: ReassembledTensor) => void): () => void {
    this.tensorListeners.add(cb);
    return () => this.tensorListeners.delete(cb);
  }

  onClose(cb: () => void): () => void {
    this.closeListeners.add(cb);
    return () => this.closeListeners.delete(cb);
  }

  sendControl(msg: ControlMessage): void {
    if (this.controlCh.readyState !== "open") {
      throw new Error(`Control channel to ${this.peerId} is not open.`);
    }
    this.controlCh.send(serializeControlMessage(msg));
  }

  async sendTensor(
    opts: Omit<EncodeTensorOptions, "maxChunkPayloadBytes">,
    maxChunkBytes = DEFAULT_MAX_SCTP_CHUNK_BYTES,
  ): Promise<{ chunks: number; bytes: number }> {
    if (this.tensorCh.readyState !== "open") {
      throw new Error(`Tensor channel to ${this.peerId} is not open.`);
    }
    const frames = encodeTensorToFrames({
      ...opts,
      maxChunkPayloadBytes: maxChunkBytes - TENSOR_HEADER_BYTES,
    });

    const HIGH_WATER_MARK = 512 * 1024;
    let totalBytes = 0;

    for (const frame of frames) {
      if (
        typeof this.tensorCh.bufferedAmount === "number" &&
        this.tensorCh.bufferedAmount > HIGH_WATER_MARK
      ) {
        await new Promise<void>((resolve) => {
          this.tensorCh.bufferedAmountLowThreshold = HIGH_WATER_MARK / 2;
          this.tensorCh.onbufferedamountlow = () => {
            this.tensorCh.onbufferedamountlow = null;
            resolve();
          };
          setTimeout(resolve, 25);
        });
      }
      this.tensorCh.send(frame);
      totalBytes += frame.byteLength;
    }

    return { chunks: frames.length, bytes: totalBytes };
  }

  close(): void {
    this.reassembler.clear();
    try {
      this.controlCh.close();
    } catch {
      // ignore
    }
    try {
      this.tensorCh.close();
    } catch {
      // ignore
    }
  }
}

export function createInMemoryChannelPair(): {
  a: DataChannelLike;
  b: DataChannelLike;
} {
  const makeSide = (peerGetter: () => DataChannelLike): DataChannelLike => {
    const ch: DataChannelLike = {
      readyState: "open",
      bufferedAmount: 0,
      binaryType: "arraybuffer",
      onmessage: null,
      onopen: null,
      onclose: null,
      send(data) {
        if (ch.readyState !== "open") {
          throw new Error("Channel is closed");
        }
        const peer = peerGetter();
        const cloned =
          typeof data === "string"
            ? data
            : data instanceof Uint8Array
              ? new Uint8Array(data)
              : new Uint8Array(data.slice(0));
        queueMicrotask(() => {
          if (peer.readyState === "open") {
            peer.onmessage?.({ data: cloned });
          }
        });
      },
      close() {
        if (ch.readyState === "closed") return;
        ch.readyState = "closed";
        ch.onclose?.();
        const peer = peerGetter();
        if (peer.readyState !== "closed") {
          peer.readyState = "closed";
          peer.onclose?.();
        }
      },
    };
    return ch;
  };

  let sideA!: DataChannelLike;
  let sideB!: DataChannelLike;
  sideA = makeSide(() => sideB);
  sideB = makeSide(() => sideA);

  return { a: sideA, b: sideB };
}

export interface HeartbeatMonitorOptions {
  timeoutMs?: number;
  onTimeout: (nodeId: string) => void;
}

export class HeartbeatMonitor {
  private readonly lastSeen = new Map<string, number>();
  private readonly timeoutMs: number;
  private readonly onTimeout: (nodeId: string) => void;
  private timer: ReturnType<typeof setInterval> | null = null;

  constructor(opts: HeartbeatMonitorOptions) {
    this.timeoutMs = opts.timeoutMs ?? 4_500;
    this.onTimeout = opts.onTimeout;
  }

  recordHeartbeat(nodeId: string, nowMs = Date.now()): void {
    this.lastSeen.set(nodeId, nowMs);
  }

  removeNode(nodeId: string): void {
    this.lastSeen.delete(nodeId);
  }

  checkAt(nowMs = Date.now()): string[] {
    const expired: string[] = [];
    for (const [nodeId, ts] of this.lastSeen.entries()) {
      if (nowMs - ts > this.timeoutMs) {
        expired.push(nodeId);
      }
    }
    for (const nodeId of expired) {
      this.lastSeen.delete(nodeId);
      this.onTimeout(nodeId);
    }
    return expired;
  }

  start(pollIntervalMs = 1_000): void {
    if (this.timer) return;
    this.timer = setInterval(() => this.checkAt(Date.now()), pollIntervalMs);
  }

  stop(): void {
    if (!this.timer) return;
    clearInterval(this.timer);
    this.timer = null;
  }
}
