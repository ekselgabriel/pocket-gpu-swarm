import type { SwarmNodeProfile } from "./sharding.js";

interface WebGpuNavigatorLike {
  gpu?: {
    requestAdapter(): Promise<{
      info?: { description?: string; architecture?: string; vendor?: string };
      limits?: { maxBufferSize?: number; maxStorageBufferBindingSize?: number };
      requestDevice(): Promise<{
        limits?: { maxBufferSize?: number };
        destroy?: () => void;
      }>;
    } | null>;
  };
  deviceMemory?: number;
  userAgent?: string;
}

function guessDeviceName(ua: string, gpuName: string): string {
  if (/Pixel\s+\d+/i.test(ua)) {
    const m = /Pixel\s+\d+[a-zA-Z\s]*/i.exec(ua);
    return `${m![0].trim()} (${gpuName})`;
  }
  if (/SM-[A-Z0-9]+/i.test(ua)) {
    const m = /SM-[A-Z0-9]+/i.exec(ua);
    return `Galaxy ${m![0]} (${gpuName})`;
  }
  if (/iPhone/i.test(ua)) return `iPhone (${gpuName})`;
  if (/iPad/i.test(ua)) return `iPad (${gpuName})`;
  if (/Macintosh/i.test(ua)) return `Mac (${gpuName})`;
  if (/Windows/i.test(ua)) return `Windows PC (${gpuName})`;
  if (/Android/i.test(ua)) return `Android (${gpuName})`;
  if (/Linux/i.test(ua)) return `Linux (${gpuName})`;
  return `Browser Node (${gpuName})`;
}

function runCpuFallbackBenchmark(durationMs = 60): number {
  const n = 48;
  const a = new Float32Array(n * n).fill(1.001);
  const b = new Float32Array(n * n).fill(0.999);
  const c = new Float32Array(n * n);
  const start = performance.now();
  let iters = 0;

  while (performance.now() - start < durationMs) {
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        let sum = 0;
        for (let k = 0; k < n; k++) {
          sum += a[i * n + k]! * b[k * n + j]!;
        }
        c[i * n + j] = sum;
      }
    }
    iters += 1;
  }

  const elapsedSec = Math.max(0.001, (performance.now() - start) / 1000);
  const ops = iters * 2 * n * n * n;
  return Math.max(15, Math.round(ops / elapsedSec / 1e6)); // scaled score
}

export async function profileLocalDevice(
  nodeId: string,
  isCoordinator = false,
): Promise<SwarmNodeProfile> {
  const nav = (typeof navigator !== "undefined"
    ? (navigator as unknown as WebGpuNavigatorLike)
    : {}) as WebGpuNavigatorLike;

  const ua = nav.userAgent ?? "";
  const sysMemGB = typeof nav.deviceMemory === "number" ? nav.deviceMemory : 4;

  let hasWebGPU = false;
  let gpuName = "CPU/WASM Fallback";
  let vramBudgetMB = Math.min(2048, Math.round(sysMemGB * 512));
  let gflops = 90;

  if (nav.gpu) {
    try {
      const adapter = await nav.gpu.requestAdapter();
      if (adapter) {
        hasWebGPU = true;
        const info = adapter.info;
        gpuName =
          info?.description ||
          [info?.vendor, info?.architecture].filter(Boolean).join(" ") ||
          "WebGPU Adapter";

        const maxBufBytes =
          adapter.limits?.maxBufferSize ?? 256 * 1024 * 1024;
        const maxBufMB = Math.floor(maxBufBytes / (1024 * 1024));
        vramBudgetMB = Math.max(512, Math.min(8192, Math.max(maxBufMB, sysMemGB * 512)));

        const device = await adapter.requestDevice();
        device.destroy?.();

        const bench = runCpuFallbackBenchmark(60);
        gflops = Math.max(180, Math.min(4500, bench * 4));
      }
    } catch {
      hasWebGPU = false;
    }
  } else {
    gflops = runCpuFallbackBenchmark(40);
  }

  return {
    nodeId,
    deviceName: guessDeviceName(ua, gpuName),
    gpuName,
    vramBudgetMB,
    gflops,
    hasWebGPU,
    isCoordinator,
  };
}
