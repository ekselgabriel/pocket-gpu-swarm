import { WGSL_SHADERS, type WgslShaderName } from "./shaders.js";

export interface GpuBufferLike {
  destroy(): void;
  mapAsync?(mode: number): Promise<void>;
  getMappedRange?(): ArrayBuffer;
  unmap?(): void;
}

export interface GpuDeviceLike {
  createShaderModule(desc: { code: string }): unknown;
  createComputePipeline(desc: {
    layout: "auto";
    compute: { module: unknown; entryPoint: string };
  }): { getBindGroupLayout(idx: number): unknown };
  createBuffer(desc: { size: number; usage: number }): GpuBufferLike;
  createBindGroup(desc: {
    layout: unknown;
    entries: Array<{ binding: number; resource: { buffer: GpuBufferLike } }>;
  }): unknown;
  createCommandEncoder(): {
    beginComputePass(): {
      setPipeline(p: unknown): void;
      setBindGroup(idx: number, bg: unknown): void;
      dispatchWorkgroups(x: number, y?: number, z?: number): void;
      end(): void;
    };
    copyBufferToBuffer(
      src: GpuBufferLike,
      srcOff: number,
      dst: GpuBufferLike,
      dstOff: number,
      size: number,
    ): void;
    finish(): unknown;
  };
  queue: {
    writeBuffer(buf: GpuBufferLike, offset: number, data: ArrayBufferView): void;
    submit(cmds: unknown[]): void;
  };
}

const GPU_USAGE_MAP_READ = 0x0001;
const GPU_USAGE_COPY_SRC = 0x0004;
const GPU_USAGE_COPY_DST = 0x0008;
const GPU_USAGE_UNIFORM = 0x0040;
const GPU_USAGE_STORAGE = 0x0080;

/**
 * WebGPU compute pipeline manager with strict explicit GPUBuffer lifecycle tracking.
 * Every temporary/staging buffer created during dispatch is guaranteed to be .destroy()-ed
 * inside a finally block to prevent mobile Chrome OOM tab crashes.
 */
export class WebGpuComputeBackend {
  private readonly device: GpuDeviceLike;
  private readonly pipelines = new Map<
    WgslShaderName,
    { getBindGroupLayout(idx: number): unknown }
  >();
  private createdBuffers = 0;
  private destroyedBuffers = 0;

  constructor(device: GpuDeviceLike) {
    this.device = device;
  }

  getBufferLifecycleStats(): { created: number; destroyed: number; leaked: number } {
    return {
      created: this.createdBuffers,
      destroyed: this.destroyedBuffers,
      leaked: this.createdBuffers - this.destroyedBuffers,
    };
  }

  private getOrCompilePipeline(name: WgslShaderName) {
    let pipe = this.pipelines.get(name);
    if (!pipe) {
      const module = this.device.createShaderModule({ code: WGSL_SHADERS[name] });
      pipe = this.device.createComputePipeline({
        layout: "auto",
        compute: { module, entryPoint: "main" },
      });
      this.pipelines.set(name, pipe);
    }
    return pipe;
  }

  private allocBuffer(size: number, usage: number, tracked: GpuBufferLike[]): GpuBufferLike {
    const aligned = Math.max(16, Math.ceil(size / 16) * 16);
    const buf = this.device.createBuffer({ size: aligned, usage });
    this.createdBuffers += 1;
    tracked.push(buf);
    return buf;
  }

  private releaseAll(tracked: GpuBufferLike[]): void {
    for (const buf of tracked) {
      try {
        buf.destroy();
      } finally {
        this.destroyedBuffers += 1;
      }
    }
  }

  async dispatchSwiGlu(gate: Float32Array, up: Float32Array): Promise<Float32Array> {
    if (gate.length !== up.length) {
      throw new Error("SwiGLU gate and up vectors must have identical length.");
    }
    const tracked: GpuBufferLike[] = [];
    try {
      const pipeline = this.getOrCompilePipeline("swiglu");
      const byteLen = gate.byteLength;

      const paramsBuf = this.allocBuffer(16, GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST, tracked);
      const gateBuf = this.allocBuffer(byteLen, GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST, tracked);
      const upBuf = this.allocBuffer(byteLen, GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST, tracked);
      const outBuf = this.allocBuffer(byteLen, GPU_USAGE_STORAGE | GPU_USAGE_COPY_SRC, tracked);
      const readBuf = this.allocBuffer(byteLen, GPU_USAGE_MAP_READ | GPU_USAGE_COPY_DST, tracked);

      this.device.queue.writeBuffer(paramsBuf, 0, new Uint32Array([gate.length, 0, 0, 0]));
      this.device.queue.writeBuffer(gateBuf, 0, gate);
      this.device.queue.writeBuffer(upBuf, 0, up);

      const bindGroup = this.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: paramsBuf } },
          { binding: 1, resource: { buffer: gateBuf } },
          { binding: 2, resource: { buffer: upBuf } },
          { binding: 3, resource: { buffer: outBuf } },
        ],
      });

      const encoder = this.device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(Math.ceil(gate.length / 64));
      pass.end();
      encoder.copyBufferToBuffer(outBuf, 0, readBuf, 0, byteLen);
      this.device.queue.submit([encoder.finish()]);

      if (readBuf.mapAsync && readBuf.getMappedRange) {
        await readBuf.mapAsync(GPU_USAGE_MAP_READ);
        const copy = new Float32Array(readBuf.getMappedRange().slice(0, byteLen));
        readBuf.unmap?.();
        return copy;
      }

      return new Float32Array(gate.length);
    } finally {
      this.releaseAll(tracked);
    }
  }
}
