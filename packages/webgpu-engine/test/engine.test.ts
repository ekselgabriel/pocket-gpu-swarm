import test from "node:test";
import assert from "node:assert/strict";
import { TensorDType, encodeTensorToFrames, TensorFrameReassembler } from "@pgsw/protocol";
import {
  WGSL_SHADERS,
  createTinyTestModel,
  TransformerStageRunner,
  sampleNextToken,
  ByteBpeTokenizer,
  buildMinimalGgufBuffer,
  parseGgufHeader,
  computeLayerByteRanges,
  WebGpuComputeBackend,
  type GpuDeviceLike,
} from "../src/index.js";

test("WGSL shader catalog exports all 6 core compute kernels", () => {
  const required = [
    "rmsnorm",
    "rope",
    "matmul_fp16",
    "matmul_q4_0",
    "attention_kvcache",
    "swiglu",
  ] as const;

  for (const key of required) {
    const src = WGSL_SHADERS[key];
    assert.ok(typeof src === "string" && src.length > 80, `Missing shader ${key}`);
    assert.match(src, /@compute/);
    assert.match(src, /@workgroup_size/);
  }
});

test("Numerical Parity: 3-node sharded pipeline matches 1-node full model on prefill + decode", () => {
  const model = createTinyTestModel({
    vocabSize: 64,
    hiddenDim: 32,
    intermediateDim: 64,
    numLayers: 6,
    numHeads: 4,
    numKvHeads: 2,
    maxSeqLen: 32,
    seed: 1337,
  });

  const promptTokens = [1, 14, 7, 29, 5];

  // 1-Node Full Execution
  const singleNode = new TransformerStageRunner(model, {
    layerStart: 0,
    layerEnd: 5,
    hasEmbedding: true,
    hasLmHead: true,
  });

  // 3-Node Sharded Pipeline (Node 0: L0..1, Node 1: L2..3, Node 2: L4..5)
  const node0 = new TransformerStageRunner(model, {
    layerStart: 0,
    layerEnd: 1,
    hasEmbedding: true,
    hasLmHead: false,
  });
  const node1 = new TransformerStageRunner(model, {
    layerStart: 2,
    layerEnd: 3,
    hasEmbedding: false,
    hasLmHead: false,
  });
  const node2 = new TransformerStageRunner(model, {
    layerStart: 4,
    layerEnd: 5,
    hasEmbedding: false,
    hasLmHead: true,
  });

  const wireRelay = (
    data: Float32Array,
    seqLen: number,
    step: number,
    isPrefill: boolean,
  ): Float32Array => {
    const frames = encodeTensorToFrames({
      requestId: 1,
      sequenceStep: step,
      seqLen,
      hiddenDim: model.config.hiddenDim,
      dtype: TensorDType.FP32,
      isPrefill,
      data,
    });
    const r = new TensorFrameReassembler();
    let out: Float32Array | null = null;
    for (const f of frames) {
      const done = r.push(f);
      if (done) out = done.data;
    }
    assert.ok(out);
    return out;
  };

  // Prefill phase
  const singlePrefillLogits = singleNode.forwardTokens(promptTokens, 0);

  const h0 = node0.forwardTokens(promptTokens, 0);
  const h1 = node1.forwardHidden(wireRelay(h0, promptTokens.length, 0, true), promptTokens.length, 0);
  const shardedPrefillLogits = node2.forwardHidden(
    wireRelay(h1, promptTokens.length, 0, true),
    promptTokens.length,
    0,
  );

  assert.equal(singlePrefillLogits.length, model.config.vocabSize);
  assert.equal(shardedPrefillLogits.length, model.config.vocabSize);

  for (let i = 0; i < singlePrefillLogits.length; i++) {
    const diff = Math.abs(singlePrefillLogits[i]! - shardedPrefillLogits[i]!);
    assert.ok(diff < 1e-5, `Prefill logit mismatch at ${i}: ${diff}`);
  }

  // Autoregressive decode for 4 steps using per-node KV-Cache
  let nextToken = sampleNextToken(singlePrefillLogits, { temperature: 0 });
  let pos = promptTokens.length;

  for (let step = 0; step < 4; step++) {
    const sLogits = singleNode.forwardTokens([nextToken], pos);

    const n0 = node0.forwardTokens([nextToken], pos);
    const n1 = node1.forwardHidden(wireRelay(n0, 1, pos, false), 1, pos);
    const pLogits = node2.forwardHidden(wireRelay(n1, 1, pos, false), 1, pos);

    for (let i = 0; i < sLogits.length; i++) {
      const diff = Math.abs(sLogits[i]! - pLogits[i]!);
      assert.ok(diff < 1e-5, `Decode step ${step} logit mismatch at ${i}: ${diff}`);
    }

    const tokSingle = sampleNextToken(sLogits, { temperature: 0 });
    const tokSharded = sampleNextToken(pLogits, { temperature: 0 });
    assert.equal(tokSharded, tokSingle);

    nextToken = tokSingle;
    pos += 1;
  }
});

test("GGUF header parser extracts tensor byte offsets for partial HTTP Range shard loading", () => {
  const buf = buildMinimalGgufBuffer([
    { name: "token_embd.weight", dims: [32, 64], byteLength: 4096 },
    { name: "blk.0.attn_q.weight", dims: [32, 32], byteLength: 2048 },
    { name: "blk.1.attn_q.weight", dims: [32, 32], byteLength: 2048 },
    { name: "blk.2.attn_q.weight", dims: [32, 32], byteLength: 2048 },
    { name: "output.weight", dims: [32, 64], byteLength: 4096 },
  ]);

  const parsed = parseGgufHeader(buf);
  assert.equal(parsed.version, 3);
  assert.equal(parsed.tensors.length, 5);

  // Worker assigned layers 1..2 should ONLY request blk.1 & blk.2 byte ranges!
  const ranges = computeLayerByteRanges(parsed, {
    layerStart: 1,
    layerEnd: 2,
    includeEmbedding: false,
    includeLmHead: false,
  });

  assert.equal(ranges.length, 2);
  assert.deepEqual(
    ranges.map((r) => r.name),
    ["blk.1.attn_q.weight", "blk.2.attn_q.weight"],
  );
  assert.ok(ranges[0]!.start >= parsed.tensorDataOffset);
  assert.equal(ranges[0]!.end - ranges[0]!.start + 1, 2048);
});

test("ByteBpeTokenizer encodes and decodes UTF-8 text cleanly", () => {
  const tok = new ByteBpeTokenizer();
  const ids = tok.encode("Hello GPU Swarm!");
  assert.ok(ids.length > 0);
  assert.equal(tok.decode(ids), "Hello GPU Swarm!");
});

test("WebGpuComputeBackend destroys 100% of temporary GPUBuffers after compute dispatch (zero VRAM leak)", async () => {
  const mockDevice: GpuDeviceLike = {
    createShaderModule: () => ({}),
    createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
    createBuffer: ({ size }) => ({
      destroy() {},
      async mapAsync() {},
      getMappedRange: () => new ArrayBuffer(size),
      unmap() {},
    }),
    createBindGroup: () => ({}),
    createCommandEncoder: () => ({
      beginComputePass: () => ({
        setPipeline() {},
        setBindGroup() {},
        dispatchWorkgroups() {},
        end() {},
      }),
      copyBufferToBuffer() {},
      finish: () => ({}),
    }),
    queue: {
      writeBuffer() {},
      submit() {},
    },
  };

  const backend = new WebGpuComputeBackend(mockDevice);
  const out = await backend.dispatchSwiGlu(new Float32Array([1, 2, 3, 4]), new Float32Array([1, 1, 1, 1]));
  assert.equal(out.length, 4);

  const stats = backend.getBufferLifecycleStats();
  assert.equal(stats.created, 5);
  assert.equal(stats.destroyed, 5);
  assert.equal(stats.leaked, 0);
});
