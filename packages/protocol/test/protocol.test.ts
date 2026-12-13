import test from "node:test";
import assert from "node:assert/strict";
import {
  PGSW_MAGIC,
  TENSOR_HEADER_BYTES,
  TensorDType,
  TensorFlags,
  encodeTensorToFrames,
  TensorFrameReassembler,
  float32ToFloat16Array,
  float16ToFloat32Array,
  quantizeInt8Scaled,
  dequantizeInt8Scaled,
  parseControlMessage,
  parseTensorHeader,
} from "../src/index.js";

test("FP16 conversion round-trips Float32 activations accurately", () => {
  const input = new Float32Array([-3.5, -0.001, 0, 0.25, 1.0, 42.125, 128.5]);
  const fp16 = float32ToFloat16Array(input);
  assert.equal(fp16.length, input.length);
  const back = float16ToFloat32Array(fp16);

  for (let i = 0; i < input.length; i++) {
    const diff = Math.abs(back[i]! - input[i]!);
    assert.ok(diff <= 0.05, `index ${i}: ${back[i]} vs ${input[i]}`);
  }
});

test("INT8 per-vector quantization halves payload size while preserving accuracy", () => {
  const seqLen = 2;
  const hiddenDim = 64;
  const input = new Float32Array(seqLen * hiddenDim);
  for (let i = 0; i < input.length; i++) {
    input[i] = Math.sin(i * 0.37) * 2.5;
  }

  const packed = quantizeInt8Scaled(input, seqLen, hiddenDim);
  // 4 bytes FP32 scale per vector + hiddenDim int8 bytes per vector
  assert.equal(packed.byteLength, seqLen * (4 + hiddenDim));

  const restored = dequantizeInt8Scaled(packed, seqLen, hiddenDim);
  assert.equal(restored.length, input.length);
  for (let i = 0; i < input.length; i++) {
    assert.ok(Math.abs(restored[i]! - input[i]!) < 0.03);
  }
});

test("Binary Tensor Frame chunks and reassembles >1 MB payload across 16KB frames with zero byte corruption", () => {
  // 1.05 MB FP32 tensor (seqLen=256, hiddenDim=1024 -> 262,144 floats -> 1,048,576 bytes)
  const seqLen = 256;
  const hiddenDim = 1024;
  const data = new Float32Array(seqLen * hiddenDim);
  for (let i = 0; i < data.length; i++) {
    data[i] = ((i % 997) - 498) * 0.01;
  }

  const frames = encodeTensorToFrames({
    requestId: 77,
    sequenceStep: 0,
    seqLen,
    hiddenDim,
    dtype: TensorDType.FP32,
    isPrefill: true,
    data,
    maxChunkPayloadBytes: 16 * 1024 - TENSOR_HEADER_BYTES,
  });

  assert.ok(frames.length > 60, `Expected >60 chunks for 1MB payload, got ${frames.length}`);

  // Verify 24-byte header magic & flags
  const firstHdr = parseTensorHeader(frames[0]!);
  assert.equal(firstHdr.magic, PGSW_MAGIC);
  assert.equal(firstHdr.requestId, 77);
  assert.equal(firstHdr.seqLen, seqLen);
  assert.equal(firstHdr.hiddenDim, hiddenDim);
  assert.equal((firstHdr.flags & TensorFlags.IS_PREFILL) !== 0, true);
  assert.equal(firstHdr.chunkIndex, 0);
  assert.equal(firstHdr.totalChunks, frames.length);

  const reassembler = new TensorFrameReassembler();
  let completed = null;
  for (const frame of frames) {
    assert.ok(frame.byteLength <= 16 * 1024);
    const maybe = reassembler.push(frame);
    if (maybe) completed = maybe;
  }

  assert.ok(completed, "Reassembler must emit completed tensor");
  assert.equal(completed.requestId, 77);
  assert.equal(completed.isPrefill, true);
  assert.equal(completed.data.length, data.length);
  for (let i = 0; i < data.length; i++) {
    assert.equal(completed.data[i], data[i], `Byte mismatch at index ${i}`);
  }
});

test("parseTensorHeader rejects invalid magic bytes, truncated headers, and zero dimensions", () => {
  assert.throws(() => parseTensorHeader(new Uint8Array(10)), /truncated|header/i);
  const badMagic = new Uint8Array(24);
  badMagic[0] = 0xde;
  assert.throws(() => parseTensorHeader(badMagic), /magic/i);

  // Valid magic + totalChunks=1, but seqLen=0 or hiddenDim=0 must be rejected
  const zeroDim = new Uint8Array(24);
  const v = new DataView(zeroDim.buffer);
  v.setUint32(0, PGSW_MAGIC, false);
  v.setUint16(12, 0, false); // seqLen = 0
  v.setUint16(14, 64, false);
  v.setUint8(16, TensorDType.FP16);
  v.setUint16(20, 1, false);
  assert.throws(() => parseTensorHeader(zeroDim), /dimension|seqLen|invalid/i);
});

test("parseControlMessage validates well-formed messages and rejects malformed JSON", () => {
  const hello = parseControlMessage(
    JSON.stringify({
      type: "HELLO",
      nodeId: "node-1",
      deviceName: "Pixel 6",
      gpuName: "Mali-G78",
      vramBudgetMB: 1536,
      gflops: 420,
      hasWebGPU: true,
    }),
  );
  assert.equal(hello.type, "HELLO");
  assert.equal(hello.vramBudgetMB, 1536);

  assert.throws(() => parseControlMessage("{bad json"), /invalid|json/i);
  assert.throws(() => parseControlMessage(JSON.stringify({ type: "UNKNOWN_OP" })), /unknown|invalid/i);
});
