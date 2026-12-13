# Engine & Binary Wire Specification

## 1. PGSW Binary Tensor Frame (24-Byte Header)

All multi-byte header fields are encoded big-endian; raw payload floats/scales are little-endian:

| Offset | Type | Field | Description |
| :--- | :--- | :--- | :--- |
| `0..3` | `uint32` | `magic` | Fixed `0x50475357` (`"PGSW"`) |
| `4..7` | `uint32` | `requestId` | Inference request identifier |
| `8..11` | `uint32` | `sequenceStep` | Token position / decode step |
| `12..13` | `uint16` | `seqLen` | Number of tokens (`>1` prefill, `1` decode) |
| `14..15` | `uint16` | `hiddenDim` | Model hidden dimension |
| `16` | `uint8` | `dtype` | `0 = FP16`, `1 = INT8_SCALED`, `2 = FP32` |
| `17` | `uint8` | `flags` | Bit 0: `IS_PREFILL`, Bit 1: `IS_FINAL_CHUNK` |
| `18..19` | `uint16` | `chunkIndex` | Zero-based chunk index |
| `20..21` | `uint16` | `totalChunks` | Total chunks (`1..16384`) |
| `22..23` | `uint16` | `reserved` | `0` |
| `24..N` | `bytes` | `payload` | Chunked activation tensor bytes |

## 2. Wire Quantization Modes

- **`FP16` (`dtype = 0`)**: IEEE-754 half-precision (`2 * seqLen * hiddenDim` bytes). For `hiddenDim = 2048` at decode (`seqLen = 1`), payload is **4,096 bytes** (fits in a single WebRTC SCTP message!).
- **`INT8_SCALED` (`dtype = 1`, Low-Bandwidth Wi-Fi Mode)**: Per-vector symmetric quantization storing 1 FP32 scale (`4 bytes`) + `hiddenDim` signed `int8` values per token vector (`(4 + hiddenDim) * seqLen` bytes — **~50% smaller** than FP16).

## 3. WGSL Compute Kernels (`packages/webgpu-engine/src/shaders.ts`)

1. `rmsnorm` — Root Mean Square Layer Normalization
2. `rope` — Rotary Position Embedding with absolute sequence position `pos`
3. `matmul_fp16` — Dense projection matrix multiplication
4. `matmul_q4_0` — Block-wise 4-bit quantized (`Q4_0`, 32 weights/block) matrix-vector multiplication
5. `attention_kvcache` — Grouped-Query Causal Self-Attention reading pre-allocated per-layer KV-Cache
6. `swiglu` — SiLU-gated FFN activation (`silu(gate) * up`)
