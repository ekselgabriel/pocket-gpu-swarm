# PRD: `pocket-gpu-swarm`

> **Turn idle phones, tablets, and old laptops in your drawer into one unified local AI GPU cluster—directly in the browser. Zero Python. Zero CUDA. Zero install.**

## 1. Product Vision
Millions of people have old Android phones, tablets, and low-spec laptops sitting in drawers because each individual device lacks the RAM/VRAM to run modern LLMs locally. Existing distributed inference tools (`exo`, `llama.cpp RPC`, `vLLM`) require native C++ compilation, CUDA/Metal/Vulkan drivers, and manual network setup.

`pocket-gpu-swarm` runs distributed **Pipeline-Parallel LLM inference** directly inside standard web browsers using **WebGPU + WebRTC**. Open a room on your main laptop, scan the QR code on idle phones over the same Wi-Fi, and combine them into one peer-to-peer **"Living Room Server Rack"**.

## 2. Core Technical Architecture
- **Pipeline Parallelism (Layer Sharding)**: Transformer blocks are split contiguously across nodes (`Node 0` = Embedding + early layers; middle nodes = layer blocks + local KV-Cache; `Tail` = final layers + RMSNorm + LM Head + sampling). At decode (`seq_len = 1`), activation payloads are ~3–4 KB/hop in FP16 (~1.5–2 KB in INT8 Low-Bandwidth mode).
- **Partial Model Loading (HTTP Range + OPFS)**: Workers fetch only byte ranges for their assigned layers via `Range: bytes=start-end` and persist them in browser OPFS (Origin Private File System).
- **Heterogeneous Weighted Sharding**: Profiles each device's WebGPU adapter & safe VRAM budget, enforcing a strict **70% safe VRAM ceiling** to prevent Chrome Mobile OOM crashes.
- **100% Local LAN Data**: Prompts, tokens, and activation tensors flow strictly over LAN WebRTC DataChannels (`typ host` candidates).

## 3. Binary Wire Protocol (`PGSW`)
- **24-byte Header**: Magic `0x50475357` (`"PGSW"`), `requestId`, `sequenceStep`, `seqLen`, `hiddenDim`, `dtype` (`0=FP16`, `1=INT8_SCALED`, `2=FP32`), `flags` (`isPrefill`, `isFinalChunk`), `chunkIndex`, `totalChunks`, `reserved`.
- **16 KB SCTP Chunking**: Automatically splits & reassembles payloads > 16 KB (verified on 1 MB+ frames with zero byte corruption).

## 4. Implementation Status
- [x] **Milestone 0**: Monorepo (`@pgsw/protocol`, `@pgsw/scheduler`, `@pgsw/webrtc-mesh`, `@pgsw/webgpu-engine`, `apps/signaling-cli`, `apps/web`), WebSocket room signaling, HTTP 206 Range model server, 1 MB chunked binary framing verified.
- [x] **Milestone 1**: WebGPU hardware profiler, Weighted Contiguous Layer Sharding (70% safe cap + manual sliders + disconnect failover), Master HUD + Worker Rack Display with WakeLock & Battery telemetry.
- [x] **Milestone 2**: WGSL compute kernel suite (`rmsnorm`, `rope`, `matmul_fp16`, `matmul_q4_0`, `attention_kvcache`, `swiglu`), GGUF v3 header & partial layer byte-range parser + OPFS cache adapter, Byte-BPE tokenizer.
- [x] **Milestone 3**: Verified 1-node vs 3-node sharded Transformer numerical parity on prefill + multi-step decode with KV-Cache, FP16/INT8 wire toggle, abort handling, and <5s heartbeat timeout recovery.
- [x] **Milestone 4**: Production build, 4-node interactive demo mode, cross-platform CI, and documentation.
