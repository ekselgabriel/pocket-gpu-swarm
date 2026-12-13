# ⚡ pocket-gpu-swarm

**Turn idle phones, tablets, and old laptops in your drawer into one unified local AI GPU cluster—directly in the browser. Zero Python. Zero CUDA. Zero install.**

[![CI](https://github.com/ekselgabriel/pocket-gpu-swarm/actions/workflows/ci.yml/badge.svg)](https://github.com/ekselgabriel/pocket-gpu-swarm/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![WebGPU + WebRTC](https://img.shields.io/badge/runtime-WebGPU%20%2B%20WebRTC-10b981.svg)](#architecture)
[![Node.js >= 20](https://img.shields.io/badge/node-%3E%3D20.0.0-339933.svg)](https://nodejs.org)

<p align="center">
  <img src="https://raw.githubusercontent.com/ekselgabriel/pocket-gpu-swarm/main/assets/demo.svg" alt="pocket-gpu-swarm Living Room Server Rack: Laptop and 3 idle phones running pipeline-parallel LLM inference via WebGPU and WebRTC" width="860" />
</p>

Most distributed LLM clusters (`exo`, `llama.cpp RPC`, `vLLM`) require native C++ builds, CUDA/Metal/Vulkan drivers, and manual IP setup. **`pocket-gpu-swarm`** runs **Pipeline-Parallel Transformer inference directly in standard mobile & desktop browsers** using **WebGPU + WebRTC** — just open a room, scan a QR code on your old phones over the same Wi-Fi, and watch your living room table become a glowing AI server rack.

---

## Key Capabilities

- **Pipeline Parallelism Over Home Wi-Fi**: Splits Transformer layers contiguously across heterogeneous devices (`Node 0` → `Node 1` → `Node 2` → `Tail`). At decode (`seq_len = 1`), each activation hop is only **~3–4 KB in FP16** (or **~1.5–2 KB** with `INT8` Low-Bandwidth Wi-Fi Mode).
- **Zero-Friction QR Onboarding**: Scan a 4-char room QR code from any phone on the same Wi-Fi → auto-profiles WebGPU, enables Screen WakeLock, and joins the pipeline in seconds.
- **Partial HTTP Range + OPFS Caching**: Low-RAM phones (2–4 GB) never download the full model file. Each worker fetches *only* its assigned layer byte ranges (`HTTP 206 Partial Content`) and caches them in browser OPFS.
- **70% Safe VRAM Guardrails**: Weighted contiguous sharding (60% GFLOPS + 40% safe VRAM) enforces a strict 70% VRAM ceiling per device so Chrome Mobile never hits OOM tab crashes.
- **Living Room Server Rack UI**:
  - **Master Telemetry HUD**: Live SVG pipeline topology, combined VRAM, tok/s, Compute vs Wi-Fi latency breakdown, manual layer allocation sliders, and 1-click **"Re-shard & Resume"** failover if a phone drops.
  - **Worker Rack Mode**: Fullscreen high-contrast blade display (`NODE 02` / `L11–L16`) that pulses emerald/amber in sync with `COMPUTING` and `TRANSMITTING` waves.
- **100% Local LAN Data**: Prompts, tokens, and hidden states travel strictly peer-to-peer over LAN WebRTC DataChannels.

---

## 60-Second Quick Start

```bash
git clone https://github.com/ekselgabriel/pocket-gpu-swarm.git
cd pocket-gpu-swarm
npm install
npm run build
npm test
```

### Launch the Living Room Server Rack Dashboard (4-Node Interactive Demo)

```bash
npm run dev
```

Open `http://localhost:5173` to explore the Master HUD, toggle **FP16 / INT8 (-50% BW)**, drag manual layer sliders, test **"Drop 1 Phone"** failover recovery, switch into fullscreen **Worker Rack View**, and send prompts through the live sharded Transformer pipeline!

### Launch the Local LAN Signaling & HTTP Range Model Server

```bash
npm run dev:signaling
```

Prints a scannable ASCII QR code in your terminal and serves local `.gguf` shards via `HTTP 206 Partial Content` at `/models/:filename`.

---

## Architecture

```mermaid
flowchart LR
  subgraph LAN["Local Wi-Fi (100% P2P — 0 KB AI Data to Cloud)"]
    N0["NODE 00 (Laptop Master)\nEmbedding + L00–L10"]
    N1["NODE 01 (Idle Phone)\nL11–L16 + KV-Cache"]
    N2["NODE 02 (Idle Phone)\nL17–L22 + KV-Cache"]
    N3["NODE 03 (Tail Phone)\nL23–L27 + LM Head"]
    N0 -->|"PGSW Binary Frame\nFP16 / INT8"| N1
    N1 -->|"~3 KB/hop"| N2
    N2 -->|"~3 KB/hop"| N3
    N3 -.->|"TOKEN_ID (4B)"| N0
  end
  S["Signaling & Range Proxy"] -.->|"SDP/ICE + HTTP 206 Shards"| N0
```

### Monorepo Layout

| Package / App | Responsibility |
| :--- | :--- |
| [`packages/protocol`](./packages/protocol) | Zero-dependency `PGSW` 24-byte binary tensor frame encoder/decoder, IEEE-754 FP16 & INT8 per-vector quantization, 16 KB SCTP chunking/reassembly (verified on >1 MB payloads), `ControlMessage` validator |
| [`packages/scheduler`](./packages/scheduler) | Model presets (`SmolLM2`, `Qwen2.5`, `Llama-3.2`), WebGPU hardware profiler, Weighted Contiguous Layer Sharding (70% safe VRAM cap), manual override validator, disconnect failover re-sharding |
| [`packages/webrtc-mesh`](./packages/webrtc-mesh) | Ordered binary DataChannel link manager with backpressure, LAN ICE host-candidate prioritization, `<5s` `HeartbeatMonitor` |
| [`packages/webgpu-engine`](./packages/webgpu-engine) | 6 WGSL compute kernels (`rmsnorm`, `rope`, `matmul_fp16`, `matmul_q4_0`, `attention_kvcache`, `swiglu`), GGUF v3 header/range parser + OPFS cache loader, Byte-BPE tokenizer, verifiable `TransformerStageRunner` |
| [`apps/signaling-cli`](./apps/signaling-cli) | Local WebSocket room signaling server, ASCII QR generator, path-traversal-hardened `HTTP 206` model Range server |
| [`apps/web`](./apps/web) | React 19 + Tailwind CSS v4 **Living Room Server Rack** Master HUD & Mobile Worker Display |

---

## Verified Numerical Correctness & Tests

Every commit runs cross-platform CI (**Ubuntu, macOS, Windows** on **Node 20 & 22**) verifying:
- **1-Node vs 3-Node Sharded Numerical Parity**: Exact logit & token match across multi-token Prefill + 4-step Autoregressive Decode with per-node KV-Caches (`< 1e-5` tolerance).
- **1 MB Binary Tensor Chunking**: >60 SCTP 16 KB frames chunked and reassembled with zero byte corruption.
- **70% Safe VRAM Sharding & Failover**: Heterogeneous clusters never exceed per-device safe VRAM caps.
- **Signaling & Range Security**: Cross-room isolation, HTTP `206 Partial Content` byte slicing, and `403` path-traversal rejection.

---

## Documentation

- **[PRD & Milestones (`PRD.md`)](./PRD.md)**
- **[Architecture Guide (`docs/ARCHITECTURE.md`)](./docs/ARCHITECTURE.md)**
- **[Engine & Binary Wire Spec (`docs/ENGINE_SPEC.md`)](./docs/ENGINE_SPEC.md)**
- **[Security Policy (`SECURITY.md`)](./SECURITY.md)**
- **[Engineering Guardrails (`AGENTS.md`)](./AGENTS.md)**

---

## License

MIT © 2026 [ekselgabriel](https://github.com/ekselgabriel)
