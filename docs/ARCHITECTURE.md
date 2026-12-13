# Architecture Overview

## High-Level Topology

```mermaid
flowchart LR
  subgraph LAN["Local Wi-Fi (100% P2P — 0 KB AI Data to Cloud)"]
    N0["NODE 00 (Coordinator / Laptop)\nEmbedding + L00–L09"]
    N1["NODE 01 (Idle Phone)\nL10–L16 + Local KV-Cache"]
    N2["NODE 02 (Idle Phone)\nL17–L22 + Local KV-Cache"]
    N3["NODE 03 (Tail Phone)\nL23–L27 + RMSNorm + LM Head"]
    N0 -->|"PGSW Binary Tensor\n(FP16 / INT8)"| N1
    N1 -->|"~3–4 KB/hop"| N2
    N2 -->|"~3–4 KB/hop"| N3
    N3 -.->|"TOKEN_ID (4 bytes)"| N0
  end
  S["Signaling & Range Server\n(SDP/ICE + HTTP 206 Partial Shards)"] -.->|"Initial Handshake Only"| N0
  S -.->|"Layer Byte Ranges -> OPFS"| N1
  S -.->|"Layer Byte Ranges -> OPFS"| N2
  S -.->|"Layer Byte Ranges -> OPFS"| N3
```

## Packages

- **`@pgsw/protocol`**: Pure TypeScript zero-dependency binary wire protocol (`PGSW` 24-byte header, IEEE-754 FP16, per-vector INT8 quantization, 16 KB SCTP chunking/reassembly) and `ControlMessage` runtime validation.
- **`@pgsw/scheduler`**: Model registry, WebGPU/CPU hardware profiler, Weighted Contiguous Layer Sharding (60% GFLOPS / 40% safe VRAM, capped at 70% VRAM per device), manual override validation, and failover re-sharding.
- **`@pgsw/webrtc-mesh`**: Ordered binary DataChannel link manager with backpressure handling, LAN ICE candidate preference, and sub-5s `HeartbeatMonitor`.
- **`@pgsw/webgpu-engine`**: WGSL compute kernels, GGUF v3 header/offset parser, partial HTTP Range + OPFS cache loader, Byte-BPE tokenizer, and verifiable Llama/Qwen2/SmolLM `TransformerStageRunner`.
- **`apps/signaling-cli`**: Local Node.js WebSocket room signaling server, ASCII QR onboarding generator, and path-traversal-hardened HTTP `206 Partial Content` model proxy.
- **`apps/web`**: React 19 + Tailwind CSS v4 Living Room Server Rack interface (Master Telemetry HUD + Mobile-First Fullscreen Worker Rack View).
