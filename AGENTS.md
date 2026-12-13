# Engineering Guardrails (`AGENTS.md`)

1. **Strict Separation of Concerns**: Keep WebGPU/compute kernels inside `packages/webgpu-engine`, WebRTC transport inside `packages/webrtc-mesh`, sharding logic inside `packages/scheduler`, wire protocol inside `packages/protocol`, and UI inside `apps/web`. Never mix WGSL shaders into React components.
2. **Explicit Memory Safety**: Respect the 70% safe VRAM cap per node, pre-allocate per-layer KV-Caches, and call `.destroy()` on temporary/staging `GPUBuffer`s to prevent mobile browser tab crashes.
3. **Verifiable Numerical Parity**: Any change to Transformer math, RoPE offsets, KV-Cache indexing, or wire serialization must preserve the `1-node full model === 3-node sharded pipeline` unit test in `packages/webgpu-engine/test/engine.test.ts`.
4. **Honest Demo Labeling**: Interactive browser simulation mode must always be explicitly labeled (`DEMO SIMULATION MODE`) while still executing real `@pgsw/webgpu-engine` forward passes and `@pgsw/protocol` binary framing.
5. **Security**: Never relax path-traversal guards in `apps/signaling-cli` (`/models/:filename`) or cross-room signal isolation on the WebSocket signaling server.
