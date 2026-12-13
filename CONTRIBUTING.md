# Contributing to `pocket-gpu-swarm`

We welcome contributions across WebGPU shaders, WebRTC mesh reliability, GGUF quantization support, and the Living Room Server Rack UI!

## Local Setup

```bash
git clone https://github.com/ekselgabriel/pocket-gpu-swarm.git
cd pocket-gpu-swarm
npm install
npm run build
npm run typecheck
npm test
```

## Pull Request Checklist

1. Follow `AGENTS.md` modular boundaries (keep WGSL out of React components).
2. Add unit tests for any protocol, sharding, mesh, signaling, or transformer engine changes.
3. Ensure the `1-node vs 3-node` numerical parity test stays green.
4. Run `npm run typecheck && npm run build && npm test` before opening a PR.
