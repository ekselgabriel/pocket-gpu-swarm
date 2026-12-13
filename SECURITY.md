# Security Policy

## Privacy & Security Guarantees

1. **100% Local LAN AI Data**: Prompts, tokens, and hidden-state activation tensors travel directly peer-to-peer over WebRTC DataChannels on your Wi-Fi network.
2. **Strict Signaling Room Isolation**: The WebSocket signaling server rejects any `SIGNAL` message where the sender is not a verified member of the target room.
3. **Path Traversal Protection**: `/models/:filename` on the local Range proxy strictly validates single-segment filenames and blocks `..`, `/`, `\`, and null bytes with HTTP `403`.
4. **Binary Frame DoS Protection**: `TensorFrameReassembler` validates the `PGSW` magic header, rejects `totalChunks === 0` or `> 16384`, bounds concurrent incomplete frames, and verifies exact unpacked byte counts.
5. **Browser OOM Guardrails**: Weighted sharding strictly enforces a 70% safe VRAM cap per device to prevent browser crashes on low-RAM mobile hardware.

## Reporting Vulnerabilities

Please report security issues privately via GitHub's **Security Advisories** tab rather than opening a public issue.
