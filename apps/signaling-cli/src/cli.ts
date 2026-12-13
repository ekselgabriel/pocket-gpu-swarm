#!/usr/bin/env node
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import QRCode from "qrcode";
import { startSignalingServer } from "./server.js";

function detectLanIp(): string {
  const ifaces = os.networkInterfaces();
  for (const entries of Object.values(ifaces)) {
    if (!entries) continue;
    for (const info of entries) {
      if (info.family === "IPv4" && !info.internal) {
        return info.address;
      }
    }
  }
  return "127.0.0.1";
}

async function main(): Promise<void> {
  const portArgIdx = process.argv.indexOf("--port");
  const port = portArgIdx >= 0 ? Number(process.argv[portArgIdx + 1]) || 8787 : 8787;

  const modelsArgIdx = process.argv.indexOf("--models");
  const modelsDir =
    modelsArgIdx >= 0 && process.argv[modelsArgIdx + 1]
      ? path.resolve(process.argv[modelsArgIdx + 1]!)
      : path.resolve("models");

  const __dirname = path.dirname(fileURLToPath(import.meta.url));
  const webDistDir = path.resolve(__dirname, "..", "..", "web", "dist");

  const running = await startSignalingServer({
    port,
    host: "0.0.0.0",
    modelsDir,
    webDistDir,
  });

  const lanIp = detectLanIp();
  const lanUrl = `http://${lanIp}:${running.port}`;
  const qrAscii = await QRCode.toString(lanUrl, { type: "terminal", small: true });

  console.log("\n  POCKET-GPU-SWARM — Local LAN Signaling & Model Proxy");
  console.log("  ─────────────────────────────────────────────────────");
  console.log(`  Local Dashboard : http://localhost:${running.port}`);
  console.log(`  LAN Worker URL  : ${lanUrl}`);
  console.log(`  WebSocket       : ws://${lanIp}:${running.port}`);
  console.log(`  Model Range Dir : ${modelsDir}`);
  console.log("\n  Scan with idle phones on the same Wi-Fi:\n");
  console.log(qrAscii);
  console.log("  Note: Browsers require HTTPS for navigator.gpu on non-localhost LAN IPs.");
  console.log("  Use the hosted HTTPS frontend (Mode A) or a local TLS proxy for mobile WebGPU.\n");
}

main().catch((err) => {
  console.error("Failed to start pocket-gpu-swarm signaling CLI:", err);
  process.exit(1);
});
