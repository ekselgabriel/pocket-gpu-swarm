import fs from "node:fs";
import path from "node:path";
import { buildMinimalGgufBuffer } from "../packages/webgpu-engine/dist/gguf.js";

const outPath = path.resolve(process.argv[2] ?? "tiny-test-model.gguf");
const buf = buildMinimalGgufBuffer([
  { name: "token_embd.weight", dims: [32, 64], byteLength: 8192 },
  { name: "blk.0.attn_q.weight", dims: [32, 32], byteLength: 4096 },
  { name: "blk.1.attn_q.weight", dims: [32, 32], byteLength: 4096 },
  { name: "blk.2.attn_q.weight", dims: [32, 32], byteLength: 4096 },
  { name: "blk.3.attn_q.weight", dims: [32, 32], byteLength: 4096 },
  { name: "blk.4.attn_q.weight", dims: [32, 32], byteLength: 4096 },
  { name: "blk.5.attn_q.weight", dims: [32, 32], byteLength: 4096 },
  { name: "output.weight", dims: [32, 64], byteLength: 8192 },
]);

fs.writeFileSync(outPath, buf);
console.log(`Generated deterministic tiny test GGUF model (${buf.byteLength} bytes) -> ${outPath}`);
