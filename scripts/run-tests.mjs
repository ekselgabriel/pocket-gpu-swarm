import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const roots = [
  "packages/protocol",
  "packages/scheduler",
  "packages/webrtc-mesh",
  "packages/webgpu-engine",
  "apps/signaling-cli",
];

const testFiles = [];

for (const pkg of roots) {
  const testDir = path.resolve(pkg, "dist-test", "test");
  if (!fs.existsSync(testDir)) continue;
  for (const name of fs.readdirSync(testDir).sort()) {
    if (name.endsWith(".test.js")) {
      testFiles.push(path.join(testDir, name));
    }
  }
}

if (testFiles.length === 0) {
  console.error("No compiled test files found. Run package test builds first.");
  process.exit(1);
}

const res = spawnSync(process.execPath, ["--test", ...testFiles], {
  stdio: "inherit",
});

process.exit(res.status ?? 1);
