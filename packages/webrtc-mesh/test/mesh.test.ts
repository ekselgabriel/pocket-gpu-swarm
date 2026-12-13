import test from "node:test";
import assert from "node:assert/strict";
import { TensorDType } from "@pgsw/protocol";
import {
  SwarmPeerLink,
  createInMemoryChannelPair,
  isLanCandidate,
  HeartbeatMonitor,
} from "../src/index.js";

test("isLanCandidate identifies local RFC1918/mDNS host candidates over relay candidates", () => {
  assert.equal(
    isLanCandidate("candidate:1 1 UDP 2122260223 192.168.1.42 54321 typ host"),
    true,
  );
  assert.equal(
    isLanCandidate("candidate:2 1 UDP 2122260223 10.0.0.15 54321 typ host"),
    true,
  );
  assert.equal(
    isLanCandidate("candidate:3 1 UDP 16777215 203.0.113.5 54321 typ relay"),
    false,
  );
});

test("SwarmPeerLink transfers >1 MB binary tensor with chunking and control messages cleanly", async () => {
  const controlPair = createInMemoryChannelPair();
  const tensorPair = createInMemoryChannelPair();

  const sender = new SwarmPeerLink("node-0", controlPair.a, tensorPair.a);
  const receiver = new SwarmPeerLink("node-1", controlPair.b, tensorPair.b);

  const receivedControls: string[] = [];
  receiver.onControl((msg) => receivedControls.push(msg.type));

  let receivedTensor: Float32Array | null = null;
  const done = new Promise<void>((resolve) => {
    receiver.onTensor((t) => {
      receivedTensor = t.data;
      resolve();
    });
  });

  sender.sendControl({
    type: "HEARTBEAT",
    nodeId: "node-0",
    ts: Date.now(),
    batteryPct: 88,
  });

  // 1 MB FP32 tensor
  const payload = new Float32Array(262_144);
  for (let i = 0; i < payload.length; i++) {
    payload[i] = (i % 251) * 0.125;
  }

  await sender.sendTensor({
    requestId: 12,
    sequenceStep: 0,
    seqLen: 256,
    hiddenDim: 1024,
    dtype: TensorDType.FP32,
    isPrefill: true,
    data: payload,
  });

  await done;
  assert.deepEqual(receivedControls, ["HEARTBEAT"]);
  assert.ok(receivedTensor);
  assert.equal((receivedTensor as Float32Array).length, payload.length);
  assert.equal((receivedTensor as Float32Array)[12345], payload[12345]);
});

test("HeartbeatMonitor detects dead peer within timeout window (< 5s)", () => {
  const timedOut: string[] = [];
  const monitor = new HeartbeatMonitor({
    timeoutMs: 4000,
    onTimeout: (nodeId) => timedOut.push(nodeId),
  });

  monitor.recordHeartbeat("node-1", 1000);
  monitor.recordHeartbeat("node-2", 1000);

  // At t=3500ms both are alive
  monitor.checkAt(3500);
  assert.deepEqual(timedOut, []);

  // node-1 heartbeats at t=4000ms, node-2 goes silent
  monitor.recordHeartbeat("node-1", 4000);
  monitor.checkAt(5500);
  assert.deepEqual(timedOut, ["node-2"]);
});
