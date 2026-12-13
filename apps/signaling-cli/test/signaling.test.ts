import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import WebSocket from "ws";
import { startSignalingServer } from "../src/server.js";

test("Signaling server manages room creation, worker join, SDP relay, and HTTP Range partial model serving", async () => {
  const modelsDir = fs.mkdtempSync(path.join(os.tmpdir(), "pgsw-models-"));
  const sampleBytes = Buffer.alloc(1024);
  for (let i = 0; i < sampleBytes.length; i++) {
    sampleBytes[i] = i % 256;
  }
  fs.writeFileSync(path.join(modelsDir, "tiny.gguf"), sampleBytes);

  const server = await startSignalingServer({
    port: 0,
    host: "127.0.0.1",
    modelsDir,
  });

  try {
    // 1. Test HTTP Range request for partial shard loading
    const rangeRes = await fetch(`${server.httpUrl}/models/tiny.gguf`, {
      headers: { Range: "bytes=100-199" },
    });
    assert.equal(rangeRes.status, 206);
    assert.equal(rangeRes.headers.get("accept-ranges"), "bytes");
    assert.equal(rangeRes.headers.get("content-range"), "bytes 100-199/1024");
    const slice = Buffer.from(await rangeRes.arrayBuffer());
    assert.equal(slice.length, 100);
    assert.deepEqual(slice, sampleBytes.subarray(100, 200));

    // Security: path traversal must be rejected
    const badRes = await fetch(`${server.httpUrl}/models/..%2F..%2Fetc%2Fpasswd`);
    assert.ok(badRes.status === 400 || badRes.status === 403 || badRes.status === 404);

    // 2. Test WebSocket room creation, worker join, and SDP signaling relay
    const master = new WebSocket(server.wsUrl);
    await new Promise<void>((r) => master.once("open", () => r()));

    const nextJson = (ws: WebSocket): Promise<Record<string, unknown>> =>
      new Promise((resolve) => {
        ws.once("message", (data) => resolve(JSON.parse(data.toString())));
      });

    master.send(JSON.stringify({ type: "CREATE_ROOM", nodeId: "master-0" }));
    const created = await nextJson(master);
    assert.equal(created.type, "ROOM_CREATED");
    const roomCode = String(created.roomCode);
    assert.equal(roomCode.length, 4);

    const worker = new WebSocket(server.wsUrl);
    await new Promise<void>((r) => worker.once("open", () => r()));

    const masterNotified = nextJson(master);
    const workerJoined = nextJson(worker);
    worker.send(JSON.stringify({ type: "JOIN_ROOM", roomCode, nodeId: "worker-1" }));

    const [mMsg, wMsg] = await Promise.all([masterNotified, workerJoined]);
    assert.equal(mMsg.type, "PEER_JOINED");
    assert.equal(mMsg.nodeId, "worker-1");
    assert.equal(wMsg.type, "ROOM_JOINED");
    assert.equal(wMsg.roomCode, roomCode);

    // Relay WebRTC offer from master to worker
    const workerOffer = nextJson(worker);
    master.send(
      JSON.stringify({
        type: "SIGNAL",
        roomCode,
        from: "master-0",
        to: "worker-1",
        payload: { sdp: "v=0-fake-offer" },
      }),
    );
    const relayed = await workerOffer;
    assert.equal(relayed.type, "SIGNAL");
    assert.equal(relayed.from, "master-0");
    assert.deepEqual(relayed.payload, { sdp: "v=0-fake-offer" });

    master.close();
    worker.close();
  } finally {
    await server.close();
    fs.rmSync(modelsDir, { recursive: true, force: true });
  }
});
