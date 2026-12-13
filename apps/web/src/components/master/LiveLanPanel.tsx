import { useState } from "react";
import { Radio, Send, Unplug, Users } from "lucide-react";
import { useLiveWebRtcSwarm } from "../../hooks/useLiveWebRtcSwarm";

export function LiveLanPanel() {
  const live = useLiveWebRtcSwarm();
  const [joinCode, setJoinCode] = useState("");

  return (
    <section className="space-y-4">
      <div className="rounded-lg border border-emerald-500/30 bg-[#0c1015] p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-emerald-400">
              Real Peer-to-Peer WebRTC DataChannel Mode
            </p>
            <h2 className="text-base font-bold text-[#e8edf2]">
              Live LAN Swarm Mesh (Node ID: <span className="font-mono text-amber-400">{live.nodeId}</span>)
            </h2>
          </div>

          {live.wsConnected && (
            <button
              type="button"
              onClick={live.disconnect}
              className="inline-flex items-center gap-1.5 rounded border border-red-500/40 bg-red-500/10 px-3 py-1.5 font-mono text-xs text-red-300 hover:bg-red-500/20"
            >
              <Unplug className="h-3.5 w-3.5" /> Disconnect
            </button>
          )}
        </div>

        <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-12">
          <div className="md:col-span-5">
            <label className="block font-mono text-[10px] uppercase tracking-wider text-[#7c8ea4]">
              Local Signaling WebSocket URL
            </label>
            <input
              type="text"
              value={live.signalingUrl}
              onChange={(e) => live.setSignalingUrl(e.target.value)}
              className="mt-1 w-full rounded-md border border-[#24303f] bg-[#11161d] px-3 py-2 font-mono text-xs text-[#e8edf2]"
            />
          </div>

          <div className="flex items-end gap-2 md:col-span-3">
            <button
              type="button"
              onClick={live.createRoom}
              className="inline-flex w-full items-center justify-center gap-1.5 rounded-md bg-emerald-500 px-3 py-2 font-mono text-xs font-bold text-[#080a0d] hover:bg-emerald-400"
            >
              <Radio className="h-3.5 w-3.5" /> Create Room
            </button>
          </div>

          <div className="flex items-end gap-2 md:col-span-4">
            <input
              type="text"
              maxLength={4}
              value={joinCode}
              onChange={(e) => setJoinCode(e.target.value.toUpperCase())}
              placeholder="ROOM CODE"
              className="w-28 rounded-md border border-[#24303f] bg-[#11161d] px-3 py-2 font-mono text-xs uppercase text-[#e8edf2]"
            />
            <button
              type="button"
              onClick={() => joinCode.trim().length === 4 && live.joinRoom(joinCode)}
              disabled={joinCode.trim().length !== 4}
              className="flex-1 rounded-md bg-amber-500 px-3 py-2 font-mono text-xs font-bold text-[#080a0d] hover:bg-amber-400 disabled:opacity-40"
            >
              Join Room
            </button>
          </div>
        </div>

        {live.error && (
          <p className="mt-3 rounded border border-red-500/40 bg-red-500/10 p-2.5 font-mono text-xs text-red-300">
            {live.error}
          </p>
        )}

        {live.roomCode && (
          <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-md border border-[#24303f] bg-[#11161d] p-3">
            <div className="font-mono text-xs">
              Active Room:{" "}
              <span className="text-lg font-bold text-amber-400">{live.roomCode}</span>{" "}
              <span className="text-[#8a99ad]">({live.role.toUpperCase()})</span>
            </div>
            <button
              type="button"
              onClick={live.sendBinaryTensorPing}
              className="inline-flex items-center gap-1.5 rounded bg-amber-500 px-3 py-1.5 font-mono text-xs font-bold text-[#080a0d] hover:bg-amber-400"
            >
              <Send className="h-3.5 w-3.5" /> Send Real PGSW Binary Tensor (16 KB)
            </button>
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <div className="rounded-lg border border-[#1e2630] bg-[#0c1015] p-4">
          <div className="mb-2 flex items-center gap-2 font-mono text-xs uppercase tracking-wider text-[#8a99ad]">
            <Users className="h-4 w-4 text-emerald-400" /> Connected WebRTC Peers ({live.peers.length})
          </div>
          {live.peers.length === 0 ? (
            <p className="font-mono text-xs text-[#64748b]">
              Start signaling with <code>npm run dev:signaling</code>, click Create Room, then open a second browser tab and Join Room with the 4-character code.
            </p>
          ) : (
            <div className="space-y-2">
              {live.peers.map((p) => (
                <div
                  key={p.peerId}
                  className="rounded border border-[#1e2630] bg-[#11161d] p-3 font-mono text-xs"
                >
                  <div className="flex justify-between">
                    <span className="font-bold text-emerald-400">{p.deviceName}</span>
                    <span className="text-[#8a99ad]">{p.vramBudgetMB} MB</span>
                  </div>
                  <div className="mt-1 text-[11px] text-[#8a99ad]">
                    {p.gpuName} · Last RX: {(p.lastTensorBytes / 1024).toFixed(1)} KB
                    {p.lastPingMs !== null ? ` · TX: ${p.lastPingMs} ms` : ""}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="rounded-lg border border-[#1e2630] bg-[#0c1015] p-4">
          <p className="mb-2 font-mono text-xs uppercase tracking-wider text-[#8a99ad]">
            Live Signaling &amp; PGSW Wire Telemetry Log
          </p>
          <div className="h-44 space-y-1 overflow-y-auto rounded bg-[#080a0d] p-2.5 font-mono text-[11px] text-[#9fb0c4]">
            {live.logs.length === 0 ? (
              <span className="text-[#475569]">Waiting for WebRTC events...</span>
            ) : (
              live.logs.map((entry, idx) => <div key={idx}>{entry}</div>)
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
