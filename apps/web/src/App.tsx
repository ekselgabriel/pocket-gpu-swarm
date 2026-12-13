import { useState } from "react";
import {
  Cpu,
  QrCode,
  Zap,
  Wifi,
  Smartphone,
  AlertTriangle,
  RotateCcw,
  Sliders,
} from "lucide-react";
import { useSwarmCluster } from "./hooks/useSwarmCluster";
import { TopologyGraph } from "./components/master/TopologyGraph";
import { ChatPanel } from "./components/master/ChatPanel";
import { QRModal } from "./components/master/QRModal";
import { LiveLanPanel } from "./components/master/LiveLanPanel";
import { WorkerRackView } from "./components/worker/WorkerRackView";

export function App() {
  const params =
    typeof window !== "undefined"
      ? new URLSearchParams(window.location.search)
      : new URLSearchParams();
  const initialWorkerMode = params.get("mode") === "worker";

  const [viewMode, setViewMode] = useState<"master" | "worker">(
    initialWorkerMode ? "worker" : "master",
  );
  const [clusterMode, setClusterMode] = useState<"simulation" | "live-lan">("simulation");
  const [qrOpen, setQrOpen] = useState(false);
  const [showSliders, setShowSliders] = useState(false);
  const [workerPreviewIdx, setWorkerPreviewIdx] = useState(1);

  const swarm = useSwarmCluster();

  if (viewMode === "worker") {
    const shard =
      swarm.plan?.shards[workerPreviewIdx] ??
      swarm.plan?.shards[0] ?? {
        layerStart: 0,
        layerEnd: 7,
        estimatedVramMB: 310,
        nodeId: "node-01",
      };
    const live = swarm.nodes.find((n) => n.profile.nodeId === shard.nodeId);

    return (
      <WorkerRackView
        roomCode={params.get("room") ?? swarm.roomCode}
        nodeNumber={workerPreviewIdx}
        layerStart={shard.layerStart}
        layerEnd={shard.layerEnd}
        phase={live?.phase ?? "IDLE"}
        estimatedVramMB={shard.estimatedVramMB}
        vramBudgetMB={live?.profile.vramBudgetMB ?? 2048}
        lastComputeMs={live?.lastComputeMs ?? 0}
        throttled={live?.throttled ?? false}
        onExitWorkerMode={() => setViewMode("master")}
      />
    );
  }

  return (
    <div className="min-h-screen bg-[#080a0d] text-[#e8edf2]">
      {/* Top Industrial Telemetry Header */}
      <header className="border-b border-[#1e2630] bg-[#0c1015]">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-amber-500/40 bg-amber-500/10 text-amber-400">
              <Cpu className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight">
                  pocket-gpu-swarm
                </h1>
                <span className="rounded border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-emerald-400">
                  DEMO SIMULATION MODE
                </span>
              </div>
              <p className="font-mono text-[11px] text-[#7c8ea4]">
                WebGPU + WebRTC Pipeline Parallelism · Zero Python · Zero CUDA
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex rounded-md border border-[#24303f] bg-[#11161d] p-0.5 font-mono text-xs">
              <button
                type="button"
                onClick={() => setClusterMode("simulation")}
                className={`rounded px-2.5 py-1 transition ${
                  clusterMode === "simulation"
                    ? "bg-amber-500 font-bold text-[#080a0d]"
                    : "text-[#8a99ad] hover:text-white"
                }`}
              >
                4-Node Sim
              </button>
              <button
                type="button"
                onClick={() => setClusterMode("live-lan")}
                className={`rounded px-2.5 py-1 transition ${
                  clusterMode === "live-lan"
                    ? "bg-emerald-500 font-bold text-[#080a0d]"
                    : "text-[#8a99ad] hover:text-white"
                }`}
              >
                Live LAN WebRTC
              </button>
            </div>

            <button
              type="button"
              onClick={() => setQrOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-md border border-amber-500/40 bg-amber-500/15 px-3 py-1.5 font-mono text-xs font-semibold text-amber-300 transition hover:bg-amber-500/25 active:scale-95"
            >
              <QrCode className="h-3.5 w-3.5" /> ROOM {swarm.roomCode}
            </button>

            <button
              type="button"
              onClick={() => {
                setWorkerPreviewIdx(Math.min(1, (swarm.plan?.shards.length ?? 1) - 1));
                setViewMode("worker");
              }}
              className="inline-flex items-center gap-1.5 rounded-md border border-[#24303f] bg-[#11161d] px-3 py-1.5 font-mono text-xs text-[#cbd5e1] transition hover:border-emerald-400 active:scale-95"
            >
              <Smartphone className="h-3.5 w-3.5 text-emerald-400" /> Worker Rack View
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-4 px-4 py-5 sm:px-6">
        {clusterMode === "live-lan" && <LiveLanPanel />}
        {clusterMode === "simulation" && (
        <>
        {/* Aggregate Cluster KPI Strip */}
        <section className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <div className="rounded-lg border border-[#1e2630] bg-[#0c1015] p-3.5">
            <p className="font-mono text-[10px] uppercase tracking-wider text-[#7c8ea4]">
              Combined Safe VRAM
            </p>
            <p className="mt-1 font-mono text-2xl font-bold text-[#e8edf2]">
              {((swarm.plan?.totalCombinedVramMB ?? 0) / 1024).toFixed(1)}{" "}
              <span className="text-sm font-normal text-[#7c8ea4]">GB</span>
            </p>
          </div>

          <div className="rounded-lg border border-[#1e2630] bg-[#0c1015] p-3.5">
            <p className="font-mono text-[10px] uppercase tracking-wider text-[#7c8ea4]">
              Active Swarm Nodes
            </p>
            <p className="mt-1 font-mono text-2xl font-bold text-emerald-400">
              {swarm.plan?.shards.length ?? 0}
              <span className="text-sm font-normal text-[#7c8ea4]">
                {" "}
                / {swarm.nodes.length} online
              </span>
            </p>
          </div>

          <div className="rounded-lg border border-[#1e2630] bg-[#0c1015] p-3.5">
            <p className="font-mono text-[10px] uppercase tracking-wider text-[#7c8ea4]">
              Throughput
            </p>
            <p className="mt-1 font-mono text-2xl font-bold text-amber-400">
              {swarm.telemetry.tokensPerSec}{" "}
              <span className="text-sm font-normal text-[#7c8ea4]">tok/s</span>
            </p>
          </div>

          <div className="rounded-lg border border-[#1e2630] bg-[#0c1015] p-3.5">
            <p className="font-mono text-[10px] uppercase tracking-wider text-[#7c8ea4]">
              Wi-Fi Hop Overhead
            </p>
            <p className="mt-1 font-mono text-2xl font-bold text-[#e8edf2]">
              {swarm.telemetry.lastNetMs}{" "}
              <span className="text-sm font-normal text-[#7c8ea4]">ms/hop</span>
            </p>
          </div>
        </section>

        {/* Fault Tolerance Alert Banner */}
        {swarm.disconnectAlert && (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-3 text-xs text-red-200">
            <div className="flex items-center gap-2">
              <AlertTriangle className="h-4 w-4 shrink-0 text-red-400" />
              <span>{swarm.disconnectAlert}</span>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={swarm.reshardAndRecover}
                className="rounded bg-amber-500 px-3 py-1.5 font-mono text-xs font-bold text-[#080a0d] hover:bg-amber-400"
              >
                Re-shard &amp; Resume
              </button>
              <button
                type="button"
                onClick={swarm.restoreAllDemoNodes}
                className="inline-flex items-center gap-1 rounded border border-[#303c4d] px-2.5 py-1.5 font-mono text-xs text-[#cbd5e1] hover:bg-[#1a232e]"
              >
                <RotateCcw className="h-3.5 w-3.5" /> Restore 4 Nodes
              </button>
            </div>
          </div>
        )}

        {/* Main Asymmetric Cockpit */}
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          {/* Left 7 Columns: Controls, Topology Graph & Sharding */}
          <div className="space-y-4 lg:col-span-7">
            {/* Model & Wire Quantization Control Bar */}
            <div className="rounded-lg border border-[#1e2630] bg-[#0c1015] p-4">
              <div className="flex flex-wrap items-end justify-between gap-3">
                <div className="min-w-[220px] flex-1">
                  <label className="block font-mono text-[10px] uppercase tracking-wider text-[#7c8ea4]">
                    Target Transformer Model Preset
                  </label>
                  <select
                    value={swarm.model.id}
                    onChange={(e) => swarm.selectModel(e.target.value)}
                    className="mt-1.5 w-full rounded-md border border-[#24303f] bg-[#11161d] px-3 py-2 font-mono text-xs text-[#e8edf2] focus:border-amber-400 focus:outline-none"
                  >
                    {swarm.models.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.name} — {m.numLayers}L · {m.totalWeightsMB}MB ({m.recommendedNodes})
                      </option>
                    ))}
                  </select>
                </div>

                {/* Wire Quantization Toggle */}
                <div>
                  <span className="block font-mono text-[10px] uppercase tracking-wider text-[#7c8ea4]">
                    Wire Tensor Quant
                  </span>
                  <div className="mt-1.5 inline-flex rounded-md border border-[#24303f] bg-[#11161d] p-0.5 font-mono text-xs">
                    <button
                      type="button"
                      onClick={() => swarm.setQuantWire("fp16")}
                      className={`rounded px-2.5 py-1.5 transition ${
                        swarm.quantWire === "fp16"
                          ? "bg-amber-500 font-bold text-[#080a0d]"
                          : "text-[#8a99ad] hover:text-white"
                      }`}
                    >
                      FP16
                    </button>
                    <button
                      type="button"
                      onClick={() => swarm.setQuantWire("int8")}
                      className={`inline-flex items-center gap-1 rounded px-2.5 py-1.5 transition ${
                        swarm.quantWire === "int8"
                          ? "bg-emerald-500 font-bold text-[#080a0d]"
                          : "text-[#8a99ad] hover:text-white"
                      }`}
                    >
                      <Wifi className="h-3 w-3" /> INT8 (-50% BW)
                    </button>
                  </div>
                </div>

                <button
                  type="button"
                  onClick={swarm.igniteSwarm}
                  disabled={!swarm.plan}
                  className="inline-flex items-center gap-1.5 rounded-md bg-emerald-500 px-3.5 py-2 font-mono text-xs font-bold text-[#080a0d] transition hover:bg-emerald-400 active:scale-95 disabled:opacity-40"
                >
                  <Zap className="h-3.5 w-3.5" />
                  {swarm.ignited ? "RE-IGNITE" : "LOAD & IGNITE"}
                </button>
              </div>

              {swarm.shardingError && (
                <p className="mt-3 rounded border border-red-500/40 bg-red-500/10 p-2.5 font-mono text-xs text-red-300">
                  {swarm.shardingError}
                </p>
              )}

              {/* Action Strip: Sliders & Fault Simulation */}
              <div className="mt-3.5 flex flex-wrap items-center justify-between gap-2 border-t border-[#1e2630] pt-3">
                <button
                  type="button"
                  onClick={() => setShowSliders((v) => !v)}
                  className="inline-flex items-center gap-1.5 font-mono text-xs text-[#93a4b8] hover:text-amber-400"
                >
                  <Sliders className="h-3.5 w-3.5" />
                  {showSliders ? "Hide" : "Manual"} Layer Override Sliders
                </button>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={swarm.simulatePhoneDrop}
                    className="rounded border border-red-500/30 bg-red-500/10 px-2.5 py-1 font-mono text-[11px] text-red-300 hover:bg-red-500/20"
                  >
                    Test Fault: Drop 1 Phone
                  </button>
                  {swarm.nodes.length < 4 && (
                    <button
                      type="button"
                      onClick={swarm.restoreAllDemoNodes}
                      className="rounded border border-[#2a3647] px-2.5 py-1 font-mono text-[11px] text-[#cbd5e1] hover:bg-[#1a222d]"
                    >
                      Reset 4 Nodes
                    </button>
                  )}
                </div>
              </div>

              {showSliders && swarm.plan && (
                <div className="mt-3 space-y-2 border-t border-[#1e2630] pt-3">
                  {swarm.plan.shards.map((s) => (
                    <div
                      key={s.nodeId}
                      className="flex items-center gap-3 font-mono text-xs"
                    >
                      <span className="w-40 truncate text-[#cbd5e1]">
                        {s.deviceName}
                      </span>
                      <input
                        type="range"
                        min={1}
                        max={swarm.model.numLayers - swarm.plan!.shards.length + 1}
                        value={s.layerCount}
                        onChange={(e) =>
                          swarm.updateManualCount(s.nodeId, Number(e.target.value))
                        }
                        className="flex-1 accent-amber-500"
                      />
                      <span className="w-24 text-right text-amber-400">
                        {s.layerCount} layers
                      </span>
                    </div>
                  ))}
                  {swarm.manualCounts && (
                    <button
                      type="button"
                      onClick={swarm.resetManualCounts}
                      className="font-mono text-[11px] text-[#8a99ad] underline hover:text-white"
                    >
                      Reset to Weighted Auto-Sharding
                    </button>
                  )}
                </div>
              )}
            </div>

            {/* Interactive SVG Pipeline Topology Graph */}
            {swarm.plan && (
              <TopologyGraph
                shards={swarm.plan.shards}
                nodes={swarm.nodes}
                activeHopIndex={swarm.activeHopIndex}
                quantWire={swarm.quantWire}
                bytesPerHop={swarm.telemetry.bytesPerHop}
              />
            )}

            {/* Live Allocation Progress Table */}
            {swarm.plan && (
              <div className="rounded-lg border border-[#1e2630] bg-[#0c1015] p-4">
                <p className="mb-2.5 font-mono text-[11px] uppercase tracking-[0.18em] text-[#8a99ad]">
                  OPFS Partial Shard Allocation (70% OOM Guard)
                </p>
                <div className="space-y-2">
                  {swarm.plan.shards.map((shard, idx) => {
                    const live = swarm.nodes.find(
                      (n) => n.profile.nodeId === shard.nodeId,
                    );
                    return (
                      <div
                        key={shard.nodeId}
                        className="flex flex-wrap items-center justify-between gap-2 rounded border border-[#1a222d] bg-[#11161d] px-3 py-2 font-mono text-xs"
                      >
                        <div className="flex items-center gap-2">
                          <span className="font-bold text-amber-400">
                            N{String(idx).padStart(2, "0")}
                          </span>
                          <span className="text-[#e8edf2]">{shard.deviceName}</span>
                        </div>
                        <div className="flex items-center gap-3 text-[11px] text-[#8a99ad]">
                          <span>
                            L{String(shard.layerStart).padStart(2, "0")}–L
                            {String(shard.layerEnd).padStart(2, "0")}
                          </span>
                          <span>
                            {Math.round(shard.estimatedVramMB)}/
                            {Math.round(shard.safeVramCapMB)}MB
                          </span>
                          <span
                            className={
                              live?.cachedInOpfs
                                ? "text-emerald-400"
                                : "text-sky-400"
                            }
                          >
                            {live?.cachedInOpfs
                              ? "OPFS CACHED"
                              : `${live?.shardProgressPct ?? 0}%`}
                          </span>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>

          {/* Right 5 Columns: Distributed Chat & Telemetry Console */}
          <div className="lg:col-span-5">
            <ChatPanel
              messages={swarm.messages}
              generating={swarm.generating}
              disabled={!swarm.plan || !swarm.ignited}
              onSend={swarm.sendPrompt}
              onStop={swarm.stopGeneration}
            />
          </div>
        </div>
        </>
        )}
      </main>

      <QRModal
        open={qrOpen}
        roomCode={swarm.roomCode}
        onClose={() => setQrOpen(false)}
      />
    </div>
  );
}
