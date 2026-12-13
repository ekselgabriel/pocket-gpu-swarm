import { Battery, Lock, Flame, ArrowLeft, Cpu } from "lucide-react";
import { useDeviceTelemetry } from "../../hooks/useDeviceTelemetry";
import type { NodePhase } from "../../hooks/useSwarmCluster";

interface WorkerRackViewProps {
  roomCode: string;
  nodeNumber: number;
  layerStart: number;
  layerEnd: number;
  phase: NodePhase;
  estimatedVramMB: number;
  vramBudgetMB: number;
  lastComputeMs: number;
  throttled: boolean;
  onExitWorkerMode: () => void;
}

export function WorkerRackView({
  roomCode,
  nodeNumber,
  layerStart,
  layerEnd,
  phase,
  estimatedVramMB,
  vramBudgetMB,
  lastComputeMs,
  throttled,
  onExitWorkerMode,
}: WorkerRackViewProps) {
  const nodeLabel = `NODE ${String(nodeNumber).padStart(2, "0")}`;
  const telemetry = useDeviceTelemetry(`worker-${nodeNumber}`, true, false);

  const isComputing = phase === "COMPUTING";
  const isTransmitting = phase === "TRANSMITTING";

  const frameBorder = isComputing
    ? "border-emerald-400 shadow-[0_0_40px_rgba(16,185,129,0.28)]"
    : isTransmitting
      ? "border-amber-400 shadow-[0_0_40px_rgba(245,158,11,0.28)]"
      : "border-[#222c38]";

  const statusColor = isComputing
    ? "text-emerald-400"
    : isTransmitting
      ? "text-amber-400"
      : "text-[#8a99ad]";

  return (
    <div className="flex min-h-screen flex-col justify-between bg-[#050709] p-4 sm:p-6">
      <div
        className={`flex flex-1 flex-col justify-between rounded-2xl border-2 bg-[#0a0e13] p-6 transition-all duration-150 ${frameBorder}`}
      >
        {/* Top Hardware Strip */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <button
            type="button"
            onClick={onExitWorkerMode}
            className="inline-flex items-center gap-1.5 rounded-md border border-[#24303f] bg-[#11161d] px-3 py-1.5 font-mono text-xs text-[#cbd5e1] hover:border-amber-400"
          >
            <ArrowLeft className="h-3.5 w-3.5" /> Master HUD
          </button>

          <div className="flex items-center gap-3 font-mono text-xs text-[#8a99ad]">
            <span>ROOM {roomCode}</span>
            <span className="inline-flex items-center gap-1 text-emerald-400">
              <Lock className="h-3.5 w-3.5" />
              {telemetry.wakeLockActive ? "WAKELOCK ON" : "WAKELOCK STANDBY"}
            </span>
            <span className="inline-flex items-center gap-1">
              <Battery className="h-3.5 w-3.5 text-amber-400" />
              {telemetry.batteryPct !== null ? `${telemetry.batteryPct}%` : "AC"}
            </span>
          </div>
        </div>

        {/* Center High-Contrast Living Room Rack Display */}
        <div className="my-8 flex flex-col items-center text-center">
          <p className="font-mono text-xs uppercase tracking-[0.28em] text-[#7c8ea4]">
            Living Room Server Rack · Worker Blade
          </p>
          <h1 className="mt-2 font-mono text-6xl font-bold tracking-tight text-white sm:text-8xl">
            {nodeLabel}
          </h1>
          <div className="mt-4 inline-flex items-center gap-3 rounded-lg border border-[#24303f] bg-[#11161d] px-5 py-2 font-mono text-xl font-semibold text-amber-400 sm:text-2xl">
            <span>
              L{String(layerStart).padStart(2, "0")} — L
              {String(layerEnd).padStart(2, "0")}
            </span>
          </div>

          <div
            className={`mt-6 font-mono text-2xl font-bold tracking-[0.22em] ${statusColor} ${
              isComputing || isTransmitting ? "animate-rack-pulse" : ""
            }`}
          >
            {phase}
          </div>

          {/* Pulse Waveform */}
          <svg
            viewBox="0 0 420 56"
            className="mt-6 h-14 w-full max-w-md"
            aria-label="Compute Pulse Waveform"
          >
            <path
              d={
                isComputing
                  ? "M0 28 L60 28 L80 6 L100 50 L125 10 L150 46 L175 18 L200 38 L225 8 L250 48 L280 28 L420 28"
                  : isTransmitting
                    ? "M0 28 L100 28 L130 14 L160 42 L190 14 L220 42 L250 28 L420 28"
                    : "M0 28 L420 28"
              }
              fill="none"
              stroke={
                isComputing ? "#10b981" : isTransmitting ? "#f59e0b" : "#263242"
              }
              strokeWidth="2.5"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
        </div>

        {/* Bottom Hardware Gauges */}
        <div className="grid grid-cols-1 gap-3 border-t border-[#1e2630] pt-4 font-mono text-xs sm:grid-cols-3">
          <div className="rounded-md bg-[#11161d] p-3">
            <div className="flex items-center gap-1.5 text-[#7c8ea4]">
              <Cpu className="h-3.5 w-3.5" /> GPU ADAPTER
            </div>
            <div className="mt-1 truncate text-[#e8edf2]">
              {telemetry.profile?.gpuName ?? "Probing WebGPU..."}
            </div>
          </div>
          <div className="rounded-md bg-[#11161d] p-3">
            <div className="text-[#7c8ea4]">SHARD VRAM BUDGET</div>
            <div className="mt-1 text-[#e8edf2]">
              {Math.round(estimatedVramMB)} MB / {vramBudgetMB} MB (70% Cap)
            </div>
          </div>
          <div className="rounded-md bg-[#11161d] p-3">
            <div className="flex items-center gap-1.5 text-[#7c8ea4]">
              <Flame className={`h-3.5 w-3.5 ${throttled ? "text-red-400" : "text-emerald-400"}`} />
              COMPUTE / THERMAL
            </div>
            <div className="mt-1 text-[#e8edf2]">
              {lastComputeMs > 0 ? `${lastComputeMs} ms/hop` : "Standby"} ·{" "}
              <span className={throttled ? "text-red-400" : "text-emerald-400"}>
                {throttled ? "THROTTLING" : "NOMINAL"}
              </span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
