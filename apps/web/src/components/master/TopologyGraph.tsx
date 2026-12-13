import type { NodeShardAssignment } from "@pgsw/scheduler";
import type { LiveNodeState } from "../../hooks/useSwarmCluster";

interface TopologyGraphProps {
  shards: NodeShardAssignment[];
  nodes: LiveNodeState[];
  activeHopIndex: number;
  quantWire: "fp16" | "int8";
  bytesPerHop: number;
}

export function TopologyGraph({
  shards,
  nodes,
  activeHopIndex,
  quantWire,
  bytesPerHop,
}: TopologyGraphProps) {
  const nodeMap = new Map(nodes.map((n) => [n.profile.nodeId, n]));
  const width = 760;
  const height = 210;
  const count = Math.max(1, shards.length);
  const cardW = 152;
  const cardH = 112;
  const gap = count > 1 ? (width - 48 - count * cardW) / (count - 1) : 0;

  return (
    <div className="rounded-lg border border-[#1e2630] bg-[#0c1015] p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-[#8a99ad]">
            Pipeline Parallelism Topology · Ring / Chain
          </p>
          <h2 className="text-sm font-semibold text-[#e8edf2]">
            Live Activation Tensor Flow ({quantWire.toUpperCase()} ·{" "}
            {(bytesPerHop / 1024).toFixed(1)} KB/hop)
          </h2>
        </div>
        <div className="flex items-center gap-4 font-mono text-[11px] text-[#8a99ad]">
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-emerald-400" /> COMPUTING
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-amber-400" /> TRANSMITTING
          </span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full overflow-visible"
        role="img"
        aria-label="Swarm Pipeline Topology Graph"
      >
        {/* Connectors between nodes */}
        {shards.map((shard, idx) => {
          if (idx >= shards.length - 1) return null;
          const x1 = 24 + idx * (cardW + gap) + cardW;
          const x2 = 24 + (idx + 1) * (cardW + gap);
          const y = 36 + cardH / 2;
          const isActiveLink = activeHopIndex === idx;

          return (
            <g key={`link-${shard.nodeId}`}>
              <line
                x1={x1}
                y1={y}
                x2={x2}
                y2={y}
                stroke={isActiveLink ? "#f59e0b" : "#24303f"}
                strokeWidth={isActiveLink ? 3 : 2}
                className={isActiveLink ? "animate-tensor-flow" : undefined}
              />
              <polygon
                points={`${x2 - 2},${y} ${x2 - 9},${y - 4} ${x2 - 9},${y + 4}`}
                fill={isActiveLink ? "#f59e0b" : "#384658"}
              />
            </g>
          );
        })}

        {/* Return Token_ID arc from Tail back to Coordinator */}
        {shards.length > 1 && (
          <path
            d={`M ${24 + (shards.length - 1) * (cardW + gap) + cardW / 2} ${36 + cardH} C ${24 + (shards.length - 1) * (cardW + gap) + cardW / 2} 195, ${24 + cardW / 2} 195, ${24 + cardW / 2} ${36 + cardH + 2}`}
            fill="none"
            stroke={activeHopIndex === shards.length - 1 ? "#10b981" : "#1e2733"}
            strokeWidth={activeHopIndex === shards.length - 1 ? 2.5 : 1.5}
            strokeDasharray="5 5"
          />
        )}
        {shards.length > 1 && (
          <text
            x={width / 2}
            y={192}
            textAnchor="middle"
            className="fill-[#6e7f96] font-mono text-[10px]"
          >
            TOKEN_ID (4 bytes) → Coordinator
          </text>
        )}

        {/* Device Cards */}
        {shards.map((shard, idx) => {
          const live = nodeMap.get(shard.nodeId);
          const phase = live?.phase ?? "IDLE";
          const x = 24 + idx * (cardW + gap);
          const y = 36;

          const borderColor =
            phase === "COMPUTING"
              ? "#10b981"
              : phase === "TRANSMITTING"
                ? "#f59e0b"
                : phase === "LOADING"
                  ? "#38bdf8"
                  : "#25303f";

          const badgeFill =
            phase === "COMPUTING"
              ? "#064e3b"
              : phase === "TRANSMITTING"
                ? "#451a03"
                : "#161d26";

          const badgeText =
            phase === "COMPUTING"
              ? "#34d399"
              : phase === "TRANSMITTING"
                ? "#fbbf24"
                : "#8a99ad";

          return (
            <g key={shard.nodeId} transform={`translate(${x}, ${y})`}>
              <rect
                width={cardW}
                height={cardH}
                rx={8}
                fill="#11161d"
                stroke={borderColor}
                strokeWidth={phase === "IDLE" ? 1.2 : 2.2}
              />
              <text
                x={12}
                y={22}
                className="fill-[#e8edf2] font-mono text-[11px] font-bold"
              >
                NODE {String(idx).padStart(2, "0")}
              </text>
              <rect
                x={cardW - 68}
                y={10}
                width={56}
                height={17}
                rx={4}
                fill={badgeFill}
              />
              <text
                x={cardW - 40}
                y={22}
                textAnchor="middle"
                fill={badgeText}
                className="font-mono text-[9px] font-semibold"
              >
                {phase.slice(0, 7)}
              </text>

              <text x={12} y={42} className="fill-[#c4d0de] text-[11px] font-medium">
                {shard.deviceName.slice(0, 19)}
              </text>
              <text x={12} y={58} className="fill-[#7c8ea4] font-mono text-[10px]">
                L{String(shard.layerStart).padStart(2, "0")}–L
                {String(shard.layerEnd).padStart(2, "0")} ({shard.layerCount} layers)
              </text>

              {/* VRAM utilization bar */}
              <rect x={12} y={72} width={cardW - 24} height={6} rx={3} fill="#1b232e" />
              <rect
                x={12}
                y={72}
                width={Math.max(4, ((cardW - 24) * shard.utilizationPct) / 100)}
                height={6}
                rx={3}
                fill={shard.utilizationPct > 65 ? "#f59e0b" : "#10b981"}
              />
              <text x={12} y={96} className="fill-[#8a99ad] font-mono text-[10px]">
                {Math.round(shard.estimatedVramMB)}MB · {shard.utilizationPct}%
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
