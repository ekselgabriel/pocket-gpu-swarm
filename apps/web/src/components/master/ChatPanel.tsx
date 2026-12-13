import { useState } from "react";
import { Send, Square, Cpu, Wifi } from "lucide-react";
import type { ChatTurn } from "../../hooks/useSwarmCluster";

interface ChatPanelProps {
  messages: ChatTurn[];
  generating: boolean;
  disabled: boolean;
  onSend: (prompt: string, opts: { temperature: number; maxTokens: number }) => void;
  onStop: () => void;
}

export function ChatPanel({
  messages,
  generating,
  disabled,
  onSend,
  onStop,
}: ChatPanelProps) {
  const [input, setInput] = useState("");
  const [temperature, setTemperature] = useState(0.7);
  const [maxTokens, setMaxTokens] = useState(36);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim() || generating || disabled) return;
    onSend(input, { temperature, maxTokens });
    setInput("");
  };

  return (
    <div className="flex h-full min-h-[460px] flex-col rounded-lg border border-[#1e2630] bg-[#0c1015]">
      <div className="flex items-center justify-between border-b border-[#1e2630] px-4 py-3">
        <div>
          <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-[#8a99ad]">
            Distributed Inference Console
          </p>
          <h2 className="text-sm font-semibold text-[#e8edf2]">
            Swarm Chat (100% Local LAN P2P)
          </h2>
        </div>

        <div className="flex items-center gap-3 font-mono text-[11px] text-[#8a99ad]">
          <label className="flex items-center gap-1.5">
            TEMP
            <input
              type="number"
              min={0}
              max={1.5}
              step={0.1}
              value={temperature}
              onChange={(e) => setTemperature(Number(e.target.value))}
              className="w-12 rounded border border-[#24303f] bg-[#11161d] px-1.5 py-0.5 text-center text-[#e8edf2]"
            />
          </label>
          <label className="flex items-center gap-1.5">
            MAX
            <input
              type="number"
              min={8}
              max={128}
              step={4}
              value={maxTokens}
              onChange={(e) => setMaxTokens(Number(e.target.value))}
              className="w-14 rounded border border-[#24303f] bg-[#11161d] px-1.5 py-0.5 text-center text-[#e8edf2]"
            />
          </label>
        </div>
      </div>

      <div className="flex-1 space-y-3 overflow-y-auto p-4">
        {messages.map((m) => (
          <div
            key={m.id}
            className={`rounded-lg border px-3.5 py-3 text-sm leading-relaxed ${
              m.role === "user"
                ? "ml-8 border-amber-500/30 bg-amber-500/10 text-[#f8fafc]"
                : "mr-4 border-[#1e2630] bg-[#11161d] text-[#d7e0ea]"
            }`}
          >
            <div className="mb-1 flex items-center justify-between font-mono text-[10px] uppercase tracking-wider text-[#7c8ea4]">
              <span>{m.role === "user" ? "Operator" : "Swarm Pipeline"}</span>
              {m.metrics && (
                <span className="text-emerald-400">
                  {m.metrics.tokensPerSec} tok/s · {m.metrics.quantWire.toUpperCase()}
                </span>
              )}
            </div>
            <p className="whitespace-pre-wrap">{m.content || "..."}</p>

            {m.metrics && (
              <div className="mt-2.5 flex flex-wrap items-center gap-4 border-t border-[#1e2630] pt-2 font-mono text-[11px] text-[#8a99ad]">
                <span className="flex items-center gap-1">
                  <Cpu className="h-3.5 w-3.5 text-emerald-400" />
                  Compute: {m.metrics.avgComputeMs} ms
                </span>
                <span className="flex items-center gap-1">
                  <Wifi className="h-3.5 w-3.5 text-amber-400" />
                  Wi-Fi Hop: {m.metrics.avgNetMs} ms
                </span>
                <span>
                  Payload: {(m.metrics.bytesPerHop / 1024).toFixed(1)} KB/hop
                </span>
              </div>
            )}
          </div>
        ))}
      </div>

      <form
        onSubmit={handleSubmit}
        className="flex items-center gap-2 border-t border-[#1e2630] p-3"
      >
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask your living room GPU cluster anything..."
          disabled={generating || disabled}
          className="flex-1 rounded-md border border-[#24303f] bg-[#11161d] px-3 py-2.5 text-sm text-[#e8edf2] placeholder-[#64748b] focus:border-amber-400 focus:outline-none"
        />
        {generating ? (
          <button
            type="button"
            onClick={onStop}
            className="inline-flex items-center gap-1.5 rounded-md border border-red-500/40 bg-red-500/15 px-4 py-2.5 font-mono text-xs font-semibold text-red-300 transition hover:bg-red-500/25 active:scale-95"
          >
            <Square className="h-3.5 w-3.5 fill-current" /> STOP
          </button>
        ) : (
          <button
            type="submit"
            disabled={disabled || !input.trim()}
            className="inline-flex items-center gap-1.5 rounded-md bg-amber-500 px-4 py-2.5 font-mono text-xs font-bold text-[#080a0d] transition hover:bg-amber-400 active:scale-95 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Send className="h-3.5 w-3.5" /> SEND
          </button>
        )}
      </form>
    </div>
  );
}
