import { useEffect, useState } from "react";
import QRCode from "qrcode";
import { X, Copy, Check } from "lucide-react";

interface QRModalProps {
  open: boolean;
  roomCode: string;
  onClose: () => void;
}

export function QRModal({ open, roomCode, onClose }: QRModalProps) {
  const [qrUrl, setQrUrl] = useState<string>("");
  const [copied, setCopied] = useState(false);

  const joinUrl =
    typeof window !== "undefined"
      ? `${window.location.origin}/?mode=worker&room=${roomCode}`
      : `https://pocket-gpu-swarm.local/?mode=worker&room=${roomCode}`;

  useEffect(() => {
    if (!open) return;
    QRCode.toDataURL(joinUrl, {
      width: 240,
      margin: 2,
      color: { dark: "#080a0d", light: "#f8fafc" },
    })
      .then(setQrUrl)
      .catch(() => {});
  }, [open, joinUrl]);

  if (!open) return null;

  const copyUrl = () => {
    navigator.clipboard?.writeText(joinUrl).catch(() => {});
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-xs">
      <div className="w-full max-w-md rounded-xl border border-[#24303f] bg-[#0e1319] p-6 shadow-2xl">
        <div className="flex items-center justify-between">
          <div>
            <p className="font-mono text-[11px] uppercase tracking-[0.18em] text-amber-400">
              Zero-Friction Onboarding
            </p>
            <h3 className="text-lg font-bold text-[#e8edf2]">
              Join Swarm Room <span className="font-mono text-amber-400">{roomCode}</span>
            </h3>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close QR Modal"
            className="rounded-md p-1.5 text-[#8a99ad] hover:bg-[#1a222d] hover:text-white"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <p className="mt-2 text-xs leading-relaxed text-[#93a4b8]">
          Point an idle phone or tablet camera on the same Wi-Fi at this QR code.
          It will auto-profile WebGPU, enable WakeLock, and join the pipeline in under 3 seconds.
        </p>

        <div className="my-5 flex justify-center rounded-lg bg-[#f8fafc] p-4">
          {qrUrl ? (
            <img src={qrUrl} alt={`QR Code for room ${roomCode}`} className="h-56 w-56" />
          ) : (
            <div className="flex h-56 w-56 items-center justify-center font-mono text-xs text-neutral-600">
              Generating QR...
            </div>
          )}
        </div>

        <div className="flex items-center gap-2 rounded-md border border-[#24303f] bg-[#080a0d] p-2">
          <code className="flex-1 truncate text-xs text-[#cbd5e1]">{joinUrl}</code>
          <button
            type="button"
            onClick={copyUrl}
            className="inline-flex items-center gap-1 rounded bg-[#1b2430] px-2.5 py-1.5 font-mono text-xs text-[#e8edf2] hover:bg-[#253244]"
          >
            {copied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
            {copied ? "Copied" : "Copy"}
          </button>
        </div>
      </div>
    </div>
  );
}
