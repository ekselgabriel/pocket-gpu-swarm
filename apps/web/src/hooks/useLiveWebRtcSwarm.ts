import { useCallback, useEffect, useRef, useState } from "react";
import { TensorDType, type ControlMessage } from "@pgsw/protocol";
import { profileLocalDevice } from "@pgsw/scheduler";
import {
  SwarmPeerLink,
  createLanRtcConfig,
  type DataChannelLike,
} from "@pgsw/webrtc-mesh";

export interface LivePeerInfo {
  peerId: string;
  deviceName: string;
  gpuName: string;
  vramBudgetMB: number;
  connected: boolean;
  lastTensorBytes: number;
  lastPingMs: number | null;
}

export function useLiveWebRtcSwarm() {
  const [signalingUrl, setSignalingUrl] = useState<string>(() => {
    if (typeof window === "undefined") return "ws://localhost:8787";
    const host = window.location.hostname || "localhost";
    return `ws://${host}:8787`;
  });
  const [nodeId] = useState<string>(
    () => `node-${Math.random().toString(36).slice(2, 6)}`,
  );
  const [wsConnected, setWsConnected] = useState(false);
  const [roomCode, setRoomCode] = useState<string | null>(null);
  const [role, setRole] = useState<"idle" | "master" | "worker">("idle");
  const [peers, setPeers] = useState<LivePeerInfo[]>([]);
  const [logs, setLogs] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const pcsRef = useRef<Map<string, RTCPeerConnection>>(new Map());
  const linksRef = useRef<Map<string, SwarmPeerLink>>(new Map());
  const roomRef = useRef<string | null>(null);

  const log = useCallback((line: string) => {
    setLogs((prev) => [`[${new Date().toLocaleTimeString()}] ${line}`, ...prev].slice(0, 24));
  }, []);

  const attachPeerLink = useCallback(
    async (
      peerId: string,
      controlCh: RTCDataChannel,
      tensorCh: RTCDataChannel,
    ) => {
      const link = new SwarmPeerLink(
        peerId,
        controlCh as unknown as DataChannelLike,
        tensorCh as unknown as DataChannelLike,
      );
      linksRef.current.set(peerId, link);

      link.onControl((msg: ControlMessage) => {
        if (msg.type === "HELLO") {
          setPeers((prev) => {
            const exists = prev.some((p) => p.peerId === peerId);
            const next: LivePeerInfo = {
              peerId,
              deviceName: msg.deviceName,
              gpuName: msg.gpuName,
              vramBudgetMB: msg.vramBudgetMB,
              connected: true,
              lastTensorBytes: 0,
              lastPingMs: null,
            };
            return exists
              ? prev.map((p) => (p.peerId === peerId ? next : p))
              : [...prev, next];
          });
          log(`Peer ${peerId} identified: ${msg.deviceName} (${msg.vramBudgetMB} MB)`);
        }
      });

      link.onTensor((tensor) => {
        setPeers((prev) =>
          prev.map((p) =>
            p.peerId === peerId ? { ...p, lastTensorBytes: tensor.rawBytes } : p,
          ),
        );
        log(
          `Received PGSW binary tensor from ${peerId}: ${(tensor.rawBytes / 1024).toFixed(1)} KB (seq=${tensor.seqLen}x${tensor.hiddenDim})`,
        );
      });

      link.onClose(() => {
        linksRef.current.delete(peerId);
        setPeers((prev) => prev.filter((p) => p.peerId !== peerId));
        log(`WebRTC link closed with ${peerId}`);
      });

      const sendHello = async () => {
        if (controlCh.readyState !== "open") return;
        const prof = await profileLocalDevice(nodeId, role === "master");
        link.sendControl({
          type: "HELLO",
          nodeId,
          deviceName: prof.deviceName,
          gpuName: prof.gpuName,
          vramBudgetMB: prof.vramBudgetMB,
          gflops: prof.gflops,
          hasWebGPU: prof.hasWebGPU,
        });
      };

      if (controlCh.readyState === "open") {
        void sendHello();
      } else {
        controlCh.onopen = () => void sendHello();
      }
    },
    [log, nodeId, role],
  );

  const createPeerConnection = useCallback(
    (peerId: string, initiator: boolean): RTCPeerConnection => {
      const pc = new RTCPeerConnection(createLanRtcConfig());
      pcsRef.current.set(peerId, pc);

      pc.onicecandidate = (ev) => {
        if (ev.candidate && wsRef.current?.readyState === WebSocket.OPEN && roomRef.current) {
          wsRef.current.send(
            JSON.stringify({
              type: "SIGNAL",
              roomCode: roomRef.current,
              from: nodeId,
              to: peerId,
              payload: { candidate: ev.candidate },
            }),
          );
        }
      };

      if (initiator) {
        const controlCh = pc.createDataChannel("control", { ordered: true });
        const tensorCh = pc.createDataChannel("tensor", { ordered: true });
        tensorCh.binaryType = "arraybuffer";
        void attachPeerLink(peerId, controlCh, tensorCh);
      } else {
        let controlCh: RTCDataChannel | null = null;
        let tensorCh: RTCDataChannel | null = null;
        pc.ondatachannel = (ev) => {
          if (ev.channel.label === "control") controlCh = ev.channel;
          if (ev.channel.label === "tensor") {
            tensorCh = ev.channel;
            tensorCh.binaryType = "arraybuffer";
          }
          if (controlCh && tensorCh) {
            void attachPeerLink(peerId, controlCh, tensorCh);
          }
        };
      }

      return pc;
    },
    [attachPeerLink, nodeId],
  );

  const disconnect = useCallback(() => {
    for (const link of linksRef.current.values()) link.close();
    for (const pc of pcsRef.current.values()) pc.close();
    linksRef.current.clear();
    pcsRef.current.clear();
    wsRef.current?.close();
    wsRef.current = null;
    roomRef.current = null;
    setWsConnected(false);
    setRoomCode(null);
    setRole("idle");
    setPeers([]);
  }, []);

  const connectAndRun = useCallback(
    (action: { kind: "create" } | { kind: "join"; code: string }) => {
      disconnect();
      setError(null);
      try {
        const ws = new WebSocket(signalingUrl);
        wsRef.current = ws;

        ws.onopen = () => {
          setWsConnected(true);
          if (action.kind === "create") {
            setRole("master");
            ws.send(JSON.stringify({ type: "CREATE_ROOM", nodeId }));
          } else {
            setRole("worker");
            ws.send(
              JSON.stringify({
                type: "JOIN_ROOM",
                roomCode: action.code.toUpperCase().trim(),
                nodeId,
              }),
            );
          }
        };

        ws.onerror = () => {
          setError(
            `Could not connect to signaling server at ${signalingUrl}. Start it with "npm run dev:signaling".`,
          );
        };

        ws.onclose = () => {
          setWsConnected(false);
        };

        ws.onmessage = async (ev) => {
          const msg = JSON.parse(String(ev.data)) as Record<string, unknown>;
          if (msg.type === "ERROR") {
            setError(String(msg.message));
            return;
          }
          if (msg.type === "ROOM_CREATED") {
            const code = String(msg.roomCode);
            roomRef.current = code;
            setRoomCode(code);
            log(`Created LAN WebRTC room ${code}`);
            return;
          }
          if (msg.type === "ROOM_JOINED") {
            const code = String(msg.roomCode);
            roomRef.current = code;
            setRoomCode(code);
            log(`Joined LAN WebRTC room ${code}`);
            return;
          }
          if (msg.type === "PEER_JOINED") {
            const peerId = String(msg.nodeId);
            log(`Peer ${peerId} joined room — sending WebRTC offer...`);
            const pc = createPeerConnection(peerId, true);
            const offer = await pc.createOffer();
            await pc.setLocalDescription(offer);
            ws.send(
              JSON.stringify({
                type: "SIGNAL",
                roomCode: roomRef.current,
                from: nodeId,
                to: peerId,
                payload: { sdp: offer },
              }),
            );
            return;
          }
          if (msg.type === "SIGNAL") {
            const from = String(msg.from);
            const payload = msg.payload as {
              sdp?: RTCSessionDescriptionInit;
              candidate?: RTCIceCandidateInit;
            };
            let pc = pcsRef.current.get(from);
            if (!pc) {
              pc = createPeerConnection(from, false);
            }
            if (payload.sdp) {
              await pc.setRemoteDescription(payload.sdp);
              if (payload.sdp.type === "offer") {
                const answer = await pc.createAnswer();
                await pc.setLocalDescription(answer);
                ws.send(
                  JSON.stringify({
                    type: "SIGNAL",
                    roomCode: roomRef.current,
                    from: nodeId,
                    to: from,
                    payload: { sdp: answer },
                  }),
                );
              }
            } else if (payload.candidate) {
              await pc.addIceCandidate(payload.candidate);
            }
          }
        };
      } catch (err) {
        setError((err as Error).message);
      }
    },
    [createPeerConnection, disconnect, log, nodeId, signalingUrl],
  );

  const sendBinaryTensorPing = useCallback(async () => {
    const entries = Array.from(linksRef.current.entries());
    if (entries.length === 0) {
      setError("No connected WebRTC peers yet. Open a second browser tab and join this room.");
      return;
    }
    const seqLen = 16;
    const hiddenDim = 512;
    const data = new Float32Array(seqLen * hiddenDim);
    for (let i = 0; i < data.length; i++) data[i] = Math.sin(i * 0.1);

    for (const [peerId, link] of entries) {
      const t0 = performance.now();
      const res = await link.sendTensor({
        requestId: Math.floor(Date.now() % 100000),
        sequenceStep: 0,
        seqLen,
        hiddenDim,
        dtype: TensorDType.FP16,
        isPrefill: false,
        data,
      });
      const elapsed = Number((performance.now() - t0).toFixed(1));
      setPeers((prev) =>
        prev.map((p) => (p.peerId === peerId ? { ...p, lastPingMs: elapsed } : p)),
      );
      log(
        `Sent PGSW binary tensor to ${peerId}: ${(res.bytes / 1024).toFixed(1)} KB (${res.chunks} chunks) in ${elapsed} ms`,
      );
    }
  }, [log]);

  useEffect(() => () => disconnect(), [disconnect]);

  return {
    nodeId,
    signalingUrl,
    setSignalingUrl,
    wsConnected,
    roomCode,
    role,
    peers,
    logs,
    error,
    createRoom: () => connectAndRun({ kind: "create" }),
    joinRoom: (code: string) => connectAndRun({ kind: "join", code }),
    disconnect,
    sendBinaryTensorPing,
  };
}
