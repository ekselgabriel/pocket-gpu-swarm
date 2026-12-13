import crypto from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { WebSocketServer, WebSocket } from "ws";

const ROOM_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
const MAX_WS_PAYLOAD_BYTES = 64 * 1024; // 64 KB anti-DoS cap for SDP/ICE JSON
const MAX_ROOMS = 256;
const MAX_PEERS_PER_ROOM = 16;

function generateRoomCode(): string {
  const bytes = crypto.randomBytes(4);
  let out = "";
  for (let i = 0; i < 4; i++) {
    out += ROOM_ALPHABET[bytes[i]! % ROOM_ALPHABET.length];
  }
  return out;
}

export interface SignalingServerOptions {
  port?: number;
  host?: string;
  modelsDir?: string;
  webDistDir?: string;
}

export interface RunningSignalingServer {
  port: number;
  host: string;
  httpUrl: string;
  wsUrl: string;
  close: () => Promise<void>;
}

const MIME_TYPES: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".svg": "image/svg+xml",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".ico": "image/x-icon",
};

interface RoomState {
  code: string;
  peers: Map<string, WebSocket>;
}

function sendJson(ws: WebSocket, payload: unknown): void {
  if (ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(payload));
  }
}

function serveModelRange(
  req: http.IncomingMessage,
  res: http.ServerResponse,
  modelsDir: string,
  rawName: string,
): void {
  let decoded: string;
  try {
    decoded = decodeURIComponent(rawName);
  } catch {
    res.writeHead(400, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ error: "Invalid filename encoding" }));
    return;
  }

  // Strict single-segment filename check: prevents path traversal
  if (
    !decoded ||
    decoded.includes("/") ||
    decoded.includes("\\") ||
    decoded.includes("..") ||
    decoded.includes("\0")
  ) {
    res.writeHead(403, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ error: "Forbidden model path" }));
    return;
  }

  const absModels = path.resolve(modelsDir);
  const target = path.resolve(absModels, decoded);
  if (!target.startsWith(absModels + path.sep) || !fs.existsSync(target)) {
    res.writeHead(404, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ error: "Model file not found" }));
    return;
  }

  const stat = fs.statSync(target);
  if (!stat.isFile()) {
    res.writeHead(404);
    res.end();
    return;
  }

  const total = stat.size;
  const corsHeaders: Record<string, string> = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Expose-Headers": "Content-Range, Content-Length, Accept-Ranges",
    "Accept-Ranges": "bytes",
    "Content-Type": "application/octet-stream",
  };

  const rangeHeader = req.headers.range;
  if (rangeHeader) {
    const match = /^bytes=(\d+)-(\d*)$/.exec(rangeHeader.trim());
    if (!match) {
      res.writeHead(416, { ...corsHeaders, "Content-Range": `bytes */${total}` });
      res.end();
      return;
    }
    const start = Number(match[1]);
    const end = match[2] ? Math.min(total - 1, Number(match[2])) : total - 1;
    if (start >= total || start > end || start < 0) {
      res.writeHead(416, { ...corsHeaders, "Content-Range": `bytes */${total}` });
      res.end();
      return;
    }

    const chunkSize = end - start + 1;
    res.writeHead(206, {
      ...corsHeaders,
      "Content-Range": `bytes ${start}-${end}/${total}`,
      "Content-Length": String(chunkSize),
    });
    if (req.method === "HEAD") {
      res.end();
      return;
    }
    fs.createReadStream(target, { start, end }).pipe(res);
    return;
  }

  res.writeHead(200, {
    ...corsHeaders,
    "Content-Length": String(total),
  });
  if (req.method === "HEAD") {
    res.end();
    return;
  }
  fs.createReadStream(target).pipe(res);
}

export async function startSignalingServer(
  opts: SignalingServerOptions = {},
): Promise<RunningSignalingServer> {
  const host = opts.host ?? "0.0.0.0";
  const requestedPort = opts.port ?? 8787;
  const modelsDir = opts.modelsDir ? path.resolve(opts.modelsDir) : path.resolve("models");
  const webDistDir = opts.webDistDir ? path.resolve(opts.webDistDir) : null;

  const rooms = new Map<string, RoomState>();

  const server = http.createServer((req, res) => {
    const urlPath = (req.url ?? "/").split("?")[0] ?? "/";

    if (req.method === "OPTIONS") {
      res.writeHead(204, {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
        "Access-Control-Allow-Headers": "Range, Content-Type",
      });
      res.end();
      return;
    }

    if (urlPath === "/api/health") {
      res.writeHead(200, {
        "Content-Type": "application/json",
        "Access-Control-Allow-Origin": "*",
      });
      res.end(
        JSON.stringify({
          ok: true,
          service: "pocket-gpu-swarm-signaling",
          activeRooms: rooms.size,
        }),
      );
      return;
    }

    if (urlPath.startsWith("/models/")) {
      serveModelRange(req, res, modelsDir, urlPath.slice("/models/".length));
      return;
    }

    // Serve built web app if available
    if (webDistDir && fs.existsSync(webDistDir)) {
      const safeSub = urlPath === "/" ? "index.html" : urlPath.replace(/^\/+/, "");
      if (!safeSub.includes("..")) {
        const candidate = path.resolve(webDistDir, safeSub);
        const target =
          candidate.startsWith(webDistDir) &&
          fs.existsSync(candidate) &&
          fs.statSync(candidate).isFile()
            ? candidate
            : path.join(webDistDir, "index.html");
        if (fs.existsSync(target)) {
          const ext = path.extname(target).toLowerCase();
          res.writeHead(200, {
            "Content-Type": MIME_TYPES[ext] ?? "application/octet-stream",
          });
          fs.createReadStream(target).pipe(res);
          return;
        }
      }
    }

    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(
      JSON.stringify({
        service: "pocket-gpu-swarm signaling server",
        endpoints: ["/api/health", "/models/:filename", "ws://"],
      }),
    );
  });

  const wss = new WebSocketServer({
    server,
    maxPayload: MAX_WS_PAYLOAD_BYTES,
  });

  wss.on("connection", (ws) => {
    let joinedRoom: string | null = null;
    let joinedNodeId: string | null = null;

    ws.on("message", (raw) => {
      let msg: Record<string, unknown>;
      try {
        msg = JSON.parse(raw.toString()) as Record<string, unknown>;
      } catch {
        sendJson(ws, { type: "ERROR", message: "Invalid JSON message." });
        return;
      }

      const type = String(msg.type ?? "");
      if (type === "CREATE_ROOM") {
        const nodeId = String(msg.nodeId ?? "").trim();
        if (!nodeId || nodeId.length > 64) {
          sendJson(ws, { type: "ERROR", message: "Valid nodeId (1-64 chars) required." });
          return;
        }
        if (rooms.size >= MAX_ROOMS) {
          sendJson(ws, { type: "ERROR", message: "Server room capacity reached." });
          return;
        }
        let code = generateRoomCode();
        while (rooms.has(code)) {
          code = generateRoomCode();
        }
        const room: RoomState = { code, peers: new Map([[nodeId, ws]]) };
        rooms.set(code, room);
        joinedRoom = code;
        joinedNodeId = nodeId;
        sendJson(ws, { type: "ROOM_CREATED", roomCode: code, nodeId });
        return;
      }

      if (type === "JOIN_ROOM") {
        const roomCode = String(msg.roomCode ?? "").toUpperCase().trim();
        const nodeId = String(msg.nodeId ?? "").trim();
        const room = rooms.get(roomCode);
        if (!room) {
          sendJson(ws, { type: "ERROR", message: `Room "${roomCode}" not found.` });
          return;
        }
        if (!nodeId || nodeId.length > 64) {
          sendJson(ws, { type: "ERROR", message: "Valid nodeId (1-64 chars) required." });
          return;
        }
        if (room.peers.has(nodeId)) {
          sendJson(ws, {
            type: "ERROR",
            message: `Node ID "${nodeId}" is already in use in room ${roomCode}.`,
          });
          return;
        }
        if (room.peers.size >= MAX_PEERS_PER_ROOM) {
          sendJson(ws, {
            type: "ERROR",
            message: `Room ${roomCode} is full (max ${MAX_PEERS_PER_ROOM} peers).`,
          });
          return;
        }

        const existingPeers = Array.from(room.peers.keys());
        room.peers.set(nodeId, ws);
        joinedRoom = roomCode;
        joinedNodeId = nodeId;

        sendJson(ws, {
          type: "ROOM_JOINED",
          roomCode,
          nodeId,
          peers: existingPeers,
        });

        for (const [peerId, peerWs] of room.peers.entries()) {
          if (peerId !== nodeId) {
            sendJson(peerWs, { type: "PEER_JOINED", roomCode, nodeId });
          }
        }
        return;
      }

      if (type === "SIGNAL") {
        const roomCode = String(msg.roomCode ?? "").toUpperCase();
        const to = String(msg.to ?? "");
        const from = String(msg.from ?? "");
        if (!joinedRoom || joinedRoom !== roomCode || joinedNodeId !== from) {
          sendJson(ws, { type: "ERROR", message: "Unauthorized cross-room signal rejected." });
          return;
        }
        const room = rooms.get(roomCode);
        const targetWs = room?.peers.get(to);
        if (targetWs) {
          sendJson(targetWs, {
            type: "SIGNAL",
            roomCode,
            from,
            to,
            payload: msg.payload,
          });
        }
        return;
      }
    });

    ws.on("close", () => {
      if (!joinedRoom || !joinedNodeId) return;
      const room = rooms.get(joinedRoom);
      if (!room) return;
      room.peers.delete(joinedNodeId);
      for (const peerWs of room.peers.values()) {
        sendJson(peerWs, {
          type: "PEER_LEFT",
          roomCode: joinedRoom,
          nodeId: joinedNodeId,
        });
      }
      if (room.peers.size === 0) {
        rooms.delete(joinedRoom);
      }
    });
  });

  await new Promise<void>((resolve) => {
    server.listen(requestedPort, host, () => resolve());
  });

  const addr = server.address();
  const actualPort = typeof addr === "object" && addr ? addr.port : requestedPort;
  const connectHost = host === "0.0.0.0" ? "127.0.0.1" : host;

  return {
    port: actualPort,
    host,
    httpUrl: `http://${connectHost}:${actualPort}`,
    wsUrl: `ws://${connectHost}:${actualPort}`,
    async close() {
      for (const client of wss.clients) {
        client.terminate();
      }
      await new Promise<void>((resolve) => wss.close(() => resolve()));
      await new Promise<void>((resolve) => server.close(() => resolve()));
    },
  };
}
