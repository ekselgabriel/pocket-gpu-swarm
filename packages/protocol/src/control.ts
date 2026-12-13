export type WireQuant = "fp16" | "int8";

export type ControlMessage =
  | {
      type: "HELLO";
      nodeId: string;
      deviceName: string;
      gpuName: string;
      vramBudgetMB: number;
      gflops: number;
      hasWebGPU: boolean;
      isCoordinator?: boolean;
    }
  | {
      type: "ASSIGN_SHARD";
      modelId: string;
      modelUrl: string;
      layerStart: number;
      layerEnd: number;
      nextPeerId: string | null;
      quantWire: WireQuant;
    }
  | {
      type: "SHARD_PROGRESS";
      nodeId: string;
      bytesLoaded: number;
      bytesTotal: number;
      ready: boolean;
      cached?: boolean;
    }
  | {
      type: "INFERENCE_START";
      requestId: string;
      promptTokens: number[];
      maxTokens: number;
      temperature: number;
      topP?: number;
    }
  | {
      type: "TOKEN_EMIT";
      requestId: string;
      tokenId: number;
      step: number;
      computeMs: number;
      netMs: number;
    }
  | {
      type: "INFERENCE_ABORT";
      requestId: string;
    }
  | {
      type: "HEARTBEAT";
      nodeId: string;
      ts: number;
      batteryPct?: number;
      vramUsedMB?: number;
      throttled?: boolean;
    };

export type SignalingMessage =
  | { type: "CREATE_ROOM"; nodeId: string }
  | { type: "ROOM_CREATED"; roomCode: string; nodeId: string }
  | { type: "JOIN_ROOM"; roomCode: string; nodeId: string }
  | { type: "ROOM_JOINED"; roomCode: string; nodeId: string; peers: string[] }
  | { type: "PEER_JOINED"; roomCode: string; nodeId: string }
  | { type: "PEER_LEFT"; roomCode: string; nodeId: string }
  | {
      type: "SIGNAL";
      roomCode: string;
      from: string;
      to: string;
      payload: unknown;
    }
  | { type: "ERROR"; message: string };

const VALID_CONTROL_TYPES = new Set<ControlMessage["type"]>([
  "HELLO",
  "ASSIGN_SHARD",
  "SHARD_PROGRESS",
  "INFERENCE_START",
  "TOKEN_EMIT",
  "INFERENCE_ABORT",
  "HEARTBEAT",
]);

function assertString(obj: Record<string, unknown>, key: string): string {
  const val = obj[key];
  if (typeof val !== "string" || val.length === 0) {
    throw new Error(`Invalid ControlMessage: "${key}" must be a non-empty string.`);
  }
  return val;
}

function assertFiniteNumber(obj: Record<string, unknown>, key: string): number {
  const val = obj[key];
  if (typeof val !== "number" || !Number.isFinite(val)) {
    throw new Error(`Invalid ControlMessage: "${key}" must be a finite number.`);
  }
  return val;
}

export function parseControlMessage(raw: string): ControlMessage {
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch (err) {
    throw new Error(`Invalid ControlMessage JSON: ${(err as Error).message}`);
  }

  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error("Invalid ControlMessage: expected JSON object.");
  }

  const obj = parsed as Record<string, unknown>;
  const type = obj.type as ControlMessage["type"];
  if (!VALID_CONTROL_TYPES.has(type)) {
    throw new Error(`Unknown ControlMessage type: "${String(obj.type)}".`);
  }

  switch (type) {
    case "HELLO":
      assertString(obj, "nodeId");
      assertString(obj, "deviceName");
      assertString(obj, "gpuName");
      assertFiniteNumber(obj, "vramBudgetMB");
      assertFiniteNumber(obj, "gflops");
      if (typeof obj.hasWebGPU !== "boolean") {
        throw new Error('Invalid HELLO: "hasWebGPU" must be boolean.');
      }
      return obj as unknown as ControlMessage;

    case "ASSIGN_SHARD":
      assertString(obj, "modelId");
      assertString(obj, "modelUrl");
      assertFiniteNumber(obj, "layerStart");
      assertFiniteNumber(obj, "layerEnd");
      if (obj.nextPeerId !== null && typeof obj.nextPeerId !== "string") {
        throw new Error('Invalid ASSIGN_SHARD: "nextPeerId" must be string or null.');
      }
      if (obj.quantWire !== "fp16" && obj.quantWire !== "int8") {
        throw new Error('Invalid ASSIGN_SHARD: "quantWire" must be "fp16" or "int8".');
      }
      return obj as unknown as ControlMessage;

    case "SHARD_PROGRESS":
      assertString(obj, "nodeId");
      assertFiniteNumber(obj, "bytesLoaded");
      assertFiniteNumber(obj, "bytesTotal");
      if (typeof obj.ready !== "boolean") {
        throw new Error('Invalid SHARD_PROGRESS: "ready" must be boolean.');
      }
      return obj as unknown as ControlMessage;

    case "INFERENCE_START":
      assertString(obj, "requestId");
      if (!Array.isArray(obj.promptTokens)) {
        throw new Error('Invalid INFERENCE_START: "promptTokens" must be number[].');
      }
      assertFiniteNumber(obj, "maxTokens");
      assertFiniteNumber(obj, "temperature");
      return obj as unknown as ControlMessage;

    case "TOKEN_EMIT":
      assertString(obj, "requestId");
      assertFiniteNumber(obj, "tokenId");
      assertFiniteNumber(obj, "step");
      assertFiniteNumber(obj, "computeMs");
      assertFiniteNumber(obj, "netMs");
      return obj as unknown as ControlMessage;

    case "INFERENCE_ABORT":
      assertString(obj, "requestId");
      return obj as unknown as ControlMessage;

    case "HEARTBEAT":
      assertString(obj, "nodeId");
      assertFiniteNumber(obj, "ts");
      return obj as unknown as ControlMessage;
  }
}

export function serializeControlMessage(msg: ControlMessage): string {
  return JSON.stringify(msg);
}
