import type { ModelPreset } from "./models.js";

export const SAFE_VRAM_RATIO = 0.7;

export interface SwarmNodeProfile {
  nodeId: string;
  deviceName: string;
  gpuName: string;
  vramBudgetMB: number;
  gflops: number;
  hasWebGPU: boolean;
  isCoordinator?: boolean;
  batteryPct?: number;
}

export interface NodeShardAssignment {
  nodeId: string;
  deviceName: string;
  gpuName: string;
  stageIndex: number;
  layerStart: number;
  layerEnd: number;
  layerCount: number;
  hasEmbedding: boolean;
  hasLmHead: boolean;
  nextPeerId: string | null;
  estimatedVramMB: number;
  safeVramCapMB: number;
  utilizationPct: number;
}

export interface ShardingPlan {
  modelId: string;
  totalLayers: number;
  totalCombinedVramMB: number;
  totalEstimatedVramMB: number;
  shards: NodeShardAssignment[];
}

function perLayerMemoryMB(model: ModelPreset): number {
  const layerWeightsTotal = Math.max(
    1,
    model.totalWeightsMB - model.embeddingOverheadMB - model.lmHeadOverheadMB,
  );
  return layerWeightsTotal / model.numLayers + model.kvCachePerLayerMB;
}

function orderNodes(nodes: readonly SwarmNodeProfile[]): SwarmNodeProfile[] {
  if (nodes.length === 0) {
    throw new Error("Cannot shard model across 0 nodes.");
  }
  const coordinators = nodes.filter((n) => n.isCoordinator);
  const workers = nodes.filter((n) => !n.isCoordinator);

  workers.sort((a, b) => b.gflops * b.vramBudgetMB - a.gflops * a.vramBudgetMB);

  if (coordinators.length > 0) {
    return [coordinators[0]!, ...coordinators.slice(1), ...workers];
  }
  return workers;
}

function nodeOverheadMB(
  index: number,
  totalNodes: number,
  model: ModelPreset,
): number {
  let overhead = 0;
  if (index === 0) overhead += model.embeddingOverheadMB;
  if (index === totalNodes - 1) overhead += model.lmHeadOverheadMB;
  return overhead;
}

export function computeWeightedSharding(
  nodes: readonly SwarmNodeProfile[],
  model: ModelPreset,
): ShardingPlan {
  const ordered = orderNodes(nodes);
  const layerCostMB = perLayerMemoryMB(model);
  const n = ordered.length;

  const safeCaps = ordered.map((node) => node.vramBudgetMB * SAFE_VRAM_RATIO);
  const maxLayers = ordered.map((_, idx) => {
    const available = safeCaps[idx]! - nodeOverheadMB(idx, n, model);
    return Math.max(0, Math.floor(available / layerCostMB));
  });

  const totalCapacityLayers = maxLayers.reduce((acc, v) => acc + v, 0);
  if (totalCapacityLayers < model.numLayers) {
    const neededMB = Math.ceil(
      model.totalWeightsMB + model.numLayers * model.kvCachePerLayerMB,
    );
    const availableSafeMB = Math.floor(safeCaps.reduce((a, b) => a + b, 0));
    throw new Error(
      `Insufficient cluster VRAM for ${model.name}: requires ~${neededMB} MB, but cluster 70% safe cap is ${availableSafeMB} MB (fits ${totalCapacityLayers}/${model.numLayers} layers). Connect more devices or choose a smaller model.`,
    );
  }

  // Compute normalized composite weight: 60% compute (GFLOPS) + 40% safe VRAM
  const totalGflops = ordered.reduce((s, x) => s + Math.max(1, x.gflops), 0);
  const totalSafeVram = safeCaps.reduce((s, x) => s + Math.max(1, x), 0);
  const weights = ordered.map(
    (node, idx) =>
      0.6 * (Math.max(1, node.gflops) / totalGflops) +
      0.4 * (Math.max(1, safeCaps[idx]!) / totalSafeVram),
  );

  const counts = new Array<number>(n).fill(0);

  // Give every capable node at least 1 layer if enough layers exist
  let remaining = model.numLayers;
  if (remaining >= n) {
    for (let i = 0; i < n; i++) {
      if (maxLayers[i]! >= 1 && remaining > 0) {
        counts[i] = 1;
        remaining -= 1;
      }
    }
  }

  // Allocate remaining layers proportionally within each node's 70% safe VRAM ceiling
  while (remaining > 0) {
    let eligibleWeight = 0;
    for (let i = 0; i < n; i++) {
      if (counts[i]! < maxLayers[i]!) {
        eligibleWeight += weights[i]!;
      }
    }
    if (eligibleWeight <= 0) break;

    let allocatedInPass = 0;
    for (let i = 0; i < n && remaining > 0; i++) {
      const room = maxLayers[i]! - counts[i]!;
      if (room <= 0) continue;
      const share = Math.floor((weights[i]! / eligibleWeight) * remaining);
      const add = Math.min(room, share);
      if (add > 0) {
        counts[i]! += add;
        remaining -= add;
        allocatedInPass += add;
      }
    }

    // Remainder layers go to highest-weight nodes with remaining capacity
    if (allocatedInPass === 0 && remaining > 0) {
      const candidates = ordered
        .map((_, idx) => idx)
        .filter((idx) => counts[idx]! < maxLayers[idx]!)
        .sort((a, b) => weights[b]! - weights[a]!);

      for (const idx of candidates) {
        if (remaining <= 0) break;
        counts[idx]! += 1;
        remaining -= 1;
      }
    }
  }

  return buildPlanFromCounts(ordered, model, counts);
}

export function applyManualLayerAllocation(
  nodes: readonly SwarmNodeProfile[],
  model: ModelPreset,
  countsByNodeId: Record<string, number>,
): ShardingPlan {
  const ordered = orderNodes(nodes);
  const counts = ordered.map((node) => {
    const val = countsByNodeId[node.nodeId];
    if (typeof val !== "number" || !Number.isInteger(val) || val < 0) {
      throw new Error(
        `Invalid manual layer count for node "${node.nodeId}": expected integer >= 0.`,
      );
    }
    return val;
  });

  const sum = counts.reduce((a, b) => a + b, 0);
  if (sum !== model.numLayers) {
    throw new Error(
      `Manual layer allocation sum (${sum}) must equal model total layers (${model.numLayers}).`,
    );
  }

  const plan = buildPlanFromCounts(ordered, model, counts);
  for (const shard of plan.shards) {
    if (shard.estimatedVramMB > shard.safeVramCapMB + 0.01) {
      throw new Error(
        `Node "${shard.nodeId}" exceeds 70% safe VRAM cap (${shard.estimatedVramMB.toFixed(0)} MB > ${shard.safeVramCapMB.toFixed(0)} MB).`,
      );
    }
  }
  return plan;
}

export function reshardAfterDisconnect(
  nodes: readonly SwarmNodeProfile[],
  disconnectedNodeId: string,
  model: ModelPreset,
): ShardingPlan {
  const surviving = nodes.filter((n) => n.nodeId !== disconnectedNodeId);
  if (surviving.length === 0) {
    throw new Error("All swarm nodes disconnected; cannot reshard.");
  }
  const hasCoord = surviving.some((n) => n.isCoordinator);
  const normalized = hasCoord
    ? surviving
    : surviving.map((n, idx) => (idx === 0 ? { ...n, isCoordinator: true } : n));
  return computeWeightedSharding(normalized, model);
}

function buildPlanFromCounts(
  ordered: readonly SwarmNodeProfile[],
  model: ModelPreset,
  counts: readonly number[],
): ShardingPlan {
  const layerCostMB = perLayerMemoryMB(model);
  const activeIndices = counts
    .map((c, idx) => ({ c, idx }))
    .filter((item) => item.c > 0);

  const shards: NodeShardAssignment[] = [];
  let cursor = 0;

  for (let pos = 0; pos < activeIndices.length; pos++) {
    const { c, idx } = activeIndices[pos]!;
    const node = ordered[idx]!;
    const hasEmbedding = pos === 0;
    const hasLmHead = pos === activeIndices.length - 1;
    const overhead =
      (hasEmbedding ? model.embeddingOverheadMB : 0) +
      (hasLmHead ? model.lmHeadOverheadMB : 0);
    const estimatedVramMB = Number((overhead + c * layerCostMB).toFixed(1));
    const safeVramCapMB = Number((node.vramBudgetMB * SAFE_VRAM_RATIO).toFixed(1));
    const nextIdx = pos < activeIndices.length - 1 ? activeIndices[pos + 1]!.idx : null;

    shards.push({
      nodeId: node.nodeId,
      deviceName: node.deviceName,
      gpuName: node.gpuName,
      stageIndex: pos,
      layerStart: cursor,
      layerEnd: cursor + c - 1,
      layerCount: c,
      hasEmbedding,
      hasLmHead,
      nextPeerId: nextIdx !== null ? ordered[nextIdx]!.nodeId : null,
      estimatedVramMB,
      safeVramCapMB,
      utilizationPct: Number(
        Math.min(100, (estimatedVramMB / Math.max(1, node.vramBudgetMB)) * 100).toFixed(1),
      ),
    });

    cursor += c;
  }

  return {
    modelId: model.id,
    totalLayers: model.numLayers,
    totalCombinedVramMB: ordered.reduce((s, n) => s + n.vramBudgetMB, 0),
    totalEstimatedVramMB: Number(
      shards.reduce((s, x) => s + x.estimatedVramMB, 0).toFixed(1),
    ),
    shards,
  };
}
