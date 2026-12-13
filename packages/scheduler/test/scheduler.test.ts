import test from "node:test";
import assert from "node:assert/strict";
import {
  MODEL_PRESETS,
  computeWeightedSharding,
  applyManualLayerAllocation,
  reshardAfterDisconnect,
  type SwarmNodeProfile,
} from "../src/index.js";

const HETEROGENEOUS_NODES: SwarmNodeProfile[] = [
  {
    nodeId: "laptop-0",
    deviceName: "ThinkPad (Intel Iris)",
    gpuName: "Intel Iris Xe",
    vramBudgetMB: 4096,
    gflops: 900,
    hasWebGPU: true,
    isCoordinator: true,
  },
  {
    nodeId: "phone-1",
    deviceName: "Pixel 6 (Mali-G78)",
    gpuName: "Mali-G78",
    vramBudgetMB: 1536,
    gflops: 320,
    hasWebGPU: true,
  },
  {
    nodeId: "phone-2",
    deviceName: "Galaxy S20 (Adreno 650)",
    gpuName: "Adreno 650",
    vramBudgetMB: 1536,
    gflops: 300,
    hasWebGPU: true,
  },
  {
    nodeId: "phone-3",
    deviceName: "Redmi Note (Adreno 618)",
    gpuName: "Adreno 618",
    vramBudgetMB: 1024,
    gflops: 160,
    hasWebGPU: true,
  },
];

test("computeWeightedSharding produces contiguous non-overlapping coverage respecting 70% safe VRAM cap", () => {
  const model = MODEL_PRESETS.find((m) => m.id === "qwen2.5-1.5b-q4")!;
  assert.ok(model);

  const plan = computeWeightedSharding(HETEROGENEOUS_NODES, model);
  assert.equal(plan.modelId, model.id);
  assert.equal(plan.shards.length, 4);

  // Coordinator must be first (layerStart = 0)
  assert.equal(plan.shards[0]!.nodeId, "laptop-0");
  assert.equal(plan.shards[0]!.layerStart, 0);

  // Contiguous chain from 0 to numLayers - 1
  let expectedStart = 0;
  for (let i = 0; i < plan.shards.length; i++) {
    const s = plan.shards[i]!;
    assert.equal(s.layerStart, expectedStart);
    assert.ok(s.layerEnd >= s.layerStart);
    expectedStart = s.layerEnd + 1;

    // Never exceeds 70% safe VRAM cap
    const node = HETEROGENEOUS_NODES.find((n) => n.nodeId === s.nodeId)!;
    assert.ok(
      s.estimatedVramMB <= node.vramBudgetMB * 0.70 + 0.01,
      `Node ${s.nodeId} exceeded 70% safe VRAM cap (${s.estimatedVramMB} > ${node.vramBudgetMB * 0.7})`,
    );

    // Next peer link forms chain
    if (i < plan.shards.length - 1) {
      assert.equal(s.nextPeerId, plan.shards[i + 1]!.nodeId);
    } else {
      assert.equal(s.nextPeerId, null);
    }
  }
  assert.equal(expectedStart, model.numLayers);

  // Stronger laptop should carry more layers than weaker phone-3
  const laptopLayers = plan.shards[0]!.layerCount;
  const weakPhoneLayers = plan.shards[3]!.layerCount;
  assert.ok(laptopLayers > weakPhoneLayers);
});

test("computeWeightedSharding throws clear OOM error when cluster VRAM is insufficient", () => {
  const heavyModel = MODEL_PRESETS.find((m) => m.id === "qwen2.5-7b-q4")!;
  const tinyCluster: SwarmNodeProfile[] = [
    {
      nodeId: "old-phone",
      deviceName: "Old Android",
      gpuName: "Adreno 506",
      vramBudgetMB: 512,
      gflops: 50,
      hasWebGPU: true,
      isCoordinator: true,
    },
  ];
  assert.throws(() => computeWeightedSharding(tinyCluster, heavyModel), /insufficient|vram|memory/i);
});

test("applyManualLayerAllocation validates custom slider counts and rejects invalid sums or OOM", () => {
  const model = MODEL_PRESETS.find((m) => m.id === "smollm2-135m-q4")!;
  const nodes = HETEROGENEOUS_NODES.slice(0, 2);

  const custom = applyManualLayerAllocation(nodes, model, {
    "laptop-0": 20,
    "phone-1": model.numLayers - 20,
  });
  assert.equal(custom.shards[0]!.layerCount, 20);
  assert.equal(custom.shards[1]!.layerStart, 20);
  assert.equal(custom.shards[1]!.layerEnd, model.numLayers - 1);

  assert.throws(
    () => applyManualLayerAllocation(nodes, model, { "laptop-0": 5, "phone-1": 5 }),
    /sum|total|layers/i,
  );
});

test("reshardAfterDisconnect gracefully redistributes layers across surviving nodes", () => {
  const model = MODEL_PRESETS.find((m) => m.id === "qwen2.5-1.5b-q4")!;
  const resharded = reshardAfterDisconnect(HETEROGENEOUS_NODES, "phone-2", model);

  assert.equal(resharded.shards.length, 3);
  assert.equal(resharded.shards.some((s) => s.nodeId === "phone-2"), false);
  assert.equal(resharded.shards[0]!.layerStart, 0);
  assert.equal(resharded.shards[resharded.shards.length - 1]!.layerEnd, model.numLayers - 1);
});
