export interface ModelPreset {
  id: string;
  name: string;
  tier: "micro" | "sweet-spot" | "heavy";
  architecture: "llama" | "qwen2" | "smollm";
  numLayers: number;
  hiddenDim: number;
  numHeads: number;
  numKvHeads: number;
  vocabSize: number;
  totalWeightsMB: number;
  embeddingOverheadMB: number;
  lmHeadOverheadMB: number;
  kvCachePerLayerMB: number;
  defaultUrl: string;
  recommendedNodes: string;
}

export const MODEL_PRESETS: readonly ModelPreset[] = [
  {
    id: "smollm2-135m-q4",
    name: "SmolLM2-135M-Instruct (Q4_0)",
    tier: "micro",
    architecture: "smollm",
    numLayers: 30,
    hiddenDim: 576,
    numHeads: 9,
    numKvHeads: 3,
    vocabSize: 49152,
    totalWeightsMB: 92,
    embeddingOverheadMB: 18,
    lmHeadOverheadMB: 18,
    kvCachePerLayerMB: 1.0,
    defaultUrl: "/models/smollm2-135m-q4.gguf",
    recommendedNodes: "1–2 devices (Fast Dev Demo)",
  },
  {
    id: "smollm2-360m-q4",
    name: "SmolLM2-360M-Instruct (Q4_0)",
    tier: "micro",
    architecture: "smollm",
    numLayers: 32,
    hiddenDim: 960,
    numHeads: 15,
    numKvHeads: 5,
    vocabSize: 49152,
    totalWeightsMB: 230,
    embeddingOverheadMB: 30,
    lmHeadOverheadMB: 30,
    kvCachePerLayerMB: 1.8,
    defaultUrl: "/models/smollm2-360m-q4.gguf",
    recommendedNodes: "2–3 idle phones",
  },
  {
    id: "qwen2.5-1.5b-q4",
    name: "Qwen2.5-1.5B-Instruct (Q4_0)",
    tier: "sweet-spot",
    architecture: "qwen2",
    numLayers: 28,
    hiddenDim: 1536,
    numHeads: 12,
    numKvHeads: 2,
    vocabSize: 151936,
    totalWeightsMB: 980,
    embeddingOverheadMB: 110,
    lmHeadOverheadMB: 110,
    kvCachePerLayerMB: 3.5,
    defaultUrl: "/models/qwen2.5-1.5b-instruct-q4_0.gguf",
    recommendedNodes: "3–4 phones + 1 laptop (Sweet Spot)",
  },
  {
    id: "llama-3.2-3b-q4",
    name: "Llama-3.2-3B-Instruct (Q4_0)",
    tier: "sweet-spot",
    architecture: "llama",
    numLayers: 28,
    hiddenDim: 3072,
    numHeads: 24,
    numKvHeads: 8,
    vocabSize: 128256,
    totalWeightsMB: 1920,
    embeddingOverheadMB: 180,
    lmHeadOverheadMB: 180,
    kvCachePerLayerMB: 6.0,
    defaultUrl: "/models/llama-3.2-3b-instruct-q4_0.gguf",
    recommendedNodes: "4 phones + 1 laptop",
  },
  {
    id: "qwen2.5-7b-q4",
    name: "Qwen2.5-7B-Instruct (Q4_0)",
    tier: "heavy",
    architecture: "qwen2",
    numLayers: 28,
    hiddenDim: 3584,
    numHeads: 28,
    numKvHeads: 4,
    vocabSize: 152064,
    totalWeightsMB: 4400,
    embeddingOverheadMB: 260,
    lmHeadOverheadMB: 260,
    kvCachePerLayerMB: 10.0,
    defaultUrl: "/models/qwen2.5-7b-instruct-q4_0.gguf",
    recommendedNodes: "5+ devices (Heavy Showcase)",
  },
];

export function getModelPreset(modelId: string): ModelPreset {
  const found = MODEL_PRESETS.find((m) => m.id === modelId);
  if (!found) {
    throw new Error(`Unknown model preset "${modelId}".`);
  }
  return found;
}
