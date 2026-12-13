export interface TinyModelConfig {
  vocabSize: number;
  hiddenDim: number;
  intermediateDim: number;
  numLayers: number;
  numHeads: number;
  numKvHeads: number;
  maxSeqLen: number;
  ropeTheta?: number;
  rmsEps?: number;
  seed?: number;
}

export interface TransformerLayerWeights {
  attnNorm: Float32Array;
  wq: Float32Array; // [hiddenDim, hiddenDim]
  wk: Float32Array; // [kvDim, hiddenDim]
  wv: Float32Array; // [kvDim, hiddenDim]
  wo: Float32Array; // [hiddenDim, hiddenDim]
  ffnNorm: Float32Array;
  wGate: Float32Array; // [intermediateDim, hiddenDim]
  wUp: Float32Array; // [intermediateDim, hiddenDim]
  wDown: Float32Array; // [hiddenDim, intermediateDim]
}

export interface TransformerModelWeights {
  config: Required<TinyModelConfig>;
  tokenEmbedding: Float32Array; // [vocabSize, hiddenDim]
  layers: TransformerLayerWeights[];
  finalNorm: Float32Array; // [hiddenDim]
  lmHead: Float32Array; // [vocabSize, hiddenDim]
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randMatrix(len: number, scale: number, rng: () => number): Float32Array {
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    out[i] = (rng() * 2 - 1) * scale;
  }
  return out;
}

export function createTinyTestModel(partial: TinyModelConfig): TransformerModelWeights {
  const config: Required<TinyModelConfig> = {
    ropeTheta: 10_000,
    rmsEps: 1e-5,
    seed: 42,
    ...partial,
  };

  if (config.hiddenDim % config.numHeads !== 0) {
    throw new Error("hiddenDim must be divisible by numHeads");
  }
  if (config.numHeads % config.numKvHeads !== 0) {
    throw new Error("numHeads must be divisible by numKvHeads");
  }

  const rng = mulberry32(config.seed);
  const headDim = config.hiddenDim / config.numHeads;
  const kvDim = config.numKvHeads * headDim;
  const scale = 1 / Math.sqrt(config.hiddenDim);

  const layers: TransformerLayerWeights[] = [];
  for (let l = 0; l < config.numLayers; l++) {
    const attnNorm = new Float32Array(config.hiddenDim).fill(1);
    const ffnNorm = new Float32Array(config.hiddenDim).fill(1);
    layers.push({
      attnNorm,
      wq: randMatrix(config.hiddenDim * config.hiddenDim, scale, rng),
      wk: randMatrix(kvDim * config.hiddenDim, scale, rng),
      wv: randMatrix(kvDim * config.hiddenDim, scale, rng),
      wo: randMatrix(config.hiddenDim * config.hiddenDim, scale, rng),
      ffnNorm,
      wGate: randMatrix(config.intermediateDim * config.hiddenDim, scale, rng),
      wUp: randMatrix(config.intermediateDim * config.hiddenDim, scale, rng),
      wDown: randMatrix(config.hiddenDim * config.intermediateDim, scale, rng),
    });
  }

  return {
    config,
    tokenEmbedding: randMatrix(config.vocabSize * config.hiddenDim, 0.2, rng),
    layers,
    finalNorm: new Float32Array(config.hiddenDim).fill(1),
    lmHead: randMatrix(config.vocabSize * config.hiddenDim, scale, rng),
  };
}

function rmsNorm(
  x: Float32Array,
  weight: Float32Array,
  eps: number,
): Float32Array {
  let sumSq = 0;
  for (let i = 0; i < x.length; i++) {
    sumSq += x[i]! * x[i]!;
  }
  const invRms = 1 / Math.sqrt(sumSq / x.length + eps);
  const out = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) {
    out[i] = x[i]! * invRms * weight[i]!;
  }
  return out;
}

function matvec(
  weight: Float32Array,
  x: Float32Array,
  outDim: number,
  inDim: number,
): Float32Array {
  const out = new Float32Array(outDim);
  for (let r = 0; r < outDim; r++) {
    let acc = 0;
    const base = r * inDim;
    for (let c = 0; c < inDim; c++) {
      acc += weight[base + c]! * x[c]!;
    }
    out[r] = acc;
  }
  return out;
}

function applyRoPE(
  vec: Float32Array,
  numHeads: number,
  headDim: number,
  pos: number,
  theta: number,
): void {
  const half = headDim / 2;
  for (let h = 0; h < numHeads; h++) {
    const base = h * headDim;
    for (let i = 0; i < half; i++) {
      const freq = 1 / Math.pow(theta, (2 * i) / headDim);
      const angle = pos * freq;
      const cos = Math.cos(angle);
      const sin = Math.sin(angle);
      const x0 = vec[base + i]!;
      const x1 = vec[base + i + half]!;
      vec[base + i] = x0 * cos - x1 * sin;
      vec[base + i + half] = x0 * sin + x1 * cos;
    }
  }
}

export interface StageConfig {
  layerStart: number;
  layerEnd: number;
  hasEmbedding: boolean;
  hasLmHead: boolean;
}

interface LayerKvCache {
  k: Float32Array; // [maxSeqLen, kvDim]
  v: Float32Array; // [maxSeqLen, kvDim]
}

export class TransformerStageRunner {
  private readonly model: TransformerModelWeights;
  public readonly stage: StageConfig;
  private readonly kvCaches: LayerKvCache[];

  constructor(model: TransformerModelWeights, stage: StageConfig) {
    this.model = model;
    this.stage = stage;

    const headDim = model.config.hiddenDim / model.config.numHeads;
    const kvDim = model.config.numKvHeads * headDim;
    const layerCount = stage.layerEnd - stage.layerStart + 1;
    this.kvCaches = Array.from({ length: layerCount }, () => ({
      k: new Float32Array(model.config.maxSeqLen * kvDim),
      v: new Float32Array(model.config.maxSeqLen * kvDim),
    }));
  }

  resetCache(): void {
    for (const cache of this.kvCaches) {
      cache.k.fill(0);
      cache.v.fill(0);
    }
  }

  forwardTokens(tokens: readonly number[], startPos: number): Float32Array {
    if (!this.stage.hasEmbedding) {
      throw new Error("forwardTokens called on a non-coordinator stage without token embedding.");
    }
    const { hiddenDim, vocabSize } = this.model.config;
    const hidden = new Float32Array(tokens.length * hiddenDim);

    for (let t = 0; t < tokens.length; t++) {
      const tokId = Math.max(0, Math.min(vocabSize - 1, tokens[t]!));
      const srcBase = tokId * hiddenDim;
      hidden.set(
        this.model.tokenEmbedding.subarray(srcBase, srcBase + hiddenDim),
        t * hiddenDim,
      );
    }

    return this.forwardHidden(hidden, tokens.length, startPos);
  }

  forwardHidden(
    inputHidden: Float32Array,
    seqLen: number,
    startPos: number,
  ): Float32Array {
    const cfg = this.model.config;
    const { hiddenDim, intermediateDim, numHeads, numKvHeads, ropeTheta, rmsEps } = cfg;
    const headDim = hiddenDim / numHeads;
    const kvDim = numKvHeads * headDim;
    const kvGroup = numHeads / numKvHeads;

    const current = new Float32Array(inputHidden);

    for (let t = 0; t < seqLen; t++) {
      const pos = startPos + t;
      if (pos >= cfg.maxSeqLen) {
        throw new Error(`Sequence position ${pos} exceeds maxSeqLen ${cfg.maxSeqLen}.`);
      }

      let x = current.subarray(t * hiddenDim, (t + 1) * hiddenDim);

      for (let l = this.stage.layerStart; l <= this.stage.layerEnd; l++) {
        const layer = this.model.layers[l]!;
        const cache = this.kvCaches[l - this.stage.layerStart]!;

        // 1. Attention RMSNorm
        const normed = rmsNorm(x, layer.attnNorm, rmsEps);

        // 2. Q, K, V projections
        const q = matvec(layer.wq, normed, hiddenDim, hiddenDim);
        const k = matvec(layer.wk, normed, kvDim, hiddenDim);
        const v = matvec(layer.wv, normed, kvDim, hiddenDim);

        // 3. RoPE with absolute sequence position
        applyRoPE(q, numHeads, headDim, pos, ropeTheta);
        applyRoPE(k, numKvHeads, headDim, pos, ropeTheta);

        // 4. Write to pre-allocated per-layer KV-Cache
        cache.k.set(k, pos * kvDim);
        cache.v.set(v, pos * kvDim);

        // 5. Grouped-Query Causal Self-Attention over [0..pos]
        const attnOut = new Float32Array(hiddenDim);
        const invSqrt = 1 / Math.sqrt(headDim);
        const scores = new Float32Array(pos + 1);

        for (let h = 0; h < numHeads; h++) {
          const kvHead = Math.floor(h / kvGroup);
          const qBase = h * headDim;
          let maxScore = -Infinity;

          for (let p = 0; p <= pos; p++) {
            const kBase = p * kvDim + kvHead * headDim;
            let dot = 0;
            for (let d = 0; d < headDim; d++) {
              dot += q[qBase + d]! * cache.k[kBase + d]!;
            }
            const s = dot * invSqrt;
            scores[p] = s;
            if (s > maxScore) maxScore = s;
          }

          let denom = 0;
          for (let p = 0; p <= pos; p++) {
            const w = Math.exp(scores[p]! - maxScore);
            scores[p] = w;
            denom += w;
          }

          for (let p = 0; p <= pos; p++) {
            const w = scores[p]! / denom;
            const vBase = p * kvDim + kvHead * headDim;
            for (let d = 0; d < headDim; d++) {
              attnOut[qBase + d]! += w * cache.v[vBase + d]!;
            }
          }
        }

        // 6. Output projection + residual
        const oProj = matvec(layer.wo, attnOut, hiddenDim, hiddenDim);
        const afterAttn = new Float32Array(hiddenDim);
        for (let i = 0; i < hiddenDim; i++) {
          afterAttn[i] = x[i]! + oProj[i]!;
        }

        // 7. FFN RMSNorm + SwiGLU MLP + residual
        const ffnNormed = rmsNorm(afterAttn, layer.ffnNorm, rmsEps);
        const gate = matvec(layer.wGate, ffnNormed, intermediateDim, hiddenDim);
        const up = matvec(layer.wUp, ffnNormed, intermediateDim, hiddenDim);
        const swi = new Float32Array(intermediateDim);
        for (let i = 0; i < intermediateDim; i++) {
          const g = gate[i]!;
          swi[i] = (g / (1 + Math.exp(-g))) * up[i]!;
        }
        const down = matvec(layer.wDown, swi, hiddenDim, intermediateDim);
        const nextX = new Float32Array(hiddenDim);
        for (let i = 0; i < hiddenDim; i++) {
          nextX[i] = afterAttn[i]! + down[i]!;
        }
        x = nextX;
      }

      current.set(x, t * hiddenDim);
    }

    if (!this.stage.hasLmHead) {
      return current;
    }

    // Tail stage returns logits for the last token in the sequence
    const lastHidden = current.subarray((seqLen - 1) * hiddenDim, seqLen * hiddenDim);
    const finalNormed = rmsNorm(lastHidden, this.model.finalNorm, rmsEps);
    return matvec(this.model.lmHead, finalNormed, cfg.vocabSize, hiddenDim);
  }
}

export interface SampleOptions {
  temperature?: number;
  topP?: number;
}

export function sampleNextToken(
  logits: Float32Array,
  opts: SampleOptions = {},
): number {
  const temperature = opts.temperature ?? 0;
  if (temperature <= 1e-5) {
    let bestIdx = 0;
    let bestVal = logits[0] ?? -Infinity;
    for (let i = 1; i < logits.length; i++) {
      if (logits[i]! > bestVal) {
        bestVal = logits[i]!;
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  let maxLogit = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    const v = logits[i]! / temperature;
    if (v > maxLogit) maxLogit = v;
  }

  const probs = new Array<{ id: number; p: number }>(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const p = Math.exp(logits[i]! / temperature - maxLogit);
    probs[i] = { id: i, p };
    sum += p;
  }
  for (const item of probs) {
    item.p /= sum;
  }

  const topP = opts.topP ?? 0.9;
  probs.sort((a, b) => b.p - a.p);

  let cumulative = 0;
  const filtered: Array<{ id: number; p: number }> = [];
  for (const item of probs) {
    filtered.push(item);
    cumulative += item.p;
    if (cumulative >= topP) break;
  }

  const target = Math.random() * cumulative;
  let acc = 0;
  for (const item of filtered) {
    acc += item.p;
    if (acc >= target) return item.id;
  }
  return filtered[filtered.length - 1]!.id;
}
