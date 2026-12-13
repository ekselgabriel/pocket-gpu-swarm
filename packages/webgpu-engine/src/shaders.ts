export const WGSL_SHADERS = {
  rmsnorm: /* wgsl */ `
struct Params {
  hidden_dim: u32,
  eps: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input_vec: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_vec: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.y;
  let col = gid.x;
  if (col >= params.hidden_dim) { return; }

  let base = row * params.hidden_dim;
  var sum_sq: f32 = 0.0;
  for (var i: u32 = 0u; i < params.hidden_dim; i = i + 1u) {
    let v = input_vec[base + i];
    sum_sq = sum_sq + v * v;
  }
  let inv_rms = inverseSqrt(sum_sq / f32(params.hidden_dim) + params.eps);
  output_vec[base + col] = input_vec[base + col] * inv_rms * weight[col];
}
`,

  rope: /* wgsl */ `
struct RopeParams {
  head_dim: u32,
  num_heads: u32,
  pos: u32,
  theta: f32,
};

@group(0) @binding(0) var<uniform> params: RopeParams;
@group(0) @binding(1) var<storage, read_write> qk: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let half_dim = params.head_dim / 2u;
  let total_pairs = params.num_heads * half_dim;
  let idx = gid.x;
  if (idx >= total_pairs) { return; }

  let head = idx / half_dim;
  let pair = idx % half_dim;
  let freq = 1.0 / pow(params.theta, f32(2u * pair) / f32(params.head_dim));
  let angle = f32(params.pos) * freq;
  let c = cos(angle);
  let s = sin(angle);

  let base = head * params.head_dim;
  let x0 = qk[base + pair];
  let x1 = qk[base + pair + half_dim];
  qk[base + pair] = x0 * c - x1 * s;
  qk[base + pair + half_dim] = x0 * s + x1 * c;
}
`,

  matmul_fp16: /* wgsl */ `
struct MatMulParams {
  M: u32,
  N: u32,
  K: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> params: MatMulParams;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.y;
  let col = gid.x;
  if (row >= params.M || col >= params.N) { return; }

  var acc: f32 = 0.0;
  let a_base = row * params.K;
  let b_base = col * params.K;
  for (var k: u32 = 0u; k < params.K; k = k + 1u) {
    acc = acc + A[a_base + k] * B[b_base + k];
  }
  C[row * params.N + col] = acc;
}
`,

  matmul_q4_0: /* wgsl */ `
struct Q4Params {
  out_dim: u32,
  in_dim: u32,
  blocks_per_row: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Q4Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w_scales: array<f32>;
@group(0) @binding(3) var<storage, read> w_quants: array<u32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  if (row >= params.out_dim) { return; }

  var acc: f32 = 0.0;
  for (var b: u32 = 0u; b < params.blocks_per_row; b = b + 1u) {
    let scale = w_scales[row * params.blocks_per_row + b];
    let q_base = (row * params.blocks_per_row + b) * 4u;
    let x_base = b * 32u;
    for (var w: u32 = 0u; w < 4u; w = w + 1u) {
      let packed = w_quants[q_base + w];
      for (var nibble: u32 = 0u; nibble < 8u; nibble = nibble + 1u) {
        let q = f32(i32((packed >> (nibble * 4u)) & 0xFu) - 8);
        let idx = x_base + w * 8u + nibble;
        if (idx < params.in_dim) {
          acc = acc + x[idx] * (q * scale);
        }
      }
    }
  }
  y[row] = acc;
}
`,

  attention_kvcache: /* wgsl */ `
struct AttnParams {
  num_heads: u32,
  num_kv_heads: u32,
  head_dim: u32,
  seq_len: u32,
};

@group(0) @binding(0) var<uniform> params: AttnParams;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k_cache: array<f32>;
@group(0) @binding(3) var<storage, read> v_cache: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_vec: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let head = gid.x;
  if (head >= params.num_heads) { return; }

  let kv_group = params.num_heads / params.num_kv_heads;
  let kv_head = head / kv_group;
  let inv_sqrt = inverseSqrt(f32(params.head_dim));
  let q_base = head * params.head_dim;

  var max_score: f32 = -1e30;
  for (var t: u32 = 0u; t < params.seq_len; t = t + 1u) {
    let k_base = (t * params.num_kv_heads + kv_head) * params.head_dim;
    var dot: f32 = 0.0;
    for (var d: u32 = 0u; d < params.head_dim; d = d + 1u) {
      dot = dot + q[q_base + d] * k_cache[k_base + d];
    }
    let score = dot * inv_sqrt;
    if (score > max_score) { max_score = score; }
  }

  var denom: f32 = 0.0;
  for (var d: u32 = 0u; d < params.head_dim; d = d + 1u) {
    out_vec[q_base + d] = 0.0;
  }

  for (var t: u32 = 0u; t < params.seq_len; t = t + 1u) {
    let kv_base = (t * params.num_kv_heads + kv_head) * params.head_dim;
    var dot: f32 = 0.0;
    for (var d: u32 = 0u; d < params.head_dim; d = d + 1u) {
      dot = dot + q[q_base + d] * k_cache[kv_base + d];
    }
    let w = exp(dot * inv_sqrt - max_score);
    denom = denom + w;
    for (var d: u32 = 0u; d < params.head_dim; d = d + 1u) {
      out_vec[q_base + d] = out_vec[q_base + d] + w * v_cache[kv_base + d];
    }
  }

  for (var d: u32 = 0u; d < params.head_dim; d = d + 1u) {
    out_vec[q_base + d] = out_vec[q_base + d] / denom;
  }
}
`,

  swiglu: /* wgsl */ `
struct SwigluParams {
  size: u32,
};

@group(0) @binding(0) var<uniform> params: SwigluParams;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_vec: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.size) { return; }
  let g = gate[i];
  let silu = g / (1.0 + exp(-g));
  out_vec[i] = silu * up[i];
}
`,
} as const;

export type WgslShaderName = keyof typeof WGSL_SHADERS;
