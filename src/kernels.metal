// GPU kernels for plumb, in Metal Shading Language (a C++ dialect).
//
// Vocabulary, since GPUs have their own:
//   thread       one lane of work. Thousands run at once.
//   simdgroup    32 threads that run in lockstep, like one wide SIMD unit.
//                simd_sum(x) adds x across all 32 of them in a few steps,
//                with no shared memory needed.
//   threadgroup  a few simdgroups that share fast on-chip memory and can
//                wait for each other with a barrier.
//
// All math is float32, like the CPU path. Metal has no float64, so the
// RMSNorm sum uses a tree (simd_sum, then across simdgroups) instead of a
// long running sum. A tree adds numbers of similar size together, which is
// what keeps the error small (and is what PyTorch does too).

#include <metal_stdlib>
using namespace metal;

struct MatDims {
    uint m;         // output features (rows of W)
    uint k;         // input features (cols of W)
    uint n;         // tokens
    uint has_bias;
};

constant constexpr uint TOKENS_PER_PASS = 8;
constant constexpr uint ROWS_PER_GROUP = 4;   // one simdgroup per output row
constant constexpr uint Q4_GROUP = 32;

inline float bf16_to_float(ushort b) { return as_type<float>(uint(b) << 16); }

// ---------------------------------------------------------------------------
// Matrix multiply, y = x @ W^T (+ b), one kernel per weight format.
//
// Each simdgroup owns one output row j. Its 32 threads walk along W's row j
// together (thread i reads elements i*4..i*4+3, then 128 further on, and so
// on), so neighboring threads read neighboring memory: one wide read per
// step. Each thread multiplies its slice by the same slice of up to 8 input
// tokens, keeping 8 partial sums. Then simd_sum adds the 32 partial sums.
//
// When generating text there is 1 token, and this is a matrix-vector
// product limited by how fast W streams from memory. For a long prompt,
// each pass over W serves 8 tokens, so W is read n/8 times.
// ---------------------------------------------------------------------------

#define MATMUL_PROLOGUE                                                        \
    uint row = tg.x * ROWS_PER_GROUP + sg;                                     \
    if (row >= d.m) return;                                                    \
    uint t0 = tg.y * TOKENS_PER_PASS;                                          \
    uint nt = min(TOKENS_PER_PASS, d.n - t0);                                  \
    float acc[TOKENS_PER_PASS] = {0, 0, 0, 0, 0, 0, 0, 0};                     \
    device const float4* x4 = (device const float4*)(x + t0 * d.k);

#define MATMUL_EPILOGUE(SCALE)                                                 \
    for (uint t = 0; t < TOKENS_PER_PASS; t++) {                               \
        if (t >= nt) break;                                                    \
        float s = simd_sum(acc[t]) * (SCALE);                                  \
        if (lane == 0) y[(t0 + t) * d.m + row] = s + (d.has_bias ? bias[row] : 0.0f); \
    }

#define ACCUMULATE(W4, I)                                                      \
    for (uint t = 0; t < TOKENS_PER_PASS; t++) {                               \
        if (t >= nt) break;                                                    \
        acc[t] += dot(W4, x4[(t * d.k + (I)) / 4]);                            \
    }

kernel void matmul_f32(device const float* W [[buffer(0)]], device const float* x [[buffer(1)]],
                       device float* y [[buffer(2)]], device const float* bias [[buffer(3)]],
                       constant MatDims& d [[buffer(4)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    MATMUL_PROLOGUE
    device const float4* w4 = (device const float4*)(W + row * d.k);
    for (uint i = lane * 4; i < d.k; i += 128) {
        float4 w = w4[i / 4];
        ACCUMULATE(w, i)
    }
    MATMUL_EPILOGUE(1.0f)
}

kernel void matmul_bf16(device const ushort* W [[buffer(0)]], device const float* x [[buffer(1)]],
                        device float* y [[buffer(2)]], device const float* bias [[buffer(3)]],
                        constant MatDims& d [[buffer(4)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    MATMUL_PROLOGUE
    device const ushort4* w4 = (device const ushort4*)(W + row * d.k);
    for (uint i = lane * 4; i < d.k; i += 128) {
        ushort4 b = w4[i / 4];
        float4 w = float4(bf16_to_float(b.x), bf16_to_float(b.y), bf16_to_float(b.z), bf16_to_float(b.w));
        ACCUMULATE(w, i)
    }
    MATMUL_EPILOGUE(1.0f)
}

// int8: one scale per row, so it can be applied once at the very end.
kernel void matmul_q8(device const char* W [[buffer(0)]], device const float* x [[buffer(1)]],
                      device float* y [[buffer(2)]], device const float* bias [[buffer(3)]],
                      constant MatDims& d [[buffer(4)]], device const float* scales [[buffer(5)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    MATMUL_PROLOGUE
    device const char4* w4 = (device const char4*)(W + row * d.k);
    for (uint i = lane * 4; i < d.k; i += 128) {
        float4 w = float4(w4[i / 4]);
        ACCUMULATE(w, i)
    }
    MATMUL_EPILOGUE(scales[row])
}

// int4: a scale per group of 32, so each thread takes whole groups. A
// group is 16 bytes; byte i holds weight 2i in its low 4 bits and weight
// 2i+1 in its high 4 bits, each stored as value + 8.
kernel void matmul_q4(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                      device float* y [[buffer(2)]], device const float* bias [[buffer(3)]],
                      constant MatDims& d [[buffer(4)]], device const float* scales [[buffer(5)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    MATMUL_PROLOGUE
    uint groups = d.k / Q4_GROUP;
    for (uint g = lane; g < groups; g += 32) {
        float s = scales[row * groups + g];
        device const uchar4* b4 = (device const uchar4*)(W + (row * groups + g) * (Q4_GROUP / 2));
        float part[TOKENS_PER_PASS] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint j = 0; j < 4; j++) {
            uchar4 b = b4[j];  // 8 weights
            float4 lo = float4(float(b.x & 15) - 8, float(b.x >> 4) - 8, float(b.y & 15) - 8, float(b.y >> 4) - 8);
            float4 hi = float4(float(b.z & 15) - 8, float(b.z >> 4) - 8, float(b.w & 15) - 8, float(b.w >> 4) - 8);
            uint i = g * Q4_GROUP + j * 8;
            for (uint t = 0; t < TOKENS_PER_PASS; t++) {
                if (t >= nt) break;
                part[t] += dot(lo, x4[(t * d.k + i) / 4]) + dot(hi, x4[(t * d.k + i + 4) / 4]);
            }
        }
        for (uint t = 0; t < TOKENS_PER_PASS; t++) acc[t] += part[t] * s;
    }
    MATMUL_EPILOGUE(1.0f)
}

// ---------------------------------------------------------------------------
// Embedding lookup: copy row tokens[t] of the table into x[t].
// ---------------------------------------------------------------------------

kernel void embed_bf16(device const ushort* table [[buffer(0)]], device const uint* tokens [[buffer(1)]],
                       device float* x [[buffer(2)]], constant uint& dim [[buffer(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
    x[gid.y * dim + gid.x] = bf16_to_float(table[tokens[gid.y] * dim + gid.x]);
}

kernel void embed_f32(device const float* table [[buffer(0)]], device const uint* tokens [[buffer(1)]],
                      device float* x [[buffer(2)]], constant uint& dim [[buffer(3)]],
                      uint2 gid [[thread_position_in_grid]]) {
    x[gid.y * dim + gid.x] = table[tokens[gid.y] * dim + gid.x];
}

// ---------------------------------------------------------------------------
// RMSNorm: one threadgroup of 256 threads per token.
// ---------------------------------------------------------------------------

struct NormDims {
    uint dim;
    float eps;
};

kernel void rms_norm(device const float* x [[buffer(0)]], device const float* weight [[buffer(1)]],
                     device float* out [[buffer(2)]], constant NormDims& d [[buffer(3)]],
                     uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[8];
    device const float* xr = x + row * d.dim;
    float sum = 0;
    for (uint i = tid; i < d.dim; i += 256) sum += xr[i] * xr[i];
    sum = simd_sum(sum);
    if (lane == 0) partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (uint i = 0; i < 8; i++) total += partial[i];
    float scale = 1.0f / sqrt(total / float(d.dim) + d.eps);
    for (uint i = tid; i < d.dim; i += 256) out[row * d.dim + i] = xr[i] * scale * weight[i];
}

// ---------------------------------------------------------------------------
// RoPE on [n, heads, head_dim], pairing dimension i with i + head_dim/2.
// One thread per (pair, head, token). If cache is set, the rotated row is
// written into the KV cache at position start + t instead of in place.
// ---------------------------------------------------------------------------

struct RopeDims {
    uint heads;
    uint head_dim;
    uint start;
    uint row_stride;   // floats per token row in the destination
};

kernel void rope(device float* x [[buffer(0)]], device const float* inv_freq [[buffer(1)]],
                 device float* dst [[buffer(2)]], constant RopeDims& d [[buffer(3)]],
                 uint3 gid [[thread_position_in_grid]]) {
    uint i = gid.x, h = gid.y, t = gid.z;
    uint half_dim = d.head_dim / 2;
    float angle = float(d.start + t) * inv_freq[i];
    // precise:: so sin and cos match the CPU's to the last bit or two.
    float c = precise::cos(angle), s = precise::sin(angle);
    uint src = t * d.heads * d.head_dim + h * d.head_dim;
    float a = x[src + i], b = x[src + i + half_dim];
    uint o = t * d.row_stride + h * d.head_dim;
    dst[o + i] = a * c - b * s;
    dst[o + i + half_dim] = b * c + a * s;
}

// Copy n rows of `width` floats into dst starting at row `start`.
struct CopyDims {
    uint width;
    uint start;
};

kernel void copy_rows(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                      constant CopyDims& d [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    dst[(d.start + gid.y) * d.width + gid.x] = src[gid.y * d.width + gid.x];
}

// ---------------------------------------------------------------------------
// Causal attention with an online softmax (the FlashAttention idea).
//
// One simdgroup per (query head, new token). It walks the keys 32 at a
// time: each thread scores one key, then the 32 scores update a running
// max m, running sum l, and running output o. When a new max appears, the
// old sum and output are scaled down by exp(old_m - new_m), so the final
// result is the same as a normal softmax. The whole row of scores is
// never stored, which matters for long contexts.
//
// Each thread owns head_dim / 32 = 2 dimensions of the output.
// ---------------------------------------------------------------------------

struct AttnDims {
    uint q_heads;
    uint kv_heads;
    uint start;      // position of the first new token
    uint kv_stride;  // floats per cached row (kv_heads * head_dim)
    float scale;
};

constant constexpr uint HEAD_DIM = 64;

kernel void attention(device const float* q [[buffer(0)]], device const float* kc [[buffer(1)]],
                      device const float* vc [[buffer(2)]], device float* out [[buffer(3)]],
                      constant AttnDims& d [[buffer(4)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint h = tg.x, t = tg.y;
    uint kvh = h / (d.q_heads / d.kv_heads);
    uint pos = d.start + t;  // this token may look at keys 0..pos

    threadgroup float qs[HEAD_DIM];
    device const float* qrow = q + (t * d.q_heads + h) * HEAD_DIM;
    qs[lane] = qrow[lane];
    qs[lane + 32] = qrow[lane + 32];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m = -INFINITY, l = 0;
    float o0 = 0, o1 = 0;
    for (uint c = 0; c <= pos; c += 32) {
        uint s = c + lane;
        float score = -INFINITY;
        if (s <= pos) {
            device const float4* k4 = (device const float4*)(kc + s * d.kv_stride + kvh * HEAD_DIM);
            threadgroup const float4* q4 = (threadgroup const float4*)qs;
            float acc = 0;
            for (uint i = 0; i < HEAD_DIM / 4; i++) acc += dot(q4[i], k4[i]);
            score = acc * d.scale;
        }
        float m_new = max(m, simd_max(score));
        float correction = exp(m - m_new);
        float e = (s <= pos) ? exp(score - m_new) : 0.0f;
        l = l * correction + simd_sum(e);
        o0 *= correction;
        o1 *= correction;
        uint count = min(32u, pos + 1 - c);
        for (uint j = 0; j < count; j++) {
            float p = simd_shuffle(e, j);
            device const float* v = vc + (c + j) * d.kv_stride + kvh * HEAD_DIM;
            o0 += p * v[lane];
            o1 += p * v[lane + 32];
        }
        m = m_new;
    }
    device float* orow = out + (t * d.q_heads + h) * HEAD_DIM;
    orow[lane] = o0 / l;
    orow[lane + 32] = o1 / l;
}

// ---------------------------------------------------------------------------
// Elementwise.
// ---------------------------------------------------------------------------

kernel void silu_mul(device const float* gate [[buffer(0)]], device const float* up [[buffer(1)]],
                     device float* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    float g = gate[i];
    out[i] = g / (1.0f + exp(-g)) * up[i];
}

kernel void add_in_place(device float* x [[buffer(0)]], device const float* y [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    x[i] += y[i];
}
