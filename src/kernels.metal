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
// group is 16 bytes; byte i holds weight i in its low 4 bits and weight
// i+16 in its high 4 bits, each stored as value + 8 (llama.cpp's layout).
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
            uchar4 b = b4[j];  // low nibbles: weights 4j..4j+3; high nibbles: 16+4j..16+4j+3
            float4 lo = float4(b & uchar4(15)) - 8.0f;
            float4 hi = float4(b >> uchar4(4)) - 8.0f;
            uint i = g * Q4_GROUP + j * 4;
            for (uint t = 0; t < TOKENS_PER_PASS; t++) {
                if (t >= nt) break;
                part[t] += dot(lo, x4[(t * d.k + i) / 4]) + dot(hi, x4[(t * d.k + i + 16) / 4]);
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

kernel void embed_q8(device const char* table [[buffer(0)]], device const uint* tokens [[buffer(1)]],
                     device float* x [[buffer(2)]], constant uint& dim [[buffer(3)]],
                     device const float* scales [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    uint row = tokens[gid.y];
    x[gid.y * dim + gid.x] = float(table[row * dim + gid.x]) * scales[row];
}

kernel void embed_q4(device const uchar* table [[buffer(0)]], device const uint* tokens [[buffer(1)]],
                     device float* x [[buffer(2)]], constant uint& dim [[buffer(3)]],
                     device const float* scales [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    uint i = tokens[gid.y] * dim + gid.x, p = i % Q4_GROUP;
    uchar b = table[(i / Q4_GROUP) * (Q4_GROUP / 2) + p % 16];
    x[gid.y * dim + gid.x] = (float(p < 16 ? (b & 15) : (b >> 4)) - 8.0f) * scales[i / Q4_GROUP];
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
// One thread per (pair, head, token). With to_cache, the rotated row is
// written into the KV cache at the token's own row instead of in place.
// ---------------------------------------------------------------------------

struct RopeDims {
    uint heads;
    uint head_dim;
    uint to_cache;     // 1: write token t to its row in the KV cache, 0: to row t
    uint row_stride;   // floats per token row in the destination
};

// Where each token of a pass belongs. The cache is split into slots, one per
// conversation, so tokens from several conversations can share a pass.
struct RowPos {
    uint base;  // first cache row of the token's slot
    uint pos;   // the token's position in its own conversation
};

kernel void rope(device float* x [[buffer(0)]], device const float* inv_freq [[buffer(1)]],
                 device float* dst [[buffer(2)]], constant RopeDims& d [[buffer(3)]],
                 device const RowPos* rows [[buffer(4)]], uint3 gid [[thread_position_in_grid]]) {
    uint i = gid.x, h = gid.y, t = gid.z;
    uint half_dim = d.head_dim / 2;
    float angle = float(rows[t].pos) * inv_freq[i];
    // precise:: so sin and cos match the CPU's to the last bit or two.
    float c = precise::cos(angle), s = precise::sin(angle);
    uint src = t * d.heads * d.head_dim + h * d.head_dim;
    float a = x[src + i], b = x[src + i + half_dim];
    uint row = d.to_cache ? rows[t].base + rows[t].pos : t;
    uint o = row * d.row_stride + h * d.head_dim;
    dst[o + i] = a * c - b * s;
    dst[o + i + half_dim] = b * c + a * s;
}

// Copy each token's row of `width` floats to its own row in the KV cache.
kernel void copy_rows(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                      constant uint& width [[buffer(2)]], device const RowPos* rows [[buffer(3)]],
                      uint2 gid [[thread_position_in_grid]]) {
    uint row = rows[gid.y].base + rows[gid.y].pos;
    dst[row * width + gid.x] = src[gid.y * width + gid.x];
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
// Each thread owns P = head_dim / 32 dimensions of the output: lane i owns
// dimensions i, i + 32, i + 64, ... The kernels are templates on P and are
// built for head_dim 32, 64, 96 and 128 (see the instantiations below).
// ---------------------------------------------------------------------------

struct AttnDims {
    uint q_heads;
    uint kv_heads;
    uint kv_stride;  // floats per cached row (kv_heads * head_dim)
    float scale;
};

#define ATTN_SIGNATURE                                                                          \
    (device const float* q [[buffer(0)]], device const float* kc [[buffer(1)]],                 \
     device const float* vc [[buffer(2)]], device float* out [[buffer(3)]],                     \
     constant AttnDims& d [[buffer(4)]], device const RowPos* rows [[buffer(5)]],               \
     uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])

template <uint P>
kernel void attention ATTN_SIGNATURE {
    constexpr uint HEAD_DIM = 32 * P;
    uint h = tg.x, t = tg.y;
    uint kvh = h / (d.q_heads / d.kv_heads);
    uint pos = rows[t].pos;  // this token may look at keys 0..pos of its own slot
    kc += rows[t].base * d.kv_stride;
    vc += rows[t].base * d.kv_stride;

    threadgroup float qs[HEAD_DIM];
    device const float* qrow = q + (t * d.q_heads + h) * HEAD_DIM;
    for (uint k = 0; k < P; k++) qs[lane + 32 * k] = qrow[lane + 32 * k];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m = -INFINITY, l = 0;
    float o[P];
    for (uint k = 0; k < P; k++) o[k] = 0;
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
        for (uint k = 0; k < P; k++) o[k] *= correction;
        uint count = min(32u, pos + 1 - c);
        for (uint j = 0; j < count; j++) {
            float p = simd_shuffle(e, j);
            device const float* v = vc + (c + j) * d.kv_stride + kvh * HEAD_DIM;
            for (uint k = 0; k < P; k++) o[k] += p * v[lane + 32 * k];
        }
        m = m_new;
    }
    device float* orow = out + (t * d.q_heads + h) * HEAD_DIM;
    for (uint k = 0; k < P; k++) orow[lane + 32 * k] = o[k] / l;
}

template [[host_name("attention_32")]] kernel void attention<1> ATTN_SIGNATURE;
template [[host_name("attention_64")]] kernel void attention<2> ATTN_SIGNATURE;
template [[host_name("attention_96")]] kernel void attention<3> ATTN_SIGNATURE;
template [[host_name("attention_128")]] kernel void attention<4> ATTN_SIGNATURE;

// ---------------------------------------------------------------------------
// Attention for generating tokens (a few new tokens), split across the keys
// ("flash-decoding").
//
// The kernel above gives each head one simdgroup that walks every cached key
// in order. With 14 heads that is only 14 simdgroups on the whole GPU, and
// each one runs a long chain of dependent loads, so at a few hundred tokens of
// context attention took about half of every decode step.
//
// Here each head gets ATTN_SPLITS simdgroups. Simdgroup s takes key blocks
// s, s + ATTN_SPLITS, s + 2 * ATTN_SPLITS, ... and keeps its own running max,
// sum and output, exactly like the kernel above. Then the partial results are
// merged: each is rescaled by exp(its max - overall max), the same correction
// the online softmax already uses between blocks. Only the order of the adds
// changes.
// ---------------------------------------------------------------------------

constant constexpr uint ATTN_SPLITS = 16;

#define ATTN_DECODE_SIGNATURE                                                                   \
    (device const float* q [[buffer(0)]], device const float* kc [[buffer(1)]],                 \
     device const float* vc [[buffer(2)]], device float* out [[buffer(3)]],                     \
     constant AttnDims& d [[buffer(4)]], device const RowPos* rows [[buffer(5)]],               \
     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],     \
     uint lane [[thread_index_in_simdgroup]])

template <uint P>
kernel void attention_decode ATTN_DECODE_SIGNATURE {
    constexpr uint HEAD_DIM = 32 * P;
    // One threadgroup per (query head, new token). Token t may look at keys
    // 0..pos of its own slot.
    uint h = tg.x, t = tg.y;
    uint kvh = h / (d.q_heads / d.kv_heads);
    uint pos = rows[t].pos;
    kc += rows[t].base * d.kv_stride;
    vc += rows[t].base * d.kv_stride;

    threadgroup float qs[HEAD_DIM];
    threadgroup float part_m[ATTN_SPLITS], part_l[ATTN_SPLITS];
    threadgroup float part_o[ATTN_SPLITS][HEAD_DIM];
    device const float* qrow = q + (t * d.q_heads + h) * HEAD_DIM;
    if (sg == 0) {
        for (uint k = 0; k < P; k++) qs[lane + 32 * k] = qrow[lane + 32 * k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m = -INFINITY, l = 0;
    float o[P];
    for (uint k = 0; k < P; k++) o[k] = 0;
    for (uint c = sg * 32; c <= pos; c += 32 * ATTN_SPLITS) {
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
        for (uint k = 0; k < P; k++) o[k] *= correction;
        uint count = min(32u, pos + 1 - c);
        for (uint j = 0; j < count; j++) {
            float p = simd_shuffle(e, j);
            device const float* v = vc + (c + j) * d.kv_stride + kvh * HEAD_DIM;
            for (uint k = 0; k < P; k++) o[k] += p * v[lane + 32 * k];
        }
        m = m_new;
    }
    if (lane == 0) {
        part_m[sg] = m;
        part_l[sg] = l;
    }
    for (uint k = 0; k < P; k++) part_o[sg][lane + 32 * k] = o[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float big = -INFINITY;
        for (uint i = 0; i < ATTN_SPLITS; i++) big = max(big, part_m[i]);
        float total = 0, r[P];
        for (uint k = 0; k < P; k++) r[k] = 0;
        for (uint i = 0; i < ATTN_SPLITS; i++) {
            // A simdgroup that saw no keys has m = -inf and l = 0; its weight is exp(-inf) = 0.
            float w = (part_l[i] > 0) ? exp(part_m[i] - big) : 0.0f;
            total += part_l[i] * w;
            for (uint k = 0; k < P; k++) r[k] += part_o[i][lane + 32 * k] * w;
        }
        device float* orow = out + (t * d.q_heads + h) * HEAD_DIM;
        for (uint k = 0; k < P; k++) orow[lane + 32 * k] = r[k] / total;
    }
}

template [[host_name("attention_decode_32")]] kernel void attention_decode<1> ATTN_DECODE_SIGNATURE;
template [[host_name("attention_decode_64")]] kernel void attention_decode<2> ATTN_DECODE_SIGNATURE;
template [[host_name("attention_decode_96")]] kernel void attention_decode<3> ATTN_DECODE_SIGNATURE;
template [[host_name("attention_decode_128")]] kernel void attention_decode<4> ATTN_DECODE_SIGNATURE;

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

// ---------------------------------------------------------------------------
// Tiled matrix multiply for long prompts, using the GPU's matrix units.
//
// The matmul kernels above read W once per 8 tokens. For a 512-token prompt
// that is 64 full passes over the weights, and each multiply-add is a
// plain scalar instruction. This kernel instead:
//
//   1. Splits the output into 32x32 tiles (32 tokens x 32 output rows).
//      One threadgroup (4 simdgroups, 128 threads) computes one tile.
//   2. Walks along k in steps of 32. Each step, every thread copies 8
//      neighboring values of x and 8 of W (widened to float from whatever
//      format W is stored in) into threadgroup memory, which is fast
//      on-chip storage shared by the group. The copies are wide vector
//      reads, and each row in threadgroup memory is padded by 4 floats so
//      that the simdgroups reading it do not all hit the same memory bank.
//   3. Each simdgroup computes a 16x16 quarter of the tile as 2x2 blocks of
//      8x8, using simdgroup_multiply_accumulate: one instruction that
//      multiplies two 8x8 matrices across the 32 threads (Apple's version
//      of tensor cores).
//
// Each weight is read from memory once per 32 tokens instead of once per 8,
// and every value brought on chip is reused 32 times.
//
// The wide copies and padded rows follow the approach of MLX's "steel" GEMM
// kernels (mlx/backend/metal/kernels/steel/gemm, MIT license, Copyright 2023
// Apple Inc.). No MLX code is copied. An earlier version copied one value
// per thread with an index division for each, and took 1.6 to 2.6 times as
// long per matrix shape of Qwen2.5-0.5B at 512 tokens.
//
// Bigger 64x64 tiles with 32x32 per simdgroup were slower here, probably
// because float32 values and sums need more registers per thread than the
// GPU has; 64x64 tiles split eight ways were no faster than 32x32. Starting
// the next step's reads before the matrix multiplies did not help either.
//
// k must be a multiple of 32; matmul_at uses matmul_ otherwise.
// ---------------------------------------------------------------------------

#include <metal_simdgroup_matrix>

constant constexpr uint BM = 32;  // tokens per tile
constant constexpr uint BN = 32;  // output rows per tile
constant constexpr uint BK = 32;  // k per step
constant constexpr uint PAD = 4;  // floats of padding per threadgroup row
constant constexpr uint LD = BK + PAD;

// Eight neighboring weights of one row, W[row, k..k+8), as floats. k is a
// multiple of 8 and K a multiple of 32 (the int4 group size).
template <int FMT>
inline void load_weights8(device const uchar* W, device const float* scales, uint row, uint k, uint K,
                          thread float4& lo, thread float4& hi) {
    uint i = row * K + k;
    if (FMT == 0) {
        device const float4* p = (device const float4*)((device const float*)W + i);
        lo = p[0];
        hi = p[1];
    } else if (FMT == 1) {
        ushort4 a = ((device const ushort4*)((device const ushort*)W + i))[0];
        ushort4 b = ((device const ushort4*)((device const ushort*)W + i))[1];
        lo = as_type<float4>(uint4(a) << 16);
        hi = as_type<float4>(uint4(b) << 16);
    } else if (FMT == 2) {
        char4 a = ((device const char4*)((device const char*)W + i))[0];
        char4 b = ((device const char4*)((device const char*)W + i))[1];
        float s = scales[row];
        lo = float4(a) * s;
        hi = float4(b) * s;
    } else {
        // A group of 32 is 16 bytes: byte j holds element j in its low
        // nibble and element j + 16 in its high nibble.
        uint p = i % Q4_GROUP;
        device const uchar* g = W + (i / Q4_GROUP) * (Q4_GROUP / 2) + p % 16;
        uchar4 a = ((device const uchar4*)g)[0];
        uchar4 b = ((device const uchar4*)g)[1];
        if (p >= 16) {
            a >>= 4;
            b >>= 4;
        }
        float s = scales[i / Q4_GROUP];
        lo = (float4(a & 15) - 8.0f) * s;
        hi = (float4(b & 15) - 8.0f) * s;
    }
}

template <int FMT>
kernel void matmul_tiled(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                         device float* y [[buffer(2)]], device const float* bias [[buffer(3)]],
                         constant MatDims& d [[buffer(4)]], device const float* scales [[buffer(5)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float smem[BM * LD + BN * LD];
    threadgroup float* xs = smem;
    threadgroup float* ws = smem + BM * LD;
    uint r0 = tg.x * BN, t0 = tg.y * BM;
    uint sm = sg / 2, sn = sg % 2;  // which 16x16 quarter this simdgroup owns

    // What this thread copies each step: row `lr` of the x and W tiles,
    // columns lk..lk+8.
    uint lr = tid / 4, lk = (tid % 4) * 8;
    bool t_ok = t0 + lr < d.n, r_ok = r0 + lr < d.m;
    device const float* xrow = x + (t0 + lr) * d.k + lk;

    simdgroup_float8x8 c[2][2];
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++) c[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < d.k; k0 += BK) {
        float4 x0 = 0, x1 = 0, w0 = 0, w1 = 0;
        if (t_ok) {
            x0 = ((device const float4*)(xrow + k0))[0];
            x1 = ((device const float4*)(xrow + k0))[1];
        }
        if (r_ok) load_weights8<FMT>(W, scales, r0 + lr, k0 + lk, d.k, w0, w1);
        threadgroup float4* xd = (threadgroup float4*)(xs + lr * LD + lk);
        threadgroup float4* wd = (threadgroup float4*)(ws + lr * LD + lk);
        xd[0] = x0;
        xd[1] = x1;
        wd[0] = w0;
        wd[1] = w1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a[2], b[2];
            for (uint i = 0; i < 2; i++) simdgroup_load(a[i], xs + (sm * 16 + i * 8) * LD + kk, LD);
            // ws holds rows x k; loading it transposed gives the k x rows block we need.
            for (uint j = 0; j < 2; j++)
                simdgroup_load(b[j], ws + (sn * 16 + j * 8) * LD + kk, LD, ulong2(0, 0), true);
            for (uint i = 0; i < 2; i++)
                for (uint j = 0; j < 2; j++) simdgroup_multiply_accumulate(c[i][j], a[i], b[j], c[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // A full tile with no bias goes straight to memory. Otherwise each 8x8
    // block goes through a small patch of threadgroup memory (free again
    // after the last barrier), to add the bias and skip rows past the edges.
    if (t0 + BM <= d.n && r0 + BN <= d.m && !d.has_bias) {
        for (uint i = 0; i < 2; i++)
            for (uint j = 0; j < 2; j++)
                simdgroup_store(c[i][j], y + (t0 + sm * 16 + i * 8) * d.m + r0 + sn * 16 + j * 8, d.m);
        return;
    }
    threadgroup float* cs = smem + sg * 64;
    uint lane = tid % 32;
    for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 2; j++) {
            simdgroup_store(c[i][j], cs, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64; e += 32) {
                uint t = t0 + sm * 16 + i * 8 + e / 8, r = r0 + sn * 16 + j * 8 + e % 8;
                if (t < d.n && r < d.m) y[t * d.m + r] = cs[e] + (d.has_bias ? bias[r] : 0.0f);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
}

#define TILED_SIGNATURE                                                                                   \
    (device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]], device float* y [[buffer(2)]], \
     device const float* bias [[buffer(3)]], constant MatDims& d [[buffer(4)]],                           \
     device const float* scales [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]],                 \
     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]])

template [[host_name("matmul_tiled_f32")]] kernel void matmul_tiled<0> TILED_SIGNATURE;
template [[host_name("matmul_tiled_bf16")]] kernel void matmul_tiled<1> TILED_SIGNATURE;
template [[host_name("matmul_tiled_q8")]] kernel void matmul_tiled<2> TILED_SIGNATURE;
template [[host_name("matmul_tiled_q4")]] kernel void matmul_tiled<3> TILED_SIGNATURE;

// ---------------------------------------------------------------------------
// Matrix-vector product for generating one token (n = 1).
//
// Generating a token reads every weight once and does only 2 flops per
// weight, so the only thing that matters is how fast weights stream from
// memory. Two changes from the small-batch kernel above:
//   - each thread loads 16 bytes at a time (8 bf16, 16 int8, or 32 int4
//     weights), the widest load the GPU does in one go, and
//   - each simdgroup works on 4 rows at once, so more loads are in flight
//     while earlier ones are still coming back from memory.
// ---------------------------------------------------------------------------

constant constexpr uint MV_ROWS = 4;  // rows per simdgroup
constant constexpr uint MV_SIMDGROUPS = 2;

#define MATVEC_SETUP                                                           \
    uint row0 = (tg * MV_SIMDGROUPS + sg) * MV_ROWS;                           \
    if (row0 >= d.m) return;                                                   \
    float acc[MV_ROWS] = {0, 0, 0, 0};

#define MATVEC_STORE(SCALE_EXPR)                                               \
    for (uint r = 0; r < MV_ROWS; r++) {                                       \
        uint row = row0 + r;                                                   \
        if (row >= d.m) break;                                                 \
        float s = simd_sum(acc[r]) * (SCALE_EXPR);                             \
        if (lane == 0) y[row] = s + (d.has_bias ? bias[row] : 0.0f);           \
    }

kernel void matvec_bf16(device const ushort* W [[buffer(0)]], device const float* x [[buffer(1)]],
                        device float* y [[buffer(2)]], device const float* bias [[buffer(3)]],
                        constant MatDims& d [[buffer(4)]], device const float* scales [[buffer(5)]],
                        uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    MATVEC_SETUP
    for (uint i = lane * 8; i < d.k; i += 256) {
        float4 xa = *(device const float4*)(x + i), xb = *(device const float4*)(x + i + 4);
        for (uint r = 0; r < MV_ROWS; r++) {
            if (row0 + r >= d.m) break;
            uint4 w = *(device const uint4*)(W + (row0 + r) * d.k + i);  // 8 bf16
            float4 wa = float4(as_type<float>(w.x << 16), as_type<float>(w.x & 0xffff0000u),
                               as_type<float>(w.y << 16), as_type<float>(w.y & 0xffff0000u));
            float4 wb = float4(as_type<float>(w.z << 16), as_type<float>(w.z & 0xffff0000u),
                               as_type<float>(w.w << 16), as_type<float>(w.w & 0xffff0000u));
            acc[r] += dot(wa, xa) + dot(wb, xb);
        }
    }
    MATVEC_STORE(1.0f)
}

kernel void matvec_f32(device const float* W [[buffer(0)]], device const float* x [[buffer(1)]],
                       device float* y [[buffer(2)]], device const float* bias [[buffer(3)]],
                       constant MatDims& d [[buffer(4)]], device const float* scales [[buffer(5)]],
                       uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    MATVEC_SETUP
    for (uint i = lane * 4; i < d.k; i += 128) {
        float4 xv = *(device const float4*)(x + i);
        for (uint r = 0; r < MV_ROWS; r++) {
            if (row0 + r >= d.m) break;
            acc[r] += dot(*(device const float4*)(W + (row0 + r) * d.k + i), xv);
        }
    }
    MATVEC_STORE(1.0f)
}

kernel void matvec_q8(device const char* W [[buffer(0)]], device const float* x [[buffer(1)]],
                      device float* y [[buffer(2)]], device const float* bias [[buffer(3)]],
                      constant MatDims& d [[buffer(4)]], device const float* scales [[buffer(5)]],
                      uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    MATVEC_SETUP
    for (uint i = lane * 16; i < d.k; i += 512) {
        float4 x0 = *(device const float4*)(x + i), x1 = *(device const float4*)(x + i + 4);
        float4 x2 = *(device const float4*)(x + i + 8), x3 = *(device const float4*)(x + i + 12);
        for (uint r = 0; r < MV_ROWS; r++) {
            if (row0 + r >= d.m) break;
            device const char4* w = (device const char4*)(W + (row0 + r) * d.k + i);  // 16 int8
            acc[r] += dot(float4(w[0]), x0) + dot(float4(w[1]), x1) + dot(float4(w[2]), x2) + dot(float4(w[3]), x3);
        }
    }
    for (uint r = 0; r < MV_ROWS; r++) {
        uint row = row0 + r;
        if (row >= d.m) break;
        float s = simd_sum(acc[r]) * scales[row];
        if (lane == 0) y[row] = s + (d.has_bias ? bias[row] : 0.0f);
    }
}

// int4: each thread takes one whole group of 32 weights (16 bytes) per step.
kernel void matvec_q4(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                      device float* y [[buffer(2)]], device const float* bias [[buffer(3)]],
                      constant MatDims& d [[buffer(4)]], device const float* scales [[buffer(5)]],
                      uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    MATVEC_SETUP
    uint groups = d.k / Q4_GROUP;
    for (uint g = lane; g < groups; g += 32) {
        device const float4* xg = (device const float4*)(x + g * Q4_GROUP);
        float4 xs[8];
        for (uint j = 0; j < 8; j++) xs[j] = xg[j];
        for (uint r = 0; r < MV_ROWS; r++) {
            uint row = row0 + r;
            if (row >= d.m) break;
            uint4 b = *(device const uint4*)(W + (row * groups + g) * (Q4_GROUP / 2));  // 32 weights
            uint words[4] = {b.x, b.y, b.z, b.w};
            float part = 0;
            for (uint j = 0; j < 4; j++) {
                // Bytes 4j..4j+3: low nibbles are weights 4j..4j+3, high nibbles 16+4j..16+4j+3.
                uint v = words[j];
                float4 lo = float4(float(v & 15), float((v >> 8) & 15), float((v >> 16) & 15), float((v >> 24) & 15));
                float4 hi = float4(float((v >> 4) & 15), float((v >> 12) & 15), float((v >> 20) & 15), float(v >> 28));
                part += dot(lo - 8.0f, xs[j]) + dot(hi - 8.0f, xs[j + 4]);
            }
            acc[r] += part * scales[row * groups + g];
        }
    }
    MATVEC_STORE(1.0f)
}

// ---------------------------------------------------------------------------
// Matrix-vector product for 5 to 8 tokens at once (speculative decoding).
// (2 to 4 tokens use the small-batch kernel above, which measured faster there.)
//
// Checking k guessed tokens means one forward pass over k + 1 tokens. That
// pass should cost about the same as a one-token step, because the weights
// are read once and only the arithmetic grows. The small-batch kernel above
// does reuse each weight across tokens, but it re-reads the inputs for every
// output row and loads 4 bytes at a time, so its cost grew almost linearly
// with the token count (4 tokens took 2.3x a one-token step).
//
// These kernels keep the one-token layout: 16-byte weight loads and 4 rows
// per simdgroup, so every input load is shared by 4 rows. The packed weights
// for the 4 rows stay in registers while the kernel loops over the tokens,
// and are unpacked again per token (cheap arithmetic, no extra memory reads).
// ---------------------------------------------------------------------------

constant constexpr uint MVN_TOKENS = 8;

#define MATVECN_SETUP                                                          \
    uint row0 = (tg * MV_SIMDGROUPS + sg) * MV_ROWS;                           \
    if (row0 >= d.m) return;                                                   \
    uint nt = min(d.n, MVN_TOKENS);                                            \
    float acc[MV_ROWS][MVN_TOKENS];                                            \
    for (uint r = 0; r < MV_ROWS; r++)                                         \
        for (uint t = 0; t < MVN_TOKENS; t++) acc[r][t] = 0;

#define MATVECN_STORE(SCALE_EXPR)                                              \
    for (uint r = 0; r < MV_ROWS; r++) {                                       \
        uint row = row0 + r;                                                   \
        if (row >= d.m) break;                                                 \
        for (uint t = 0; t < nt; t++) {                                        \
            float s = simd_sum(acc[r][t]) * (SCALE_EXPR);                      \
            if (lane == 0) y[t * d.m + row] = s + (d.has_bias ? bias[row] : 0.0f); \
        }                                                                      \
    }

kernel void matvecn_bf16(device const ushort* W [[buffer(0)]], device const float* x [[buffer(1)]],
                         device float* y [[buffer(2)]], device const float* bias [[buffer(3)]],
                         constant MatDims& d [[buffer(4)]], device const float* scales [[buffer(5)]],
                         uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    MATVECN_SETUP
    for (uint i = lane * 8; i < d.k; i += 256) {
        uint4 w[MV_ROWS];
        for (uint r = 0; r < MV_ROWS; r++)
            w[r] = (row0 + r < d.m) ? *(device const uint4*)(W + (row0 + r) * d.k + i) : uint4(0);
        for (uint t = 0; t < nt; t++) {
            float4 xa = *(device const float4*)(x + t * d.k + i), xb = *(device const float4*)(x + t * d.k + i + 4);
            for (uint r = 0; r < MV_ROWS; r++) {
                float4 wa = float4(as_type<float>(w[r].x << 16), as_type<float>(w[r].x & 0xffff0000u),
                                   as_type<float>(w[r].y << 16), as_type<float>(w[r].y & 0xffff0000u));
                float4 wb = float4(as_type<float>(w[r].z << 16), as_type<float>(w[r].z & 0xffff0000u),
                                   as_type<float>(w[r].w << 16), as_type<float>(w[r].w & 0xffff0000u));
                acc[r][t] += dot(wa, xa) + dot(wb, xb);
            }
        }
    }
    MATVECN_STORE(1.0f)
}

kernel void matvecn_q8(device const char* W [[buffer(0)]], device const float* x [[buffer(1)]],
                       device float* y [[buffer(2)]], device const float* bias [[buffer(3)]],
                       constant MatDims& d [[buffer(4)]], device const float* scales [[buffer(5)]],
                       uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    MATVECN_SETUP
    for (uint i = lane * 16; i < d.k; i += 512) {
        char4 w[MV_ROWS][4];
        for (uint r = 0; r < MV_ROWS; r++) {
            device const char4* p = (device const char4*)(W + (row0 + r) * d.k + i);
            for (uint j = 0; j < 4; j++) w[r][j] = (row0 + r < d.m) ? p[j] : char4(0);
        }
        for (uint t = 0; t < nt; t++) {
            device const float4* xt = (device const float4*)(x + t * d.k + i);
            float4 x0 = xt[0], x1 = xt[1], x2 = xt[2], x3 = xt[3];
            for (uint r = 0; r < MV_ROWS; r++)
                acc[r][t] += dot(float4(w[r][0]), x0) + dot(float4(w[r][1]), x1) +
                             dot(float4(w[r][2]), x2) + dot(float4(w[r][3]), x3);
        }
    }
    MATVECN_STORE(scales[row])
}

kernel void matvecn_q4(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                       device float* y [[buffer(2)]], device const float* bias [[buffer(3)]],
                       constant MatDims& d [[buffer(4)]], device const float* scales [[buffer(5)]],
                       uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    MATVECN_SETUP
    uint groups = d.k / Q4_GROUP;
    for (uint g = lane; g < groups; g += 32) {
        uint4 b[MV_ROWS];
        float sc[MV_ROWS];
        for (uint r = 0; r < MV_ROWS; r++) {
            bool ok = row0 + r < d.m;
            b[r] = ok ? *(device const uint4*)(W + ((row0 + r) * groups + g) * (Q4_GROUP / 2)) : uint4(0);
            sc[r] = ok ? scales[(row0 + r) * groups + g] : 0.0f;
        }
        for (uint t = 0; t < nt; t++) {
            device const float4* xg = (device const float4*)(x + t * d.k + g * Q4_GROUP);
            float4 xs[8];
            for (uint j = 0; j < 8; j++) xs[j] = xg[j];
            for (uint r = 0; r < MV_ROWS; r++) {
                uint words[4] = {b[r].x, b[r].y, b[r].z, b[r].w};
                float part = 0;
                for (uint j = 0; j < 4; j++) {
                    uint v = words[j];
                    float4 lo = float4(float(v & 15), float((v >> 8) & 15), float((v >> 16) & 15), float((v >> 24) & 15));
                    float4 hi = float4(float((v >> 4) & 15), float((v >> 12) & 15), float((v >> 20) & 15), float(v >> 28));
                    part += dot(lo - 8.0f, xs[j]) + dot(hi - 8.0f, xs[j + 4]);
                }
                acc[r][t] += part * sc[r];
            }
        }
    }
    MATVECN_STORE(1.0f)
}

// ---------------------------------------------------------------------------
// Attention for long prompts, on the matrix units (FlashAttention-2 style).
//
// The `attention` kernel gives every (head, token) pair its own simdgroup,
// and each one reads all earlier keys and values from memory, one dot
// product at a time. This one gives a threadgroup one head and a block of
// 32 query tokens (4 simdgroups of 8 tokens), and walks the keys in blocks
// of 32:
//
//   1. The threadgroup copies the block's keys into threadgroup memory, so
//      they are read from memory once for 32 tokens instead of once each.
//   2. Each simdgroup scores its 8 tokens against the 32 keys as 8x8 matrix
//      multiplies (Q times K transposed), and stores the 8x32 scores.
//   3. Four threads per token update that token's running max m and sum l
//      (the same online softmax as above, masked so no token sees a later
//      one) and turn the scores into weights p.
//   4. The block's values replace the keys in threadgroup memory, and each
//      simdgroup adds p times V to its running output, after scaling the
//      output by exp(old m - new m). That scaling is a multiply by a diagonal
//      8x8 matrix, so no thread needs to know which output values it holds.
//
// Every value stays float32. Only the order of the additions changes.
//
// The approach follows FlashAttention-2 (Dao, 2023) as MLX's steel
// attention kernel (mlx/backend/metal/kernels/steel/attn, MIT license,
// Copyright 2024-26 Apple Inc.) does it on Apple GPUs: a block of queries per
// threadgroup, keys in blocks, an online softmax, and the matrix units for
// both products. No MLX code is copied. It differs from MLX in that it
// stages scores and weights in threadgroup memory, where MLX keeps them in
// registers.
//
// All rows of a pass must be one slot's consecutive positions; the host
// uses `attention` otherwise. Each thread owns no fixed dimensions here, so
// the kernel is a template on the head size D itself.
// ---------------------------------------------------------------------------

constant constexpr uint FA_Q = 32;        // query tokens per threadgroup
constant constexpr uint FA_K = 32;        // keys per block
constant constexpr uint FA_SLD = FA_K + 4;  // padded row of scores

#define ATTN_PREFILL_SIGNATURE                                                                  \
    (device const float* q [[buffer(0)]], device const float* kc [[buffer(1)]],                 \
     device const float* vc [[buffer(2)]], device float* out [[buffer(3)]],                     \
     constant AttnDims& d [[buffer(4)]], device const RowPos* rows [[buffer(5)]],               \
     constant uint& n [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],                 \
     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],      \
     uint lane [[thread_index_in_simdgroup]])

template <uint D>
kernel void attention_prefill ATTN_PREFILL_SIGNATURE {
    constexpr uint LD = D + 4;  // padded row of keys or values
    constexpr uint DF = D / 8;  // 8x8 blocks across a head
    threadgroup float kv[FA_K * LD];
    threadgroup float scores[4 * 8 * FA_SLD];
    threadgroup float diag[4 * 64];

    uint h = tg.x, t0 = tg.y * FA_Q;
    uint kvh = h / (d.q_heads / d.kv_heads);
    uint last = min(t0 + FA_Q, n) - 1;  // last real token of this block
    uint kmax = rows[last].pos;          // no token here sees past this key
    kc += rows[0].base * d.kv_stride + kvh * D;
    vc += rows[0].base * d.kv_stride + kvh * D;

    // This simdgroup's 8 tokens. One whose first token is past the end
    // computes on the block's first token instead and stores nothing. (The
    // q buffer has room for n rounded up to 8 rows.)
    uint s0 = t0 + sg * 8;
    bool active = s0 < n;
    simdgroup_float8x8 qf[DF];
    device const float* qrow = q + ((active ? s0 : t0) * d.q_heads + h) * D;
    for (uint i = 0; i < DF; i++) simdgroup_load(qf[i], qrow + i * 8, d.q_heads * D);

    // The token and key column this thread handles in the softmax step.
    uint row = lane / 4, col0 = (lane % 4) * 8;
    uint qpos = rows[min(s0 + row, last)].pos;
    float m = -INFINITY, l = 0;

    threadgroup float* sc = scores + sg * 8 * FA_SLD;
    threadgroup float* dg = diag + sg * 64;
    for (uint i = lane; i < 64; i += 32) dg[i] = 0;

    simdgroup_float8x8 o[DF];
    for (uint i = 0; i < DF; i++) o[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint c0 = 0; c0 <= kmax; c0 += FA_K) {
        // 1. Keys c0..c0+32 into threadgroup memory (zeros past kmax).
        for (uint i = tid; i < FA_K * D / 4; i += 128) {
            uint key = i / (D / 4), e = (i % (D / 4)) * 4;
            float4 v = 0;
            if (c0 + key <= kmax) v = *(device const float4*)(kc + (c0 + key) * d.kv_stride + e);
            *(threadgroup float4*)(kv + key * LD + e) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Scores: 8 tokens x 32 keys, as four 8x8 blocks.
        for (uint j = 0; j < FA_K / 8; j++) {
            simdgroup_float8x8 s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint i = 0; i < DF; i++) {
                simdgroup_float8x8 kt;
                simdgroup_load(kt, kv + j * 8 * LD + i * 8, LD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s, qf[i], kt, s);
            }
            simdgroup_store(s, sc + j * 8, FA_SLD);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Online softmax. Four neighboring threads share a token and
        // take 8 keys each, so the row max and sum need two shuffles.
        // A row past the last token read unused q values, which could be
        // anything. Give it key 0 alone instead, so that nothing it holds can
        // reach the real rows through the diagonal multiplies below.
        bool real = s0 + row < n;
        float sv[8];
        float bmax = -INFINITY;
        for (uint e = 0; e < 8; e++) {
            uint key = c0 + col0 + e;
            if (real)
                sv[e] = key <= qpos ? sc[row * FA_SLD + col0 + e] * d.scale : -INFINITY;
            else
                sv[e] = key == 0 ? 0.0f : -INFINITY;
            bmax = max(bmax, sv[e]);
        }
        bmax = max(bmax, simd_shuffle_xor(bmax, 1));
        bmax = max(bmax, simd_shuffle_xor(bmax, 2));
        float m_new = max(m, bmax);
        float correction = exp(m - m_new);
        float bsum = 0;
        for (uint e = 0; e < 8; e++) {
            float p = exp(sv[e] - m_new);  // exp(-inf) = 0 for masked keys
            sc[row * FA_SLD + col0 + e] = p;
            bsum += p;
        }
        bsum += simd_shuffle_xor(bsum, 1);
        bsum += simd_shuffle_xor(bsum, 2);
        l = l * correction + bsum;
        m = m_new;
        if (lane % 4 == 0) dg[row * 9] = correction;
        threadgroup_barrier(mem_flags::mem_threadgroup);  // everyone is done with the keys

        // 4. Values c0..c0+32 into the same memory, then o = diag(correction) o + p V.
        for (uint i = tid; i < FA_K * D / 4; i += 128) {
            uint key = i / (D / 4), e = (i % (D / 4)) * 4;
            float4 v = 0;
            if (c0 + key <= kmax) v = *(device const float4*)(vc + (c0 + key) * d.kv_stride + e);
            *(threadgroup float4*)(kv + key * LD + e) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 cm;
        simdgroup_load(cm, dg, 8);
        for (uint i = 0; i < DF; i++) simdgroup_multiply(o[i], cm, o[i]);
        for (uint j = 0; j < FA_K / 8; j++) {
            simdgroup_float8x8 p;
            simdgroup_load(p, sc + j * 8, FA_SLD);
            for (uint i = 0; i < DF; i++) {
                simdgroup_float8x8 v;
                simdgroup_load(v, kv + j * 8 * LD + i * 8, LD);
                simdgroup_multiply_accumulate(o[i], p, v, o[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // o / l, again as a diagonal multiply, then store the real tokens.
    if (lane % 4 == 0) dg[row * 9] = 1.0f / l;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 inv;
    simdgroup_load(inv, dg, 8);
    if (!active) return;
    device float* orow = out + (s0 * d.q_heads + h) * D;
    if (s0 + 8 <= n) {
        for (uint i = 0; i < DF; i++) {
            simdgroup_multiply(o[i], inv, o[i]);
            simdgroup_store(o[i], orow + i * 8, d.q_heads * D);
        }
        return;
    }
    for (uint i = 0; i < DF; i++) {
        simdgroup_multiply(o[i], inv, o[i]);
        simdgroup_store(o[i], sc, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < 64; e += 32)
            if (s0 + e / 8 < n) orow[(e / 8) * d.q_heads * D + i * 8 + e % 8] = sc[e];
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("attention_prefill_32")]] kernel void attention_prefill<32> ATTN_PREFILL_SIGNATURE;
template [[host_name("attention_prefill_64")]] kernel void attention_prefill<64> ATTN_PREFILL_SIGNATURE;
template [[host_name("attention_prefill_96")]] kernel void attention_prefill<96> ATTN_PREFILL_SIGNATURE;
template [[host_name("attention_prefill_128")]] kernel void attention_prefill<128> ATTN_PREFILL_SIGNATURE;
