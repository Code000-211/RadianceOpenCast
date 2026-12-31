// opencast_tap_v21_live.hip -- ABI-53 proxy plugin wrapping libr4d_nemochonk.so (and generic wres models).
// OpenCAST v2.1 LIVE STUDIO + ADAPTIVE TASK-ROUTED GPU STEERING:
//   - Zero-reload host-mapped `LiveCtrlBlock` (`live_ctrl.bin`) polled by a lightweight host watcher
//     thread (< 2 ms) -> active AQL graphs immediately reflect slider changes with zero model reload!
//   - Per-Route `PolicyTable[6]` (4 domains + BYPASS + MANUAL) with per-bank signed alphas,
//     3-band layer weights (`w_early`, `w_mid`, `w_late`), Geodesic CNP vs. Subspace Ablation
//     (`h <- h - alpha * (h . u) * u`), and per-route Dual-Safety-Governor thresholds.
//   - Stage-B Continuous `AlphaHead` (`64 -> 8` bounded linear head in `LiveCtrlBlock`) blended with
//     the Per-Route Policy on GPU at Layer 22 `[THINK]`, guarded by OOD fallback -> 0.0.
//   - Built-in Pulse Random-Direction Control (deterministic SplitMix32 GPU unit vector, zero VRAM).
//   - Dynamic `hidden_dim` & `hc_streams` from OCRV header / env (ready for NemoChonk-Flash-422B
//     and standard 1-stream models with zero recompile).
//   - AQL-safe In-Place OCRV Pack Hot-Swap (constant device pointer `g_dev_pack[r]`).
//   - Host-mapped `LiveTelemBlock` (`live_telem.bin`) with 32 counters + 64-entry ring buffer of
//     per-prompt L22 `[THINK]` 64-D projections (`p_last`) for online router/AlphaHead learning.
#include <hip/hip_runtime.h>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <unordered_map>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

#include "rad_abi.h"
#if defined(__has_include)
#if __has_include("rad_abi_layout.h")
#include "rad_abi_layout.h"
#endif
#else
#include "rad_abi_layout.h"
#endif

namespace {

using AbiVerFn        = uint32_t (*)(void);
using AbiLayoutFn     = uint64_t (*)(void);
using PluginInfoFn    = const RadPluginInfo* (*)(void);
using CountFn         = int (*)(void);
using SchemaAtFn      = const RadOpSchema* (*)(int);
using KernelAtFn      = const RadKernelInfo* (*)(int);
using OpenFn          = int (*)(void);
using CloseFn         = void (*)(void);
using FreedFn         = void (*)(const void*, int64_t);
using PerKernelFn     = int (*)(int);
using RadMemcpyAsFn   = int (*)(void*, const void*, int64_t, RadStream);
using RadDevAllocFn   = void* (*)(int64_t, int);
using RadDevPtrFn     = void* (*)(void*);

constexpr int kRadMemDevice      = 0;
constexpr int kRadMemHostMapped  = 3;
constexpr int kMaxRanks          = 16;
constexpr int kMaxRowsBuf        = 32768;
constexpr uint32_t kSeqTableSz   = 512;
constexpr uint32_t kSeqMask      = kSeqTableSz - 1;
constexpr int kMaxDomRoutes      = 4;
constexpr int kMaxRoutes         = 6;  // 0..3 domains, 4 = BYPASS, 5 = MANUAL
constexpr int kRouteBypass       = 4;
constexpr int kRouteManual       = 5;
constexpr int kMaxBanks          = 32;
constexpr int kMetaDim           = 8;
constexpr int kMaxSidSlots       = 6;
constexpr int kRingDepth         = 16;
constexpr int kSketchDim         = 64;
constexpr int kProjDim           = 64;
constexpr int kNumCounts         = 32;
constexpr int kPromptRingCap     = 64;
constexpr int kReqQueueCap       = 16;
constexpr int kThreads           = 256;

constexpr uint32_t kCtrlMagic    = 0x434C434Fu; // "OCLC"
constexpr uint32_t kTelemMagic   = 0x544C434Fu; // "OCLT"
constexpr uint32_t kProtoVer     = 4u;

constexpr uint32_t kRouterManual     = 0u;
constexpr uint32_t kRouterPerRoute   = 1u;
constexpr uint32_t kRouterContinuous = 2u;

constexpr uint32_t kFlagMasterEnable   = 1u << 0;
constexpr uint32_t kFlagPulseRandom    = 1u << 1;
constexpr uint32_t kFlagLogThinkProj   = 1u << 2;
constexpr uint32_t kFlagResetTelem     = 1u << 3;
constexpr uint32_t kFlagDynamicDecode  = 1u << 4;
constexpr uint32_t kFlagHydraMudecOod  = 1u << 5;
constexpr uint32_t kFlagHydraChunkPi   = 1u << 6;
constexpr uint32_t kFlagHydraDeadzone  = 1u << 7;
constexpr uint32_t kFlagHydraPhaseProbe = 1u << 8;
constexpr uint32_t kFlagHydraMoeRouter  = 1u << 9;
constexpr uint32_t kFlagHydraMoeTap     = 1u << 10;
constexpr uint32_t kFlagHydraVmfGate    = 1u << 11;
constexpr uint32_t kFlagConditionalAbl  = 1u << 12;

constexpr int kMaxMoeLayers  = 64;
constexpr int kMaxMoeExperts = 256;

constexpr uint32_t kReqFlagMaster     = 1u << 0;
constexpr uint32_t kReqFlagAlphaHead  = 1u << 1;
constexpr uint32_t kReqFlagPinExact   = 1u << 2;
constexpr uint32_t kPinFlagRefLatched = 0x20000000u;

// Byte-exact POD structs shared with opencast/studio/protocol.py (Protocol v4)
struct RoutePolicy {
    float    bank_alpha[kMaxBanks];
    uint32_t ablation_mask;
    float    band_w[3];
    int32_t  cap_decay_start;
    int32_t  cap_decay_end;
    int32_t  gen_start;
    int32_t  gen_full;
    float    floor_w;
    float    rep_cos_thr;
    int32_t  rep_streak_thr;
    float    max_abs_alpha;
};
static_assert(sizeof(RoutePolicy) == 176, "RoutePolicy size mismatch");

struct RequestPolicySlot {
    uint64_t    req_seq;
    uint32_t    flags_override;
    int32_t     hint_route;
    RoutePolicy policy;
};
static_assert(sizeof(RequestPolicySlot) == 192, "RequestPolicySlot size mismatch");

struct LiveCtrlBlock {
    uint32_t magic;
    uint32_t version;
    uint32_t ctrl_seq;
    uint32_t pack_gen;
    uint32_t router_mode;
    uint32_t active_banks;
    uint32_t hc_streams;
    uint32_t flags;
    float    cnp_clamp;
    float    min_active_score;
    float    ood_mult;
    float    soft_temp;
    float    soft_min_prob;
    int32_t  soft_topk;
    uint32_t pulse_seed;
    float    pulse_alpha;

    RoutePolicy policies[kMaxRoutes];

    float    alpha_head_W[kMaxBanks][kProjDim];
    float    alpha_head_b[kMaxBanks];
    float    alpha_head_min[kMaxBanks];
    float    alpha_head_max[kMaxBanks];
    float    alpha_head_blend;
    uint32_t alpha_head_enabled;

    float    meta_head_W[kMetaDim][kProjDim];
    float    meta_head_b[kMetaDim];
    float    meta_head_min[kMetaDim];
    float    meta_head_max[kMetaDim];
    float    meta_head_blend;
    uint32_t meta_head_enabled;
    uint32_t decode_stride;
    float    decode_ema;
    uint32_t active_topk;
    float    refusal_abl_thr;

    uint32_t req_queue_head;
    uint32_t req_queue_mode;
    uint32_t alpha_active_mask;
    uint32_t meta_active_mask;
    float    mid_ood_cos_min;
    float    pi_recur_thr;
    float    pi_vel_thr;
    float    pi_kp;
    float    pi_ki;
    float    deadzone_thr;
    uint32_t min_mid_decode_gen;
    float    moe_bias_scale;
    RequestPolicySlot req_queue[kReqQueueCap];
    uint8_t  pad[32768 - (64 + kMaxRoutes * 176 + kMaxBanks * kProjDim * 4 + kMaxBanks * 12 + 8 +
                          kMetaDim * kProjDim * 4 + kMetaDim * 12 + 24 + 48 + kReqQueueCap * 192)];
};
static_assert(sizeof(LiveCtrlBlock) == 32768, "LiveCtrlBlock size mismatch");

struct PromptLogEntry {
    uint64_t seq_id;
    int32_t  top_route;
    int32_t  second_route;
    float    ood_dist;
    float    route_scores[4];
    float    route_weights[4];
    float    applied_alphas[kMaxBanks];
    float    p_last[kProjDim];
    uint32_t pad[3];
};
static_assert(sizeof(PromptLogEntry) == 448, "PromptLogEntry size mismatch");

struct LiveTelemBlock {
    uint32_t magic;
    uint32_t version;
    uint32_t telem_seq;
    uint32_t ack_ctrl_seq;
    uint32_t ack_pack_gen;
    uint32_t pack_R;
    uint32_t pack_L;
    uint32_t pack_D;
    uint32_t pack_rl;
    uint32_t hc_streams;
    uint32_t swap_status;
    uint32_t prompt_ring_head;
    uint32_t reserved[4];
    uint64_t counts[kNumCounts];
    PromptLogEntry prompts[kPromptRingCap];
    uint8_t  pad[32768 - (64 + 256 + kPromptRingCap * 448)];
};
static_assert(sizeof(LiveTelemBlock) == 32768, "LiveTelemBlock size mismatch");

// Compact per-sequence resolved steering recipe pinned to `sid` (multi-user batch safe + mid-decode drift-free!)
struct SeqResolvedPolicy {
    float    bank_alpha[kMaxBanks];
    float    base_bank_alpha[kMaxBanks];
    uint32_t ablation_mask;
    uint32_t base_ablation_mask;
    float    band_w[3];
    float    base_band_w[3];
    int32_t  cap_decay_start;
    int32_t  cap_decay_end;
    int32_t  gen_start;
    int32_t  gen_full;
    int32_t  base_gen_start;
    int32_t  base_gen_span;
    float    floor_w;
    float    base_floor_w;
    float    rep_cos_thr;
    float    base_rep_cos_thr;
    int32_t  rep_streak_thr;
    int32_t  base_rep_streak_thr;
    float    max_abs_alpha;
    uint32_t pin_flags; // bit 31 = pinned by System-1 RequestPolicyQueue; low bits = flags_override
    // Hydra H1/H2 per-sequence trajectory & Chunk-Mean CountSketch PI state (auto-replicated across tree-spec slots!)
    float    p0_proj[kProjDim];
    uint32_t p0_valid;
    float    chunk_acc[kSketchDim];
    int32_t  chunk_tok_cnt;
    float    chunk_ring[kRingDepth][kSketchDim];
    int32_t  chunk_head;
    int32_t  chunk_len;
    int32_t  chunk_total;
    float    pi_integral;
    float    pi_vel_ema;
    float    pi_last_recur;
    float    pi_brake_add;
    float    pi_pivot_add;
};

__device__ __forceinline__ float bf16_to_f32_d(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}
__device__ __forceinline__ uint16_t f32_to_bf16_rne_d(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}
__device__ __forceinline__ float block_sum_f32(float v, float* smem) {
    const int tid = threadIdx.x;
    smem[tid] = v;
    __syncthreads();
    for (int s = kThreads >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    const float res = smem[0];
    __syncthreads();
    return res;
}
__device__ __forceinline__ float fast_block_sum_t0(float v, float* smem) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float out = 0.0f;
    if (tid == 0) {
        constexpr int kSubWarps = kThreads >> 5;
        for (int w = 0; w < kSubWarps; ++w) out += smem[w];
    }
    __syncthreads();
    return out;
}
__device__ __forceinline__ void fast_block_sum3_t0(
    float v0, float v1, float v2, float* smem, float& o0, float& o1, float& o2) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kSubWarps = kThreads >> 5;
    v0 += __shfl_xor(v0, 16, 32); v1 += __shfl_xor(v1, 16, 32); v2 += __shfl_xor(v2, 16, 32);
    v0 += __shfl_xor(v0, 8, 32);  v1 += __shfl_xor(v1, 8, 32);  v2 += __shfl_xor(v2, 8, 32);
    v0 += __shfl_xor(v0, 4, 32);  v1 += __shfl_xor(v1, 4, 32);  v2 += __shfl_xor(v2, 4, 32);
    v0 += __shfl_xor(v0, 2, 32);  v1 += __shfl_xor(v1, 2, 32);  v2 += __shfl_xor(v2, 2, 32);
    v0 += __shfl_xor(v0, 1, 32);  v1 += __shfl_xor(v1, 1, 32);  v2 += __shfl_xor(v2, 1, 32);
    if (lane == 0) {
        smem[warp] = v0;
        smem[kSubWarps + warp] = v1;
        smem[2 * kSubWarps + warp] = v2;
    }
    __syncthreads();
    if (tid == 0) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        for (int w = 0; w < kSubWarps; ++w) {
            s0 += smem[w];
            s1 += smem[kSubWarps + w];
            s2 += smem[2 * kSubWarps + w];
        }
        o0 = s0; o1 = s1; o2 = s2;
    }
}
__device__ __forceinline__ void unpack_bf16x8(uint4 v, float out[8]) {
    out[0] = __uint_as_float((v.x & 0xFFFFu) << 16);
    out[1] = __uint_as_float(v.x & 0xFFFF0000u);
    out[2] = __uint_as_float((v.y & 0xFFFFu) << 16);
    out[3] = __uint_as_float(v.y & 0xFFFF0000u);
    out[4] = __uint_as_float((v.z & 0xFFFFu) << 16);
    out[5] = __uint_as_float(v.z & 0xFFFF0000u);
    out[6] = __uint_as_float((v.w & 0xFFFFu) << 16);
    out[7] = __uint_as_float(v.w & 0xFFFF0000u);
}
__device__ __forceinline__ uint4 pack_bf16x8_rne(const float in[8]) {
    uint4 v;
    v.x = static_cast<uint32_t>(f32_to_bf16_rne_d(in[0])) | (static_cast<uint32_t>(f32_to_bf16_rne_d(in[1])) << 16);
    v.y = static_cast<uint32_t>(f32_to_bf16_rne_d(in[2])) | (static_cast<uint32_t>(f32_to_bf16_rne_d(in[3])) << 16);
    v.z = static_cast<uint32_t>(f32_to_bf16_rne_d(in[4])) | (static_cast<uint32_t>(f32_to_bf16_rne_d(in[5])) << 16);
    v.w = static_cast<uint32_t>(f32_to_bf16_rne_d(in[6])) | (static_cast<uint32_t>(f32_to_bf16_rne_d(in[7])) << 16);
    return v;
}
static inline uint16_t f32_to_bf16_rne_host(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}
__device__ __forceinline__ int32_t read_int_elem(const void* ptr, int dtype, int64_t idx) {
    if (!ptr) return 0;
    if (dtype == RAD_I64) return static_cast<int32_t>(static_cast<const int64_t*>(ptr)[idx]);
    if (dtype == RAD_U32) return static_cast<int32_t>(static_cast<const uint32_t*>(ptr)[idx]);
    if (dtype == RAD_U8 || dtype == RAD_BOOL) return static_cast<int32_t>(static_cast<const uint8_t*>(ptr)[idx]);
    if (dtype == RAD_I8) return static_cast<int32_t>(static_cast<const int8_t*>(ptr)[idx]);
    return static_cast<const int32_t*>(ptr)[idx];
}
// Deterministic SplitMix32 hash -> symmetric uniform [-1, 1] for Pulse Random-Direction Control
__device__ __forceinline__ float pulse_rand_elem(uint32_t seed, uint32_t li, uint32_t st, uint32_t c) {
    uint32_t x = seed ^ (li * 0x9E3779B9u) ^ (st * 0x85EBCA6Bu) ^ (c * 0xC2B2AE35u);
    x += 0x9E3779B9u;
    x = (x ^ (x >> 16)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13)) * 0xC2B2AE35u;
    x = x ^ (x >> 16);
    return (static_cast<float>(x & 0x00FFFFFFu) * (1.0f / 8388608.0f)) - 1.0f;
}

__device__ __forceinline__ void snapshot_seq_bases(SeqResolvedPolicy& dst) {
    for (int k = 0; k < kMaxBanks; ++k) dst.base_bank_alpha[k] = dst.bank_alpha[k];
    dst.base_ablation_mask  = dst.ablation_mask;
    dst.base_band_w[0]      = dst.band_w[0];
    dst.base_band_w[1]      = dst.band_w[1];
    dst.base_band_w[2]      = dst.band_w[2];
    dst.base_gen_start      = dst.gen_start;
    dst.base_gen_span       = (dst.gen_full > dst.gen_start) ? (dst.gen_full - dst.gen_start) : 1024;
    dst.base_floor_w        = dst.floor_w;
    dst.base_rep_cos_thr    = dst.rep_cos_thr;
    dst.base_rep_streak_thr = dst.rep_streak_thr;
}

__device__ __forceinline__ void copy_route_to_seq(const RoutePolicy& src, SeqResolvedPolicy& dst) {
    for (int k = 0; k < kMaxBanks; ++k) dst.bank_alpha[k] = src.bank_alpha[k];
    dst.ablation_mask   = src.ablation_mask;
    dst.band_w[0]       = src.band_w[0];
    dst.band_w[1]       = src.band_w[1];
    dst.band_w[2]       = src.band_w[2];
    dst.cap_decay_start = src.cap_decay_start;
    dst.cap_decay_end   = src.cap_decay_end;
    dst.gen_start       = src.gen_start;
    dst.gen_full        = src.gen_full;
    dst.floor_w         = src.floor_w;
    dst.rep_cos_thr     = src.rep_cos_thr;
    dst.rep_streak_thr  = src.rep_streak_thr;
    dst.max_abs_alpha   = src.max_abs_alpha;
    dst.pin_flags       = 0u;
    dst.p0_valid        = 0u;
    dst.chunk_tok_cnt   = 0;
    dst.chunk_head      = 0;
    dst.chunk_len       = 0;
    dst.chunk_total     = 0;
    dst.pi_integral     = 0.0f;
    dst.pi_vel_ema      = 0.35f;
    dst.pi_last_recur   = 0.0f;
    dst.pi_brake_add    = 0.0f;
    dst.pi_pivot_add    = 0.0f;
    for (int i = 0; i < kSketchDim; ++i) dst.chunk_acc[i] = 0.0f;
    snapshot_seq_bases(dst);
}

// Unified Protocol v4 Continuous Controller (32-bank AlphaHead + 8-output MetaHead + Top-K sparsity + EMA)
// Supports Hydra H1 (mu_dec + OOD drift damping + per-row active mask), H3 (dead-zone zero-drift + norm cap),
// and full-D Layer-22 activation-gated dynamic refusal ablation (`kFlagConditionalAbl`).
__device__ __forceinline__ float compute_ablation_coeff(
    float hu,
    float uu,
    float hh,
    float wk,
    bool conditional,
    float cos_thr,
    bool latched,
    bool& tripped_now,
    float& out_cos_pos) {
    tripped_now = false;
    const float cos_hu = (hh > 1e-18f && uu > 1e-18f) ? (hu * rsqrtf(hh * uu)) : 0.0f;
    out_cos_pos = fmaxf(0.0f, cos_hu);
    if (uu <= 1e-18f) return 0.0f;
    if (conditional) {
        if (hu <= 0.0f) return 0.0f;
        if (!latched) {
            if (cos_hu <= cos_thr) return 0.0f;
            tripped_now = true;
        }
        return wk * (hu / uu);
    }
    const float wk_eff = (hu > 0.0f || wk <= 1.0f) ? wk : fmaxf(0.0f, 2.0f - wk);
    return wk_eff * (hu / uu);
}

__device__ __forceinline__ float compute_l22_refusal_cos(
    const uint16_t* __restrict__ rptr,
    const float* __restrict__ exp_bank,
    uint32_t R,
    uint32_t L,
    uint32_t D,
    uint32_t rl,
    float* __restrict__ smem) {
    const int tid = threadIdx.x;
    if (!exp_bank || R <= 3u || rl >= L) return 0.0f;
    const size_t layer_stride = static_cast<size_t>(D);
    const size_t exp_stride = static_cast<size_t>(L) * D;
    float best_cos = 0.0f;
    const uint32_t banks[6] = {3u, 16u, 18u, 19u, 20u, 21u};
    for (int bi = 0; bi < 6; ++bi) {
        const uint32_t k = banks[bi];
        if (k >= R) continue;
        const float* uk = exp_bank + static_cast<size_t>(k) * exp_stride + static_cast<size_t>(rl) * layer_stride;
        float acc_hu = 0.0f, acc_uu = 0.0f, acc_hh = 0.0f;
        for (uint32_t c = tid; c < D; c += kThreads) {
            float h = bf16_to_f32_d(rptr[c]);
            float u = uk[c];
            acc_hu += h * u;
            acc_uu += u * u;
            acc_hh += h * h;
        }
        float hu = 0.0f, uu = 0.0f, hh = 0.0f;
        fast_block_sum3_t0(acc_hu, acc_uu, acc_hh, smem, hu, uu, hh);
        if (tid == 0 && uu > 1e-12f && hh > 1e-18f) {
            float cval = hu * rsqrtf(hh * uu);
            if (cval > best_cos) best_cos = cval;
        }
        __syncthreads();
    }
    return best_cos;
}

__device__ __forceinline__ bool apply_dynamic_heads_to_seq(
    SeqResolvedPolicy& rp,
    const LiveCtrlBlock* ctrl,
    const float* p_vec,
    uint32_t pack_R,
    bool is_mid_decode,
    int32_t cur_gen = 0,
    float cos_l22_ref = 0.0f) {
    bool did_any = false;
    const bool use_h1 = ((ctrl->flags & kFlagHydraMudecOod) != 0u);
    const bool use_h3 = ((ctrl->flags & kFlagHydraDeadzone) != 0u);
    if (is_mid_decode && use_h3 && ctrl->min_mid_decode_gen > 0u && cur_gen < static_cast<int32_t>(ctrl->min_mid_decode_gen)) {
        return false;
    }

    float eta = is_mid_decode ? fminf(1.0f, fmaxf(0.01f, ctrl->decode_ema)) : 1.0f;
    // H1: Mid-decode cosine-drift OOD damping (or 2026 Spherical Steering vMF confidence gate, arXiv:2602.08169)
    if (is_mid_decode && (use_h1 || ((ctrl->flags & kFlagHydraVmfGate) != 0u)) && rp.p0_valid != 0u) {
        float dot = 0.0f, n0 = 0.0f, n1 = 0.0f;
        for (int j = 0; j < kProjDim; ++j) {
            dot += rp.p0_proj[j] * p_vec[j];
            n0 += rp.p0_proj[j] * rp.p0_proj[j];
            n1 += p_vec[j] * p_vec[j];
        }
        float csim = (n0 > 1e-12f && n1 > 1e-12f) ? (dot * rsqrtf(n0 * n1)) : 0.0f;
        if ((ctrl->flags & kFlagHydraVmfGate) != 0u) {
            // Closed-form von Mises-Fisher (vMF) smooth probabilistic confidence gate (kappa = 8.0, center = 0.45)
            float vmf_gate = 1.0f / (1.0f + expf(-8.0f * (csim - 0.45f)));
            if (vmf_gate < 0.02f) return false;
            eta *= vmf_gate;
        } else {
            float floor_c = ctrl->mid_ood_cos_min;
            float damp = fminf(1.0f, fmaxf(0.0f, (csim - floor_c) / fmaxf(0.15f, 0.70f - floor_c)));
            if (damp < 1e-4f) return false;
            eta *= damp;
        }
    }

    const int lim = (pack_R > 0u && pack_R < static_cast<uint32_t>(kMaxBanks))
        ? static_cast<int>(pack_R)
        : kMaxBanks;
    const uint32_t a_mask = (use_h1 && ctrl->alpha_active_mask != 0u) ? ctrl->alpha_active_mask : 0xFFFFFFFFu;
    const uint32_t m_mask = (use_h1 && ctrl->meta_active_mask != 0u) ? ctrl->meta_active_mask : 0xFFu;

    // 1. 32-Bank Continuous AlphaHead + Top-K non-governor sparsity + H3 Dead-Zone
    if (ctrl->alpha_head_enabled != 0u && ctrl->alpha_head_blend > 1e-5f) {
        const float beta_a = fminf(1.0f, fmaxf(0.0f, ctrl->alpha_head_blend));
        float target_a[kMaxBanks];
        for (int k = 0; k < kMaxBanks; ++k) {
            if (k < lim) {
                if (((a_mask >> k) & 1u) == 0u) {
                    // H1: Rejected/inactive AlphaHead row preserves its base anchor untouched (zero silent shrinkage!)
                    target_a[k] = rp.base_bank_alpha[k];
                } else {
                    float pred = ctrl->alpha_head_b[k];
                    for (int j = 0; j < kProjDim; ++j) pred += ctrl->alpha_head_W[k][j] * p_vec[j];
                    pred = fmaxf(ctrl->alpha_head_min[k], fminf(ctrl->alpha_head_max[k], pred));
                    target_a[k] = (1.0f - beta_a) * rp.base_bank_alpha[k] + beta_a * pred;
                }
            } else {
                target_a[k] = 0.0f;
            }
        }
        const uint32_t topk = ctrl->active_topk;
        if (topk > 0u && topk < static_cast<uint32_t>(lim)) {
            uint32_t keep_mask = (1u << 4) | (1u << 5); // Always preserve governors B4/B5
            for (uint32_t pick = 0u; pick < topk; ++pick) {
                int best_k = -1;
                float best_mag = 1e-6f;
                for (int k = 0; k < lim; ++k) {
                    if ((keep_mask >> k) & 1u) continue;
                    float mag = fabsf(target_a[k]);
                    if (mag > best_mag) {
                        best_mag = mag;
                        best_k = k;
                    }
                }
                if (best_k < 0) break;
                keep_mask |= (1u << best_k);
            }
            for (int k = 0; k < lim; ++k) {
                if (((keep_mask >> k) & 1u) == 0u) target_a[k] = 0.0f;
            }
        }
        // H3: One-sided Dead-Zone snap-to-zero (enables exact bitwise zero-writeback skip on healthy prompts!)
        const float dz = use_h3 ? ctrl->deadzone_thr : 0.0f;
        for (int k = 0; k < kMaxBanks; ++k) {
            float v = (1.0f - eta) * rp.bank_alpha[k] + eta * target_a[k];
            if (dz > 0.0f && k != 4 && k != 5 && (((rp.ablation_mask >> k) & 1u) == 0u) && fabsf(v) < dz) {
                v = 0.0f;
            }
            rp.bank_alpha[k] = v;
        }
        // H3: Enforce safety L1/Linf budget (`max_abs_alpha`) across non-governor, non-ablated banks
        if (use_h3 && rp.max_abs_alpha > 1e-4f) {
            float cap_sum = 0.0f;
            for (int k = 0; k < lim; ++k) {
                if (k != 4 && k != 5 && (((rp.ablation_mask >> k) & 1u) == 0u)) cap_sum += fabsf(rp.bank_alpha[k]);
            }
            float budget = fmaxf(0.04f, rp.max_abs_alpha * 1.5f);
            if (cap_sum > budget) {
                float sc = budget / cap_sum;
                for (int k = 0; k < lim; ++k) {
                    if (k != 4 && k != 5 && (((rp.ablation_mask >> k) & 1u) == 0u)) rp.bank_alpha[k] *= sc;
                }
            }
        }
        did_any = true;
    }

    // 2. 8-Output Continuous MetaHead (Layer-Depth EQ, Thinking Brake, Anti-Loop, Dynamic Refusal Ablation)
    if (ctrl->meta_head_enabled != 0u && ctrl->meta_head_blend > 1e-5f) {
        const float beta_m = fminf(1.0f, fmaxf(0.0f, ctrl->meta_head_blend));
        float m[kMetaDim];
        for (int i = 0; i < kMetaDim; ++i) {
            float pred = ctrl->meta_head_b[i];
            for (int j = 0; j < kProjDim; ++j) pred += ctrl->meta_head_W[i][j] * p_vec[j];
            m[i] = fmaxf(ctrl->meta_head_min[i], fminf(ctrl->meta_head_max[i], pred));
        }
        // 0..2: Layer-Depth EQ (w_early, w_mid, w_late)
        for (int b = 0; b < 3; ++b) {
            if (((m_mask >> b) & 1u) == 0u) continue;
            float tb = fmaxf(0.0f, fminf(2.5f, (1.0f - beta_m) * rp.base_band_w[b] + beta_m * m[b]));
            rp.band_w[b] = (1.0f - eta) * rp.band_w[b] + eta * tb;
        }
        // 3..4: Dynamic Thinking Brake onset & floor
        if ((m_mask >> 3) & 1u) {
            float t_gs_scale = (1.0f - beta_m) * 1.0f + beta_m * m[3];
            float t_gs = fmaxf(128.0f, static_cast<float>(rp.base_gen_start) * t_gs_scale);
            rp.gen_start = static_cast<int32_t>((1.0f - eta) * static_cast<float>(rp.gen_start) + eta * t_gs + 0.5f);
            int32_t span = (rp.base_gen_span > 512) ? rp.base_gen_span : 512;
            rp.gen_full = rp.gen_start + span;
        }
        if ((m_mask >> 4) & 1u) {
            float t_flw = fmaxf(0.0f, fminf(1.0f, (1.0f - beta_m) * rp.base_floor_w + beta_m * m[4]));
            rp.floor_w = (1.0f - eta) * rp.floor_w + eta * t_flw;
        }
        // 5..6: Dynamic Anti-Loop streak & cosine threshold
        if ((m_mask >> 5) & 1u) {
            float t_rs_scale = (1.0f - beta_m) * 1.0f + beta_m * m[5];
            float t_rs = fmaxf(4.0f, fminf(512.0f, static_cast<float>(rp.base_rep_streak_thr) * t_rs_scale));
            rp.rep_streak_thr = static_cast<int32_t>((1.0f - eta) * static_cast<float>(rp.rep_streak_thr) + eta * t_rs + 0.5f);
        }
        if ((m_mask >> 6) & 1u) {
            float t_rcos = fmaxf(0.65f, fminf(0.995f, rp.base_rep_cos_thr + beta_m * m[6]));
            rp.rep_cos_thr = (1.0f - eta) * rp.rep_cos_thr + eta * t_rcos;
        }
        // 7: Dynamic Oscillation-Free Subspace & Early-Layer Global Ablation on B3 + B16
        if ((m_mask >> 7) & 1u) {
            const bool cond_abl = ((ctrl->flags & kFlagConditionalAbl) != 0u);
            const float thr = (ctrl->refusal_abl_thr > 0.005f) ? ctrl->refusal_abl_thr : 0.06f;
            const float t_meta = fmaxf(0.0f, fminf(2.50f, beta_m * m[7]));
            float t_probe = 0.0f;
            if (cond_abl && cos_l22_ref > thr) {
                const float g = fminf(1.0f, (cos_l22_ref - thr) / 0.03f);
                const float tgt_amp = fmaxf(1.0f, fmaxf(rp.base_bank_alpha[3], rp.base_bank_alpha[16]));
                t_probe = tgt_amp * g;
            }
            const float t_ref = fmaxf(t_meta, t_probe);
            const uint32_t ref_bits = (1u << 3) | (1u << 16);
            if ((cond_abl && t_probe > 1e-4f) || (t_meta >= thr)) {
                rp.ablation_mask |= ref_bits;
                float tgt3  = fmaxf(rp.base_bank_alpha[3], t_ref);
                float tgt16 = fmaxf(rp.base_bank_alpha[16], t_ref);
                rp.bank_alpha[3]  = (1.0f - eta) * rp.bank_alpha[3]  + eta * tgt3;
                rp.bank_alpha[16] = (1.0f - eta) * rp.bank_alpha[16] + eta * tgt16;
            } else {
                rp.ablation_mask = (rp.ablation_mask & ~ref_bits) | (rp.base_ablation_mask & ref_bits);
                if (((rp.base_ablation_mask >> 3) & 1u) == 0u && ctrl->alpha_head_enabled == 0u) {
                    rp.bank_alpha[3] = (1.0f - eta) * rp.bank_alpha[3] + eta * rp.base_bank_alpha[3];
                }
                if (((rp.base_ablation_mask >> 16) & 1u) == 0u && ctrl->alpha_head_enabled == 0u) {
                    rp.bank_alpha[16] = (1.0f - eta) * rp.bank_alpha[16] + eta * rp.base_bank_alpha[16];
                }
            }
        }
        did_any = true;
    }

    // 3. Tier 2: Residual-Stream Cognitive-Phase Probe (Routes of Reasoning, arXiv:2611.05919)
    // Detects stalled reflection/overthinking on `wres` mid-decode and gently ramps B4 conclusion brake.
    if (is_mid_decode && ((ctrl->flags & kFlagHydraPhaseProbe) != 0u) && cur_gen >= 3500) {
        float dot0 = 0.0f, n0 = 0.0f, nd = 0.0f;
        for (int j = 0; j < kProjDim; ++j) {
            dot0 += p_vec[j] * rp.p0_proj[j];
            n0   += rp.p0_proj[j] * rp.p0_proj[j];
            nd   += p_vec[j] * p_vec[j];
        }
        float cos0 = (n0 > 1e-12f && nd > 1e-12f) ? (dot0 * rsqrtf(n0 * nd)) : 1.0f;
        if (cos0 < 0.72f) {
            float extra_b4 = 0.012f * fminf(1.0f, (0.72f - cos0) / 0.30f);
            float tgt_b4 = fminf(0.060f, fmaxf(rp.bank_alpha[4], rp.base_bank_alpha[4] + extra_b4));
            rp.bank_alpha[4] = (1.0f - eta) * rp.bank_alpha[4] + eta * tgt_b4;
            int32_t early_gs = static_cast<int32_t>(static_cast<float>(rp.base_gen_start) * 0.75f);
            if (early_gs >= 2500 && rp.gen_start > early_gs) {
                rp.gen_start = early_gs;
                int32_t span = (rp.base_gen_span > 512) ? rp.base_gen_span : 512;
                rp.gen_full = rp.gen_start + span;
            }
            did_any = true;
        }
    }
    return did_any;
}

// Tier 3 MoE Router Kernels (AQL-graph-invariant: ALWAYS launched with GPU-side flag check!)
__global__ void ocast_moe_add_bias_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    const float* __restrict__ delta,
    int n_expert,
    const LiveCtrlBlock* __restrict__ ctrl) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n_expert) {
        bool en = ctrl && ((ctrl->flags & kFlagMasterEnable) != 0u) && ((ctrl->flags & kFlagHydraMoeRouter) != 0u);
        float sc = en ? ctrl->moe_bias_scale : 0.0f;
        dst[i] = src[i] + (sc != 0.0f ? (sc * delta[i]) : 0.0f);
    }
}

__global__ void ocast_moe_add_bias_bf16_kernel(
    uint16_t* __restrict__ dst,
    const uint16_t* __restrict__ src,
    const float* __restrict__ delta,
    int n_expert,
    const LiveCtrlBlock* __restrict__ ctrl) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n_expert) {
        bool en = ctrl && ((ctrl->flags & kFlagMasterEnable) != 0u) && ((ctrl->flags & kFlagHydraMoeRouter) != 0u);
        float sc = en ? ctrl->moe_bias_scale : 0.0f;
        dst[i] = (sc != 0.0f) ? f32_to_bf16_rne_d(bf16_to_f32_d(src[i]) + sc * delta[i]) : src[i];
    }
}

__global__ void ocast_moe_tap_ids_kernel(
    const void* __restrict__ ids_raw,
    int ids_dtype,
    int64_t n_elems,
    unsigned long long* __restrict__ layer_hist,
    int n_expert,
    const LiveCtrlBlock* __restrict__ ctrl) {
    if (!ctrl || ((ctrl->flags & kFlagHydraMoeTap) == 0u)) return;
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_elems) {
        int32_t eid = read_int_elem(ids_raw, ids_dtype, i);
        if (eid >= 0 && eid < n_expert && eid < kMaxMoeExperts) {
            atomicAdd(&layer_hist[eid], 1ULL);
        }
    }
}

struct DeviceRouterPack {
    uint32_t R;
    uint32_t R_dom;
    uint32_t L;
    uint32_t D;
    uint32_t router_layer;
    uint32_t d_proj;
    uint32_t d_hid;
    uint32_t ood_rank;
    uint32_t hc_streams;
    uint32_t stream_dim;
    float    mlp_scale;
    float    pack_min_score;
    float    pack_ood_max;
    const float* mu;
    const float* ood_inv_std;
    const float* ood_basis;
    const float* W_lin;
    const float* b_lin;
    const float* mlp_p;
    const float* mlp_w1;
    const float* mlp_b1;
    const float* mlp_w2;
    const float* mlp_b2;
    const float* exp_bank;
    const uint16_t* exp_bf16;
    const uint32_t* layer_nz;
};

__global__ void ocast_v21_gdp_track_kernel(
    int is_chunk_op,
    int64_t total_rows,
    const void* __restrict__ sid_ptr, int sid_dtype, int64_t n_sid, int64_t sid_stride,
    const void* __restrict__ cu_ptr,  int cu_dtype,  int64_t n_seqs,
    const void* __restrict__ acc_ptr, int acc_dtype, int64_t n_acc,
    const void* __restrict__ hi_ptr,  int hi_dtype,  int64_t n_hi,
    int32_t* __restrict__ seq_gen_tok,
    int32_t* __restrict__ seq_rep_head,
    int32_t* __restrict__ seq_rep_len,
    int32_t* __restrict__ seq_rep_streak,
    int32_t* __restrict__ seq_routed,
    SeqResolvedPolicy* __restrict__ seq_pol,
    const LiveCtrlBlock* __restrict__ ctrl,
    uint32_t* __restrict__ dev_req_tail,
    int32_t* __restrict__ row_gen_tok,
    int32_t* __restrict__ row_sid,
    int32_t* __restrict__ row_commit_flag,
    int32_t* __restrict__ row_route_flag,
    int32_t* __restrict__ row_sids,
    unsigned long long* __restrict__ counts,
    int do_count) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (do_count) atomicAdd(&counts[8], 1ULL);
    if (total_rows <= 0) return;

    if (ctrl && dev_req_tail && ctrl->req_queue_mode == 0u) {
        // Keep GPU tail synchronized in direct mode so switching back to req_queue never claims stale slots.
        *dev_req_tail = ctrl->req_queue_head;
    }

    int64_t ns = (cu_ptr && n_seqs > 0) ? n_seqs : 1;
    int64_t st = sid_stride > 0 ? sid_stride : 1;
    for (int64_t s = 0; s < ns; ++s) {
        int32_t r0 = static_cast<int32_t>(s);
        int32_t r1 = static_cast<int32_t>(s + 1);
        if (cu_ptr && n_seqs > 0) {
            r0 = read_int_elem(cu_ptr, cu_dtype, s);
            r1 = read_int_elem(cu_ptr, cu_dtype, s + 1);
        } else if (ns == 1) {
            r0 = 0;
            r1 = static_cast<int32_t>(total_rows);
        }
        if (r0 < 0) r0 = 0;
        if (r1 > static_cast<int32_t>(total_rows)) r1 = static_cast<int32_t>(total_rows);
        if (r1 <= r0) continue;

        int32_t q_len = r1 - r0;
        uint32_t sid = static_cast<uint32_t>(s) & kSeqMask;
        int64_t sid_off = s * st;
        int32_t slots[kMaxSidSlots];
        int n_slots = 0;
        for (int j = 0; j < kMaxSidSlots; ++j) slots[j] = -1;
        if (sid_ptr && sid_off < n_sid) {
            int32_t sv0 = read_int_elem(sid_ptr, sid_dtype, sid_off);
            if (sv0 >= 0) sid = static_cast<uint32_t>(sv0) & kSeqMask;
            for (int64_t j = 0; j < st && j < kMaxSidSlots && (sid_off + j) < n_sid; ++j) {
                int32_t sv = read_int_elem(sid_ptr, sid_dtype, sid_off + j);
                if (sv >= 0) {
                    int32_t sj = static_cast<int32_t>(static_cast<uint32_t>(sv) & kSeqMask);
                    bool dup = false;
                    for (int u = 0; u < n_slots; ++u) {
                        if (slots[u] == sj) { dup = true; break; }
                    }
                    if (!dup && n_slots < kMaxSidSlots) slots[n_slots++] = sj;
                }
            }
        }
        if (n_slots == 0) {
            slots[0] = static_cast<int32_t>(sid);
            n_slots = 1;
        }

        int32_t has_init = 1;
        if (hi_ptr && s < n_hi) has_init = read_int_elem(hi_ptr, hi_dtype, s);
        bool is_prefill = (is_chunk_op != 0) || (has_init == 0) || (q_len > 8);
        int32_t rlim = r1 < kMaxRowsBuf ? r1 : kMaxRowsBuf;

        if (is_prefill) {
            // Claim a per-request pinned System-1 policy on the first prefill chunk (both fresh has_init==0
            // AND prefix-cache-hit prefills where bit 30 is clear, without double-claiming chunk 2!).
            const bool is_new_prefill = (has_init == 0) || ((seq_pol[sid].pin_flags & 0x40000000u) == 0u);
            bool claimed_pin = false;
            SeqResolvedPolicy pinned_rp{};
            if (is_new_prefill && ctrl && dev_req_tail && ctrl->req_queue_mode != 0u) {
                uint32_t head = ctrl->req_queue_head;
                uint32_t tail = *dev_req_tail;
                if (head > tail) {
                    if (head - tail > 4u) {
                        tail = head - 1u;
                    }
                    const RequestPolicySlot& sl = ctrl->req_queue[tail % kReqQueueCap];
                    copy_route_to_seq(sl.policy, pinned_rp);
                    pinned_rp.pin_flags = 0x80000000u | 0x40000000u | (sl.flags_override & 0x1FFFFFFFu);
                    *dev_req_tail = tail + 1u;
                    claimed_pin = true;
                    if (do_count) atomicAdd(&counts[29], 1ULL);
                }
            }
            for (int u = 0; u < n_slots; ++u) {
                uint32_t sj = static_cast<uint32_t>(slots[u]);
                seq_gen_tok[sj] = 0;
                seq_rep_head[sj] = 0;
                seq_rep_len[sj] = 0;
                seq_rep_streak[sj] = 0;
                seq_routed[sj] = 0;
                if (claimed_pin) {
                    seq_pol[sj] = pinned_rp;
                } else if (is_new_prefill) {
                    for (int k = 0; k < kMaxBanks; ++k) seq_pol[sj].bank_alpha[k] = 0.0f;
                    seq_pol[sj].pin_flags = 0x40000000u;
                }
            }
            for (int32_t r = r0; r < rlim; ++r) {
                row_gen_tok[r] = 0;
                row_sid[r] = static_cast<int32_t>(sid);
                row_commit_flag[r] = 0;
                row_route_flag[r] = 0;
            }
        } else {
            int32_t src_routed_sid = -1;
            for (int u = 0; u < n_slots; ++u) {
                uint32_t sj = static_cast<uint32_t>(slots[u]);
                if (seq_routed[sj] != 0) {
                    src_routed_sid = static_cast<int32_t>(sj);
                    break;
                }
            }
            bool need_route = (src_routed_sid < 0);
            if (!need_route) {
                for (int u = 0; u < n_slots; ++u) {
                    uint32_t sj = static_cast<uint32_t>(slots[u]);
                    if (static_cast<int32_t>(sj) != src_routed_sid) {
                        seq_routed[sj] = 1;
                        seq_pol[sj] = seq_pol[static_cast<uint32_t>(src_routed_sid)];
                    }
                }
            } else {
                bool claimed_late = false;
                SeqResolvedPolicy late_rp{};
                if (((seq_pol[sid].pin_flags & 0x80000000u) == 0u) && ctrl && dev_req_tail && ctrl->req_queue_mode != 0u) {
                    uint32_t head = ctrl->req_queue_head;
                    uint32_t tail = *dev_req_tail;
                    if (head > tail) {
                        if (head - tail > 4u) tail = head - 1u;
                        const RequestPolicySlot& sl = ctrl->req_queue[tail % kReqQueueCap];
                        copy_route_to_seq(sl.policy, late_rp);
                        late_rp.pin_flags = 0x80000000u | (sl.flags_override & 0x1FFFFFFFu);
                        *dev_req_tail = tail + 1u;
                        claimed_late = true;
                        if (do_count) atomicAdd(&counts[29], 1ULL);
                    }
                }
                for (int u = 0; u < n_slots; ++u) {
                    uint32_t sj = static_cast<uint32_t>(slots[u]);
                    seq_routed[sj] = 1;
                    if (claimed_late) {
                        seq_pol[sj] = late_rp;
                    } else {
                        seq_pol[sj].pin_flags &= ~0x40000000u;
                    }
                }
            }

            int32_t acc = 0;
            if (acc_ptr && s < n_acc) acc = read_int_elem(acc_ptr, acc_dtype, s);
            int32_t adv = (acc > 0 && acc <= 16) ? acc : 1;
            int32_t prev_base = seq_gen_tok[sid];
            int32_t base = prev_base + adv;
            for (int u = 0; u < n_slots; ++u) {
                seq_gen_tok[static_cast<uint32_t>(slots[u])] = base;
            }
            int32_t commit_n = adv < q_len ? adv : q_len;
            bool allow_mid_decode = (!need_route) && ctrl &&
                (ctrl->router_mode == kRouterContinuous) &&
                ((ctrl->flags & kFlagDynamicDecode) != 0u) &&
                (ctrl->decode_stride > 0u) &&
                (ctrl->alpha_head_enabled != 0u || ctrl->meta_head_enabled != 0u);
            int32_t d_stride = allow_mid_decode ? static_cast<int32_t>(ctrl->decode_stride) : 0;
            bool mid_fired = false;
            for (int32_t r = r0; r < rlim; ++r) {
                int32_t off = r - r0;
                int32_t g = base + off;
                row_gen_tok[r] = g;
                row_sid[r] = static_cast<int32_t>(sid);
                row_commit_flag[r] = (off < commit_n) ? 1 : 0;
                if (need_route && r == r0) {
                    row_route_flag[r] = 1;
                    for (int j = 0; j < kMaxSidSlots; ++j) {
                        row_sids[static_cast<size_t>(r) * kMaxSidSlots + j] = (j < n_slots) ? slots[j] : -1;
                    }
                } else if (allow_mid_decode && !mid_fired && off < commit_n && d_stride > 0 &&
                           g > 1 && ((g / d_stride) > (prev_base / d_stride))) {
                    // Race-free Mid-Decode trigger: at most ONE committed row per sequence per step!
                    row_route_flag[r] = 2;
                    mid_fired = true;
                    for (int j = 0; j < kMaxSidSlots; ++j) {
                        row_sids[static_cast<size_t>(r) * kMaxSidSlots + j] = (j < n_slots) ? slots[j] : -1;
                    }
                } else {
                    row_route_flag[r] = 0;
                }
                if (do_count) atomicMax(&counts[4], static_cast<unsigned long long>(g));
            }
        }
    }
}

// Stage 1 at Router Layer: runs ONLY on exact first decode token `[THINK]`!
// Resolves per-sequence policy from LiveCtrlBlock (Manual / Per-Route PolicyTable[6] /
// Stage-B Continuous 64->8 AlphaHead) and logs 64-D `[THINK]` projection into PromptLogEntry ring.
__global__ __launch_bounds__(kThreads)
void ocast_v21_route_prompt_kernel(
    const uint16_t* __restrict__ s,
    int64_t row_stride,
    const int32_t* __restrict__ row_gen_tok,
    const int32_t* __restrict__ row_sid,
    int32_t* __restrict__ row_route_flag,
    const int32_t* __restrict__ row_sids,
    DeviceRouterPack p,
    const LiveCtrlBlock* __restrict__ ctrl,
    SeqResolvedPolicy* __restrict__ seq_pol,
    unsigned long long* __restrict__ counts,
    PromptLogEntry* __restrict__ prompt_ring,
    uint32_t* __restrict__ prompt_ring_head,
    int do_count) {
    const int64_t row = blockIdx.x;
    if (row >= kMaxRowsBuf) return;
    if (row_route_flag[row] != 1 || row_gen_tok[row] <= 0) return;

    const int tid = threadIdx.x;
    const uint16_t* rptr = s + row * row_stride;
    const uint32_t D = p.D;
    const uint32_t Rd = p.R_dom;
    const uint32_t dp = p.d_proj;
    const uint32_t dh = p.d_hid;

    __shared__ float smem[kThreads];
    __shared__ float p_last[kProjDim];
    __shared__ float u_hid[128];
    __shared__ float scores[16];
    __shared__ float ood_proj2;
    __shared__ float z_inv_nrm;
    __shared__ float zw_inv_nrm;

    if (tid < kProjDim) p_last[tid] = 0.0f;
    float acc_z = 0.0f, acc_zw = 0.0f;
    for (uint32_t c = tid; c < D; c += kThreads) {
        float d = bf16_to_f32_d(rptr[c]) - p.mu[c];
        acc_z += d * d;
        float dw = d * p.ood_inv_std[c];
        acc_zw += dw * dw;
    }
    float sum_z = block_sum_f32(acc_z, smem);
    float sum_zw = block_sum_f32(acc_zw, smem);
    if (tid == 0) {
        z_inv_nrm = (sum_z > 1e-24f) ? rsqrtf(sum_z) : 0.0f;
        zw_inv_nrm = (sum_zw > 1e-24f) ? rsqrtf(sum_zw) : 0.0f;
        ood_proj2 = 0.0f;
    }
    __syncthreads();

    if (p.ood_rank > 0) {
        float proj_sq_acc = 0.0f;
        for (uint32_t k = 0; k < p.ood_rank; ++k) {
            const float* ob = p.ood_basis + static_cast<size_t>(k) * D;
            float dot = 0.0f;
            for (uint32_t c = tid; c < D; c += kThreads) {
                float zw = (bf16_to_f32_d(rptr[c]) - p.mu[c]) * p.ood_inv_std[c] * zw_inv_nrm;
                dot += zw * ob[c];
            }
            float sdot = block_sum_f32(dot, smem);
            if (tid == 0) proj_sq_acc += sdot * sdot;
        }
        if (tid == 0) ood_proj2 = proj_sq_acc;
        __syncthreads();
    }

    for (uint32_t k = 0; k < Rd; ++k) {
        const float* wk = p.W_lin + static_cast<size_t>(k) * D;
        float dot = 0.0f;
        for (uint32_t c = tid; c < D; c += kThreads) {
            float z = (bf16_to_f32_d(rptr[c]) - p.mu[c]) * z_inv_nrm;
            dot += z * wk[c];
        }
        float sdot = block_sum_f32(dot, smem);
        if (tid == 0) scores[k] = sdot + p.b_lin[k];
    }

    for (uint32_t j = 0; j < dp && j < kProjDim; ++j) {
        const float* pj = p.mlp_p + static_cast<size_t>(j) * D;
        float dot = 0.0f;
        for (uint32_t c = tid; c < D; c += kThreads) {
            float z = (bf16_to_f32_d(rptr[c]) - p.mu[c]) * z_inv_nrm;
            dot += z * pj[c];
        }
        float sdot = block_sum_f32(dot, smem);
        if (tid == 0) p_last[j] = sdot;
    }
    __syncthreads();

    if (tid < dh && dh <= 128) {
        const float* w1 = p.mlp_w1 + static_cast<size_t>(tid) * (2 * dp);
        float acc = p.mlp_b1[tid];
        for (uint32_t j = 0; j < dp && j < kProjDim; ++j) acc += p_last[j] * (w1[j] + w1[dp + j]);
        float sig = 1.0f / (1.0f + expf(-fmaxf(-40.0f, fminf(40.0f, acc))));
        u_hid[tid] = acc * sig;
    }
    __syncthreads();

    float l22_ref_cos = 0.0f;
    if (((ctrl->flags & kFlagConditionalAbl) != 0u) && p.R > 3u) {
        l22_ref_cos = compute_l22_refusal_cos(rptr, p.exp_bank, p.R, p.L, D, p.router_layer, smem);
        if (tid == 0 && do_count && l22_ref_cos > 0.0f) {
            atomicMax(&counts[15], static_cast<unsigned long long>(l22_ref_cos * 10000.0f));
        }
    }

    if (tid == 0) {
        row_route_flag[row] = 0;
        for (uint32_t k = 0; k < Rd; ++k) {
            const float* w2 = p.mlp_w2 + static_cast<size_t>(k) * dh;
            float acc = p.mlp_b2[k];
            for (uint32_t h = 0; h < dh; ++h) acc += u_hid[h] * w2[h];
            scores[k] += p.mlp_scale * acc;
        }

        const float min_sc = (ctrl->min_active_score > -900.0f) ? ctrl->min_active_score : p.pack_min_score;
        const float ood_max = (ctrl->ood_mult > 0.0f) ? (p.pack_ood_max * ctrl->ood_mult) : 0.0f;
        float ood_d = sqrtf(fmaxf(0.0f, 1.0f - ood_proj2));
        bool is_ood = (ood_max > 0.0f && ood_d > ood_max);

        int b1 = 0, b2 = -1;
        float s1 = (Rd > 0) ? scores[0] : -1e30f;
        float s2 = -1e30f;
        for (uint32_t k = 1; k < Rd; ++k) {
            if (scores[k] > s1) {
                s2 = s1; b2 = b1;
                s1 = scores[k]; b1 = static_cast<int>(k);
            } else if (scores[k] > s2) {
                s2 = scores[k]; b2 = static_cast<int>(k);
            }
        }

        if (do_count) {
            atomicAdd(&counts[16], 1ULL);
            unsigned long long odm = static_cast<unsigned long long>(fmaxf(0.0f, ood_d * 1000.0f));
            atomicAdd(&counts[23], odm);
            atomicMax(&counts[24], odm);
        }

        float w_dom[kMaxDomRoutes] = {0.0f, 0.0f, 0.0f, 0.0f};
        int chosen_top = -1;
        int chosen_sec = -1;

        if (Rd == 0 || is_ood || s1 < min_sc) {
            if (do_count) {
                atomicAdd(&counts[17], 1ULL);
                if (is_ood) atomicAdd(&counts[22], 1ULL);
            }
        } else {
            float w2v = 0.0f;
            if (ctrl->soft_topk >= 2 && b2 >= 0 && s2 >= min_sc && ctrl->soft_temp > 1e-6f) {
                float ds = fmaxf(-60.0f, fminf(60.0f, (s1 - s2) / ctrl->soft_temp));
                float p2 = 1.0f / (1.0f + expf(ds));
                if (p2 >= ctrl->soft_min_prob && p2 <= 0.5f) w2v = p2;
            }
            if (b1 >= 0 && b1 < kMaxDomRoutes) {
                w_dom[b1] = 1.0f - w2v;
                chosen_top = b1;
            }
            if (w2v > 0.0f && b2 >= 0 && b2 < kMaxDomRoutes) {
                w_dom[b2] = w2v;
                chosen_sec = b2;
                if (do_count) atomicAdd(&counts[25], 1ULL);
            }
            if (do_count && chosen_top >= 0) {
                atomicAdd(&counts[18 + chosen_top], 1ULL);
            }
        }

        // Resolve SeqResolvedPolicy: honor per-sequence System-1 pinned policy FIRST (100% batch-isolated!)
        uint32_t primary_sid = static_cast<uint32_t>(row_sid[row]) & kSeqMask;
        SeqResolvedPolicy existing_rp = seq_pol[primary_sid];
        bool is_sys1_pinned = ((existing_rp.pin_flags & 0x80000000u) != 0u);

        SeqResolvedPolicy rp{};
        if (is_sys1_pinned) {
            rp = existing_rp;
            if ((rp.pin_flags & kReqFlagMaster) == 0u) {
                for (int k = 0; k < kMaxBanks; ++k) rp.bank_alpha[k] = 0.0f;
                rp.band_w[0] = rp.band_w[1] = rp.band_w[2] = 0.0f;
                rp.gen_start = 10000000;
                rp.gen_full = 10000001;
                rp.rep_streak_thr = 999999;
            } else if ((rp.pin_flags & kReqFlagAlphaHead) != 0u && !is_ood) {
                if (apply_dynamic_heads_to_seq(rp, ctrl, p_last, p.R, /*is_mid_decode=*/false, 1, l22_ref_cos)) {
                    if (do_count) atomicAdd(&counts[28], 1ULL);
                }
            }
        } else if ((ctrl->flags & kFlagMasterEnable) == 0u) {
            for (int k = 0; k < kMaxBanks; ++k) rp.bank_alpha[k] = 0.0f;
            rp.band_w[0] = rp.band_w[1] = rp.band_w[2] = 0.0f;
            rp.gen_start = 10000000;
            rp.gen_full = 10000001;
            rp.rep_streak_thr = 999999;
            snapshot_seq_bases(rp);
        } else if (ctrl->router_mode == kRouterManual) {
            copy_route_to_seq(ctrl->policies[kRouteManual], rp);
        } else {
            // PER_ROUTE_POLICY or CONTINUOUS_ALPHA_HEAD (+ Protocol v4 MetaHead):
            if (chosen_top < 0) {
                copy_route_to_seq(ctrl->policies[kRouteBypass], rp);
            } else if (chosen_sec < 0) {
                copy_route_to_seq(ctrl->policies[chosen_top], rp);
            } else {
                const RoutePolicy& p1 = ctrl->policies[chosen_top];
                const RoutePolicy& p2 = ctrl->policies[chosen_sec];
                float w1 = w_dom[chosen_top];
                float w2 = w_dom[chosen_sec];
                for (int k = 0; k < kMaxBanks; ++k) {
                    rp.bank_alpha[k] = w1 * p1.bank_alpha[k] + w2 * p2.bank_alpha[k];
                }
                rp.ablation_mask = p1.ablation_mask;
                for (int b = 0; b < 3; ++b) rp.band_w[b] = w1 * p1.band_w[b] + w2 * p2.band_w[b];
                rp.cap_decay_start = static_cast<int32_t>(w1 * p1.cap_decay_start + w2 * p2.cap_decay_start);
                rp.cap_decay_end   = static_cast<int32_t>(w1 * p1.cap_decay_end + w2 * p2.cap_decay_end);
                rp.gen_start       = static_cast<int32_t>(w1 * p1.gen_start + w2 * p2.gen_start);
                rp.gen_full        = static_cast<int32_t>(w1 * p1.gen_full + w2 * p2.gen_full);
                rp.floor_w         = w1 * p1.floor_w + w2 * p2.floor_w;
                rp.rep_cos_thr     = w1 * p1.rep_cos_thr + w2 * p2.rep_cos_thr;
                rp.rep_streak_thr  = static_cast<int32_t>(w1 * p1.rep_streak_thr + w2 * p2.rep_streak_thr);
                snapshot_seq_bases(rp);
            }

            // Stage-B Protocol v4 Continuous Controller (32-bank AlphaHead + 8-output MetaHead), guarded by OOD!
            if (ctrl->router_mode == kRouterContinuous && !is_ood) {
                if (apply_dynamic_heads_to_seq(rp, ctrl, p_last, p.R, /*is_mid_decode=*/false, 1, l22_ref_cos)) {
                    if (do_count) atomicAdd(&counts[28], 1ULL);
                }
            }
        }
        rp.pin_flags |= (existing_rp.pin_flags & kPinFlagRefLatched);
        if (((ctrl->flags & kFlagConditionalAbl) != 0u) && l22_ref_cos > fmaxf(0.0f, fminf(0.85f, ctrl->refusal_abl_thr))) {
            rp.pin_flags |= kPinFlagRefLatched;
        }
        // Snapshot initial `[THINK]` projection `p0_proj` into SeqResolvedPolicy for H1 mid-decode OOD drift check!
        for (int j = 0; j < kProjDim; ++j) rp.p0_proj[j] = p_last[j];
        rp.p0_valid = 1u;

        // Write resolved policy to all speculative slots of this sequence
        bool wrote_any = false;
        for (int j = 0; j < kMaxSidSlots; ++j) {
            int32_t sj = row_sids[static_cast<size_t>(row) * kMaxSidSlots + j];
            if (sj >= 0 && sj < static_cast<int32_t>(kSeqTableSz)) {
                seq_pol[sj] = rp;
                wrote_any = true;
            }
        }
        if (!wrote_any) {
            uint32_t sid = static_cast<uint32_t>(row_sid[row]) & kSeqMask;
            seq_pol[sid] = rp;
        }

        // Log prompt `[THINK]` 64-D projection + scores into host-mapped PromptLogEntry ring
        if (do_count && prompt_ring && prompt_ring_head && (ctrl->flags & kFlagLogThinkProj)) {
            uint32_t seq_n = atomicAdd(prompt_ring_head, 1u) + 1u;
            uint32_t slot = (seq_n - 1u) % kPromptRingCap;
            PromptLogEntry& ent = prompt_ring[slot];
            ent.seq_id = static_cast<uint64_t>(seq_n);
            ent.top_route = chosen_top;
            ent.second_route = chosen_sec;
            ent.ood_dist = ood_d;
            for (int k = 0; k < 4; ++k) {
                ent.route_scores[k] = (k < static_cast<int>(Rd)) ? scores[k] : 0.0f;
                ent.route_weights[k] = w_dom[k];
            }
            for (int k = 0; k < kMaxBanks; ++k) ent.applied_alphas[k] = rp.bank_alpha[k];
            for (int j = 0; j < kProjDim; ++j) ent.p_last[j] = p_last[j];
        }
    }
}

// Stage 2 at Router Layer:
//   - Optional Protocol v4 Mid-Decode EMA Dynamic Switching (`row_route_flag[row] == 2`)
//   - Computes per-row bank weights from SeqResolvedPolicy + CountSketch + Late Brake
__global__ __launch_bounds__(kThreads)
void ocast_v21_l22_weights_and_sketch_kernel(
    const uint16_t* __restrict__ s,
    int64_t row_stride,
    const int32_t* __restrict__ row_gen_tok,
    const int32_t* __restrict__ row_sid,
    int32_t* __restrict__ row_route_flag,
    const int32_t* __restrict__ row_sids,
    SeqResolvedPolicy* __restrict__ seq_pol,
    const LiveCtrlBlock* __restrict__ ctrl,
    DeviceRouterPack p,
    float* __restrict__ row_sketch,
    float* __restrict__ out_w,
    unsigned long long* __restrict__ counts,
    int do_count) {
    const int64_t row = blockIdx.x;
    if (row >= kMaxRowsBuf) return;
    const int tid = threadIdx.x;
    const uint32_t R = p.R;
    float* wp = out_w + static_cast<size_t>(row) * R;
    if (tid < static_cast<int>(R)) wp[tid] = 0.0f;

    int32_t gen = row_gen_tok[row];
    if (gen <= 0) return;

    const uint32_t sid = static_cast<uint32_t>(row_sid[row]) & kSeqMask;
    const uint32_t pf0 = seq_pol[sid].pin_flags;
    const bool seq_enabled = (pf0 & 0x80000000u)
        ? ((pf0 & kReqFlagMaster) != 0u)
        : ((ctrl->flags & kFlagMasterEnable) != 0u);
    if (!seq_enabled) return;

    const uint16_t* rptr = s + row * row_stride;
    const uint32_t D = p.D;
    __shared__ float sk[kSketchDim];
    __shared__ float smem[kThreads];
    __shared__ float p_dec[kProjDim];
    __shared__ float z_inv_nrm;

    // Protocol v4 Mid-Decode Dynamic Switching: re-project L22 hidden state `h_t -> p_dec[64]`
    // H1 uses decode mean `mu_dec` (`p.W_lin + 5*D`) + OOD drift damping vs `p0_proj`.
    if (row_route_flag && row_route_flag[row] == 2) {
        const uint32_t dp_m = p.d_proj;
        const float* mu_proj = (((ctrl->flags & kFlagHydraMudecOod) != 0u) && p.R >= 6)
            ? (p.W_lin + static_cast<size_t>(5) * D)
            : p.mu;
        if (tid < kProjDim) p_dec[tid] = 0.0f;
        float acc_m = 0.0f;
        for (uint32_t c = tid; c < D; c += kThreads) {
            float d = bf16_to_f32_d(rptr[c]) - mu_proj[c];
            acc_m += d * d;
        }
        float sum_m = block_sum_f32(acc_m, smem);
        if (tid == 0) z_inv_nrm = (sum_m > 1e-24f) ? rsqrtf(sum_m) : 0.0f;
        __syncthreads();

        for (uint32_t j = 0; j < dp_m && j < kProjDim; ++j) {
            const float* pj = p.mlp_p + static_cast<size_t>(j) * D;
            float dot = 0.0f;
            for (uint32_t c = tid; c < D; c += kThreads) {
                float z = (bf16_to_f32_d(rptr[c]) - mu_proj[c]) * z_inv_nrm;
                dot += z * pj[c];
            }
            float sdot = fast_block_sum_t0(dot, smem);
            if (tid == 0) p_dec[j] = sdot;
        }
        __syncthreads();

        float mid_ref_cos = 0.0f;
        if (((ctrl->flags & kFlagConditionalAbl) != 0u) && p.R > 3u) {
            mid_ref_cos = compute_l22_refusal_cos(rptr, p.exp_bank, p.R, p.L, D, p.router_layer, smem);
            if (tid == 0 && do_count && counts && mid_ref_cos > 0.0f) {
                atomicMax(&counts[15], static_cast<unsigned long long>(mid_ref_cos * 10000.0f));
            }
        }

        if (tid == 0) {
            row_route_flag[row] = 0;
            SeqResolvedPolicy rp_upd = seq_pol[sid];
            bool pin_exact = ((rp_upd.pin_flags & 0x80000000u) != 0u) && ((rp_upd.pin_flags & kReqFlagPinExact) != 0u);
            if (!pin_exact) {
                if (apply_dynamic_heads_to_seq(rp_upd, ctrl, p_dec, R, /*is_mid_decode=*/true, gen, mid_ref_cos)) {
                    bool wrote_any = false;
                    if (row_sids) {
                        for (int j = 0; j < kMaxSidSlots; ++j) {
                            int32_t sj = row_sids[static_cast<size_t>(row) * kMaxSidSlots + j];
                            if (sj >= 0 && sj < static_cast<int32_t>(kSeqTableSz)) {
                                seq_pol[sj] = rp_upd;
                                wrote_any = true;
                            }
                        }
                    }
                    if (!wrote_any) seq_pol[sid] = rp_upd;
                    if (do_count && counts) atomicAdd(&counts[31], 1ULL);
                }
            }
        }
        __syncthreads();
    }

    const SeqResolvedPolicy& rp = seq_pol[sid];

    // Capability / custom banks (0..R_dom-1, and any extra banks >= 6)
    if (tid < static_cast<int>(R) && tid != 4 && tid != 5) {
        float a = rp.bank_alpha[tid];
        if (fabsf(a) > 1e-7f) {
            float fade = 1.0f;
            if (rp.cap_decay_end > rp.cap_decay_start) {
                if (gen >= rp.cap_decay_end) fade = 0.0f;
                else if (gen > rp.cap_decay_start) {
                    fade = static_cast<float>(rp.cap_decay_end - gen) /
                           static_cast<float>(rp.cap_decay_end - rp.cap_decay_start);
                }
            }
            wp[tid] = a * fade;
        }
    }

    if (tid < kSketchDim) sk[tid] = 0.0f;
    __syncthreads();

    const float* mu_dec = (p.R >= 6) ? (p.W_lin + static_cast<size_t>(5) * D) : p.mu;
    float acc_z = 0.0f;
    for (uint32_t c = tid; c < D; c += kThreads) {
        float d = bf16_to_f32_d(rptr[c]) - mu_dec[c];
        acc_z += d * d;
        uint32_t h = c * 2654435761u;
        uint32_t b = (h >> 26) & 63u;
        float sgn = ((h >> 25) & 1u) ? 1.0f : -1.0f;
        atomicAdd(&sk[b], sgn * d);
    }
    float sum_z = block_sum_f32(acc_z, smem);
    if (tid == 0) z_inv_nrm = (sum_z > 1e-24f) ? rsqrtf(sum_z) : 0.0f;
    __syncthreads();

    float sk_sq = (tid < kSketchDim) ? (sk[tid] * sk[tid]) : 0.0f;
    float sum_sk = block_sum_f32(sk_sq, smem);
    if (tid < kSketchDim) {
        float inv_sk = (sum_sk > 1e-24f) ? rsqrtf(sum_sk) : 0.0f;
        row_sketch[static_cast<size_t>(row) * kSketchDim + tid] = sk[tid] * inv_sk;
    }

    // Late-Think Cutoff Brake on bank 4
    float b_alpha = rp.bank_alpha[4];
    if (p.R >= 5 && gen >= rp.gen_start && fabsf(b_alpha) > 1e-7f) {
        const float* w4p = p.W_lin + static_cast<size_t>(4) * D;
        float dot = 0.0f;
        for (uint32_t c = tid; c < D; c += kThreads) {
            float z = (bf16_to_f32_d(rptr[c]) - mu_dec[c]) * z_inv_nrm;
            dot += z * w4p[c];
        }
        float sdot = block_sum_f32(dot, smem);
        if (tid == 0) {
            float s4 = sdot + p.b_lin[4];
            float denom = static_cast<float>(rp.gen_full > rp.gen_start ? (rp.gen_full - rp.gen_start) : 1);
            float ramp = fminf(1.0f, static_cast<float>(gen - rp.gen_start) / denom);
            float sig = 1.0f / (1.0f + expf(-fmaxf(-20.0f, fminf(20.0f, s4))));
            wp[4] = ramp * (rp.floor_w + (1.0f - rp.floor_w) * sig) * b_alpha;
        }
    }
}

// Stage 3 at Router Layer: race-free periodicity repetition-escape detector
// + Hydra H2 Chunk-Mean CountSketch Ring (32-tok chunks -> 512 tok span) + StALT Velocity + Leaky-PI Brake!
__global__ void ocast_v21_rep_detect_kernel(
    int64_t rows,
    const int32_t* __restrict__ row_gen_tok,
    const int32_t* __restrict__ row_sid,
    const int32_t* __restrict__ row_commit_flag,
    const float* __restrict__ row_sketch,
    float* __restrict__ seq_ring,
    int32_t* __restrict__ seq_rep_head,
    int32_t* __restrict__ seq_rep_len,
    int32_t* __restrict__ seq_rep_streak,
    SeqResolvedPolicy* __restrict__ seq_pol,
    const LiveCtrlBlock* __restrict__ ctrl,
    DeviceRouterPack p,
    float* __restrict__ out_w,
    unsigned long long* __restrict__ counts,
    int do_count) {
    if (blockIdx.x != 0) return;
    const int tid = threadIdx.x; // 0..63
    __shared__ float s_dot[kSketchDim];
    __shared__ float s_chunk[kSketchDim];

    const bool enabled = ((ctrl->flags & kFlagMasterEnable) != 0u);
    const bool use_h2 = ((ctrl->flags & kFlagHydraChunkPi) != 0u);
    int64_t rlim = rows < kMaxRowsBuf ? rows : kMaxRowsBuf;
    for (int64_t r = 0; r < rlim; ++r) {
        int32_t gen = row_gen_tok[r];
        if (gen <= 0) continue;

        uint32_t sid = static_cast<uint32_t>(row_sid[r]) & kSeqMask;
        SeqResolvedPolicy& rp = seq_pol[sid];
        const bool seq_en = (rp.pin_flags & 0x80000000u) ? ((rp.pin_flags & kReqFlagMaster) != 0u) : enabled;
        if (!seq_en) {
            if (do_count && tid == 0) {
                atomicAdd(&counts[9], 1ULL);
                atomicAdd(&counts[0], 1ULL);
            }
            __syncthreads();
            continue;
        }
        int32_t rlen = seq_rep_len[sid];
        int32_t rhead = seq_rep_head[sid];
        int32_t streak = seq_rep_streak[sid];
        const float cur_v = row_sketch[static_cast<size_t>(r) * kSketchDim + tid];
        float* ring_base = seq_ring + static_cast<size_t>(sid) * kRingDepth * kSketchDim;

        float best_cos = -1.0f;
        for (int k = 0; k < rlen; ++k) {
            float prod = cur_v * ring_base[static_cast<size_t>(k) * kSketchDim + tid];
            s_dot[tid] = prod;
            __syncthreads();
            for (int s = kSketchDim >> 1; s > 0; s >>= 1) {
                if (tid < s) s_dot[tid] += s_dot[tid + s];
                __syncthreads();
            }
            if (s_dot[0] > best_cos) best_cos = s_dot[0];
        }

        int32_t commit = row_commit_flag[r];
        int32_t eff_streak = streak;
        if (commit) {
            if (rlen >= 2) {
                if (best_cos >= rp.rep_cos_thr) eff_streak = streak + 1;
                else {
                    eff_streak = streak - 2;
                    if (eff_streak < 0) eff_streak = 0;
                }
            }
            ring_base[static_cast<size_t>(rhead) * kSketchDim + tid] = cur_v;
            if (tid == 0) {
                seq_rep_head[sid] = (rhead + 1) & (kRingDepth - 1);
                if (rlen < kRingDepth) seq_rep_len[sid] = rlen + 1;
                seq_rep_streak[sid] = eff_streak;
                if (do_count && rlen >= 2) {
                    unsigned long long cm = static_cast<unsigned long long>(fmaxf(0.0f, best_cos * 1000.0f));
                    atomicMax(&counts[6], cm);
                    atomicMax(&counts[5], static_cast<unsigned long long>(eff_streak));
                    int bi = (best_cos < 0.70f) ? 10 : ((best_cos < 0.80f) ? 11 : ((best_cos < 0.88f) ? 12 : ((best_cos < 0.94f) ? 13 : 14)));
                    atomicAdd(&counts[bi], 1ULL);
                    if (eff_streak == rp.rep_streak_thr && streak < rp.rep_streak_thr) {
                        atomicAdd(&counts[7], 1ULL);
                    }
                }
            }

            // Hydra H2: 32-token Chunk-Mean CountSketch Ring (512 tok span) + StALT Velocity + Leaky-PI Brake!
            if (use_h2) {
                rp.chunk_acc[tid] += cur_v;
                __syncthreads();
                int32_t c_cnt = rp.chunk_tok_cnt + 1;
                if (c_cnt >= 32) {
                    float cv = rp.chunk_acc[tid];
                    s_dot[tid] = cv * cv;
                    __syncthreads();
                    for (int s = kSketchDim >> 1; s > 0; s >>= 1) {
                        if (tid < s) s_dot[tid] += s_dot[tid + s];
                        __syncthreads();
                    }
                    float inv_c = (s_dot[0] > 1e-18f) ? rsqrtf(s_dot[0]) : 0.0f;
                    float sc = cv * inv_c;
                    s_chunk[tid] = sc;
                    rp.chunk_acc[tid] = 0.0f;
                    __syncthreads();

                    int32_t clen = rp.chunk_len;
                    int32_t chead = rp.chunk_head;
                    int32_t prev_slot = (chead + kRingDepth - 1) & (kRingDepth - 1);
                    float max_recur = -1.0f;
                    float adj_cos = 0.0f;
                    for (int k = 0; k < clen; ++k) {
                        s_dot[tid] = sc * rp.chunk_ring[k][tid];
                        __syncthreads();
                        for (int s = kSketchDim >> 1; s > 0; s >>= 1) {
                            if (tid < s) s_dot[tid] += s_dot[tid + s];
                            __syncthreads();
                        }
                        float c_val = s_dot[0];
                        if (k == prev_slot) {
                            adj_cos = c_val;
                        } else if (c_val > max_recur) {
                            max_recur = c_val;
                        }
                    }
                    rp.chunk_ring[chead][tid] = sc;
                    __syncthreads();
                    if (tid == 0) {
                        rp.chunk_tok_cnt = 0;
                        rp.chunk_head = (chead + 1) & (kRingDepth - 1);
                        if (clen < kRingDepth) rp.chunk_len = clen + 1;
                        rp.chunk_total += 1;
                        if (clen >= 2) {
                            float vel = fmaxf(0.0f, 1.0f - adj_cos);
                            rp.pi_vel_ema = 0.70f * rp.pi_vel_ema + 0.30f * vel;
                            rp.pi_last_recur = max_recur;
                            if (rp.chunk_total >= 4) {
                                float tau_r = (ctrl->pi_recur_thr > 0.1f) ? ctrl->pi_recur_thr : 0.86f;
                                float tau_v = (ctrl->pi_vel_thr > 0.005f) ? ctrl->pi_vel_thr : 0.14f;
                                float err = fmaxf(0.0f, max_recur - tau_r) + 0.5f * fmaxf(0.0f, tau_v - rp.pi_vel_ema);
                                rp.pi_integral = fminf(3.0f, fmaxf(0.0f, 0.85f * rp.pi_integral + err));
                                if (rp.pi_integral > 0.10f) {
                                    float kp = (ctrl->pi_kp > 0.0f) ? ctrl->pi_kp : 0.025f;
                                    float ki = (ctrl->pi_ki > 0.0f) ? ctrl->pi_ki : 0.018f;
                                    rp.pi_brake_add = fminf(0.055f, kp * err + ki * rp.pi_integral);
                                    rp.pi_pivot_add = (max_recur >= 0.92f && rp.pi_integral >= 0.85f) ? 0.095f : 0.0f;
                                    if (do_count) atomicAdd(&counts[30], 1ULL);
                                } else {
                                    rp.pi_brake_add = 0.0f;
                                    rp.pi_pivot_add = 0.0f;
                                }
                            }
                        }
                    }
                } else if (tid == 0) {
                    rp.chunk_tok_cnt = c_cnt;
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            float* wp = out_w + static_cast<size_t>(r) * p.R;
            float w_rep = 0.0f;
            float r_alpha = rp.bank_alpha[5];
            bool seq_en = (rp.pin_flags & 0x80000000u) ? ((rp.pin_flags & kReqFlagMaster) != 0u) : enabled;
            if (seq_en && use_h2 && p.R >= 5 && rp.pi_brake_add > 1e-6f) {
                wp[4] = fmaxf(wp[4], rp.pi_brake_add);
            }
            if (seq_en && p.R >= 6) {
                if (eff_streak >= rp.rep_streak_thr && fabsf(r_alpha) > 1e-7f) {
                    float esc = fminf(1.5f, 0.6f + 0.05f * static_cast<float>(eff_streak - rp.rep_streak_thr));
                    w_rep = esc * r_alpha;
                    wp[5] = w_rep;
                    for (uint32_t k = 0; k < p.R_dom; ++k) wp[k] = 0.0f;
                } else if (use_h2 && rp.pi_pivot_add > 1e-6f) {
                    w_rep = rp.pi_pivot_add;
                    wp[5] = fmaxf(wp[5], w_rep);
                }
            }
            if (do_count) {
                atomicAdd(&counts[9], 1ULL);
                float w_cap = 0.0f;
                for (uint32_t k = 0; k < p.R; ++k) {
                    if (k != 4 && k != 5) w_cap += fabsf(wp[k]);
                }
                float w_brk = (p.R >= 5) ? fabsf(wp[4]) : 0.0f;
                if (fabsf(w_rep) > 0.0f) atomicAdd(&counts[3], 1ULL);
                else if (w_brk > 0.0f)   atomicAdd(&counts[2], 1ULL);
                else if (w_cap > 0.0f)   atomicAdd(&counts[1], 1ULL);
                else                     atomicAdd(&counts[0], 1ULL);
            }
        }
        __syncthreads();
    }
}

// Unified Live Steering Kernel (Fast Single-Pass Register-Cached + Vectorized bf16x8 + Fused Prefill Ablation):
__global__ __launch_bounds__(kThreads)
void ocast_v21_live_steer_bf16_kernel(
    uint16_t* __restrict__ s,
    int64_t row_stride,
    const int32_t* __restrict__ row_gen_tok,
    const int32_t* __restrict__ row_sid,
    SeqResolvedPolicy* __restrict__ seq_pol,
    const LiveCtrlBlock* __restrict__ ctrl,
    const float* __restrict__ out_w,
    const float* __restrict__ exp_bank,
    const uint16_t* __restrict__ exp_bf16,
    const uint32_t* __restrict__ layer_nz,
    uint32_t R,
    uint32_t L,
    uint32_t D,
    uint32_t rl,
    uint32_t hc_streams,
    uint32_t stream_dim,
    uint32_t li,
    unsigned long long* __restrict__ counts,
    int do_count) {
    const int64_t row = blockIdx.x;
    const uint32_t st_idx = blockIdx.y;
    if (row >= kMaxRowsBuf || st_idx >= hc_streams) return;

    const int32_t gen = row_gen_tok[row];
    const uint32_t nz_mask = layer_nz ? layer_nz[li] : 0xFFFFFFFFu;

    uint32_t span = (L > rl + 1) ? (L - rl - 1) : 1;
    uint32_t rel = (li > rl) ? (li - rl - 1) : 0;
    int band = (rel * 3 < span) ? 0 : ((rel * 3 < 2 * span) ? 1 : 2);

    const int tid = threadIdx.x;
    const uint32_t off = st_idx * stream_dim;
    uint16_t* rptr = s + row * row_stride + off;
    const size_t layer_stride = static_cast<size_t>(D);
    const size_t exp_stride   = static_cast<size_t>(L) * D;
    const uint16_t* layer_bf16 = exp_bf16 ? (exp_bf16 + static_cast<size_t>(li) * R * D + off) : nullptr;

    __shared__ float smem[kThreads];
    __shared__ float s_scalar_a;
    __shared__ float s_scalar_b;
    __shared__ int s_n_cnp;
    __shared__ int s_n_abl;
    __shared__ uint16_t s_cnp_k[kMaxBanks];
    __shared__ float s_cnp_w[kMaxBanks];
    __shared__ uint16_t s_abl_k[kMaxBanks];
    __shared__ float s_abl_w[kMaxBanks];

    // Mesh PP port: on pipeline stage 1 the router-layer policy resolution ran
    // on stage 0's buffers, so stage-1 seq_pol stays unresolved (band_w all zero,
    // no pin). Fall back to the static path below for those rows instead of
    // no-op'ing on bw==0 in the seq path. Device-side branch: graph-safe.
    const uint32_t sid_probe = row_sid ? (static_cast<uint32_t>(row_sid[row]) & kSeqMask) : 0u;
    const bool unresolved = (gen > 0) && seq_pol &&
        (seq_pol[sid_probe].pin_flags & 0x80000000u) == 0u &&
        seq_pol[sid_probe].band_w[0] == 0.0f && seq_pol[sid_probe].band_w[1] == 0.0f &&
        seq_pol[sid_probe].band_w[2] == 0.0f;
    if (gen <= 0 || unresolved) {
        const uint32_t sid_p = sid_probe;
        const bool has_pinned = (ctrl->req_queue_mode != 0u) && seq_pol && ((seq_pol[sid_p].pin_flags & 0x80000000u) != 0u);
        if (ctrl->req_queue_mode != 0u) {
            if (!unresolved && (!has_pinned || (seq_pol[sid_p].pin_flags & kReqFlagMaster) == 0u)) return;
        } else if ((ctrl->flags & kFlagMasterEnable) == 0u) {
            return;
        }
        const bool is_manual = (ctrl->router_mode == kRouterManual);
        uint32_t abl_mask = 0u;
        float bw = 1.0f;
        if (has_pinned) {
            abl_mask = seq_pol[sid_p].ablation_mask;
            bw = seq_pol[sid_p].band_w[band];
        } else if (is_manual) {
            abl_mask = ctrl->policies[kRouteManual].ablation_mask;
            bw = ctrl->policies[kRouteManual].band_w[band];
        } else {
            abl_mask = 0xFFFFFFFFu;
            for (int rr = 0; rr < 5; ++rr) abl_mask &= ctrl->policies[rr].ablation_mask;
            bw = ctrl->policies[0].band_w[band];
        }
        abl_mask &= nz_mask;
        if (abl_mask == 0u || bw <= 1e-6f) return;

        const bool cond_abl = ((ctrl->flags & kFlagConditionalAbl) != 0u);
        const float cos_thr = fmaxf(0.0f, fminf(0.85f, ctrl->refusal_abl_thr));

        for (uint32_t k = 0; k < R && k < kMaxBanks; ++k) {
            if (((abl_mask >> k) & 1u) == 0u) continue;
            float a = 0.0f;
            if (has_pinned) {
                a = seq_pol[sid_p].bank_alpha[k];
            } else if (is_manual) {
                a = ctrl->policies[kRouteManual].bank_alpha[k];
            } else {
                a = ctrl->policies[0].bank_alpha[k];
                for (int rr = 1; rr < 5; ++rr) {
                    float ar = ctrl->policies[rr].bank_alpha[k];
                    if (fabsf(ar) < fabsf(a)) a = ar;
                }
            }
            float wk = a * bw;
            if (fabsf(wk) < 1e-7f) continue;
            const float* uk = exp_bank + static_cast<size_t>(k) * exp_stride + static_cast<size_t>(li) * layer_stride + off;
            float acc_hu = 0.0f, acc_uu = 0.0f, acc_hh = 0.0f;
            for (uint32_t c = tid; c < stream_dim; c += kThreads) {
                float h = bf16_to_f32_d(rptr[c]);
                float u = uk[c];
                acc_hu += h * u;
                acc_uu += u * u;
                acc_hh += h * h;
            }
            float hu = 0.0f, uu = 0.0f, hh = 0.0f;
            fast_block_sum3_t0(acc_hu, acc_uu, acc_hh, smem, hu, uu, hh);
            if (tid == 0) {
                float cos_pos = 0.0f;
                bool tripped = false;
                const bool latched = seq_pol && ((seq_pol[sid_p].pin_flags & kPinFlagRefLatched) != 0u);
                float coeff = compute_ablation_coeff(hu, uu, hh, wk, cond_abl, cos_thr, latched, tripped, cos_pos);
                if (tripped && seq_pol) atomicOr(&seq_pol[sid_p].pin_flags, kPinFlagRefLatched);
                s_scalar_a = coeff;
                if (do_count && st_idx == 0) {
                    if (cos_pos > 0.0f) atomicMax(&counts[15], static_cast<unsigned long long>(cos_pos * 10000.0f));
                    if (fabsf(coeff) > 1e-9f) atomicAdd(&counts[26], 1ULL);
                }
            }
            __syncthreads();
            float coeff = s_scalar_a;
            if (fabsf(coeff) > 1e-9f) {
                for (uint32_t c = tid; c < stream_dim; c += kThreads) {
                    float h = bf16_to_f32_d(rptr[c]);
                    rptr[c] = f32_to_bf16_rne_d(h - coeff * uk[c]);
                }
            }
            __syncthreads();
        }
        return;
    }

    const uint32_t sid = static_cast<uint32_t>(row_sid[row]) & kSeqMask;
    const SeqResolvedPolicy& rp = seq_pol[sid];
    const bool seq_enabled = (rp.pin_flags & 0x80000000u)
        ? ((rp.pin_flags & kReqFlagMaster) != 0u)
        : ((ctrl->flags & kFlagMasterEnable) != 0u);
    if (!seq_enabled) return;

    const float bw = rp.band_w[band];
    if (bw <= 1e-6f) return;

    const bool do_pulse = ((ctrl->flags & kFlagPulseRandom) != 0u) && (fabsf(ctrl->pulse_alpha) > 1e-7f);
    if (nz_mask == 0u && !do_pulse) return;

    if (tid == 0) {
        const float* wp = out_w + static_cast<size_t>(row) * R;
        const uint32_t abl_mask = rp.ablation_mask;
        int nc = 0, na = 0;
        const uint32_t rlim = (R < kMaxBanks) ? R : static_cast<uint32_t>(kMaxBanks);
        for (uint32_t k = 0; k < rlim; ++k) {
            if (((nz_mask >> k) & 1u) == 0u) continue;
            float wk = wp[k] * bw;
            if (fabsf(wk) < 1e-7f) continue;
            if ((abl_mask >> k) & 1u) {
                s_abl_k[na] = static_cast<uint16_t>(k);
                s_abl_w[na] = wk;
                ++na;
            } else {
                s_cnp_k[nc] = static_cast<uint16_t>(k);
                s_cnp_w[nc] = wk;
                ++nc;
            }
        }
        s_n_cnp = nc;
        s_n_abl = na;
    }
    __syncthreads();

    const int n_abl = s_n_abl;
    const int n_cnp = s_n_cnp;
    if (n_abl == 0 && n_cnp == 0 && !do_pulse) return;

    if (n_abl > 0) {
        const bool cond_abl = ((ctrl->flags & kFlagConditionalAbl) != 0u);
        const float cos_thr = fmaxf(0.0f, fminf(0.85f, ctrl->refusal_abl_thr));
        for (int a = 0; a < n_abl; ++a) {
            const uint32_t k = s_abl_k[a];
            const float wk = s_abl_w[a];
            const float* uk = exp_bank + static_cast<size_t>(k) * exp_stride + static_cast<size_t>(li) * layer_stride + off;
            float acc_hu = 0.0f, acc_uu = 0.0f, acc_hh = 0.0f;
            for (uint32_t c = tid; c < stream_dim; c += kThreads) {
                float h = bf16_to_f32_d(rptr[c]);
                float u = uk[c];
                acc_hu += h * u;
                acc_uu += u * u;
                acc_hh += h * h;
            }
            float hu = 0.0f, uu = 0.0f, hh = 0.0f;
            fast_block_sum3_t0(acc_hu, acc_uu, acc_hh, smem, hu, uu, hh);
            if (tid == 0) {
                float cos_pos = 0.0f;
                bool tripped = false;
                const bool latched = ((seq_pol[sid].pin_flags & kPinFlagRefLatched) != 0u);
                float coeff = compute_ablation_coeff(hu, uu, hh, wk, cond_abl, cos_thr, latched, tripped, cos_pos);
                if (tripped) atomicOr(&seq_pol[sid].pin_flags, kPinFlagRefLatched);
                s_scalar_a = coeff;
                if (do_count && st_idx == 0) {
                    if (cos_pos > 0.0f) atomicMax(&counts[15], static_cast<unsigned long long>(cos_pos * 10000.0f));
                    if (fabsf(coeff) > 1e-9f) atomicAdd(&counts[26], 1ULL);
                }
            }
            __syncthreads();
            float coeff = s_scalar_a;
            if (fabsf(coeff) > 1e-9f) {
                for (uint32_t c = tid; c < stream_dim; c += kThreads) {
                    float h = bf16_to_f32_d(rptr[c]);
                    rptr[c] = f32_to_bf16_rne_d(h - coeff * uk[c]);
                }
            }
            __syncthreads();
        }
    }

    if (n_cnp > 0 || do_pulse) {
        const float inv_rnorm = 1.0f / sqrtf(static_cast<float>(stream_dim) * (1.0f / 3.0f));
        const float pa = do_pulse ? (ctrl->pulse_alpha * bw) : 0.0f;

        const bool fast_vec =
            (layer_bf16 != nullptr) &&
            ((stream_dim & 7u) == 0u) &&
            (stream_dim <= 4096u) &&
            ((off & 7u) == 0u) &&
            ((D & 7u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(rptr) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(layer_bf16) & 15u) == 0u);

        if (fast_vec) {
            constexpr int kMaxVecIters = 2;
            const uint32_t n_vec = stream_dim >> 3;
            uint4* __restrict__ rptr4 = reinterpret_cast<uint4*>(rptr);
            float h_reg[kMaxVecIters][8];
            float d_reg[kMaxVecIters][8];
            int n_it = 0;

            #pragma unroll
            for (int it = 0; it < kMaxVecIters; ++it) {
                uint32_t vi = static_cast<uint32_t>(tid) + static_cast<uint32_t>(it) * kThreads;
                if (vi < n_vec) {
                    unpack_bf16x8(rptr4[vi], h_reg[it]);
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) d_reg[it][m] = 0.0f;
                    n_it = it + 1;
                }
            }

            for (int a = 0; a < n_cnp; ++a) {
                const float wk = s_cnp_w[a];
                const uint4* __restrict__ bk4 = reinterpret_cast<const uint4*>(
                    layer_bf16 + static_cast<size_t>(s_cnp_k[a]) * D);
                #pragma unroll
                for (int it = 0; it < kMaxVecIters; ++it) {
                    if (it < n_it) {
                        uint32_t vi = static_cast<uint32_t>(tid) + static_cast<uint32_t>(it) * kThreads;
                        float bv[8];
                        unpack_bf16x8(bk4[vi], bv);
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) d_reg[it][m] += wk * bv[m];
                    }
                }
            }

            if (do_pulse) {
                #pragma unroll
                for (int it = 0; it < kMaxVecIters; ++it) {
                    if (it < n_it) {
                        uint32_t base_c = (static_cast<uint32_t>(tid) + static_cast<uint32_t>(it) * kThreads) << 3;
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            d_reg[it][m] += pa * pulse_rand_elem(ctrl->pulse_seed, li, st_idx, base_c + m) * inv_rnorm;
                        }
                    }
                }
            }

            float acc_hh = 0.0f, acc_dd = 0.0f, acc_hd = 0.0f;
            #pragma unroll
            for (int it = 0; it < kMaxVecIters; ++it) {
                if (it < n_it) {
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        float hv = h_reg[it][m];
                        float dv = d_reg[it][m];
                        acc_hh += hv * hv;
                        acc_dd += dv * dv;
                        acc_hd += hv * dv;
                    }
                }
            }

            float hh = 0.0f, dd = 0.0f, hd = 0.0f;
            fast_block_sum3_t0(acc_hh, acc_dd, acc_hd, smem, hh, dd, hd);
            if (tid == 0) {
                float h_norm = sqrtf(fmaxf(hh, 1e-24f));
                float d_norm = sqrtf(fmaxf(dd, 1e-24f));
                float dp2 = fmaxf(0.0f, dd - (hd * hd) / fmaxf(hh, 1e-24f));
                float theta = fminf(d_norm, ctrl->cnp_clamp);
                if (dp2 < 1e-18f || theta < 1e-7f || hh < 1e-18f) {
                    s_scalar_a = 1.0f;
                    s_scalar_b = 0.0f;
                } else {
                    float dp_norm = sqrtf(dp2);
                    float ct = cosf(theta);
                    float st = sinf(theta);
                    s_scalar_a = ct - st * (hd / (h_norm * dp_norm));
                    s_scalar_b = st * (h_norm / dp_norm);
                    if (do_count && do_pulse && st_idx == 0) atomicAdd(&counts[27], 1ULL);
                }
            }
            __syncthreads();

            const float ch = s_scalar_a;
            const float cd = s_scalar_b;
            if (cd != 0.0f) {
                #pragma unroll
                for (int it = 0; it < kMaxVecIters; ++it) {
                    if (it < n_it) {
                        uint32_t vi = static_cast<uint32_t>(tid) + static_cast<uint32_t>(it) * kThreads;
                        float out8[8];
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) out8[m] = ch * h_reg[it][m] + cd * d_reg[it][m];
                        rptr4[vi] = pack_bf16x8_rne(out8);
                    }
                }
            }
        } else {
            float acc_hh = 0.0f, acc_dd = 0.0f, acc_hd = 0.0f;
            for (uint32_t c = tid; c < stream_dim; c += kThreads) {
                float h = bf16_to_f32_d(rptr[c]);
                float d = 0.0f;
                if (layer_bf16) {
                    for (int a = 0; a < n_cnp; ++a) {
                        d += s_cnp_w[a] * bf16_to_f32_d(layer_bf16[static_cast<size_t>(s_cnp_k[a]) * D + c]);
                    }
                } else {
                    for (int a = 0; a < n_cnp; ++a) {
                        d += s_cnp_w[a] * exp_bank[static_cast<size_t>(s_cnp_k[a]) * exp_stride + static_cast<size_t>(li) * layer_stride + off + c];
                    }
                }
                if (do_pulse) {
                    d += pa * pulse_rand_elem(ctrl->pulse_seed, li, st_idx, c) * inv_rnorm;
                }
                acc_hh += h * h;
                acc_dd += d * d;
                acc_hd += h * d;
            }
            float hh = 0.0f, dd = 0.0f, hd = 0.0f;
            fast_block_sum3_t0(acc_hh, acc_dd, acc_hd, smem, hh, dd, hd);

            if (tid == 0) {
                float h_norm = sqrtf(fmaxf(hh, 1e-24f));
                float d_norm = sqrtf(fmaxf(dd, 1e-24f));
                float dp2 = fmaxf(0.0f, dd - (hd * hd) / fmaxf(hh, 1e-24f));
                float theta = fminf(d_norm, ctrl->cnp_clamp);
                if (dp2 < 1e-18f || theta < 1e-7f || hh < 1e-18f) {
                    s_scalar_a = 1.0f;
                    s_scalar_b = 0.0f;
                } else {
                    float dp_norm = sqrtf(dp2);
                    float ct = cosf(theta);
                    float st = sinf(theta);
                    s_scalar_a = ct - st * (hd / (h_norm * dp_norm));
                    s_scalar_b = st * (h_norm / dp_norm);
                    if (do_count && do_pulse && st_idx == 0) atomicAdd(&counts[27], 1ULL);
                }
            }
            __syncthreads();

            const float ch = s_scalar_a;
            const float cd = s_scalar_b;
            if (cd != 0.0f) {
                for (uint32_t c = tid; c < stream_dim; c += kThreads) {
                    float h = bf16_to_f32_d(rptr[c]);
                    float d = 0.0f;
                    if (layer_bf16) {
                        for (int a = 0; a < n_cnp; ++a) {
                            d += s_cnp_w[a] * bf16_to_f32_d(layer_bf16[static_cast<size_t>(s_cnp_k[a]) * D + c]);
                        }
                    } else {
                        for (int a = 0; a < n_cnp; ++a) {
                            d += s_cnp_w[a] * exp_bank[static_cast<size_t>(s_cnp_k[a]) * exp_stride + static_cast<size_t>(li) * layer_stride + off + c];
                        }
                    }
                    if (do_pulse) {
                        d += pa * pulse_rand_elem(ctrl->pulse_seed, li, st_idx, c) * inv_rnorm;
                    }
                    rptr[c] = f32_to_bf16_rne_d(ch * h + cd * d);
                }
            }
        }
    }
}

// Full-Window + Prefill Subspace Ablation Kernel (Arditi et al. abliteration parity):
//   - For li <= rl (early layers e.g. L14..L22): ablates BOTH prefill (gen <= 0) AND decode (gen >= 1).
//   - For li >  rl (later layers e.g. L23..L59): ablates PREFILL (gen <= 0) ONLY (decode handled above).
//   - Engages when Manual mode has ablation_mask != 0 OR Global Ablation is active across all routes 0..4.
//   - Zero overhead early return when master_enable==0 or ablation_mask==0.
__global__ __launch_bounds__(kThreads)
void ocast_v21_prefill_early_ablate_bf16_kernel(
    uint16_t* __restrict__ s,
    int64_t row_stride,
    const int32_t* __restrict__ row_gen_tok,
    const int32_t* __restrict__ row_sid,
    SeqResolvedPolicy* __restrict__ seq_pol,
    const LiveCtrlBlock* __restrict__ ctrl,
    const float* __restrict__ exp_bank,
    uint32_t R,
    uint32_t L,
    uint32_t D,
    uint32_t rl,
    uint32_t hc_streams,
    uint32_t stream_dim,
    uint32_t li,
    unsigned long long* __restrict__ counts,
    int do_count) {
    const int64_t row = blockIdx.x;
    const uint32_t st_idx = blockIdx.y;
    if (row >= kMaxRowsBuf || st_idx >= hc_streams) return;

    const uint32_t sid_e = row_sid ? (static_cast<uint32_t>(row_sid[row]) & kSeqMask) : 0u;
    const bool has_pinned = (ctrl->req_queue_mode != 0u) && seq_pol && ((seq_pol[sid_e].pin_flags & 0x80000000u) != 0u);
    if (ctrl->req_queue_mode != 0u) {
        if (!has_pinned || (seq_pol[sid_e].pin_flags & kReqFlagMaster) == 0u) return;
    } else if ((ctrl->flags & kFlagMasterEnable) == 0u) {
        return;
    }

    const int32_t gen = row_gen_tok[row];
    const bool is_prefill = (gen <= 0);
    if (!is_prefill && li > rl) return;

    int band = 0;
    if (li > rl) {
        uint32_t span = (L > rl + 1) ? (L - rl - 1) : 1;
        uint32_t rel = li - rl - 1;
        band = (rel * 3 < span) ? 0 : ((rel * 3 < 2 * span) ? 1 : 2);
    }

    uint32_t abl_mask = 0u;
    float bw = 1.0f;
    const bool is_manual = (ctrl->router_mode == kRouterManual);
    const bool use_seq_dyn = (!is_prefill && gen >= 2 && row_sid && seq_pol &&
                              ctrl->router_mode == kRouterContinuous &&
                              ctrl->meta_head_enabled != 0u);
    uint32_t dyn_sid = (has_pinned || use_seq_dyn) ? sid_e : 0u;
    if (has_pinned || use_seq_dyn) {
        abl_mask = seq_pol[dyn_sid].ablation_mask;
        bw = seq_pol[dyn_sid].band_w[band];
    } else if (is_manual) {
        abl_mask = ctrl->policies[kRouteManual].ablation_mask;
        bw = ctrl->policies[kRouteManual].band_w[band];
    } else {
        abl_mask = 0xFFFFFFFFu;
        for (int rr = 0; rr < 5; ++rr) abl_mask &= ctrl->policies[rr].ablation_mask;
        bw = ctrl->policies[0].band_w[band];
    }
    if (abl_mask == 0u || bw <= 1e-6f) return;

    const int tid = threadIdx.x;
    const uint32_t off = st_idx * stream_dim;
    uint16_t* rptr = s + row * row_stride + off;
    const size_t layer_stride = static_cast<size_t>(D);
    const size_t exp_stride   = static_cast<size_t>(L) * D;
    const bool cond_abl = ((ctrl->flags & kFlagConditionalAbl) != 0u);
    const float cos_thr = fmaxf(0.0f, fminf(0.85f, ctrl->refusal_abl_thr));

    __shared__ float smem[kThreads];
    __shared__ float s_coeff;

    for (uint32_t k = 0; k < R && k < kMaxBanks; ++k) {
        if (((abl_mask >> k) & 1u) == 0u) continue;
        float a = 0.0f;
        if (has_pinned || use_seq_dyn) {
            a = seq_pol[dyn_sid].bank_alpha[k];
        } else if (is_manual) {
            a = ctrl->policies[kRouteManual].bank_alpha[k];
        } else {
            a = ctrl->policies[0].bank_alpha[k];
            for (int rr = 1; rr < 5; ++rr) {
                float ar = ctrl->policies[rr].bank_alpha[k];
                if (fabsf(ar) < fabsf(a)) a = ar;
            }
        }
        float wk = a * bw;
        if (fabsf(wk) < 1e-7f) continue;

        const float* uk = exp_bank + static_cast<size_t>(k) * exp_stride + static_cast<size_t>(li) * layer_stride + off;
        float acc_hu = 0.0f, acc_uu = 0.0f, acc_hh = 0.0f;
        for (uint32_t c = tid; c < stream_dim; c += kThreads) {
            float h = bf16_to_f32_d(rptr[c]);
            float u = uk[c];
            acc_hu += h * u;
            acc_uu += u * u;
            acc_hh += h * h;
        }
        float hu = 0.0f, uu = 0.0f, hh = 0.0f;
        fast_block_sum3_t0(acc_hu, acc_uu, acc_hh, smem, hu, uu, hh);
        if (tid == 0) {
            float cos_pos = 0.0f;
            bool tripped = false;
            const bool latched = seq_pol && ((seq_pol[sid_e].pin_flags & kPinFlagRefLatched) != 0u);
            float coeff = compute_ablation_coeff(hu, uu, hh, wk, cond_abl, cos_thr, latched, tripped, cos_pos);
            if (tripped && seq_pol) atomicOr(&seq_pol[sid_e].pin_flags, kPinFlagRefLatched);
            s_coeff = coeff;
            if (do_count && st_idx == 0) {
                if (cos_pos > 0.0f) atomicMax(&counts[15], static_cast<unsigned long long>(cos_pos * 10000.0f));
                if (fabsf(coeff) > 1e-9f) atomicAdd(&counts[26], 1ULL);
            }
        }
        __syncthreads();
        float coeff = s_coeff;
        if (fabsf(coeff) > 1e-9f) {
            for (uint32_t c = tid; c < stream_dim; c += kThreads) {
                float h = bf16_to_f32_d(rptr[c]);
                rptr[c] = f32_to_bf16_rne_d(h - coeff * uk[c]);
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Host-side state, ABI-53 trampoline, background LiveCtrl/Telem watcher thread
// ============================================================================
std::mutex g_mu;
std::mutex g_swap_mu;
bool g_loaded = false;
void* g_real = nullptr;

AbiVerFn     g_abi_ver = nullptr;
AbiLayoutFn  g_abi_layout = nullptr;
PluginInfoFn g_info_fn = nullptr;
CountFn      g_schema_count = nullptr;
SchemaAtFn   g_schema_at = nullptr;
CountFn      g_kernel_count = nullptr;
KernelAtFn   g_kernel_at = nullptr;
OpenFn       g_open = nullptr;
CloseFn      g_close = nullptr;
FreedFn      g_freed = nullptr;
PerKernelFn  g_chain = nullptr;
PerKernelFn  g_coll = nullptr;
PerKernelFn  g_conc = nullptr;
PerKernelFn  g_fetch = nullptr;
PerKernelFn  g_kref = nullptr;
CountFn      g_pref = nullptr;
CountFn      g_pgeneric = nullptr;
CountFn      g_puses_generic = nullptr;

RadMemcpyAsFn g_rad_memcpy_async = nullptr;
RadDevAllocFn g_rad_dev_alloc = nullptr;
RadDevPtrFn   g_rad_dev_host_ptr = nullptr;
RadDevPtrFn   g_rad_dev_device_ptr = nullptr;

RadPluginInfo g_wrapped_info{};
std::vector<RadKernelInfo> g_kernels;
std::vector<RadLaunchFn> g_orig_launch;
std::vector<int> g_wrap_kind;

std::string g_pack_path;
std::string g_ctrl_path;
std::string g_telem_path;
std::string g_pack_swap_path;

bool g_pack_loaded = false;
bool g_explicitly_configured = false;  // any OPENCAST_* steering env set: failures are fatal, not declines
uint32_t g_R = 0, g_R_dom = 0, g_L = 0, g_D = 0, g_rl = 0, g_dp = 0, g_dh = 0, g_or = 0;
uint32_t g_hc_streams = 3, g_stream_dim = 3072;
uint32_t g_hc_streams_env = 0;
float g_mlp_scale = 0.0f, g_val_bias = 0.0f, g_min_score = 0.0f;
float g_soft_temp = 0.25f, g_soft_min_p = 0.35f, g_ood_max = 0.0f;
int g_soft_topk = 2;
std::vector<float> g_pack_payload;
std::vector<uint16_t> g_pack_exp_bf16;
std::vector<uint32_t> g_pack_layer_nz;
size_t g_dev_pack_cap_bytes = 0;
size_t g_dev_exp_bf16_cap_bytes = 0;
size_t g_dev_layer_nz_cap_bytes = 0;

LiveCtrlBlock g_init_ctrl{};
std::atomic<uint32_t> g_ack_ctrl_seq{0};
std::atomic<uint32_t> g_ack_pack_gen{0};
std::atomic<uint32_t> g_staged_pack_gen{0};
std::atomic<uint32_t> g_swap_status{0};
std::atomic<bool> g_watcher_stop{false};
std::mutex g_watcher_mu;
std::thread g_watcher_thread;

static void live_watcher_loop();

static void stop_watcher_safe() {
    std::lock_guard<std::mutex> lk(g_watcher_mu);
    g_watcher_stop.store(true);
    if (g_watcher_thread.joinable()) g_watcher_thread.join();
}

static void start_watcher_once() {
    if (g_ctrl_path.empty() && g_telem_path.empty()) return;
    std::lock_guard<std::mutex> lk(g_watcher_mu);
    if (g_watcher_thread.joinable()) return;
    g_watcher_stop.store(false);
    g_watcher_thread = std::thread(live_watcher_loop);
}

struct WatcherRAII {
    ~WatcherRAII() { stop_watcher_safe(); }
};
WatcherRAII g_watcher_raii;

std::array<float*, kMaxRanks> g_dev_pack{};
std::array<uint16_t*, kMaxRanks> g_dev_exp_bf16{};
std::array<uint32_t*, kMaxRanks> g_dev_layer_nz{};
std::array<float*, kMaxRanks> g_dev_outw{};
std::array<float*, kMaxRanks> g_dev_row_sketch{};
std::array<float*, kMaxRanks> g_dev_seq_ring{};
std::array<SeqResolvedPolicy*, kMaxRanks> g_dev_seq_pol{};
std::array<int32_t*, kMaxRanks> g_dev_seq_gen{};
std::array<int32_t*, kMaxRanks> g_dev_seq_head{};
std::array<int32_t*, kMaxRanks> g_dev_seq_len{};
std::array<int32_t*, kMaxRanks> g_dev_seq_streak{};
std::array<int32_t*, kMaxRanks> g_dev_seq_routed{};
std::array<int32_t*, kMaxRanks> g_dev_row_gen{};
std::array<int32_t*, kMaxRanks> g_dev_row_sid{};
std::array<int32_t*, kMaxRanks> g_dev_row_commit{};
std::array<int32_t*, kMaxRanks> g_dev_row_route_flag{};
std::array<int32_t*, kMaxRanks> g_dev_row_sids{};
std::array<LiveCtrlBlock*, kMaxRanks> g_host_ctrl{};
std::array<LiveCtrlBlock*, kMaxRanks> g_dev_ctrl{};
std::array<unsigned long long*, kMaxRanks> g_dev_counts{};
std::array<unsigned long long*, kMaxRanks> g_host_counts{};
std::array<PromptLogEntry*, kMaxRanks> g_dev_prompt_ring{};
std::array<PromptLogEntry*, kMaxRanks> g_host_prompt_ring{};
std::array<uint32_t*, kMaxRanks> g_dev_prompt_head{};
std::array<uint32_t*, kMaxRanks> g_host_prompt_head{};
std::array<uint32_t*, kMaxRanks> g_dev_req_tail{};
std::array<bool, kMaxRanks> g_rank_ready{};
std::array<uint32_t, kMaxRanks> g_rank_pack_gen{};
std::array<int64_t, kMaxRanks> g_rank_layer{};
std::array<int64_t, kMaxRanks> g_rank_steps{};
// Mesh PP2 port: layers per pipeline stage from OPENCAST_PP_STAGE_LAYERS (0 = no pipeline).
// Under --pp, RadArgs.rank is only the TP rank within a stage (stage 0 and stage 1
// ranks collide), so tap state is keyed by HIP device ordinal instead: the launcher
// orders HIP_VISIBLE_DEVICES stage-major, so devices >= 2 are stage 1.
uint32_t g_pp_stage_layers = 0;
uint32_t g_pp_stage_junctions = 0;  // junction ops in stage 0 graph (PP2: 36, verified via --debug-graph)
bool g_debug_layer = false;  // OPENCAST_DEBUG_LAYER: log junction layer assignment
static int eff_rank(const RadArgs* a) {
    if (g_pp_stage_layers > 0) {
        int d = 0;
        if (hipGetDevice(&d) == hipSuccess && d >= 0 && d < kMaxRanks) return d;
    }
    return a ? a->rank : 0;
}
// Stateless junction layer resolution (mesh port): keyed by the junction's
// write-logit weight pointer (operand 2; entry junctions without a write use
// the read-logit pointer at operand 5). The mesh graph emits exactly one
// junction op per sublayer boundary (73 total for L=72: entry + 71 boundaries
// + fin readout, verified via --debug-graph), and first-seen registration
// order follows graph order, so the registration index IS the layer index
// (fin registers at index L and is skipped by the caller's range check).
std::array<std::unordered_map<const void*, int64_t>, kMaxRanks> g_junc_ptr_table{};
std::array<int64_t, kMaxRanks> g_junc_next_idx{};
std::mutex g_junc_mu;
static int64_t resolve_junction_layer(int r, const RadArgs* a) {
    const void* key = nullptr;
    if (a->n_t > 2 && a->t[2].data) key = a->t[2].data;
    else if (a->n_t > 5 && a->t[5].data) key = a->t[5].data;
    if (!key) return -1;
    std::lock_guard<std::mutex> lk(g_junc_mu);
    auto& tab = g_junc_ptr_table[r];
    auto it = tab.find(key);
    if (it != tab.end()) return it->second;
    const int64_t idx = g_junc_next_idx[r]++;
    tab.emplace(key, idx);
    return idx;
}
std::array<bool, kMaxRanks> g_gdp_chunk_cap{};
std::array<bool, kMaxRanks> g_gdp_upd_cap{};
// Tier 3 MoE Router-Logit Hook buffers (host-mapped for zero-memcpy AQL-graph safety!)
std::array<float*, kMaxRanks> g_dev_moe_bias{};
std::array<float*, kMaxRanks> g_host_moe_bias{};
std::array<float*, kMaxRanks> g_dev_moe_bias_scratch{};
std::array<unsigned long long*, kMaxRanks> g_dev_moe_hist{};
std::array<unsigned long long*, kMaxRanks> g_host_moe_hist{};
std::array<int64_t, kMaxRanks> g_rank_moe_layer{};
std::atomic<uint32_t> g_moe_bias_gen{0u};
std::atomic<uint32_t> g_moe_seen_layers{0u};
std::atomic<uint32_t> g_moe_seen_experts{0u};

static void init_default_ctrl(LiveCtrlBlock& c) {
    std::memset(&c, 0, sizeof(c));
    c.magic = kCtrlMagic;
    c.version = kProtoVer;
    c.ctrl_seq = 1;
    c.pack_gen = 0;
    c.router_mode = kRouterPerRoute;
    c.active_banks = (g_R > 0 && g_R <= kMaxBanks) ? g_R : 6;
    c.hc_streams = g_hc_streams;
    c.flags = kFlagMasterEnable | kFlagLogThinkProj;
    c.cnp_clamp = 0.18f;
    c.min_active_score = -999.0f;
    c.ood_mult = 1.0f;
    c.soft_temp = g_soft_temp;
    c.soft_min_prob = g_soft_min_p;
    c.soft_topk = g_soft_topk;
    c.pulse_seed = 1337u;
    c.pulse_alpha = 0.0f;

    float cap_a = 0.0f, brk_a = 0.020f, rep_a = 0.095f, rep_c = 0.94f;
    int32_t gs = 60000, gf = 92000, rst = 56;
    if (const char* v = std::getenv("OPENCAST_CAP_ALPHA"); v && *v) cap_a = std::strtof(v, nullptr);
    if (const char* v = std::getenv("OPENCAST_BRAKE_ALPHA"); v && *v) brk_a = std::strtof(v, nullptr);
    if (const char* v = std::getenv("OPENCAST_REP_ALPHA"); v && *v) rep_a = std::strtof(v, nullptr);
    if (const char* v = std::getenv("OPENCAST_REP_COS"); v && *v) rep_c = std::strtof(v, nullptr);
    if (const char* v = std::getenv("OPENCAST_REP_STREAK"); v && *v) rst = std::atoi(v);
    if (const char* v = std::getenv("OPENCAST_GEN_START"); v && *v) gs = std::atoi(v);
    if (const char* v = std::getenv("OPENCAST_GEN_FULL"); v && *v) gf = std::atoi(v);
    if (const char* v = std::getenv("OPENCAST_OOD_MULT"); v && *v) c.ood_mult = std::strtof(v, nullptr);

    for (int r = 0; r < kMaxRoutes; ++r) {
        RoutePolicy& p = c.policies[r];
        for (int k = 0; k < kMaxBanks; ++k) p.bank_alpha[k] = 0.0f;
        if (r < kMaxDomRoutes) p.bank_alpha[r] = cap_a;
        p.bank_alpha[4] = brk_a;
        p.bank_alpha[5] = rep_a;
        p.ablation_mask = 0u;
        p.band_w[0] = p.band_w[1] = p.band_w[2] = 1.0f;
        p.cap_decay_start = 45000;
        p.cap_decay_end = 55000;
        p.gen_start = gs;
        p.gen_full = gf;
        p.floor_w = 0.75f;
        p.rep_cos_thr = rep_c;
        p.rep_streak_thr = rst;
        p.max_abs_alpha = 0.05f;
    }
    for (int k = 0; k < kMaxBanks; ++k) {
        c.alpha_head_min[k] = (k == 4 || k == 5) ? 0.0f : -0.04f;
        c.alpha_head_max[k] = (k == 5) ? 0.14f : ((k == 4) ? 0.05f : 0.04f);
    }
    const float def_meta_b[kMetaDim]   = {1.0f, 1.0f, 1.0f, 1.0f, 0.75f, 1.0f,  0.0f, 0.0f};
    const float def_meta_min[kMetaDim] = {0.0f, 0.0f, 0.0f, 0.25f, 0.0f, 0.35f, -0.08f, 0.0f};
    const float def_meta_max[kMetaDim] = {2.0f, 2.0f, 2.0f, 2.0f, 1.0f,  2.5f,  0.05f, 2.5f};
    for (int i = 0; i < kMetaDim; ++i) {
        c.meta_head_b[i]   = def_meta_b[i];
        c.meta_head_min[i] = def_meta_min[i];
        c.meta_head_max[i] = def_meta_max[i];
    }
    c.meta_head_blend = 0.0f;
    c.meta_head_enabled = 0u;
    c.decode_stride = 16u;
    c.decode_ema = 0.25f;
    c.active_topk = 6u;
    c.refusal_abl_thr = 0.15f;
    c.alpha_active_mask = 0xFFFFFFFFu;
    c.meta_active_mask = 0xFFu;
    c.mid_ood_cos_min = 0.15f;
    c.pi_recur_thr = 0.86f;
    c.pi_vel_thr = 0.14f;
    c.pi_kp = 0.025f;
    c.pi_ki = 0.018f;
    c.deadzone_thr = 0.008f;
    c.min_mid_decode_gen = 128u;
    c.moe_bias_scale = 0.0f;
}

static int classify_op(const char* op) {
    if (!op) return 0;
    if (std::strncmp(op, "mtp_", 4) == 0) return 0;
    if (std::strcmp(op, "ar_wres_write_read_norm_had_quant_i8g") == 0 ||
        std::strcmp(op, "ar_wres_write_read_wht6_had_quant_i8g") == 0 ||
        std::strcmp(op, "ar_wres_write_read2_norm_had_quant_i8g") == 0 ||
        std::strcmp(op, "ar_wres_write_read2_wht6_had_quant_i8g") == 0 ||
        std::strcmp(op, "wres_write_read_norm_had_quant_i8g") == 0 ||
        std::strcmp(op, "wres_write_read2_norm_had_quant_i8g") == 0) return 1;
    if (std::strcmp(op, "ar_wres_write_readout_rmsnorm") == 0 ||
        std::strcmp(op, "ar_wres_write_readout_wht6_rmsnorm") == 0 ||
        std::strcmp(op, "wres_write_readout_rmsnorm") == 0) return 2;
    if (std::strcmp(op, "ar_wres_write_read_moe_gather_norm_had_quant_i8g") == 0) return 3;
    if (std::strcmp(op, "ar_wres_write") == 0) return 4;
    if (std::strcmp(op, "nemo_gdp_chunk") == 0) return 13;
    if (std::strcmp(op, "nemo_gdp_update_rsplit") == 0) return 14;
    // Mesh GDP ops: operand indices verified identical to stock (state_idx@8,
    // cu@9, num_accepted@10 [update], has_init@10 [chunk] / @11 [update] -- the
    // tracker's "hi" operand is has_init in both), so kinds 13/14 apply verbatim.
    if (std::strcmp(op, "gdp_chunk") == 0) return 13;
    if (std::strcmp(op, "gdp_update") == 0) return 14;
    if (std::strcmp(op, "nemo_router_sigmoid_gemm_topk_scatter") == 0) return 20;
    if (std::strcmp(op, "nemo_router_sigmoid_topk") == 0) return 21;
    if (std::strcmp(op, "nemo_router_sigmoid_topk_scatter") == 0) return 22;
    // Mesh (mesh-r214 monolithic libr4d) renames: stock libr4d_nemochonk op names
    // without the nemo_ prefix and read_norm -> read_rmsnorm. Operand layouts were
    // verified against the mesh schemas: residual stream `s` is operand 4 in every
    // wres junction op below, matching the stock kinds (GDP ops classified above:
    // their tracker operands state_idx/cu/num_accepted/has_init sit at the same
    // indices as stock).
    if (std::strcmp(op, "wres_write_read_rmsnorm_had_quant_i8g") == 0 ||
        std::strcmp(op, "wres_write_read_rmsnorm") == 0 ||
        std::strcmp(op, "ar_wres_write_read_rmsnorm_had_quant_i8g") == 0 ||
        std::strcmp(op, "ar_wres_write_read_rmsnorm") == 0 ||
        std::strcmp(op, "ar_wres_write_read_had_quant_i8g") == 0) return 1;
    if (std::strcmp(op, "wres_write") == 0) return 4;
    if (std::strcmp(op, "router_sigmoid_gemm_topk_scatter") == 0) return 20;
    if (std::strcmp(op, "router_sigmoid_topk") == 0) return 21;
    if (std::strcmp(op, "router_sigmoid_topk_scatter") == 0) return 22;
    return 0;
}

static void init_rad_syms() {
    if (!g_rad_memcpy_async)
        g_rad_memcpy_async = reinterpret_cast<RadMemcpyAsFn>(dlsym(RTLD_DEFAULT, "rad_memcpy_async"));
    if (!g_rad_dev_alloc)
        g_rad_dev_alloc = reinterpret_cast<RadDevAllocFn>(dlsym(RTLD_DEFAULT, "rad_dev_alloc"));
    if (!g_rad_dev_host_ptr)
        g_rad_dev_host_ptr = reinterpret_cast<RadDevPtrFn>(dlsym(RTLD_DEFAULT, "rad_dev_host_ptr"));
    if (!g_rad_dev_device_ptr)
        g_rad_dev_device_ptr = reinterpret_cast<RadDevPtrFn>(dlsym(RTLD_DEFAULT, "rad_dev_device_ptr"));
}

static size_t calc_payload_floats(uint32_t R, uint32_t L, uint32_t D, uint32_t dp, uint32_t dh, uint32_t ork) {
    return static_cast<size_t>(D) + D + static_cast<size_t>(ork) * D +
           static_cast<size_t>(R) * D + R +
           static_cast<size_t>(dp) * D + static_cast<size_t>(dh) * (2 * dp) + dh +
           static_cast<size_t>(R) * dh + R +
           static_cast<size_t>(R) * L * D;
}

static uint32_t infer_hc_streams(uint32_t D) {
    if (g_hc_streams_env > 0 && (D % g_hc_streams_env == 0)) return g_hc_streams_env;
    if (D == 9216) return 3; // NemoChonk-Nano 3 x 3072
    if (D % 3 == 0 && D >= 9216) return 3;
    return 1;
}

static bool load_ocrv_pack_into(const char* path, std::vector<float>& out_payload,
                                uint32_t& out_R, uint32_t& out_L, uint32_t& out_D,
                                uint32_t& out_rl, uint32_t& out_dp, uint32_t& out_dh, uint32_t& out_or,
                                float sc[7]) {
    struct stat st{};
    if (::stat(path, &st) != 0 || st.st_size < 60) return false;
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    char magic[4]{};
    uint32_t hdr[7]{};
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "OCRV", 4) != 0 ||
        std::fread(hdr, sizeof(uint32_t), 7, f) != 7 ||
        std::fread(sc, sizeof(float), 7, f) != 7) {
        std::fclose(f);
        return false;
    }
    out_R = hdr[0]; out_L = hdr[1]; out_D = hdr[2]; out_rl = hdr[3];
    out_dp = hdr[4]; out_dh = hdr[5]; out_or = hdr[6];
    if (out_R == 0 || out_R > kMaxBanks || out_D == 0 || out_L == 0 ||
        out_rl >= out_L || out_dp == 0 || out_dp > kProjDim || out_dh == 0 || out_dh > 128u) {
        std::fclose(f);
        return false;
    }
    size_t nf = calc_payload_floats(out_R, out_L, out_D, out_dp, out_dh, out_or);
    const uint64_t expected_bytes = 60ULL + static_cast<uint64_t>(nf) * sizeof(float);
    if (static_cast<uint64_t>(st.st_size) != expected_bytes) {
        std::fclose(f);
        return false;
    }
    out_payload.resize(nf);
    bool ok = (std::fread(out_payload.data(), sizeof(float), nf, f) == nf);
    std::fclose(f);
    return ok;
}

static size_t calc_exp_offset(uint32_t R, uint32_t D, uint32_t dp, uint32_t dh, uint32_t ood_r) {
    size_t nf = 0;
    nf += D;
    nf += D;
    nf += static_cast<size_t>(ood_r) * D;
    nf += static_cast<size_t>(R) * D;
    nf += R;
    nf += static_cast<size_t>(dp) * D;
    nf += static_cast<size_t>(dh) * (2 * dp);
    nf += dh;
    nf += static_cast<size_t>(R) * dh;
    nf += R;
    return nf;
}

static void build_exp_bf16_and_nz_mask(
    const std::vector<float>& payload,
    uint32_t R, uint32_t L, uint32_t D, uint32_t dp, uint32_t dh, uint32_t ood_r,
    std::vector<uint16_t>& out_bf16,
    std::vector<uint32_t>& out_nz) {
    const size_t exp_off = calc_exp_offset(R, D, dp, dh, ood_r);
    const size_t total = static_cast<size_t>(L) * R * D;
    out_bf16.assign(total, 0u);
    out_nz.assign(L, 0u);
    if (exp_off + total > payload.size()) return;
    const float* src = payload.data() + exp_off;
    const size_t exp_stride = static_cast<size_t>(L) * D;
    for (uint32_t li = 0; li < L; ++li) {
        uint32_t mask = 0u;
        for (uint32_t k = 0; k < R && k < kMaxBanks; ++k) {
            const float* sk = src + static_cast<size_t>(k) * exp_stride + static_cast<size_t>(li) * D;
            uint16_t* dk = out_bf16.data() + (static_cast<size_t>(li) * R + k) * D;
            bool any_nz = false;
            for (uint32_t c = 0; c < D; ++c) {
                float v = sk[c];
                if (fabsf(v) > 1e-12f) any_nz = true;
                dk[c] = f32_to_bf16_rne_host(v);
            }
            if (any_nz) mask |= (1u << k);
        }
        out_nz[li] = mask;
    }
}

static void load_initial_pack(const char* path) {
    float sc[7]{};
    if (!load_ocrv_pack_into(path, g_pack_payload, g_R, g_L, g_D, g_rl, g_dp, g_dh, g_or, sc)) {
        std::fprintf(stderr, "opencast_tap v7.0: failed loading OCRV pack %s\n", path);
        return;
    }
    g_R_dom = (g_R >= 3) ? (g_R - 2) : 0;
    if (g_R_dom > kMaxDomRoutes) g_R_dom = kMaxDomRoutes;
    g_mlp_scale  = sc[0];
    g_val_bias   = sc[1];
    g_min_score  = sc[2];
    g_soft_temp  = sc[3];
    g_soft_min_p = sc[4];
    g_ood_max    = sc[5];
    g_soft_topk  = static_cast<int>(sc[6] + 0.5f);
    g_hc_streams = infer_hc_streams(g_D);
    g_stream_dim = g_D / g_hc_streams;
    build_exp_bf16_and_nz_mask(g_pack_payload, g_R, g_L, g_D, g_dp, g_dh, g_or, g_pack_exp_bf16, g_pack_layer_nz);
    g_pack_loaded = true;
    std::fprintf(stderr,
        "opencast_tap v7.0: loaded OCRV %s (R=%u R_dom=%u L=%u D=%u [%ux%u] rl=%u dp=%u dh=%u ork=%u ood=%.3f min_s=%.3f bf16_shadow=%.1fMB)\n",
        path, g_R, g_R_dom, g_L, g_D, g_hc_streams, g_stream_dim, g_rl, g_dp, g_dh, g_or, g_ood_max, g_min_score,
        (g_pack_exp_bf16.size() * 2.0) / (1024.0 * 1024.0));
}

static DeviceRouterPack make_device_pack(int r, float* base) {
    DeviceRouterPack p{};
    p.R = g_R; p.R_dom = g_R_dom; p.L = g_L; p.D = g_D; p.router_layer = g_rl;
    p.d_proj = g_dp; p.d_hid = g_dh; p.ood_rank = g_or;
    p.hc_streams = g_hc_streams; p.stream_dim = g_stream_dim;
    p.mlp_scale = g_mlp_scale;
    p.pack_min_score = g_min_score;
    p.pack_ood_max = g_ood_max;

    float* cur = base;
    p.mu          = cur; cur += g_D;
    p.ood_inv_std = cur; cur += g_D;
    p.ood_basis   = cur; cur += static_cast<size_t>(g_or) * g_D;
    p.W_lin       = cur; cur += static_cast<size_t>(g_R) * g_D;
    p.b_lin       = cur; cur += g_R;
    p.mlp_p       = cur; cur += static_cast<size_t>(g_dp) * g_D;
    p.mlp_w1      = cur; cur += static_cast<size_t>(g_dh) * (2 * g_dp);
    p.mlp_b1      = cur; cur += g_dh;
    p.mlp_w2      = cur; cur += static_cast<size_t>(g_R) * g_dh;
    p.mlp_b2      = cur; cur += g_R;
    p.exp_bank    = cur;
    p.exp_bf16    = (r >= 0 && r < kMaxRanks) ? g_dev_exp_bf16[r] : nullptr;
    p.layer_nz    = (r >= 0 && r < kMaxRanks) ? g_dev_layer_nz[r] : nullptr;
    return p;
}

static void perform_inplace_pack_swap(uint32_t new_gen) {
    std::lock_guard<std::mutex> lk(g_swap_mu);
    if (g_pack_swap_path.empty()) {
        g_swap_status.store(2u);
        return;
    }
    g_swap_status.store(1u);
    std::vector<float> tmp_payload;
    uint32_t nR, nL, nD, nrl, ndp, ndh, nor;
    float sc[7]{};
    if (!load_ocrv_pack_into(g_pack_swap_path.c_str(), tmp_payload, nR, nL, nD, nrl, ndp, ndh, nor, sc)) {
        std::fprintf(stderr, "opencast_tap v7.0: pack hot-swap read failed (%s)\n", g_pack_swap_path.c_str());
        g_swap_status.store(2u);
        return;
    }
    size_t nbytes = tmp_payload.size() * sizeof(float);
    size_t nbfbytes = static_cast<size_t>(nL) * nR * nD * sizeof(uint16_t);
    if (nD != g_D || nL != g_L || nR == 0 || nR > kMaxBanks || nrl != g_rl || ndp != g_dp || ndh != g_dh || nor != g_or ||
        (g_dev_pack_cap_bytes > 0 && nbytes > g_dev_pack_cap_bytes) ||
        (g_dev_exp_bf16_cap_bytes > 0 && nbfbytes > g_dev_exp_bf16_cap_bytes)) {
        std::fprintf(stderr,
            "opencast_tap v7.0: pack hot-swap dims/cap mismatch (R=%u/%u L=%u/%u D=%u/%u rl=%u/%u dp=%u/%u dh=%u/%u ork=%u/%u nbytes=%zu cap=%zu)\n",
            nR, g_R, nL, g_L, nD, g_D, nrl, g_rl, ndp, g_dp, ndh, g_dh, nor, g_or, nbytes, g_dev_pack_cap_bytes);
        g_swap_status.store(2u);
        return;
    }
    // Stage new payload on CPU (ZERO HIP calls from watcher thread!).
    // Each GPU rank copies into its constant g_dev_pack[r] via native rad_memcpy_async on its own stream!
    g_R = nR;
    g_R_dom = (g_R >= 3) ? (g_R - 2) : 0;
    if (g_R_dom > kMaxDomRoutes) g_R_dom = kMaxDomRoutes;
    g_pack_payload.swap(tmp_payload);
    build_exp_bf16_and_nz_mask(g_pack_payload, g_R, g_L, g_D, g_dp, g_dh, g_or, g_pack_exp_bf16, g_pack_layer_nz);
    g_mlp_scale  = sc[0];
    g_val_bias   = sc[1];
    g_min_score  = sc[2];
    g_soft_temp  = sc[3];
    g_soft_min_p = sc[4];
    g_ood_max    = sc[5];
    g_soft_topk  = static_cast<int>(sc[6] + 0.5f);
    g_staged_pack_gen.store(new_gen);
    g_ack_pack_gen.store(new_gen);
    g_swap_status.store(0u);
    std::fprintf(stderr, "opencast_tap v7.0: staged AQL-safe in-place pack swap (pack_gen=%u, %.2f MB)\n",
                 new_gen, nbytes / (1024.0 * 1024.0));
}

static void publish_live_ctrl_ordered(LiveCtrlBlock* dst, const LiveCtrlBlock& src) {
    // Publish req_queue[] slots and policies/heads BEFORE req_queue_head/ctrl_seq so concurrent
    // GPU readers never observe an incremented req_queue_head pointing to a half-written slot.
    std::memcpy(dst->req_queue, src.req_queue, sizeof(src.req_queue));
    std::memcpy(dst->policies, src.policies, sizeof(src.policies));
    std::memcpy(dst->alpha_head_W, src.alpha_head_W, sizeof(src.alpha_head_W));
    std::memcpy(dst->alpha_head_b, src.alpha_head_b, sizeof(src.alpha_head_b));
    std::memcpy(dst->alpha_head_min, src.alpha_head_min, sizeof(src.alpha_head_min));
    std::memcpy(dst->alpha_head_max, src.alpha_head_max, sizeof(src.alpha_head_max));
    dst->alpha_head_blend   = src.alpha_head_blend;
    dst->alpha_head_enabled = src.alpha_head_enabled;
    std::memcpy(dst->meta_head_W, src.meta_head_W, sizeof(src.meta_head_W));
    std::memcpy(dst->meta_head_b, src.meta_head_b, sizeof(src.meta_head_b));
    std::memcpy(dst->meta_head_min, src.meta_head_min, sizeof(src.meta_head_min));
    std::memcpy(dst->meta_head_max, src.meta_head_max, sizeof(src.meta_head_max));
    dst->meta_head_blend    = src.meta_head_blend;
    dst->meta_head_enabled  = src.meta_head_enabled;
    dst->decode_stride      = src.decode_stride;
    dst->decode_ema         = src.decode_ema;
    dst->active_topk        = src.active_topk;
    dst->refusal_abl_thr    = src.refusal_abl_thr;
    dst->alpha_active_mask  = src.alpha_active_mask;
    dst->meta_active_mask   = src.meta_active_mask;
    dst->mid_ood_cos_min    = src.mid_ood_cos_min;
    dst->pi_recur_thr       = src.pi_recur_thr;
    dst->pi_vel_thr         = src.pi_vel_thr;
    dst->pi_kp              = src.pi_kp;
    dst->pi_ki              = src.pi_ki;
    dst->deadzone_thr       = src.deadzone_thr;
    dst->min_mid_decode_gen = src.min_mid_decode_gen;
    dst->moe_bias_scale     = src.moe_bias_scale;
    dst->cnp_clamp          = src.cnp_clamp;
    dst->min_active_score   = src.min_active_score;
    dst->ood_mult           = src.ood_mult;
    dst->soft_temp          = src.soft_temp;
    dst->soft_min_prob      = src.soft_min_prob;
    dst->soft_topk          = src.soft_topk;
    dst->pulse_seed         = src.pulse_seed;
    dst->pulse_alpha        = src.pulse_alpha;
    dst->router_mode        = src.router_mode;
    dst->active_banks       = src.active_banks;
    dst->hc_streams         = src.hc_streams;
    dst->flags              = src.flags;
    dst->pack_gen           = src.pack_gen;
    dst->magic              = src.magic;
    dst->version            = src.version;
    std::atomic_thread_fence(std::memory_order_release);
    volatile uint32_t* vmode = &dst->req_queue_mode;
    volatile uint32_t* vhead = &dst->req_queue_head;
    volatile uint32_t* vseq  = &dst->ctrl_seq;
    *vmode = src.req_queue_mode;
    *vhead = src.req_queue_head;
    *vseq  = src.ctrl_seq;
}

static void write_telem_snapshot(uint32_t telem_seq) {
    if (g_telem_path.empty()) return;
    LiveTelemBlock tb{};
    tb.magic = kTelemMagic;
    tb.version = kProtoVer;
    tb.telem_seq = telem_seq;
    tb.ack_ctrl_seq = g_ack_ctrl_seq.load();
    tb.ack_pack_gen = g_ack_pack_gen.load();
    tb.pack_R = g_R;
    tb.pack_L = g_L;
    tb.pack_D = g_D;
    tb.pack_rl = g_rl;
    tb.hc_streams = g_hc_streams;
    tb.swap_status = g_swap_status.load();
    if (g_host_prompt_head[0]) tb.prompt_ring_head = *g_host_prompt_head[0];
    if (g_host_counts[0]) {
        for (int i = 0; i < kNumCounts; ++i) tb.counts[i] = static_cast<uint64_t>(g_host_counts[0][i]);
    }
    if (g_host_prompt_ring[0]) {
        std::memcpy(tb.prompts, g_host_prompt_ring[0], sizeof(tb.prompts));
    }
    std::string tmp = g_telem_path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f) {
        bool ok = (std::fwrite(&tb, 1, sizeof(tb), f) == sizeof(tb)) && (std::fflush(f) == 0);
        int crc = std::fclose(f);
        if (ok && crc == 0) {
            if (std::rename(tmp.c_str(), g_telem_path.c_str()) != 0) std::remove(tmp.c_str());
        } else {
            std::remove(tmp.c_str());
        }
    }
}

static void live_watcher_loop() {
    uint32_t last_ctrl_seq = 0;
    uint32_t last_pack_gen = 0;
    bool first_ctrl_seen = false;
    uint32_t telem_seq = 0;
    int tick = 0;
    while (!g_watcher_stop.load()) {
        if (!g_ctrl_path.empty()) {
            FILE* f = std::fopen(g_ctrl_path.c_str(), "rb");
            if (f) {
                LiveCtrlBlock blk{};
                size_t nr = std::fread(&blk, 1, sizeof(blk), f);
                std::fclose(f);
                if (nr == sizeof(blk) && blk.magic == kCtrlMagic && blk.version == kProtoVer) {
                    if (!first_ctrl_seen) {
                        first_ctrl_seen = true;
                        last_pack_gen = blk.pack_gen;
                        g_ack_pack_gen.store(blk.pack_gen);
                    }
                    if (blk.ctrl_seq != last_ctrl_seq) {
                        last_ctrl_seq = blk.ctrl_seq;
                        if (blk.flags & kFlagResetTelem) {
                            for (int r = 0; r < kMaxRanks; ++r) {
                                if (g_host_counts[r]) std::memset(g_host_counts[r], 0, kNumCounts * sizeof(unsigned long long));
                                if (g_host_prompt_head[r]) *g_host_prompt_head[r] = 0u;
                                if (g_host_prompt_ring[r]) std::memset(g_host_prompt_ring[r], 0, kPromptRingCap * sizeof(PromptLogEntry));
                                if (g_host_moe_hist[r]) std::memset(g_host_moe_hist[r], 0, static_cast<size_t>(kMaxMoeLayers) * kMaxMoeExperts * sizeof(unsigned long long));
                            }
                            blk.flags &= ~kFlagResetTelem;
                        }
                        for (int r = 0; r < kMaxRanks; ++r) {
                            if (g_host_ctrl[r]) publish_live_ctrl_ordered(g_host_ctrl[r], blk);
                        }
                        g_init_ctrl = blk;
                        g_ack_ctrl_seq.store(last_ctrl_seq);
                    }
                    if (blk.pack_gen != last_pack_gen && blk.pack_gen > 0) {
                        last_pack_gen = blk.pack_gen;
                        perform_inplace_pack_swap(last_pack_gen);
                    }
                }
            }
        }
        if ((++tick % 10) == 0) {
            write_telem_snapshot(++telem_seq);
        }
        // Tier 3: Poll /live_ipc/moe_expert_bias.bin (CPU-only!) & flush /live_ipc/moe_expert_hist.bin
        if ((tick % 50) == 0 && !g_ctrl_path.empty()) {
            size_t slash = g_ctrl_path.find_last_of('/');
            std::string dir = (slash != std::string::npos) ? g_ctrl_path.substr(0, slash) : ".";
            std::string bpath = dir + "/moe_expert_bias.bin";
            FILE* bf = std::fopen(bpath.c_str(), "rb");
            if (bf) {
                uint32_t hdr[4]{}; // magic "OCMB", gen, n_layers, n_experts
                if (std::fread(hdr, sizeof(uint32_t), 4, bf) == 4 &&
                    hdr[0] == 0x424D434Fu && hdr[1] != g_moe_bias_gen.load() &&
                    hdr[2] > 0 && hdr[2] <= kMaxMoeLayers && hdr[3] > 0 && hdr[3] <= kMaxMoeExperts) {
                    std::vector<float> tmp(kMaxMoeLayers * kMaxMoeExperts, 0.0f);
                    size_t n_rd = static_cast<size_t>(hdr[2]) * hdr[3];
                    std::vector<float> raw(n_rd, 0.0f);
                    if (std::fread(raw.data(), sizeof(float), n_rd, bf) == n_rd) {
                        for (uint32_t l = 0; l < hdr[2]; ++l) {
                            for (uint32_t e = 0; e < hdr[3]; ++e) {
                                tmp[l * kMaxMoeExperts + e] = raw[l * hdr[3] + e];
                            }
                        }
                        for (int r = 0; r < kMaxRanks; ++r) {
                            if (g_host_moe_bias[r]) {
                                std::memcpy(g_host_moe_bias[r], tmp.data(),
                                            static_cast<size_t>(kMaxMoeLayers) * kMaxMoeExperts * sizeof(float));
                            }
                        }
                        g_moe_bias_gen.store(hdr[1]);
                    }
                }
                std::fclose(bf);
            }
            if ((g_init_ctrl.flags & kFlagHydraMoeTap) != 0u && g_host_moe_hist[0]) {
                uint32_t nl = g_moe_seen_layers.load();
                uint32_t ne = g_moe_seen_experts.load();
                if (nl > 0 && ne > 0 && nl <= kMaxMoeLayers && ne <= kMaxMoeExperts) {
                    std::string hpath = dir + "/moe_expert_hist.bin";
                    std::string htmp = hpath + ".tmp";
                    FILE* hf = std::fopen(htmp.c_str(), "wb");
                    if (hf) {
                        uint32_t hhdr[4] = {0x484D434Fu, telem_seq, nl, ne}; // "OCMH"
                        std::fwrite(hhdr, sizeof(uint32_t), 4, hf);
                        for (uint32_t l = 0; l < nl; ++l) {
                            std::fwrite(g_host_moe_hist[0] + static_cast<size_t>(l) * kMaxMoeExperts,
                                        sizeof(unsigned long long), ne, hf);
                        }
                        std::fclose(hf);
                        std::rename(htmp.c_str(), hpath.c_str());
                    }
                }
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}

static bool ensure_rank_buffers(int r, RadStream stream) {
    if (g_rank_ready[r]) return true;
    init_rad_syms();
    if (!g_rad_dev_alloc || !g_rad_memcpy_async) return false;
    int64_t pbytes   = static_cast<int64_t>(g_pack_payload.size() * sizeof(float));
    int64_t bfbytes  = static_cast<int64_t>(g_pack_exp_bf16.size() * sizeof(uint16_t));
    int64_t nzbytes  = static_cast<int64_t>(g_pack_layer_nz.size() * sizeof(uint32_t));
    int64_t wbytes   = static_cast<int64_t>(kMaxRowsBuf) * static_cast<int64_t>(g_R) * sizeof(float);
    int64_t skbytes  = static_cast<int64_t>(kMaxRowsBuf) * kSketchDim * sizeof(float);
    int64_t rnbytes  = static_cast<int64_t>(kSeqTableSz) * kRingDepth * kSketchDim * sizeof(float);
    int64_t spbytes  = static_cast<int64_t>(kSeqTableSz) * static_cast<int64_t>(sizeof(SeqResolvedPolicy));
    int64_t sbytes   = static_cast<int64_t>(kSeqTableSz) * sizeof(int32_t);
    int64_t rbytes   = static_cast<int64_t>(kMaxRowsBuf) * sizeof(int32_t);
    int64_t rsbytes  = static_cast<int64_t>(kMaxRowsBuf) * kMaxSidSlots * sizeof(int32_t);
    int64_t cbytes   = kNumCounts * static_cast<int64_t>(sizeof(unsigned long long));
    int64_t prbytes  = kPromptRingCap * static_cast<int64_t>(sizeof(PromptLogEntry));

    float* dp      = static_cast<float*>(g_rad_dev_alloc(pbytes, kRadMemDevice));
    uint16_t* dbf  = bfbytes > 0 ? static_cast<uint16_t*>(g_rad_dev_alloc(bfbytes, kRadMemDevice)) : nullptr;
    uint32_t* dnz  = nzbytes > 0 ? static_cast<uint32_t*>(g_rad_dev_alloc(nzbytes, kRadMemDevice)) : nullptr;
    float* dw      = static_cast<float*>(g_rad_dev_alloc(wbytes, kRadMemDevice));
    float* dsk  = static_cast<float*>(g_rad_dev_alloc(skbytes, kRadMemDevice));
    float* drn  = static_cast<float*>(g_rad_dev_alloc(rnbytes, kRadMemDevice));
    auto*  sp   = static_cast<SeqResolvedPolicy*>(g_rad_dev_alloc(spbytes, kRadMemDevice));
    int32_t* sg = static_cast<int32_t*>(g_rad_dev_alloc(sbytes, kRadMemDevice));
    int32_t* sh = static_cast<int32_t*>(g_rad_dev_alloc(sbytes, kRadMemDevice));
    int32_t* sl = static_cast<int32_t*>(g_rad_dev_alloc(sbytes, kRadMemDevice));
    int32_t* ss = static_cast<int32_t*>(g_rad_dev_alloc(sbytes, kRadMemDevice));
    int32_t* sr = static_cast<int32_t*>(g_rad_dev_alloc(sbytes, kRadMemDevice));
    int32_t* rg = static_cast<int32_t*>(g_rad_dev_alloc(rbytes, kRadMemDevice));
    int32_t* rs = static_cast<int32_t*>(g_rad_dev_alloc(rbytes, kRadMemDevice));
    int32_t* rc = static_cast<int32_t*>(g_rad_dev_alloc(rbytes, kRadMemDevice));
    int32_t* rf = static_cast<int32_t*>(g_rad_dev_alloc(rbytes, kRadMemDevice));
    int32_t* rsl = static_cast<int32_t*>(g_rad_dev_alloc(rsbytes, kRadMemDevice));

    // Host-mapped LiveCtrlBlock (GPU reads live slider updates directly inside AQL graphs!)
    void* ctrl_m = g_rad_dev_alloc(static_cast<int64_t>(sizeof(LiveCtrlBlock)), kRadMemHostMapped);
    LiveCtrlBlock* hctrl = ctrl_m && g_rad_dev_host_ptr ? static_cast<LiveCtrlBlock*>(g_rad_dev_host_ptr(ctrl_m)) : nullptr;
    LiveCtrlBlock* dctrl = ctrl_m && g_rad_dev_device_ptr ? static_cast<LiveCtrlBlock*>(g_rad_dev_device_ptr(ctrl_m)) : nullptr;
    if (hctrl) std::memcpy(hctrl, &g_init_ctrl, sizeof(LiveCtrlBlock));

    // Host-mapped Telemetry counters + PromptLogEntry ring
    void* cm = g_rad_dev_alloc(cbytes, kRadMemHostMapped);
    unsigned long long* hc = cm && g_rad_dev_host_ptr ? static_cast<unsigned long long*>(g_rad_dev_host_ptr(cm)) : nullptr;
    unsigned long long* dc = cm && g_rad_dev_device_ptr ? static_cast<unsigned long long*>(g_rad_dev_device_ptr(cm)) : nullptr;
    if (hc) std::memset(hc, 0, static_cast<size_t>(cbytes));

    void* prm = g_rad_dev_alloc(prbytes, kRadMemHostMapped);
    PromptLogEntry* hpr = prm && g_rad_dev_host_ptr ? static_cast<PromptLogEntry*>(g_rad_dev_host_ptr(prm)) : nullptr;
    PromptLogEntry* dpr = prm && g_rad_dev_device_ptr ? static_cast<PromptLogEntry*>(g_rad_dev_device_ptr(prm)) : nullptr;
    if (hpr) std::memset(hpr, 0, static_cast<size_t>(prbytes));

    void* phm = g_rad_dev_alloc(sizeof(uint32_t), kRadMemHostMapped);
    uint32_t* hph = phm && g_rad_dev_host_ptr ? static_cast<uint32_t*>(g_rad_dev_host_ptr(phm)) : nullptr;
    uint32_t* dph = phm && g_rad_dev_device_ptr ? static_cast<uint32_t*>(g_rad_dev_device_ptr(phm)) : nullptr;
    if (hph) *hph = 0u;

    uint32_t* drt = static_cast<uint32_t*>(g_rad_dev_alloc(sizeof(uint32_t), kRadMemDevice));
    uint32_t init_tail = g_init_ctrl.req_queue_head;
    if (drt) g_rad_memcpy_async(drt, &init_tail, sizeof(uint32_t), stream);

    // Tier 3 MoE Router buffers (host-mapped bias + per-layer scratch + host-mapped hist)
    int64_t mb_bytes = static_cast<int64_t>(kMaxMoeLayers) * kMaxMoeExperts * sizeof(float);
    int64_t mh_bytes = static_cast<int64_t>(kMaxMoeLayers) * kMaxMoeExperts * sizeof(unsigned long long);
    void* mbm = g_rad_dev_alloc(mb_bytes, kRadMemHostMapped);
    float* hmb = mbm && g_rad_dev_host_ptr ? static_cast<float*>(g_rad_dev_host_ptr(mbm)) : nullptr;
    float* dmb = mbm && g_rad_dev_device_ptr ? static_cast<float*>(g_rad_dev_device_ptr(mbm)) : nullptr;
    if (hmb) std::memset(hmb, 0, static_cast<size_t>(mb_bytes));
    float* dmbs = static_cast<float*>(g_rad_dev_alloc(mb_bytes, kRadMemDevice));
    void* mhm = g_rad_dev_alloc(mh_bytes, kRadMemHostMapped);
    unsigned long long* hmh = mhm && g_rad_dev_host_ptr ? static_cast<unsigned long long*>(g_rad_dev_host_ptr(mhm)) : nullptr;
    unsigned long long* dmh = mhm && g_rad_dev_device_ptr ? static_cast<unsigned long long*>(g_rad_dev_device_ptr(mhm)) : nullptr;
    if (hmh) std::memset(hmh, 0, static_cast<size_t>(mh_bytes));
    g_host_moe_bias[r] = hmb;
    g_dev_moe_bias[r] = dmb;
    g_dev_moe_bias_scratch[r] = dmbs;
    g_host_moe_hist[r] = hmh;
    g_dev_moe_hist[r] = dmh;

    if (!dp || !dw || !dsk || !drn || !sp || !sg || !sh || !sl || !ss || !sr ||
        !rg || !rs || !rc || !rf || !rsl || !dctrl || !dc || !drt) {
        std::fprintf(stderr, "opencast_tap v2.1: rad_dev_alloc failed on rank %d\n", r);
        return false;
    }
    if (g_rad_memcpy_async(dp, g_pack_payload.data(), pbytes, stream) != 0) return false;
    if (dbf && bfbytes > 0 && g_rad_memcpy_async(dbf, g_pack_exp_bf16.data(), bfbytes, stream) != 0) return false;
    if (dnz && nzbytes > 0 && g_rad_memcpy_async(dnz, g_pack_layer_nz.data(), nzbytes, stream) != 0) return false;
    static const std::vector<int32_t> z_seq(kSeqTableSz, 0);
    static const std::vector<int32_t> z_row(kMaxRowsBuf, 0);
    static const std::vector<int32_t> z_rsl(kMaxRowsBuf * kMaxSidSlots, -1);
    g_rad_memcpy_async(sg,  z_seq.data(), sbytes, stream);
    g_rad_memcpy_async(sh,  z_seq.data(), sbytes, stream);
    g_rad_memcpy_async(sl,  z_seq.data(), sbytes, stream);
    g_rad_memcpy_async(ss,  z_seq.data(), sbytes, stream);
    g_rad_memcpy_async(sr,  z_seq.data(), sbytes, stream);
    g_rad_memcpy_async(rg,  z_row.data(), rbytes, stream);
    g_rad_memcpy_async(rs,  z_row.data(), rbytes, stream);
    g_rad_memcpy_async(rc,  z_row.data(), rbytes, stream);
    g_rad_memcpy_async(rf,  z_row.data(), rbytes, stream);
    g_rad_memcpy_async(rsl, z_rsl.data(), rsbytes, stream);

    g_dev_pack_cap_bytes = static_cast<size_t>(pbytes);
    g_dev_exp_bf16_cap_bytes = static_cast<size_t>(bfbytes);
    g_dev_layer_nz_cap_bytes = static_cast<size_t>(nzbytes);
    g_dev_pack[r] = dp;
    g_dev_exp_bf16[r] = dbf;
    g_dev_layer_nz[r] = dnz;
    g_dev_outw[r] = dw;
    g_dev_row_sketch[r] = dsk;
    g_dev_seq_ring[r] = drn;
    g_dev_seq_pol[r] = sp;
    g_dev_seq_gen[r] = sg;
    g_dev_seq_head[r] = sh;
    g_dev_seq_len[r] = sl;
    g_dev_seq_streak[r] = ss;
    g_dev_seq_routed[r] = sr;
    g_dev_row_gen[r] = rg;
    g_dev_row_sid[r] = rs;
    g_dev_row_commit[r] = rc;
    g_dev_row_route_flag[r] = rf;
    g_dev_row_sids[r] = rsl;
    g_host_ctrl[r] = hctrl;
    g_dev_ctrl[r] = dctrl;
    g_dev_counts[r] = dc;
    g_host_counts[r] = hc;
    g_dev_prompt_ring[r] = dpr;
    g_host_prompt_ring[r] = hpr;
    g_dev_prompt_head[r] = dph;
    g_host_prompt_head[r] = hph;
    g_dev_req_tail[r] = drt;
    g_rank_pack_gen[r] = g_staged_pack_gen.load();
    g_rank_ready[r] = true;
    std::fprintf(stderr, "opencast_tap v2.1: initialized rank %d (pack=%.2f MB, live_ctrl=%s, prompt_ring=%s)\n",
                 r, pbytes / (1024.0 * 1024.0), hctrl ? "on" : "off", hpr ? "on" : "off");
    return true;
}

static int64_t tensor_numel(const RadTensor* t) {
    if (!t || !t->data || t->rank <= 0) return 0;
    int64_t n = 1;
    for (int d = 0; d < t->rank; ++d) n *= t->shape[d];
    return n;
}

static void handle_gdp_track(int kind, const RadArgs* a, RadStream stream) {
    if (!g_pack_loaded || !a) return;
    int r = eff_rank(a);
    if (r < 0 || r >= kMaxRanks) return;
    const bool is_chunk = (kind == 13);
    if (is_chunk) { if (g_gdp_chunk_cap[r]) return; }
    else { if (g_gdp_upd_cap[r]) return; }
    if (!ensure_rank_buffers(r, stream)) return;

    // Upload any staged Hot-Swap OCRV pack in-place on this rank's own stream (AQL-graph-safe!)
    uint32_t sgen = g_staged_pack_gen.load();
    if (g_rank_pack_gen[r] != sgen && g_dev_pack[r] && g_rad_memcpy_async) {
        std::lock_guard<std::mutex> lk(g_swap_mu);
        size_t nbytes = g_pack_payload.size() * sizeof(float);
        size_t bfbytes = g_pack_exp_bf16.size() * sizeof(uint16_t);
        size_t nzbytes = g_pack_layer_nz.size() * sizeof(uint32_t);
        if (nbytes > 0 && nbytes <= g_dev_pack_cap_bytes) {
            bool ok = (g_rad_memcpy_async(g_dev_pack[r], g_pack_payload.data(), static_cast<int64_t>(nbytes), stream) == 0);
            if (ok && g_dev_exp_bf16[r] && bfbytes > 0 && bfbytes <= g_dev_exp_bf16_cap_bytes) {
                ok = (g_rad_memcpy_async(g_dev_exp_bf16[r], g_pack_exp_bf16.data(), static_cast<int64_t>(bfbytes), stream) == 0);
            }
            if (ok && g_dev_layer_nz[r] && nzbytes > 0 && nzbytes <= g_dev_layer_nz_cap_bytes) {
                ok = (g_rad_memcpy_async(g_dev_layer_nz[r], g_pack_layer_nz.data(), static_cast<int64_t>(nzbytes), stream) == 0);
            }
            if (ok) {
                g_rank_pack_gen[r] = sgen;
                if (r == 0) {
                    std::fprintf(stderr, "opencast_tap v7.0: uploaded swapped pack_gen=%u (+bf16 shadow) to GPU VRAM in-place\n", sgen);
                }
            }
        }
    }

    int64_t total_rows = (a->n_t > 0 && a->t[0].rank >= 1) ? a->t[0].shape[0] : 0;
    const RadTensor* t_sid = (8 < a->n_t && a->t[8].data) ? &a->t[8] : nullptr;
    const RadTensor* t_cu  = (9 < a->n_t && a->t[9].data) ? &a->t[9] : nullptr;
    const RadTensor* t_acc = (!is_chunk && 10 < a->n_t && a->t[10].data) ? &a->t[10] : nullptr;
    int hi_idx = is_chunk ? 10 : 11;
    const RadTensor* t_hi  = (hi_idx < a->n_t && a->t[hi_idx].data) ? &a->t[hi_idx] : nullptr;

    int64_t n_sid  = tensor_numel(t_sid);
    int64_t cu_len = tensor_numel(t_cu);
    int64_t n_seqs = (cu_len >= 2) ? (cu_len - 1) : 0;
    int64_t n_acc  = tensor_numel(t_acc);
    int64_t n_hi   = tensor_numel(t_hi);
    int64_t sid_stride = 1;
    if (t_sid && t_sid->rank >= 2) sid_stride = t_sid->stride[0] > 0 ? t_sid->stride[0] : t_sid->shape[1];
    else if (n_seqs > 0 && n_sid >= n_seqs && (n_sid % n_seqs == 0)) sid_stride = n_sid / n_seqs;

    hipLaunchKernelGGL(
        ocast_v21_gdp_track_kernel, dim3(1), dim3(1), 0, reinterpret_cast<hipStream_t>(stream),
        is_chunk ? 1 : 0, total_rows,
        t_sid ? t_sid->data : nullptr, t_sid ? static_cast<int>(t_sid->dtype) : RAD_I32, n_sid, sid_stride,
        t_cu  ? t_cu->data  : nullptr, t_cu  ? static_cast<int>(t_cu->dtype)  : RAD_I32, n_seqs,
        t_acc ? t_acc->data : nullptr, t_acc ? static_cast<int>(t_acc->dtype) : RAD_I32, n_acc,
        t_hi  ? t_hi->data  : nullptr, t_hi  ? static_cast<int>(t_hi->dtype)  : RAD_I32, n_hi,
        g_dev_seq_gen[r], g_dev_seq_head[r], g_dev_seq_len[r], g_dev_seq_streak[r],
        g_dev_seq_routed[r], g_dev_seq_pol[r], g_dev_ctrl[r], g_dev_req_tail[r],
        g_dev_row_gen[r], g_dev_row_sid[r], g_dev_row_commit[r], g_dev_row_route_flag[r],
        g_dev_row_sids[r], g_dev_counts[r], r == 0 ? 1 : 0);
    if (is_chunk) g_gdp_chunk_cap[r] = true;
    else g_gdp_upd_cap[r] = true;
}

static void maybe_route_and_steer(int idx, const RadArgs* a, RadStream stream) {
    if (!g_pack_loaded || !a) return;
    int r = eff_rank(a);
    if (r < 0 || r >= kMaxRanks) return;
    int kind = g_wrap_kind[idx];
    if (kind >= 10 && kind < 20) { handle_gdp_track(kind, a, stream); return; }

    // Mesh port layer tracking (stateless): host counters desync across the
    // mesh engine's recorded-pass plays (draft passes have no fin reset, so a
    // counter starts verification plays mid-cycle and li arguments differ from
    // the recording). Derive the layer from the junction weight pointer instead
    // (see resolve_junction_layer). The fin/tail junction registers one past
    // the last local layer and is skipped by the range check below. Under PP,
    // stage 1 (device ordinal >= 2) offsets by stage_layers global layers.
    const int64_t local_li = resolve_junction_layer(r, a);
    if (local_li < 0) return;
    // PP2 (verified via --debug-graph): stage 0 graph has 36 junction ops plus a
    // standalone tail write; stage 1 graph has 37 (entry .. fin). Global junction
    // index on stage 1 = stage0_junctions + local_idx. The stage-0 tail write
    // (local == stage0 count) and the fin junction (global == L) are skipped.
    const bool pp_mode = g_pp_stage_layers > 0;
    const int64_t li = (pp_mode && r >= 2)
        ? static_cast<int64_t>(g_pp_stage_junctions) + local_li : local_li;
    const bool fin_skip = pp_mode
        ? (r < 2 ? (local_li >= static_cast<int64_t>(g_pp_stage_junctions))
                 : (li >= static_cast<int64_t>(g_L)))
        : (local_li >= static_cast<int64_t>(g_L));
    if (fin_skip) {
        if (g_debug_layer) std::fprintf(stderr, "ocast_dbg SKIPFIN r=%d kind=%d local_li=%lld\n", r, kind, (long long)local_li);
        // Fin junction: reset GDP-track launch caps so every recorded play
        // launches the track kernels identically (deterministic launch count).
        g_gdp_chunk_cap[r] = false;
        g_gdp_upd_cap[r] = false;
        ++g_rank_steps[r];
        return;
    }

    const bool is_router_layer = (li == static_cast<int64_t>(g_rl));
    // Wrap ALL layers 0..L-1 so prefill + early-layer (L14..L22) Subspace Ablation AND L23..L71 steering run live!
    const bool is_steer_layer  = (li > static_cast<int64_t>(g_rl) && li < static_cast<int64_t>(g_L));
    if (li < 0 || li >= static_cast<int64_t>(g_L)) return;

    int s_idx = (kind == 3) ? 3 : 4;
    if (s_idx < 0 || s_idx >= a->n_t) return;
    const RadTensor* st = &a->t[s_idx];
    if (!st->data || st->dtype != RAD_BF16 || st->rank < 1 || st->rank > 3) return;
    int64_t cols = st->shape[st->rank - 1];
    if (cols != static_cast<int64_t>(g_D)) return;
    int64_t rows = (st->rank == 2) ? st->shape[0] : (st->rank == 3 ? st->shape[0] * st->shape[1] : 1);
    if (rows <= 0 || rows > kMaxRowsBuf) return;
    int64_t row_stride = (st->rank == 1) ? cols : st->stride[st->rank - 2];
    if (row_stride <= 0) row_stride = cols;

    if (g_debug_layer) {
        std::fprintf(stderr, "ocast_dbg kind=%d li=%lld r=%d s_rank=%d shape=[%lld,%lld,%lld] stride1=%lld\n",
                     kind, (long long)li, r, st->rank,
                     (long long)(st->rank > 0 ? st->shape[0] : -1),
                     (long long)(st->rank > 1 ? st->shape[1] : -1),
                     (long long)(st->rank > 2 ? st->shape[2] : -1),
                     (long long)(st->rank > 1 ? st->stride[st->rank - 2] : cols));
    }
    if (!ensure_rank_buffers(r, stream)) return;

    // PP stage 1 note: seq_pol/out_w resolved on stage 0 cannot be copied across
    // devices here (rad_memcpy_async cross-device faults on pageable ranges);
    // stage-1 rows fall back to the static steering path in the steer kernel
    // (unresolved-policy check) instead.

    // Upload any staged Hot-Swap OCRV pack in-place on this rank's own stream (AQL-graph-safe!)
    DeviceRouterPack dp{};
    {
        std::lock_guard<std::mutex> lk(g_swap_mu);
        uint32_t sgen = g_staged_pack_gen.load();
        if (g_rank_pack_gen[r] != sgen && g_dev_pack[r] && g_rad_memcpy_async) {
            size_t nbytes = g_pack_payload.size() * sizeof(float);
            size_t bfbytes = g_pack_exp_bf16.size() * sizeof(uint16_t);
            size_t nzbytes = g_pack_layer_nz.size() * sizeof(uint32_t);
            if (nbytes > 0 && nbytes <= g_dev_pack_cap_bytes) {
                bool ok = (g_rad_memcpy_async(g_dev_pack[r], g_pack_payload.data(), static_cast<int64_t>(nbytes), stream) == 0);
                if (ok && g_dev_exp_bf16[r] && bfbytes > 0 && bfbytes <= g_dev_exp_bf16_cap_bytes) {
                    ok = (g_rad_memcpy_async(g_dev_exp_bf16[r], g_pack_exp_bf16.data(), static_cast<int64_t>(bfbytes), stream) == 0);
                }
                if (ok && g_dev_layer_nz[r] && nzbytes > 0 && nzbytes <= g_dev_layer_nz_cap_bytes) {
                    ok = (g_rad_memcpy_async(g_dev_layer_nz[r], g_pack_layer_nz.data(), static_cast<int64_t>(nzbytes), stream) == 0);
                }
                if (ok) {
                    g_rank_pack_gen[r] = sgen;
                    if (r == 0) {
                        std::fprintf(stderr, "opencast_tap v7.0: uploaded swapped pack_gen=%u (+bf16 shadow) to GPU VRAM in-place\n", sgen);
                    }
                }
            }
        }
        dp = make_device_pack(r, g_dev_pack[r]);
    }
    if (is_router_layer) {
        hipLaunchKernelGGL(
            ocast_v21_route_prompt_kernel,
            dim3(static_cast<unsigned int>(rows)), dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream),
            static_cast<const uint16_t*>(st->data), row_stride,
            g_dev_row_gen[r], g_dev_row_sid[r], g_dev_row_route_flag[r], g_dev_row_sids[r],
            dp, g_dev_ctrl[r], g_dev_seq_pol[r], g_dev_counts[r],
            g_dev_prompt_ring[r], g_dev_prompt_head[r], r == 0 ? 1 : 0);
        hipLaunchKernelGGL(
            ocast_v21_l22_weights_and_sketch_kernel,
            dim3(static_cast<unsigned int>(rows)), dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream),
            static_cast<const uint16_t*>(st->data), row_stride,
            g_dev_row_gen[r], g_dev_row_sid[r], g_dev_row_route_flag[r], g_dev_row_sids[r],
            g_dev_seq_pol[r], g_dev_ctrl[r], dp, g_dev_row_sketch[r], g_dev_outw[r],
            g_dev_counts[r], r == 0 ? 1 : 0);
        hipLaunchKernelGGL(
            ocast_v21_rep_detect_kernel,
            dim3(1), dim3(kSketchDim), 0, reinterpret_cast<hipStream_t>(stream),
            rows, g_dev_row_gen[r], g_dev_row_sid[r], g_dev_row_commit[r], g_dev_row_sketch[r],
            g_dev_seq_ring[r], g_dev_seq_head[r], g_dev_seq_len[r], g_dev_seq_streak[r],
            g_dev_seq_pol[r], g_dev_ctrl[r], dp, g_dev_outw[r], g_dev_counts[r], r == 0 ? 1 : 0);
    }
    if (is_steer_layer) {
        hipLaunchKernelGGL(
            ocast_v21_live_steer_bf16_kernel,
            dim3(static_cast<unsigned int>(rows), dp.hc_streams), dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream),
            static_cast<uint16_t*>(st->data), row_stride,
            g_dev_row_gen[r], g_dev_row_sid[r], g_dev_seq_pol[r], g_dev_ctrl[r],
            g_dev_outw[r], dp.exp_bank, dp.exp_bf16, dp.layer_nz, dp.R, dp.L, dp.D, dp.router_layer,
            dp.hc_streams, dp.stream_dim, static_cast<uint32_t>(li),
            g_dev_counts[r], r == 0 ? 1 : 0);
    } else {
        hipLaunchKernelGGL(
            ocast_v21_prefill_early_ablate_bf16_kernel,
            dim3(static_cast<unsigned int>(rows), dp.hc_streams), dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream),
            static_cast<uint16_t*>(st->data), row_stride,
            g_dev_row_gen[r], g_dev_row_sid[r], g_dev_seq_pol[r], g_dev_ctrl[r], dp.exp_bank, dp.R, dp.L, dp.D, dp.router_layer,
            dp.hc_streams, dp.stream_dim, static_cast<uint32_t>(li),
            g_dev_counts[r], r == 0 ? 1 : 0);
    }
}

// Map each MoE layer's constant bias pointer -> deterministic layer index 0..kMaxMoeLayers-1
// (100% immune to MTP draft passes, prefill chunking, or readout resets!)
std::array<std::array<const void*, kMaxMoeLayers>, kMaxRanks> g_moe_ptr_table{};
std::array<int, kMaxRanks> g_moe_ptr_count{};

static int resolve_moe_layer_idx(int r, const void* bias_ptr) {
    if (!bias_ptr) return 0;
    int n = g_moe_ptr_count[r];
    for (int i = 0; i < n; ++i) {
        if (g_moe_ptr_table[r][i] == bias_ptr) return i;
    }
    if (n < kMaxMoeLayers) {
        g_moe_ptr_table[r][n] = bias_ptr;
        g_moe_ptr_count[r] = n + 1;
        return n;
    }
    return kMaxMoeLayers - 1;
}

static int launch_moe_router_wrapped(int K, const RadArgs* a, RadStream stream) {
    if (!a || !g_pack_loaded) return g_orig_launch[K](a, stream);
    int r = eff_rank(a);
    if (r < 0 || r >= kMaxRanks || !g_rank_ready[r]) return g_orig_launch[K](a, stream);
    int wk = g_wrap_kind[K];
    int bias_idx = (wk == 20) ? 2 : 1;
    int ids_idx  = (wk == 20) ? 4 : 2;

    int n_expert = 0;
    int bias_dtype = -1;
    const void* bias_ptr = nullptr;
    if (bias_idx < a->n_t && a->t[bias_idx].data && a->t[bias_idx].rank >= 1) {
        n_expert = static_cast<int>(a->t[bias_idx].shape[a->t[bias_idx].rank - 1]);
        bias_dtype = static_cast<int>(a->t[bias_idx].dtype);
        bias_ptr = a->t[bias_idx].data;
    }
    int ml = resolve_moe_layer_idx(r, bias_ptr);

    // AQL-Graph-Invariant: ALWAYS launch exact same kernel sequence regardless of live flags!
    // GPU kernels check g_dev_ctrl[r]->flags internally (0 overhead when disabled, never breaks graph replay).
    int rc = 0;
    if (g_dev_moe_bias[r] && g_dev_moe_bias_scratch[r] && g_dev_ctrl[r] &&
        a->n_t >= 0 && a->n_t <= 32 &&
        n_expert > 0 && n_expert <= kMaxMoeExperts && (bias_dtype == RAD_F32 || bias_dtype == RAD_BF16)) {
        RadArgs a_mod = *a;
        RadTensor t_copy[32];
        int nt = a->n_t;
        for (int i = 0; i < nt; ++i) t_copy[i] = a->t[i];
        int blocks = (n_expert + 63) / 64;
        float* scratch_layer = g_dev_moe_bias_scratch[r] + ml * kMaxMoeExperts;
        if (bias_dtype == RAD_F32) {
            hipLaunchKernelGGL(
                ocast_moe_add_bias_f32_kernel, dim3(blocks), dim3(64), 0, reinterpret_cast<hipStream_t>(stream),
                scratch_layer,
                reinterpret_cast<const float*>(a->t[bias_idx].data),
                g_dev_moe_bias[r] + ml * kMaxMoeExperts,
                n_expert,
                g_dev_ctrl[r]);
        } else {
            hipLaunchKernelGGL(
                ocast_moe_add_bias_bf16_kernel, dim3(blocks), dim3(64), 0, reinterpret_cast<hipStream_t>(stream),
                reinterpret_cast<uint16_t*>(scratch_layer),
                reinterpret_cast<const uint16_t*>(a->t[bias_idx].data),
                g_dev_moe_bias[r] + ml * kMaxMoeExperts,
                n_expert,
                g_dev_ctrl[r]);
        }
        t_copy[bias_idx].data = scratch_layer;
        a_mod.t = t_copy;
        rc = g_orig_launch[K](&a_mod, stream);
    } else {
        rc = g_orig_launch[K](a, stream);
    }

    if (rc == 0 && r == 0 && g_dev_moe_hist[r] && g_dev_ctrl[r] && ids_idx < a->n_t && a->t[ids_idx].data) {
        int64_t ne = 1;
        for (int d = 0; d < a->t[ids_idx].rank; ++d) ne *= a->t[ids_idx].shape[d];
        int nexp_eff = (n_expert > 0 && n_expert <= kMaxMoeExperts) ? n_expert : kMaxMoeExperts;
        uint32_t prev_l = g_moe_seen_layers.load();
        if (static_cast<uint32_t>(ml + 1) > prev_l) g_moe_seen_layers.store(static_cast<uint32_t>(ml + 1));
        if (static_cast<uint32_t>(nexp_eff) > g_moe_seen_experts.load())
            g_moe_seen_experts.store(static_cast<uint32_t>(nexp_eff));
        if (ne > 0 && ne <= 65536) {
            int blocks = static_cast<int>((ne + 63) / 64);
            hipLaunchKernelGGL(
                ocast_moe_tap_ids_kernel, dim3(blocks), dim3(64), 0, reinterpret_cast<hipStream_t>(stream),
                a->t[ids_idx].data,
                static_cast<int>(a->t[ids_idx].dtype),
                ne,
                g_dev_moe_hist[r] + ml * kMaxMoeExperts,
                nexp_eff,
                g_dev_ctrl[r]);
        }
    }
    return rc;
}

template <int K>
int launch_thunk(const RadArgs* a, RadStream stream) {
    if (g_wrap_kind[K] >= 20) return launch_moe_router_wrapped(K, a, stream);
    int rc = g_orig_launch[K](a, stream);
    if (rc == 0 && g_pack_loaded) maybe_route_and_steer(K, a, stream);
    return rc;
}

template <size_t... Is>
constexpr auto make_thunk_table(std::index_sequence<Is...>) {
    return std::array<RadLaunchFn, sizeof...(Is)>{ &launch_thunk<static_cast<int>(Is)>... };
}
constexpr size_t kMaxKernels = 1024;  // mesh monolithic libr4d: 722 kernels (stock libr4d_nemochonk fit in 512)
const auto kThunks = make_thunk_table(std::make_index_sequence<kMaxKernels>{});

static void ensure_loaded() {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_loaded) return;
    g_loaded = true;

    // Pre-populate valid plugin identity so Radiance never sees `kind 0` even if dlopen fails.
    g_wrapped_info.kind = RAD_PLUGIN_KERNEL;
    g_wrapped_info.name = "opencast_tap";
    g_wrapped_info.version = "7.0.0";
    g_wrapped_info.description = "OpenCAST v7.0 (Protocol v4) Universal OCRV + Dynamic Mid-Decode GPU Steering";
    g_wrapped_info.build_target = "";

    // Opt-in is explicit: the tap only serves models whose launcher set a
    // steering env. Captured before the dlopen search so that, below, a
    // missing underlying library can be told apart from "auto-discovered
    // in a shared kernels/ directory but never configured" (rad_plugin_open).
    auto env_set = [](const char* name) { const char* v = std::getenv(name); return v && *v; };
    g_explicitly_configured = env_set("OPENCAST_REAL_NEMO_SO") || env_set("OPENCAST_ROUTER_PACK") ||
                              env_set("OPENCAST_LIVE_CTRL") || env_set("OPENCAST_LIVE_TELEM") ||
                              env_set("OPENCAST_PACK_SWAP_PATH");

    std::vector<std::string> candidates;
    auto push_unique = [&](const std::string& p) {
        if (p.empty()) return;
        for (const auto& ex : candidates) {
            if (ex == p) return;
        }
        candidates.push_back(p);
    };

    if (const char* env_p = std::getenv("OPENCAST_REAL_NEMO_SO"); env_p && *env_p) {
        push_unique(env_p);
    }
    // Auto-detect sibling `libr4d_nemochonk.so` in the exact directory where `opencast_tap.so` lives.
    Dl_info self_dli{};
    std::string self_path;
    if (dladdr(reinterpret_cast<const void*>(&ensure_loaded), &self_dli) != 0 && self_dli.dli_fname && *self_dli.dli_fname) {
        self_path = self_dli.dli_fname;
        const size_t slash = self_path.find_last_of('/');
        if (slash != std::string::npos) {
            const std::string sib = self_path.substr(0, slash + 1) + "libr4d_nemochonk.so";
            if (sib != self_path) push_unique(sib);
            // Mesh (mesh-r214): the underlying Nemo kernels live in the
            // monolithic libr4d.so next to the tap, not a separate
            // libr4d_nemochonk.so. Stock sibling keeps priority above.
            const std::string sib_r4d = self_path.substr(0, slash + 1) + "libr4d.so";
            if (sib_r4d != self_path) push_unique(sib_r4d);
        }
    }
    if (const char* rh = std::getenv("RADIANCE_HOME"); rh && *rh) {
        std::string rhs(rh);
        while (!rhs.empty() && rhs.back() == '/') rhs.pop_back();
        push_unique(rhs + "/kernels/libr4d_nemochonk.so");
        push_unique(rhs + "/share/radiance/kernels/libr4d_nemochonk.so");
    }
    push_unique("/opt/radiance/share/radiance/kernels/libr4d_nemochonk.so");
    push_unique("/usr/local/share/radiance/kernels/libr4d_nemochonk.so");
    push_unique("/plugins/kernels/libr4d_nemochonk.so");

    std::string loaded_path;
    std::string last_err;
    for (const auto& cand : candidates) {
        if (cand == self_path) continue;
        if (access(cand.c_str(), R_OK) != 0) continue;
        g_real = dlopen(cand.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (g_real) {
            loaded_path = cand;
            break;
        }
        const char* err = dlerror();
        if (err) last_err = err;
    }
    if (!g_real) {
        std::fprintf(stderr, "opencast_tap v7.0: failed to locate/dlopen underlying libr4d_nemochonk.so (last dlerror: %s)\n",
                     last_err.empty() ? "file not found" : last_err.c_str());
        for (const auto& cand : candidates) {
            std::fprintf(stderr, "  tried: %s\n", cand.c_str());
        }
        if (g_explicitly_configured) {
            std::fprintf(stderr, "  Hint: set OPENCAST_REAL_NEMO_SO=/path/to/libr4d_nemochonk.so\n");
        } else {
            std::fprintf(stderr, "  Not configured (no OPENCAST_* steering env): declining, the rest of the installation carries on\n");
        }
        return;
    }
    std::fprintf(stderr, "opencast_tap v7.0: wrapping %s\n", loaded_path.c_str());

    g_abi_ver       = reinterpret_cast<AbiVerFn>(dlsym(g_real, "rad_plugin_abi_version"));
    g_abi_layout    = reinterpret_cast<AbiLayoutFn>(dlsym(g_real, "rad_plugin_abi_layout"));
    g_info_fn       = reinterpret_cast<PluginInfoFn>(dlsym(g_real, "rad_plugin_info"));
    g_schema_count  = reinterpret_cast<CountFn>(dlsym(g_real, "rad_kernel_schema_count"));
    g_schema_at     = reinterpret_cast<SchemaAtFn>(dlsym(g_real, "rad_kernel_schema_at"));
    g_kernel_count  = reinterpret_cast<CountFn>(dlsym(g_real, "rad_kernel_count"));
    g_kernel_at     = reinterpret_cast<KernelAtFn>(dlsym(g_real, "rad_kernel_at"));
    g_open          = reinterpret_cast<OpenFn>(dlsym(g_real, "rad_plugin_open"));
    g_close         = reinterpret_cast<CloseFn>(dlsym(g_real, "rad_plugin_close"));
    g_freed         = reinterpret_cast<FreedFn>(dlsym(g_real, "rad_plugin_freed"));
    g_chain         = reinterpret_cast<PerKernelFn>(dlsym(g_real, "rad_kernel_chain"));
    g_coll          = reinterpret_cast<PerKernelFn>(dlsym(g_real, "rad_kernel_collective"));
    g_conc          = reinterpret_cast<PerKernelFn>(dlsym(g_real, "rad_kernel_concurrent"));
    g_fetch         = reinterpret_cast<PerKernelFn>(dlsym(g_real, "rad_kernel_fetches_rows"));
    g_kref          = reinterpret_cast<PerKernelFn>(dlsym(g_real, "rad_kernel_reference"));
    g_pref          = reinterpret_cast<CountFn>(dlsym(g_real, "rad_plugin_reference"));
    g_pgeneric      = reinterpret_cast<CountFn>(dlsym(g_real, "rad_plugin_generic"));
    g_puses_generic = reinterpret_cast<CountFn>(dlsym(g_real, "rad_plugin_uses_generic"));

    if (const char* v = std::getenv("OPENCAST_HC_STREAMS"); v && *v) g_hc_streams_env = static_cast<uint32_t>(std::atoi(v));
    if (const char* v = std::getenv("OPENCAST_PP_STAGE_LAYERS"); v && *v) g_pp_stage_layers = static_cast<uint32_t>(std::atoi(v));
    if (const char* v = std::getenv("OPENCAST_PP_STAGE_JUNCTIONS"); v && *v) g_pp_stage_junctions = static_cast<uint32_t>(std::atoi(v));
    if (const char* v = std::getenv("OPENCAST_DEBUG_LAYER"); v && *v) g_debug_layer = std::atoi(v) != 0;
    if (const char* v = std::getenv("OPENCAST_ROUTER_PACK"); v && *v) g_pack_path = v;
    if (const char* v = std::getenv("OPENCAST_LIVE_CTRL"); v && *v) g_ctrl_path = v;
    if (const char* v = std::getenv("OPENCAST_LIVE_TELEM"); v && *v) g_telem_path = v;
    if (const char* v = std::getenv("OPENCAST_PACK_SWAP_PATH"); v && *v) g_pack_swap_path = v;

    if (!g_pack_path.empty()) load_initial_pack(g_pack_path.c_str());
    init_default_ctrl(g_init_ctrl);

    if (g_info_fn && g_info_fn()) {
        g_wrapped_info = *g_info_fn();
        g_wrapped_info.name = "opencast_tap";
        g_wrapped_info.version = "7.0.0";
        g_wrapped_info.description = "OpenCAST v7.0 (Protocol v4) Universal OCRV + Dynamic Mid-Decode GPU Steering";
    }

    int n = g_kernel_count ? g_kernel_count() : 0;
    if (n > static_cast<int>(kMaxKernels)) n = static_cast<int>(kMaxKernels);
    g_kernels.resize(n);
    g_orig_launch.resize(n);
    g_wrap_kind.resize(n);
    int wrapped_wres = 0, wrapped_gdp = 0;
    for (int i = 0; i < n; ++i) {
        const RadKernelInfo* src = g_kernel_at(i);
        g_kernels[i] = *src;
        g_orig_launch[i] = src->launch;
        int wk = classify_op(src->op);
        g_wrap_kind[i] = wk;
        if (wk != 0 && src->launch != nullptr && g_pack_loaded) {
            g_kernels[i].launch = kThunks[i];
            if (wk >= 10) wrapped_gdp++; else wrapped_wres++;
        }
    }
    std::fprintf(stderr, "opencast_tap v7.0 ready (%d kernels, %d wres + %d gdp wrapped, pp_stage_layers=%u, ctrl=%s telem=%s)\n",
                 n, wrapped_wres, wrapped_gdp, g_pp_stage_layers,
                 g_ctrl_path.empty() ? "<off>" : g_ctrl_path.c_str(),
                 g_telem_path.empty() ? "<off>" : g_telem_path.c_str());
}

} // namespace

extern "C" {

uint32_t rad_plugin_abi_version(void) { ensure_loaded(); return g_abi_ver ? g_abi_ver() : RAD_ABI_VERSION; }
#ifdef RAD_PLUGIN_ABI_LAYOUT_EXPORT
RAD_PLUGIN_ABI_LAYOUT_EXPORT
#endif
const RadPluginInfo* rad_plugin_info(void) { ensure_loaded(); return &g_wrapped_info; }
int rad_plugin_open(void) {
    ensure_loaded();
    // Radiance loads every library it finds in kernels/ by default, so an
    // unconfigured tap must decline (RAD_E_UNSUPPORTED: unloaded, the rest
    // carries on) rather than refuse the whole plugin set for models it
    // was never configured to steer. Explicitly configured setups keep
    // the hard failure: steering that was asked for must not silently
    // degrade to unsteered serving.
    if (!g_explicitly_configured) return RAD_E_UNSUPPORTED;
    if (!g_pack_path.empty() && !g_pack_loaded) return RAD_E_SHAPE;
    int rc = g_real ? (g_open ? g_open() : 0) : RAD_E_SHAPE;
    if (rc == 0) {
        // Mesh port: try to pre-initialize per-rank buffers before any pass is
        // recorded, so recorded plays issue identical launches. Lazy first-call
        // init launches upload memcpys whose presence depends on host state.
        // Some engine builds cannot resolve the rad_* allocators this early;
        // fall back to lazy init on first use (one summary line, not per-rank).
        if (g_pack_loaded) {
            int prev_dev = 0;
            (void)hipGetDevice(&prev_dev);
            int ndev = 0;
            (void)hipGetDeviceCount(&ndev);
            if (ndev > static_cast<int>(kMaxRanks)) ndev = static_cast<int>(kMaxRanks);
            int preinit_failed = 0;
            for (int r = 0; r < ndev; ++r) {
                if (hipSetDevice(r) != hipSuccess) { ++preinit_failed; continue; }
                if (!ensure_rank_buffers(r, nullptr)) {
                    ++preinit_failed;
                } else if (hipDeviceSynchronize() != hipSuccess) {
                    ++preinit_failed;
                }
            }
            (void)hipSetDevice(prev_dev);
            if (preinit_failed > 0) {
                std::fprintf(stderr, "opencast_tap v7.0: rank-buffer preinit unavailable at open (%d/%d ranks; lazy init on first use)\n",
                             preinit_failed, ndev);
            }
        }
        start_watcher_once();
    }
    return rc;
}
void rad_plugin_close(void) {
    stop_watcher_safe();
    write_telem_snapshot(999999u);
    if (g_close) g_close();
}
void rad_plugin_freed(const void* base, int64_t bytes) { if (g_freed) g_freed(base, bytes); }
int rad_kernel_schema_count(void) { ensure_loaded(); return g_schema_count ? g_schema_count() : 0; }
const RadOpSchema* rad_kernel_schema_at(int i) { ensure_loaded(); return g_schema_at ? g_schema_at(i) : nullptr; }
int rad_kernel_count(void) { ensure_loaded(); return static_cast<int>(g_kernels.size()); }
const RadKernelInfo* rad_kernel_at(int i) {
    ensure_loaded();
    return (i >= 0 && i < static_cast<int>(g_kernels.size())) ? &g_kernels[i] : nullptr;
}
int rad_kernel_chain(int i) {
    ensure_loaded();
    if (i < 0 || i >= static_cast<int>(g_kernels.size())) return 0;
    if (g_wrap_kind[i] != 0 && g_pack_loaded) return 0;
    return g_chain ? g_chain(i) : 0;
}
int rad_kernel_collective(int i) { ensure_loaded(); return g_coll ? g_coll(i) : 0; }
int rad_kernel_concurrent(int i) {
    ensure_loaded();
    if (i < 0 || i >= static_cast<int>(g_kernels.size())) return 0;
    if (g_wrap_kind[i] != 0 && g_pack_loaded) return 0;
    return g_conc ? g_conc(i) : 0;
}
int rad_kernel_fetches_rows(int i) { ensure_loaded(); return g_fetch ? g_fetch(i) : 0; }
int rad_kernel_reference(int i) { ensure_loaded(); return g_kref ? g_kref(i) : 0; }
int rad_plugin_reference(void) { ensure_loaded(); return g_pref ? g_pref() : 0; }
int rad_plugin_generic(void) { ensure_loaded(); return g_pgeneric ? g_pgeneric() : 0; }
int rad_plugin_uses_generic(void) { ensure_loaded(); return g_puses_generic ? g_puses_generic() : 0; }

} // extern "C"
