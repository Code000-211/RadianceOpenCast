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
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

#include "ocast_dynamic_heads.h"
#include "ocast_seq_tracker.h"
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
// Shared wire layout and sequence-slot constants from ocast::v4.
using namespace ocast::v4;
constexpr int kThreads = 256;
constexpr int kMaxMoeLayers = 128;
constexpr int kMaxMoeExperts = 256;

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

// Layer-22 activation-gated ablation (`kFlagConditionalAbl`).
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
    uint32_t probe_abl_mask,
    float* __restrict__ smem) {
    const int tid = threadIdx.x;
    if (!exp_bank || R == 0u || rl >= L) return 0.0f;
    const uint32_t rlim = (R < kMaxBanks) ? R : static_cast<uint32_t>(kMaxBanks);
    const uint32_t lim_mask = (rlim >= 32u) ? 0xFFFFFFFFu : ((1u << rlim) - 1u);
    // Probe bank 3 (default refusal ABL bank when in range) and any explicitly configured
    // ablation_mask banks; never hardcode bank 16u (guardrail_obedience CNP in 18/22-bank packs).
    const uint32_t mask = (probe_abl_mask | ((rlim > 3u) ? (1u << 3) : 0u)) & lim_mask;
    if (mask == 0u) return 0.0f;
    const size_t layer_stride = static_cast<size_t>(D);
    const size_t exp_stride = static_cast<size_t>(L) * D;
    float best_cos = 0.0f;
    for (uint32_t k = 0u; k < rlim; ++k) {
        if (((mask >> k) & 1u) == 0u) continue;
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

// Tier 3 MoE Router Kernels (AQL-graph-invariant: ALWAYS launched with GPU-side flag check!)
__global__ void ocast_moe_add_bias_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    const float* __restrict__ delta,
    int n_expert,
    const LiveCtrlBlock* __restrict__ ctrl) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n_expert) {
        const bool en = allow_shared_moe_bias(ctrl);
        float sc = en ? ctrl->moe_bias_scale : 0.0f;
        dst[i] = (sc != 0.0f) ? src[i] + sc * delta[i] : src[i];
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
        const bool en = allow_shared_moe_bias(ctrl);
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
    int32_t mixed_row_off,
    int64_t total_rows,
    const void* __restrict__ sid_ptr, int sid_dtype, int64_t n_sid, int64_t sid_stride,
    const void* __restrict__ cu_ptr,  int cu_dtype,  int64_t n_seqs,
    const void* __restrict__ acc_ptr, int acc_dtype, int64_t n_acc,
    const void* __restrict__ hi_ptr,  int hi_dtype,  int64_t n_hi,
    int32_t* __restrict__ seq_gen_tok,
    int32_t* __restrict__ seq_rep_head,
    int32_t* __restrict__ seq_rep_len,
    int32_t* __restrict__ seq_rep_streak,
    float* __restrict__ seq_ring,
    int32_t* __restrict__ seq_routed,
    SeqResolvedPolicy* __restrict__ seq_pol,
    const LiveCtrlBlock* __restrict__ ctrl,
    uint32_t* __restrict__ dev_req_state, // [0] = dev_req_tail, [1] = dev_req_epoch, [2] = dev_last_reset_epoch
    const uint32_t* __restrict__ host_req_reset_seq,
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

    uint32_t* dev_req_tail       = dev_req_state ? (dev_req_state + 0) : nullptr;
    uint32_t* dev_req_epoch      = dev_req_state ? (dev_req_state + 1) : nullptr;
    uint32_t* dev_last_reset_ep  = dev_req_state ? (dev_req_state + 2) : nullptr;
    const uint32_t* host_req_pub_seq = host_req_reset_seq ? (host_req_reset_seq + 2) : nullptr;
    // Odd/even seqlock: pause req_queue reads/claims while host is updating ctrl + reset metadata
    // so GPU never pairs a new reset epoch with stale req_queue/req_queue_head (or vice versa).
    const bool queue_ready = try_sync_req_queue_from_host_reset(
        ctrl, dev_req_tail, host_req_reset_seq, dev_last_reset_ep, host_req_pub_seq);
    const LiveCtrlBlock* queue_ctrl = queue_ready ? ctrl : nullptr;

    int64_t ns = (cu_ptr && n_seqs > 0) ? n_seqs : 1;
    int64_t st = sid_stride > 0 ? sid_stride : 1;
    const int32_t first_cu = (cu_ptr && n_seqs > 0) ? read_int_elem(cu_ptr, cu_dtype, 0) : 0;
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
        resolve_mixed_row_range(is_chunk_op, mixed_row_off, first_cu, total_rows, kMaxRowsBuf, r0, r1);
        if (r1 <= r0) continue;

        int32_t q_len = r1 - r0;
        int64_t sid_off = s * st;
        int32_t raw_slots[kMaxSidSlots];
        int n_raw = 0;
        if (sid_ptr && sid_off < n_sid) {
            for (int64_t j = 0; j < st && j < kMaxSidSlots && (sid_off + j) < n_sid; ++j) {
                raw_slots[n_raw++] = read_int_elem(sid_ptr, sid_dtype, sid_off + j);
            }
        }
        int32_t slots[kMaxSidSlots];
        int n_slots = 0;
        uint32_t sid = 0u;
        resolve_seq_slots(raw_slots, n_raw, static_cast<uint32_t>(s), slots, n_slots, sid);

        int32_t has_init = 1;
        if (hi_ptr && s < n_hi) has_init = read_int_elem(hi_ptr, hi_dtype, s);
        const bool has_active_decode_state =
            (seq_gen_tok[sid] > 0) ||
            (seq_routed[sid] != 0 && ((seq_pol[sid].pin_flags & kPinFlagPrefillFresh) == 0u));
        bool is_prefill = is_prefill_sequence(is_chunk_op, has_init, q_len, has_active_decode_state);
        int32_t rlim = r1 < kMaxRowsBuf ? r1 : kMaxRowsBuf;

        if (is_prefill) {
            const bool claimed_pin = track_prefill_sequence(
                slots, n_slots, sid, has_init,
                seq_gen_tok, seq_rep_head, seq_rep_len, seq_rep_streak,
                seq_routed, seq_pol, queue_ctrl, dev_req_tail, dev_req_epoch,
                host_req_reset_seq, host_req_pub_seq, dev_last_reset_ep);
            if (claimed_pin && do_count) atomicAdd(&counts[29], 1ULL);
            for (int32_t r = r0; r < rlim; ++r) {
                row_gen_tok[r] = 0;
                row_sid[r] = static_cast<int32_t>(sid);
                row_commit_flag[r] = 0;
                row_route_flag[r] = 0;
                for (int j = 0; j < kMaxSidSlots; ++j) {
                    row_sids[static_cast<size_t>(r) * kMaxSidSlots + j] = (j < n_slots) ? slots[j] : -1;
                }
            }
        } else {
            const DecodeTrackResult tr = track_decode_sequence(
                slots, n_slots, sid,
                seq_gen_tok, seq_rep_head, seq_rep_len, seq_rep_streak, seq_ring,
                seq_routed, seq_pol, queue_ctrl, dev_req_tail, dev_req_epoch,
                host_req_reset_seq, host_req_pub_seq, dev_last_reset_ep);
            if (tr.claimed_late && do_count) atomicAdd(&counts[29], 1ULL);
            const bool need_route = tr.need_route;

            int32_t acc = 0;
            if (acc_ptr && s < n_acc) acc = read_int_elem(acc_ptr, acc_dtype, s);
            int32_t adv = (acc > 0 && acc <= 16) ? acc : 1;
            int32_t prev_base = tr.prev_base;
            int32_t base = prev_base + adv;
            for (int u = 0; u < n_slots; ++u) {
                seq_gen_tok[static_cast<uint32_t>(slots[u])] = base;
            }
            bool allow_mid_decode = (!need_route) && ctrl &&
                (ctrl->router_mode == kRouterContinuous || ctrl->router_mode == kRouterHopfieldEnergy) &&
                ((ctrl->flags & kFlagDynamicDecode) != 0u) &&
                (ctrl->decode_stride > 0u) &&
                (ctrl->alpha_head_enabled != 0u || ctrl->meta_head_enabled != 0u ||
                 ctrl->router_mode == kRouterHopfieldEnergy);
            int32_t d_stride = allow_mid_decode ? static_cast<int32_t>(ctrl->decode_stride) : 0;
            bool mid_fired = false;
            for (int32_t r = r0; r < rlim; ++r) {
                int32_t off = r - r0;
                int32_t g = base + off;
                row_gen_tok[r] = g;
                row_sid[r] = static_cast<int32_t>(sid);
                row_commit_flag[r] = row_is_guaranteed_commit(off) ? 1 : 0;
                for (int j = 0; j < kMaxSidSlots; ++j) {
                    row_sids[static_cast<size_t>(r) * kMaxSidSlots + j] = (j < n_slots) ? slots[j] : -1;
                }
                if (need_route && r == r0) {
                    row_route_flag[r] = 1;
                } else if (!mid_fired && should_trigger_mid_decode(allow_mid_decode, prev_base, base, off, d_stride)) {
                    // Race-free, monotonic Mid-Decode trigger strictly on committed r0 (off == 0, g == base).
                    row_route_flag[r] = 2;
                    mid_fired = true;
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
    int32_t* __restrict__ seq_routed,
    SeqResolvedPolicy* __restrict__ seq_pol,
    unsigned long long* __restrict__ counts,
    PromptLogEntry* __restrict__ prompt_ring,
    uint32_t* __restrict__ prompt_ring_head,
    unsigned long long* __restrict__ prompt_slot_busy,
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

    if (static_cast<uint32_t>(tid) < dh && dh <= 128u) {
        const float* w1 = p.mlp_w1 + static_cast<size_t>(tid) * (2 * dp);
        float acc = p.mlp_b1[tid];
        for (uint32_t j = 0; j < dp && j < kProjDim; ++j) acc += p_last[j] * (w1[j] + w1[dp + j]);
        float sig = 1.0f / (1.0f + expf(-fmaxf(-40.0f, fminf(40.0f, acc))));
        u_hid[tid] = acc * sig;
    }
    __syncthreads();

    float l22_ref_cos = 0.0f;
    if (((ctrl->flags & kFlagConditionalAbl) != 0u) && p.R > 3u) {
        uint32_t probe_abl_mask = 0u;
        if (row_sid && seq_pol) {
            const uint32_t psid = static_cast<uint32_t>(row_sid[row]) & kSeqMask;
            const SeqResolvedPolicy& erp = seq_pol[psid];
            if (erp.pin_flags & kPinFlagPinned) {
                probe_abl_mask = erp.ablation_mask;
            } else if (ctrl->router_mode == kRouterManual) {
                probe_abl_mask = ctrl->policies[kRouteManual].ablation_mask;
            } else {
                for (int rr = 0; rr < 5; ++rr) probe_abl_mask |= ctrl->policies[rr].ablation_mask;
            }
            probe_abl_mask &= ~erp.bank_suppress_mask;
        }
        l22_ref_cos = compute_l22_refusal_cos(rptr, p.exp_bank, p.R, p.L, D, p.router_layer, probe_abl_mask, smem);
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

        if (Rd != 0 && !is_ood && s1 >= min_sc) {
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
            }
        }

        // Resolve SeqResolvedPolicy: honor per-sequence System-1 pinned policy FIRST (100% batch-isolated!)
        uint32_t primary_sid = static_cast<uint32_t>(row_sid[row]) & kSeqMask;
        SeqResolvedPolicy existing_rp = seq_pol[primary_sid];
        bool is_sys1_pinned = ((existing_rp.pin_flags & kPinFlagPinned) != 0u);

        SeqResolvedPolicy rp{};
        if (is_sys1_pinned) {
            rp = existing_rp;
            if ((rp.pin_flags & kReqFlagMaster) == 0u) {
                for (int k = 0; k < kMaxBanks; ++k) rp.bank_alpha[k] = 0.0f;
                rp.band_w[0] = rp.band_w[1] = rp.band_w[2] = 0.0f;
                rp.gen_start = 10000000;
                rp.gen_full = 10000001;
                rp.rep_streak_thr = 999999;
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
                copy_route_to_seq(p1, rp);
                for (int k = 0; k < kMaxBanks; ++k) {
                    rp.bank_alpha[k] = w1 * p1.bank_alpha[k] + w2 * p2.bank_alpha[k];
                }
                rp.ablation_mask = p1.ablation_mask | p2.ablation_mask;
                for (int b = 0; b < 3; ++b) rp.band_w[b] = w1 * p1.band_w[b] + w2 * p2.band_w[b];
                rp.cap_decay_start = static_cast<int32_t>(w1 * p1.cap_decay_start + w2 * p2.cap_decay_start);
                rp.cap_decay_end   = static_cast<int32_t>(w1 * p1.cap_decay_end + w2 * p2.cap_decay_end);
                rp.gen_start       = static_cast<int32_t>(w1 * p1.gen_start + w2 * p2.gen_start);
                rp.gen_full        = static_cast<int32_t>(w1 * p1.gen_full + w2 * p2.gen_full);
                rp.floor_w         = w1 * p1.floor_w + w2 * p2.floor_w;
                rp.rep_cos_thr     = w1 * p1.rep_cos_thr + w2 * p2.rep_cos_thr;
                rp.rep_streak_thr  = static_cast<int32_t>(w1 * p1.rep_streak_thr + w2 * p2.rep_streak_thr);
                rp.max_abs_alpha   = w1 * p1.max_abs_alpha + w2 * p2.max_abs_alpha;
                snapshot_seq_bases(rp);
            }
        }

        // Preserve request generation, req_tag, and deferred-step flag assigned on prefill/decode tracker.
        rp.req_epoch = existing_rp.req_epoch;
        rp.req_tag   = existing_rp.req_tag;
        rp.route_diag_flags = (existing_rp.route_diag_flags & kRouteDiagDeferredStep) |
                              (kRouteDiagWinnerNone << kRouteDiagWinnerShift);
        if (is_ood) rp.route_diag_flags |= kRouteDiagPackOod;

        // Resolve OOD after the base policy, including the default nonzero BYPASS
        // governors. Report the route actually used, not the pre-gate choice.
        const bool dynamic = is_sys1_pinned || ctrl->router_mode == kRouterContinuous ||
                             ctrl->router_mode == kRouterHopfieldEnergy;
        const bool enabled = sequence_enabled(rp.pin_flags, (ctrl->flags & kFlagMasterEnable) != 0u);
        const bool updated = dynamic && enabled &&
            apply_dynamic_heads_to_seq(rp, ctrl, p_last, p.R, false, 1, l22_ref_cos, is_ood);
        if (rp.pin_flags & kPinFlagStock) {
            chosen_top = chosen_sec = -1;
            for (float& w : w_dom) w = 0.0f;
            is_ood = true;
        } else {
            bool init_active = updated;
            if (!init_active && enabled && !dynamic) {
                const uint32_t rlim = (p.R < kMaxBanks) ? p.R : static_cast<uint32_t>(kMaxBanks);
                for (uint32_t k = 0u; k < rlim; ++k) {
                    if (fabsf(rp.bank_alpha[k]) > 1e-7f) { init_active = true; break; }
                }
                if (!init_active && rp.ablation_mask != 0u) init_active = true;
            }
            if (init_active) {
                rp.route_diag_flags |= kRouteDiagAlphaActive;
                rp.pin_flags |= kPinFlagInitActiveSeen;
                if (do_count) atomicAdd(&counts[28], 1ULL);
            }
            rp.pin_flags |= (existing_rp.pin_flags & kPinFlagRefLatched);
            if (((ctrl->flags & kFlagConditionalAbl) != 0u) && l22_ref_cos > effective_refusal_abl_thr(ctrl)) {
                rp.pin_flags |= kPinFlagRefLatched;
            }
            // Reference for H1 mid-decode drift.
            for (int j = 0; j < kProjDim; ++j) rp.p0_proj[j] = p_last[j];
            rp.p0_valid = 1u;
        }
        if (do_count) {
            if (chosen_top < 0) {
                atomicAdd(&counts[17], 1ULL);
                if (is_ood) atomicAdd(&counts[22], 1ULL);
            } else {
                atomicAdd(&counts[18 + chosen_top], 1ULL);
                if (chosen_sec >= 0) atomicAdd(&counts[25], 1ULL);
            }
        }

        // Commit resolved policy and mark seq_routed=1 across all speculative slots of this sequence.
        commit_prompt_route(
            row_sids ? (row_sids + static_cast<size_t>(row) * kMaxSidSlots) : nullptr,
            static_cast<uint32_t>(row_sid[row]),
            rp, seq_routed, seq_pol);

        // Log prompt `[THINK]` 64-D projection + scores into host-mapped PromptLogEntry ring
        if (do_count && prompt_ring && prompt_ring_head && (ctrl->flags & kFlagLogThinkProj)) {
            static_assert(kPromptRingCap == 64, "prompt_slot_busy assumes 64-slot prompt ring");
            // prompt_ring_head[1] is the write-reservation index; prompt_ring_head[0] is the
            // published head read by the host. Guard each physical slot with a 64-bit active
            // writer bitmask so >=65 concurrent blocks in one launch can never collide/tear the
            // same slot while an earlier block is still writing it.
            uint32_t seq_n = atomicAdd(&prompt_ring_head[1], 1u) + 1u;
            uint32_t slot = (seq_n - 1u) % kPromptRingCap;
            const unsigned long long bit = (1ULL << slot);
            const bool slot_owned = !prompt_slot_busy || ((atomicOr(prompt_slot_busy, bit) & bit) == 0ULL);
            if (slot_owned) {
                PromptLogEntry& ent = prompt_ring[slot];
                volatile uint64_t* vseq = &ent.seq_id;
                *vseq = 0ULL;
                __threadfence_system();
                ent.top_route = chosen_top;
                ent.second_route = chosen_sec;
                ent.ood_dist = ood_d;
                for (int k = 0; k < 4; ++k) {
                    ent.route_scores[k] = (k < static_cast<int>(Rd)) ? scores[k] : 0.0f;
                    ent.route_weights[k] = w_dom[k];
                }
                for (int k = 0; k < kMaxBanks; ++k) ent.applied_alphas[k] = rp.bank_alpha[k];
                for (int j = 0; j < kProjDim; ++j) ent.p_last[j] = p_last[j];
                ent.route_gen = static_cast<uint32_t>(row_gen_tok[row]);
                ent.route_diag = rp.route_diag_flags;
                ent.req_tag = rp.req_tag;
                __threadfence_system();
                *vseq = static_cast<uint64_t>(seq_n);
                __threadfence_system();
                atomicMax(&prompt_ring_head[0], seq_n);
                if (prompt_slot_busy) {
                    __threadfence_system();
                    atomicAnd(prompt_slot_busy, ~bit);
                }
            }
        }
    }
}

// Stage 2a at Router Layer: isolated Protocol v4 Mid-Decode EMA Dynamic Switching (`row_route_flag[row] == 2`).
// Split into its own kernel launch BEFORE `ocast_v21_l22_weights_and_sketch_kernel` so speculative
// sibling blocks in Stage 2b never observe a torn half-written `SeqResolvedPolicy`.
__global__ __launch_bounds__(kThreads)
void ocast_v21_mid_decode_update_kernel(
    const uint16_t* __restrict__ s,
    int64_t row_stride,
    const int32_t* __restrict__ row_gen_tok,
    const int32_t* __restrict__ row_sid,
    int32_t* __restrict__ row_route_flag,
    const int32_t* __restrict__ row_sids,
    SeqResolvedPolicy* __restrict__ seq_pol,
    const LiveCtrlBlock* __restrict__ ctrl,
    DeviceRouterPack p,
    unsigned long long* __restrict__ counts,
    int do_count) {
    const int64_t row = blockIdx.x;
    if (row >= kMaxRowsBuf || !row_route_flag || row_route_flag[row] != 2) return;
    const int32_t gen = row_gen_tok[row];
    if (gen <= 0) return;

    const int tid = threadIdx.x;
    const uint32_t R = p.R;
    const uint32_t D = p.D;
    const uint32_t sid = static_cast<uint32_t>(row_sid[row]) & kSeqMask;

    __shared__ int seq_enabled;
    if (tid == 0) seq_enabled = sequence_enabled(seq_pol[sid].pin_flags, (ctrl->flags & kFlagMasterEnable) != 0u);
    __syncthreads();
    if (!seq_enabled) {
        if (tid == 0) row_route_flag[row] = 0;
        return;
    }

    const uint16_t* rptr = s + row * row_stride;
    __shared__ float smem[kThreads];
    __shared__ float p_dec[kProjDim];
    __shared__ float z_inv_nrm;

    // Re-project L22 hidden state `h_t -> p_dec[64]`; H1 uses decode mean `mu_dec` (`p.W_lin + 5*D`).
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
        const uint32_t probe_abl_mask = seq_pol[sid].ablation_mask & ~seq_pol[sid].bank_suppress_mask;
        mid_ref_cos = compute_l22_refusal_cos(rptr, p.exp_bank, p.R, p.L, D, p.router_layer, probe_abl_mask, smem);
        if (tid == 0 && do_count && counts && mid_ref_cos > 0.0f) {
            atomicMax(&counts[15], static_cast<unsigned long long>(mid_ref_cos * 10000.0f));
        }
    }

    if (tid == 0) {
        row_route_flag[row] = 0;
        SeqResolvedPolicy rp_upd = seq_pol[sid];
        const bool is_first_mid = (rp_upd.pin_flags & kPinFlagFirstMidSeen) == 0u;
        rp_upd.pin_flags |= kPinFlagFirstMidSeen;
        uint32_t mid_outcome = kMidOutcomeNone;
        const bool did_upd = apply_dynamic_heads_to_seq(
            rp_upd, ctrl, p_dec, R, /*is_mid_decode=*/true, gen, mid_ref_cos, false, &mid_outcome);
        if (do_count && counts) {
            atomicAdd(&counts[32], 1ULL); // mid_checks_total
            if (is_first_mid) atomicAdd(&counts[33], 1ULL); // mid_first_checks
            if (mid_outcome == kMidOutcomeValidUpdate) {
                atomicAdd(&counts[34], 1ULL); // mid_valid_updates
            } else if (mid_outcome == kMidOutcomeLatchHopfield ||
                       mid_outcome == kMidOutcomeLatchDrift ||
                       mid_outcome == kMidOutcomeLatchOther) {
                if (mid_outcome == kMidOutcomeLatchHopfield)      atomicAdd(&counts[35], 1ULL);
                else if (mid_outcome == kMidOutcomeLatchDrift)    atomicAdd(&counts[36], 1ULL);
                else                                              atomicAdd(&counts[37], 1ULL);
                atomicAdd(&counts[38], static_cast<unsigned long long>(gen > 0 ? gen : 0));
                if (gen < 24)       atomicAdd(&counts[39], 1ULL);
                else if (gen < 32)  atomicAdd(&counts[40], 1ULL);
                else if (gen < 64)  atomicAdd(&counts[41], 1ULL);
                else if (gen < 128) atomicAdd(&counts[42], 1ULL);
                else                atomicAdd(&counts[43], 1ULL);
            }
        }
        if (did_upd || is_first_mid) {
            bool wrote_any = false;
            if (row_sids) {
                for (int j = 0; j < kMaxSidSlots; ++j) {
                    int32_t sj = row_sids[static_cast<size_t>(row) * kMaxSidSlots + j];
                    if (sj >= 0 && sj < static_cast<int32_t>(kSeqTableSz)) {
                        if (did_upd) seq_pol[sj] = rp_upd;
                        else         seq_pol[sj].pin_flags |= kPinFlagFirstMidSeen;
                        wrote_any = true;
                    }
                }
            }
            if (!wrote_any) {
                if (did_upd) seq_pol[sid] = rp_upd;
                else         seq_pol[sid].pin_flags |= kPinFlagFirstMidSeen;
            }
            if (did_upd && do_count && counts) atomicAdd(&counts[31], 1ULL);
        }
    }
}

// Stage 2b at Router Layer:
//   - Computes per-row bank weights from finalized SeqResolvedPolicy + CountSketch + Late Brake
__global__ __launch_bounds__(kThreads)
void ocast_v21_l22_weights_and_sketch_kernel(
    const uint16_t* __restrict__ s,
    int64_t row_stride,
    const int32_t* __restrict__ row_gen_tok,
    const int32_t* __restrict__ row_sid,
    const SeqResolvedPolicy* __restrict__ seq_pol,
    const LiveCtrlBlock* __restrict__ ctrl,
    DeviceRouterPack p,
    float* __restrict__ row_sketch,
    float* __restrict__ out_w) {
    const int64_t row = blockIdx.x;
    if (row >= kMaxRowsBuf) return;
    const int tid = threadIdx.x;
    const uint32_t R = p.R;
    float* wp = out_w + static_cast<size_t>(row) * R;
    if (tid < static_cast<int>(R)) wp[tid] = 0.0f;

    int32_t gen = row_gen_tok[row];
    if (gen <= 0) return;

    const uint32_t sid = static_cast<uint32_t>(row_sid[row]) & kSeqMask;
    __shared__ int seq_enabled;
    if (tid == 0) seq_enabled = sequence_enabled(seq_pol[sid].pin_flags, (ctrl->flags & kFlagMasterEnable) != 0u);
    __syncthreads();
    if (!seq_enabled) return;

    const uint16_t* rptr = s + row * row_stride;
    const uint32_t D = p.D;
    __shared__ float sk[kSketchDim];
    __shared__ float smem[kThreads];
    __shared__ float z_inv_nrm;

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
    const int32_t* __restrict__ row_sids,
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
        int32_t commit = row_commit_flag[r];
        if (do_count && tid == 0 && commit && gen >= 16 &&
            ((rp.pin_flags & kPinFlagInitActiveSeen) != 0u) &&
            ((rp.pin_flags & kPinFlagActiveGe16Seen) == 0u)) {
            bool mirrored = false;
            if (row_sids) {
                for (int j = 0; j < kMaxSidSlots; ++j) {
                    int32_t sj = row_sids[static_cast<size_t>(r) * kMaxSidSlots + j];
                    if (sj >= 0 && sj < static_cast<int32_t>(kSeqTableSz)) {
                        seq_pol[sj].pin_flags |= kPinFlagActiveGe16Seen;
                        mirrored = true;
                    }
                }
            }
            if (!mirrored) rp.pin_flags |= kPinFlagActiveGe16Seen;
            atomicAdd(&counts[47], 1ULL); // init_active_ge16
        }
        if (!sequence_enabled(rp.pin_flags, enabled)) {
            if (do_count && tid == 0) {
                atomicAdd(&counts[9], 1ULL);
                atomicAdd(&counts[0], 1ULL);
                if (commit && gen > 16) {
                    atomicAdd(&counts[44], 1ULL); // post16_commit_total
                    atomicAdd(&counts[46], 1ULL); // post16_commit_bypass
                }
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
            if (tid == 0 && s_dot[0] > best_cos) best_cos = s_dot[0];
        }

        int32_t eff_streak = streak;
        if (commit) {
            if (tid == 0 && rlen >= 2) {
                if (best_cos >= rp.rep_cos_thr) eff_streak = streak + 1;
                else {
                    eff_streak = streak - 2;
                    if (eff_streak < 0) eff_streak = 0;
                }
            }
            ring_base[static_cast<size_t>(rhead) * kSketchDim + tid] = cur_v;
            const int32_t next_head = (rhead + 1) & (kRingDepth - 1);
            const int32_t next_len = (rlen < kRingDepth) ? (rlen + 1) : rlen;
            if (row_sids) {
                for (int j = 0; j < kMaxSidSlots; ++j) {
                    int32_t sj = row_sids[static_cast<size_t>(r) * kMaxSidSlots + j];
                    if (sj < 0 || sj >= static_cast<int32_t>(kSeqTableSz) || static_cast<uint32_t>(sj) == sid) continue;
                    float* sib_ring = seq_ring + static_cast<size_t>(sj) * kRingDepth * kSketchDim;
                    sib_ring[static_cast<size_t>(rhead) * kSketchDim + tid] = cur_v;
                    if (tid == 0) {
                        seq_rep_head[sj] = next_head;
                        seq_rep_len[sj] = next_len;
                        seq_rep_streak[sj] = eff_streak;
                    }
                }
            }
            if (tid == 0) {
                seq_rep_head[sid] = next_head;
                seq_rep_len[sid] = next_len;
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
                const float new_acc = rp.chunk_acc[tid] + cur_v;
                rp.chunk_acc[tid] = new_acc;
                __syncthreads();
                int32_t c_cnt = rp.chunk_tok_cnt + 1;
                __syncthreads();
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
                        if (tid == 0) {
                            float c_val = s_dot[0];
                            if (k == prev_slot) {
                                adj_cos = c_val;
                            } else if (c_val > max_recur) {
                                max_recur = c_val;
                            }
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
                    __syncthreads();
                    // Mirror H2 chunk-ring & PI state to all speculative siblings so promotion never drops H2 history.
                    if (row_sids) {
                        for (int j = 0; j < kMaxSidSlots; ++j) {
                            int32_t sj = row_sids[static_cast<size_t>(r) * kMaxSidSlots + j];
                            if (sj < 0 || sj >= static_cast<int32_t>(kSeqTableSz) || static_cast<uint32_t>(sj) == sid) continue;
                            SeqResolvedPolicy& sib = seq_pol[sj];
                            sib.chunk_acc[tid] = 0.0f;
                            sib.chunk_ring[chead][tid] = sc;
                            if (tid == 0) {
                                sib.chunk_tok_cnt = rp.chunk_tok_cnt;
                                sib.chunk_head    = rp.chunk_head;
                                sib.chunk_len     = rp.chunk_len;
                                sib.chunk_total   = rp.chunk_total;
                                sib.pi_vel_ema    = rp.pi_vel_ema;
                                sib.pi_last_recur = rp.pi_last_recur;
                                sib.pi_integral   = rp.pi_integral;
                                sib.pi_brake_add  = rp.pi_brake_add;
                                sib.pi_pivot_add  = rp.pi_pivot_add;
                            }
                        }
                    }
                } else {
                    if (tid == 0) rp.chunk_tok_cnt = c_cnt;
                    if (row_sids) {
                        for (int j = 0; j < kMaxSidSlots; ++j) {
                            int32_t sj = row_sids[static_cast<size_t>(r) * kMaxSidSlots + j];
                            if (sj < 0 || sj >= static_cast<int32_t>(kSeqTableSz) || static_cast<uint32_t>(sj) == sid) continue;
                            SeqResolvedPolicy& sib = seq_pol[sj];
                            sib.chunk_acc[tid] = new_acc;
                            if (tid == 0) sib.chunk_tok_cnt = c_cnt;
                        }
                    }
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            float* wp = out_w + static_cast<size_t>(r) * p.R;
            float w_rep = 0.0f;
            float r_alpha = rp.bank_alpha[5];
            const bool sup4 = ((rp.bank_suppress_mask >> 4) & 1u) != 0u;
            const bool sup5 = ((rp.bank_suppress_mask >> 5) & 1u) != 0u;
            if (!sup4 && use_h2 && p.R >= 5 && rp.pi_brake_add > 1e-6f) {
                wp[4] = fmaxf(wp[4], rp.target_gate * rp.pi_brake_add);
            }
            if (!sup5 && p.R >= 6) {
                if (eff_streak >= rp.rep_streak_thr && fabsf(r_alpha) > 1e-7f) {
                    float esc = fminf(1.5f, 0.6f + 0.05f * static_cast<float>(eff_streak - rp.rep_streak_thr));
                    w_rep = esc * r_alpha;
                    wp[5] = w_rep;
                    for (uint32_t k = 0; k < p.R; ++k) {
                        if (k != 4u && k != 5u) wp[k] = 0.0f;
                    }
                } else if (use_h2 && rp.pi_pivot_add > 1e-6f) {
                    w_rep = rp.target_gate * rp.pi_pivot_add;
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
                if (commit && gen > 16) {
                    atomicAdd(&counts[44], 1ULL); // post16_commit_total
                    if (fabsf(w_rep) > 0.0f || w_brk > 0.0f || w_cap > 0.0f) {
                        atomicAdd(&counts[45], 1ULL); // post16_commit_effective
                    } else {
                        atomicAdd(&counts[46], 1ULL); // post16_commit_bypass
                    }
                }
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
    const int32_t* __restrict__ row_commit_flag,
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

    if (gen <= 0) {
        const uint32_t sid_p = row_sid ? (static_cast<uint32_t>(row_sid[row]) & kSeqMask) : 0u;
        if (seq_pol && skip_early_steering(*ctrl, seq_pol[sid_p], gen)) return;
        const bool has_pinned = seq_pol && ((seq_pol[sid_p].pin_flags & kPinFlagPinned) != 0u);
        const bool seq_en = seq_pol
            ? sequence_enabled(seq_pol[sid_p].pin_flags, (ctrl->flags & kFlagMasterEnable) != 0u)
            : ((ctrl->flags & kFlagMasterEnable) != 0u);
        if (!seq_en) return;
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
        const float cos_thr = effective_refusal_abl_thr(ctrl);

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
                const bool latched = seq_pol && ((atomicOr(&seq_pol[sid_p].pin_flags, 0u) & kPinFlagRefLatched) != 0u);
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
    if (!sequence_enabled(rp.pin_flags, (ctrl->flags & kFlagMasterEnable) != 0u)) return;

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
        const float cos_thr = effective_refusal_abl_thr(ctrl);
        const bool row_committed = (!row_commit_flag || row_commit_flag[row] != 0);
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
                const bool latched = ((atomicOr(&seq_pol[sid].pin_flags, 0u) & kPinFlagRefLatched) != 0u);
                float coeff = compute_ablation_coeff(hu, uu, hh, wk, cond_abl, cos_thr, latched, tripped, cos_pos);
                if (tripped && row_committed) atomicOr(&seq_pol[sid].pin_flags, kPinFlagRefLatched);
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
        const float pa = do_pulse ? (rp.target_gate * ctrl->pulse_alpha * bw) : 0.0f;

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
    const int32_t* __restrict__ row_commit_flag,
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
    if (seq_pol && skip_early_steering(*ctrl, seq_pol[sid_e], row_gen_tok[row])) return;
    const bool has_pinned = seq_pol && ((seq_pol[sid_e].pin_flags & kPinFlagPinned) != 0u);
    const bool seq_en = seq_pol
        ? sequence_enabled(seq_pol[sid_e].pin_flags, (ctrl->flags & kFlagMasterEnable) != 0u)
        : ((ctrl->flags & kFlagMasterEnable) != 0u);
    if (!seq_en) return;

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
                              (ctrl->router_mode == kRouterPerRoute ||
                               ctrl->router_mode == kRouterContinuous ||
                               ctrl->router_mode == kRouterHopfieldEnergy));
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
    const float cos_thr = effective_refusal_abl_thr(ctrl);
    const bool can_latch = is_prefill || (!row_commit_flag || row_commit_flag[row] != 0);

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
            const bool latched = seq_pol && ((atomicOr(&seq_pol[sid_e].pin_flags, 0u) & kPinFlagRefLatched) != 0u);
            float coeff = compute_ablation_coeff(hu, uu, hh, wk, cond_abl, cos_thr, latched, tripped, cos_pos);
            if (tripped && seq_pol && can_latch) atomicOr(&seq_pol[sid_e].pin_flags, kPinFlagRefLatched);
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
std::mutex g_ctrl_mu;
bool g_loaded = false;
void* g_real = nullptr;

AbiVerFn     g_abi_ver = nullptr;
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
uint32_t g_R = 0, g_R_dom = 0, g_L = 0, g_D = 0, g_rl = 0, g_dp = 0, g_dh = 0, g_or = 0;
uint32_t g_hc_streams = 3, g_stream_dim = 3072;
uint32_t g_hc_streams_env = 0;
float g_mlp_scale = 0.0f, g_val_bias = 0.0f, g_min_score = 0.0f;
float g_soft_temp = 0.25f, g_soft_min_p = 0.35f, g_ood_max = 0.0f;
int g_soft_topk = 2;
struct RankPackMeta {
    uint32_t R = 0, R_dom = 0;
    float mlp_scale = 0.0f, val_bias = 0.0f, min_score = 0.0f;
    float soft_temp = 0.25f, soft_min_p = 0.35f, ood_max = 0.0f;
    int soft_topk = 2;
};
struct StagedPackBuffer {
    uint32_t gen = 0;
    uint32_t R = 0, R_dom = 0;
    float mlp_scale = 0.0f, val_bias = 0.0f, min_score = 0.0f;
    float soft_temp = 0.25f, soft_min_p = 0.35f, ood_max = 0.0f;
    int soft_topk = 2;
    std::vector<float> payload;
    std::vector<uint16_t> exp_bf16;
    std::vector<uint32_t> layer_nz;
};
// Double-buffered host pack payload so in-flight rad_memcpy_async calls from an earlier
// generation never read freed/reallocated pageable host memory during a hot-swap.
std::array<StagedPackBuffer, 2> g_pack_bufs;
int g_active_pack_slot = 0;
size_t g_dev_pack_cap_bytes = 0;
size_t g_dev_exp_bf16_cap_bytes = 0;
size_t g_dev_layer_nz_cap_bytes = 0;
uint32_t g_dev_outw_cap_R = 0;
std::atomic<uint32_t> g_R_telem{0};

static inline StagedPackBuffer& active_pack_buf() { return g_pack_bufs[g_active_pack_slot]; }

LiveCtrlBlock g_init_ctrl{};
uint32_t g_req_reset_epoch = 0u;
uint32_t g_req_reset_target = 0u;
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
std::array<std::atomic<LiveCtrlBlock*>, kMaxRanks> g_host_ctrl{};
std::array<LiveCtrlBlock*, kMaxRanks> g_dev_ctrl{};
std::array<unsigned long long*, kMaxRanks> g_dev_counts{};
std::array<std::atomic<unsigned long long*>, kMaxRanks> g_host_counts{};
std::array<PromptLogEntry*, kMaxRanks> g_dev_prompt_ring{};
std::array<std::atomic<PromptLogEntry*>, kMaxRanks> g_host_prompt_ring{};
std::array<uint32_t*, kMaxRanks> g_dev_prompt_head{};
std::array<std::atomic<uint32_t*>, kMaxRanks> g_host_prompt_head{};
std::array<unsigned long long*, kMaxRanks> g_dev_prompt_slot_busy{};
std::array<std::atomic<uint32_t>, kMaxRanks> g_prompt_seq_floor{};
std::array<uint32_t*, kMaxRanks> g_dev_req_tail{};
std::array<std::atomic<uint32_t*>, kMaxRanks> g_host_req_reset_seq{};
std::array<uint32_t*, kMaxRanks> g_dev_req_reset_seq{};
std::array<bool, kMaxRanks> g_rank_ready{};
std::array<uint32_t, kMaxRanks> g_rank_pack_gen{};
std::array<RankPackMeta, kMaxRanks> g_rank_pack_meta{};
std::array<int64_t, kMaxRanks> g_rank_layer{};
std::array<int64_t, kMaxRanks> g_rank_steps{};
std::array<bool, kMaxRanks> g_gdp_chunk_cap{};
std::array<bool, kMaxRanks> g_gdp_upd_cap{};
std::array<int64_t, kMaxRanks> g_gdp_upd_rows{};
// Tier 3 MoE Router-Logit Hook buffers (host-mapped for zero-memcpy AQL-graph safety!)
std::array<float*, kMaxRanks> g_dev_moe_bias{};
std::array<std::atomic<float*>, kMaxRanks> g_host_moe_bias{};
std::array<float*, kMaxRanks> g_dev_moe_bias_scratch{};
std::array<unsigned long long*, kMaxRanks> g_dev_moe_hist{};
std::array<std::atomic<unsigned long long*>, kMaxRanks> g_host_moe_hist{};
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
    if (std::strcmp(op, "nemo_router_sigmoid_gemm_topk_scatter") == 0) return 20;
    if (std::strcmp(op, "nemo_router_sigmoid_topk") == 0) return 21;
    if (std::strcmp(op, "nemo_router_sigmoid_topk_scatter") == 0) return 22;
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

static bool calc_payload_floats_checked(uint32_t R, uint32_t L, uint32_t D, uint32_t dp, uint32_t dh, uint32_t ork, uint64_t& out) {
    OcrvHeader h{};
    h.R = R; h.L = L; h.D = D; h.router_layer = 0u; h.d_proj = dp; h.d_hid = dh; h.ood_rank = ork;
    return calc_ocrv_payload_floats_checked(h, out);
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
    OcrvHeader oh{};
    oh.R = out_R; oh.L = out_L; oh.D = out_D; oh.router_layer = out_rl;
    oh.d_proj = out_dp; oh.d_hid = out_dh; oh.ood_rank = out_or;
    uint64_t nf_u64 = 0, expected_bytes = 0;
    if (!calc_ocrv_payload_floats_checked(oh, nf_u64) ||
        !calc_ocrv_file_bytes_checked(oh, expected_bytes) ||
        !calc_payload_floats_checked(out_R, out_L, out_D, out_dp, out_dh, out_or, nf_u64)) {
        std::fclose(f);
        return false;
    }
    if (static_cast<uint64_t>(st.st_size) != expected_bytes) {
        std::fclose(f);
        return false;
    }
    const size_t nf = static_cast<size_t>(nf_u64);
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
    StagedPackBuffer& buf = active_pack_buf();
    if (!load_ocrv_pack_into(path, buf.payload, g_R, g_L, g_D, g_rl, g_dp, g_dh, g_or, sc)) {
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
    build_exp_bf16_and_nz_mask(buf.payload, g_R, g_L, g_D, g_dp, g_dh, g_or, buf.exp_bf16, buf.layer_nz);
    buf.gen = 0u;
    buf.R = g_R; buf.R_dom = g_R_dom;
    buf.mlp_scale = g_mlp_scale; buf.val_bias = g_val_bias; buf.min_score = g_min_score;
    buf.soft_temp = g_soft_temp; buf.soft_min_p = g_soft_min_p; buf.ood_max = g_ood_max;
    buf.soft_topk = g_soft_topk;
    g_R_telem.store(g_R, std::memory_order_release);
    g_pack_loaded = true;
    std::fprintf(stderr,
        "opencast_tap v7.0: loaded OCRV %s (R=%u R_dom=%u L=%u D=%u [%ux%u] rl=%u dp=%u dh=%u ork=%u ood=%.3f min_s=%.3f bf16_shadow=%.1fMB)\n",
        path, g_R, g_R_dom, g_L, g_D, g_hc_streams, g_stream_dim, g_rl, g_dp, g_dh, g_or, g_ood_max, g_min_score,
        (buf.exp_bf16.size() * 2.0) / (1024.0 * 1024.0));
}

static DeviceRouterPack make_device_pack(int r, float* base) {
    DeviceRouterPack p{};
    const bool valid_r = (r >= 0 && r < kMaxRanks && g_rank_pack_meta[r].R > 0);
    const uint32_t eff_R = valid_r ? g_rank_pack_meta[r].R : g_R;
    const uint32_t eff_R_dom = valid_r ? g_rank_pack_meta[r].R_dom : g_R_dom;
    const float eff_mlp_scale = valid_r ? g_rank_pack_meta[r].mlp_scale : g_mlp_scale;
    const float eff_min_score = valid_r ? g_rank_pack_meta[r].min_score : g_min_score;
    const float eff_ood_max = valid_r ? g_rank_pack_meta[r].ood_max : g_ood_max;

    p.R = eff_R; p.R_dom = eff_R_dom; p.L = g_L; p.D = g_D; p.router_layer = g_rl;
    p.d_proj = g_dp; p.d_hid = g_dh; p.ood_rank = g_or;
    p.hc_streams = g_hc_streams; p.stream_dim = g_stream_dim;
    p.mlp_scale = eff_mlp_scale;
    p.pack_min_score = eff_min_score;
    p.pack_ood_max = eff_ood_max;

    float* cur = base;
    p.mu          = cur; cur += g_D;
    p.ood_inv_std = cur; cur += g_D;
    p.ood_basis   = cur; cur += static_cast<size_t>(g_or) * g_D;
    p.W_lin       = cur; cur += static_cast<size_t>(eff_R) * g_D;
    p.b_lin       = cur; cur += eff_R;
    p.mlp_p       = cur; cur += static_cast<size_t>(g_dp) * g_D;
    p.mlp_w1      = cur; cur += static_cast<size_t>(g_dh) * (2 * g_dp);
    p.mlp_b1      = cur; cur += g_dh;
    p.mlp_w2      = cur; cur += static_cast<size_t>(eff_R) * g_dh;
    p.mlp_b2      = cur; cur += eff_R;
    p.exp_bank    = cur;
    p.exp_bf16    = (r >= 0 && r < kMaxRanks) ? g_dev_exp_bf16[r] : nullptr;
    p.layer_nz    = (r >= 0 && r < kMaxRanks) ? g_dev_layer_nz[r] : nullptr;
    return p;
}

static bool perform_inplace_pack_swap(uint32_t new_gen) {
    std::lock_guard<std::mutex> lk(g_swap_mu);
    if (g_swap_status.load(std::memory_order_acquire) == 1u) {
        // Previous staged swap is still awaiting upload on at least one ready rank;
        // do NOT overwrite the inactive/active double buffer while in flight.
        return false;
    }
    if (g_pack_swap_path.empty()) {
        g_swap_status.store(2u, std::memory_order_release);
        return true;
    }
    g_swap_status.store(1u, std::memory_order_release);
    const int next_slot = 1 - g_active_pack_slot;
    StagedPackBuffer& next_buf = g_pack_bufs[next_slot];
    std::vector<float> tmp_payload;
    uint32_t nR, nL, nD, nrl, ndp, ndh, nor;
    float sc[7]{};
    if (!load_ocrv_pack_into(g_pack_swap_path.c_str(), tmp_payload, nR, nL, nD, nrl, ndp, ndh, nor, sc)) {
        std::fprintf(stderr, "opencast_tap v7.0: pack hot-swap read failed (%s)\n", g_pack_swap_path.c_str());
        g_swap_status.store(2u, std::memory_order_release);
        return true;
    }
    size_t nbytes = tmp_payload.size() * sizeof(float);
    size_t nbfbytes = static_cast<size_t>(nL) * nR * nD * sizeof(uint16_t);
    if (nD != g_D || nL != g_L || nR == 0 || nR > kMaxBanks || nrl != g_rl || ndp != g_dp || ndh != g_dh || nor != g_or ||
        (g_dev_outw_cap_R > 0 && nR > g_dev_outw_cap_R) ||
        (g_dev_pack_cap_bytes > 0 && nbytes > g_dev_pack_cap_bytes) ||
        (g_dev_exp_bf16_cap_bytes > 0 && nbfbytes > g_dev_exp_bf16_cap_bytes)) {
        std::fprintf(stderr,
            "opencast_tap v7.0: pack hot-swap dims/cap mismatch (R=%u/%u L=%u/%u D=%u/%u rl=%u/%u dp=%u/%u dh=%u/%u ork=%u/%u nbytes=%zu cap=%zu)\n",
            nR, g_R, nL, g_L, nD, g_D, nrl, g_rl, ndp, g_dp, ndh, g_dh, nor, g_or, nbytes, g_dev_pack_cap_bytes);
        g_swap_status.store(2u, std::memory_order_release);
        return true;
    }
    // Stage new payload into the INACTIVE double-buffer slot on CPU (ZERO HIP calls from watcher thread!).
    // The previous slot stays untouched so in-flight rad_memcpy_async calls remain memory-safe.
    // Per-rank metadata (g_rank_pack_meta[r]) and g_ack_pack_gen / g_swap_status=0 are updated
    // ONLY after each rank's GPU H2D uploads succeed.
    next_buf.payload.swap(tmp_payload);
    build_exp_bf16_and_nz_mask(next_buf.payload, nR, g_L, g_D, g_dp, g_dh, g_or, next_buf.exp_bf16, next_buf.layer_nz);
    next_buf.gen = new_gen;
    next_buf.R = nR;
    next_buf.R_dom = (nR >= 3) ? (nR - 2) : 0;
    if (next_buf.R_dom > kMaxDomRoutes) next_buf.R_dom = kMaxDomRoutes;
    next_buf.mlp_scale  = sc[0];
    next_buf.val_bias   = sc[1];
    next_buf.min_score  = sc[2];
    next_buf.soft_temp  = sc[3];
    next_buf.soft_min_p = sc[4];
    next_buf.ood_max    = sc[5];
    next_buf.soft_topk  = static_cast<int>(sc[6] + 0.5f);

    g_active_pack_slot = next_slot;
    g_staged_pack_gen.store(new_gen, std::memory_order_release);
    std::fprintf(stderr, "opencast_tap v7.0: staged AQL-safe in-place pack swap (pack_gen=%u, %.2f MB; awaiting GPU upload)\n",
                 new_gen, nbytes / (1024.0 * 1024.0));
    return true;
}

static void maybe_update_pack_ack_locked(uint32_t sgen) {
    bool any_ready = false;
    bool all_uploaded = true;
    for (int i = 0; i < kMaxRanks; ++i) {
        if (g_rank_ready[i]) {
            any_ready = true;
            if (g_rank_pack_gen[i] != sgen) {
                all_uploaded = false;
                break;
            }
        }
    }
    if (any_ready && all_uploaded && g_ack_pack_gen.load(std::memory_order_acquire) != sgen) {
        g_ack_pack_gen.store(sgen, std::memory_order_release);
        g_swap_status.store(0u, std::memory_order_release);
    }
}

static void maybe_upload_staged_pack_locked(int r, RadStream stream) {
    const uint32_t sgen = g_staged_pack_gen.load(std::memory_order_acquire);
    if (g_rank_pack_gen[r] == sgen || !g_dev_pack[r] || !g_rad_memcpy_async) return;
    const StagedPackBuffer& buf = active_pack_buf();
    size_t nbytes = buf.payload.size() * sizeof(float);
    size_t bfbytes = buf.exp_bf16.size() * sizeof(uint16_t);
    size_t nzbytes = buf.layer_nz.size() * sizeof(uint32_t);
    if (nbytes > 0 && nbytes <= g_dev_pack_cap_bytes) {
        bool ok = (g_rad_memcpy_async(g_dev_pack[r], buf.payload.data(), static_cast<int64_t>(nbytes), stream) == 0);
        if (ok && g_dev_exp_bf16[r] && bfbytes > 0 && bfbytes <= g_dev_exp_bf16_cap_bytes) {
            ok = (g_rad_memcpy_async(g_dev_exp_bf16[r], buf.exp_bf16.data(), static_cast<int64_t>(bfbytes), stream) == 0);
        }
        if (ok && g_dev_layer_nz[r] && nzbytes > 0 && nzbytes <= g_dev_layer_nz_cap_bytes) {
            ok = (g_rad_memcpy_async(g_dev_layer_nz[r], buf.layer_nz.data(), static_cast<int64_t>(nzbytes), stream) == 0);
        }
        if (ok) {
            RankPackMeta m{};
            m.R = buf.R;
            m.R_dom = buf.R_dom;
            m.mlp_scale = buf.mlp_scale;
            m.val_bias = buf.val_bias;
            m.min_score = buf.min_score;
            m.soft_temp = buf.soft_temp;
            m.soft_min_p = buf.soft_min_p;
            m.ood_max = buf.ood_max;
            m.soft_topk = buf.soft_topk;
            g_rank_pack_meta[r] = m;
            g_rank_pack_gen[r] = sgen;
            if (r == 0) {
                g_R_telem.store(m.R, std::memory_order_release);
            }
            maybe_update_pack_ack_locked(sgen);
            if (r == 0) {
                std::fprintf(stderr, "opencast_tap v7.0: uploaded swapped pack_gen=%u (+bf16 shadow) to GPU VRAM in-place\n", sgen);
            }
        }
    }
}

static void publish_live_ctrl_ordered(LiveCtrlBlock* dst, const LiveCtrlBlock& src, uint32_t* hrs = nullptr) {
    // Wrap ALL ctrl/req_queue updates (both reset and non-reset) in the hrs[2] odd/even seqlock
    // without touching hrs[0] (reset epoch), so concurrent GPU claim_pinned_slot() readers reject
    // torn req_queue/mode/head snapshots without triggering spurious dev_req_tail resets.
    volatile uint32_t* vpub = hrs ? &hrs[2] : nullptr;
    uint32_t pub_even = 0u;
    if (vpub) {
        const uint32_t cur = *vpub;
        uint32_t odd = cur + 1u;
        if ((odd & 1u) == 0u) ++odd;
        pub_even = odd + 1u;
        if (pub_even == 0u) pub_even = 2u;
        *vpub = odd;
        std::atomic_thread_fence(std::memory_order_release);
    }
    // Publish req_queue[] slots and policies/heads BEFORE req_queue_head/ctrl_seq so concurrent
    // GPU readers never observe an incremented req_queue_head pointing to a half-written slot.
    std::memcpy(dst->req_queue, src.req_queue, sizeof(src.req_queue));
    std::memcpy(dst->hopfield_K, src.hopfield_K, sizeof(src.hopfield_K));
    std::memcpy(dst->hopfield_V, src.hopfield_V, sizeof(src.hopfield_V));
    std::memcpy(dst->hopfield_b, src.hopfield_b, sizeof(src.hopfield_b));
    dst->hopfield_beta        = src.hopfield_beta;
    dst->hopfield_energy_thr  = src.hopfield_energy_thr;
    dst->hopfield_energy_temp = src.hopfield_energy_temp;
    dst->hopfield_n_protos    = src.hopfield_n_protos;
    dst->hopfield_stock_proto_mask    = src.hopfield_stock_proto_mask;
    dst->hopfield_suppress_proto_mask = src.hopfield_suppress_proto_mask;
    dst->hopfield_suppress_bank_mask  = src.hopfield_suppress_bank_mask;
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
    if (vpub) {
        std::atomic_thread_fence(std::memory_order_release);
        *vpub = pub_even;
    }
}

static void write_telem_snapshot(uint32_t telem_seq) {
    if (g_telem_path.empty()) return;
    LiveTelemBlock tb{};
    tb.magic = kTelemMagic;
    tb.version = kProtoVer;
    tb.telem_seq = telem_seq;
    tb.ack_ctrl_seq = g_ack_ctrl_seq.load();
    tb.ack_pack_gen = g_ack_pack_gen.load(std::memory_order_acquire);
    tb.pack_R = g_R_telem.load(std::memory_order_acquire);
    tb.pack_L = g_L;
    tb.pack_D = g_D;
    tb.pack_rl = g_rl;
    tb.hc_streams = g_hc_streams;
    tb.swap_status = g_swap_status.load(std::memory_order_acquire);
    const uint32_t prompt_floor = g_prompt_seq_floor[0].load(std::memory_order_acquire);
    if (uint32_t* hph = g_host_prompt_head[0].load(std::memory_order_acquire)) {
        const volatile uint32_t* vhph = hph;
        const uint32_t cur_head = vhph[0];
        std::atomic_thread_fence(std::memory_order_acquire);
        const int32_t rel_head = static_cast<int32_t>(cur_head - prompt_floor);
        tb.prompt_ring_head = (rel_head > 0) ? static_cast<uint32_t>(rel_head) : 0u;
    }
    if (unsigned long long* hc = g_host_counts[0].load(std::memory_order_acquire)) {
        for (int i = 0; i < kNumCounts; ++i) tb.counts[i] = static_cast<uint64_t>(hc[i]);
        for (int i = 0; i < kNumMidDiag; ++i) tb.mid_diag[i] = static_cast<uint64_t>(hc[kNumCounts + i]);
    }
    if (PromptLogEntry* hpr = g_host_prompt_ring[0].load(std::memory_order_acquire)) {
        for (int i = 0; i < kPromptRingCap; ++i) {
            const volatile uint64_t* vseq = &hpr[i].seq_id;
            const uint64_t s0 = *vseq;
            std::atomic_thread_fence(std::memory_order_acquire);
            if (s0 == 0ULL) continue;
            const int32_t rel_seq = static_cast<int32_t>(static_cast<uint32_t>(s0) - prompt_floor);
            if (rel_seq <= 0) continue;
            PromptLogEntry snap{};
            std::memcpy(&snap, &hpr[i], sizeof(PromptLogEntry));
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t s1 = *vseq;
            if (s1 == s0 && snap.seq_id == s0) {
                snap.seq_id = static_cast<uint64_t>(static_cast<uint32_t>(rel_seq));
                tb.prompts[i] = snap;
            }
        }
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
    uint32_t last_req_head = 0;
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
                        last_req_head = blk.req_queue_head;
                        // Do NOT store blk.pack_gen into g_ack_pack_gen here: no swap was staged/uploaded,
                        // so keeping g_ack_pack_gen == g_staged_pack_gen (0u) preserves telemetry accuracy
                        // and prevents deadlocking subsequent perform_inplace_pack_swap() calls.
                    }
                    if (blk.ctrl_seq != last_ctrl_seq) {
                        const bool ctrl_restarted = (blk.ctrl_seq < last_ctrl_seq) ||
                            (static_cast<int32_t>(blk.req_queue_head - last_req_head) < 0);
                        const bool reset_telem = (blk.flags & kFlagResetTelem) != 0u;
                        last_ctrl_seq = blk.ctrl_seq;
                        last_req_head = blk.req_queue_head;
                        {
                            // Hold g_ctrl_mu from loading g_host_ctrl[r] through updating
                            // g_init_ctrl/g_req_reset_epoch/g_req_reset_target so ensure_rank_buffers()
                            // never misses a ctrl_seq update arriving during allocation/H2D upload.
                            // Lock ordering invariant: g_swap_mu -> g_ctrl_mu (never reverse; no HIP/alloc here).
                            std::lock_guard<std::mutex> clk(g_ctrl_mu);
                            // Acquire g_host_ctrl[r] first: ensure_rank_buffers stores it LAST with release
                            // ordering, guaranteeing every sibling host-mapped pointer is already published.
                            LiveCtrlBlock* hctrls[kMaxRanks]{};
                            for (int r = 0; r < kMaxRanks; ++r) {
                                hctrls[r] = g_host_ctrl[r].load(std::memory_order_acquire);
                            }
                            if (reset_telem) {
                                for (int r = 0; r < kMaxRanks; ++r) {
                                    if (!hctrls[r]) continue;
                                    if (unsigned long long* hc = g_host_counts[r].load(std::memory_order_acquire))
                                        std::memset(hc, 0, kTotalCounts * sizeof(unsigned long long));
                                    // Never memset hpr or zero vhph[0..1] while GPU kernels may be
                                    // running atomicAdd/atomicMax/payload writes. Advance a host-side
                                    // monotonic sequence floor to hide all prior and in-flight prompts.
                                    if (uint32_t* hph = g_host_prompt_head[r].load(std::memory_order_acquire)) {
                                        const volatile uint32_t* vhph = hph;
                                        const uint32_t h0 = vhph[0];
                                        std::atomic_thread_fence(std::memory_order_acquire);
                                        const uint32_t h1 = vhph[1];
                                        const uint32_t cur_max = (static_cast<int32_t>(h1 - h0) > 0) ? h1 : h0;
                                        g_prompt_seq_floor[r].store(cur_max, std::memory_order_release);
                                    }
                                    if (unsigned long long* hmh = g_host_moe_hist[r].load(std::memory_order_acquire))
                                        std::memset(hmh, 0, static_cast<size_t>(kMaxMoeLayers) * kMaxMoeExperts * sizeof(unsigned long long));
                                }
                                blk.flags &= ~kFlagResetTelem;
                            }
                            if (ctrl_restarted || reset_telem) {
                                // Odd/even seqlock protocol paired with try_sync_req_queue_from_host_reset():
                                //   1. Publish ODD epoch so GPU pauses req_queue reads/claims.
                                //   2. Write target_head AND full LiveCtrlBlock (req_queue[], req_queue_head, ctrl_seq).
                                //   3. Release-fence and publish EVEN committed epoch LAST.
                                const uint32_t updating_epoch = g_req_reset_epoch + 1u;
                                uint32_t committed_epoch = g_req_reset_epoch + 2u;
                                if (committed_epoch == 0u) committed_epoch = 2u;
                                // Snapshot exact req_queue_head on kFlagResetTelem (without restart) so any
                                // pinned request enqueued after the reset before GPU executes is preserved.
                                const uint32_t target_head = (reset_telem && !ctrl_restarted)
                                    ? blk.req_queue_head
                                    : ((blk.req_queue_head > static_cast<uint32_t>(kReqQueueCap))
                                        ? (blk.req_queue_head - static_cast<uint32_t>(kReqQueueCap))
                                        : 0u);
                                for (int r = 0; r < kMaxRanks; ++r) {
                                    if (!hctrls[r]) continue;
                                    if (uint32_t* hrs = g_host_req_reset_seq[r].load(std::memory_order_acquire)) {
                                        volatile uint32_t* vrs = hrs;
                                        vrs[0] = updating_epoch;
                                    }
                                }
                                std::atomic_thread_fence(std::memory_order_release);
                                for (int r = 0; r < kMaxRanks; ++r) {
                                    if (!hctrls[r]) continue;
                                    uint32_t* hrs = g_host_req_reset_seq[r].load(std::memory_order_acquire);
                                    if (hrs) {
                                        volatile uint32_t* vrs = hrs;
                                        vrs[1] = target_head;
                                    }
                                    publish_live_ctrl_ordered(hctrls[r], blk, hrs);
                                }
                                std::atomic_thread_fence(std::memory_order_release);
                                for (int r = 0; r < kMaxRanks; ++r) {
                                    if (!hctrls[r]) continue;
                                    if (uint32_t* hrs = g_host_req_reset_seq[r].load(std::memory_order_acquire)) {
                                        volatile uint32_t* vrs = hrs;
                                        vrs[0] = committed_epoch;
                                    }
                                }
                                g_req_reset_epoch = committed_epoch;
                                g_req_reset_target = target_head;
                            } else {
                                for (int r = 0; r < kMaxRanks; ++r) {
                                    if (!hctrls[r]) continue;
                                    uint32_t* hrs = g_host_req_reset_seq[r].load(std::memory_order_acquire);
                                    publish_live_ctrl_ordered(hctrls[r], blk, hrs);
                                }
                            }
                            g_init_ctrl = blk;
                        }
                        g_ack_ctrl_seq.store(last_ctrl_seq, std::memory_order_release);
                    }
                    if (blk.pack_gen != last_pack_gen && blk.pack_gen > 0) {
                        const bool uploading = (g_swap_status.load(std::memory_order_acquire) == 1u) ||
                            (g_ack_pack_gen.load(std::memory_order_acquire) != g_staged_pack_gen.load(std::memory_order_acquire));
                        if (!uploading && perform_inplace_pack_swap(blk.pack_gen)) {
                            last_pack_gen = blk.pack_gen;
                        }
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
                            if (float* hmb = g_host_moe_bias[r].load(std::memory_order_acquire)) {
                                std::memcpy(hmb, tmp.data(),
                                            static_cast<size_t>(kMaxMoeLayers) * kMaxMoeExperts * sizeof(float));
                            }
                        }
                        g_moe_bias_gen.store(hdr[1]);
                    }
                }
                std::fclose(bf);
            }
            uint32_t init_flags = 0u;
            {
                std::lock_guard<std::mutex> clk(g_ctrl_mu);
                init_flags = g_init_ctrl.flags;
            }
            unsigned long long* hmh0 = g_host_moe_hist[0].load(std::memory_order_acquire);
            if ((init_flags & kFlagHydraMoeTap) != 0u && hmh0) {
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
                            std::fwrite(hmh0 + static_cast<size_t>(l) * kMaxMoeExperts,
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
    std::lock_guard<std::mutex> lk(g_swap_mu);
    if (g_rank_ready[r]) return true;
    init_rad_syms();
    if (!g_rad_dev_alloc || !g_rad_memcpy_async) return false;
    uint32_t init_req_head = 0u;
    uint32_t init_reset_epoch = 0u;
    {
        std::lock_guard<std::mutex> clk(g_ctrl_mu);
        init_req_head = g_init_ctrl.req_queue_head;
        init_reset_epoch = g_req_reset_epoch;
    }
    const StagedPackBuffer& buf = active_pack_buf();
    const uint32_t buf_R = (buf.R > 0) ? buf.R : g_R;
    int64_t pbytes   = static_cast<int64_t>(buf.payload.size() * sizeof(float));
    int64_t bfbytes  = static_cast<int64_t>(buf.exp_bf16.size() * sizeof(uint16_t));
    int64_t nzbytes  = static_cast<int64_t>(buf.layer_nz.size() * sizeof(uint32_t));
    int64_t wbytes   = static_cast<int64_t>(kMaxRowsBuf) * static_cast<int64_t>(buf_R) * sizeof(float);
    int64_t skbytes  = static_cast<int64_t>(kMaxRowsBuf) * kSketchDim * sizeof(float);
    int64_t rnbytes  = static_cast<int64_t>(kSeqTableSz) * kRingDepth * kSketchDim * sizeof(float);
    int64_t spbytes  = static_cast<int64_t>(kSeqTableSz) * static_cast<int64_t>(sizeof(SeqResolvedPolicy));
    int64_t sbytes   = static_cast<int64_t>(kSeqTableSz) * sizeof(int32_t);
    int64_t rbytes   = static_cast<int64_t>(kMaxRowsBuf) * sizeof(int32_t);
    int64_t rsbytes  = static_cast<int64_t>(kMaxRowsBuf) * kMaxSidSlots * sizeof(int32_t);
    int64_t cbytes   = kTotalCounts * static_cast<int64_t>(sizeof(unsigned long long));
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
    // hctrl is populated from the latest g_init_ctrl under g_ctrl_mu right before publishing g_host_ctrl[r].

    // Host-mapped Telemetry counters + PromptLogEntry ring
    void* cm = g_rad_dev_alloc(cbytes, kRadMemHostMapped);
    unsigned long long* hc = cm && g_rad_dev_host_ptr ? static_cast<unsigned long long*>(g_rad_dev_host_ptr(cm)) : nullptr;
    unsigned long long* dc = cm && g_rad_dev_device_ptr ? static_cast<unsigned long long*>(g_rad_dev_device_ptr(cm)) : nullptr;
    if (hc) std::memset(hc, 0, static_cast<size_t>(cbytes));

    void* prm = g_rad_dev_alloc(prbytes, kRadMemHostMapped);
    PromptLogEntry* hpr = prm && g_rad_dev_host_ptr ? static_cast<PromptLogEntry*>(g_rad_dev_host_ptr(prm)) : nullptr;
    PromptLogEntry* dpr = prm && g_rad_dev_device_ptr ? static_cast<PromptLogEntry*>(g_rad_dev_device_ptr(prm)) : nullptr;
    if (hpr) std::memset(hpr, 0, static_cast<size_t>(prbytes));

    void* phm = g_rad_dev_alloc(2 * sizeof(uint32_t), kRadMemHostMapped);
    uint32_t* hph = phm && g_rad_dev_host_ptr ? static_cast<uint32_t*>(g_rad_dev_host_ptr(phm)) : nullptr;
    uint32_t* dph = phm && g_rad_dev_device_ptr ? static_cast<uint32_t*>(g_rad_dev_device_ptr(phm)) : nullptr;
    if (hph) {
        hph[0] = 0u; // published prompt_ring_head
        hph[1] = 0u; // write-reservation index
    }
    unsigned long long* dpsb = static_cast<unsigned long long*>(
        g_rad_dev_alloc(sizeof(unsigned long long), kRadMemDevice));
    const unsigned long long zero_busy = 0ULL;
    if (dpsb) g_rad_memcpy_async(dpsb, &zero_busy, sizeof(zero_busy), stream);

    uint32_t* drt = static_cast<uint32_t*>(g_rad_dev_alloc(3 * sizeof(uint32_t), kRadMemDevice));
    uint32_t init_req_state[3] = { init_req_head, 0u, init_reset_epoch };
    if (drt) g_rad_memcpy_async(drt, init_req_state, 3 * sizeof(uint32_t), stream);

    void* rsm = g_rad_dev_alloc(3 * sizeof(uint32_t), kRadMemHostMapped);
    uint32_t* hrs = rsm && g_rad_dev_host_ptr ? static_cast<uint32_t*>(g_rad_dev_host_ptr(rsm)) : nullptr;
    uint32_t* drs = rsm && g_rad_dev_device_ptr ? static_cast<uint32_t*>(g_rad_dev_device_ptr(rsm)) : nullptr;
    if (hrs) {
        hrs[0] = 0u; // req_reset_epoch (odd/even reset seqlock)
        hrs[1] = 0u; // target_head (valid for hrs[0])
        hrs[2] = 0u; // req_pub_seq (odd/even publish seqlock for all ctrl/req_queue writes)
    }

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
    g_dev_moe_bias[r] = dmb;
    g_dev_moe_bias_scratch[r] = dmbs;
    g_dev_moe_hist[r] = dmh;

    if (!dp || !dw || !dsk || !drn || !sp || !sg || !sh || !sl || !ss || !sr ||
        !rg || !rs || !rc || !rf || !rsl || !dctrl || !dc || !drt) {
        std::fprintf(stderr, "opencast_tap v2.1: rad_dev_alloc failed on rank %d\n", r);
        return false;
    }
    if (g_rad_memcpy_async(dp, buf.payload.data(), pbytes, stream) != 0) return false;
    if (dbf && bfbytes > 0 && g_rad_memcpy_async(dbf, buf.exp_bf16.data(), bfbytes, stream) != 0) return false;
    if (dnz && nzbytes > 0 && g_rad_memcpy_async(dnz, buf.layer_nz.data(), nzbytes, stream) != 0) return false;
    // A cache hit can be the first observed prefill for a slot. Its pin and
    // OOD flags must be defined before the tracker reads them.
    static const std::vector<SeqResolvedPolicy> z_pol(kSeqTableSz);
    if (g_rad_memcpy_async(sp, z_pol.data(), spbytes, stream) != 0) return false;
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

    if (g_dev_pack_cap_bytes == 0 || static_cast<size_t>(pbytes) < g_dev_pack_cap_bytes)
        g_dev_pack_cap_bytes = static_cast<size_t>(pbytes);
    if (g_dev_exp_bf16_cap_bytes == 0 || static_cast<size_t>(bfbytes) < g_dev_exp_bf16_cap_bytes)
        g_dev_exp_bf16_cap_bytes = static_cast<size_t>(bfbytes);
    if (g_dev_layer_nz_cap_bytes == 0 || static_cast<size_t>(nzbytes) < g_dev_layer_nz_cap_bytes)
        g_dev_layer_nz_cap_bytes = static_cast<size_t>(nzbytes);
    if (g_dev_outw_cap_R == 0 || buf_R < g_dev_outw_cap_R) g_dev_outw_cap_R = buf_R;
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
    g_dev_ctrl[r] = dctrl;
    g_dev_counts[r] = dc;
    g_dev_prompt_ring[r] = dpr;
    g_dev_prompt_head[r] = dph;
    g_dev_prompt_slot_busy[r] = dpsb;
    g_prompt_seq_floor[r].store(0u, std::memory_order_release);
    g_dev_req_tail[r] = drt;
    g_dev_req_reset_seq[r] = drs;
    RankPackMeta init_meta{};
    init_meta.R = buf_R;
    init_meta.R_dom = buf.R_dom;
    init_meta.mlp_scale = buf.mlp_scale;
    init_meta.val_bias = buf.val_bias;
    init_meta.min_score = buf.min_score;
    init_meta.soft_temp = buf.soft_temp;
    init_meta.soft_min_p = buf.soft_min_p;
    init_meta.ood_max = buf.ood_max;
    init_meta.soft_topk = buf.soft_topk;
    g_rank_pack_meta[r] = init_meta;
    g_rank_pack_gen[r] = g_staged_pack_gen.load(std::memory_order_acquire);
    if (r == 0) g_R_telem.store(init_meta.R, std::memory_order_release);
    // Publish all sibling host-mapped pointers BEFORE g_host_ctrl[r] (release) so live_watcher_loop
    // acquiring g_host_ctrl[r] != nullptr is guaranteed to see valid reset/telemetry pointers.
    // Populate hctrl/hrs and publish g_host_req_reset_seq[r]/g_host_ctrl[r] under g_ctrl_mu
    // (lock order: g_swap_mu -> g_ctrl_mu) so any ctrl_seq update arriving during alloc/H2D upload
    // is either already captured in g_init_ctrl (and g_req_reset_epoch/g_req_reset_target) or waits
    // for this lock and immediately sees g_host_ctrl[r] != nullptr.
    g_host_moe_bias[r].store(hmb, std::memory_order_release);
    g_host_moe_hist[r].store(hmh, std::memory_order_release);
    g_host_counts[r].store(hc, std::memory_order_release);
    g_host_prompt_ring[r].store(hpr, std::memory_order_release);
    g_host_prompt_head[r].store(hph, std::memory_order_release);
    {
        std::lock_guard<std::mutex> clk(g_ctrl_mu);
        if (hctrl) {
            std::memcpy(hctrl, &g_init_ctrl, sizeof(LiveCtrlBlock));
        }
        if (hrs) {
            volatile uint32_t* vrs = hrs;
            vrs[0] = g_req_reset_epoch;
            vrs[1] = g_req_reset_target;
            vrs[2] = 0u;
        }
        std::atomic_thread_fence(std::memory_order_release);
        g_host_req_reset_seq[r].store(hrs, std::memory_order_release);
        g_host_ctrl[r].store(hctrl, std::memory_order_release);
    }
    g_rank_ready[r] = true;
    maybe_update_pack_ack_locked(g_rank_pack_gen[r]);
    std::fprintf(stderr, "opencast_tap v2.1: initialized rank %d (pack=%.2f MB, live_ctrl=%s, prompt_ring=%s)\n",
                 r, pbytes / (1024.0 * 1024.0), hctrl ? "on" : "off", hpr ? "on" : "off");
    return true;
}

static int64_t tensor_numel(const RadTensor* t) {
    if (!t || !t->data || t->rank <= 0) return 0;
    int64_t n = 1;
    for (uint32_t d = 0; d < t->rank; ++d) n *= t->shape[d];
    return n;
}

static void handle_gdp_track(int kind, const RadArgs* a, RadStream stream) {
    if (!g_pack_loaded || !a) return;
    int r = a->rank;
    if (r < 0 || r >= kMaxRanks) return;
    const bool is_chunk = (kind == 13);
    if (is_chunk) { if (g_gdp_chunk_cap[r]) return; }
    else { if (g_gdp_upd_cap[r]) return; }
    if (!ensure_rank_buffers(r, stream)) return;

    // Upload any staged Hot-Swap OCRV pack ONLY at step boundary (layer 0) so a swap never
    // occurs mid-step and tears out_w stride or cross-layer steering weights.
    if (g_rank_layer[r] == 0) {
        std::lock_guard<std::mutex> lk(g_swap_mu);
        maybe_upload_staged_pack_locked(r, stream);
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

    const int32_t mixed_row_off = (is_chunk && g_gdp_upd_cap[r]) ? static_cast<int32_t>(g_gdp_upd_rows[r]) : 0;

    hipLaunchKernelGGL(
        ocast_v21_gdp_track_kernel, dim3(1), dim3(1), 0, reinterpret_cast<hipStream_t>(stream),
        is_chunk ? 1 : 0, mixed_row_off, total_rows,
        t_sid ? t_sid->data : nullptr, t_sid ? static_cast<int>(t_sid->dtype) : RAD_I32, n_sid, sid_stride,
        t_cu  ? t_cu->data  : nullptr, t_cu  ? static_cast<int>(t_cu->dtype)  : RAD_I32, n_seqs,
        t_acc ? t_acc->data : nullptr, t_acc ? static_cast<int>(t_acc->dtype) : RAD_I32, n_acc,
        t_hi  ? t_hi->data  : nullptr, t_hi  ? static_cast<int>(t_hi->dtype)  : RAD_I32, n_hi,
        g_dev_seq_gen[r], g_dev_seq_head[r], g_dev_seq_len[r], g_dev_seq_streak[r],
        g_dev_seq_ring[r], g_dev_seq_routed[r], g_dev_seq_pol[r], g_dev_ctrl[r], g_dev_req_tail[r],
        g_dev_req_reset_seq[r],
        g_dev_row_gen[r], g_dev_row_sid[r], g_dev_row_commit[r], g_dev_row_route_flag[r],
        g_dev_row_sids[r], g_dev_counts[r], r == 0 ? 1 : 0);
    if (is_chunk) g_gdp_chunk_cap[r] = true;
    else { g_gdp_upd_cap[r] = true; g_gdp_upd_rows[r] = total_rows; }
}

static void maybe_route_and_steer(int idx, const RadArgs* a, RadStream stream) {
    if (!g_pack_loaded || !a) return;
    int r = a->rank;
    if (r < 0 || r >= kMaxRanks) return;
    int kind = g_wrap_kind[idx];
    if (kind >= 10) { handle_gdp_track(kind, a, stream); return; }

    int64_t li = g_rank_layer[r];
    if (kind == 2) {
        g_rank_layer[r] = 0;
        g_rank_moe_layer[r] = 0;
        g_gdp_chunk_cap[r] = false;
        g_gdp_upd_cap[r] = false;
        g_gdp_upd_rows[r] = 0;
        ++g_rank_steps[r];
    } else {
        g_rank_layer[r] = li + 1;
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

    if (!ensure_rank_buffers(r, stream)) return;

    // Upload any staged Hot-Swap OCRV pack ONLY at step boundary (li == 0) so a swap never
    // occurs mid-step and tears out_w stride or cross-layer steering weights.
    DeviceRouterPack dp{};
    {
        std::lock_guard<std::mutex> lk(g_swap_mu);
        if (li == 0) maybe_upload_staged_pack_locked(r, stream);
        dp = make_device_pack(r, g_dev_pack[r]);
    }
    if (is_router_layer) {
        hipLaunchKernelGGL(
            ocast_v21_route_prompt_kernel,
            dim3(static_cast<unsigned int>(rows)), dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream),
            static_cast<const uint16_t*>(st->data), row_stride,
            g_dev_row_gen[r], g_dev_row_sid[r], g_dev_row_route_flag[r], g_dev_row_sids[r],
            dp, g_dev_ctrl[r], g_dev_seq_routed[r], g_dev_seq_pol[r], g_dev_counts[r],
            g_dev_prompt_ring[r], g_dev_prompt_head[r], g_dev_prompt_slot_busy[r], r == 0 ? 1 : 0);
        hipLaunchKernelGGL(
            ocast_v21_mid_decode_update_kernel,
            dim3(static_cast<unsigned int>(rows)), dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream),
            static_cast<const uint16_t*>(st->data), row_stride,
            g_dev_row_gen[r], g_dev_row_sid[r], g_dev_row_route_flag[r], g_dev_row_sids[r],
            g_dev_seq_pol[r], g_dev_ctrl[r], dp, g_dev_counts[r], r == 0 ? 1 : 0);
        hipLaunchKernelGGL(
            ocast_v21_l22_weights_and_sketch_kernel,
            dim3(static_cast<unsigned int>(rows)), dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream),
            static_cast<const uint16_t*>(st->data), row_stride,
            g_dev_row_gen[r], g_dev_row_sid[r], g_dev_seq_pol[r], g_dev_ctrl[r],
            dp, g_dev_row_sketch[r], g_dev_outw[r]);
        hipLaunchKernelGGL(
            ocast_v21_rep_detect_kernel,
            dim3(1), dim3(kSketchDim), 0, reinterpret_cast<hipStream_t>(stream),
            rows, g_dev_row_gen[r], g_dev_row_sid[r], g_dev_row_commit[r], g_dev_row_sids[r], g_dev_row_sketch[r],
            g_dev_seq_ring[r], g_dev_seq_head[r], g_dev_seq_len[r], g_dev_seq_streak[r],
            g_dev_seq_pol[r], g_dev_ctrl[r], dp, g_dev_outw[r], g_dev_counts[r], r == 0 ? 1 : 0);
    }
    if (is_steer_layer) {
        hipLaunchKernelGGL(
            ocast_v21_live_steer_bf16_kernel,
            dim3(static_cast<unsigned int>(rows), dp.hc_streams), dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream),
            static_cast<uint16_t*>(st->data), row_stride,
            g_dev_row_gen[r], g_dev_row_sid[r], g_dev_row_commit[r], g_dev_seq_pol[r], g_dev_ctrl[r],
            g_dev_outw[r], dp.exp_bank, dp.exp_bf16, dp.layer_nz, dp.R, dp.L, dp.D, dp.router_layer,
            dp.hc_streams, dp.stream_dim, static_cast<uint32_t>(li),
            g_dev_counts[r], r == 0 ? 1 : 0);
    } else {
        hipLaunchKernelGGL(
            ocast_v21_prefill_early_ablate_bf16_kernel,
            dim3(static_cast<unsigned int>(rows), dp.hc_streams), dim3(kThreads), 0, reinterpret_cast<hipStream_t>(stream),
            static_cast<uint16_t*>(st->data), row_stride,
            g_dev_row_gen[r], g_dev_row_sid[r], g_dev_row_commit[r], g_dev_seq_pol[r], g_dev_ctrl[r], dp.exp_bank, dp.R, dp.L, dp.D, dp.router_layer,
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
    int r = a->rank;
    if (r < 0 || r >= kMaxRanks) return g_orig_launch[K](a, stream);
    if (!ensure_rank_buffers(r, stream)) return g_orig_launch[K](a, stream);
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
        for (uint32_t d = 0; d < a->t[ids_idx].rank; ++d) ne *= a->t[ids_idx].shape[d];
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
constexpr size_t kMaxKernels = 512;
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
        std::fprintf(stderr, "  Hint: set OPENCAST_REAL_NEMO_SO=/path/to/libr4d_nemochonk.so\n");
        return;
    }
    std::fprintf(stderr, "opencast_tap v7.0: wrapping %s\n", loaded_path.c_str());

    g_abi_ver       = reinterpret_cast<AbiVerFn>(dlsym(g_real, "rad_plugin_abi_version"));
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
    if (const char* v = std::getenv("OPENCAST_ROUTER_PACK"); v && *v) g_pack_path = v;
    if (const char* v = std::getenv("OPENCAST_LIVE_CTRL"); v && *v) g_ctrl_path = v;
    if (const char* v = std::getenv("OPENCAST_LIVE_TELEM"); v && *v) g_telem_path = v;
    if (const char* v = std::getenv("OPENCAST_PACK_SWAP_PATH"); v && *v) g_pack_swap_path = v;

    if (!g_pack_path.empty()) load_initial_pack(g_pack_path.c_str());
    init_default_ctrl(g_init_ctrl);
    g_req_reset_epoch = 0u;
    g_req_reset_target = 0u;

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
    std::fprintf(stderr, "opencast_tap v7.0 ready (%d kernels, %d wres + %d gdp wrapped, ctrl=%s telem=%s)\n",
                 n, wrapped_wres, wrapped_gdp,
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
    int rc = g_real ? (g_open ? g_open() : 0) : -1;
    if (rc == 0) start_watcher_once();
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
