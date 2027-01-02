// Shared by the HIP tap and the host-side controller regression tests.
// Only SeqResolvedPolicy is private device state. All wire types come from Protocol v4.
#pragma once
#include "ocrv_protocol.h"
#include <cmath>

#if defined(__HIPCC__) || defined(__HIP__)
#define OCAST_HEAD_INLINE __device__ __forceinline__
#else
#define OCAST_HEAD_INLINE inline
#endif

namespace ocast::v4 {

constexpr int kRingDepth = 16;
constexpr int kSketchDim = 64;
constexpr uint32_t kSeqTableSz = 512;
constexpr uint32_t kSeqMask = kSeqTableSz - 1;
constexpr int kMaxSidSlots = 6;
constexpr uint32_t kPinFlagPinned = 0x80000000u;
constexpr uint32_t kPinFlagPrefillFresh = 0x40000000u;
constexpr uint32_t kPinFlagRefLatched = 0x20000000u;
constexpr uint32_t kPinFlagStock = 0x10000000u;  // Private to a sequence. Cleared on fresh prefill.
constexpr uint32_t kPinFlagInitActiveSeen = 0x08000000u; // Private diagnostic: initial L22 route was active.
constexpr uint32_t kPinFlagActiveGe16Seen = 0x04000000u; // Private diagnostic: active sequence reached gen >= 16.
constexpr uint32_t kPinFlagFirstMidSeen   = 0x02000000u; // Private diagnostic: sequence ran its first mid-decode check.
constexpr uint32_t kPinFlagDiagMask = kPinFlagInitActiveSeen | kPinFlagActiveGe16Seen | kPinFlagFirstMidSeen;

enum MidDecodeOutcome : uint32_t {
    kMidOutcomeNone          = 0u,
    kMidOutcomeValidUpdate   = 1u,
    kMidOutcomeLatchHopfield = 2u,
    kMidOutcomeLatchDrift    = 3u,
    kMidOutcomeLatchOther    = 4u,
};

// Diagnostic bitfield logged in PromptLogEntry::route_diag (bits 8..15 store winner_proto, 0xFF=none).
constexpr uint32_t kRouteDiagPackOod        = 1u << 0;
constexpr uint32_t kRouteDiagHopfieldRej    = 1u << 1;
constexpr uint32_t kRouteDiagProtoStockGate = 1u << 2;
constexpr uint32_t kRouteDiagProtoBankMask  = 1u << 3;
constexpr uint32_t kRouteDiagAlphaActive    = 1u << 4;
constexpr uint32_t kRouteDiagDeferredStep   = 1u << 5;
constexpr uint32_t kRouteDiagWinnerShift    = 8u;
constexpr uint32_t kRouteDiagWinnerNone     = 0xFFu;

OCAST_HEAD_INLINE float head_rsqrt(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return rsqrtf(x);
#else
    return 1.0f / sqrtf(x);
#endif
}

// Private per-sequence state, replicated to the speculative slots of this request.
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
    float    target_gate; // Last accepted confidence for auxiliary PI and pulse targets.
    uint32_t req_epoch;   // Monotonic request generation assigned on fresh prefill; prevents cross-request sibling hijack.
    uint32_t req_tag;     // Low 32 bits of RequestPolicySlot::req_seq for 1:1 PromptLogEntry matching under concurrency.
    uint32_t bank_suppress_mask; // Per-request hard bank suppression latched on initial L22 prototype winner.
    uint32_t route_diag_flags;   // Per-request routing diagnostics (deferred, pack_ood, hopfield_rej, proto_gate, winner).
    float    gen_start_ema;      // Float shadow to avoid discrete int32 EMA rounding stall.
    float    rep_streak_ema;     // Float shadow to avoid discrete int32 EMA rounding stall.
};

OCAST_HEAD_INLINE float effective_refusal_abl_thr(const LiveCtrlBlock* ctrl) {
    const float raw = ctrl ? ctrl->refusal_abl_thr : 0.0f;
    return (std::isfinite(raw) && raw > 0.005f) ? fminf(0.85f, raw) : 0.06f;
}

OCAST_HEAD_INLINE void snapshot_seq_bases(SeqResolvedPolicy& dst) {
    dst.target_gate = 1.0f;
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
    dst.gen_start_ema       = static_cast<float>(dst.gen_start);
    dst.rep_streak_ema      = static_cast<float>(dst.rep_streak_thr);
}

OCAST_HEAD_INLINE void copy_route_to_seq(const RoutePolicy& src, SeqResolvedPolicy& dst) {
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
    dst.bank_suppress_mask = 0u;
    dst.route_diag_flags = (kRouteDiagWinnerNone << kRouteDiagWinnerShift);
    for (int i = 0; i < kSketchDim; ++i) dst.chunk_acc[i] = 0.0f;
    snapshot_seq_bases(dst);
}

OCAST_HEAD_INLINE bool sequence_enabled(uint32_t pin_flags, bool master) {
    if (pin_flags & kPinFlagStock) return false;
    return (pin_flags & kPinFlagPinned) ? (pin_flags & kReqFlagMaster) != 0u : master;
}

// A pinned, exact request with no head explicitly selects a fixed action.
OCAST_HEAD_INLINE bool uses_hopfield_policy(const LiveCtrlBlock& ctrl, uint32_t pin_flags) {
    constexpr uint32_t mask = kPinFlagPinned | kReqFlagPinExact | kReqFlagAlphaHead;
    return ctrl.router_mode == kRouterHopfieldEnergy &&
           (pin_flags & mask) != (kPinFlagPinned | kReqFlagPinExact);
}

// Before the first routing decision, shared prefill ablation would mutate the KV
// cache even for prompts later rejected at the router layer.
OCAST_HEAD_INLINE bool skip_early_steering(const LiveCtrlBlock& ctrl, const SeqResolvedPolicy& rp, int gen) {
    return (rp.pin_flags & kPinFlagStock) ||
           (uses_hopfield_policy(ctrl, rp.pin_flags) && (gen <= 1 || !rp.p0_valid));
}

// This optional bias has one value per expert for the entire batch. There is no
// per-request mask, so it must stay off in Hopfield mode even before routing.
OCAST_HEAD_INLINE bool allow_shared_moe_bias(const LiveCtrlBlock* ctrl) {
    return ctrl && ctrl->router_mode != kRouterHopfieldEnergy &&
           (ctrl->flags & kFlagMasterEnable) && (ctrl->flags & kFlagHydraMoeRouter);
}

// A true result asks the caller to publish the cleared state to all speculative
// slots. A rejected mid-decode update must never leave the previous EMA in place.
OCAST_HEAD_INLINE bool latch_stock(SeqResolvedPolicy& rp) {
    const uint32_t epoch = rp.req_epoch;
    const uint32_t diag = rp.route_diag_flags & ~kRouteDiagAlphaActive;
    const uint32_t keep_diag_flags = rp.pin_flags & kPinFlagDiagMask;
    rp = SeqResolvedPolicy{};
    rp.pin_flags = kPinFlagStock | keep_diag_flags;
    rp.req_epoch = epoch;
    rp.route_diag_flags = diag;
    return true;
}

// The sigmoid still attenuates in-domain predictions. At and beyond the
// calibrated boundary reject the whole policy, including every base and meta row.
OCAST_HEAD_INLINE bool hopfield_membership(
    const LiveCtrlBlock& ctrl, const float* p_vec, float* phi, int& count, float& gate, int& winner_proto) {
    winner_proto = -1;
    if (ctrl.hopfield_n_protos == 0u || ctrl.hopfield_n_protos > kHopfieldProtos ||
        !std::isfinite(ctrl.hopfield_beta)) return false;
    count = static_cast<int>(ctrl.hopfield_n_protos);
    float p_sq = 0.0f;
    for (int j = 0; j < kProjDim; ++j) p_sq += p_vec[j] * p_vec[j];
    if (!std::isfinite(p_sq) || p_sq <= 1e-12f) return false;

    const float inv_p = head_rsqrt(p_sq);
    float p_hat[kProjDim];
    for (int j = 0; j < kProjDim; ++j) p_hat[j] = p_vec[j] * inv_p;
    const float beta = fmaxf(0.5f, fminf(64.0f, ctrl.hopfield_beta));
    float max_s = -1e30f;
    int best_m = -1;
    for (int m = 0; m < count; ++m) {
        float dot = 0.0f;
        for (int j = 0; j < kProjDim; ++j) dot += p_hat[j] * ctrl.hopfield_K[m][j];
        const float sc = dot * beta;
        phi[m] = sc;
        if (sc > max_s) {
            max_s = sc;
            best_m = m;
        }
    }
    winner_proto = best_m;
    float sum_e = 0.0f;
    for (int m = 0; m < count; ++m) {
        phi[m] = expf(phi[m] - max_s);
        sum_e += phi[m];
    }
    if (!std::isfinite(sum_e) || sum_e <= 1e-12f) return false;
    const float energy = -(max_s + logf(sum_e / static_cast<float>(count))) / beta;
    const float threshold = ctrl.hopfield_energy_thr;
    if (!std::isfinite(energy) || !std::isfinite(threshold)) return false;
    gate = 1.0f;
    if (threshold < -1e-4f) {
        if (energy >= threshold) return false;
        const float temp = fmaxf(0.01f, ctrl.hopfield_energy_temp);
        const float z = fmaxf(-20.0f, (energy - threshold) / temp);
        gate = 1.0f / (1.0f + expf(z));
    }
    const float inv_sum = 1.0f / sum_e;
    for (int m = 0; m < count; ++m) phi[m] *= inv_sum;
    return true;
}

OCAST_HEAD_INLINE bool apply_dynamic_heads_to_seq(
    SeqResolvedPolicy& rp,
    const LiveCtrlBlock* ctrl,
    const float* p_vec,
    uint32_t pack_R,
    bool is_mid_decode,
    int32_t cur_gen = 0,
    float cos_l22_ref = 0.0f,
    bool pack_ood = false,
    uint32_t* out_mid_outcome = nullptr) {
    if (out_mid_outcome) *out_mid_outcome = kMidOutcomeNone;
    if (rp.pin_flags & kPinFlagStock) return false;
    const bool pinned = (rp.pin_flags & kPinFlagPinned) != 0u;
    if (pinned && !(rp.pin_flags & kReqFlagMaster)) return false;
    const bool use_hopfield = uses_hopfield_policy(*ctrl, rp.pin_flags);
    if (ctrl->router_mode == kRouterHopfieldEnergy && !use_hopfield) return false;
    float hop_phi[kHopfieldProtos];
    float hop_ood_gate = 1.0f;
    int hop_M = 0;
    int hop_winner = -1;
    // Safety precedes blend, masks, the minimum decode age and both heads.
    if (use_hopfield) {
        const bool hop_ok = hopfield_membership(*ctrl, p_vec, hop_phi, hop_M, hop_ood_gate, hop_winner);
        if (!is_mid_decode) {
            const uint32_t keep_def = rp.route_diag_flags & kRouteDiagDeferredStep;
            const uint32_t w_enc = (hop_winner >= 0 && hop_winner < kHopfieldProtos)
                ? (static_cast<uint32_t>(hop_winner) << kRouteDiagWinnerShift)
                : (kRouteDiagWinnerNone << kRouteDiagWinnerShift);
            rp.route_diag_flags = keep_def | w_enc;
            if (pack_ood) rp.route_diag_flags |= kRouteDiagPackOod;
            if (!hop_ok) rp.route_diag_flags |= kRouteDiagHopfieldRej;
        }
        if (pack_ood || !hop_ok) {
            if (is_mid_decode && out_mid_outcome) {
                *out_mid_outcome = (!hop_ok) ? kMidOutcomeLatchHopfield : kMidOutcomeLatchOther;
            }
            return latch_stock(rp);
        }
        if (!is_mid_decode && hop_winner >= 0 && hop_winner < kHopfieldProtos) {
            const uint32_t wbit = (1u << static_cast<uint32_t>(hop_winner));
            if ((ctrl->hopfield_stock_proto_mask & wbit) != 0u) {
                rp.route_diag_flags |= kRouteDiagProtoStockGate;
                return latch_stock(rp);
            }
            if ((ctrl->hopfield_suppress_proto_mask & wbit) != 0u && ctrl->hopfield_suppress_bank_mask != 0u) {
                rp.bank_suppress_mask = ctrl->hopfield_suppress_bank_mask;
                rp.route_diag_flags |= kRouteDiagProtoBankMask;
            }
        }
    }
    const bool allow_heads = is_mid_decode || !pinned || (rp.pin_flags & kReqFlagAlphaHead);
    if (pack_ood || (!allow_heads && !use_hopfield)) return false;

    bool did_any = false;
    const bool use_h1 = ((ctrl->flags & kFlagHydraMudecOod) != 0u);
    const bool use_h3 = ((ctrl->flags & kFlagHydraDeadzone) != 0u);

    float eta = is_mid_decode ? fminf(1.0f, fmaxf(0.01f, ctrl->decode_ema)) : 1.0f;
    // H1: Mid-decode cosine-drift OOD damping (or 2026 Spherical Steering vMF confidence gate, arXiv:2602.08169)
    if (is_mid_decode && (use_h1 || ((ctrl->flags & kFlagHydraVmfGate) != 0u)) && rp.p0_valid != 0u) {
        float dot = 0.0f, n0 = 0.0f, n1 = 0.0f;
        for (int j = 0; j < kProjDim; ++j) {
            dot += rp.p0_proj[j] * p_vec[j];
            n0 += rp.p0_proj[j] * rp.p0_proj[j];
            n1 += p_vec[j] * p_vec[j];
        }
        float csim = (n0 > 1e-12f && n1 > 1e-12f) ? (dot * head_rsqrt(n0 * n1)) : 0.0f;
        if ((ctrl->flags & kFlagHydraVmfGate) != 0u) {
            // Closed-form von Mises-Fisher (vMF) smooth probabilistic confidence gate (kappa = 8.0, center = 0.45)
            float vmf_gate = 1.0f / (1.0f + expf(-8.0f * (csim - 0.45f)));
            if (vmf_gate < 0.02f) {
                if (use_hopfield) {
                    if (out_mid_outcome) *out_mid_outcome = kMidOutcomeLatchDrift;
                    return latch_stock(rp);
                }
                return false;
            }
            eta *= vmf_gate;
        } else {
            float floor_c = ctrl->mid_ood_cos_min;
            float damp = fminf(1.0f, fmaxf(0.0f, (csim - floor_c) / fmaxf(0.15f, 0.70f - floor_c)));
            if (damp < 1e-4f) {
                if (use_hopfield) {
                    if (out_mid_outcome) *out_mid_outcome = kMidOutcomeLatchDrift;
                    return latch_stock(rp);
                }
                return false;
            }
            eta *= damp;
        }
    }

    // An exact request that opted into prompt routing can still be rejected.
    // Its in-domain weights stay fixed. A warm-up window only defers updates.
    if (pinned && is_mid_decode && (rp.pin_flags & kReqFlagPinExact)) return false;
    if (is_mid_decode && use_h3 && ctrl->min_mid_decode_gen > 0u && cur_gen < static_cast<int32_t>(ctrl->min_mid_decode_gen)) {
        return false;
    }

    const int lim = (pack_R > 0u && pack_R < static_cast<uint32_t>(kMaxBanks))
        ? static_cast<int>(pack_R)
        : kMaxBanks;
    const uint32_t a_mask = (use_h1 && ctrl->alpha_active_mask != 0u) ? ctrl->alpha_active_mask : 0xFFFFFFFFu;
    const uint32_t m_mask = (use_h1 && ctrl->meta_active_mask != 0u) ? ctrl->meta_active_mask : 0xFFu;

    // A meta or phase override replaces a target. Preserve pre-update EMA unconditionally
    // so neither Hopfield nor Continuous mode advances the same bank twice per sample.
    const bool meta_ref_on = allow_heads && ctrl->meta_head_enabled != 0u &&
                             ctrl->meta_head_blend > 1e-5f && ((m_mask >> 7) & 1u) != 0u;
    float prev_ref_alpha[kMaxBanks];
    if (meta_ref_on) {
        for (int k = 0; k < lim; ++k) prev_ref_alpha[k] = rp.bank_alpha[k];
    }
    const float prev4 = rp.bank_alpha[4];
    float raw4 = prev4;
    rp.target_gate = hop_ood_gate;

    // 1. 32-Bank Continuous AlphaHead (Linear Ridge OR Modern Hopfield Energy Net) + Top-K + H3 Dead-Zone
    const bool alpha_on = allow_heads && ctrl->alpha_head_enabled != 0u && ctrl->alpha_head_blend > 1e-5f;
    if (alpha_on || use_hopfield) {
        const float beta_a = fminf(1.0f, fmaxf(0.0f, ctrl->alpha_head_blend));
        float target_a[kMaxBanks];
        for (int k = 0; k < kMaxBanks; ++k) {
            if (k < lim) {
                if (!alpha_on || ((a_mask >> k) & 1u) == 0u) {
                    // Inactive rows use the base as their ungated target.
                    target_a[k] = rp.base_bank_alpha[k];
                } else {
                    float pred = 0.0f;
                    if (use_hopfield) {
                        pred = ctrl->hopfield_b[k];
                        for (int m = 0; m < hop_M; ++m) pred += ctrl->hopfield_V[k][m] * hop_phi[m];
                        pred = fmaxf(ctrl->alpha_head_min[k], fminf(ctrl->alpha_head_max[k], pred));
                    } else {
                        pred = ctrl->alpha_head_b[k];
                        for (int j = 0; j < kProjDim; ++j) pred += ctrl->alpha_head_W[k][j] * p_vec[j];
                        pred = fmaxf(ctrl->alpha_head_min[k], fminf(ctrl->alpha_head_max[k], pred));
                    }
                    target_a[k] = (1.0f - beta_a) * rp.base_bank_alpha[k] + beta_a * pred;
                }
            } else {
                target_a[k] = 0.0f;
            }
        }
        raw4 = target_a[4];
        const uint32_t topk = alpha_on ? ctrl->active_topk : 0u;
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
        const float dz = (alpha_on && use_h3) ? ctrl->deadzone_thr : 0.0f;
        for (int k = 0; k < kMaxBanks; ++k) {
            // Gate the full blend once, including base-only rows and B4/B5.
            // Neither the saved base nor the previous EMA is attenuated again.
            float v = (1.0f - eta) * rp.bank_alpha[k] + eta * (hop_ood_gate * target_a[k]);
            if (dz > 0.0f && k != 4 && k != 5 && (((rp.ablation_mask >> k) & 1u) == 0u) && fabsf(v) < dz) {
                v = 0.0f;
            }
            rp.bank_alpha[k] = v;
        }
        // H3: Enforce safety L1/Linf budget (`max_abs_alpha`) across non-governor, non-ablated banks
        if (alpha_on && use_h3 && rp.max_abs_alpha > 1e-4f) {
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
        // Enforce per-request latched bank suppression AFTER top-k and budget scaling so no weight
        // is redistributed to other banks, and persist suppression across all mid-decode updates.
        if (rp.bank_suppress_mask != 0u) {
            for (int k = 0; k < kMaxBanks; ++k) {
                if ((rp.bank_suppress_mask >> k) & 1u) {
                    rp.bank_alpha[k] = 0.0f;
                    rp.base_bank_alpha[k] = 0.0f;
                }
            }
        }
        did_any = true;
    }

    // 2. 8-Output Continuous MetaHead (Layer-Depth EQ, Thinking Brake, Anti-Loop, Dynamic Refusal Ablation)
    if (allow_heads && ctrl->meta_head_enabled != 0u && ctrl->meta_head_blend > 1e-5f) {
        // Timing, thresholds and band weights interpolate toward their base,
        // not toward zero (zeroing a brake onset would engage it earlier).
        const float meta_blend = fminf(1.0f, fmaxf(0.0f, ctrl->meta_head_blend));
        const float beta_m = meta_blend * hop_ood_gate;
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
            const float cur_gs = (rp.gen_start_ema > 0.0f) ? rp.gen_start_ema : static_cast<float>(rp.gen_start);
            rp.gen_start_ema = (1.0f - eta) * cur_gs + eta * t_gs;
            rp.gen_start = static_cast<int32_t>(rp.gen_start_ema + 0.5f);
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
            const float cur_rs = (rp.rep_streak_ema > 0.0f) ? rp.rep_streak_ema : static_cast<float>(rp.rep_streak_thr);
            rp.rep_streak_ema = (1.0f - eta) * cur_rs + eta * t_rs;
            rp.rep_streak_thr = static_cast<int32_t>(rp.rep_streak_ema + 0.5f);
        }
        if ((m_mask >> 6) & 1u) {
            float t_rcos = fmaxf(0.65f, fminf(0.995f, rp.base_rep_cos_thr + beta_m * m[6]));
            rp.rep_cos_thr = (1.0f - eta) * rp.rep_cos_thr + eta * t_rcos;
        }
        // 7: Dynamic Oscillation-Free Subspace & Early-Layer Global Ablation strictly on B3 / configured ablation_mask
        // (never hardcode bank 16u, which is guardrail_obedience in 18/22-bank packs and OOB in 14-bank packs).
        if ((m_mask >> 7) & 1u) {
            const bool cond_abl = ((ctrl->flags & kFlagConditionalAbl) != 0u);
            const float thr = effective_refusal_abl_thr(ctrl);
            const float t_meta = fmaxf(0.0f, fminf(2.50f, meta_blend * m[7]));
            const uint32_t lim_mask = (lim >= kMaxBanks) ? 0xFFFFFFFFu : ((1u << lim) - 1u);
            const uint32_t ref_bits = (rp.base_ablation_mask | ((lim > 3) ? (1u << 3) : 0u)) & lim_mask;
            if (ref_bits != 0u) {
                float t_probe = 0.0f;
                if (cond_abl && cos_l22_ref > thr) {
                    const float g = fminf(1.0f, (cos_l22_ref - thr) / 0.03f);
                    float tgt_amp = 1.0f;
                    for (int k = 0; k < lim; ++k) {
                        if (((ref_bits >> k) & 1u) != 0u && rp.base_bank_alpha[k] > tgt_amp) {
                            tgt_amp = rp.base_bank_alpha[k];
                        }
                    }
                    t_probe = tgt_amp * g;
                }
                const float t_ref = fmaxf(t_meta, t_probe);
                if ((cond_abl && t_probe > 1e-4f) || (t_meta >= thr)) {
                    rp.ablation_mask = (rp.ablation_mask & lim_mask) | ref_bits;
                    for (int k = 0; k < lim; ++k) {
                        if (((ref_bits >> k) & 1u) == 0u) continue;
                        const float tgt_k = hop_ood_gate * fmaxf(rp.base_bank_alpha[k], t_ref);
                        rp.bank_alpha[k] = (1.0f - eta) * prev_ref_alpha[k] + eta * tgt_k;
                    }
                } else {
                    rp.ablation_mask = ((rp.ablation_mask & ~ref_bits) | (rp.base_ablation_mask & ref_bits)) & lim_mask;
                    if (!use_hopfield && !alpha_on) {
                        for (int k = 0; k < lim; ++k) {
                            if (((ref_bits >> k) & 1u) != 0u && ((rp.base_ablation_mask >> k) & 1u) == 0u) {
                                rp.bank_alpha[k] = (1.0f - eta) * prev_ref_alpha[k] + eta * rp.base_bank_alpha[k];
                            }
                        }
                    }
                }
            }
        }
        // Enforce per-request latched bank suppression AFTER top-k and budget scaling so no weight
        // is redistributed to other banks, and persist suppression across all mid-decode updates.
        if (rp.bank_suppress_mask != 0u) {
            for (int k = 0; k < kMaxBanks; ++k) {
                if ((rp.bank_suppress_mask >> k) & 1u) {
                    rp.bank_alpha[k] = 0.0f;
                    rp.base_bank_alpha[k] = 0.0f;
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
        float cos0 = (n0 > 1e-12f && nd > 1e-12f) ? (dot0 * head_rsqrt(n0 * nd)) : 1.0f;
        if (cos0 < 0.72f) {
            float extra_b4 = 0.012f * fminf(1.0f, (0.72f - cos0) / 0.30f);
            float b4 = (alpha_on || use_hopfield) ? raw4 : rp.bank_alpha[4];
            float tgt_b4 = hop_ood_gate * fminf(0.060f, fmaxf(b4, rp.base_bank_alpha[4] + extra_b4));
            rp.bank_alpha[4] = (1.0f - eta) * ((alpha_on || use_hopfield) ? prev4 : rp.bank_alpha[4]) + eta * tgt_b4;
            int32_t early_gs = static_cast<int32_t>(static_cast<float>(rp.base_gen_start) * (1.0f - 0.25f * hop_ood_gate));
            if (early_gs >= 2500 && rp.gen_start > early_gs) {
                rp.gen_start = early_gs;
                rp.gen_start_ema = static_cast<float>(early_gs);
                int32_t span = (rp.base_gen_span > 512) ? rp.base_gen_span : 512;
                rp.gen_full = rp.gen_start + span;
            }
            // Enforce per-request latched bank suppression AFTER top-k and budget scaling so no weight
        // is redistributed to other banks, and persist suppression across all mid-decode updates.
        if (rp.bank_suppress_mask != 0u) {
            for (int k = 0; k < kMaxBanks; ++k) {
                if ((rp.bank_suppress_mask >> k) & 1u) {
                    rp.bank_alpha[k] = 0.0f;
                    rp.base_bank_alpha[k] = 0.0f;
                }
            }
        }
        did_any = true;
        }
    }
    if (did_any && is_mid_decode && out_mid_outcome) {
        *out_mid_outcome = kMidOutcomeValidUpdate;
    }
    return did_any;
}

}  // namespace ocast::v4
#undef OCAST_HEAD_INLINE
