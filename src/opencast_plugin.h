/* opencast_plugin.h -- Radiance ABI-49 kernel plugin registry & out-of-tree `.ocast` runtime. */
#pragma once

#include "ocast_format.h"
#include "ocast_telemetry.h"
#include "opencast_kernels.h"
#include "rad_abi.h"

#define OPENCAST_N_OPS 6
#define OPENCAST_MAX_PLUGIN_SLOTS 4096
#define OPENCAST_LOOP_RING_LEN 128
#define OPENCAST_MAX_ROW_FP 65536
#define OPENCAST_MAX_MODEL_LAYERS 256
#define OPENCAST_MLP_MAX_PROJ 64
#define OPENCAST_MLP_MAX_HID 128
#define OPENCAST_MLP_MAX_CTX 16

int                  opencast_schema_count();
const RadOpSchema*   opencast_schema_at(int i);
int                  opencast_option_count();
const RadOptionSpec* opencast_option_at(int i);
RadKernelInfo        opencast_make_row(int op, RadLaunchFn launch, int domain, int priority,
                                       const char* name);

/* Out-of-tree runtime `.ocast` bundle cache & per-op GPU-bound instance (via RadArgs::instance). */
namespace ocast {

struct RuntimeBundle {
    bool            attempted = false;
    bool            loaded    = false;
    std::string     path;
    std::string     active_profile;
    std::string     active_effort;
    ProfilePolicy   profile;
    ThinkExitPolicy think_exit;
    BundleFile      file;
};

inline int parse_inject_mode_code(const std::string& s) {
    if (s == "subspace_project" || s == "subspace_project_norm" ||
        s == "ortho_project" || s == "rank2_ortho_project")
        return 5;
    if (s == "lowrank_geodesic")        return 4;
    if (s == "geodesic_cosine_clamp")   return 3;
    if (s == "clamped_norm_preserving") return 2;
    if (s == "cosine_clamp")            return 2;
    if (s == "norm_preserving")         return 1;
    return 0;
}

inline void fill_expert_ecfg_row(const BundlePolicy& pol, int32_t e, int32_t cast_li, float out[4]) {
    const std::string mode_str = (e >= 0 && e < (int32_t)pol.expert_inject_mode.size())
                                     ? pol.expert_inject_mode[(size_t)e]
                                     : std::string();
    const int mode = !mode_str.empty() ? parse_inject_mode_code(mode_str) : 0;
    const bool has_tcos = (e >= 0 && e < (int32_t)pol.expert_target_cos.size() &&
                           !pol.expert_target_cos[(size_t)e].empty());
    float tcos = 0.0f;
    if (has_tcos) {
        const auto& row = pol.expert_target_cos[(size_t)e];
        tcos = (cast_li >= 0 && cast_li < (int32_t)row.size()) ? row[(size_t)cast_li] : row[0];
    }
    const bool has_ea = (e >= 0 && e < (int32_t)pol.expert_alpha.size());
    const float ealpha = has_ea ? pol.expert_alpha[(size_t)e] : 0.06f;
    /* Kernel ecfg layout: [mode, target, is_cos, active].
     *   mode 4: target = raw ealpha
     *   mode 5: target = projection strength lambda (ealpha if set, else explicit tcos if set, else 1.0),
     *           is_cos = 1.0 for norm-preserving ("subspace_project_norm"), 0.0 for linear. */
    float target = 0.0f;
    float is_cos = 0.0f;
    if (mode == 4) {
        target = ealpha;
    } else if (mode == 5) {
        target = has_ea ? ealpha : (has_tcos ? tcos : 1.0f);
        is_cos = (mode_str == "subspace_project_norm") ? 1.0f : 0.0f;
    } else if (mode == 2 || mode == 3) {
        target = tcos;
        is_cos = 1.0f;
    }
    out[0] = (float)mode;
    out[1] = target;
    out[2] = is_cos;
    out[3] = 1.0f;
}

inline ThinkExitPolicy resolve_runtime_think_exit(const BundlePolicy& pol,
                                                  const std::string& effort) {
    if (const ThinkExitPolicy* ep = pol.resolve_think_exit_effort(effort)) {
        return *ep;
    }
    return pol.think_exit;
}

/* Per-layer read-only device/host pointer view indexed by deterministic resolved layer_idx. */
struct LayerBoundView {
    bool         present      = false;
    const float* d_v          = nullptr;
    const float* d_ecfg       = nullptr;
    const float* d_lr_u       = nullptr;
    const float* d_lr_v       = nullptr;
    const float* d_lr_b       = nullptr;
    const float* d_exp_rho    = nullptr;
    const float* d_exp_sscale = nullptr;
    const float* d_tv         = nullptr;
    const float* d_tv2        = nullptr; /* v6.4 optional Rank-2 gate orthogonal direction */
    const float* d_gsteer     = nullptr;
};

/* Lock-free O(1) deterministic layer resolver using Radiance's contiguous ControlVector device
 * layout (`cv->dir` & `cv->tgate_dir`) + optional explicit `PIO("layer_idx")`. Immune to
 * single-band (M=1) builds, graph re-initialization, hot-reload, and instance deduplication. */
struct LayerStrideTable {
    int32_t        cast_layer_first   = 0;
    int32_t        tgate_layer_first  = 0;
    size_t         cast_stride_bytes  = 0; /* n_experts * hc * n * sizeof(float) */
    size_t           tgate_stride_bytes = 0; /* n_gates * hc * n * sizeof(float) */
    mutable uint32_t cast_lock          = 0; /* guards (cast_owner_rmap, cast_min_ptr) against torn resets */
    uintptr_t        cast_owner_rmap    = 0;
    uintptr_t        cast_min_ptr       = UINTPTR_MAX;
    uintptr_t        tgate_exact_base   = 0; /* gcfg_ptr + align64(n_gates * 20) from eval */
    uintptr_t        tgate_min_ptr      = UINTPTR_MAX;
    LayerBoundView   layers[OPENCAST_MAX_MODEL_LAYERS];

    void calibrate_tgate_from_gcfg(const void* gcfg_ptr, int32_t n_gates) {
        if (!gcfg_ptr || n_gates <= 0) return;
        const size_t cfg_aligned = ((size_t)n_gates * 20u + 63u) & ~size_t(63u);
        const uintptr_t base = reinterpret_cast<uintptr_t>(gcfg_ptr) + cfg_aligned;
        __atomic_store_n(&tgate_exact_base, base, __ATOMIC_RELAXED);
    }

    int32_t resolve_cast_layer(const void* dir_ptr, const void* rmap_ptr,
                               int32_t explicit_lid, int32_t fallback_lid) {
        if (explicit_lid >= 0 && explicit_lid < OPENCAST_MAX_MODEL_LAYERS) {
            return explicit_lid;
        }
        if (!dir_ptr || cast_stride_bytes == 0) return fallback_lid;
        const uintptr_t p = reinterpret_cast<uintptr_t>(dir_ptr);
        uintptr_t base = UINTPTR_MAX;
        while (__atomic_exchange_n(&cast_lock, 1u, __ATOMIC_ACQUIRE) != 0u) {
            /* Spin briefly on rare concurrent rmap reset or min_ptr lowering. */
        }
        if (rmap_ptr) {
            const uintptr_t rm = reinterpret_cast<uintptr_t>(rmap_ptr);
            if (cast_owner_rmap != rm) {
                cast_owner_rmap = rm;
                cast_min_ptr    = p;
            }
        }
        if (p < cast_min_ptr) {
            if (cast_min_ptr == UINTPTR_MAX) {
                cast_min_ptr = p;
            } else {
                const size_t diff = (size_t)(cast_min_ptr - p);
                if ((diff % cast_stride_bytes) == 0 && (diff / cast_stride_bytes) < OPENCAST_MAX_MODEL_LAYERS) {
                    cast_min_ptr = p;
                }
            }
        }
        base = cast_min_ptr;
        __atomic_store_n(&cast_lock, 0u, __ATOMIC_RELEASE);
        if (base != UINTPTR_MAX && p >= base) {
            const size_t diff = (size_t)(p - base);
            if ((diff % cast_stride_bytes) == 0) {
                const size_t idx = diff / cast_stride_bytes;
                const int64_t cand = (int64_t)cast_layer_first + (int64_t)idx;
                if (cand >= 0 && cand < OPENCAST_MAX_MODEL_LAYERS && layers[cand].present) {
                    return (int32_t)cand;
                }
            }
        }
        return fallback_lid;
    }

    int32_t resolve_tgate_layer(const void* tdir_ptr, int32_t explicit_lid, int32_t fallback_lid) {
        if (explicit_lid >= 0 && explicit_lid < OPENCAST_MAX_MODEL_LAYERS) {
            return explicit_lid;
        }
        if (!tdir_ptr || tgate_stride_bytes == 0) return fallback_lid;
        const uintptr_t p = reinterpret_cast<uintptr_t>(tdir_ptr);
        const uintptr_t exact = __atomic_load_n(&tgate_exact_base, __ATOMIC_RELAXED);
        if (exact != 0 && p >= exact) {
            const size_t diff = (size_t)(p - exact);
            if ((diff % tgate_stride_bytes) == 0) {
                const size_t idx = diff / tgate_stride_bytes;
                const int64_t cand = (int64_t)tgate_layer_first + (int64_t)idx;
                if (cand >= 0 && cand < OPENCAST_MAX_MODEL_LAYERS && layers[cand].present) {
                    return (int32_t)cand;
                }
            }
        }
        observe_min(&tgate_min_ptr, p, tgate_stride_bytes);
        const uintptr_t base = __atomic_load_n(&tgate_min_ptr, __ATOMIC_RELAXED);
        if (base != UINTPTR_MAX && p >= base) {
            const size_t diff = (size_t)(p - base);
            if ((diff % tgate_stride_bytes) == 0) {
                const size_t idx = diff / tgate_stride_bytes;
                const int64_t cand = (int64_t)tgate_layer_first + (int64_t)idx;
                if (cand >= 0 && cand < OPENCAST_MAX_MODEL_LAYERS && layers[cand].present) {
                    return (int32_t)cand;
                }
            }
        }
        return fallback_lid;
    }

private:
    static void observe_min(uintptr_t* slot, uintptr_t cand, size_t stride) {
        uintptr_t cur = __atomic_load_n(slot, __ATOMIC_RELAXED);
        while (cand < cur) {
            if (cur != UINTPTR_MAX) {
                const size_t diff = (size_t)(cur - cand);
                if ((diff % stride) != 0 || (diff / stride) >= OPENCAST_MAX_MODEL_LAYERS) {
                    return;
                }
            }
            if (__atomic_compare_exchange_n(slot, &cur, cand,
                                            true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
                break;
            }
        }
    }
};

/* Per-op, per-layer GPU pointer table passed through RadArgs::instance on stock Radiance 2.7.0+. */
struct BoundOpInstance {
    int32_t op_kind          = -1;   /* 0=route, 1=cast_add, 2=tgate_eval, 3=tgate_add, 4=cast_tgate_add, 5=tgate_pid */
    int32_t device_id        = -1;
    int32_t layer            = -1;
    int32_t explicit_layer   = -1;   /* >= 0 if engine passed PIO("layer_idx") at init */
    int32_t n_routes         = 0;
    int32_t n_experts        = 0;
    int32_t n_gates          = 0;
    int32_t lr_rank          = 0;
    int32_t k_protos         = 1;
    int32_t stream_mean_cos  = 0;
    int32_t ood_rank         = 0;
    int32_t primary_pid_gate = 0;    /* lowest-layer gate idx that updates per-slot token position once/step */
    int32_t loop_pid_gate    = 0;    /* PID loop-brake gate idx (default 0) tracked by residual ring */
    float   ood_max_dist     = -1.0f;
    float   min_margin       = 0.0f;
    float   alpha_scale      = 1.0f;
    int32_t skip_answer      = 0;
    int32_t skip_think       = 0;

    /* Non-owning device pointers (owned by DeviceBundle refcounted per GPU). */
    LayerStrideTable* layer_table   = nullptr;
    const float*      d_rtbl        = nullptr;
    const float*      d_ood_basis   = nullptr;
    const float*      d_ood_inv_std = nullptr;
    const float*      d_gtbl        = nullptr;
    const float*      d_gcfg        = nullptr;
    const float*      d_v           = nullptr;
    const float*      d_ecfg        = nullptr;
    const float*      d_lr_u        = nullptr;
    const float*      d_lr_v        = nullptr;
    const float*      d_lr_b        = nullptr;
    const float*      d_tv          = nullptr;
    const float*      d_tv2         = nullptr;
    const float*      d_gsteer      = nullptr;
    /* .ocast v2 optional per-stream Angle-Norm `rho` & `stream_scale` tables. */
    const float*      d_exp_rho     = nullptr;   /* [n_experts, hc] for this layer */
    const float*      d_exp_sscale  = nullptr;   /* [n_experts, hc] for this layer */
    const float*      d_gate_rho    = nullptr;   /* [n_gates, hc] */
    const float*      d_gate_sscale = nullptr;   /* [n_gates, hc] */

    /* v6.2 plugin-managed >64k/OOD long-context attenuation & periodic residual loop-breaker state. */
    float*       d_slot_ood_scale   = nullptr; /* [OPENCAST_MAX_PLUGIN_SLOTS] */
    int32_t*     d_slot_pos         = nullptr; /* [OPENCAST_MAX_PLUGIN_SLOTS] */
    int32_t*     d_slot_proposed    = nullptr; /* [OPENCAST_MAX_PLUGIN_SLOTS] */
    float*       d_row_fp           = nullptr; /* [OPENCAST_MAX_ROW_FP] */
    float*       d_slot_fp_ring     = nullptr; /* [OPENCAST_MAX_PLUGIN_SLOTS * OPENCAST_LOOP_RING_LEN] */
    int32_t*     d_slot_fp_len      = nullptr; /* [OPENCAST_MAX_PLUGIN_SLOTS] */
    int32_t*     d_slot_fp_proposed = nullptr; /* [OPENCAST_MAX_PLUGIN_SLOTS] */

    /* v6.3 out-of-tree kernel-level `think_exit_by_route`, route telemetry, and TTC judge pinning. */
    int32_t               has_route_te       = 0;
    int32_t               base_te_min        = 256;
    int32_t               base_te_max        = 0;
    int32_t               base_te_ramp       = 256;
    float                 base_te_thresh     = 1.35f;
    float                 base_te_full       = 1.40f;
    const float*          d_route_te_cfg     = nullptr; /* [OPENCAST_MAX_ROUTES * 4] */
    int32_t*              d_slot_route       = nullptr; /* [OPENCAST_MAX_PLUGIN_SLOTS] */
    int32_t*              d_slot_skip_answer = nullptr; /* [OPENCAST_MAX_PLUGIN_SLOTS] */
    float*                d_slot_true_pid    = nullptr; /* [OPENCAST_MAX_PLUGIN_SLOTS * OPENCAST_PID_HIST_CAP * 2] */
    RouteTelemetryShared* d_telem            = nullptr; /* zero-copy mapped ring / host ring */

    /* v6.4 out-of-tree dual-probe conditional latch, rollback-exact EMA/hysteresis, structural
     * guards, cross-gate inhibition, and factorized dual think-vs-answer routing. */
    uint32_t        cond_probe_mask       = 0;
    uint32_t        require_cond_gmask    = 0;
    int32_t         require_cond_experts  = 0;
    int32_t         cond_mode_and         = 0;
    uint32_t*       d_slot_cond_latch     = nullptr; /* [OPENCAST_MAX_PLUGIN_SLOTS] */
    int32_t         has_gate_ema          = 0;
    const float*    d_gate_ema_cfg        = nullptr; /* [n_gates * 4]: {ema_a, has_hyst, on, off} */
    float*          d_slot_ema_hist       = nullptr; /* [OPENCAST_MAX_PLUGIN_SLOTS * 8 * OPENCAST_PID_HIST_CAP * 2] */
    const uint32_t* d_exp_guard_mask      = nullptr; /* [n_experts] */
    const uint32_t* d_gate_guard_mask     = nullptr; /* [n_gates] */
    uint32_t*       d_slot_guard_flags    = nullptr; /* [OPENCAST_MAX_PLUGIN_SLOTS] */
    const float*    d_gate_inhibit        = nullptr; /* [n_gates * n_gates] */
    int32_t         has_think_router      = 0;
    const float*    d_think_rtbl          = nullptr; /* [(1 + n_routes) * hn + n_routes] */
    int32_t*        d_slot_think_route    = nullptr; /* [OPENCAST_MAX_PLUGIN_SLOTS] */

    /* v6.5 Multi-View SiLU Residual-MLP router, Top-2 geodesic soft-blending, and Difficulty Value-Head. */
    int32_t         has_ml_router         = 0;
    int32_t         mlp_d_proj            = 0;
    int32_t         mlp_d_hid             = 0;
    int32_t         mlp_ctx_samples       = 16;
    int32_t         mlp_has_val_head      = 0;
    int32_t         mlp_soft_topk         = 1;
    int32_t         mlp_has_min_active    = 0;
    float           mlp_scale             = 1.0f;
    float           mlp_soft_temp         = 1.0f;
    float           mlp_soft_min_prob     = 0.22f;
    float           mlp_min_active_score  = 0.0f;
    float           mlp_unstarve_thresh   = 0.0f;
    const float*    d_mlp_tbl             = nullptr; /* packed [P, W1, b1, W2, b2, val_w, val_b, short_pen] */
    int32_t*        d_slot_blend_route2   = nullptr; /* [OPENCAST_MAX_PLUGIN_SLOTS] */
    float*          d_slot_blend_w2       = nullptr; /* [OPENCAST_MAX_PLUGIN_SLOTS] */
    float*          d_slot_difficulty     = nullptr; /* [OPENCAST_MAX_PLUGIN_SLOTS] */
    /* v6.5.1 Dual-Depth early prefill router probe (populated at early_probe_gate in hc_token_gate_eval). */
    int32_t         has_early_router      = 0;
    int32_t         early_probe_gate      = -1;
    const float*    d_early_rtbl          = nullptr; /* [early_mu (hn), early_p (mlp_d_proj * hn)] */
    float*          d_slot_early_proj     = nullptr; /* [OPENCAST_MAX_PLUGIN_SLOTS * OPENCAST_MLP_MAX_PROJ] */
    int32_t*        d_slot_has_early      = nullptr; /* [OPENCAST_MAX_PLUGIN_SLOTS] */
};

/* Pack v6.5 ML router tensors & short-route difficulty penalties into contiguous F32 table. */
bool pack_ml_router_table(const BundleFile& bf, int64_t hn, std::vector<float>* out_tbl,
                          int32_t* out_d_proj, int32_t* out_d_hid, bool* out_has_val);
bool pack_early_router_table(const BundleFile& bf, int64_t hn, int32_t expected_dp,
                             std::vector<float>* out_tbl);

RuntimeBundle runtime_bundle();
int            plugin_open();
void           plugin_close();

}  /* namespace ocast */
