/* opencast_host.cpp -- Self-contained host-reference CAST v4 kernels for RadianceOpenCast.
 *
 * Depends ONLY on C++17 stdlib + Radiance public "rad_abi.h" (zero libr4d/libref private headers).
 * Supports F32, BF16, and F16 activation tensors `h`, and matches src/opencast_hip.hip math
 * bit-for-bit across all CAST v3/v4 modes.
 */
#include "opencast_kernels.h"
#include "opencast_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

static constexpr int64_t kMaxLowRank = 8;
static constexpr int64_t kMaxProtos  = 8;

/* ================================================================ RadArgs helpers */

static const RadTensor* opt_t(const RadArgs* a, int idx) {
    if (!a || idx < 0 || idx >= a->n_t || !a->t || !a->t[idx].data) return nullptr;
    return &a->t[idx];
}

static bool have_t(const RadArgs* a, int n) {
    if (!a || a->n_t < n || !a->t) return false;
    for (int i = 0; i < n; ++i) {
        if (!a->t[i].data) return false;
    }
    return true;
}

static int64_t p_int(const RadArgs* a, const char* key, int64_t def) {
    if (!a || !a->p) return def;
    for (int i = 0; i < a->n_p; ++i) {
        if (a->p[i].key && std::strcmp(a->p[i].key, key) == 0 &&
            (a->p[i].kind == RAD_P_INT || a->p[i].kind == RAD_P_RANGE))
            return (int64_t)a->p[i].ival;
    }
    return def;
}

static double p_f64(const RadArgs* a, const char* key, double def) {
    if (!a || !a->p) return def;
    for (int i = 0; i < a->n_p; ++i) {
        if (a->p[i].key && std::strcmp(a->p[i].key, key) == 0) {
            if (a->p[i].kind == RAD_P_F64) return a->p[i].dval;
            if (a->p[i].kind == RAD_P_INT) return (double)a->p[i].ival;
        }
    }
    return def;
}

static int64_t t_numel(const RadTensor* t) { return rad_tensor_numel(t); }

static inline bool mul_i64_ok(int64_t a, int64_t b, int64_t* out) {
    if (a < 0 || b < 0) return false;
    if (a == 0 || b == 0) { *out = 0; return true; }
    if (a > std::numeric_limits<int64_t>::max() / b) return false;
    *out = a * b;
    return true;
}

static inline bool add_i64_ok(int64_t a, int64_t b, int64_t* out) {
    if (a < 0 || b < 0) return false;
    if (a > std::numeric_limits<int64_t>::max() - b) return false;
    *out = a + b;
    return true;
}

static int64_t rows_of(const RadTensor* t, int64_t row_elems) {
    if (!t || row_elems <= 0) return 0;
    const int64_t n = t_numel(t);
    return (n > 0 && (n % row_elems) == 0) ? (n / row_elems) : 0;
}

static int64_t row_pitch(const RadTensor* t, int64_t row_elems) {
    if (!t || t->rank == 0) return row_elems;
    if (t->rank == 2 && t->shape[1] == row_elems && t->stride[1] == 1 && t->stride[0] >= row_elems)
        return t->stride[0];
    return row_elems;
}

/* ================================================================ dtype conversion */

static inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (uint32_t)(h & 0x7c00u) >> 10;
    uint32_t mant = (uint32_t)(h & 0x03ffu);
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03ffu;
            u = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    const uint32_t abs_u = u & 0x7fffffffu;
    if (abs_u > 0x7f800000u) return (uint16_t)(sign | 0x7e00u);
    if (abs_u >= 0x47800000u) return (uint16_t)(sign | 0x7c00u);
    if (abs_u < 0x38800000u) {
        if (abs_u < 0x33000000u) return sign;
        const uint32_t e = abs_u >> 23;
        const uint32_t m = (abs_u & 0x7fffffu) | 0x800000u;
        const uint32_t shift = 126u - e;
        const uint32_t round_bit = 1u << (shift - 1u);
        uint32_t sub = (m + round_bit - 1u + ((m >> shift) & 1u)) >> shift;
        return (uint16_t)(sign | sub);
    }
    const uint32_t exp = ((abs_u >> 23) - 112u) << 10;
    const uint32_t mant = (abs_u & 0x7fffffu);
    const uint32_t r = mant + 0xfffu + ((mant >> 13) & 1u);
    return (uint16_t)(sign | (exp + (r >> 13)));
}

static inline float ld_act(const RadTensor* t, int64_t idx) {
    switch (t->dtype) {
        case RAD_F32:  return static_cast<const float*>(t->data)[idx];
        case RAD_BF16: return bf16_to_f32(static_cast<const uint16_t*>(t->data)[idx]);
        case RAD_F16:  return f16_to_f32(static_cast<const uint16_t*>(t->data)[idx]);
        default:       return 0.0f;
    }
}

static inline void st_act(const RadTensor* t, int64_t idx, float v) {
    switch (t->dtype) {
        case RAD_F32:  static_cast<float*>(t->data)[idx] = v; break;
        case RAD_BF16: static_cast<uint16_t*>(t->data)[idx] = f32_to_bf16(v); break;
        case RAD_F16:  static_cast<uint16_t*>(t->data)[idx] = f32_to_f16(v); break;
        default:       break;
    }
}

static inline bool supported_act_dt(uint32_t dt) {
    return dt == RAD_F32 || dt == RAD_BF16 || dt == RAD_F16;
}

/* ================================================================ Steering math */

static inline double ocast_row_ans_scale(int32_t flag, int64_t phase) {
    if (phase < 2) return 1.0;
    const int q = (flag >> 21) & 0x3FF;
    return (q > 0) ? ((double)q * 0.001) : 1.0;
}

/* Host fallback state buffers matching DeviceBundle v6.2/v6.3 >64k/OOD attenuation, loop-breaker,
 * per-route think_exit, and TTC judge answer-skip. */
struct HostPluginState {
    std::vector<float>    slot_ood_scale;
    std::vector<int32_t>  slot_pos;
    std::vector<int32_t>  slot_proposed;
    std::vector<float>    row_fp;
    std::vector<float>    slot_fp_ring;
    std::vector<int32_t>  slot_fp_len;
    std::vector<int32_t>  slot_fp_proposed;
    std::vector<int32_t>  slot_route;
    std::vector<int32_t>  slot_think_route;
    std::vector<int32_t>  slot_skip_answer;
    std::vector<float>    slot_true_pid;
    std::vector<uint32_t> slot_cond_latch;
    std::vector<float>    slot_ema_hist;
    std::vector<uint32_t> slot_guard_flags;
    std::vector<int32_t>  slot_blend_route2;
    std::vector<float>    slot_blend_w2;
    std::vector<float>    slot_difficulty;
    std::vector<float>    slot_early_proj;
    std::vector<int32_t>  slot_has_early;

    HostPluginState() { reset(); }

    void reset() {
        slot_ood_scale.assign((size_t)OPENCAST_MAX_PLUGIN_SLOTS, 1.0f);
        slot_pos.assign((size_t)OPENCAST_MAX_PLUGIN_SLOTS, 0);
        slot_proposed.assign((size_t)OPENCAST_MAX_PLUGIN_SLOTS, 0);
        row_fp.assign((size_t)OPENCAST_MAX_ROW_FP, 0.0f);
        slot_fp_ring.assign((size_t)OPENCAST_MAX_PLUGIN_SLOTS * (size_t)OPENCAST_LOOP_RING_LEN, 0.0f);
        slot_fp_len.assign((size_t)OPENCAST_MAX_PLUGIN_SLOTS, 0);
        slot_fp_proposed.assign((size_t)OPENCAST_MAX_PLUGIN_SLOTS, 0);
        slot_route.assign((size_t)OPENCAST_MAX_PLUGIN_SLOTS, -1);
        slot_think_route.assign((size_t)OPENCAST_MAX_PLUGIN_SLOTS, -1);
        slot_skip_answer.assign((size_t)OPENCAST_MAX_PLUGIN_SLOTS, 0);
        slot_true_pid.assign((size_t)OPENCAST_MAX_PLUGIN_SLOTS * (size_t)OPENCAST_PID_HIST_CAP * 2u, 0.0f);
        slot_cond_latch.assign((size_t)OPENCAST_MAX_PLUGIN_SLOTS, 0u);
        slot_ema_hist.assign((size_t)OPENCAST_MAX_PLUGIN_SLOTS *
                             (size_t)RAD_CONTROL_VECTOR_MAX_TOKEN_GATES *
                             (size_t)OPENCAST_PID_HIST_CAP * 2u, 0.0f);
        slot_guard_flags.assign((size_t)OPENCAST_MAX_PLUGIN_SLOTS, 0u);
        slot_blend_route2.assign((size_t)OPENCAST_MAX_PLUGIN_SLOTS, -1);
        slot_blend_w2.assign((size_t)OPENCAST_MAX_PLUGIN_SLOTS, 0.0f);
        slot_difficulty.assign((size_t)OPENCAST_MAX_PLUGIN_SLOTS, 0.0f);
        slot_early_proj.assign((size_t)OPENCAST_MAX_PLUGIN_SLOTS * (size_t)OPENCAST_MLP_MAX_PROJ, 0.0f);
        slot_has_early.assign((size_t)OPENCAST_MAX_PLUGIN_SLOTS, 0);
    }
};

static HostPluginState g_host_state;

static inline bool ocast_cond_latch_ok_host(uint32_t latched, uint32_t probe_mask, int cond_mode_and) {
    if (probe_mask == 0u) return true;
    return (cond_mode_and != 0) ? ((latched & probe_mask) == probe_mask)
                                : ((latched & probe_mask) != 0u);
}

static inline void ocast_map_route_think_exit_pid_host(int32_t ph, int32_t t_think,
                                                       float u_true, float I_next_true, float e_t,
                                                       float kp, float ki, int32_t route,
                                                       const float* route_te_cfg,
                                                       int32_t base_min, int32_t base_max,
                                                       int32_t base_ramp, float base_thresh,
                                                       float base_full,
                                                       bool force_close_hint,
                                                       bool unstarve_hard,
                                                       float* out_I, float* out_e) {
    if (ph != 2 && ph != 3) {
        *out_I = I_next_true;
        *out_e = e_t;
        return;
    }
    int32_t rt_min    = base_min;
    int32_t rt_max    = base_max;
    float   rt_thresh = base_thresh;
    float   rt_full   = base_full;
    if (route >= 0 && route < OPENCAST_MAX_ROUTES && route_te_cfg != nullptr) {
        rt_min    = (int32_t)route_te_cfg[route * 4 + 0];
        rt_max    = (int32_t)route_te_cfg[route * 4 + 1];
        rt_thresh = route_te_cfg[route * 4 + 2];
        rt_full   = route_te_cfg[route * 4 + 3];
    }
    if (unstarve_hard && rt_max > 0) {
        rt_max = 0;
        if (rt_thresh < 1.35f) rt_thresh = 1.35f;
        if (rt_full   < 1.40f) rt_full   = 1.40f;
    }
    bool  triggered = false;
    float prog      = 0.0f;
    if (t_think >= rt_min) {
        if (force_close_hint) {
            triggered = true;
            const float rden = (float)(base_ramp > 1 ? base_ramp : 1);
            const float p_fc = std::min(1.0f, std::max(0.0f, (float)(t_think - rt_min) / rden));
            if (p_fc > prog) prog = p_fc;
        }
        if (std::isfinite(u_true) && u_true >= rt_thresh) {
            triggered = true;
            const float denom = std::max(1e-5f, rt_full - rt_thresh);
            const float p_pid = std::min(1.0f, std::max(0.0f, (u_true - rt_thresh) / denom));
            if (p_pid > prog) prog = p_pid;
        }
        if (rt_max > 0 && t_think >= rt_max) {
            triggered = true;
            const float rden  = (float)(base_ramp > 1 ? base_ramp : 1);
            const float p_tok = std::min(1.0f, std::max(0.0f, (float)(t_think - rt_max) / rden));
            if (p_tok > prog) prog = p_tok;
        }
    }
    float u_want = 0.0f;
    if (triggered) {
        const float bspan = std::max(1e-4f, base_full - base_thresh);
        u_want = base_thresh + prog * bspan + (prog >= 1.0f ? 0.01f : 0.0f);
    } else {
        const float safe_cap = std::max(0.0f, base_thresh * 0.5f);
        u_want = std::isfinite(u_true) ? std::min(std::max(u_true, 0.0f), safe_cap) : 0.0f;
    }
    if (ki > 1e-6f) {
        *out_I = u_want / ki;
        *out_e = 0.0f;
    } else if (kp > 1e-6f) {
        *out_I = 0.0f;
        *out_e = u_want / kp;
    } else {
        *out_I = I_next_true;
        *out_e = e_t;
    }
}

static inline float ocast_long_ctx_scale_host(int32_t pos) {
    if (pos <= 65536) return 1.0f;
    if (pos >= 196608) return 0.25f;
    return 1.0f - 0.75f * ((float)(pos - 65536) / 131072.0f);
}

static inline float ocast_ood_gate_scale_host(double ood_dist, double ood_max_dist) {
    if (!std::isfinite(ood_dist) || !std::isfinite(ood_max_dist) || ood_max_dist <= 0.0 ||
        ood_dist <= ood_max_dist)
        return 1.0f;
    const double span = 0.40 * ood_max_dist;
    if (ood_dist >= ood_max_dist + span) return 0.25f;
    return (float)(1.0 - 0.75 * ((ood_dist - ood_max_dist) / span));
}

static inline double ocast_slot_ctx_ood_scale_host(int64_t slot,
                                                   const int32_t* slot_pos,
                                                   const float* slot_ood_scale) {
    if (slot < 0 || slot >= OPENCAST_MAX_PLUGIN_SLOTS) return 1.0;
    const double lc = slot_pos ? (double)ocast_long_ctx_scale_host(slot_pos[slot]) : 1.0;
    const double os = (slot_ood_scale && std::isfinite(slot_ood_scale[slot]) &&
                       slot_ood_scale[slot] > 0.0f)
                          ? (double)slot_ood_scale[slot]
                          : 1.0;
    return lc * os;
}

static inline bool ocast_detect_fp_loop_host(const float* ring, int32_t fp_len) {
    if (!ring || fp_len < 20) return false;
    const int32_t avail = (fp_len < OPENCAST_LOOP_RING_LEN) ? fp_len : OPENCAST_LOOP_RING_LEN;
    for (int32_t p = 1; p <= 20; ++p) {
        const int32_t min_reps = (p == 1) ? 20 : ((p == 2) ? 12 : ((p <= 4) ? 8 : 6));
        const int32_t span = p * min_reps;
        if (avail < span) continue;
        const int32_t check = p * (min_reps - 1);
        bool match = true;
        for (int32_t k = 0; k < check; ++k) {
            const float a = ring[(fp_len - 1 - k) & (OPENCAST_LOOP_RING_LEN - 1)];
            const float b = ring[(fp_len - 1 - k - p) & (OPENCAST_LOOP_RING_LEN - 1)];
            const float tol = 6.0f + 0.015f * std::fabs(a);
            if (!std::isfinite(a) || !std::isfinite(b) || std::fabs(a - b) > tol) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

static inline int ocast_phase_allow_mask(const ocast::BoundOpInstance* bi) {
    int mask = 7; /* bit 0 = phase 2, bit 1 = phase 3, bit 2 = phase 4 */
    if (bi) {
        if (bi->skip_think)  mask &= ~3;
        if (bi->skip_answer) mask &= ~4;
    }
    return mask;
}

/* Modes 0..3: additive, norm_preserving, clamped_norm_preserving, scale-invariant geodesic
 * with optional .ocast v2 Angle-Norm `rho` & `stream_scale`. */
static void steer_stream_f64(double* hv, const float* vs, int64_t n, double scale,
                             int mode, double target, int is_cos, bool* modified,
                             double rho = 1.0, double stream_scale = 1.0) {
    if (!std::isfinite(rho) || rho <= 0.0) rho = 1.0;
    if (!std::isfinite(stream_scale)) stream_scale = 1.0;
    const double eff_scale = scale * stream_scale;
    if (!std::isfinite(eff_scale)) return;
    if (eff_scale == 0.0) {
        if (std::fabs(rho - 1.0) > 1e-6) {
            for (int64_t i = 0; i < n; ++i) hv[i] *= rho;
            if (modified) *modified = true;
        }
        return;
    }
    if (mode == 0) {
        if (std::fabs(rho - 1.0) > 1e-6) {
            for (int64_t i = 0; i < n; ++i) hv[i] = (hv[i] + eff_scale * (double)vs[i]) * rho;
        } else {
            for (int64_t i = 0; i < n; ++i) hv[i] += eff_scale * (double)vs[i];
        }
        if (modified) *modified = true;
        return;
    }
    double ss_h = 0.0, ss_d = 0.0, dot_hd = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double hi = hv[i];
        const double di = eff_scale * (double)vs[i];
        ss_h   += hi * hi;
        ss_d   += di * di;
        dot_hd += hi * di;
    }
    if (ss_h <= 1e-24 || ss_d <= 1e-24) {
        if (std::fabs(rho - 1.0) > 1e-6) {
            for (int64_t i = 0; i < n; ++i) hv[i] *= rho;
            if (modified) *modified = true;
        }
        return;
    }
    const double L_h = std::sqrt(ss_h);
    if (mode == 3) {
        /* FP64 orthogonal-residual geodesic rotation in span(h, d_hat):
         *   p = h - (hv / v_sq) * d,  h' = rho * (a_v * d + a_p * p)
         * Algebraically identical to SLERP while avoiding 1/sin(theta) cancellation
         * near antiparallel vectors (c -> -1). */
        if (!std::isfinite(ss_h) || !std::isfinite(ss_d) ||
            !std::isfinite(dot_hd) || !std::isfinite(target))
            return;
        const double L_d = std::sqrt(ss_d);
        const double denom = L_h * L_d;
        if (!std::isfinite(L_h) || !std::isfinite(L_d) || !std::isfinite(denom) || denom <= 0.0)
            return;
        const double c0 = std::max(-1.0, std::min(1.0, (dot_hd / L_d) / L_h));
        const double c_raw = (is_cos != 0) ? target : (target / L_h);
        if (!std::isfinite(c0) || !std::isfinite(c_raw)) return;
        const double c_star = std::max(-1.0, std::min(1.0, c_raw));
        if (c0 >= c_star) {
            if (std::fabs(rho - 1.0) > 1e-6) {
                for (int64_t i = 0; i < n; ++i) hv[i] *= rho;
                if (modified) *modified = true;
            }
            return;
        }
        const double proj_scale = dot_hd / ss_d;
        double perp_sq = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            const double di = eff_scale * (double)vs[i];
            const double pi = hv[i] - proj_scale * di;
            perp_sq += pi * pi;
        }
        if (!std::isfinite(perp_sq)) return;

        const double alpha = (L_d < 1.0) ? L_d : 1.0;
        double c_new = c_star;
        double s_new = std::sqrt(std::max(0.0, (1.0 - c_star) * (1.0 + c_star)));
        if (alpha < 1.0) {
            const double th0 = std::acos(c0);
            const double th1 = std::acos(c_star);
            const double dth = alpha * (th0 - th1);
            if (dth <= 1e-12) {
                if (std::fabs(rho - 1.0) > 1e-6) {
                    for (int64_t i = 0; i < n; ++i) hv[i] *= rho;
                    if (modified) *modified = true;
                }
                return;
            }
            const double th = th0 - dth;
            c_new = std::cos(th);
            s_new = std::sin(th);
        }

        double a_v = 0.0, a_p = 0.0;
        if (perp_sq <= 1e-12 * ss_h) {
            if (c_new < 1.0 - 1e-6) {
                if (std::fabs(rho - 1.0) > 1e-6) {
                    for (int64_t i = 0; i < n; ++i) hv[i] *= rho;
                    if (modified) *modified = true;
                }
                return;
            }
            a_v = (rho * L_h) / L_d;
            a_p = 0.0;
        } else {
            const double perp_norm = std::sqrt(perp_sq);
            a_v = (rho * L_h * c_new) / L_d;
            a_p = (rho * L_h * s_new) / perp_norm;
        }
        if (!std::isfinite(a_v) || !std::isfinite(a_p)) return;
        for (int64_t i = 0; i < n; ++i) {
            const double di = eff_scale * (double)vs[i];
            const double pi = hv[i] - proj_scale * di;
            hv[i] = a_v * di + a_p * pi;
        }
        if (modified) *modified = true;
        return;
    }
    double frac = 1.0;
    if (mode == 2) {
        const double L_d = std::sqrt(ss_d);
        const double p = dot_hd / L_d;
        const double t_star = (is_cos != 0) ? (target * L_h) : target;
        frac = std::min(1.0, std::max(0.0, (t_star - p) / L_d));
        if (frac <= 1e-12) {
            if (std::fabs(rho - 1.0) > 1e-6) {
                for (int64_t i = 0; i < n; ++i) hv[i] *= rho;
                if (modified) *modified = true;
            }
            return;
        }
    }
    double ss_u = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double u = hv[i] + frac * (eff_scale * (double)vs[i]);
        ss_u += u * u;
    }
    if (ss_u <= 1e-24) return;
    const double g_scale = (rho * L_h) / std::sqrt(ss_u);
    for (int64_t i = 0; i < n; ++i)
        hv[i] = (hv[i] + frac * (eff_scale * (double)vs[i])) * g_scale;
    if (modified) *modified = true;
}

/* Mode 4: Low-Rank Geodesic Steering (r <= 8) with optional v2 Angle-Norm `rho` & `stream_scale`. */
static void steer_lowrank_f64(double* hv, int64_t n,
                              const float* us, const float* vs, const float* bs,
                              int64_t lr_rank, double alpha_eff, bool* modified,
                              double rho = 1.0, double stream_scale = 1.0) {
    if (!us || !vs || !bs || lr_rank < 1 || lr_rank > kMaxLowRank) return;
    if (!std::isfinite(rho) || rho <= 0.0) rho = 1.0;
    if (!std::isfinite(stream_scale)) stream_scale = 1.0;
    const double eff_a = alpha_eff * stream_scale;
    if (!std::isfinite(eff_a)) return;
    if (eff_a == 0.0) {
        if (rho != 1.0) {
            for (int64_t i = 0; i < n; ++i) hv[i] *= rho;
            if (modified) *modified = true;
        }
        return;
    }
    double ss_h = 0.0;
    for (int64_t i = 0; i < n; ++i) ss_h += hv[i] * hv[i];
    if (!std::isfinite(ss_h) || ss_h <= 1e-12) return;
    const double L_h = std::sqrt(ss_h);
    if (!std::isfinite(L_h) || L_h <= 1e-6) return;

    double z[kMaxLowRank];
    for (int64_t r = 0; r < lr_rank; ++r) {
        const float* vr = vs + r * n;
        double dot_r = 0.0;
        for (int64_t i = 0; i < n; ++i) dot_r += (double)vr[i] * hv[i];
        const double br = (double)bs[r];
        const double zr = (std::isfinite(dot_r) && std::isfinite(br))
                              ? std::max(0.0, std::tanh(dot_r / L_h + br))
                              : 0.0;
        z[r] = std::isfinite(zr) ? zr : 0.0;
    }

    std::vector<double> dh((size_t)n, 0.0);
    double ss_d = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        double dv = 0.0;
        for (int64_t r = 0; r < lr_rank; ++r) dv += z[r] * (double)us[r * n + i];
        dh[(size_t)i] = dv;
        ss_d += dv * dv;
    }
    if (!std::isfinite(ss_d) || ss_d <= 1e-12) {
        if (rho != 1.0) {
            for (int64_t i = 0; i < n; ++i) hv[i] *= rho;
            if (modified) *modified = true;
        }
        return;
    }
    const double L_d = std::sqrt(ss_d);
    if (!std::isfinite(L_d) || L_d <= 1e-6) return;

    const double step = eff_a * L_h / std::max(1.0, L_d);
    if (!std::isfinite(step) || step == 0.0) return;

    double ss_tmp = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double ht = hv[i] + step * dh[(size_t)i];
        ss_tmp += ht * ht;
    }
    if (!std::isfinite(ss_tmp) || ss_tmp <= 1e-12) return;
    const double L_tmp = std::sqrt(ss_tmp);
    if (!std::isfinite(L_tmp) || L_tmp <= 1e-6) return;

    const double g_scale = rho * (L_h / L_tmp);
    if (!std::isfinite(g_scale)) return;
    for (int64_t i = 0; i < n; ++i) hv[i] = (hv[i] + step * dh[(size_t)i]) * g_scale;
    if (modified) *modified = true;
}

/* Mode 5: FP64 Subspace Orthogonal Projection (r <= 8) with optional norm restoration (is_cos != 0). */
static void steer_subspace_f64(double* hv, int64_t n,
                               const float* const* u_ptrs, int64_t r_cnt,
                               double scale, double target, int norm_preserve,
                               bool* modified, double rho = 1.0, double stream_scale = 1.0) {
    if (!u_ptrs || r_cnt < 1 || r_cnt > kMaxLowRank) return;
    if (!std::isfinite(rho) || rho <= 0.0) rho = 1.0;
    if (!std::isfinite(stream_scale)) stream_scale = 1.0;
    const double eff_scale = scale * stream_scale;
    if (!std::isfinite(eff_scale)) return;
    const double tgt = (std::isfinite(target) && target > 0.0) ? target : 0.0;
    const double lam = std::min(1.0, std::max(0.0, eff_scale * tgt));
    if (lam <= 1e-12) {
        if (std::fabs(rho - 1.0) > 1e-6) {
            for (int64_t i = 0; i < n; ++i) hv[i] *= rho;
            if (modified) *modified = true;
        }
        return;
    }
    double orig_ss_h = 0.0;
    if (norm_preserve != 0) {
        for (int64_t i = 0; i < n; ++i) orig_ss_h += hv[i] * hv[i];
        if (!std::isfinite(orig_ss_h) || orig_ss_h <= 1e-24) return;
    }
    bool any_proj = false;
    for (int64_t k = 0; k < r_cnt; ++k) {
        const float* uk = u_ptrs[k];
        if (!uk) continue;
        double uu = 0.0, hu = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            const double ui = (double)uk[i];
            uu += ui * ui;
            hu += hv[i] * ui;
        }
        if (std::isfinite(uu) && std::isfinite(hu) && uu > 1e-24) {
            const double coeff = lam * (hu / uu);
            for (int64_t i = 0; i < n; ++i) hv[i] -= coeff * (double)uk[i];
            any_proj = true;
        }
    }
    if (!any_proj) {
        if (std::fabs(rho - 1.0) > 1e-6) {
            for (int64_t i = 0; i < n; ++i) hv[i] *= rho;
            if (modified) *modified = true;
        }
        return;
    }
    if (norm_preserve != 0) {
        double new_ss_h = 0.0;
        for (int64_t i = 0; i < n; ++i) new_ss_h += hv[i] * hv[i];
        if (!std::isfinite(new_ss_h) || new_ss_h <= 1e-24) return;
        const double g_scale = rho * std::sqrt(orig_ss_h / new_ss_h);
        if (!std::isfinite(g_scale)) return;
        for (int64_t i = 0; i < n; ++i) hv[i] *= g_scale;
    } else if (std::fabs(rho - 1.0) > 1e-6) {
        for (int64_t i = 0; i < n; ++i) hv[i] *= rho;
    }
    if (modified) *modified = true;
}

static const ocast::LayerBoundView* resolve_host_cast_layer_view(const ocast::BoundOpInstance* bi,
                                                                 const RadArgs* a,
                                                                 const void* dir_ptr,
                                                                 const void* rmap_ptr) {
    if (!bi || !bi->layer_table) return nullptr;
    const int32_t exp_lid = (int32_t)p_int(a, "layer_idx", bi->explicit_layer);
    const int32_t lid = bi->layer_table->resolve_cast_layer(dir_ptr, rmap_ptr, exp_lid, bi->layer);
    if (lid >= 0 && lid < OPENCAST_MAX_MODEL_LAYERS && bi->layer_table->layers[lid].present)
        return &bi->layer_table->layers[lid];
    return nullptr;
}

static const ocast::LayerBoundView* resolve_host_tgate_layer_view(const ocast::BoundOpInstance* bi,
                                                                  const RadArgs* a,
                                                                  const void* tdir_ptr) {
    if (!bi || !bi->layer_table) return nullptr;
    const int32_t exp_lid = (int32_t)p_int(a, "layer_idx", bi->explicit_layer);
    const int32_t lid = bi->layer_table->resolve_tgate_layer(tdir_ptr, exp_lid, bi->layer);
    if (lid >= 0 && lid < OPENCAST_MAX_MODEL_LAYERS && bi->layer_table->layers[lid].present)
        return &bi->layer_table->layers[lid];
    return nullptr;
}

}  // namespace

/* ================================================================ Public C API */

extern "C" int ocast_hc_cast_route_host(const RadArgs* a, RadStream) {
    if (!have_t(a, 4)) return RAD_E_INVAL;
    const RadTensor* h           = &a->t[0];
    const RadTensor* rtbl        = &a->t[1];
    const RadTensor* on          = &a->t[2];
    const RadTensor* seq_route   = &a->t[3];
    const RadTensor* ood_basis   = opt_t(a, 4);
    const RadTensor* ood_inv_std = opt_t(a, 5);
    const RadTensor* trace_out   = opt_t(a, 6);
    const RadTensor* think_rtbl_t = opt_t(a, 7);
    if (!supported_act_dt(h->dtype) || rtbl->dtype != RAD_F32 ||
        on->dtype != RAD_I32 || seq_route->dtype != RAD_I32)
        return RAD_E_INVAL;
    if ((ood_basis && ood_basis->dtype != RAD_F32) ||
        (ood_inv_std && ood_inv_std->dtype != RAD_F32) ||
        (trace_out && trace_out->dtype != RAD_F32) ||
        (think_rtbl_t && think_rtbl_t->dtype != RAD_F32))
        return RAD_E_DTYPE;

    const auto* bi = static_cast<const ocast::BoundOpInstance*>(a->instance);
    const int64_t n          = p_int(a, "n", 0);
    const int64_t hc         = p_int(a, "hc", 0);
    const int64_t n_routes   = p_int(a, "n_routes", 0);
    const int64_t max_slots  = p_int(a, "max_slots", 0);
    const double  min_margin = (bi && bi->d_rtbl) ? (double)bi->min_margin   : p_f64(a, "min_margin", 0.0);
    const int64_t ood_rank   = (bi && bi->d_rtbl) ? (int64_t)bi->ood_rank    : p_int(a, "ood_rank", 0);
    const double  ood_max    = (bi && bi->d_rtbl) ? (double)bi->ood_max_dist : p_f64(a, "ood_max_dist", -1.0);
    const int64_t ood_norm   = p_int(a, "ood_norm", 1);
    if (n <= 0 || hc < 1 || n_routes < 1 || n_routes > 16 || max_slots < 1)
        return RAD_E_SHAPE;
    if (bi && (bi->d_rtbl || (bi->has_think_router && bi->d_think_rtbl) ||
               (bi->has_ml_router && bi->d_mlp_tbl)) &&
        bi->n_routes > 0 && n_routes != (int64_t)bi->n_routes)
        return RAD_E_SHAPE;

    int64_t hn = 0;
    if (!mul_i64_ok(hc, n, &hn)) return RAD_E_SHAPE;
    const int64_t rows = rows_of(h, hn);
    const int64_t hrow = row_pitch(h, hn);
    if (rows <= 0 || t_numel(on) < rows || t_numel(seq_route) < max_slots)
        return RAD_E_SHAPE;
    int64_t rtbl_req = 0;
    if (!mul_i64_ok(1 + n_routes, hn, &rtbl_req) || !add_i64_ok(rtbl_req, n_routes, &rtbl_req))
        return RAD_E_SHAPE;
    if (!bi || !bi->d_rtbl) {
        if (t_numel(rtbl) < rtbl_req) return RAD_E_SHAPE;
        if (ood_basis && ood_rank > 0) {
            int64_t ob_req = 0;
            if (!mul_i64_ok(ood_rank, hn, &ob_req) || t_numel(ood_basis) < ob_req)
                return RAD_E_SHAPE;
        }
        if (ood_inv_std && t_numel(ood_inv_std) < hn) return RAD_E_SHAPE;
    }
    if (trace_out) {
        int64_t tr_req = 0;
        if (!mul_i64_ok(max_slots, 6, &tr_req) || t_numel(trace_out) < tr_req)
            return RAD_E_SHAPE;
    }
    if (think_rtbl_t && t_numel(think_rtbl_t) < rtbl_req) return RAD_E_SHAPE;

    const float*   rt = (bi && bi->d_rtbl) ? bi->d_rtbl : static_cast<const float*>(rtbl->data);
    const float*   trt = (bi && bi->has_think_router && bi->d_think_rtbl)
                             ? bi->d_think_rtbl
                             : (think_rtbl_t ? static_cast<const float*>(think_rtbl_t->data) : nullptr);
    const int32_t* of = static_cast<const int32_t*>(on->data);
    int32_t*       sr = static_cast<int32_t*>(seq_route->data);
    const float*   ob = (bi && bi->d_rtbl) ? bi->d_ood_basis
                                           : (ood_basis ? static_cast<const float*>(ood_basis->data) : nullptr);
    const float*   os = (bi && bi->d_rtbl) ? bi->d_ood_inv_std
                                           : (ood_inv_std ? static_cast<const float*>(ood_inv_std->data) : nullptr);
    float*         tr = trace_out ? static_cast<float*>(trace_out->data) : nullptr;

    /* Sequential forward pass guarantees deterministic last-row-wins per slot. */
    const int32_t rk = (a->rank >= 0 && a->rank < OPENCAST_MAX_TP_RANKS) ? a->rank : 0;
    ocast::RouteTelemetryShared* telem =
        (bi && bi->d_telem) ? bi->d_telem : ocast::active_route_telemetry();
    int32_t*  slot_rt    = (bi && bi->d_slot_route)        ? bi->d_slot_route        : g_host_state.slot_route.data();
    int32_t*  slot_th_rt = (bi && bi->d_slot_think_route)  ? bi->d_slot_think_route  : g_host_state.slot_think_route.data();
    int32_t*  slot_sk    = (bi && bi->d_slot_skip_answer)  ? bi->d_slot_skip_answer  : g_host_state.slot_skip_answer.data();
    uint32_t* slot_gf    = (bi && bi->d_slot_guard_flags)  ? bi->d_slot_guard_flags  : g_host_state.slot_guard_flags.data();
    int32_t*  slot_br2   = (bi && bi->d_slot_blend_route2) ? bi->d_slot_blend_route2 : g_host_state.slot_blend_route2.data();
    float*    slot_bw2   = (bi && bi->d_slot_blend_w2)     ? bi->d_slot_blend_w2     : g_host_state.slot_blend_w2.data();
    float*    slot_diff  = (bi && bi->d_slot_difficulty)   ? bi->d_slot_difficulty   : g_host_state.slot_difficulty.data();
    const bool    has_early_rt = (bi && bi->has_early_router != 0);
    const float*  slot_eproj   = (bi && bi->d_slot_early_proj) ? bi->d_slot_early_proj : g_host_state.slot_early_proj.data();
    int32_t*      slot_hearly  = (bi && bi->d_slot_has_early)  ? bi->d_slot_has_early  : g_host_state.slot_has_early.data();
    const float*  mlp_tbl      = (bi && bi->has_ml_router && bi->d_mlp_tbl) ? bi->d_mlp_tbl : nullptr;
    const int32_t mlp_dp       = bi ? bi->mlp_d_proj : 0;
    const int32_t mlp_dh       = bi ? bi->mlp_d_hid  : 0;
    const int32_t mlp_ctx_cap  = (bi && bi->mlp_ctx_samples > 0) ? std::min<int32_t>(OPENCAST_MLP_MAX_CTX, bi->mlp_ctx_samples) : OPENCAST_MLP_MAX_CTX;
    const bool    mlp_has_val  = (bi && bi->mlp_has_val_head != 0);
    const int32_t mlp_topk     = bi ? bi->mlp_soft_topk : 1;
    const bool    mlp_has_mina = (bi && bi->mlp_has_min_active != 0);
    const double  mlp_scale    = bi ? (double)bi->mlp_scale : 1.0;
    const double  mlp_temp     = (bi && bi->mlp_soft_temp > 1e-4f) ? (double)bi->mlp_soft_temp : 1.0;
    const double  mlp_min_p2   = bi ? (double)bi->mlp_soft_min_prob : 0.22;
    const double  mlp_min_act  = bi ? (double)bi->mlp_min_active_score : 0.0;
    const double  mlp_unst_th  = bi ? (double)bi->mlp_unstarve_thresh : 0.0;
    const uint32_t param_guard_flags = (uint32_t)p_int(a, "guard_flags", 0);
    int32_t min_route_slot = 0x7fffffff;
    for (int64_t k = 0; k < rows; ++k) {
        const int32_t fk = of[k];
        if ((fk & 0xF) == 1) {
            const int32_t sk = (fk >> 8) & 0xFFF;
            if (sk >= 0 && sk < (int32_t)max_slots && sk < min_route_slot) min_route_slot = sk;
        }
    }

    std::vector<double> dvec((size_t)hn);
    for (int64_t r = 0; r < rows; ++r) {
        const int32_t flag = of[r];
        if ((flag & 0xF) != 1) continue;
        const int64_t slot = (flag >> 8) & 0xFFF;
        if (slot < 0 || slot >= max_slots) continue;

        /* Skip superseded earlier rows targeting the same slot. */
        bool superseded = false;
        for (int64_t r2 = r + 1; r2 < rows; ++r2) {
            const int32_t f2 = of[r2];
            if ((f2 & 0xF) == 1 && ((f2 >> 8) & 0xFFF) == slot) {
                superseded = true;
                break;
            }
        }
        if (superseded) continue;

        const float* mu = rt;
        double ss = 0.0, ss_w = 0.0;
        for (int64_t j = 0; j < hn; ++j) {
            const double d = (double)ld_act(h, r * hrow + j) - (double)mu[j];
            dvec[(size_t)j] = d;
            ss += d * d;
            if (os) {
                const double wd = d * (double)os[j];
                ss_w += wd * wd;
            }
        }
        const double inv_norm = 1.0 / std::sqrt(ss + 1e-12);
        const float* bias = rt + (1 + n_routes) * hn;

        double route_scores[OPENCAST_MAX_ROUTES] = {};
        for (int64_t c = 0; c < n_routes; ++c) {
            const float* wc = rt + (1 + c) * hn;
            double acc = 0.0;
            for (int64_t j = 0; j < hn; ++j) acc += dvec[(size_t)j] * (double)wc[j];
            route_scores[c] = (double)bias[c] + acc * inv_norm;
        }

        double q_hard = 0.0;
        if (mlp_tbl != nullptr && mlp_dp >= 1 && mlp_dp <= OPENCAST_MLP_MAX_PROJ &&
            mlp_dh >= 1 && mlp_dh <= OPENCAST_MLP_MAX_HID) {
            const float* P_mat     = mlp_tbl;
            const float* W1_mat    = P_mat  + (size_t)mlp_dp * (size_t)hn;
            const float* b1_vec    = W1_mat + (size_t)mlp_dh * (size_t)(2 * mlp_dp);
            const float* W2_mat    = b1_vec + (size_t)mlp_dh;
            const float* b2_vec    = W2_mat + (size_t)n_routes * (size_t)mlp_dh;
            const float* val_w_vec = b2_vec + (size_t)n_routes;
            const double val_b_sc  = (double)val_w_vec[mlp_dh];
            const float* short_pen = val_w_vec + (size_t)mlp_dh + 1u;

            int64_t r_first = r;
            for (int64_t k = 0; k <= r; ++k) {
                const int32_t fk = of[k];
                if ((fk & 0xF) == 1 && ((fk >> 8) & 0xFFF) == slot) {
                    r_first = k;
                    break;
                }
            }
            int64_t ctx_rows[OPENCAST_MLP_MAX_CTX];
            int32_t n_ctx = 0;
            const int64_t span = r - r_first + 1;
            const int64_t k_cand = std::min<int64_t>(span, (int64_t)mlp_ctx_cap);
            if (k_cand <= 1) {
                ctx_rows[n_ctx++] = r;
            } else {
                for (int64_t t = 0; t < k_cand; ++t) {
                    const int64_t idx = r_first + (t * (r - r_first)) / (k_cand - 1);
                    const int32_t fi  = of[idx];
                    if ((fi & 0xF) == 1 && ((fi >> 8) & 0xFFF) == slot &&
                        (n_ctx == 0 || ctx_rows[n_ctx - 1] != idx)) {
                        ctx_rows[n_ctx++] = idx;
                    }
                }
                if (n_ctx == 0) ctx_rows[n_ctx++] = r;
            }

            double p_last[OPENCAST_MLP_MAX_PROJ] = {};
            double p_ctx[OPENCAST_MLP_MAX_PROJ]  = {};
            if (has_early_rt) {
                const bool have_e = slot_eproj != nullptr && slot_hearly != nullptr &&
                                    slot >= 0 && slot < OPENCAST_MAX_PLUGIN_SLOTS &&
                                    slot_hearly[slot] != 0;
                for (int32_t k = 0; k < mlp_dp; ++k) {
                    const float* pk = P_mat + (size_t)k * (size_t)hn;
                    double acc = 0.0;
                    for (int64_t j = 0; j < hn; ++j) acc += (dvec[(size_t)j] * inv_norm) * (double)pk[j];
                    p_last[k] = acc;
                    p_ctx[k]  = have_e ? (double)slot_eproj[(size_t)slot * (size_t)OPENCAST_MLP_MAX_PROJ + (size_t)k]
                                       : 0.0;
                }
                if (have_e) slot_hearly[slot] = 0;
            } else if (n_ctx <= 1) {
                for (int32_t k = 0; k < mlp_dp; ++k) {
                    const float* pk = P_mat + (size_t)k * (size_t)hn;
                    double acc = 0.0;
                    for (int64_t j = 0; j < hn; ++j) acc += (dvec[(size_t)j] * inv_norm) * (double)pk[j];
                    p_last[k] = acc;
                    p_ctx[k]  = acc;
                }
            } else {
                double ctx_invn[OPENCAST_MLP_MAX_CTX] = {};
                double ctx_w[OPENCAST_MLP_MAX_CTX]    = {};
                const double w_denom = 0.5 * (double)(n_ctx * (n_ctx + 1));
                for (int32_t q = 0; q < n_ctx; ++q) {
                    ctx_w[q] = (double)(q + 1) / w_denom;
                    const int64_t rq = ctx_rows[q];
                    double ssq = 0.0;
                    for (int64_t j = 0; j < hn; ++j) {
                        const double dq = (double)ld_act(h, rq * hrow + j) - (double)mu[j];
                        ssq += dq * dq;
                    }
                    ctx_invn[q] = 1.0 / std::sqrt(ssq + 1e-12);
                }
                double zbar_sq = 0.0;
                for (int64_t j = 0; j < hn; ++j) {
                    double zb = 0.0;
                    for (int32_t q = 0; q < n_ctx; ++q) {
                        const double dq = (double)ld_act(h, ctx_rows[q] * hrow + j) - (double)mu[j];
                        zb += ctx_w[q] * dq * ctx_invn[q];
                    }
                    zbar_sq += zb * zb;
                }
                const double inv_zbar = 1.0 / std::sqrt(zbar_sq + 1e-12);
                for (int32_t k = 0; k < mlp_dp; ++k) {
                    const float* pk = P_mat + (size_t)k * (size_t)hn;
                    double acc_l = 0.0, acc_c = 0.0;
                    for (int64_t j = 0; j < hn; ++j) {
                        double zb = 0.0;
                        for (int32_t q = 0; q < n_ctx; ++q) {
                            const double dq = (double)ld_act(h, ctx_rows[q] * hrow + j) - (double)mu[j];
                            zb += ctx_w[q] * dq * ctx_invn[q];
                        }
                        const double pk_j = (double)pk[j];
                        acc_l += (dvec[(size_t)j] * inv_norm) * pk_j;
                        acc_c += (zb * inv_zbar) * pk_j;
                    }
                    p_last[k] = acc_l;
                    p_ctx[k]  = acc_c;
                }
            }

            double u_hid[OPENCAST_MLP_MAX_HID] = {};
            for (int32_t j = 0; j < mlp_dh; ++j) {
                const float* w1j = W1_mat + (size_t)j * (size_t)(2 * mlp_dp);
                double pre = (double)b1_vec[j];
                for (int32_t k = 0; k < mlp_dp; ++k) {
                    pre += (double)w1j[k] * p_last[k] + (double)w1j[mlp_dp + k] * p_ctx[k];
                }
                const double cpre = std::max(-60.0, std::min(60.0, pre));
                u_hid[j] = pre / (1.0 + std::exp(-cpre));
            }
            if (mlp_has_val) {
                double vpre = val_b_sc;
                for (int32_t j = 0; j < mlp_dh; ++j) vpre += (double)val_w_vec[j] * u_hid[j];
                const double cv = std::max(-60.0, std::min(60.0, vpre));
                q_hard = 1.0 / (1.0 + std::exp(-cv));
            }
            for (int64_t c = 0; c < n_routes; ++c) {
                const float* w2c = W2_mat + (size_t)c * (size_t)mlp_dh;
                double mc = (double)b2_vec[c];
                for (int32_t j = 0; j < mlp_dh; ++j) mc += (double)w2c[j] * u_hid[j];
                const double pen = (mlp_has_val && mlp_unst_th > 0.0 && q_hard > mlp_unst_th)
                                       ? ((double)short_pen[c] * (q_hard - mlp_unst_th))
                                       : 0.0;
                route_scores[c] += mlp_scale * mc - pen;
            }
        }

        int32_t best = -1, second_idx = -1;
        double best_s = -1e30, second_s = -1e30;
        for (int64_t c = 0; c < n_routes; ++c) {
            const double sc = route_scores[c];
            if (sc > best_s) {
                second_s   = best_s;
                second_idx = best;
                best_s     = sc;
                best       = (int32_t)c;
            } else if (sc > second_s) {
                second_s   = sc;
                second_idx = (int32_t)c;
            }
        }

        const bool eval_ood  = (ood_rank > 0 && ob != nullptr) || (os != nullptr);
        const bool check_ood = eval_ood && (ood_max > 0.0);
        double ood_dist = 0.0;
        if (eval_ood) {
            const double norm_sq = os ? ss_w : ss;
            const double s_ood = ood_norm ? (1.0 / std::sqrt(norm_sq + 1e-12)) : 1.0;
            const double z_sq  = ood_norm ? (norm_sq * s_ood * s_ood) : norm_sq;
            double proj_sq = 0.0;
            if (ob && ood_rank > 0) {
                for (int64_t k = 0; k < ood_rank; ++k) {
                    const float* uk = ob + k * hn;
                    double acc = 0.0;
                    for (int64_t j = 0; j < hn; ++j) {
                        const double z = (os ? dvec[(size_t)j] * (double)os[j] : dvec[(size_t)j]) * s_ood;
                        acc += z * (double)uk[j];
                    }
                    proj_sq += acc * acc;
                }
            }
            ood_dist = std::sqrt(std::max(0.0, z_sq - proj_sq));
        }

        int abstained = 0;
        const double margin = (n_routes > 1) ? (best_s - second_s) : 0.0;
        if (mlp_has_mina) {
            if (best_s < mlp_min_act) { best = -1; abstained = 1; }
        } else if (n_routes > 1 && margin < min_margin) {
            best = -1;
            abstained = 1;
        }
        if (check_ood && ood_dist > ood_max) { best = -1; abstained = 2; }

        int32_t blend_r2 = -1;
        float   blend_w2 = 0.0f;
        if (best >= 0 && mlp_topk >= 2 && n_routes >= 2 && second_idx >= 0 && second_idx != best) {
            const bool second_ok = mlp_has_mina ? (second_s >= mlp_min_act) : (second_s > 0.0);
            if (second_ok) {
                const double diff_s = std::max(-60.0, std::min(60.0, (best_s - second_s) / mlp_temp));
                const double p2     = 1.0 / (1.0 + std::exp(diff_s));
                if (p2 >= mlp_min_p2 && p2 <= 0.5) {
                    blend_r2 = second_idx;
                    blend_w2 = (float)p2;
                }
            }
        }

        int32_t best_think = best;
        if (trt) {
            const float* tmu = trt;
            double tss = 0.0;
            for (int64_t j = 0; j < hn; ++j) {
                const double td = (double)ld_act(h, r * hrow + j) - (double)tmu[j];
                dvec[(size_t)j] = td;
                tss += td * td;
            }
            const double tinv_norm = 1.0 / std::sqrt(tss + 1e-12);
            const float* tbias = trt + (1 + n_routes) * hn;
            int32_t tbest = -1;
            double tbest_s = -1e30, tsecond_s = -1e30;
            for (int64_t c = 0; c < n_routes; ++c) {
                const float* twc = trt + (1 + c) * hn;
                double acc = 0.0;
                for (int64_t j = 0; j < hn; ++j) acc += dvec[(size_t)j] * (double)twc[j];
                const double sc = (double)tbias[c] + acc * tinv_norm;
                if (sc > tbest_s) { tsecond_s = tbest_s; tbest_s = sc; tbest = (int32_t)c; }
                else if (sc > tsecond_s) { tsecond_s = sc; }
            }
            const double tmargin = (n_routes > 1) ? (tbest_s - tsecond_s) : 0.0;
            if (n_routes > 1 && tmargin < min_margin) tbest = -1;
            if (check_ood && ood_dist > ood_max) tbest = -1;
            best_think = tbest;
        }

        int32_t  forced      = 0;
        int32_t  skip_ans    = 0;
        uint32_t guard_flags = param_guard_flags;
        if ((int32_t)slot == min_route_slot && telem) {
            const uint32_t req = __atomic_load_n(&telem->judge_req_seq, __ATOMIC_ACQUIRE);
            uint32_t ack = __atomic_load_n(&telem->judge_ack_seq[rk], __ATOMIC_RELAXED);
            if (req != ack &&
                __atomic_compare_exchange_n(&telem->judge_ack_seq[rk], &ack, req,
                                            false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                const int32_t  fr  = __atomic_load_n(&telem->judge_forced_route, __ATOMIC_RELAXED);
                const int32_t  ftr = __atomic_load_n(&telem->judge_forced_think_route, __ATOMIC_RELAXED);
                const int32_t  sa  = __atomic_load_n(&telem->judge_skip_answer, __ATOMIC_RELAXED);
                const uint32_t gf  = __atomic_load_n(&telem->judge_guard_flags, __ATOMIC_RELAXED);
                if (fr >= 0 && fr < (int32_t)n_routes) {
                    best      = fr;
                    forced    = 1;
                    abstained = 0;
                    if (ftr < 0) best_think = fr;
                }
                if (ftr >= 0 && ftr < (int32_t)n_routes) {
                    best_think = ftr;
                    forced     = 1;
                }
                skip_ans    = (sa != 0) ? 1 : 0;
                guard_flags |= gf;
            }
        }
        if (forced) {
            blend_r2 = -1;
            blend_w2 = 0.0f;
        }

        sr[slot] = best;
        float* slot_ood_sc = (bi && bi->d_slot_ood_scale) ? bi->d_slot_ood_scale
                                                          : g_host_state.slot_ood_scale.data();
        if (slot >= 0 && slot < OPENCAST_MAX_PLUGIN_SLOTS) {
            if (slot_rt) slot_rt[slot] = best;
            if (slot_th_rt) slot_th_rt[slot] = best_think;
            if (slot_sk) slot_sk[slot] = skip_ans;
            if (slot_gf) slot_gf[slot] = guard_flags;
            if (slot_br2) slot_br2[slot] = blend_r2;
            if (slot_bw2) slot_bw2[slot] = blend_w2;
            if (slot_diff) slot_diff[slot] = (float)q_hard;
            if (slot_ood_sc) {
                slot_ood_sc[slot] = (forced || !check_ood)
                                        ? 1.0f
                                        : ocast_ood_gate_scale_host(ood_dist, ood_max);
            }
        }
        if (rk == 0 && telem) {
            const uint32_t cur = __atomic_fetch_add(&telem->write_cursor, 1u, __ATOMIC_RELAXED);
            auto& ev = telem->ring[cur & (OPENCAST_ROUTE_RING_CAP - 1)];
            ev.slot         = (int32_t)slot;
            ev.batch_rows   = (int32_t)rows;
            ev.route        = best;
            ev.think_route  = best_think;
            ev.forced       = forced;
            ev.guard_flags  = guard_flags;
            ev.blend_route2 = blend_r2;
            ev.blend_w2_q   = (uint16_t)std::max(0, std::min(1000, (int)std::lround(blend_w2 * 1000.0f)));
            ev.difficulty_q = (uint16_t)std::max(0, std::min(1000, (int)std::lround(q_hard * 1000.0)));
            __atomic_store_n(&ev.seq, cur + 1u, __ATOMIC_RELEASE);
        }
        if (tr) {
            float* tslot = tr + slot * 6;
            tslot[0] = (float)best;
            tslot[1] = (float)best_s;
            tslot[2] = (n_routes > 1) ? (float)second_s : 0.0f;
            tslot[3] = (float)margin;
            tslot[4] = (float)ood_dist;
            tslot[5] = (float)abstained;
        }
    }
    return RAD_OK;
}

extern "C" int ocast_hc_cast_add_host(const RadArgs* a, RadStream) {
    if (!have_t(a, 5)) return RAD_E_INVAL;
    const RadTensor* h         = &a->t[0];
    const RadTensor* v         = &a->t[1];
    const RadTensor* on        = &a->t[2];
    const RadTensor* seq_route = &a->t[3];
    const RadTensor* rmap      = &a->t[4];
    const RadTensor* ecfg_t    = opt_t(a, 5);
    const RadTensor* lr_u_t    = opt_t(a, 6);
    const RadTensor* lr_v_t    = opt_t(a, 7);
    const RadTensor* lr_b_t    = opt_t(a, 8);
    const RadTensor* exp_rho_t = opt_t(a, 9);
    const RadTensor* exp_ss_t  = opt_t(a, 10);
    if (!supported_act_dt(h->dtype) || v->dtype != RAD_F32 ||
        on->dtype != RAD_I32 || seq_route->dtype != RAD_I32 || rmap->dtype != RAD_I32)
        return RAD_E_INVAL;
    if ((ecfg_t && ecfg_t->dtype != RAD_F32) ||
        (lr_u_t && lr_u_t->dtype != RAD_F32) ||
        (lr_v_t && lr_v_t->dtype != RAD_F32) ||
        (lr_b_t && lr_b_t->dtype != RAD_F32) ||
        (exp_rho_t && exp_rho_t->dtype != RAD_F32) ||
        (exp_ss_t && exp_ss_t->dtype != RAD_F32))
        return RAD_E_DTYPE;

    const auto* bi = static_cast<const ocast::BoundOpInstance*>(a->instance);
    const int     phase_allow = ocast_phase_allow_mask(bi);
    if (phase_allow == 0) return RAD_OK;

    const int64_t n         = p_int(a, "n", 0);
    const int64_t hc        = p_int(a, "hc", 0);
    const int64_t n_routes  = p_int(a, "n_routes", 0);
    const int64_t n_experts = p_int(a, "n_experts", 0);
    const int64_t max_slots = p_int(a, "max_slots", 0);
    const auto*   lv        = resolve_host_cast_layer_view(bi, a, v->data, rmap->data);
    const bool    lv_has_cast = (lv && lv->d_v != nullptr);
    const bool    bi_has_cast = (bi && bi->d_v != nullptr);
    const int64_t lr_rank   = (lv_has_cast || bi_has_cast) ? (int64_t)bi->lr_rank : p_int(a, "lr_rank", 0);
    double        sc        = p_f64(a, "scale", 1.0);
    if (bi) sc *= (double)bi->alpha_scale;
    if (n <= 0 || hc < 1 || n_routes < 1 || n_routes > 16 ||
        n_experts < 1 || n_experts > 16 || max_slots < 1 || lr_rank < 0 || lr_rank > kMaxLowRank)
        return RAD_E_SHAPE;
    if (bi && (lv_has_cast || bi_has_cast || bi->d_exp_rho || bi->d_exp_sscale || bi->d_exp_guard_mask)) {
        if (bi->n_experts > 0 && n_experts > (int64_t)bi->n_experts) return RAD_E_SHAPE;
        if (bi->n_routes > 0 && n_routes > (int64_t)bi->n_routes) return RAD_E_SHAPE;
    }

    int64_t hn = 0, v_req = 0, er_req = 0;
    if (!mul_i64_ok(hc, n, &hn) ||
        !mul_i64_ok(n_experts, hn, &v_req) ||
        !mul_i64_ok(n_experts, hc, &er_req))
        return RAD_E_SHAPE;
    const int64_t rows = rows_of(h, hn);
    const int64_t hrow = row_pitch(h, hn);
    if (rows <= 0 || t_numel(v) < v_req || t_numel(on) < rows ||
        t_numel(seq_route) < max_slots || t_numel(rmap) < n_routes * 3)
        return RAD_E_SHAPE;
    if (ecfg_t && t_numel(ecfg_t) < n_experts * 4) return RAD_E_SHAPE;
    if (exp_rho_t && t_numel(exp_rho_t) < er_req) return RAD_E_SHAPE;
    if (exp_ss_t && t_numel(exp_ss_t) < er_req) return RAD_E_SHAPE;
    if (lr_rank > 0 && (lr_u_t || lr_v_t || lr_b_t)) {
        int64_t lrb = 0, lruv = 0;
        if (!mul_i64_ok(n_experts, hc, &lrb) ||
            !mul_i64_ok(lrb, lr_rank, &lrb) ||
            !mul_i64_ok(lrb, n, &lruv))
            return RAD_E_SHAPE;
        if (lr_u_t && t_numel(lr_u_t) < lruv) return RAD_E_SHAPE;
        if (lr_v_t && t_numel(lr_v_t) < lruv) return RAD_E_SHAPE;
        if (lr_b_t && t_numel(lr_b_t) < lrb)  return RAD_E_SHAPE;
    }

    const float*   vt     = lv_has_cast ? lv->d_v    : (bi_has_cast ? bi->d_v    : static_cast<const float*>(v->data));
    const int32_t* of     = static_cast<const int32_t*>(on->data);
    const int32_t* sr     = static_cast<const int32_t*>(seq_route->data);
    const int32_t* rm     = static_cast<const int32_t*>(rmap->data);
    const float*   ec     = lv_has_cast ? lv->d_ecfg : (bi_has_cast ? bi->d_ecfg : (ecfg_t ? static_cast<const float*>(ecfg_t->data) : nullptr));
    const float*   lru    = lv_has_cast ? lv->d_lr_u : (bi_has_cast ? bi->d_lr_u : (lr_u_t ? static_cast<const float*>(lr_u_t->data) : nullptr));
    const float*   lrv    = lv_has_cast ? lv->d_lr_v : (bi_has_cast ? bi->d_lr_v : (lr_v_t ? static_cast<const float*>(lr_v_t->data) : nullptr));
    const float*   lrb    = lv_has_cast ? lv->d_lr_b : (bi_has_cast ? bi->d_lr_b : (lr_b_t ? static_cast<const float*>(lr_b_t->data) : nullptr));
    const float*   erho   = lv_has_cast ? lv->d_exp_rho : ((bi && bi->d_exp_rho) ? bi->d_exp_rho : (exp_rho_t ? static_cast<const float*>(exp_rho_t->data) : nullptr));
    const float*   ess    = lv_has_cast ? lv->d_exp_sscale : ((bi && bi->d_exp_sscale) ? bi->d_exp_sscale : (exp_ss_t ? static_cast<const float*>(exp_ss_t->data) : nullptr));
    const int32_t* slot_pos      = (bi && bi->d_slot_pos) ? bi->d_slot_pos : g_host_state.slot_pos.data();
    const float*   slot_ood_sc   = (bi && bi->d_slot_ood_scale) ? bi->d_slot_ood_scale : g_host_state.slot_ood_scale.data();
    const int32_t* slot_skip_ans = (bi && bi->d_slot_skip_answer) ? bi->d_slot_skip_answer : g_host_state.slot_skip_answer.data();
    const int32_t* slot_th_rt    = (bi && bi->d_slot_think_route) ? bi->d_slot_think_route : g_host_state.slot_think_route.data();
    const bool     use_think_rt  = (bi && bi->has_think_router != 0);
    const uint32_t* slot_cond    = (bi && bi->d_slot_cond_latch) ? bi->d_slot_cond_latch : g_host_state.slot_cond_latch.data();
    const uint32_t* slot_gf      = (bi && bi->d_slot_guard_flags) ? bi->d_slot_guard_flags : g_host_state.slot_guard_flags.data();
    const uint32_t* exp_gmask    = bi ? bi->d_exp_guard_mask : nullptr;
    const uint32_t  cprobe_mask  = bi ? bi->cond_probe_mask : 0u;
    const bool      req_cond_exp = (bi && bi->require_cond_experts != 0 && cprobe_mask != 0u);
    const int       cmode_and    = bi ? bi->cond_mode_and : 0;
    const int32_t*  slot_br2     = (bi && bi->d_slot_blend_route2) ? bi->d_slot_blend_route2 : g_host_state.slot_blend_route2.data();
    const float*    slot_bw2     = (bi && bi->d_slot_blend_w2)     ? bi->d_slot_blend_w2     : g_host_state.slot_blend_w2.data();
    const float*    slot_diff    = (bi && bi->d_slot_difficulty)   ? bi->d_slot_difficulty   : g_host_state.slot_difficulty.data();
    const float     unst_thresh  = bi ? bi->mlp_unstarve_thresh : 0.0f;

    std::vector<double> hv((size_t)n);
    auto apply_host_expert_stream = [&](int32_t exp_id, int64_t s, double eff_sc, bool apply_rho, bool* mod) {
        int emode = 0, eis_cos = 0;
        double etarget = 0.0;
        if (ec) {
            if (ec[exp_id * 4 + 3] == 0.0f) return;
            emode   = (int)ec[exp_id * 4 + 0];
            etarget = (double)ec[exp_id * 4 + 1];
            eis_cos = (int)ec[exp_id * 4 + 2];
        }
        const double rho_s = (apply_rho && erho) ? (double)erho[(int64_t)exp_id * hc + s] : 1.0;
        const double ss_s  = ess ? (double)ess[(int64_t)exp_id * hc + s] : 1.0;
        if (emode == 4) {
            if (lru && lrv && lrb && lr_rank > 0) {
                const int64_t base_r = ((int64_t)exp_id * hc + s) * lr_rank;
                steer_lowrank_f64(hv.data(), n, lru + base_r * n, lrv + base_r * n,
                                  lrb + base_r, lr_rank, etarget * eff_sc, mod, rho_s, ss_s);
            }
        } else if (emode == 5) {
            const float* u_ptrs[kMaxLowRank];
            int64_t r_cnt = 0;
            if (lru && lr_rank > 0) {
                const int64_t base_r = ((int64_t)exp_id * hc + s) * lr_rank;
                r_cnt = lr_rank;
                for (int64_t k = 0; k < r_cnt; ++k) u_ptrs[k] = lru + (base_r + k) * n;
            } else {
                u_ptrs[0] = vt + ((int64_t)exp_id * hc + s) * n;
                r_cnt = 1;
            }
            steer_subspace_f64(hv.data(), n, u_ptrs, r_cnt, eff_sc, etarget, eis_cos, mod, rho_s, ss_s);
        } else {
            const float* vs = vt + ((int64_t)exp_id * hc + s) * n;
            steer_stream_f64(hv.data(), vs, n, eff_sc, emode, etarget, eis_cos, mod, rho_s, ss_s);
        }
    };

    for (int64_t r = 0; r < rows; ++r) {
        const int32_t flag = of[r];
        const int64_t phase = flag & 0xF;
        if (phase < 2 || phase > 4 || ((phase_allow >> (phase - 2)) & 1) == 0) continue;
        const int64_t slot = (flag >> 8) & 0xFFF;
        if (slot < 0 || slot >= max_slots) continue;
        if (phase == 4 && slot_skip_ans && slot < OPENCAST_MAX_PLUGIN_SLOTS && slot_skip_ans[slot] != 0)
            continue;
        if (req_cond_exp && slot < OPENCAST_MAX_PLUGIN_SLOTS &&
            !ocast_cond_latch_ok_host(slot_cond ? slot_cond[slot] : 0u, cprobe_mask, cmode_and))
            continue;
        const int32_t route = ((phase == 2 || phase == 3) && use_think_rt &&
                               slot < OPENCAST_MAX_PLUGIN_SLOTS && slot_th_rt)
                                  ? slot_th_rt[slot]
                                  : sr[slot];
        if (route < 0 || route >= n_routes) continue;
        const int32_t expert = rm[route * 3 + (phase - 2)];
        if (expert < 0 || expert >= n_experts) continue;
        if ((phase == 2 || phase == 3) && expert == 0 && rm[route * 3 + 2] != 0 &&
            unst_thresh > 0.0f && slot < OPENCAST_MAX_PLUGIN_SLOTS && slot_diff &&
            slot_diff[slot] >= unst_thresh)
            continue;
        if (exp_gmask && slot_gf && slot < OPENCAST_MAX_PLUGIN_SLOTS &&
            (exp_gmask[expert] & slot_gf[slot]) != 0u)
            continue;
        if (ec && ec[expert * 4 + 3] == 0.0f) continue;

        int32_t expert2 = -1;
        double  w1 = 1.0, w2 = 0.0;
        if (phase == 4 && slot < OPENCAST_MAX_PLUGIN_SLOTS && slot_br2 && slot_bw2) {
            const int32_t r2 = slot_br2[slot];
            const float   bw = slot_bw2[slot];
            if (r2 >= 0 && r2 < n_routes && r2 != route && bw > 1e-4f && bw < 1.0f) {
                const int32_t c2 = rm[r2 * 3 + 2];
                const bool g2 = (c2 >= 0 && c2 < n_experts && exp_gmask && slot_gf &&
                                 (exp_gmask[c2] & slot_gf[slot]) != 0u);
                if (!g2 && c2 >= 0 && c2 < n_experts && c2 != expert && (!ec || ec[c2 * 4 + 3] != 0.0f)) {
                    expert2 = c2;
                    w2      = (double)bw;
                    w1      = 1.0 - w2;
                }
            }
        }

        const double sc_eff = sc * ocast_row_ans_scale(flag, phase) *
                              ocast_slot_ctx_ood_scale_host(slot, slot_pos, slot_ood_sc);
        const int64_t hb = r * hrow;
        for (int64_t s = 0; s < hc; ++s) {
            for (int64_t i = 0; i < n; ++i) hv[(size_t)i] = (double)ld_act(h, hb + s * n + i);
            bool modified = false;
            apply_host_expert_stream(expert, s, sc_eff * w1, true, &modified);
            if (expert2 >= 0) {
                apply_host_expert_stream(expert2, s, sc_eff * w2, false, &modified);
            }
            if (modified) {
                for (int64_t i = 0; i < n; ++i) st_act(h, hb + s * n + i, (float)hv[(size_t)i]);
            }
        }
    }
    return RAD_OK;
}

extern "C" int ocast_hc_token_gate_eval_host(const RadArgs* a, RadStream) {
    if (!have_t(a, 5)) return RAD_E_INVAL;
    const RadTensor* h         = &a->t[0];
    const RadTensor* gtbl      = &a->t[1];
    const RadTensor* gcfg      = &a->t[2];
    const RadTensor* on        = &a->t[3];
    const RadTensor* row_gates = &a->t[4];
    if (!supported_act_dt(h->dtype) || gtbl->dtype != RAD_F32 ||
        gcfg->dtype != RAD_F32 || on->dtype != RAD_I32 || row_gates->dtype != RAD_F32)
        return RAD_E_INVAL;

    const auto* bi = static_cast<const ocast::BoundOpInstance*>(a->instance);
    const int64_t n               = p_int(a, "n", 0);
    const int64_t hc              = p_int(a, "hc", 0);
    const int64_t n_gates         = p_int(a, "n_gates", 0);
    const int32_t eval_mask       = (int32_t)p_int(a, "eval_mask", -1);
    const int32_t raw_mode        = (int32_t)p_int(a, "raw_mode", 0);
    const int64_t k_protos        = (bi && bi->d_gtbl) ? (int64_t)bi->k_protos        : p_int(a, "k_protos", 1);
    const int32_t stream_mean_cos = (bi && bi->d_gtbl) ? (int32_t)bi->stream_mean_cos : (int32_t)p_int(a, "stream_mean_cos", 0);
    if (n <= 0 || hc < 1 || n_gates < 1 || n_gates > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES ||
        k_protos < 1 || k_protos > kMaxProtos)
        return RAD_E_SHAPE;
    if (bi && bi->n_gates > 0) {
        if (bi->d_gtbl && n_gates != (int64_t)bi->n_gates) return RAD_E_SHAPE;
        if ((bi->d_gcfg || bi->d_gate_guard_mask) && n_gates > (int64_t)bi->n_gates)
            return RAD_E_SHAPE;
    }

    int64_t hn = 0;
    if (!mul_i64_ok(hc, n, &hn)) return RAD_E_SHAPE;
    const int64_t rows  = rows_of(h, hn);
    const int64_t hrow  = row_pitch(h, hn);
    const int64_t rgrow = row_pitch(row_gates, n_gates);
    int64_t rg_req = 0;
    if (rows <= 0 || !mul_i64_ok(rows, n_gates, &rg_req) ||
        t_numel(on) < rows || t_numel(row_gates) < rg_req)
        return RAD_E_SHAPE;
    if (!bi || !bi->d_gtbl) {
        int64_t gtbl_req = 0;
        if (!mul_i64_ok((1 + k_protos) * n_gates, hn, &gtbl_req) || t_numel(gtbl) < gtbl_req)
            return RAD_E_SHAPE;
    }
    if (!bi || !bi->d_gcfg) {
        if (t_numel(gcfg) < n_gates * 5) return RAD_E_SHAPE;
    }

    if (bi && bi->layer_table) {
        bi->layer_table->calibrate_tgate_from_gcfg(gcfg->data, (int32_t)n_gates);
    }
    const float*   gt  = (bi && bi->d_gtbl) ? bi->d_gtbl : static_cast<const float*>(gtbl->data);
    const float*   cfg = (bi && bi->d_gcfg) ? bi->d_gcfg : static_cast<const float*>(gcfg->data);
    const int32_t* of  = static_cast<const int32_t*>(on->data);
    float*         rg  = static_cast<float*>(row_gates->data);
    float*         row_fp = (bi && bi->d_row_fp) ? bi->d_row_fp : g_host_state.row_fp.data();
    const int64_t  loop_g = bi ? (int64_t)bi->loop_pid_gate : 0;
    uint32_t*       slot_cond    = (bi && bi->d_slot_cond_latch)  ? bi->d_slot_cond_latch  : g_host_state.slot_cond_latch.data();
    const uint32_t* slot_gf      = (bi && bi->d_slot_guard_flags) ? bi->d_slot_guard_flags : g_host_state.slot_guard_flags.data();
    const uint32_t* gate_gmask   = bi ? bi->d_gate_guard_mask : nullptr;
    const uint32_t  cprobe_mask  = bi ? bi->cond_probe_mask : 0u;
    const uint32_t  req_cgmask   = bi ? bi->require_cond_gmask : 0u;
    const int       cmode_and    = bi ? bi->cond_mode_and : 0;
    const bool      has_early_rt = (bi && bi->has_early_router != 0 && bi->d_early_rtbl != nullptr &&
                                    bi->mlp_d_proj >= 1 && bi->mlp_d_proj <= OPENCAST_MLP_MAX_PROJ);
    const int64_t   early_g      = has_early_rt ? (int64_t)bi->early_probe_gate : -1;
    const int32_t   early_dp     = has_early_rt ? bi->mlp_d_proj : 0;
    const float*    early_rtbl   = has_early_rt ? bi->d_early_rtbl : nullptr;
    float*          slot_eproj   = (bi && bi->d_slot_early_proj) ? bi->d_slot_early_proj : g_host_state.slot_early_proj.data();
    int32_t*        slot_hearly  = (bi && bi->d_slot_has_early)  ? bi->d_slot_has_early  : g_host_state.slot_has_early.data();

    for (int64_t r = 0; r < rows; ++r) {
        const int32_t flag  = of[r];
        const int64_t phase = flag & 0xF;
        const int64_t slot  = (flag >> 8) & 0xFFF;
        for (int64_t g = 0; g < n_gates; ++g) {
            if (((eval_mask >> g) & 1) == 0) continue;
            const float tau_lo = cfg[g * 5 + 0];
            const float tau_hi = cfg[g * 5 + 1];
            const float gscale = cfg[g * 5 + 2];
            const float gsign  = cfg[g * 5 + 3];
            const int   pmask  = (int)cfg[g * 5 + 4];
            const bool  is_cprobe = ((cprobe_mask >> g) & 1u) != 0u;
            const bool  is_eprobe = has_early_rt && (g == early_g);

            if (phase == 1 && (is_cprobe || is_eprobe)) {
                rg[r * rgrow + g] = 0.0f;
                if (row_fp && g == loop_g && r < OPENCAST_MAX_ROW_FP) row_fp[r] = 0.0f;
                if (slot < 0 || slot >= OPENCAST_MAX_PLUGIN_SLOTS) continue;
                bool superseded = false;
                for (int64_t r2 = r + 1; r2 < rows; ++r2) {
                    const int32_t f2 = of[r2];
                    if ((f2 & 0xF) == 1 && ((f2 >> 8) & 0xFFF) == slot) {
                        superseded = true;
                        break;
                    }
                }
                if (superseded) continue;
                if (is_eprobe && early_rtbl && slot_eproj && slot_hearly) {
                    const float* emu = early_rtbl;
                    const float* ep_mat = early_rtbl + hn;
                    double ess = 0.0;
                    for (int64_t j = 0; j < hn; ++j) {
                        const double ed = (double)ld_act(h, r * hrow + j) - (double)emu[j];
                        ess += ed * ed;
                    }
                    const double einv_n = 1.0 / std::sqrt(ess + 1e-12);
                    for (int32_t k = 0; k < early_dp; ++k) {
                        const float* epk = ep_mat + (size_t)k * (size_t)hn;
                        double eacc = 0.0;
                        for (int64_t j = 0; j < hn; ++j) {
                            eacc += (((double)ld_act(h, r * hrow + j) - (double)emu[j]) * einv_n) *
                                    (double)epk[j];
                        }
                        slot_eproj[(size_t)slot * (size_t)OPENCAST_MLP_MAX_PROJ + (size_t)k] = (float)eacc;
                    }
                    slot_hearly[slot] = 1;
                }
                if (!is_cprobe || !slot_cond) continue;
                /* Evaluate prefill conditional probe on final prompt token of slot. */
                const float* mu_g = gt + g * hn;
                double pscore = 0.0;
                if (stream_mean_cos != 0 || k_protos > 1) {
                    double best_sc = -1e30;
                    bool any_p = false;
                    for (int64_t kp = 0; kp < k_protos; ++kp) {
                        const float* ck = gt + (n_gates + g * k_protos + kp) * hn;
                        double sum_cos = 0.0;
                        int n_valid = 0;
                        for (int64_t s = 0; s < hc; ++s) {
                            const float* mus = mu_g + s * n;
                            const float* cks = ck + s * n;
                            double ss_h = 0.0, ss_c = 0.0, dot_hc = 0.0;
                            for (int64_t j = 0; j < n; ++j) {
                                const double d  = (double)ld_act(h, r * hrow + s * n + j) - (double)mus[j];
                                const double cv = (double)cks[j];
                                ss_h += d * d; ss_c += cv * cv; dot_hc += d * cv;
                            }
                            if (std::isfinite(ss_h) && std::isfinite(ss_c) && std::isfinite(dot_hc) &&
                                ss_h > 1e-12 && ss_c > 1e-12) {
                                const double cs = std::max(-1.0, std::min(1.0,
                                                           dot_hc / (std::sqrt(ss_h) * std::sqrt(ss_c))));
                                if (std::isfinite(cs)) { sum_cos += cs; ++n_valid; }
                            }
                        }
                        if (n_valid > 0) {
                            const double cos_k = sum_cos / (double)n_valid;
                            if (!any_p || cos_k > best_sc) { best_sc = cos_k; any_p = true; }
                        }
                    }
                    pscore = any_p ? best_sc : 0.0;
                } else {
                    const float* c_g = gt + (n_gates + g) * hn;
                    double ss = 0.0, dot = 0.0;
                    for (int64_t j = 0; j < hn; ++j) {
                        const double d = (double)ld_act(h, r * hrow + j) - (double)mu_g[j];
                        ss += d * d; dot += d * (double)c_g[j];
                    }
                    pscore = dot / std::sqrt(ss + 1e-12);
                }
                const bool fired = ((double)gsign * pscore) >= (double)tau_lo;
                const uint32_t bit = (1u << (uint32_t)g);
                if (fired) __atomic_fetch_or(&slot_cond[slot], bit, __ATOMIC_RELAXED);
                else       __atomic_fetch_and(&slot_cond[slot], ~bit, __ATOMIC_RELAXED);
                continue;
            }

            if (phase < 2 || phase > 4) {
                rg[r * rgrow + g] = 0.0f;
                if (row_fp && g == loop_g && r < OPENCAST_MAX_ROW_FP) row_fp[r] = 0.0f;
                continue;
            }
            if (pmask <= 0 || ((pmask >> (phase - 2)) & 1) == 0) {
                rg[r * rgrow + g] = raw_mode ? -1.0f : 0.0f;
                if (row_fp && g == loop_g && r < OPENCAST_MAX_ROW_FP) row_fp[r] = 0.0f;
                continue;
            }
            if (slot >= 0 && slot < OPENCAST_MAX_PLUGIN_SLOTS) {
                if (((req_cgmask >> g) & 1u) != 0u && cprobe_mask != 0u &&
                    !ocast_cond_latch_ok_host(slot_cond ? slot_cond[slot] : 0u, cprobe_mask, cmode_and)) {
                    rg[r * rgrow + g] = 0.0f;
                    if (row_fp && g == loop_g && r < OPENCAST_MAX_ROW_FP) row_fp[r] = 0.0f;
                    continue;
                }
                if (gate_gmask && slot_gf && (gate_gmask[g] & slot_gf[slot]) != 0u) {
                    rg[r * rgrow + g] = 0.0f;
                    if (row_fp && g == loop_g && r < OPENCAST_MAX_ROW_FP) row_fp[r] = 0.0f;
                    continue;
                }
            }
            const float* mu_g = gt + g * hn;
            double score = 0.0;
            double s0_tot_h = 0.0;
            if (stream_mean_cos != 0 || k_protos > 1) {
                double best_score = -1e30;
                bool any_proto = false;
                for (int64_t kp = 0; kp < k_protos; ++kp) {
                    const float* ck = gt + (n_gates + g * k_protos + kp) * hn;
                    double sum_cos = 0.0;
                    int n_valid = 0;
                    for (int64_t s = 0; s < hc; ++s) {
                        const float* mus = mu_g + s * n;
                        const float* cks = ck + s * n;
                        double ss_h = 0.0, ss_c = 0.0, dot_hc = 0.0;
                        for (int64_t j = 0; j < n; ++j) {
                            const double d  = (double)ld_act(h, r * hrow + s * n + j) - (double)mus[j];
                            const double cv = (double)cks[j];
                            ss_h   += d * d;
                            ss_c   += cv * cv;
                            dot_hc += d * cv;
                        }
                        if (kp == 0 && s == 0 && std::isfinite(ss_h) && ss_h > 0.0) s0_tot_h = ss_h;
                        if (std::isfinite(ss_h) && std::isfinite(ss_c) && std::isfinite(dot_hc) &&
                            ss_h > 1e-12 && ss_c > 1e-12) {
                            const double cs = std::max(-1.0, std::min(1.0,
                                                       dot_hc / (std::sqrt(ss_h) * std::sqrt(ss_c))));
                            if (std::isfinite(cs)) {
                                sum_cos += cs;
                                ++n_valid;
                            }
                        }
                    }
                    if (n_valid > 0) {
                        const double cos_k = sum_cos / (double)n_valid;
                        if (!any_proto || cos_k > best_score) {
                            best_score = cos_k;
                            any_proto = true;
                        }
                    }
                }
                score = any_proto ? best_score : 0.0;
            } else {
                const float* c_g = gt + (n_gates + g) * hn;
                double ss = 0.0, dot = 0.0;
                for (int64_t j = 0; j < hn; ++j) {
                    const double d = (double)ld_act(h, r * hrow + j) - (double)mu_g[j];
                    ss  += d * d;
                    dot += d * (double)c_g[j];
                }
                score = dot / std::sqrt(ss + 1e-12);
                if (std::isfinite(ss) && ss > 0.0) s0_tot_h = ss;
            }
            const double v = (double)gsign * score;
            double e_t = 0.0;
            if (tau_hi > tau_lo) {
                const double t = (v - (double)tau_lo) / ((double)tau_hi - (double)tau_lo);
                e_t = std::max(0.0, std::min(1.0, t));
            } else {
                e_t = (v >= (double)tau_lo) ? 1.0 : 0.0;
            }
            const double ans_sc = ocast_row_ans_scale(flag, phase);
            rg[r * rgrow + g] = raw_mode ? (float)e_t : (float)(e_t * (double)gscale * ans_sc);
            if (row_fp && g == loop_g && r < OPENCAST_MAX_ROW_FP) {
                row_fp[r] = (phase == 2 || phase == 3)
                                ? (float)(score * 1000.0 + 0.01 * std::sqrt(std::max(0.0, s0_tot_h)))
                                : 0.0f;
            }
        }
    }
    return RAD_OK;
}

extern "C" int ocast_hc_token_gate_pid_host(const RadArgs* a, RadStream) {
    if (!a || a->n_t < 7 || !a->t) return RAD_E_INVAL;
    const RadTensor* row_gates = opt_t(a, 0);
    const RadTensor* pid_cfg   = opt_t(a, 1);
    const RadTensor* gcfg      = opt_t(a, 2);
    const RadTensor* on        = opt_t(a, 3);
    const RadTensor* cu        = opt_t(a, 4);
    const RadTensor* num_acc   = opt_t(a, 5);
    const RadTensor* pid_state = opt_t(a, 6);
    if (!row_gates || !pid_cfg || !gcfg || !on || !cu || !pid_state) return RAD_E_INVAL;
    if (row_gates->dtype != RAD_F32 || pid_cfg->dtype != RAD_F32 || gcfg->dtype != RAD_F32 ||
        on->dtype != RAD_I32 || cu->dtype != RAD_I32 || pid_state->dtype != RAD_F32)
        return RAD_E_INVAL;
    if (num_acc && num_acc->dtype != RAD_I32) return RAD_E_INVAL;

    const auto*   bi        = static_cast<const ocast::BoundOpInstance*>(a->instance);
    const int64_t n_gates   = p_int(a, "n_gates", 0);
    const int64_t max_slots = p_int(a, "max_slots", 0);
    const int64_t pid_hist  = p_int(a, "pid_hist", 65);
    const int32_t eval_mask = (int32_t)p_int(a, "eval_mask", -1);
    if (n_gates < 1 || n_gates > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES || max_slots < 1 || pid_hist < 1)
        return RAD_E_SHAPE;
    if (bi && (bi->d_gcfg || bi->d_gate_ema_cfg || bi->d_gate_guard_mask) &&
        bi->n_gates > 0 && n_gates > (int64_t)bi->n_gates)
        return RAD_E_SHAPE;

    const int64_t rows  = rows_of(row_gates, n_gates);
    const int64_t rgrow = row_pitch(row_gates, n_gates);
    const int64_t cu_n  = t_numel(cu);
    if (rows <= 0 || cu_n < 2) return RAD_E_SHAPE;
    const int64_t n_seq = cu_n - 1;
    int64_t pst_req = 0;
    if (!mul_i64_ok(max_slots, n_gates, &pst_req) ||
        !mul_i64_ok(pst_req, pid_hist, &pst_req) ||
        !mul_i64_ok(pst_req, 2, &pst_req))
        return RAD_E_SHAPE;
    if (t_numel(pid_cfg) < n_gates * 5 || t_numel(gcfg) < n_gates * 5 ||
        t_numel(on) < rows || (num_acc && t_numel(num_acc) < n_seq) ||
        t_numel(pid_state) < pst_req)
        return RAD_E_SHAPE;

    float*         rg  = static_cast<float*>(row_gates->data);
    const float*   pc  = static_cast<const float*>(pid_cfg->data);
    const float*   gc  = (bi && bi->d_gcfg) ? bi->d_gcfg : static_cast<const float*>(gcfg->data);
    const int32_t* of  = static_cast<const int32_t*>(on->data);
    const int32_t* cup = static_cast<const int32_t*>(cu->data);
    const int32_t* nap = num_acc ? static_cast<const int32_t*>(num_acc->data) : nullptr;
    float*         pst = static_cast<float*>(pid_state->data);

    const float*   slot_ood_sc      = (bi && bi->d_slot_ood_scale)   ? bi->d_slot_ood_scale   : g_host_state.slot_ood_scale.data();
    int32_t*       slot_pos         = (bi && bi->d_slot_pos)         ? bi->d_slot_pos         : g_host_state.slot_pos.data();
    int32_t*       slot_proposed    = (bi && bi->d_slot_proposed)    ? bi->d_slot_proposed    : g_host_state.slot_proposed.data();
    const float*   row_fp           = (bi && bi->d_row_fp)           ? bi->d_row_fp           : g_host_state.row_fp.data();
    float*         slot_fp_ring     = (bi && bi->d_slot_fp_ring)     ? bi->d_slot_fp_ring     : g_host_state.slot_fp_ring.data();
    int32_t*       slot_fp_len      = (bi && bi->d_slot_fp_len)      ? bi->d_slot_fp_len      : g_host_state.slot_fp_len.data();
    int32_t*       slot_fp_proposed = (bi && bi->d_slot_fp_proposed) ? bi->d_slot_fp_proposed : g_host_state.slot_fp_proposed.data();
    const int32_t* slot_route       = (bi && bi->d_slot_route)       ? bi->d_slot_route       : g_host_state.slot_route.data();
    const int32_t* slot_think_route = (bi && bi->d_slot_think_route) ? bi->d_slot_think_route : g_host_state.slot_think_route.data();
    float*         slot_true_pid    = (bi && bi->d_slot_true_pid)    ? bi->d_slot_true_pid    : g_host_state.slot_true_pid.data();
    const uint32_t* slot_cond       = (bi && bi->d_slot_cond_latch)  ? bi->d_slot_cond_latch  : g_host_state.slot_cond_latch.data();
    const uint32_t* slot_gf         = (bi && bi->d_slot_guard_flags) ? bi->d_slot_guard_flags : g_host_state.slot_guard_flags.data();
    const uint32_t* gate_gmask      = bi ? bi->d_gate_guard_mask : nullptr;
    const uint32_t  cprobe_mask     = bi ? bi->cond_probe_mask : 0u;
    const uint32_t  req_cgmask      = bi ? bi->require_cond_gmask : 0u;
    const int       cmode_and       = bi ? bi->cond_mode_and : 0;
    const float*    gate_ema_cfg    = (bi && bi->has_gate_ema) ? bi->d_gate_ema_cfg : nullptr;
    float*          slot_ema_hist   = (bi && bi->d_slot_ema_hist) ? bi->d_slot_ema_hist : g_host_state.slot_ema_hist.data();
    const bool      use_gate_ema    = (gate_ema_cfg != nullptr && slot_ema_hist != nullptr);
    const bool      use_think_rt    = (bi && bi->has_think_router != 0);
    const int32_t   primary_g       = bi ? bi->primary_pid_gate : 0;
    const int32_t   loop_g          = bi ? bi->loop_pid_gate    : 0;
    const bool      use_route_te    = (bi != nullptr && bi->has_route_te != 0 && bi->d_route_te_cfg != nullptr);
    const float*    slot_diff       = (bi && bi->d_slot_difficulty) ? bi->d_slot_difficulty : g_host_state.slot_difficulty.data();
    const float     unst_thresh     = bi ? bi->mlp_unstarve_thresh : 0.0f;

    /* Run primary_g first if active in eval_mask so same-call non-primary gates see updated slot_pos. */
    std::vector<int32_t> gate_order;
    gate_order.reserve((size_t)n_gates);
    if (primary_g >= 0 && primary_g < (int32_t)n_gates && ((eval_mask >> primary_g) & 1) != 0)
        gate_order.push_back(primary_g);
    for (int32_t g = 0; g < (int32_t)n_gates; ++g) {
        if (g != primary_g && ((eval_mask >> g) & 1) != 0) gate_order.push_back(g);
    }

    for (int64_t i = 0; i < n_seq; ++i) {
        const int32_t row0 = cup[i], row1 = cup[i + 1];
        if (row0 < 0 || row0 >= row1 || row0 >= rows) continue;
        const int32_t rend = (row1 < (int32_t)rows) ? row1 : (int32_t)rows;
        const int32_t f0 = of[row0], fl = of[rend - 1];
        if ((f0 & 0xF) < 2 && (fl & 0xF) < 2) continue;
        const int32_t active_flag = ((f0 & 0xF) >= 2) ? f0 : fl;
        if ((active_flag & 0xF) > 4) continue;
        const int32_t slot = (active_flag >> 8) & 0xFFF;
        if (slot < 0 || slot >= max_slots) continue;

        const int32_t n_acc = nap ? nap[i] : 1;
        int32_t prev_idx = n_acc - 1;
        if (prev_idx < 0) prev_idx = 0;
        if (prev_idx >= (int32_t)pid_hist) prev_idx = (int32_t)pid_hist - 1;

        const int32_t q_len = rend - row0;
        const bool is_prefill_chunk = ((f0 & 0x20) != 0) || ((fl & 0x20) != 0) ||
                                      ((f0 & 0xF) < 2) || (q_len > (int32_t)pid_hist);
        const bool valid_pslot = (slot >= 0 && slot < OPENCAST_MAX_PLUGIN_SLOTS);
        bool    defer_prefill_pos = false;
        int32_t deferred_end_pos  = 0;

        /* Execute primary_g first per sequence: decode updates slot_pos immediately so
         * non-primary gates see batch start pos; prefill defers slot_pos commit until
         * after all gates run so every gate observes the exact pre-chunk start pos. */
        for (int32_t g : gate_order) {
            const float kp = pc[g * 5 + 0], ki = pc[g * 5 + 1], kd = pc[g * 5 + 2];
            const float gamma = pc[g * 5 + 3], i_max = pc[g * 5 + 4];
            const float gscale = gc[g * 5 + 2];

            const bool split_true_pid = use_route_te && valid_pslot && (g == loop_g) &&
                                        (slot_true_pid != nullptr) && (pid_hist <= OPENCAST_PID_HIST_CAP);

            float* hist = pst + (((int64_t)slot * n_gates + g) * pid_hist) * 2;
            float* true_hist = split_true_pid
                                   ? (slot_true_pid + (int64_t)slot * OPENCAST_PID_HIST_CAP * 2)
                                   : hist;
            float I_prev = true_hist[prev_idx * 2 + 0];
            float e_prev = true_hist[prev_idx * 2 + 1];
            if (!std::isfinite(I_prev) || I_prev < 0.0f) I_prev = 0.0f;
            if (I_prev > i_max) I_prev = i_max;
            if (!std::isfinite(e_prev) || e_prev < 0.0f) e_prev = 0.0f;
            if (e_prev > 1.0f) e_prev = 1.0f;

            const bool is_primary = valid_pslot && (slot_pos != nullptr) &&
                                    (slot_proposed != nullptr) && (g == primary_g);
            int32_t cur_pos = (valid_pslot && slot_pos) ? slot_pos[slot] : 0;
            if (is_primary && !is_prefill_chunk) {
                const int32_t prev_prop = slot_proposed[slot];
                if (prev_prop > 0) {
                    const int32_t acc = (n_acc < 1) ? 1 : ((n_acc < prev_prop) ? n_acc : prev_prop);
                    cur_pos += acc;
                }
            }

            const float ood_sc = (valid_pslot && slot_ood_sc && std::isfinite(slot_ood_sc[slot]) &&
                                  slot_ood_sc[slot] > 0.0f)
                                     ? slot_ood_sc[slot]
                                     : 1.0f;

            const bool track_loop = valid_pslot && (g == loop_g) && (row_fp != nullptr) &&
                                    (slot_fp_ring != nullptr) && (slot_fp_len != nullptr) &&
                                    (slot_fp_proposed != nullptr);
            float* fp_ring = track_loop ? (slot_fp_ring + (int64_t)slot * OPENCAST_LOOP_RING_LEN) : nullptr;
            int32_t fp_len = track_loop ? slot_fp_len[slot] : 0;
            if (track_loop && !is_prefill_chunk) {
                const int32_t prev_fp_prop = slot_fp_proposed[slot];
                if (prev_fp_prop > 0) {
                    const int32_t acc = (n_acc < 1) ? 1 : ((n_acc < prev_fp_prop) ? n_acc : prev_fp_prop);
                    const int32_t rejected = prev_fp_prop - acc;
                    fp_len = (fp_len > rejected) ? (fp_len - rejected) : 0;
                }
            }
            const int32_t slot_rt = (valid_pslot && use_think_rt && slot_think_route)
                                        ? slot_think_route[slot]
                                        : ((valid_pslot && slot_route) ? slot_route[slot] : -1);
            const uint32_t cur_gf = (valid_pslot && slot_gf) ? slot_gf[slot] : 0u;
            const bool force_close = (cur_gf & OCAST_GUARD_FORCE_CLOSE_HINT) != 0u;
            bool gate_blocked = false;
            if (valid_pslot) {
                if (((req_cgmask >> g) & 1u) != 0u && cprobe_mask != 0u &&
                    !ocast_cond_latch_ok_host(slot_cond ? slot_cond[slot] : 0u, cprobe_mask, cmode_and)) {
                    gate_blocked = true;
                }
                if (gate_gmask && (gate_gmask[g] & cur_gf) != 0u) {
                    gate_blocked = true;
                }
            }

            const bool track_ema = use_gate_ema && valid_pslot && (pid_hist <= OPENCAST_PID_HIST_CAP);
            float* ema_hist = track_ema
                                  ? (slot_ema_hist + (((int64_t)slot * RAD_CONTROL_VECTOR_MAX_TOKEN_GATES + g) *
                                                      OPENCAST_PID_HIST_CAP) * 2)
                                  : nullptr;
            const float ema_a    = track_ema ? gate_ema_cfg[g * 4 + 0] : 0.0f;
            const bool  has_hyst = track_ema && (gate_ema_cfg[g * 4 + 1] >= 0.5f);
            const float tau_on   = track_ema ? gate_ema_cfg[g * 4 + 2] : 0.0f;
            const float tau_off  = track_ema ? gate_ema_cfg[g * 4 + 3] : 0.0f;
            float ema_prev   = track_ema ? ema_hist[prev_idx * 2 + 0] : 0.0f;
            int   latch_prev = (track_ema && ema_hist[prev_idx * 2 + 1] >= 0.5f) ? 1 : 0;
            if (!std::isfinite(ema_prev) || ema_prev < 0.0f) ema_prev = 0.0f;
            if (ema_prev > 1.0f) ema_prev = 1.0f;

            bool loop_detected = false;
            for (int32_t j = 0; j < q_len; ++j) {
                const int32_t r = row0 + j;
                const int32_t flg = of[r];
                const int32_t ph = flg & 0xF;
                if (flg & 0x10) {
                    I_prev = 0.0f;
                    e_prev = 0.0f;
                    ema_prev = 0.0f;
                    latch_prev = 0;
                    cur_pos = 0;
                    if (track_loop) fp_len = 0;
                    loop_detected = false;
                }
                if (track_loop && j == 0 && ph == 4) {
                    fp_len = 0;
                    loop_detected = false;
                }
                const int32_t row_pos = is_prefill_chunk ? cur_pos : (cur_pos + j);
                if (is_prefill_chunk && ph >= 2 && ph <= 4) {
                    ++cur_pos;
                }
                if (track_loop && !is_prefill_chunk) {
                    const float fp = ((ph == 2 || ph == 3) && (int64_t)r < OPENCAST_MAX_ROW_FP)
                                         ? row_fp[r]
                                         : (-1.0e9f - (float)(fp_len & 1023) * 100.0f);
                    fp_ring[fp_len & (OPENCAST_LOOP_RING_LEN - 1)] = fp;
                    ++fp_len;
                    if ((ph == 2 || ph == 3) && !loop_detected && ocast_detect_fp_loop_host(fp_ring, fp_len)) {
                        loop_detected = true;
                    }
                }

                float* cell = rg + (int64_t)r * rgrow + g;
                const float raw_e_in = *cell;
                if (ph < 2 || ph > 4 || raw_e_in < 0.0f) {
                    *cell = 0.0f;
                    if (!is_prefill_chunk && j < (int32_t)pid_hist) {
                        true_hist[j * 2 + 0] = I_prev;
                        true_hist[j * 2 + 1] = e_prev;
                        if (track_ema) {
                            ema_hist[j * 2 + 0] = ema_prev;
                            ema_hist[j * 2 + 1] = (float)latch_prev;
                        }
                        if (split_true_pid) {
                            hist[j * 2 + 0] = 0.0f;
                            hist[j * 2 + 1] = 0.0f;
                        }
                    }
                    continue;
                }
                float e_t = gate_blocked ? 0.0f : raw_e_in;
                if (track_ema) {
                    const float ema_cur = (ema_a > 0.0f && ema_a < 1.0f)
                                              ? (ema_a * e_t + (1.0f - ema_a) * ema_prev)
                                              : e_t;
                    int latch_cur = 1;
                    if (has_hyst) {
                        latch_cur = latch_prev ? (ema_cur >= tau_off ? 1 : 0)
                                               : (ema_cur >= tau_on ? 1 : 0);
                    }
                    e_t        = (gate_blocked || !latch_cur) ? 0.0f : ema_cur;
                    ema_prev   = ema_cur;
                    latch_prev = latch_cur;
                    if (!is_prefill_chunk && j < (int32_t)pid_hist) {
                        ema_hist[j * 2 + 0] = ema_cur;
                        ema_hist[j * 2 + 1] = (float)latch_cur;
                    }
                }
                const float u_t = kp * e_t + ki * I_prev + kd * (e_t - e_prev);
                const float I_next = std::min(std::max(gamma * I_prev + e_t, 0.0f), i_max);
                const float ctx_sc = ocast_long_ctx_scale_host(row_pos) * ood_sc;
                const float alpha = gate_blocked
                                        ? 0.0f
                                        : (std::min(std::max(u_t, 0.0f), 1.0f) * gscale *
                                           (float)ocast_row_ans_scale(flg, ph) * ctx_sc);
                *cell = alpha;
                I_prev = I_next;
                e_prev = e_t;
                if (!is_prefill_chunk && j < (int32_t)pid_hist) {
                    true_hist[j * 2 + 0] = I_next;
                    true_hist[j * 2 + 1] = e_t;
                    if (loop_detected && (ph == 2 || ph == 3)) {
                        hist[j * 2 + 0] = std::max(i_max, 2.5f);
                        hist[j * 2 + 1] = 2.5f;
                    } else if (split_true_pid) {
                        const int32_t t_think = track_loop ? fp_len : (row_pos + 1);
                        const bool unstarve_hard = (valid_pslot && unst_thresh > 0.0f && slot_diff &&
                                                    slot_diff[slot] >= unst_thresh);
                        float I_out = I_next, e_out = e_t;
                        ocast_map_route_think_exit_pid_host(
                            ph, t_think, u_t, I_next, e_t, kp, ki, slot_rt,
                            bi->d_route_te_cfg, bi->base_te_min, bi->base_te_max,
                            bi->base_te_ramp, bi->base_te_thresh, bi->base_te_full,
                            force_close, unstarve_hard, &I_out, &e_out);
                        hist[j * 2 + 0] = I_out;
                        hist[j * 2 + 1] = e_out;
                    } else if (force_close && g == loop_g && (ph == 2 || ph == 3)) {
                        const int32_t t_think = track_loop ? fp_len : (row_pos + 1);
                        const int32_t bmin = bi ? bi->base_te_min : 256;
                        if (t_think >= bmin) {
                            hist[j * 2 + 0] = std::max(i_max, 2.5f);
                            hist[j * 2 + 1] = 2.5f;
                        } else {
                            hist[j * 2 + 0] = I_next;
                            hist[j * 2 + 1] = e_t;
                        }
                    } else {
                        hist[j * 2 + 0] = I_next;
                        hist[j * 2 + 1] = e_t;
                    }
                }
            }
            if (is_primary) {
                if (is_prefill_chunk) {
                    defer_prefill_pos = true;
                    deferred_end_pos  = cur_pos;
                } else {
                    slot_pos[slot]      = cur_pos;
                    slot_proposed[slot] = q_len;
                }
            }
            if (track_loop) {
                if (is_prefill_chunk) {
                    slot_fp_len[slot]      = 0;
                    slot_fp_proposed[slot] = 0;
                } else {
                    if (fp_len > (1 << 29)) {
                        fp_len = 2 * OPENCAST_LOOP_RING_LEN + (fp_len & (OPENCAST_LOOP_RING_LEN - 1));
                    }
                    slot_fp_len[slot]      = fp_len;
                    slot_fp_proposed[slot] = q_len;
                }
            }
            if (is_prefill_chunk) {
                true_hist[0] = I_prev;
                true_hist[1] = e_prev;
                if (track_ema) {
                    ema_hist[0] = ema_prev;
                    ema_hist[1] = (float)latch_prev;
                }
                if (split_true_pid) {
                    hist[0] = 0.0f;
                    hist[1] = 0.0f;
                }
            }
        }
        if (defer_prefill_pos) {
            slot_pos[slot]      = deferred_end_pos;
            slot_proposed[slot] = 0;
        }
    }
    return RAD_OK;
}

extern "C" int ocast_hc_token_gate_add_host(const RadArgs* a, RadStream) {
    if (!have_t(a, 3)) return RAD_E_INVAL;
    const RadTensor* h           = &a->t[0];
    const RadTensor* tv          = &a->t[1];
    const RadTensor* row_gates   = &a->t[2];
    const RadTensor* gsteer      = opt_t(a, 3);
    const RadTensor* gate_rho_t  = opt_t(a, 4);
    const RadTensor* gate_ss_t   = opt_t(a, 5);
    if ((h->dtype != RAD_BF16 && h->dtype != RAD_F32 && h->dtype != RAD_F16) ||
        tv->dtype != RAD_F32 || row_gates->dtype != RAD_F32)
        return RAD_E_DTYPE;
    if (gsteer && gsteer->dtype != RAD_F32) return RAD_E_DTYPE;
    if ((gate_rho_t && gate_rho_t->dtype != RAD_F32) || (gate_ss_t && gate_ss_t->dtype != RAD_F32))
        return RAD_E_DTYPE;

    const auto* bi = static_cast<const ocast::BoundOpInstance*>(a->instance);
    const int64_t n         = p_int(a, "n", 0);
    const int64_t hc        = p_int(a, "hc", 1);
    const int64_t n_gates   = p_int(a, "n_gates", 0);
    const int64_t gate_mask = p_int(a, "gate_mask", -1);
    double        tscale    = p_f64(a, "scale", 1.0);
    if (bi) tscale *= (double)bi->alpha_scale;
    if (n <= 0 || hc < 1 || n_gates < 1 || n_gates > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES)
        return RAD_E_INVAL;

    int64_t hn = 0, tv_req = 0, rg_req = 0, gr_req = 0;
    if (!mul_i64_ok(hc, n, &hn) ||
        !mul_i64_ok(n_gates, hn, &tv_req) ||
        !mul_i64_ok(n_gates, hc, &gr_req))
        return RAD_E_SHAPE;
    const int64_t rows  = rows_of(h, hn);
    const int64_t hrow  = row_pitch(h, hn);
    const int64_t rgrow = row_pitch(row_gates, n_gates);
    if (rows <= 0 || !mul_i64_ok(rows, n_gates, &rg_req)) return RAD_E_SHAPE;
    if (rad_tensor_numel(tv) < tv_req || rad_tensor_numel(row_gates) < rg_req)
        return RAD_E_STRIDE;
    if (gate_rho_t && t_numel(gate_rho_t) < gr_req) return RAD_E_SHAPE;
    if (gate_ss_t && t_numel(gate_ss_t) < gr_req) return RAD_E_SHAPE;
    if (gsteer && t_numel(gsteer) < n_gates * 4) return RAD_E_SHAPE;

    const auto* lv = resolve_host_tgate_layer_view(bi, a, tv->data);
    const bool lv_has_tg = (lv && lv->d_tv != nullptr);
    const bool bi_has_tg = (bi && bi->d_tv != nullptr);
    if (bi && (lv_has_tg || bi_has_tg || bi->d_gate_rho || bi->d_gate_sscale || bi->d_gate_inhibit)) {
        if (bi->d_gate_inhibit && bi->n_gates > 0 && n_gates != (int64_t)bi->n_gates)
            return RAD_E_SHAPE;
        if (bi->n_gates > 0 && n_gates > (int64_t)bi->n_gates)
            return RAD_E_SHAPE;
    }
    const float* tvp  = lv_has_tg ? lv->d_tv     : (bi_has_tg ? bi->d_tv     : static_cast<const float*>(tv->data));
    const float* tv2p = lv_has_tg ? lv->d_tv2    : (bi_has_tg ? bi->d_tv2    : nullptr);
    const float* rg   = static_cast<const float*>(row_gates->data);
    const float* gs   = lv_has_tg ? lv->d_gsteer : (bi_has_tg ? bi->d_gsteer : (gsteer ? static_cast<const float*>(gsteer->data) : nullptr));
    const float* grho = (bi && bi->d_gate_rho) ? bi->d_gate_rho : (gate_rho_t ? static_cast<const float*>(gate_rho_t->data) : nullptr);
    const float* gss  = (bi && bi->d_gate_sscale) ? bi->d_gate_sscale : (gate_ss_t ? static_cast<const float*>(gate_ss_t->data) : nullptr);
    const float* ginh = bi ? bi->d_gate_inhibit : nullptr;
    std::vector<double> hv((size_t)n);
    for (int64_t r = 0; r < rows; ++r) {
        const float* rgr = rg + r * rgrow;
        for (int64_t g = 0; g < n_gates; ++g) {
            if (gate_mask >= 0 && ((gate_mask & (1ll << g)) == 0)) continue;
            if (gs && gs[g * 4 + 0] == 0.0f) continue;
            double inh = 1.0;
            if (ginh) {
                for (int64_t src = 0; src < n_gates; ++src) {
                    if (src == g) continue;
                    const double w = (double)ginh[src * n_gates + g];
                    if (w > 0.0) {
                        const double r_src = std::max(0.0, (double)rgr[src]);
                        inh *= std::max(0.0, 1.0 - std::min(1.0, w * r_src));
                    }
                }
            }
            const double eff = (double)rgr[g] * inh * tscale;
            if (!std::isfinite(eff) || std::fabs(eff) <= 1e-7) continue;
            const int gmode      = gs ? (int)gs[g * 4 + 1] : 0;
            const double gtarget = gs ? (double)gs[g * 4 + 2] : 0.0;
            const int is_cos     = gs ? (int)gs[g * 4 + 3] : 0;
            for (int64_t s = 0; s < hc; ++s) {
                const float* vg = tvp + g * hn + s * n;
                for (int64_t i = 0; i < n; ++i) hv[(size_t)i] = (double)ld_act(h, r * hrow + s * n + i);
                bool modified = false;
                const double rho_s = grho ? (double)grho[g * hc + s] : 1.0;
                const double ss_s  = gss  ? (double)gss [g * hc + s] : 1.0;
                if (gmode == 5) {
                    const float* u_ptrs[2] = { vg, tv2p ? (tv2p + g * hn + s * n) : nullptr };
                    const int64_t r_cnt = (u_ptrs[1] != nullptr) ? 2 : 1;
                    steer_subspace_f64(hv.data(), n, u_ptrs, r_cnt, eff, gtarget, is_cos,
                                       &modified, rho_s, ss_s);
                } else {
                    steer_stream_f64(hv.data(), vg, n, eff, gmode, gtarget, is_cos, &modified,
                                     rho_s, ss_s);
                }
                if (modified) {
                    for (int64_t i = 0; i < n; ++i) st_act(h, r * hrow + s * n + i, (float)hv[(size_t)i]);
                }
            }
        }
    }
    return RAD_OK;
}

extern "C" int ocast_hc_cast_tgate_add_host(const RadArgs* a, RadStream) {
    if (!have_t(a, 7)) return RAD_E_INVAL;
    const RadTensor* h          = &a->t[0];
    const RadTensor* v          = &a->t[1];
    const RadTensor* on         = &a->t[2];
    const RadTensor* seq_route  = &a->t[3];
    const RadTensor* rmap       = &a->t[4];
    const RadTensor* tv         = &a->t[5];
    const RadTensor* row_gates  = &a->t[6];
    const RadTensor* ecfg_t     = opt_t(a, 7);
    const RadTensor* gsteer_t   = opt_t(a, 8);
    const RadTensor* lr_u_t     = opt_t(a, 9);
    const RadTensor* lr_v_t     = opt_t(a, 10);
    const RadTensor* lr_b_t     = opt_t(a, 11);
    const RadTensor* exp_rho_t  = opt_t(a, 12);
    const RadTensor* exp_ss_t   = opt_t(a, 13);
    const RadTensor* gate_rho_t = opt_t(a, 14);
    const RadTensor* gate_ss_t  = opt_t(a, 15);
    if (!supported_act_dt(h->dtype) || v->dtype != RAD_F32 ||
        on->dtype != RAD_I32 || seq_route->dtype != RAD_I32 || rmap->dtype != RAD_I32 ||
        tv->dtype != RAD_F32 || row_gates->dtype != RAD_F32)
        return RAD_E_INVAL;
    if ((ecfg_t && ecfg_t->dtype != RAD_F32) ||
        (gsteer_t && gsteer_t->dtype != RAD_F32) ||
        (lr_u_t && lr_u_t->dtype != RAD_F32) ||
        (lr_v_t && lr_v_t->dtype != RAD_F32) ||
        (lr_b_t && lr_b_t->dtype != RAD_F32) ||
        (exp_rho_t && exp_rho_t->dtype != RAD_F32) ||
        (exp_ss_t && exp_ss_t->dtype != RAD_F32) ||
        (gate_rho_t && gate_rho_t->dtype != RAD_F32) ||
        (gate_ss_t && gate_ss_t->dtype != RAD_F32))
        return RAD_E_DTYPE;

    const auto* bi = static_cast<const ocast::BoundOpInstance*>(a->instance);
    const int     phase_allow = ocast_phase_allow_mask(bi);

    const int64_t n         = p_int(a, "n", 0);
    const int64_t hc        = p_int(a, "hc", 0);
    const int64_t n_routes  = p_int(a, "n_routes", 0);
    const int64_t n_experts = p_int(a, "n_experts", 0);
    const int64_t max_slots = p_int(a, "max_slots", 0);
    const int64_t n_gates   = p_int(a, "n_gates", 0);
    const auto* lv = resolve_host_cast_layer_view(bi, a, v->data, rmap->data);
    const bool lv_has_cast = (lv && lv->d_v != nullptr);
    const bool bi_has_cast = (bi && bi->d_v != nullptr);
    const bool lv_has_tg   = (lv && lv->d_tv != nullptr);
    const bool bi_has_tg   = (bi && bi->d_tv != nullptr);
    const int64_t lr_rank  = (lv_has_cast || bi_has_cast) ? (int64_t)bi->lr_rank : p_int(a, "lr_rank", 0);
    double        sc        = p_f64(a, "scale", 1.0);
    if (bi) sc *= (double)bi->alpha_scale;
    double        tsc       = p_f64(a, "tscale", 1.0);
    if (bi) tsc *= (double)bi->alpha_scale;
    const int32_t gate_mask = (int32_t)p_int(a, "gate_mask", -1);
    if (n <= 0 || hc < 1 || n_routes < 1 || n_routes > 16 ||
        n_experts < 1 || n_experts > 16 || max_slots < 1 ||
        n_gates < 1 || n_gates > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES ||
        lr_rank < 0 || lr_rank > kMaxLowRank)
        return RAD_E_SHAPE;
    if (bi && (lv_has_cast || bi_has_cast || bi->d_exp_rho || bi->d_exp_sscale || bi->d_exp_guard_mask)) {
        if (bi->n_experts > 0 && n_experts > (int64_t)bi->n_experts) return RAD_E_SHAPE;
        if (bi->n_routes > 0 && n_routes > (int64_t)bi->n_routes) return RAD_E_SHAPE;
    }
    if (bi && (lv_has_tg || bi_has_tg || bi->d_gate_rho || bi->d_gate_sscale || bi->d_gate_inhibit)) {
        if (bi->d_gate_inhibit && bi->n_gates > 0 && n_gates != (int64_t)bi->n_gates)
            return RAD_E_SHAPE;
        if (bi->n_gates > 0 && n_gates > (int64_t)bi->n_gates)
            return RAD_E_SHAPE;
    }

    int64_t hn = 0, v_req = 0, tv_req = 0, rg_req = 0, er_req = 0, gr_req = 0;
    if (!mul_i64_ok(hc, n, &hn) ||
        !mul_i64_ok(n_experts, hn, &v_req) ||
        !mul_i64_ok(n_gates, hn, &tv_req) ||
        !mul_i64_ok(n_experts, hc, &er_req) ||
        !mul_i64_ok(n_gates, hc, &gr_req))
        return RAD_E_SHAPE;
    const int64_t rows  = rows_of(h, hn);
    const int64_t hrow  = row_pitch(h, hn);
    const int64_t rgrow = row_pitch(row_gates, n_gates);
    if (rows <= 0 || !mul_i64_ok(rows, n_gates, &rg_req) ||
        t_numel(v) < v_req || t_numel(on) < rows ||
        t_numel(seq_route) < max_slots || t_numel(rmap) < n_routes * 3 ||
        t_numel(tv) < tv_req || t_numel(row_gates) < rg_req)
        return RAD_E_SHAPE;
    if (ecfg_t && t_numel(ecfg_t) < n_experts * 4) return RAD_E_SHAPE;
    if (gsteer_t && t_numel(gsteer_t) < n_gates * 4) return RAD_E_SHAPE;
    if (exp_rho_t && t_numel(exp_rho_t) < er_req) return RAD_E_SHAPE;
    if (exp_ss_t && t_numel(exp_ss_t) < er_req) return RAD_E_SHAPE;
    if (gate_rho_t && t_numel(gate_rho_t) < gr_req) return RAD_E_SHAPE;
    if (gate_ss_t && t_numel(gate_ss_t) < gr_req) return RAD_E_SHAPE;
    if (lr_rank > 0 && (lr_u_t || lr_v_t || lr_b_t)) {
        int64_t lrb = 0, lruv = 0;
        if (!mul_i64_ok(n_experts, hc, &lrb) ||
            !mul_i64_ok(lrb, lr_rank, &lrb) ||
            !mul_i64_ok(lrb, n, &lruv))
            return RAD_E_SHAPE;
        if (lr_u_t && t_numel(lr_u_t) < lruv) return RAD_E_SHAPE;
        if (lr_v_t && t_numel(lr_v_t) < lruv) return RAD_E_SHAPE;
        if (lr_b_t && t_numel(lr_b_t) < lrb)  return RAD_E_SHAPE;
    }

    const float*   vt   = lv_has_cast ? lv->d_v      : (bi_has_cast ? bi->d_v      : static_cast<const float*>(v->data));
    const int32_t* of   = static_cast<const int32_t*>(on->data);
    const int32_t* sr   = static_cast<const int32_t*>(seq_route->data);
    const int32_t* rm   = static_cast<const int32_t*>(rmap->data);
    const float*   tvt  = lv_has_tg   ? lv->d_tv     : (bi_has_tg   ? bi->d_tv     : static_cast<const float*>(tv->data));
    const float*   tv2t = lv_has_tg   ? lv->d_tv2    : (bi_has_tg   ? bi->d_tv2    : nullptr);
    const float*   rg   = static_cast<const float*>(row_gates->data);
    const float*   ec   = lv_has_cast ? lv->d_ecfg   : (bi_has_cast ? bi->d_ecfg   : (ecfg_t ? static_cast<const float*>(ecfg_t->data) : nullptr));
    const float*   gs   = lv_has_tg   ? lv->d_gsteer : (bi_has_tg   ? bi->d_gsteer : (gsteer_t ? static_cast<const float*>(gsteer_t->data) : nullptr));
    const float*   lru  = lv_has_cast ? lv->d_lr_u   : (bi_has_cast ? bi->d_lr_u   : (lr_u_t ? static_cast<const float*>(lr_u_t->data) : nullptr));
    const float*   lrv  = lv_has_cast ? lv->d_lr_v   : (bi_has_cast ? bi->d_lr_v   : (lr_v_t ? static_cast<const float*>(lr_v_t->data) : nullptr));
    const float*   lrb  = lv_has_cast ? lv->d_lr_b   : (bi_has_cast ? bi->d_lr_b   : (lr_b_t ? static_cast<const float*>(lr_b_t->data) : nullptr));
    const float*   erho = lv_has_cast ? lv->d_exp_rho : ((bi && bi->d_exp_rho) ? bi->d_exp_rho : (exp_rho_t ? static_cast<const float*>(exp_rho_t->data) : nullptr));
    const float*   ess  = lv_has_cast ? lv->d_exp_sscale : ((bi && bi->d_exp_sscale) ? bi->d_exp_sscale : (exp_ss_t ? static_cast<const float*>(exp_ss_t->data) : nullptr));
    const float*   grho = (bi && bi->d_gate_rho) ? bi->d_gate_rho : (gate_rho_t ? static_cast<const float*>(gate_rho_t->data) : nullptr);
    const float*   gss  = (bi && bi->d_gate_sscale) ? bi->d_gate_sscale : (gate_ss_t ? static_cast<const float*>(gate_ss_t->data) : nullptr);
    const int32_t* slot_pos      = (bi && bi->d_slot_pos) ? bi->d_slot_pos : g_host_state.slot_pos.data();
    const float*   slot_ood_sc   = (bi && bi->d_slot_ood_scale) ? bi->d_slot_ood_scale : g_host_state.slot_ood_scale.data();
    const int32_t* slot_skip_ans = (bi && bi->d_slot_skip_answer) ? bi->d_slot_skip_answer : g_host_state.slot_skip_answer.data();
    const int32_t* slot_th_rt    = (bi && bi->d_slot_think_route) ? bi->d_slot_think_route : g_host_state.slot_think_route.data();
    const bool     use_think_rt  = (bi && bi->has_think_router != 0);
    const uint32_t* slot_cond    = (bi && bi->d_slot_cond_latch) ? bi->d_slot_cond_latch : g_host_state.slot_cond_latch.data();
    const uint32_t* slot_gf      = (bi && bi->d_slot_guard_flags) ? bi->d_slot_guard_flags : g_host_state.slot_guard_flags.data();
    const uint32_t* exp_gmask    = bi ? bi->d_exp_guard_mask : nullptr;
    const float*    ginh         = bi ? bi->d_gate_inhibit : nullptr;
    const uint32_t  cprobe_mask  = bi ? bi->cond_probe_mask : 0u;
    const bool      req_cond_exp = (bi && bi->require_cond_experts != 0 && cprobe_mask != 0u);
    const int       cmode_and    = bi ? bi->cond_mode_and : 0;
    const int32_t*  slot_br2     = (bi && bi->d_slot_blend_route2) ? bi->d_slot_blend_route2 : g_host_state.slot_blend_route2.data();
    const float*    slot_bw2     = (bi && bi->d_slot_blend_w2)     ? bi->d_slot_blend_w2     : g_host_state.slot_blend_w2.data();
    const float*    slot_diff    = (bi && bi->d_slot_difficulty)   ? bi->d_slot_difficulty   : g_host_state.slot_difficulty.data();
    const float     unst_thresh  = bi ? bi->mlp_unstarve_thresh : 0.0f;

    std::vector<double> hv((size_t)n);
    auto apply_host_tgate_expert_stream = [&](int32_t exp_id, int64_t s, double eff_sc, bool apply_rho, bool* mod) {
        const int    emode   = ec ? (int)ec[exp_id * 4 + 0] : 0;
        const double etarget = ec ? (double)ec[exp_id * 4 + 1] : 0.0;
        const int    eis_cos = ec ? (int)ec[exp_id * 4 + 2] : 0;
        const double rho_s   = (apply_rho && erho) ? (double)erho[(int64_t)exp_id * hc + s] : 1.0;
        const double ss_s    = ess ? (double)ess[(int64_t)exp_id * hc + s] : 1.0;
        if (emode == 4) {
            if (lru && lrv && lrb && lr_rank > 0) {
                const int64_t base_r = ((int64_t)exp_id * hc + s) * lr_rank;
                steer_lowrank_f64(hv.data(), n, lru + base_r * n, lrv + base_r * n,
                                  lrb + base_r, lr_rank, etarget * eff_sc, mod, rho_s, ss_s);
            }
        } else if (emode == 5) {
            const float* u_ptrs[kMaxLowRank];
            int64_t r_cnt = 0;
            if (lru && lr_rank > 0) {
                const int64_t base_r = ((int64_t)exp_id * hc + s) * lr_rank;
                r_cnt = lr_rank;
                for (int64_t k = 0; k < r_cnt; ++k) u_ptrs[k] = lru + (base_r + k) * n;
            } else {
                u_ptrs[0] = vt + ((int64_t)exp_id * hc + s) * n;
                r_cnt = 1;
            }
            steer_subspace_f64(hv.data(), n, u_ptrs, r_cnt, eff_sc, etarget, eis_cos, mod, rho_s, ss_s);
        } else {
            const float* vs = vt + ((int64_t)exp_id * hc + s) * n;
            steer_stream_f64(hv.data(), vs, n, eff_sc, emode, etarget, eis_cos, mod, rho_s, ss_s);
        }
    };

    for (int64_t r = 0; r < rows; ++r) {
        int32_t expert  = -1;
        int32_t expert2 = -1;
        double  w1 = 1.0, w2 = 0.0;
        double  sc_eff = sc;
        if (sc != 0.0 && phase_allow != 0) {
            const int32_t flag = of[r];
            const int64_t phase = flag & 0xF;
            const int64_t slot = (flag >> 8) & 0xFFF;
            const bool skip_row_ans = (phase == 4 && slot_skip_ans &&
                                       slot >= 0 && slot < OPENCAST_MAX_PLUGIN_SLOTS &&
                                       slot_skip_ans[slot] != 0);
            const bool cond_ok = (!req_cond_exp || slot < 0 || slot >= OPENCAST_MAX_PLUGIN_SLOTS ||
                                  ocast_cond_latch_ok_host(slot_cond ? slot_cond[slot] : 0u,
                                                           cprobe_mask, cmode_and));
            if (!skip_row_ans && cond_ok && phase >= 2 && phase <= 4 &&
                ((phase_allow >> (phase - 2)) & 1) != 0 &&
                slot >= 0 && slot < max_slots) {
                const int32_t route = ((phase == 2 || phase == 3) && use_think_rt &&
                                       slot < OPENCAST_MAX_PLUGIN_SLOTS && slot_th_rt)
                                          ? slot_th_rt[slot]
                                          : sr[slot];
                if (route >= 0 && route < n_routes) {
                    const int32_t cand = rm[route * 3 + (phase - 2)];
                    const bool skip_ao = ((phase == 2 || phase == 3) && cand == 0 && rm[route * 3 + 2] != 0 &&
                                          unst_thresh > 0.0f && slot < OPENCAST_MAX_PLUGIN_SLOTS && slot_diff &&
                                          slot_diff[slot] >= unst_thresh);
                    const bool exp_guarded = (cand >= 0 && cand < n_experts && exp_gmask && slot_gf &&
                                              slot < OPENCAST_MAX_PLUGIN_SLOTS &&
                                              (exp_gmask[cand] & slot_gf[slot]) != 0u);
                    if (!skip_ao && !exp_guarded && cand >= 0 && cand < n_experts && (!ec || ec[cand * 4 + 3] != 0.0f)) {
                        expert = cand;
                        sc_eff = sc * ocast_row_ans_scale(flag, phase) *
                                 ocast_slot_ctx_ood_scale_host(slot, slot_pos, slot_ood_sc);
                        if (phase == 4 && slot < OPENCAST_MAX_PLUGIN_SLOTS && slot_br2 && slot_bw2) {
                            const int32_t r2 = slot_br2[slot];
                            const float   bw = slot_bw2[slot];
                            if (r2 >= 0 && r2 < n_routes && r2 != route && bw > 1e-4f && bw < 1.0f) {
                                const int32_t c2 = rm[r2 * 3 + 2];
                                const bool g2 = (c2 >= 0 && c2 < n_experts && exp_gmask && slot_gf &&
                                                 (exp_gmask[c2] & slot_gf[slot]) != 0u);
                                if (!g2 && c2 >= 0 && c2 < n_experts && c2 != expert && (!ec || ec[c2 * 4 + 3] != 0.0f)) {
                                    expert2 = c2;
                                    w2      = (double)bw;
                                    w1      = 1.0 - w2;
                                }
                            }
                        }
                    }
                }
            }
        }
        float alpha[RAD_CONTROL_VECTOR_MAX_TOKEN_GATES];
        bool any_tg = false;
        if (tsc != 0.0) {
            const float* rgr = rg + r * rgrow;
            for (int64_t g = 0; g < n_gates; ++g) {
                const bool active = (((gate_mask >> g) & 1) != 0) && (!gs || gs[g * 4 + 0] != 0.0f);
                float ag = active ? rgr[g] : 0.0f;
                if (ag != 0.0f && ginh) {
                    float inh = 1.0f;
                    for (int64_t src = 0; src < n_gates; ++src) {
                        if (src == g) continue;
                        const float w = ginh[src * n_gates + g];
                        if (w > 0.0f) {
                            const float r_src = std::max(0.0f, rgr[src]);
                            inh *= std::max(0.0f, 1.0f - std::min(1.0f, w * r_src));
                        }
                    }
                    ag *= inh;
                }
                alpha[g] = ag;
                if (ag != 0.0f) any_tg = true;
            }
        }
        if (expert < 0 && !any_tg) continue;
        const int64_t hb = r * hrow;
        for (int64_t s = 0; s < hc; ++s) {
            for (int64_t i = 0; i < n; ++i) hv[(size_t)i] = (double)ld_act(h, hb + s * n + i);
            bool modified = false;
            if (expert >= 0) {
                apply_host_tgate_expert_stream(expert, s, sc_eff * w1, true, &modified);
                if (expert2 >= 0) {
                    apply_host_tgate_expert_stream(expert2, s, sc_eff * w2, false, &modified);
                }
            }
            if (any_tg) {
                for (int64_t g = 0; g < n_gates; ++g) {
                    if (alpha[g] == 0.0f) continue;
                    const int    mode   = gs ? (int)gs[g * 4 + 1] : 0;
                    const double target = gs ? (double)gs[g * 4 + 2] : 0.0;
                    const int    is_cos = gs ? (int)gs[g * 4 + 3] : 0;
                    const float* vg     = tvt + (g * hc + s) * n;
                    const double rho_s  = grho ? (double)grho[g * hc + s] : 1.0;
                    const double ss_s   = gss  ? (double)gss [g * hc + s] : 1.0;
                    if (mode == 5) {
                        const float* u_ptrs[2] = { vg, tv2t ? (tv2t + (g * hc + s) * n) : nullptr };
                        const int64_t r_cnt = (u_ptrs[1] != nullptr) ? 2 : 1;
                        steer_subspace_f64(hv.data(), n, u_ptrs, r_cnt, tsc * (double)alpha[g],
                                           target, is_cos, &modified, rho_s, ss_s);
                    } else {
                        steer_stream_f64(hv.data(), vg, n, tsc * (double)alpha[g],
                                         mode, target, is_cos, &modified, rho_s, ss_s);
                    }
                }
            }
            if (modified) {
                for (int64_t i = 0; i < n; ++i) st_act(h, hb + s * n + i, (float)hv[(size_t)i]);
            }
        }
    }
    return RAD_OK;
}

extern "C" int ocast_think_exit_bias_host(float* logits, int64_t width,
                                          const int32_t* rows, const int32_t* cols,
                                          const float* boosts, int32_t count,
                                          RadStream) {
    if (count <= 0) return RAD_OK;
    if (!logits || width <= 0 || !rows || !cols || !boosts) return RAD_E_INVAL;
    for (int32_t i = 0; i < count; ++i) {
        const int32_t r = rows[i];
        const int32_t c = cols[i];
        const float   b = boosts[i];
        if (r < 0 || c < 0 || (int64_t)c >= width || !std::isfinite(b) || b == 0.0f) continue;
        const int64_t idx = (int64_t)r * width + (int64_t)c;
        if (std::isfinite(logits[idx])) logits[idx] += b;
    }
    return RAD_OK;
}

/* ================================================================ Aliases & direct helpers */

extern "C" int ocast_host_hc_cast_route(const RadArgs* a, RadStream s) {
    return ocast_hc_cast_route_host(a, s);
}
extern "C" int ocast_host_hc_cast_add(const RadArgs* a, RadStream s) {
    return ocast_hc_cast_add_host(a, s);
}
extern "C" int ocast_host_hc_token_gate_eval(const RadArgs* a, RadStream s) {
    return ocast_hc_token_gate_eval_host(a, s);
}
extern "C" int ocast_host_hc_token_gate_pid(const RadArgs* a, RadStream s) {
    return ocast_hc_token_gate_pid_host(a, s);
}
extern "C" int ocast_host_hc_cast_tgate_add(const RadArgs* a, RadStream s) {
    return ocast_hc_cast_tgate_add_host(a, s);
}
extern "C" void ocast_host_reset_plugin_state(void) {
    g_host_state.reset();
    ocast::reset_route_telemetry(ocast::active_route_telemetry());
}
extern "C" int ocast_host_think_exit_bias(float* logits, int64_t width,
                                          const int32_t* rows, const int32_t* cols,
                                          const float* boosts, int32_t count) {
    return ocast_think_exit_bias_host(logits, width, rows, cols, boosts, count, nullptr);
}

extern "C" int ocast_host_lowrank_steer_v2_f32(float* h, const float* lr_u, const float* lr_v,
                                               const float* lr_b, const float* rho_per_stream,
                                               const float* stream_scale, int64_t n, int64_t hc,
                                               int64_t lr_rank, float alpha_eff) {
    if (!h || !lr_u || !lr_v || !lr_b || n <= 0 || hc < 1 ||
        lr_rank < 1 || lr_rank > kMaxLowRank)
        return RAD_E_INVAL;
    std::vector<double> hv((size_t)n);
    for (int64_t s = 0; s < hc; ++s) {
        const double rho_s = rho_per_stream ? (double)rho_per_stream[s] : 1.0;
        const double ss_s  = stream_scale   ? (double)stream_scale[s]   : 1.0;
        if (ss_s == 0.0 && rho_s == 1.0) continue;
        for (int64_t i = 0; i < n; ++i) hv[(size_t)i] = (double)h[s * n + i];
        bool modified = false;
        const int64_t base_r = s * lr_rank;
        steer_lowrank_f64(hv.data(), n, lr_u + base_r * n, lr_v + base_r * n,
                          lr_b + base_r, lr_rank, (double)alpha_eff, &modified, rho_s, ss_s);
        if (modified) {
            for (int64_t i = 0; i < n; ++i) h[s * n + i] = (float)hv[(size_t)i];
        }
    }
    return RAD_OK;
}

extern "C" int ocast_host_lowrank_steer_f32(float* h, const float* lr_u, const float* lr_v,
                                            const float* lr_b, int64_t n, int64_t hc,
                                            int64_t lr_rank, float alpha_eff) {
    return ocast_host_lowrank_steer_v2_f32(h, lr_u, lr_v, lr_b, nullptr, nullptr, n, hc, lr_rank, alpha_eff);
}

extern "C" int ocast_host_mp_tgate_eval_f32(const float* h, const float* mu, const float* c_mp,
                                            int64_t n, int64_t hc, int64_t k_protos,
                                            int stream_mean_cos, float* out_score) {
    if (!h || !mu || !c_mp || !out_score || n <= 0 || hc < 1 ||
        k_protos < 1 || k_protos > kMaxProtos)
        return RAD_E_INVAL;
    const int64_t hn = hc * n;
    if (stream_mean_cos != 0 || k_protos > 1) {
        double best_score = -1e30;
        bool any_proto = false;
        for (int64_t kp = 0; kp < k_protos; ++kp) {
            const float* ck = c_mp + kp * hn;
            double sum_cos = 0.0;
            int n_valid = 0;
            for (int64_t s = 0; s < hc; ++s) {
                const float* hs  = h + s * n;
                const float* mus = mu + s * n;
                const float* cks = ck + s * n;
                double ss_h = 0.0, ss_c = 0.0, dot_hc = 0.0;
                for (int64_t j = 0; j < n; ++j) {
                    const double d  = (double)hs[j] - (double)mus[j];
                    const double cv = (double)cks[j];
                    ss_h   += d * d;
                    ss_c   += cv * cv;
                    dot_hc += d * cv;
                }
                if (std::isfinite(ss_h) && std::isfinite(ss_c) && std::isfinite(dot_hc) &&
                    ss_h > 1e-12 && ss_c > 1e-12) {
                    const double cs = std::max(-1.0, std::min(1.0,
                                               dot_hc / (std::sqrt(ss_h) * std::sqrt(ss_c))));
                    if (std::isfinite(cs)) {
                        sum_cos += cs;
                        ++n_valid;
                    }
                }
            }
            if (n_valid > 0) {
                const double cos_k = sum_cos / (double)n_valid;
                if (!any_proto || cos_k > best_score) {
                    best_score = cos_k;
                    any_proto = true;
                }
            }
        }
        *out_score = any_proto ? (float)best_score : 0.0f;
    } else {
        double ss = 0.0, dot = 0.0;
        for (int64_t j = 0; j < hn; ++j) {
            const double d = (double)h[j] - (double)mu[j];
            ss  += d * d;
            dot += d * (double)c_mp[j];
        }
        *out_score = (float)(dot / std::sqrt(ss + 1e-12));
    }
    return RAD_OK;
}

extern "C" int ocast_host_subspace_project_f32(float* h, const float* basis_u, int64_t n,
                                               int64_t hc, int64_t rank, float lambda,
                                               int norm_preserve, const float* rho_per_stream) {
    if (!h || !basis_u || n <= 0 || hc < 1 || rank < 1 || rank > kMaxLowRank)
        return RAD_E_INVAL;
    std::vector<double> hv((size_t)n);
    for (int64_t s = 0; s < hc; ++s) {
        const double rho_s = rho_per_stream ? (double)rho_per_stream[s] : 1.0;
        for (int64_t i = 0; i < n; ++i) hv[(size_t)i] = (double)h[s * n + i];
        const float* u_ptrs[kMaxLowRank];
        for (int64_t k = 0; k < rank; ++k) u_ptrs[k] = basis_u + (s * rank + k) * n;
        bool modified = false;
        steer_subspace_f64(hv.data(), n, u_ptrs, rank, (double)lambda, 1.0,
                           norm_preserve, &modified, rho_s, 1.0);
        if (modified) {
            for (int64_t i = 0; i < n; ++i) h[s * n + i] = (float)hv[(size_t)i];
        }
    }
    return RAD_OK;
}

#if !defined(OCAST_WITH_HIP) && !defined(OPENCAST_HAVE_HIP)
extern "C" __attribute__((visibility("default")))
int ocast_think_exit_bias(float* logits, int64_t width,
                          const int32_t* rows, const int32_t* cols,
                          const float* boosts, int32_t count,
                          RadStream stream) {
    return ocast_think_exit_bias_host(logits, width, rows, cols, boosts, count, stream);
}
#endif
