/* opencast_hip.hip -- Self-contained HIP CAST v4 kernels for RadianceOpenCast.
 *
 * Depends ONLY on <hip/hip_runtime.h> and Radiance public "rad_abi.h" (zero libr4d/ private
 * headers). Portable across Wave32 (gfx11/gfx12) and Wave64 (gfx9) via dynamic warpSize.
 */
#include "opencast_kernels.h"
#include "opencast_plugin.h"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {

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

static inline bool mask_i64_ok(int64_t m) {
    return m >= (int64_t)std::numeric_limits<int>::min() &&
           m <= (int64_t)std::numeric_limits<uint32_t>::max();
}

static constexpr int kThreads            = 256;
static constexpr int kMaxWaves           = 8;  /* 256 / 32 = 8 (or 4 on wave64) */
static constexpr int kCastLowRankMax     = 8;
static constexpr int kMaxProtos          = 8;
static constexpr int kThinkExitBiasChunk = 32;

/* ================================================================ Device helpers */

__device__ __forceinline__ float bf2f(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float ocast_wave_sum(float v) {
    for (int off = warpSize >> 1; off > 0; off >>= 1)
        v += __shfl_down(v, off, warpSize);
    return v;
}

/* WAR-race-free block reductions: read s_buf into registers and __syncthreads() before return. */
__device__ __forceinline__ float hc_red1(float v, float s_buf[kMaxWaves]) {
    const float w = ocast_wave_sum(v);
    const int n_waves = kThreads / warpSize;
    if ((threadIdx.x % warpSize) == 0) s_buf[threadIdx.x / warpSize] = w;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int k = 0; k < n_waves; ++k) tot += s_buf[k];
        s_buf[0] = tot;
    }
    __syncthreads();
    const float res = s_buf[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ void hc_red3(float v0, float v1, float v2, float s_buf[3][kMaxWaves],
                                        float* o0, float* o1, float* o2) {
    const float w0 = ocast_wave_sum(v0);
    const float w1 = ocast_wave_sum(v1);
    const float w2 = ocast_wave_sum(v2);
    const int n_waves = kThreads / warpSize;
    if ((threadIdx.x % warpSize) == 0) {
        const int wid = threadIdx.x / warpSize;
        s_buf[0][wid] = w0;
        s_buf[1][wid] = w1;
        s_buf[2][wid] = w2;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
        for (int k = 0; k < n_waves; ++k) {
            t0 += s_buf[0][k];
            t1 += s_buf[1][k];
            t2 += s_buf[2][k];
        }
        s_buf[0][0] = t0;
        s_buf[1][0] = t1;
        s_buf[2][0] = t2;
    }
    __syncthreads();
    const float r0 = s_buf[0][0];
    const float r1 = s_buf[1][0];
    const float r2 = s_buf[2][0];
    __syncthreads();
    *o0 = r0;
    *o1 = r1;
    *o2 = r2;
}

__device__ __forceinline__ double ocast_wave_sum_f64(double v) {
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(v));
        const uint32_t lo = __shfl_down(static_cast<uint32_t>(bits & 0xffffffffull), off, warpSize);
        const uint32_t hi = __shfl_down(static_cast<uint32_t>(bits >> 32), off, warpSize);
        const uint64_t other = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
        v += __longlong_as_double(static_cast<long long>(other));
    }
    return v;
}

__device__ __forceinline__ double hc_red1_f64(double v, double s_buf[kMaxWaves]) {
    const double w = ocast_wave_sum_f64(v);
    const int n_waves = kThreads / warpSize;
    if ((threadIdx.x % warpSize) == 0) s_buf[threadIdx.x / warpSize] = w;
    __syncthreads();
    if (threadIdx.x == 0) {
        double tot = 0.0;
        for (int k = 0; k < n_waves; ++k) tot += s_buf[k];
        s_buf[0] = tot;
    }
    __syncthreads();
    const double res = s_buf[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ void hc_red3_f64(double v0, double v1, double v2,
                                            double s_buf[3][kMaxWaves],
                                            double* o0, double* o1, double* o2) {
    const double w0 = ocast_wave_sum_f64(v0);
    const double w1 = ocast_wave_sum_f64(v1);
    const double w2 = ocast_wave_sum_f64(v2);
    const int n_waves = kThreads / warpSize;
    if ((threadIdx.x % warpSize) == 0) {
        const int wid = threadIdx.x / warpSize;
        s_buf[0][wid] = w0;
        s_buf[1][wid] = w1;
        s_buf[2][wid] = w2;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double t0 = 0.0, t1 = 0.0, t2 = 0.0;
        for (int k = 0; k < n_waves; ++k) {
            t0 += s_buf[0][k];
            t1 += s_buf[1][k];
            t2 += s_buf[2][k];
        }
        s_buf[0][0] = t0;
        s_buf[1][0] = t1;
        s_buf[2][0] = t2;
    }
    __syncthreads();
    const double r0 = s_buf[0][0];
    const double r1 = s_buf[1][0];
    const double r2 = s_buf[2][0];
    __syncthreads();
    *o0 = r0;
    *o1 = r1;
    *o2 = r2;
}

/* Compute FP64 orthogonal-residual geodesic coefficients (mode == 3) given
 * h_sq, v_sq, hv, and explicitly reduced perp_sq = ||h - (hv/v_sq)*v||^2.
 * Returns true if rotation should be written as:
 *   h'_i = a_v * d_i + a_p * (h_i - proj_scale * d_i)
 * with strictly orthogonal basis vectors (zero 1/sin(theta) cancellation). */
__device__ __forceinline__ bool hc_geodesic_ortho_step(
    double h_sq, double v_sq, double hv, double perp_sq,
    double target, int is_cos, double rho,
    double* out_av, double* out_ap) {
    if (!isfinite(h_sq) || !isfinite(v_sq) || !isfinite(hv) ||
        !isfinite(perp_sq) || !isfinite(target))
        return false;
    const double L_h = sqrt(h_sq);
    const double L_d = sqrt(v_sq);
    const double denom = L_h * L_d;
    if (!isfinite(L_h) || !isfinite(L_d) || !isfinite(denom) || denom <= 0.0) return false;
    const double c0 = fmin(1.0, fmax(-1.0, (hv / L_d) / L_h));
    const double c_raw = (is_cos != 0) ? target : (target / L_h);
    if (!isfinite(c0) || !isfinite(c_raw)) return false;
    const double c_star = fmin(1.0, fmax(-1.0, c_raw));
    if (c0 >= c_star) return false;

    const double alpha = (L_d < 1.0) ? L_d : 1.0;
    double c_new = c_star;
    double s_new = sqrt(fmax(0.0, (1.0 - c_star) * (1.0 + c_star)));
    if (alpha < 1.0) {
        const double th0 = acos(c0);
        const double th1 = acos(c_star);
        const double dth = alpha * (th0 - th1);
        if (dth <= 1e-12) return false;
        const double th = th0 - dth;
        c_new = cos(th);
        s_new = sin(th);
    }

    double a_v = 0.0, a_p = 0.0;
    if (perp_sq <= 1e-12 * h_sq) {
        if (c_new < 1.0 - 1e-6) return false;
        a_v = (rho * L_h) / L_d;
        a_p = 0.0;
    } else {
        const double perp_norm = sqrt(perp_sq);
        a_v = (rho * L_h * c_new) / L_d;
        a_p = (rho * L_h * s_new) / perp_norm;
    }
    if (!isfinite(a_v) || !isfinite(a_p)) return false;
    *out_av = a_v;
    *out_ap = a_p;
    return true;
}

__device__ __forceinline__ float ocast_row_ans_scale_dev(int32_t flag, int phase) {
    if (phase < 2) return 1.0f;
    const int q = (flag >> 21) & 0x3FF;
    return (q > 0) ? ((float)q * 0.001f) : 1.0f;
}

/* Smooth >64k long-context steering attenuation (1.0x up to 64k, linear fade to 0.25x at 192k). */
__host__ __device__ __forceinline__ float ocast_long_ctx_scale(int32_t pos) {
    if (pos <= 65536) return 1.0f;
    if (pos >= 196608) return 0.25f;
    return 1.0f - 0.75f * ((float)(pos - 65536) / 131072.0f);
}

/* Smooth OOD attenuation (1.0x up to ood_max_dist, linear fade to 0.25x at 1.40 * ood_max_dist). */
__host__ __device__ __forceinline__ float ocast_ood_gate_scale(float ood_dist, float ood_max_dist) {
    if (!isfinite(ood_dist) || !isfinite(ood_max_dist) || ood_max_dist <= 0.0f ||
        ood_dist <= ood_max_dist)
        return 1.0f;
    const float span = 0.40f * ood_max_dist;
    if (ood_dist >= ood_max_dist + span) return 0.25f;
    return 1.0f - 0.75f * ((ood_dist - ood_max_dist) / span);
}

__device__ __forceinline__ float ocast_slot_ctx_ood_scale(int slot,
                                                          const int32_t* slot_pos,
                                                          const float* slot_ood_scale) {
    if (slot < 0 || slot >= OPENCAST_MAX_PLUGIN_SLOTS) return 1.0f;
    const float lc = slot_pos ? ocast_long_ctx_scale(slot_pos[slot]) : 1.0f;
    const float os = (slot_ood_scale && isfinite(slot_ood_scale[slot]) && slot_ood_scale[slot] > 0.0f)
                         ? slot_ood_scale[slot]
                         : 1.0f;
    return lc * os;
}

__device__ __forceinline__ bool ocast_detect_fp_loop(const float* ring, int32_t fp_len) {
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
            const float tol = 6.0f + 0.015f * fabsf(a);
            if (!isfinite(a) || !isfinite(b) || fabsf(a - b) > tol) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

__device__ __forceinline__ bool ocast_cond_latch_ok_dev(uint32_t latched, uint32_t probe_mask,
                                                        int cond_mode_and) {
    if (probe_mask == 0u) return true;
    return (cond_mode_and != 0) ? ((latched & probe_mask) == probe_mask)
                                : ((latched & probe_mask) != 0u);
}

__device__ __forceinline__ void ocast_map_route_think_exit_pid(int32_t ph, int32_t t_think,
                                                               float u_true, float I_next_true,
                                                               float e_t, float kp, float ki,
                                                               int32_t route,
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
            const float p_fc = fminf(1.0f, fmaxf(0.0f, (float)(t_think - rt_min) / rden));
            if (p_fc > prog) prog = p_fc;
        }
        if (isfinite(u_true) && u_true >= rt_thresh) {
            triggered = true;
            const float denom = fmaxf(1e-5f, rt_full - rt_thresh);
            const float p_pid = fminf(1.0f, fmaxf(0.0f, (u_true - rt_thresh) / denom));
            if (p_pid > prog) prog = p_pid;
        }
        if (rt_max > 0 && t_think >= rt_max) {
            triggered = true;
            const float rden  = (float)(base_ramp > 1 ? base_ramp : 1);
            const float p_tok = fminf(1.0f, fmaxf(0.0f, (float)(t_think - rt_max) / rden));
            if (p_tok > prog) prog = p_tok;
        }
    }
    float u_want = 0.0f;
    if (triggered) {
        const float bspan = fmaxf(1e-4f, base_full - base_thresh);
        u_want = base_thresh + prog * bspan + (prog >= 1.0f ? 0.01f : 0.0f);
    } else {
        const float safe_cap = fmaxf(0.0f, base_thresh * 0.5f);
        u_want = isfinite(u_true) ? fminf(fmaxf(u_true, 0.0f), safe_cap) : 0.0f;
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

template <int kMaxReg>
__device__ __forceinline__ void hc_steer_reg(float hr[kMaxReg], int cnt,
                                             const float* __restrict__ vs, float scale,
                                             int mode, float target, int is_cos,
                                             float s_red[3][kMaxWaves],
                                             double s_red_f64[3][kMaxWaves], bool* modified,
                                             float rho = 1.0f, float stream_scale = 1.0f) {
    if (!isfinite(rho) || rho <= 0.0f) rho = 1.0f;
    if (!isfinite(stream_scale)) stream_scale = 1.0f;
    const float eff_scale = scale * stream_scale;
    if (!isfinite(eff_scale)) return;
    if (eff_scale == 0.0f) {
        if (fabsf(rho - 1.0f) > 1e-6f) {
            for (int k = 0; k < cnt; ++k) hr[k] *= rho;
            *modified = true;
        }
        return;
    }
    if (mode == 0) {
        if (fabsf(rho - 1.0f) > 1e-6f) {
            for (int k = 0; k < cnt; ++k) {
                const long i = (long)k * kThreads + threadIdx.x;
                hr[k] = (hr[k] + eff_scale * vs[i]) * rho;
            }
        } else {
            for (int k = 0; k < cnt; ++k) {
                const long i = (long)k * kThreads + threadIdx.x;
                hr[k] += eff_scale * vs[i];
            }
        }
        *modified = true;
        return;
    }
    if (mode == 3) {
        /* FP64 orthogonal-residual geodesic rotation (zero 1/sin(theta) cancellation). */
        const double d_eff = static_cast<double>(eff_scale);
        const double d_rho = static_cast<double>(rho);
        double ss_h = 0.0, ss_d = 0.0, dot_hd = 0.0;
        for (int k = 0; k < cnt; ++k) {
            const long i = (long)k * kThreads + threadIdx.x;
            const double hv = static_cast<double>(hr[k]);
            const double dv = d_eff * static_cast<double>(vs[i]);
            ss_h   += hv * hv;
            ss_d   += dv * dv;
            dot_hd += hv * dv;
        }
        double tot_h = 0.0, tot_d = 0.0, tot_dot = 0.0;
        hc_red3_f64(ss_h, ss_d, dot_hd, s_red_f64, &tot_h, &tot_d, &tot_dot);
        if (!isfinite(tot_h) || !isfinite(tot_d) || !isfinite(tot_dot) ||
            tot_h <= 1e-24 || tot_d <= 1e-24) {
            if (fabsf(rho - 1.0f) > 1e-6f) {
                for (int k = 0; k < cnt; ++k) hr[k] *= rho;
                *modified = true;
            }
            return;
        }
        const double proj_scale = tot_dot / tot_d;
        double l_psq = 0.0;
        for (int k = 0; k < cnt; ++k) {
            const long i = (long)k * kThreads + threadIdx.x;
            const double hv = static_cast<double>(hr[k]);
            const double dv = d_eff * static_cast<double>(vs[i]);
            const double pj = hv - proj_scale * dv;
            l_psq += pj * pj;
        }
        const double perp_sq = hc_red1_f64(l_psq, s_red_f64[0]);
        double a_v = 0.0, a_p = 0.0;
        if (!hc_geodesic_ortho_step(tot_h, tot_d, tot_dot, perp_sq,
                                    static_cast<double>(target), is_cos, d_rho, &a_v, &a_p)) {
            if (fabsf(rho - 1.0f) > 1e-6f) {
                for (int k = 0; k < cnt; ++k) hr[k] *= rho;
                *modified = true;
            }
            return;
        }
        for (int k = 0; k < cnt; ++k) {
            const long i = (long)k * kThreads + threadIdx.x;
            const double hv = static_cast<double>(hr[k]);
            const double dv = d_eff * static_cast<double>(vs[i]);
            const double pj = hv - proj_scale * dv;
            hr[k] = static_cast<float>(a_v * dv + a_p * pj);
        }
        *modified = true;
        return;
    }
    float dr[kMaxReg];
    float ss_h = 0.0f, ss_d = 0.0f, dot_hd = 0.0f;
    for (int k = 0; k < cnt; ++k) {
        const long i = (long)k * kThreads + threadIdx.x;
        const float hv = hr[k];
        const float dv = eff_scale * vs[i];
        dr[k] = dv;
        ss_h   += hv * hv;
        ss_d   += dv * dv;
        dot_hd += hv * dv;
    }
    float tot_h = 0.0f, tot_d = 0.0f, tot_dot = 0.0f;
    hc_red3(ss_h, ss_d, dot_hd, s_red, &tot_h, &tot_d, &tot_dot);
    if (tot_h <= 1e-24f || tot_d <= 1e-24f) {
        if (fabsf(rho - 1.0f) > 1e-6f) {
            for (int k = 0; k < cnt; ++k) hr[k] *= rho;
            *modified = true;
        }
        return;
    }
    const float L_h = sqrtf(tot_h);
    float frac = 1.0f;
    if (mode == 2) {
        const float L_d = sqrtf(tot_d);
        const float p = tot_dot / L_d;
        const float t_star = (is_cos != 0) ? (target * L_h) : target;
        frac = fminf(1.0f, fmaxf(0.0f, (t_star - p) / L_d));
        if (frac <= 1e-12f) {
            if (fabsf(rho - 1.0f) > 1e-6f) {
                for (int k = 0; k < cnt; ++k) hr[k] *= rho;
                *modified = true;
            }
            return;
        }
    }
    float tot_u = tot_h + 2.0f * frac * tot_dot + frac * frac * tot_d;
    if (tot_u <= 1e-4f * fmaxf(tot_h, frac * frac * tot_d)) {
        float ss_u = 0.0f;
        for (int k = 0; k < cnt; ++k) {
            const float u = hr[k] + frac * dr[k];
            ss_u += u * u;
        }
        tot_u = hc_red1(ss_u, s_red[0]);
    }
    if (tot_u <= 1e-24f) return;
    const float g_scale = rho * L_h * rsqrtf(tot_u);
    for (int k = 0; k < cnt; ++k) hr[k] = (hr[k] + frac * dr[k]) * g_scale;
    *modified = true;
}

__device__ __forceinline__ void hc_steer_mem(uint16_t* __restrict__ hp, long n,
                                             const float* __restrict__ vs, float scale,
                                             int mode, float target, int is_cos,
                                             float s_red[3][kMaxWaves],
                                             double s_red_f64[3][kMaxWaves],
                                             float rho = 1.0f, float stream_scale = 1.0f) {
    if (!isfinite(rho) || rho <= 0.0f) rho = 1.0f;
    if (!isfinite(stream_scale)) stream_scale = 1.0f;
    const float eff_scale = scale * stream_scale;
    if (!isfinite(eff_scale)) return;
    if (eff_scale == 0.0f) {
        if (fabsf(rho - 1.0f) > 1e-6f) {
            for (long i = threadIdx.x; i < n; i += kThreads)
                hp[i] = f2bf(bf2f(hp[i]) * rho);
        }
        return;
    }
    if (mode == 0) {
        if (fabsf(rho - 1.0f) > 1e-6f) {
            for (long i = threadIdx.x; i < n; i += kThreads)
                hp[i] = f2bf((bf2f(hp[i]) + eff_scale * vs[i]) * rho);
        } else {
            for (long i = threadIdx.x; i < n; i += kThreads)
                hp[i] = f2bf(bf2f(hp[i]) + eff_scale * vs[i]);
        }
        return;
    }
    if (mode == 3) {
        const double d_eff = static_cast<double>(eff_scale);
        const double d_rho = static_cast<double>(rho);
        double ss_h = 0.0, ss_d = 0.0, dot_hd = 0.0;
        for (long i = threadIdx.x; i < n; i += kThreads) {
            const double hv = static_cast<double>(bf2f(hp[i]));
            const double dv = d_eff * static_cast<double>(vs[i]);
            ss_h   += hv * hv;
            ss_d   += dv * dv;
            dot_hd += hv * dv;
        }
        double tot_h = 0.0, tot_d = 0.0, tot_dot = 0.0;
        hc_red3_f64(ss_h, ss_d, dot_hd, s_red_f64, &tot_h, &tot_d, &tot_dot);
        if (!isfinite(tot_h) || !isfinite(tot_d) || !isfinite(tot_dot) ||
            tot_h <= 1e-24 || tot_d <= 1e-24) {
            if (fabsf(rho - 1.0f) > 1e-6f) {
                for (long i = threadIdx.x; i < n; i += kThreads)
                    hp[i] = f2bf(bf2f(hp[i]) * rho);
            }
            return;
        }
        const double proj_scale = tot_dot / tot_d;
        double l_psq = 0.0;
        for (long i = threadIdx.x; i < n; i += kThreads) {
            const double hv = static_cast<double>(bf2f(hp[i]));
            const double dv = d_eff * static_cast<double>(vs[i]);
            const double pj = hv - proj_scale * dv;
            l_psq += pj * pj;
        }
        const double perp_sq = hc_red1_f64(l_psq, s_red_f64[0]);
        double a_v = 0.0, a_p = 0.0;
        if (!hc_geodesic_ortho_step(tot_h, tot_d, tot_dot, perp_sq,
                                    static_cast<double>(target), is_cos, d_rho, &a_v, &a_p)) {
            if (fabsf(rho - 1.0f) > 1e-6f) {
                for (long i = threadIdx.x; i < n; i += kThreads)
                    hp[i] = f2bf(bf2f(hp[i]) * rho);
            }
            return;
        }
        for (long i = threadIdx.x; i < n; i += kThreads) {
            const double hv = static_cast<double>(bf2f(hp[i]));
            const double dv = d_eff * static_cast<double>(vs[i]);
            const double pj = hv - proj_scale * dv;
            hp[i] = f2bf(static_cast<float>(a_v * dv + a_p * pj));
        }
        return;
    }
    float ss_h = 0.0f, ss_d = 0.0f, dot_hd = 0.0f;
    for (long i = threadIdx.x; i < n; i += kThreads) {
        const float hv = bf2f(hp[i]);
        const float dv = eff_scale * vs[i];
        ss_h   += hv * hv;
        ss_d   += dv * dv;
        dot_hd += hv * dv;
    }
    float tot_h = 0.0f, tot_d = 0.0f, tot_dot = 0.0f;
    hc_red3(ss_h, ss_d, dot_hd, s_red, &tot_h, &tot_d, &tot_dot);
    if (tot_h <= 1e-24f || tot_d <= 1e-24f) {
        if (fabsf(rho - 1.0f) > 1e-6f) {
            for (long i = threadIdx.x; i < n; i += kThreads)
                hp[i] = f2bf(bf2f(hp[i]) * rho);
        }
        return;
    }
    const float L_h = sqrtf(tot_h);
    float frac = 1.0f;
    if (mode == 2) {
        const float L_d = sqrtf(tot_d);
        const float p = tot_dot / L_d;
        const float t_star = (is_cos != 0) ? (target * L_h) : target;
        frac = fminf(1.0f, fmaxf(0.0f, (t_star - p) / L_d));
        if (frac <= 1e-12f) {
            if (fabsf(rho - 1.0f) > 1e-6f) {
                for (long i = threadIdx.x; i < n; i += kThreads)
                    hp[i] = f2bf(bf2f(hp[i]) * rho);
            }
            return;
        }
    }
    float tot_u = tot_h + 2.0f * frac * tot_dot + frac * frac * tot_d;
    if (tot_u <= 1e-4f * fmaxf(tot_h, frac * frac * tot_d)) {
        float ss_u = 0.0f;
        for (long i = threadIdx.x; i < n; i += kThreads) {
            const float u = bf2f(hp[i]) + frac * eff_scale * vs[i];
            ss_u += u * u;
        }
        tot_u = hc_red1(ss_u, s_red[0]);
    }
    if (tot_u <= 1e-24f) return;
    const float g_scale = rho * L_h * rsqrtf(tot_u);
    for (long i = threadIdx.x; i < n; i += kThreads)
        hp[i] = f2bf((bf2f(hp[i]) + frac * eff_scale * vs[i]) * g_scale);
}

/* Low-Rank Geodesic Steering (mode == 4, r <= 8) with optional v2 Angle-Norm `rho` & `stream_scale`. */
template <int kMaxReg>
__device__ __forceinline__ void hc_steer_lowrank_reg(float hr[kMaxReg], int cnt, long n,
                                                     const float* __restrict__ us,
                                                     const float* __restrict__ vs,
                                                     const float* __restrict__ bs,
                                                     int lr_rank, float alpha_eff,
                                                     float s_red[3][kMaxWaves], bool* modified,
                                                     float rho = 1.0f, float stream_scale = 1.0f) {
    if (!us || !vs || !bs || lr_rank < 1 || lr_rank > kCastLowRankMax) return;
    if (!isfinite(rho) || rho <= 0.0f) rho = 1.0f;
    if (!isfinite(stream_scale)) stream_scale = 1.0f;
    const float eff_a = alpha_eff * stream_scale;
    if (!isfinite(eff_a)) return;
    if (eff_a == 0.0f) {
        if (rho != 1.0f) {
            for (int k = 0; k < cnt; ++k) hr[k] *= rho;
            *modified = true;
        }
        return;
    }
    float ss_h = 0.0f;
    for (int k = 0; k < cnt; ++k) ss_h += hr[k] * hr[k];
    const float tot_h = hc_red1(ss_h, s_red[0]);
    if (!isfinite(tot_h) || tot_h <= 1e-12f) return;
    const float L_h = sqrtf(tot_h);
    if (!isfinite(L_h) || L_h <= 1e-6f) return;

    float z[kCastLowRankMax];
    for (int r = 0; r < lr_rank; ++r) {
        const float* vr = vs + (long)r * n;
        float acc = 0.0f;
        for (int k = 0; k < cnt; ++k) {
            const long i = (long)k * kThreads + threadIdx.x;
            acc += vr[i] * hr[k];
        }
        const float dot_r = hc_red1(acc, s_red[0]);
        const float br = bs[r];
        const float zr = (isfinite(dot_r) && isfinite(br)) ? fmaxf(0.0f, tanhf(dot_r / L_h + br)) : 0.0f;
        z[r] = isfinite(zr) ? zr : 0.0f;
    }

    float dr[kMaxReg];
    float ss_d = 0.0f;
    for (int k = 0; k < cnt; ++k) {
        const long i = (long)k * kThreads + threadIdx.x;
        float dv = 0.0f;
        for (int r = 0; r < lr_rank; ++r) dv += z[r] * us[(long)r * n + i];
        dr[k] = dv;
        ss_d += dv * dv;
    }
    const float tot_d = hc_red1(ss_d, s_red[0]);
    if (!isfinite(tot_d) || tot_d <= 1e-12f) {
        if (rho != 1.0f) {
            for (int k = 0; k < cnt; ++k) hr[k] *= rho;
            *modified = true;
        }
        return;
    }
    const float L_d = sqrtf(tot_d);
    if (!isfinite(L_d) || L_d <= 1e-6f) return;

    const float step = eff_a * L_h / fmaxf(1.0f, L_d);
    if (!isfinite(step) || step == 0.0f) return;

    float ss_tmp = 0.0f;
    for (int k = 0; k < cnt; ++k) {
        const float ht = hr[k] + step * dr[k];
        ss_tmp += ht * ht;
    }
    const float tot_tmp = hc_red1(ss_tmp, s_red[0]);
    if (!isfinite(tot_tmp) || tot_tmp <= 1e-12f) return;
    const float L_tmp = sqrtf(tot_tmp);
    if (!isfinite(L_tmp) || L_tmp <= 1e-6f) return;

    const float g_scale = rho * (L_h / L_tmp);
    if (!isfinite(g_scale)) return;
    for (int k = 0; k < cnt; ++k) hr[k] = (hr[k] + step * dr[k]) * g_scale;
    *modified = true;
}

__device__ __forceinline__ void hc_steer_lowrank_mem(uint16_t* __restrict__ hp, long n,
                                                     const float* __restrict__ us,
                                                     const float* __restrict__ vs,
                                                     const float* __restrict__ bs,
                                                     int lr_rank, float alpha_eff,
                                                     float s_red[3][kMaxWaves],
                                                     float rho = 1.0f, float stream_scale = 1.0f) {
    if (!us || !vs || !bs || lr_rank < 1 || lr_rank > kCastLowRankMax) return;
    if (!isfinite(rho) || rho <= 0.0f) rho = 1.0f;
    if (!isfinite(stream_scale)) stream_scale = 1.0f;
    const float eff_a = alpha_eff * stream_scale;
    if (!isfinite(eff_a)) return;
    if (eff_a == 0.0f) {
        if (rho != 1.0f) {
            for (long i = threadIdx.x; i < n; i += kThreads) hp[i] = f2bf(bf2f(hp[i]) * rho);
        }
        return;
    }
    float ss_h = 0.0f;
    for (long i = threadIdx.x; i < n; i += kThreads) {
        const float hv = bf2f(hp[i]);
        ss_h += hv * hv;
    }
    const float tot_h = hc_red1(ss_h, s_red[0]);
    if (!isfinite(tot_h) || tot_h <= 1e-12f) return;
    const float L_h = sqrtf(tot_h);
    if (!isfinite(L_h) || L_h <= 1e-6f) return;

    float z[kCastLowRankMax];
    for (int r = 0; r < lr_rank; ++r) {
        const float* vr = vs + (long)r * n;
        float acc = 0.0f;
        for (long i = threadIdx.x; i < n; i += kThreads) acc += vr[i] * bf2f(hp[i]);
        const float dot_r = hc_red1(acc, s_red[0]);
        const float br = bs[r];
        const float zr = (isfinite(dot_r) && isfinite(br)) ? fmaxf(0.0f, tanhf(dot_r / L_h + br)) : 0.0f;
        z[r] = isfinite(zr) ? zr : 0.0f;
    }

    float ss_d = 0.0f;
    for (long i = threadIdx.x; i < n; i += kThreads) {
        float dv = 0.0f;
        for (int r = 0; r < lr_rank; ++r) dv += z[r] * us[(long)r * n + i];
        ss_d += dv * dv;
    }
    const float tot_d = hc_red1(ss_d, s_red[0]);
    if (!isfinite(tot_d) || tot_d <= 1e-12f) {
        if (rho != 1.0f) {
            for (long i = threadIdx.x; i < n; i += kThreads) hp[i] = f2bf(bf2f(hp[i]) * rho);
        }
        return;
    }
    const float L_d = sqrtf(tot_d);
    if (!isfinite(L_d) || L_d <= 1e-6f) return;

    const float step = eff_a * L_h / fmaxf(1.0f, L_d);
    if (!isfinite(step) || step == 0.0f) return;

    float ss_tmp = 0.0f;
    for (long i = threadIdx.x; i < n; i += kThreads) {
        float dv = 0.0f;
        for (int r = 0; r < lr_rank; ++r) dv += z[r] * us[(long)r * n + i];
        const float ht = bf2f(hp[i]) + step * dv;
        ss_tmp += ht * ht;
    }
    const float tot_tmp = hc_red1(ss_tmp, s_red[0]);
    if (!isfinite(tot_tmp) || tot_tmp <= 1e-12f) return;
    const float L_tmp = sqrtf(tot_tmp);
    if (!isfinite(L_tmp) || L_tmp <= 1e-6f) return;

    const float g_scale = rho * (L_h / L_tmp);
    if (!isfinite(g_scale)) return;
    for (long i = threadIdx.x; i < n; i += kThreads) {
        float dv = 0.0f;
        for (int r = 0; r < lr_rank; ++r) dv += z[r] * us[(long)r * n + i];
        hp[i] = f2bf((bf2f(hp[i]) + step * dv) * g_scale);
    }
}

/* FP64 Subspace Orthogonal Projection (mode == 5, r <= 8) with optional norm restoration (is_cos != 0). */
template <int kMaxReg>
__device__ __forceinline__ void hc_steer_subspace_reg(float hr[kMaxReg], int cnt,
                                                      const float* const* u_ptrs, int r_cnt,
                                                      float scale, float target, int norm_preserve,
                                                      double s_red_f64[3][kMaxWaves], bool* modified,
                                                      float rho = 1.0f, float stream_scale = 1.0f) {
    if (!u_ptrs || r_cnt < 1 || r_cnt > kCastLowRankMax) return;
    if (!isfinite(rho) || rho <= 0.0f) rho = 1.0f;
    if (!isfinite(stream_scale)) stream_scale = 1.0f;
    const double eff_scale = (double)scale * (double)stream_scale;
    if (!isfinite(eff_scale)) return;
    const double tgt = (isfinite(target) && target > 0.0f) ? (double)target : 0.0;
    const double lam = fmin(1.0, fmax(0.0, eff_scale * tgt));
    const double d_rho = (double)rho;
    if (lam <= 1e-12) {
        if (fabs(d_rho - 1.0) > 1e-6) {
            for (int k = 0; k < cnt; ++k) hr[k] = (float)((double)hr[k] * d_rho);
            *modified = true;
        }
        return;
    }
    double hd[kMaxReg];
    double l_orig_h = 0.0;
    for (int k = 0; k < cnt; ++k) {
        hd[k] = (double)hr[k];
        if (norm_preserve != 0) l_orig_h += hd[k] * hd[k];
    }
    double orig_ss_h = 0.0;
    if (norm_preserve != 0) {
        orig_ss_h = hc_red1_f64(l_orig_h, s_red_f64[0]);
        if (!isfinite(orig_ss_h) || orig_ss_h <= 1e-24) return;
    }
    bool any_proj = false;
    for (int r = 0; r < r_cnt; ++r) {
        const float* uk = u_ptrs[r];
        if (!uk) continue;
        double l_uu = 0.0, l_hu = 0.0;
        for (int k = 0; k < cnt; ++k) {
            const long i = (long)k * kThreads + threadIdx.x;
            const double ui = (double)uk[i];
            l_uu += ui * ui;
            l_hu += hd[k] * ui;
        }
        double uu = 0.0, hu = 0.0, dummy = 0.0;
        hc_red3_f64(l_uu, l_hu, 0.0, s_red_f64, &uu, &hu, &dummy);
        if (isfinite(uu) && isfinite(hu) && uu > 1e-24) {
            const double coeff = lam * (hu / uu);
            for (int k = 0; k < cnt; ++k) {
                const long i = (long)k * kThreads + threadIdx.x;
                hd[k] -= coeff * (double)uk[i];
            }
            any_proj = true;
        }
    }
    if (!any_proj) {
        if (fabs(d_rho - 1.0) > 1e-6) {
            for (int k = 0; k < cnt; ++k) hr[k] = (float)(hd[k] * d_rho);
            *modified = true;
        }
        return;
    }
    if (norm_preserve != 0) {
        double l_new_h = 0.0;
        for (int k = 0; k < cnt; ++k) l_new_h += hd[k] * hd[k];
        const double new_ss_h = hc_red1_f64(l_new_h, s_red_f64[0]);
        if (!isfinite(new_ss_h) || new_ss_h <= 1e-24) return;
        const double g_scale = d_rho * sqrt(orig_ss_h / new_ss_h);
        if (!isfinite(g_scale)) return;
        for (int k = 0; k < cnt; ++k) hr[k] = (float)(hd[k] * g_scale);
    } else {
        for (int k = 0; k < cnt; ++k) hr[k] = (float)(hd[k] * d_rho);
    }
    *modified = true;
}

__device__ __forceinline__ void hc_steer_subspace_mem(uint16_t* __restrict__ hp, long n,
                                                      const float* const* u_ptrs, int r_cnt,
                                                      float scale, float target, int norm_preserve,
                                                      double s_red_f64[3][kMaxWaves],
                                                      float rho = 1.0f, float stream_scale = 1.0f) {
    if (!u_ptrs || r_cnt < 1 || r_cnt > kCastLowRankMax) return;
    if (!isfinite(rho) || rho <= 0.0f) rho = 1.0f;
    if (!isfinite(stream_scale)) stream_scale = 1.0f;
    const double eff_scale = (double)scale * (double)stream_scale;
    if (!isfinite(eff_scale)) return;
    const double tgt = (isfinite(target) && target > 0.0f) ? (double)target : 0.0;
    const double lam = fmin(1.0, fmax(0.0, eff_scale * tgt));
    const double d_rho = (double)rho;
    if (lam <= 1e-12) {
        if (fabs(d_rho - 1.0) > 1e-6) {
            for (long i = threadIdx.x; i < n; i += kThreads)
                hp[i] = f2bf((float)((double)bf2f(hp[i]) * d_rho));
        }
        return;
    }
    double orig_ss_h = 0.0;
    if (norm_preserve != 0) {
        double l_orig = 0.0;
        for (long i = threadIdx.x; i < n; i += kThreads) {
            const double hv = (double)bf2f(hp[i]);
            l_orig += hv * hv;
        }
        orig_ss_h = hc_red1_f64(l_orig, s_red_f64[0]);
        if (!isfinite(orig_ss_h) || orig_ss_h <= 1e-24) return;
    }
    double coeffs[kCastLowRankMax];
    bool any_proj = false;
    /* Compute sequential Gram-Schmidt deflation coefficients in FP64 without intermediate BF16 round-trips. */
    for (int r = 0; r < r_cnt; ++r) {
        coeffs[r] = 0.0;
        const float* uk = u_ptrs[r];
        if (!uk) continue;
        double l_uu = 0.0, l_hu = 0.0;
        for (long i = threadIdx.x; i < n; i += kThreads) {
            double hv = (double)bf2f(hp[i]);
            for (int p = 0; p < r; ++p) {
                if (coeffs[p] != 0.0 && u_ptrs[p]) hv -= coeffs[p] * (double)u_ptrs[p][i];
            }
            const double ui = (double)uk[i];
            l_uu += ui * ui;
            l_hu += hv * ui;
        }
        double uu = 0.0, hu = 0.0, dummy = 0.0;
        hc_red3_f64(l_uu, l_hu, 0.0, s_red_f64, &uu, &hu, &dummy);
        if (isfinite(uu) && isfinite(hu) && uu > 1e-24) {
            coeffs[r] = lam * (hu / uu);
            any_proj = true;
        }
    }
    if (!any_proj) {
        if (fabs(d_rho - 1.0) > 1e-6) {
            for (long i = threadIdx.x; i < n; i += kThreads)
                hp[i] = f2bf((float)((double)bf2f(hp[i]) * d_rho));
        }
        return;
    }
    double g_scale = d_rho;
    if (norm_preserve != 0) {
        double l_new = 0.0;
        for (long i = threadIdx.x; i < n; i += kThreads) {
            double hv = (double)bf2f(hp[i]);
            for (int r = 0; r < r_cnt; ++r) {
                if (coeffs[r] != 0.0 && u_ptrs[r]) hv -= coeffs[r] * (double)u_ptrs[r][i];
            }
            l_new += hv * hv;
        }
        const double new_ss_h = hc_red1_f64(l_new, s_red_f64[0]);
        if (!isfinite(new_ss_h) || new_ss_h <= 1e-24) return;
        g_scale = d_rho * sqrt(orig_ss_h / new_ss_h);
        if (!isfinite(g_scale)) return;
    }
    for (long i = threadIdx.x; i < n; i += kThreads) {
        double hv = (double)bf2f(hp[i]);
        for (int r = 0; r < r_cnt; ++r) {
            if (coeffs[r] != 0.0 && u_ptrs[r]) hv -= coeffs[r] * (double)u_ptrs[r][i];
        }
        hp[i] = f2bf((float)(hv * g_scale));
    }
}

/* ================================================================ Kernels */

__global__ __launch_bounds__(kThreads)
void ocast_cast_route_kernel(const uint16_t* __restrict__ h,
                             const float* __restrict__ rtbl,
                             const float* __restrict__ think_rtbl,
                             const float* __restrict__ mlp_tbl,
                             const int32_t* __restrict__ on,
                             int32_t* __restrict__ seq_route,
                             const float* __restrict__ ood_basis,
                             const float* __restrict__ ood_inv_std,
                             float* __restrict__ trace_out,
                             float* __restrict__ slot_ood_scale,
                             int32_t* __restrict__ slot_route,
                             int32_t* __restrict__ slot_think_route,
                             int32_t* __restrict__ slot_skip_answer,
                             uint32_t* __restrict__ slot_guard_flags,
                             int32_t* __restrict__ slot_blend_route2,
                             float* __restrict__ slot_blend_w2,
                             float* __restrict__ slot_difficulty,
                             const float* __restrict__ slot_early_proj,
                             int32_t* __restrict__ slot_has_early,
                             uint32_t param_guard_flags,
                             ocast::RouteTelemetryShared* telem,
                             int tp_rank,
                             long rows, long n, int hc, long hrow,
                             int n_routes, int max_slots, float min_margin,
                             int ood_rank, float ood_max_dist, int ood_norm,
                             int mlp_dp, int mlp_dh, int mlp_ctx_cap,
                             int mlp_has_val, int mlp_topk, int mlp_has_mina,
                             int has_early_router,
                             float mlp_scale, float mlp_temp, float mlp_min_p2,
                             float mlp_min_act, float mlp_unst_th) {
    const long r = blockIdx.x;
    if (r >= rows) return;
    const int32_t flag = on[r];
    if ((flag & 0xF) != 1) return;
    const int slot = (flag >> 8) & 0xFFF;
    if (slot < 0 || slot >= max_slots) return;

    /* Deterministic last-row-wins when multiple batch rows target the same slot. */
    __shared__ int s_superseded;
    __shared__ int s_min_route_slot;
    if (threadIdx.x == 0) {
        s_superseded = 0;
        s_min_route_slot = 0x7fffffff;
    }
    __syncthreads();
    for (long r2 = r + 1 + threadIdx.x; r2 < rows; r2 += kThreads) {
        const int32_t f2 = on[r2];
        if ((f2 & 0xF) == 1 && ((f2 >> 8) & 0xFFF) == slot) {
            atomicOr(&s_superseded, 1);
            break;
        }
    }
    __syncthreads();
    if (s_superseded) return;

    if (telem) {
        for (long k = threadIdx.x; k < rows; k += kThreads) {
            const int32_t fk = on[k];
            if ((fk & 0xF) == 1) {
                const int sk = (fk >> 8) & 0xFFF;
                if (sk >= 0 && sk < max_slots) atomicMin(&s_min_route_slot, sk);
            }
        }
        __syncthreads();
    }

    const long hn = (long)hc * n;
    const uint16_t* hp = h + r * hrow;
    const float* mu = rtbl;

    float ss = 0.0f, ss_w = 0.0f;
    for (long j = threadIdx.x; j < hn; j += kThreads) {
        const float d = bf2f(hp[j]) - mu[j];
        ss += d * d;
        if (ood_inv_std) {
            const float wd = d * ood_inv_std[j];
            ss_w += wd * wd;
        }
    }
    __shared__ float s_red[3][kMaxWaves];
    float tot_ss = 0.0f, tot_ss_w = 0.0f, dummy = 0.0f;
    if (ood_inv_std) {
        hc_red3(ss, ss_w, 0.0f, s_red, &tot_ss, &tot_ss_w, &dummy);
    } else {
        tot_ss = hc_red1(ss, s_red[0]);
    }
    const float inv_norm = rsqrtf(tot_ss + 1e-12f);

    const float* bias = rtbl + (long)(1 + n_routes) * hn;
    __shared__ float s_scores[16];
    __shared__ float s_think_scores[16];
    for (int c = 0; c < n_routes && c < 16; ++c) {
        const float* wc = rtbl + (long)(1 + c) * hn;
        float acc = 0.0f;
        for (long j = threadIdx.x; j < hn; j += kThreads)
            acc += (bf2f(hp[j]) - mu[j]) * wc[j];
        const float tot = hc_red1(acc, s_red[0]);
        if (threadIdx.x == 0) s_scores[c] = bias[c] + tot * inv_norm;
    }

    if (think_rtbl != nullptr) {
        const float* tmu = think_rtbl;
        float tss = 0.0f;
        for (long j = threadIdx.x; j < hn; j += kThreads) {
            const float td = bf2f(hp[j]) - tmu[j];
            tss += td * td;
        }
        const float tot_tss = hc_red1(tss, s_red[0]);
        const float tinv_norm = rsqrtf(tot_tss + 1e-12f);
        const float* tbias = think_rtbl + (long)(1 + n_routes) * hn;
        for (int c = 0; c < n_routes && c < 16; ++c) {
            const float* twc = think_rtbl + (long)(1 + c) * hn;
            float acc = 0.0f;
            for (long j = threadIdx.x; j < hn; j += kThreads)
                acc += (bf2f(hp[j]) - tmu[j]) * twc[j];
            const float tot = hc_red1(acc, s_red[0]);
            if (threadIdx.x == 0) s_think_scores[c] = tbias[c] + tot * tinv_norm;
        }
    }

    const bool eval_ood  = (ood_rank > 0 && ood_basis != nullptr) || (ood_inv_std != nullptr);
    const bool check_ood = eval_ood && (ood_max_dist > 0.0f);
    float ood_dist = 0.0f;
    if (eval_ood) {
        const float norm_sq = ood_inv_std ? tot_ss_w : tot_ss;
        const float s_ood = ood_norm ? rsqrtf(norm_sq + 1e-12f) : 1.0f;
        const float z_sq = ood_norm ? (norm_sq * s_ood * s_ood) : norm_sq;
        float proj_sq = 0.0f;
        if (ood_basis && ood_rank > 0) {
            for (int k = 0; k < ood_rank; ++k) {
                const float* uk = ood_basis + (long)k * hn;
                float acc = 0.0f;
                for (long j = threadIdx.x; j < hn; j += kThreads) {
                    const float d = bf2f(hp[j]) - mu[j];
                    const float z = (ood_inv_std ? d * ood_inv_std[j] : d) * s_ood;
                    acc += z * uk[j];
                }
                const float pk = hc_red1(acc, s_red[0]);
                if (threadIdx.x == 0) proj_sq += pk * pk;
            }
        }
        if (threadIdx.x == 0) ood_dist = sqrtf(fmaxf(0.0f, z_sq - proj_sq));
    } else {
        __syncthreads();
    }

    __shared__ float s_q_hard;
    if (threadIdx.x == 0) s_q_hard = 0.0f;
    if (mlp_tbl != nullptr && mlp_dp >= 1 && mlp_dp <= OPENCAST_MLP_MAX_PROJ &&
        mlp_dh >= 1 && mlp_dh <= OPENCAST_MLP_MAX_HID) {
        __shared__ int   s_r_first;
        __shared__ int   s_n_ctx;
        __shared__ int   s_ctx_rows[OPENCAST_MLP_MAX_CTX];
        __shared__ float s_ctx_w[OPENCAST_MLP_MAX_CTX];
        __shared__ float s_ctx_invn[OPENCAST_MLP_MAX_CTX];
        __shared__ float s_p_last[OPENCAST_MLP_MAX_PROJ];
        __shared__ float s_p_ctx[OPENCAST_MLP_MAX_PROJ];

        if (threadIdx.x == 0) s_r_first = (int)r;
        __syncthreads();
        for (long k = threadIdx.x; k <= r; k += kThreads) {
            const int32_t fk = on[k];
            if ((fk & 0xF) == 1 && ((fk >> 8) & 0xFFF) == slot) {
                atomicMin(&s_r_first, (int)k);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const long r_first = (long)s_r_first;
            const long span    = r - r_first + 1;
            const int  ccap    = (mlp_ctx_cap >= 1 && mlp_ctx_cap <= OPENCAST_MLP_MAX_CTX)
                                     ? mlp_ctx_cap
                                     : OPENCAST_MLP_MAX_CTX;
            const long k_cand  = (span < (long)ccap) ? span : (long)ccap;
            int n_ctx = 0;
            if (k_cand <= 1) {
                s_ctx_rows[n_ctx++] = (int)r;
            } else {
                for (long t = 0; t < k_cand; ++t) {
                    const long idx   = r_first + (t * (r - r_first)) / (k_cand - 1);
                    const int32_t fi = on[idx];
                    if ((fi & 0xF) == 1 && ((fi >> 8) & 0xFFF) == slot &&
                        (n_ctx == 0 || s_ctx_rows[n_ctx - 1] != (int)idx)) {
                        s_ctx_rows[n_ctx++] = (int)idx;
                    }
                }
                if (n_ctx == 0) s_ctx_rows[n_ctx++] = (int)r;
            }
            s_n_ctx = n_ctx;
            const float w_denom = 0.5f * (float)(n_ctx * (n_ctx + 1));
            for (int q = 0; q < n_ctx; ++q) {
                s_ctx_w[q] = (float)(q + 1) / w_denom;
            }
        }
        __syncthreads();

        const float* P_mat  = mlp_tbl;
        const float* W1_mat = P_mat  + (long)mlp_dp * hn;
        const float* b1_vec = W1_mat + (long)mlp_dh * (long)(2 * mlp_dp);
        const float* W2_mat = b1_vec + (long)mlp_dh;
        const float* b2_vec = W2_mat + (long)n_routes * (long)mlp_dh;
        const float* val_w  = b2_vec + (long)n_routes;
        const float  val_b  = val_w[mlp_dh];
        const float* sh_pen = val_w + (long)mlp_dh + 1;

        const int n_ctx = s_n_ctx;
        if (has_early_router != 0) {
            const bool have_e = (slot_early_proj != nullptr && slot_has_early != nullptr &&
                                 slot >= 0 && slot < OPENCAST_MAX_PLUGIN_SLOTS &&
                                 slot_has_early[slot] != 0);
            for (int k = 0; k < mlp_dp; ++k) {
                const float* pk = P_mat + (long)k * hn;
                float acc = 0.0f;
                for (long j = threadIdx.x; j < hn; j += kThreads) {
                    acc += ((bf2f(hp[j]) - mu[j]) * inv_norm) * pk[j];
                }
                const float tot = hc_red1(acc, s_red[0]);
                if (threadIdx.x == 0) {
                    s_p_last[k] = tot;
                    s_p_ctx[k]  = have_e ? slot_early_proj[(long)slot * OPENCAST_MLP_MAX_PROJ + k] : 0.0f;
                }
            }
            if (have_e && threadIdx.x == 0) slot_has_early[slot] = 0;
        } else if (n_ctx <= 1) {
            for (int k = 0; k < mlp_dp; ++k) {
                const float* pk = P_mat + (long)k * hn;
                float acc = 0.0f;
                for (long j = threadIdx.x; j < hn; j += kThreads) {
                    acc += ((bf2f(hp[j]) - mu[j]) * inv_norm) * pk[j];
                }
                const float tot = hc_red1(acc, s_red[0]);
                if (threadIdx.x == 0) {
                    s_p_last[k] = tot;
                    s_p_ctx[k]  = tot;
                }
            }
        } else {
            for (int q = 0; q < n_ctx; ++q) {
                const uint16_t* hpq = h + (long)s_ctx_rows[q] * hrow;
                float ssq = 0.0f;
                for (long j = threadIdx.x; j < hn; j += kThreads) {
                    const float dq = bf2f(hpq[j]) - mu[j];
                    ssq += dq * dq;
                }
                const float tot_q = hc_red1(ssq, s_red[0]);
                if (threadIdx.x == 0) s_ctx_invn[q] = rsqrtf(tot_q + 1e-12f);
            }
            __syncthreads();
            float zbsq = 0.0f;
            for (long j = threadIdx.x; j < hn; j += kThreads) {
                const float mj = mu[j];
                float zb = 0.0f;
                for (int q = 0; q < n_ctx; ++q) {
                    const float dq = bf2f(h[(long)s_ctx_rows[q] * hrow + j]) - mj;
                    zb += s_ctx_w[q] * dq * s_ctx_invn[q];
                }
                zbsq += zb * zb;
            }
            const float tot_zbsq = hc_red1(zbsq, s_red[0]);
            const float inv_zbar = rsqrtf(tot_zbsq + 1e-12f);
            for (int k = 0; k < mlp_dp; ++k) {
                const float* pk = P_mat + (long)k * hn;
                float acc_l = 0.0f, acc_c = 0.0f;
                for (long j = threadIdx.x; j < hn; j += kThreads) {
                    const float mj = mu[j];
                    float zb = 0.0f;
                    for (int q = 0; q < n_ctx; ++q) {
                        const float dq = bf2f(h[(long)s_ctx_rows[q] * hrow + j]) - mj;
                        zb += s_ctx_w[q] * dq * s_ctx_invn[q];
                    }
                    const float pk_j = pk[j];
                    acc_l += ((bf2f(hp[j]) - mj) * inv_norm) * pk_j;
                    acc_c += (zb * inv_zbar) * pk_j;
                }
                float tl = 0.0f, tc = 0.0f, dm = 0.0f;
                hc_red3(acc_l, acc_c, 0.0f, s_red, &tl, &tc, &dm);
                if (threadIdx.x == 0) {
                    s_p_last[k] = tl;
                    s_p_ctx[k]  = tc;
                }
            }
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            float u_hid[OPENCAST_MLP_MAX_HID];
            for (int j = 0; j < mlp_dh; ++j) {
                const float* w1j = W1_mat + (long)j * (long)(2 * mlp_dp);
                float pre = b1_vec[j];
                for (int k = 0; k < mlp_dp; ++k) {
                    pre += w1j[k] * s_p_last[k] + w1j[mlp_dp + k] * s_p_ctx[k];
                }
                const float cpre = fminf(60.0f, fmaxf(-60.0f, pre));
                u_hid[j] = pre / (1.0f + expf(-cpre));
            }
            float q_hard = 0.0f;
            if (mlp_has_val != 0) {
                float vpre = val_b;
                for (int j = 0; j < mlp_dh; ++j) vpre += val_w[j] * u_hid[j];
                const float cv = fminf(60.0f, fmaxf(-60.0f, vpre));
                q_hard = 1.0f / (1.0f + expf(-cv));
            }
            s_q_hard = q_hard;
            for (int c = 0; c < n_routes && c < 16; ++c) {
                const float* w2c = W2_mat + (long)c * (long)mlp_dh;
                float mc = b2_vec[c];
                for (int j = 0; j < mlp_dh; ++j) mc += w2c[j] * u_hid[j];
                const float pen = (mlp_has_val != 0 && mlp_unst_th > 0.0f && q_hard > mlp_unst_th)
                                      ? (sh_pen[c] * (q_hard - mlp_unst_th))
                                      : 0.0f;
                s_scores[c] += mlp_scale * mc - pen;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int best = -1, second_idx = -1;
        float best_s = -1e30f, second_s = -1e30f;
        for (int c = 0; c < n_routes && c < 16; ++c) {
            const float sc = s_scores[c];
            if (sc > best_s) {
                second_s   = best_s;
                second_idx = best;
                best_s     = sc;
                best       = c;
            } else if (sc > second_s) {
                second_s   = sc;
                second_idx = c;
            }
        }
        int abstained = 0;
        const float margin = (n_routes > 1) ? (best_s - second_s) : 0.0f;
        if (mlp_has_mina != 0) {
            if (best_s < mlp_min_act) { best = -1; abstained = 1; }
        } else if (n_routes > 1 && margin < min_margin) {
            best = -1;
            abstained = 1;
        }
        if (check_ood && ood_dist > ood_max_dist) { best = -1; abstained = 2; }

        int   blend_r2 = -1;
        float blend_w2 = 0.0f;
        if (best >= 0 && mlp_topk >= 2 && n_routes >= 2 && second_idx >= 0 && second_idx != best) {
            const bool second_ok = (mlp_has_mina != 0) ? (second_s >= mlp_min_act) : (second_s > 0.0f);
            if (second_ok) {
                const float eff_t  = (mlp_temp > 1e-4f) ? mlp_temp : 1.0f;
                const float diff_s = fminf(60.0f, fmaxf(-60.0f, (best_s - second_s) / eff_t));
                const float p2     = 1.0f / (1.0f + expf(diff_s));
                if (p2 >= mlp_min_p2 && p2 <= 0.5f) {
                    blend_r2 = second_idx;
                    blend_w2 = p2;
                }
            }
        }

        int best_think = best;
        if (think_rtbl != nullptr) {
            int tbest = -1;
            float tbest_s = -1e30f, tsecond_s = -1e30f;
            for (int c = 0; c < n_routes && c < 16; ++c) {
                const float sc = s_think_scores[c];
                if (sc > tbest_s) { tsecond_s = tbest_s; tbest_s = sc; tbest = c; }
                else if (sc > tsecond_s) { tsecond_s = sc; }
            }
            const float tmargin = (n_routes > 1) ? (tbest_s - tsecond_s) : 0.0f;
            if (n_routes > 1 && tmargin < min_margin) tbest = -1;
            if (check_ood && ood_dist > ood_max_dist) tbest = -1;
            best_think = tbest;
        }

        int      forced      = 0;
        int      skip_ans    = 0;
        uint32_t guard_flags = param_guard_flags;
        const int rk = (tp_rank >= 0 && tp_rank < OPENCAST_MAX_TP_RANKS) ? tp_rank : 0;
        if (telem && slot == s_min_route_slot) {
            const uint32_t req = __hip_atomic_load(&telem->judge_req_seq, __ATOMIC_ACQUIRE,
                                                   __HIP_MEMORY_SCOPE_SYSTEM);
            uint32_t ack = __hip_atomic_load(&telem->judge_ack_seq[rk], __ATOMIC_RELAXED,
                                             __HIP_MEMORY_SCOPE_SYSTEM);
            if (req != ack &&
                __hip_atomic_compare_exchange_strong(&telem->judge_ack_seq[rk], &ack, req,
                                                     __ATOMIC_ACQ_REL, __ATOMIC_RELAXED,
                                                     __HIP_MEMORY_SCOPE_SYSTEM)) {
                const int32_t fr = __hip_atomic_load(&telem->judge_forced_route, __ATOMIC_RELAXED,
                                                     __HIP_MEMORY_SCOPE_SYSTEM);
                const int32_t ftr = __hip_atomic_load(&telem->judge_forced_think_route, __ATOMIC_RELAXED,
                                                      __HIP_MEMORY_SCOPE_SYSTEM);
                const int32_t sa = __hip_atomic_load(&telem->judge_skip_answer, __ATOMIC_RELAXED,
                                                     __HIP_MEMORY_SCOPE_SYSTEM);
                const uint32_t gf = __hip_atomic_load(&telem->judge_guard_flags, __ATOMIC_RELAXED,
                                                      __HIP_MEMORY_SCOPE_SYSTEM);
                if (fr >= 0 && fr < n_routes) {
                    best      = fr;
                    forced    = 1;
                    abstained = 0;
                    if (ftr < 0) best_think = fr;
                }
                if (ftr >= 0 && ftr < n_routes) {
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
        const float q_hard = s_q_hard;

        seq_route[slot] = best;
        if (slot >= 0 && slot < OPENCAST_MAX_PLUGIN_SLOTS) {
            if (slot_route) slot_route[slot] = best;
            if (slot_think_route) slot_think_route[slot] = best_think;
            if (slot_skip_answer) slot_skip_answer[slot] = skip_ans;
            if (slot_guard_flags) slot_guard_flags[slot] = guard_flags;
            if (slot_blend_route2) slot_blend_route2[slot] = blend_r2;
            if (slot_blend_w2) slot_blend_w2[slot] = blend_w2;
            if (slot_difficulty) slot_difficulty[slot] = q_hard;
            if (slot_ood_scale) {
                slot_ood_scale[slot] = (forced || !check_ood)
                                           ? 1.0f
                                           : ocast_ood_gate_scale(ood_dist, ood_max_dist);
            }
        }
        if (telem && rk == 0) {
            const uint32_t cur = __hip_atomic_fetch_add(&telem->write_cursor, 1u, __ATOMIC_RELAXED,
                                                        __HIP_MEMORY_SCOPE_SYSTEM);
            auto& ev = telem->ring[cur & (OPENCAST_ROUTE_RING_CAP - 1)];
            const int bw_q = (int)(blend_w2 * 1000.0f + 0.5f);
            const int df_q = (int)(q_hard * 1000.0f + 0.5f);
            ev.slot         = (int32_t)slot;
            ev.batch_rows   = (int32_t)rows;
            ev.route        = (int32_t)best;
            ev.think_route  = (int32_t)best_think;
            ev.forced       = (int32_t)forced;
            ev.guard_flags  = guard_flags;
            ev.blend_route2 = (int32_t)blend_r2;
            ev.blend_w2_q   = (uint16_t)(bw_q < 0 ? 0 : (bw_q > 1000 ? 1000 : bw_q));
            ev.difficulty_q = (uint16_t)(df_q < 0 ? 0 : (df_q > 1000 ? 1000 : df_q));
            __threadfence_system();
            __hip_atomic_store(&ev.seq, cur + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        if (trace_out) {
            float* tr = trace_out + (long)slot * 6;
            tr[0] = (float)best;
            tr[1] = best_s;
            tr[2] = (n_routes > 1) ? second_s : 0.0f;
            tr[3] = margin;
            tr[4] = ood_dist;
            tr[5] = (float)abstained;
        }
    }
}

template <int kMaxReg>
__device__ __forceinline__ void hc_apply_expert_reg(
    float hr[kMaxReg], int cnt, long n, int hc, long s, int expert, int lr_rank,
    const float* __restrict__ v, const float* __restrict__ ecfg,
    const float* __restrict__ lr_u, const float* __restrict__ lr_v, const float* __restrict__ lr_b,
    const float* __restrict__ exp_rho, const float* __restrict__ exp_sscale,
    float sc_eff, bool apply_rho,
    float s_red[3][kMaxWaves], double s_red_f64[3][kMaxWaves], bool* modified) {
    const int   mode   = ecfg ? (int)ecfg[expert * 4 + 0] : 0;
    const float target = ecfg ? ecfg[expert * 4 + 1] : 0.0f;
    const int   is_cos = ecfg ? (int)ecfg[expert * 4 + 2] : 0;
    const float rho_s  = (apply_rho && exp_rho) ? exp_rho[(long)expert * hc + s] : 1.0f;
    const float ss_s   = exp_sscale ? exp_sscale[(long)expert * hc + s] : 1.0f;
    const float* vs    = v + ((long)expert * hc + s) * n;
    if (mode == 4) {
        if (lr_u && lr_v && lr_b && lr_rank > 0) {
            const long base_r = ((long)expert * hc + s) * lr_rank;
            hc_steer_lowrank_reg<kMaxReg>(hr, cnt, n, lr_u + base_r * n, lr_v + base_r * n,
                                          lr_b + base_r, lr_rank, target * sc_eff, s_red,
                                          modified, rho_s, ss_s);
        }
    } else if (mode == 5) {
        const float* u_ptrs[kCastLowRankMax];
        int r_cnt = 0;
        if (lr_u && lr_rank > 0) {
            const long base_r = ((long)expert * hc + s) * lr_rank;
            r_cnt = lr_rank;
            for (int k = 0; k < r_cnt; ++k) u_ptrs[k] = lr_u + (base_r + k) * n;
        } else {
            u_ptrs[0] = vs;
            r_cnt = 1;
        }
        hc_steer_subspace_reg<kMaxReg>(hr, cnt, u_ptrs, r_cnt, sc_eff, target, is_cos,
                                       s_red_f64, modified, rho_s, ss_s);
    } else {
        hc_steer_reg<kMaxReg>(hr, cnt, vs, sc_eff, mode, target, is_cos, s_red, s_red_f64,
                              modified, rho_s, ss_s);
    }
}

__device__ __forceinline__ void hc_apply_expert_mem(
    uint16_t* __restrict__ hp, long n, int hc, long s, int expert, int lr_rank,
    const float* __restrict__ v, const float* __restrict__ ecfg,
    const float* __restrict__ lr_u, const float* __restrict__ lr_v, const float* __restrict__ lr_b,
    const float* __restrict__ exp_rho, const float* __restrict__ exp_sscale,
    float sc_eff, bool apply_rho,
    float s_red[3][kMaxWaves], double s_red_f64[3][kMaxWaves]) {
    const int   mode   = ecfg ? (int)ecfg[expert * 4 + 0] : 0;
    const float target = ecfg ? ecfg[expert * 4 + 1] : 0.0f;
    const int   is_cos = ecfg ? (int)ecfg[expert * 4 + 2] : 0;
    const float rho_s  = (apply_rho && exp_rho) ? exp_rho[(long)expert * hc + s] : 1.0f;
    const float ss_s   = exp_sscale ? exp_sscale[(long)expert * hc + s] : 1.0f;
    const float* vs    = v + ((long)expert * hc + s) * n;
    if (mode == 4) {
        if (lr_u && lr_v && lr_b && lr_rank > 0) {
            const long base_r = ((long)expert * hc + s) * lr_rank;
            hc_steer_lowrank_mem(hp, n, lr_u + base_r * n, lr_v + base_r * n,
                                 lr_b + base_r, lr_rank, target * sc_eff, s_red,
                                 rho_s, ss_s);
        }
    } else if (mode == 5) {
        const float* u_ptrs[kCastLowRankMax];
        int r_cnt = 0;
        if (lr_u && lr_rank > 0) {
            const long base_r = ((long)expert * hc + s) * lr_rank;
            r_cnt = lr_rank;
            for (int k = 0; k < r_cnt; ++k) u_ptrs[k] = lr_u + (base_r + k) * n;
        } else {
            u_ptrs[0] = vs;
            r_cnt = 1;
        }
        hc_steer_subspace_mem(hp, n, u_ptrs, r_cnt, sc_eff, target, is_cos,
                              s_red_f64, rho_s, ss_s);
    } else {
        hc_steer_mem(hp, n, vs, sc_eff, mode, target, is_cos, s_red, s_red_f64, rho_s, ss_s);
    }
}

__global__ __launch_bounds__(kThreads)
void ocast_cast_add_kernel(uint16_t* __restrict__ h,
                           const float* __restrict__ v,
                           const int32_t* __restrict__ on,
                           const int32_t* __restrict__ seq_route,
                           const int32_t* __restrict__ slot_think_route,
                           const int32_t* __restrict__ rmap,
                           const float* __restrict__ ecfg,
                           const float* __restrict__ lr_u,
                           const float* __restrict__ lr_v,
                           const float* __restrict__ lr_b,
                           const float* __restrict__ exp_rho,
                           const float* __restrict__ exp_sscale,
                           const int32_t* __restrict__ slot_pos,
                           const float* __restrict__ slot_ood_scale,
                           const int32_t* __restrict__ slot_skip_answer,
                           const uint32_t* __restrict__ slot_cond_latch,
                           const uint32_t* __restrict__ slot_guard_flags,
                           const uint32_t* __restrict__ exp_guard_mask,
                           const int32_t* __restrict__ slot_blend_route2,
                           const float* __restrict__ slot_blend_w2,
                           const float* __restrict__ slot_difficulty,
                           long rows, long n, int hc, long hrow,
                           int n_routes, int n_experts, int max_slots,
                           int lr_rank, float scale, int phase_allow_mask,
                           int has_think_router, uint32_t cond_probe_mask,
                           int require_cond_experts, int cond_mode_and,
                           float unstarve_thresh) {
    const long r = blockIdx.y;
    if (r >= rows) return;
    const int32_t flag = on[r];
    const int phase = flag & 0xF;
    if (phase < 2 || phase > 4 || ((phase_allow_mask >> (phase - 2)) & 1) == 0) return;
    const int slot = (flag >> 8) & 0xFFF;
    if (slot < 0 || slot >= max_slots) return;
    if (phase == 4 && slot_skip_answer && slot < OPENCAST_MAX_PLUGIN_SLOTS &&
        slot_skip_answer[slot] != 0)
        return;
    if (require_cond_experts != 0 && cond_probe_mask != 0u && slot < OPENCAST_MAX_PLUGIN_SLOTS &&
        !ocast_cond_latch_ok_dev(slot_cond_latch ? slot_cond_latch[slot] : 0u,
                                 cond_probe_mask, cond_mode_and))
        return;
    const int route = ((phase == 2 || phase == 3) && has_think_router != 0 &&
                       slot < OPENCAST_MAX_PLUGIN_SLOTS && slot_think_route != nullptr)
                          ? slot_think_route[slot]
                          : seq_route[slot];
    if (route < 0 || route >= n_routes) return;
    const int expert = rmap[route * 3 + (phase - 2)];
    if (expert < 0 || expert >= n_experts) return;
    if ((phase == 2 || phase == 3) && expert == 0 && rmap[route * 3 + 2] != 0 &&
        unstarve_thresh > 0.0f && slot < OPENCAST_MAX_PLUGIN_SLOTS && slot_difficulty &&
        slot_difficulty[slot] >= unstarve_thresh)
        return;
    if (exp_guard_mask && slot_guard_flags && slot < OPENCAST_MAX_PLUGIN_SLOTS &&
        (exp_guard_mask[expert] & slot_guard_flags[slot]) != 0u)
        return;
    if (ecfg && ecfg[expert * 4 + 3] == 0.0f) return;

    int   expert2 = -1;
    float w1 = 1.0f, w2 = 0.0f;
    if (phase == 4 && slot < OPENCAST_MAX_PLUGIN_SLOTS && slot_blend_route2 && slot_blend_w2) {
        const int   r2 = slot_blend_route2[slot];
        const float bw = slot_blend_w2[slot];
        if (r2 >= 0 && r2 < n_routes && r2 != route && bw > 1e-4f && bw < 1.0f) {
            const int c2 = rmap[r2 * 3 + 2];
            const bool g2 = (c2 >= 0 && c2 < n_experts && exp_guard_mask && slot_guard_flags &&
                             (exp_guard_mask[c2] & slot_guard_flags[slot]) != 0u);
            if (!g2 && c2 >= 0 && c2 < n_experts && c2 != expert && (!ecfg || ecfg[c2 * 4 + 3] != 0.0f)) {
                expert2 = c2;
                w2      = bw;
                w1      = 1.0f - w2;
            }
        }
    }

    const float sc_eff = scale * ocast_row_ans_scale_dev(flag, phase) *
                         ocast_slot_ctx_ood_scale(slot, slot_pos, slot_ood_scale);
    const long s = (long)blockIdx.x;
    uint16_t* hp = h + r * hrow + s * n;

    __shared__ float s_red[3][kMaxWaves];
    __shared__ double s_red_f64[3][kMaxWaves];
    constexpr int kMaxReg = 16;
    if (n <= (long)kMaxReg * kThreads) {
        float hr[kMaxReg];
        int cnt = 0;
        for (long i = threadIdx.x; i < n; i += kThreads, ++cnt) hr[cnt] = bf2f(hp[i]);
        bool modified = false;
        hc_apply_expert_reg<kMaxReg>(hr, cnt, n, hc, s, expert, lr_rank, v, ecfg, lr_u, lr_v, lr_b,
                                     exp_rho, exp_sscale, sc_eff * w1, true, s_red, s_red_f64, &modified);
        if (expert2 >= 0) {
            hc_apply_expert_reg<kMaxReg>(hr, cnt, n, hc, s, expert2, lr_rank, v, ecfg, lr_u, lr_v, lr_b,
                                         exp_rho, exp_sscale, sc_eff * w2, false, s_red, s_red_f64, &modified);
        }
        if (modified) {
            cnt = 0;
            for (long i = threadIdx.x; i < n; i += kThreads, ++cnt) hp[i] = f2bf(hr[cnt]);
        }
    } else {
        hc_apply_expert_mem(hp, n, hc, s, expert, lr_rank, v, ecfg, lr_u, lr_v, lr_b,
                            exp_rho, exp_sscale, sc_eff * w1, true, s_red, s_red_f64);
        if (expert2 >= 0) {
            hc_apply_expert_mem(hp, n, hc, s, expert2, lr_rank, v, ecfg, lr_u, lr_v, lr_b,
                                exp_rho, exp_sscale, sc_eff * w2, false, s_red, s_red_f64);
        }
    }
}

__global__ __launch_bounds__(kThreads)
void ocast_token_gate_eval_kernel(const uint16_t* __restrict__ h,
                                  const float* __restrict__ gtbl,
                                  const float* __restrict__ gcfg,
                                  const int32_t* __restrict__ on,
                                  float* __restrict__ row_gates,
                                  float* __restrict__ row_fp,
                                  uint32_t* __restrict__ slot_cond_latch,
                                  const uint32_t* __restrict__ slot_guard_flags,
                                  const uint32_t* __restrict__ gate_guard_mask,
                                  const float* __restrict__ early_rtbl,
                                  float* __restrict__ slot_early_proj,
                                  int32_t* __restrict__ slot_has_early,
                                  long rows, long n, int hc, long hrow,
                                  int n_gates, long rgrow,
                                  int eval_mask, int raw_mode,
                                  int k_protos, int stream_mean_cos,
                                  int loop_pid_gate,
                                  uint32_t cond_probe_mask,
                                  uint32_t require_cond_gmask,
                                  int cond_mode_and,
                                  int has_early_router,
                                  int early_probe_gate,
                                  int early_dp) {
    const int g = (int)blockIdx.x;
    const long r = (long)blockIdx.y;
    if (g >= n_gates || r >= rows) return;
    if (((eval_mask >> g) & 1) == 0) return;

    const int32_t flag = on[r];
    const int phase = flag & 0xF;
    const int slot = (flag >> 8) & 0xFFF;
    const float* cfg = gcfg + (long)g * 5;
    const int pmask = (int)cfg[4];
    const bool is_cprobe = (((cond_probe_mask >> g) & 1u) != 0u) && (slot_cond_latch != nullptr);
    const bool is_eprobe = (has_early_router != 0) && (g == early_probe_gate) &&
                           (early_rtbl != nullptr) && (slot_early_proj != nullptr) &&
                           (slot_has_early != nullptr) &&
                           (early_dp >= 1 && early_dp <= OPENCAST_MLP_MAX_PROJ);
    const bool prefill_probe = (phase == 1) && (is_cprobe || is_eprobe) &&
                               (slot >= 0 && slot < OPENCAST_MAX_PLUGIN_SLOTS);

    if (prefill_probe) {
        __shared__ int s_superseded;
        if (threadIdx.x == 0) {
            row_gates[r * rgrow + g] = 0.0f;
            if (row_fp && g == loop_pid_gate && r < OPENCAST_MAX_ROW_FP) row_fp[r] = 0.0f;
            s_superseded = 0;
        }
        __syncthreads();
        for (long r2 = r + 1 + threadIdx.x; r2 < rows; r2 += kThreads) {
            const int32_t f2 = on[r2];
            if ((f2 & 0xF) == 1 && ((f2 >> 8) & 0xFFF) == slot) {
                atomicOr(&s_superseded, 1);
                break;
            }
        }
        __syncthreads();
        if (s_superseded) return;
        if (is_eprobe) {
            const long hn_e = (long)hc * n;
            const uint16_t* hpe = h + r * hrow;
            const float* emu = early_rtbl;
            const float* ep_mat = early_rtbl + hn_e;
            __shared__ float s_ered[kMaxWaves];
            float ess = 0.0f;
            for (long j = threadIdx.x; j < hn_e; j += kThreads) {
                const float ed = bf2f(hpe[j]) - emu[j];
                ess += ed * ed;
            }
            const float tot_ess = hc_red1(ess, s_ered);
            const float einv_n = rsqrtf(tot_ess + 1e-12f);
            for (int k = 0; k < early_dp; ++k) {
                const float* epk = ep_mat + (long)k * hn_e;
                float eacc = 0.0f;
                for (long j = threadIdx.x; j < hn_e; j += kThreads) {
                    eacc += ((bf2f(hpe[j]) - emu[j]) * einv_n) * epk[j];
                }
                const float etot = hc_red1(eacc, s_ered);
                if (threadIdx.x == 0) {
                    slot_early_proj[(long)slot * OPENCAST_MLP_MAX_PROJ + k] = etot;
                }
            }
            if (threadIdx.x == 0) {
                slot_has_early[slot] = 1;
            }
            if (!is_cprobe) return;
        }
    } else {
        if (phase < 2 || phase > 4) {
            if (threadIdx.x == 0) {
                row_gates[r * rgrow + g] = 0.0f;
                if (row_fp && g == loop_pid_gate && r < OPENCAST_MAX_ROW_FP) row_fp[r] = 0.0f;
            }
            return;
        }
        if (pmask <= 0 || ((pmask >> (phase - 2)) & 1) == 0) {
            if (threadIdx.x == 0) {
                row_gates[r * rgrow + g] = raw_mode ? -1.0f : 0.0f;
                if (row_fp && g == loop_pid_gate && r < OPENCAST_MAX_ROW_FP) row_fp[r] = 0.0f;
            }
            return;
        }
        if (slot >= 0 && slot < OPENCAST_MAX_PLUGIN_SLOTS) {
            if (((require_cond_gmask >> g) & 1u) != 0u && cond_probe_mask != 0u &&
                !ocast_cond_latch_ok_dev(slot_cond_latch ? slot_cond_latch[slot] : 0u,
                                         cond_probe_mask, cond_mode_and)) {
                if (threadIdx.x == 0) {
                    row_gates[r * rgrow + g] = 0.0f;
                    if (row_fp && g == loop_pid_gate && r < OPENCAST_MAX_ROW_FP) row_fp[r] = 0.0f;
                }
                return;
            }
            if (gate_guard_mask && slot_guard_flags && (gate_guard_mask[g] & slot_guard_flags[slot]) != 0u) {
                if (threadIdx.x == 0) {
                    row_gates[r * rgrow + g] = 0.0f;
                    if (row_fp && g == loop_pid_gate && r < OPENCAST_MAX_ROW_FP) row_fp[r] = 0.0f;
                }
                return;
            }
        }
    }

    const long hn = (long)hc * n;
    const uint16_t* hp = h + r * hrow;
    const float* mu = gtbl + (long)g * hn;
    __shared__ float s_red[3][kMaxWaves];

    float score = 0.0f;
    float s0_tot_h = 0.0f;
    if (stream_mean_cos != 0 || k_protos > 1) {
        float best_score = -1e30f;
        bool any_proto = false;
        for (int kp = 0; kp < k_protos; ++kp) {
            const float* ck = gtbl + (long)(n_gates + g * k_protos + kp) * hn;
            float sum_cos = 0.0f;
            int n_valid = 0;
            for (int s = 0; s < hc; ++s) {
                const uint16_t* hps = hp + (long)s * n;
                const float* mus = mu + (long)s * n;
                const float* cks = ck + (long)s * n;
                float ss_h = 0.0f, ss_c = 0.0f, dot_hc = 0.0f;
                for (long j = threadIdx.x; j < n; j += kThreads) {
                    const float d  = bf2f(hps[j]) - mus[j];
                    const float cv = cks[j];
                    ss_h   += d * d;
                    ss_c   += cv * cv;
                    dot_hc += d * cv;
                }
                float tot_h = 0.0f, tot_c = 0.0f, tot_dot = 0.0f;
                hc_red3(ss_h, ss_c, dot_hc, s_red, &tot_h, &tot_c, &tot_dot);
                if (threadIdx.x == 0 && kp == 0 && s == 0 && isfinite(tot_h) && tot_h > 0.0f) {
                    s0_tot_h = tot_h;
                }
                if (threadIdx.x == 0 && isfinite(tot_h) && isfinite(tot_c) && isfinite(tot_dot) &&
                    tot_h > 1e-12f && tot_c > 1e-12f) {
                    const float cs = fminf(1.0f, fmaxf(-1.0f,
                                           tot_dot * rsqrtf(tot_h) * rsqrtf(tot_c)));
                    if (isfinite(cs)) {
                        sum_cos += cs;
                        ++n_valid;
                    }
                }
            }
            if (threadIdx.x == 0 && n_valid > 0) {
                const float cos_k = sum_cos / (float)n_valid;
                if (!any_proto || cos_k > best_score) {
                    best_score = cos_k;
                    any_proto = true;
                }
            }
        }
        if (threadIdx.x == 0) score = any_proto ? best_score : 0.0f;
    } else {
        const float* c = gtbl + (long)(n_gates + g) * hn;
        float ss = 0.0f, dot = 0.0f;
        for (long j = threadIdx.x; j < hn; j += kThreads) {
            const float d = bf2f(hp[j]) - mu[j];
            ss  += d * d;
            dot += d * c[j];
        }
        float tot_ss = 0.0f, tot_dot = 0.0f, dummy = 0.0f;
        hc_red3(ss, dot, 0.0f, s_red, &tot_ss, &tot_dot, &dummy);
        if (threadIdx.x == 0) {
            score = tot_dot * rsqrtf(tot_ss + 1e-12f);
            if (isfinite(tot_ss) && tot_ss > 0.0f) s0_tot_h = tot_ss;
        }
    }

    if (threadIdx.x == 0) {
        const float tau_lo = cfg[0];
        const float tau_hi = cfg[1];
        const float gscale = cfg[2];
        const float gsign  = cfg[3];
        const float v      = gsign * score;
        if (prefill_probe) {
            const uint32_t bit = (1u << (uint32_t)g);
            if (v >= tau_lo) atomicOr(&slot_cond_latch[slot], bit);
            else             atomicAnd(&slot_cond_latch[slot], ~bit);
            return;
        }
        float e_t;
        if (tau_hi > tau_lo) {
            const float t = (v - tau_lo) / (tau_hi - tau_lo);
            e_t = fminf(fmaxf(t, 0.0f), 1.0f);
        } else {
            e_t = (v >= tau_lo) ? 1.0f : 0.0f;
        }
        const float ans_sc = ocast_row_ans_scale_dev(flag, phase);
        row_gates[r * rgrow + g] = raw_mode ? e_t : (e_t * gscale * ans_sc);
        if (row_fp && g == loop_pid_gate && r < OPENCAST_MAX_ROW_FP) {
            row_fp[r] = (phase == 2 || phase == 3)
                            ? (score * 1000.0f + 0.01f * sqrtf(fmaxf(0.0f, s0_tot_h)))
                            : 0.0f;
        }
    }
}

__global__ __launch_bounds__(1)
void ocast_token_gate_pid_kernel(float* __restrict__ row_gates,
                                 const float* __restrict__ pid_cfg,
                                 const float* __restrict__ gcfg,
                                 const int32_t* __restrict__ on,
                                 const int32_t* __restrict__ cu,
                                 const int32_t* __restrict__ num_accepted,
                                 float* __restrict__ pid_state,
                                 const float* __restrict__ slot_ood_scale,
                                 int32_t* __restrict__ slot_pos,
                                 int32_t* __restrict__ slot_proposed,
                                 const float* __restrict__ row_fp,
                                 float* __restrict__ slot_fp_ring,
                                 int32_t* __restrict__ slot_fp_len,
                                 int32_t* __restrict__ slot_fp_proposed,
                                 const int32_t* __restrict__ slot_route,
                                 const int32_t* __restrict__ slot_think_route,
                                 float* __restrict__ slot_true_pid,
                                 const float* __restrict__ route_te_cfg,
                                 const uint32_t* __restrict__ slot_cond_latch,
                                 const uint32_t* __restrict__ slot_guard_flags,
                                 const uint32_t* __restrict__ gate_guard_mask,
                                 const float* __restrict__ gate_ema_cfg,
                                 float* __restrict__ slot_ema_hist,
                                 const float* __restrict__ slot_difficulty,
                                 long rows, long rgrow, int n_seq,
                                 int n_gates, int max_slots, int pid_hist,
                                 int eval_mask, int primary_pid_gate, int loop_pid_gate,
                                 int has_route_te, int base_te_min, int base_te_max,
                                 int base_te_ramp, float base_te_thresh, float base_te_full,
                                 int has_think_router, int has_gate_ema,
                                 uint32_t cond_probe_mask, uint32_t require_cond_gmask,
                                 int cond_mode_and, float unstarve_thresh,
                                 int gate_offset, int prefill_mode) {
    const int g = (int)blockIdx.x + gate_offset;
    const int i = (int)blockIdx.y;
    if (g >= n_gates || i >= n_seq || ((eval_mask >> g) & 1) == 0) return;

    const int32_t row0 = cu[i], row1 = cu[i + 1];
    if (row0 < 0 || row0 >= row1 || row0 >= rows) return;
    const int32_t rend = (row1 < rows) ? row1 : (int32_t)rows;
    const int32_t f0 = on[row0], fl = on[rend - 1];
    if ((f0 & 0xF) < 2 && (fl & 0xF) < 2) return;
    const int32_t active_flag = ((f0 & 0xF) >= 2) ? f0 : fl;
    if ((active_flag & 0xF) > 4) return;
    const int32_t slot = (active_flag >> 8) & 0xFFF;
    if (slot < 0 || slot >= max_slots) return;

    const int32_t n_acc = num_accepted ? num_accepted[i] : 1;
    int32_t prev_idx = n_acc - 1;
    if (prev_idx < 0) prev_idx = 0;
    if (prev_idx >= pid_hist) prev_idx = pid_hist - 1;

    const float kp = pid_cfg[g * 5 + 0], ki = pid_cfg[g * 5 + 1], kd = pid_cfg[g * 5 + 2];
    const float gamma = pid_cfg[g * 5 + 3], i_max = pid_cfg[g * 5 + 4];
    const float gscale = gcfg[g * 5 + 2];

    const bool valid_pslot    = (slot >= 0 && slot < OPENCAST_MAX_PLUGIN_SLOTS);
    const bool split_true_pid = (has_route_te != 0) && (route_te_cfg != nullptr) &&
                                valid_pslot && (g == loop_pid_gate) &&
                                (slot_true_pid != nullptr) && (pid_hist <= OPENCAST_PID_HIST_CAP);

    float* hist = pid_state + (((long)slot * n_gates + g) * pid_hist) * 2;
    float* true_hist = split_true_pid
                           ? (slot_true_pid + (long)slot * OPENCAST_PID_HIST_CAP * 2)
                           : hist;
    float I_prev = true_hist[prev_idx * 2 + 0];
    float e_prev = true_hist[prev_idx * 2 + 1];
    if (!isfinite(I_prev) || I_prev < 0.0f) I_prev = 0.0f;
    if (I_prev > i_max) I_prev = i_max;
    if (!isfinite(e_prev) || e_prev < 0.0f) e_prev = 0.0f;
    if (e_prev > 1.0f) e_prev = 1.0f;

    const int32_t q_len = rend - row0;
    const bool is_prefill_chunk = ((f0 & 0x20) != 0) || ((fl & 0x20) != 0) ||
                                  ((f0 & 0xF) < 2) || (q_len > pid_hist);

    const bool is_primary = valid_pslot && (slot_pos != nullptr) &&
                            (slot_proposed != nullptr) && (g == primary_pid_gate);
    int32_t cur_pos = (valid_pslot && slot_pos) ? slot_pos[slot] : 0;
    if (prefill_mode == 3) {
        if (!is_primary || !is_prefill_chunk) return;
        for (int32_t j = 0; j < q_len; ++j) {
            const int32_t flg = on[row0 + j];
            const int32_t ph = flg & 0xF;
            if (flg & 0x10) cur_pos = 0;
            if (ph >= 2 && ph <= 4) ++cur_pos;
        }
        slot_pos[slot]      = cur_pos;
        slot_proposed[slot] = 0;
        return;
    }
    if (is_primary && !is_prefill_chunk) {
        const int32_t prev_prop = slot_proposed[slot];
        if (prev_prop > 0) {
            const int32_t acc = (n_acc < 1) ? 1 : ((n_acc < prev_prop) ? n_acc : prev_prop);
            cur_pos += acc;
        }
    }

    const float ood_sc = (valid_pslot && slot_ood_scale && isfinite(slot_ood_scale[slot]) &&
                          slot_ood_scale[slot] > 0.0f)
                             ? slot_ood_scale[slot]
                             : 1.0f;

    const bool track_loop = valid_pslot && (g == loop_pid_gate) && (row_fp != nullptr) &&
                            (slot_fp_ring != nullptr) && (slot_fp_len != nullptr) &&
                            (slot_fp_proposed != nullptr);
    float* fp_ring = track_loop ? (slot_fp_ring + (long)slot * OPENCAST_LOOP_RING_LEN) : nullptr;
    int32_t fp_len = track_loop ? slot_fp_len[slot] : 0;
    if (track_loop && !is_prefill_chunk) {
        const int32_t prev_fp_prop = slot_fp_proposed[slot];
        if (prev_fp_prop > 0) {
            const int32_t acc = (n_acc < 1) ? 1 : ((n_acc < prev_fp_prop) ? n_acc : prev_fp_prop);
            const int32_t rejected = prev_fp_prop - acc;
            fp_len = (fp_len > rejected) ? (fp_len - rejected) : 0;
        }
    }
    const int32_t slot_rt = (valid_pslot && has_think_router != 0 && slot_think_route != nullptr)
                                ? slot_think_route[slot]
                                : ((valid_pslot && slot_route) ? slot_route[slot] : -1);
    const uint32_t cur_gf = (valid_pslot && slot_guard_flags) ? slot_guard_flags[slot] : 0u;
    const bool force_close = (cur_gf & OCAST_GUARD_FORCE_CLOSE_HINT) != 0u;
    bool gate_blocked = false;
    if (valid_pslot) {
        if (((require_cond_gmask >> g) & 1u) != 0u && cond_probe_mask != 0u &&
            !ocast_cond_latch_ok_dev(slot_cond_latch ? slot_cond_latch[slot] : 0u,
                                     cond_probe_mask, cond_mode_and)) {
            gate_blocked = true;
        }
        if (gate_guard_mask && (gate_guard_mask[g] & cur_gf) != 0u) {
            gate_blocked = true;
        }
    }

    const bool track_ema = (has_gate_ema != 0) && (gate_ema_cfg != nullptr) &&
                           (slot_ema_hist != nullptr) && valid_pslot &&
                           (pid_hist <= OPENCAST_PID_HIST_CAP);
    float* ema_hist = track_ema
                          ? (slot_ema_hist + (((long)slot * RAD_CONTROL_VECTOR_MAX_TOKEN_GATES + g) *
                                              OPENCAST_PID_HIST_CAP) * 2)
                          : nullptr;
    const float ema_a    = track_ema ? gate_ema_cfg[g * 4 + 0] : 0.0f;
    const bool  has_hyst = track_ema && (gate_ema_cfg[g * 4 + 1] >= 0.5f);
    const float tau_on   = track_ema ? gate_ema_cfg[g * 4 + 2] : 0.0f;
    const float tau_off  = track_ema ? gate_ema_cfg[g * 4 + 3] : 0.0f;
    float ema_prev   = track_ema ? ema_hist[prev_idx * 2 + 0] : 0.0f;
    int   latch_prev = (track_ema && ema_hist[prev_idx * 2 + 1] >= 0.5f) ? 1 : 0;
    if (!isfinite(ema_prev) || ema_prev < 0.0f) ema_prev = 0.0f;
    if (ema_prev > 1.0f) ema_prev = 1.0f;

    bool loop_detected = false;
    for (int32_t j = 0; j < q_len; ++j) {
        const int32_t r = row0 + j;
        const int32_t flg = on[r];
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
            const float fp = ((ph == 2 || ph == 3) && (long)r < OPENCAST_MAX_ROW_FP)
                                 ? row_fp[r]
                                 : (-1.0e9f - (float)(fp_len & 1023) * 100.0f);
            fp_ring[fp_len & (OPENCAST_LOOP_RING_LEN - 1)] = fp;
            ++fp_len;
            if ((ph == 2 || ph == 3) && !loop_detected && ocast_detect_fp_loop(fp_ring, fp_len)) {
                loop_detected = true;
            }
        }

        float* cell = row_gates + (long)r * rgrow + g;
        const float raw_e_in = *cell;
        if (ph < 2 || ph > 4 || raw_e_in < 0.0f) {
            *cell = 0.0f;
            if (!is_prefill_chunk && j < pid_hist) {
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
            if (!is_prefill_chunk && j < pid_hist) {
                ema_hist[j * 2 + 0] = ema_cur;
                ema_hist[j * 2 + 1] = (float)latch_cur;
            }
        }
        const float u_t = kp * e_t + ki * I_prev + kd * (e_t - e_prev);
        const float I_next = fminf(fmaxf(gamma * I_prev + e_t, 0.0f), i_max);
        const float ctx_sc = ocast_long_ctx_scale(row_pos) * ood_sc;
        const float alpha = gate_blocked
                                ? 0.0f
                                : (fminf(fmaxf(u_t, 0.0f), 1.0f) * gscale *
                                   ocast_row_ans_scale_dev(flg, ph) * ctx_sc);
        *cell = alpha;
        I_prev = I_next;
        e_prev = e_t;
        if (!is_prefill_chunk && j < pid_hist) {
            true_hist[j * 2 + 0] = I_next;
            true_hist[j * 2 + 1] = e_t;
            if (loop_detected && (ph == 2 || ph == 3)) {
                hist[j * 2 + 0] = fmaxf(i_max, 2.5f);
                hist[j * 2 + 1] = 2.5f;
            } else if (split_true_pid) {
                const int32_t t_think = track_loop ? fp_len : (row_pos + 1);
                const bool unstarve_hard = (valid_pslot && unstarve_thresh > 0.0f && slot_difficulty &&
                                            slot_difficulty[slot] >= unstarve_thresh);
                float I_out = I_next, e_out = e_t;
                ocast_map_route_think_exit_pid(
                    ph, t_think, u_t, I_next, e_t, kp, ki, slot_rt,
                    route_te_cfg, base_te_min, base_te_max, base_te_ramp,
                    base_te_thresh, base_te_full, force_close, unstarve_hard, &I_out, &e_out);
                hist[j * 2 + 0] = I_out;
                hist[j * 2 + 1] = e_out;
            } else if (force_close && g == loop_pid_gate && (ph == 2 || ph == 3)) {
                const int32_t t_think = track_loop ? fp_len : (row_pos + 1);
                if (t_think >= base_te_min) {
                    hist[j * 2 + 0] = fmaxf(i_max, 2.5f);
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
    if (is_primary && !(prefill_mode == 1 && is_prefill_chunk)) {
        slot_pos[slot]      = cur_pos;
        slot_proposed[slot] = is_prefill_chunk ? 0 : q_len;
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

__global__ __launch_bounds__(kThreads)
void ocast_cast_tgate_add_kernel(uint16_t* __restrict__ h,
                                 const float* __restrict__ v,
                                 const int32_t* __restrict__ on,
                                 const int32_t* __restrict__ seq_route,
                                 const int32_t* __restrict__ slot_think_route,
                                 const int32_t* __restrict__ rmap,
                                 const float* __restrict__ tv,
                                 const float* __restrict__ tv2,
                                 const float* __restrict__ row_gates,
                                 const float* __restrict__ ecfg,
                                 const float* __restrict__ gsteer,
                                 const float* __restrict__ lr_u,
                                 const float* __restrict__ lr_v,
                                 const float* __restrict__ lr_b,
                                 const float* __restrict__ exp_rho,
                                 const float* __restrict__ exp_sscale,
                                 const float* __restrict__ gate_rho,
                                 const float* __restrict__ gate_sscale,
                                 const int32_t* __restrict__ slot_pos,
                                 const float* __restrict__ slot_ood_scale,
                                 const int32_t* __restrict__ slot_skip_answer,
                                 const uint32_t* __restrict__ slot_cond_latch,
                                 const uint32_t* __restrict__ slot_guard_flags,
                                 const uint32_t* __restrict__ exp_guard_mask,
                                 const float* __restrict__ gate_inhibit,
                                 const int32_t* __restrict__ slot_blend_route2,
                                 const float* __restrict__ slot_blend_w2,
                                 const float* __restrict__ slot_difficulty,
                                 long rows, long n, int hc, long hrow,
                                 int n_routes, int n_experts, int max_slots,
                                 int n_gates, long rgrow, int lr_rank,
                                 float scale, float tscale, int gate_mask,
                                 int phase_allow_mask, int has_think_router,
                                 uint32_t cond_probe_mask, int require_cond_experts,
                                 int cond_mode_and, float unstarve_thresh) {
    const long r = blockIdx.y;
    if (r >= rows) return;

    int   expert  = -1;
    int   expert2 = -1;
    float w1 = 1.0f, w2 = 0.0f;
    float sc_eff = scale;
    if (scale != 0.0f && phase_allow_mask != 0) {
        const int32_t flag = on[r];
        const int phase = flag & 0xF;
        const int slot = (flag >> 8) & 0xFFF;
        const bool skip_row_ans = (phase == 4 && slot_skip_answer &&
                                   slot >= 0 && slot < OPENCAST_MAX_PLUGIN_SLOTS &&
                                   slot_skip_answer[slot] != 0);
        const bool cond_ok = (require_cond_experts == 0 || cond_probe_mask == 0u ||
                              slot < 0 || slot >= OPENCAST_MAX_PLUGIN_SLOTS ||
                              ocast_cond_latch_ok_dev(slot_cond_latch ? slot_cond_latch[slot] : 0u,
                                                      cond_probe_mask, cond_mode_and));
        if (!skip_row_ans && cond_ok && phase >= 2 && phase <= 4 &&
            ((phase_allow_mask >> (phase - 2)) & 1) != 0 &&
            slot >= 0 && slot < max_slots) {
            const int route = ((phase == 2 || phase == 3) && has_think_router != 0 &&
                               slot < OPENCAST_MAX_PLUGIN_SLOTS && slot_think_route != nullptr)
                                  ? slot_think_route[slot]
                                  : seq_route[slot];
            if (route >= 0 && route < n_routes) {
                const int cand = rmap[route * 3 + (phase - 2)];
                const bool skip_ao = ((phase == 2 || phase == 3) && cand == 0 && rmap[route * 3 + 2] != 0 &&
                                      unstarve_thresh > 0.0f && slot < OPENCAST_MAX_PLUGIN_SLOTS &&
                                      slot_difficulty && slot_difficulty[slot] >= unstarve_thresh);
                const bool exp_guarded = (cand >= 0 && cand < n_experts &&
                                          exp_guard_mask && slot_guard_flags &&
                                          slot < OPENCAST_MAX_PLUGIN_SLOTS &&
                                          (exp_guard_mask[cand] & slot_guard_flags[slot]) != 0u);
                if (!skip_ao && !exp_guarded && cand >= 0 && cand < n_experts && (!ecfg || ecfg[cand * 4 + 3] != 0.0f)) {
                    expert = cand;
                    sc_eff = scale * ocast_row_ans_scale_dev(flag, phase) *
                             ocast_slot_ctx_ood_scale(slot, slot_pos, slot_ood_scale);
                    if (phase == 4 && slot < OPENCAST_MAX_PLUGIN_SLOTS && slot_blend_route2 && slot_blend_w2) {
                        const int   r2 = slot_blend_route2[slot];
                        const float bw = slot_blend_w2[slot];
                        if (r2 >= 0 && r2 < n_routes && r2 != route && bw > 1e-4f && bw < 1.0f) {
                            const int c2 = rmap[r2 * 3 + 2];
                            const bool g2 = (c2 >= 0 && c2 < n_experts && exp_guard_mask && slot_guard_flags &&
                                             (exp_guard_mask[c2] & slot_guard_flags[slot]) != 0u);
                            if (!g2 && c2 >= 0 && c2 < n_experts && c2 != expert && (!ecfg || ecfg[c2 * 4 + 3] != 0.0f)) {
                                expert2 = c2;
                                w2      = bw;
                                w1      = 1.0f - w2;
                            }
                        }
                    }
                }
            }
        }
    }

    float alpha[RAD_CONTROL_VECTOR_MAX_TOKEN_GATES];
    bool any_tg = false;
    if (tscale != 0.0f) {
        const float* rg = row_gates + r * rgrow;
        for (int g = 0; g < n_gates; ++g) {
            const bool active = (((gate_mask >> g) & 1) != 0) && (!gsteer || gsteer[g * 4 + 0] != 0.0f);
            float ag = active ? rg[g] : 0.0f;
            if (ag != 0.0f && gate_inhibit != nullptr) {
                float inh = 1.0f;
                for (int src = 0; src < n_gates; ++src) {
                    if (src == g) continue;
                    const float w = gate_inhibit[src * n_gates + g];
                    if (w > 0.0f) {
                        const float r_src = fmaxf(0.0f, rg[src]);
                        inh *= fmaxf(0.0f, 1.0f - fminf(1.0f, w * r_src));
                    }
                }
                ag *= inh;
            }
            alpha[g] = ag;
            if (ag != 0.0f) any_tg = true;
        }
    }
    if (expert < 0 && !any_tg) return;

    const long s = (long)blockIdx.x;
    uint16_t* hp = h + r * hrow + s * n;
    __shared__ float s_red[3][kMaxWaves];
    __shared__ double s_red_f64[3][kMaxWaves];
    constexpr int kMaxReg = 16;

    if (n <= (long)kMaxReg * kThreads) {
        float hr[kMaxReg];
        int cnt = 0;
        for (long i = threadIdx.x; i < n; i += kThreads, ++cnt) hr[cnt] = bf2f(hp[i]);
        bool modified = false;
        if (expert >= 0) {
            hc_apply_expert_reg<kMaxReg>(hr, cnt, n, hc, s, expert, lr_rank, v, ecfg, lr_u, lr_v, lr_b,
                                         exp_rho, exp_sscale, sc_eff * w1, true, s_red, s_red_f64, &modified);
            if (expert2 >= 0) {
                hc_apply_expert_reg<kMaxReg>(hr, cnt, n, hc, s, expert2, lr_rank, v, ecfg, lr_u, lr_v, lr_b,
                                             exp_rho, exp_sscale, sc_eff * w2, false, s_red, s_red_f64, &modified);
            }
        }
        if (any_tg) {
            for (int g = 0; g < n_gates; ++g) {
                if (alpha[g] == 0.0f) continue;
                const int mode     = gsteer ? (int)gsteer[g * 4 + 1] : 0;
                const float target = gsteer ? gsteer[g * 4 + 2] : 0.0f;
                const int is_cos   = gsteer ? (int)gsteer[g * 4 + 3] : 0;
                const float* vg    = tv + ((long)g * hc + s) * n;
                const float rho_s  = gate_rho    ? gate_rho[(long)g * hc + s]    : 1.0f;
                const float ss_s   = gate_sscale ? gate_sscale[(long)g * hc + s] : 1.0f;
                if (mode == 5) {
                    const float* u_ptrs[2] = { vg, tv2 ? (tv2 + ((long)g * hc + s) * n) : nullptr };
                    const int r_cnt = (u_ptrs[1] != nullptr) ? 2 : 1;
                    hc_steer_subspace_reg<kMaxReg>(hr, cnt, u_ptrs, r_cnt, tscale * alpha[g],
                                                   target, is_cos, s_red_f64, &modified, rho_s, ss_s);
                } else {
                    hc_steer_reg<kMaxReg>(hr, cnt, vg, tscale * alpha[g], mode, target, is_cos,
                                          s_red, s_red_f64, &modified, rho_s, ss_s);
                }
            }
        }
        if (modified) {
            cnt = 0;
            for (long i = threadIdx.x; i < n; i += kThreads, ++cnt) hp[i] = f2bf(hr[cnt]);
        }
    } else {
        if (expert >= 0) {
            hc_apply_expert_mem(hp, n, hc, s, expert, lr_rank, v, ecfg, lr_u, lr_v, lr_b,
                                exp_rho, exp_sscale, sc_eff * w1, true, s_red, s_red_f64);
            if (expert2 >= 0) {
                hc_apply_expert_mem(hp, n, hc, s, expert2, lr_rank, v, ecfg, lr_u, lr_v, lr_b,
                                    exp_rho, exp_sscale, sc_eff * w2, false, s_red, s_red_f64);
            }
        }
        if (any_tg) {
            for (int g = 0; g < n_gates; ++g) {
                if (alpha[g] == 0.0f) continue;
                const int mode     = gsteer ? (int)gsteer[g * 4 + 1] : 0;
                const float target = gsteer ? gsteer[g * 4 + 2] : 0.0f;
                const int is_cos   = gsteer ? (int)gsteer[g * 4 + 3] : 0;
                const float* vg    = tv + ((long)g * hc + s) * n;
                const float rho_s  = gate_rho    ? gate_rho[(long)g * hc + s]    : 1.0f;
                const float ss_s   = gate_sscale ? gate_sscale[(long)g * hc + s] : 1.0f;
                if (mode == 5) {
                    const float* u_ptrs[2] = { vg, tv2 ? (tv2 + ((long)g * hc + s) * n) : nullptr };
                    const int r_cnt = (u_ptrs[1] != nullptr) ? 2 : 1;
                    hc_steer_subspace_mem(hp, n, u_ptrs, r_cnt, tscale * alpha[g],
                                          target, is_cos, s_red_f64, rho_s, ss_s);
                } else {
                    hc_steer_mem(hp, n, vg, tscale * alpha[g], mode, target, is_cos, s_red, s_red_f64,
                                 rho_s, ss_s);
                }
            }
        }
    }
}

struct ThinkExitBiasBatch {
    int32_t row[kThinkExitBiasChunk];
    int32_t col[kThinkExitBiasChunk];
    float   boost[kThinkExitBiasChunk];
};

__global__ __launch_bounds__(kThinkExitBiasChunk)
void ocast_think_exit_bias_kernel(float* __restrict__ logits,
                                  int64_t width,
                                  ThinkExitBiasBatch batch,
                                  int32_t count) {
    const int i = (int)threadIdx.x;
    if (i >= count) return;
    const int32_t row = batch.row[i];
    const int32_t col = batch.col[i];
    const float   b   = batch.boost[i];
    if (row < 0 || col < 0 || (int64_t)col >= width || !isfinite(b) || b == 0.0f) return;
    const int64_t idx = (int64_t)row * width + (int64_t)col;
    const float v = logits[idx];
    if (isfinite(v)) atomicAdd(&logits[idx], b);
}

/* ================================================================ Host RadArgs helpers */

static const RadTensor* opt_t(const RadArgs* a, int idx) {
    if (!a || idx < 0 || idx >= a->n_t || !a->t || !a->t[idx].data) return nullptr;
    return &a->t[idx];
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

static int64_t rows_of(const RadTensor* t, int64_t row_elems) {
    if (!t || row_elems <= 0) return 0;
    const int64_t n = rad_tensor_numel(t);
    return (n > 0 && (n % row_elems) == 0) ? (n / row_elems) : 0;
}

static int64_t row_pitch(const RadTensor* t, int64_t row_elems) {
    if (!t || t->rank == 0) return row_elems;
    if (t->rank == 2 && t->shape[1] == row_elems && t->stride[1] == 1 && t->stride[0] >= row_elems)
        return t->stride[0];
    return row_elems;
}

static const ocast::LayerBoundView* resolve_hip_cast_layer_view(const ocast::BoundOpInstance* bi,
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

static const ocast::LayerBoundView* resolve_hip_tgate_layer_view(const ocast::BoundOpInstance* bi,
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

/* ================================================================ 3b. Token-gate add (standalone) */

__global__ void __launch_bounds__(kThreads)
ocast_token_gate_add_kernel(uint16_t* __restrict__ h,
                            const float* __restrict__ tv,
                            const float* __restrict__ tv2,
                            const float* __restrict__ row_gates,
                            const float* __restrict__ gsteer,
                            const float* __restrict__ gate_rho,
                            const float* __restrict__ gate_sscale,
                            const float* __restrict__ gate_inhibit,
                            long rows, long n, int hc, long hrow,
                            int n_gates, long rgrow,
                            float tscale, int gate_mask) {
    const int s = (int)blockIdx.x;
    const long row = (long)blockIdx.y;
    if (s >= hc || row >= rows) return;

    __shared__ float s_red[3][kMaxWaves];
    __shared__ double s_red_f64[3][kMaxWaves];
    uint16_t* hp = h + row * hrow + (long)s * n;
    const float* rg = row_gates + row * rgrow;
    const long hn = (long)hc * n;

    constexpr int kMaxReg = 16;
    if (n <= (long)kMaxReg * kThreads) {
        float hr[kMaxReg];
        int cnt = 0;
        bool loaded = false;
        bool modified = false;
        for (int g = 0; g < n_gates; ++g) {
            if (gate_mask >= 0 && ((gate_mask & (1 << g)) == 0)) continue;
            if (gsteer && gsteer[g * 4 + 0] == 0.0f) continue;
            float inh = 1.0f;
            if (gate_inhibit != nullptr) {
                for (int src = 0; src < n_gates; ++src) {
                    if (src == g) continue;
                    const float w = gate_inhibit[src * n_gates + g];
                    if (w > 0.0f) {
                        const float r_src = fmaxf(0.0f, rg[src]);
                        inh *= fmaxf(0.0f, 1.0f - fminf(1.0f, w * r_src));
                    }
                }
            }
            const float eff = rg[g] * inh * tscale;
            if (!isfinite(eff) || fabsf(eff) <= 1e-7f) continue;
            if (!loaded) {
                cnt = 0;
                for (long i = threadIdx.x; i < n; i += kThreads, ++cnt) hr[cnt] = bf2f(hp[i]);
                loaded = true;
            }
            const float* vg = tv + (long)g * hn + (long)s * n;
            const int gmode     = gsteer ? (int)gsteer[g * 4 + 1] : 0;
            const float gtarget = gsteer ? gsteer[g * 4 + 2] : 0.0f;
            const int is_cos    = gsteer ? (int)gsteer[g * 4 + 3] : 0;
            const float rho_s   = gate_rho    ? gate_rho[(long)g * hc + s]    : 1.0f;
            const float ss_s    = gate_sscale ? gate_sscale[(long)g * hc + s] : 1.0f;
            if (gmode == 5) {
                const float* u_ptrs[2] = { vg, tv2 ? (tv2 + (long)g * hn + (long)s * n) : nullptr };
                const int r_cnt = (u_ptrs[1] != nullptr) ? 2 : 1;
                hc_steer_subspace_reg<kMaxReg>(hr, cnt, u_ptrs, r_cnt, eff, gtarget, is_cos,
                                               s_red_f64, &modified, rho_s, ss_s);
            } else {
                hc_steer_reg<kMaxReg>(hr, cnt, vg, eff, gmode, gtarget, is_cos, s_red, s_red_f64,
                                      &modified, rho_s, ss_s);
            }
        }
        if (modified) {
            cnt = 0;
            for (long i = threadIdx.x; i < n; i += kThreads, ++cnt) hp[i] = f2bf(hr[cnt]);
        }
    } else {
        for (int g = 0; g < n_gates; ++g) {
            if (gate_mask >= 0 && ((gate_mask & (1 << g)) == 0)) continue;
            if (gsteer && gsteer[g * 4 + 0] == 0.0f) continue;
            float inh = 1.0f;
            if (gate_inhibit != nullptr) {
                for (int src = 0; src < n_gates; ++src) {
                    if (src == g) continue;
                    const float w = gate_inhibit[src * n_gates + g];
                    if (w > 0.0f) {
                        const float r_src = fmaxf(0.0f, rg[src]);
                        inh *= fmaxf(0.0f, 1.0f - fminf(1.0f, w * r_src));
                    }
                }
            }
            const float eff = rg[g] * inh * tscale;
            if (!isfinite(eff) || fabsf(eff) <= 1e-7f) continue;
            const float* vg = tv + (long)g * hn + (long)s * n;
            const int gmode     = gsteer ? (int)gsteer[g * 4 + 1] : 0;
            const float gtarget = gsteer ? gsteer[g * 4 + 2] : 0.0f;
            const int is_cos    = gsteer ? (int)gsteer[g * 4 + 3] : 0;
            const float rho_s   = gate_rho    ? gate_rho[(long)g * hc + s]    : 1.0f;
            const float ss_s    = gate_sscale ? gate_sscale[(long)g * hc + s] : 1.0f;
            if (gmode == 5) {
                const float* u_ptrs[2] = { vg, tv2 ? (tv2 + (long)g * hn + (long)s * n) : nullptr };
                const int r_cnt = (u_ptrs[1] != nullptr) ? 2 : 1;
                hc_steer_subspace_mem(hp, n, u_ptrs, r_cnt, eff, gtarget, is_cos,
                                      s_red_f64, rho_s, ss_s);
            } else {
                hc_steer_mem(hp, n, vg, eff, gmode, gtarget, is_cos, s_red, s_red_f64, rho_s, ss_s);
            }
        }
    }
}

/* ================================================================ Public C API */

extern "C" int ocast_hc_cast_route_hip(const RadArgs* a, RadStream stream) {
    const RadTensor* h           = opt_t(a, 0);
    const RadTensor* rtbl        = opt_t(a, 1);
    const RadTensor* on          = opt_t(a, 2);
    const RadTensor* seq_route   = opt_t(a, 3);
    const RadTensor* ood_basis   = opt_t(a, 4);
    const RadTensor* ood_inv_std  = opt_t(a, 5);
    const RadTensor* trace_out    = opt_t(a, 6);
    const RadTensor* think_rtbl_t = opt_t(a, 7);
    if (!h || !rtbl || !on || !seq_route) return RAD_E_INVAL;
    if (h->dtype != RAD_BF16 || rtbl->dtype != RAD_F32 ||
        on->dtype != RAD_I32 || seq_route->dtype != RAD_I32)
        return RAD_E_INVAL;
    if ((ood_basis && ood_basis->dtype != RAD_F32) ||
        (ood_inv_std && ood_inv_std->dtype != RAD_F32) ||
        (trace_out && trace_out->dtype != RAD_F32) ||
        (think_rtbl_t && think_rtbl_t->dtype != RAD_F32))
        return RAD_E_INVAL;

    const auto* bi = static_cast<const ocast::BoundOpInstance*>(a->instance);
    const int64_t n             = p_int(a, "n", 0);
    const int64_t hc            = p_int(a, "hc", 0);
    const int64_t n_routes_i64  = p_int(a, "n_routes", 0);
    const int64_t max_slots_i64 = p_int(a, "max_slots", 0);
    const float   min_margin    = (bi && bi->d_rtbl) ? bi->min_margin : (float)p_f64(a, "min_margin", 0.0);
    const int64_t ood_rank_i64  = (bi && bi->d_rtbl) ? (int64_t)bi->ood_rank : p_int(a, "ood_rank", 0);
    const float   ood_max       = (bi && bi->d_rtbl) ? bi->ood_max_dist : (float)p_f64(a, "ood_max_dist", -1.0);
    const int64_t ood_norm_i64  = p_int(a, "ood_norm", 1);
    const uint32_t param_gf     = (uint32_t)p_int(a, "guard_flags", 0);
    if (n <= 0 || hc < 1 || hc > std::numeric_limits<int>::max() ||
        n_routes_i64 < 1 || n_routes_i64 > 16 ||
        max_slots_i64 < 1 || max_slots_i64 > std::numeric_limits<int>::max() ||
        ood_rank_i64 < 0 || ood_rank_i64 > std::numeric_limits<int>::max())
        return RAD_E_INVAL;
    const int n_routes  = (int)n_routes_i64;
    const int max_slots = (int)max_slots_i64;
    const int ood_rank  = (int)ood_rank_i64;
    const int ood_norm  = (ood_norm_i64 != 0) ? 1 : 0;
    if (bi && (bi->d_rtbl || (bi->has_think_router && bi->d_think_rtbl) ||
               (bi->has_ml_router && bi->d_mlp_tbl)) &&
        bi->n_routes > 0 && n_routes != bi->n_routes)
        return RAD_E_SHAPE;

    int64_t hn = 0;
    if (!mul_i64_ok(hc, n, &hn)) return RAD_E_SHAPE;
    const int64_t rows = rows_of(h, hn);
    const int64_t hrow = row_pitch(h, hn);
    if (rows <= 0 || rad_tensor_numel(on) < rows || rad_tensor_numel(seq_route) < max_slots_i64)
        return RAD_E_STRIDE;
    int64_t rtbl_req = 0;
    if (!mul_i64_ok(1 + n_routes_i64, hn, &rtbl_req) || !add_i64_ok(rtbl_req, n_routes_i64, &rtbl_req))
        return RAD_E_SHAPE;
    if (!bi || !bi->d_rtbl) {
        if (rad_tensor_numel(rtbl) < rtbl_req) return RAD_E_STRIDE;
        if (ood_basis && ood_rank_i64 > 0) {
            int64_t ob_req = 0;
            if (!mul_i64_ok(ood_rank_i64, hn, &ob_req)) return RAD_E_SHAPE;
            if (rad_tensor_numel(ood_basis) < ob_req) return RAD_E_STRIDE;
        }
        if (ood_inv_std && rad_tensor_numel(ood_inv_std) < hn) return RAD_E_STRIDE;
    }
    if (trace_out) {
        int64_t tr_req = 0;
        if (!mul_i64_ok(max_slots_i64, 6, &tr_req)) return RAD_E_SHAPE;
        if (rad_tensor_numel(trace_out) < tr_req) return RAD_E_STRIDE;
    }
    if (think_rtbl_t && rad_tensor_numel(think_rtbl_t) < rtbl_req)
        return RAD_E_STRIDE;

    const float* d_rtbl  = (bi && bi->d_rtbl) ? bi->d_rtbl : (const float*)rtbl->data;
    const float* d_trtbl = (bi && bi->has_think_router && bi->d_think_rtbl)
                               ? bi->d_think_rtbl
                               : (think_rtbl_t ? (const float*)think_rtbl_t->data : nullptr);
    const float* d_ob    = (bi && bi->d_rtbl) ? bi->d_ood_basis
                                              : (ood_basis ? (const float*)ood_basis->data : nullptr);
    const float* d_ois   = (bi && bi->d_rtbl) ? bi->d_ood_inv_std
                                              : (ood_inv_std ? (const float*)ood_inv_std->data : nullptr);

    const float* d_mlpt  = (bi && bi->has_ml_router && bi->d_mlp_tbl) ? bi->d_mlp_tbl : nullptr;
    hipLaunchKernelGGL(ocast_cast_route_kernel, dim3((unsigned)rows), dim3(kThreads), 0,
                       (hipStream_t)stream,
                       (const uint16_t*)h->data, d_rtbl, d_trtbl, d_mlpt,
                       (const int32_t*)on->data, (int32_t*)seq_route->data,
                       d_ob, d_ois,
                       trace_out ? (float*)trace_out->data : nullptr,
                       bi ? bi->d_slot_ood_scale : nullptr,
                       bi ? bi->d_slot_route : nullptr,
                       bi ? bi->d_slot_think_route : nullptr,
                       bi ? bi->d_slot_skip_answer : nullptr,
                       bi ? bi->d_slot_guard_flags : nullptr,
                       bi ? bi->d_slot_blend_route2 : nullptr,
                       bi ? bi->d_slot_blend_w2 : nullptr,
                       bi ? bi->d_slot_difficulty : nullptr,
                       bi ? bi->d_slot_early_proj : nullptr,
                       bi ? bi->d_slot_has_early : nullptr,
                       param_gf,
                       bi ? bi->d_telem : nullptr,
                       a ? a->rank : 0,
                       (long)rows, (long)n, (int)hc, (long)hrow,
                       n_routes, max_slots, min_margin, ood_rank, ood_max, ood_norm,
                       bi ? bi->mlp_d_proj : 0,
                       bi ? bi->mlp_d_hid : 0,
                       bi ? bi->mlp_ctx_samples : OPENCAST_MLP_MAX_CTX,
                       bi ? bi->mlp_has_val_head : 0,
                       bi ? bi->mlp_soft_topk : 1,
                       bi ? bi->mlp_has_min_active : 0,
                       bi ? bi->has_early_router : 0,
                       bi ? bi->mlp_scale : 1.0f,
                       bi ? bi->mlp_soft_temp : 1.0f,
                       bi ? bi->mlp_soft_min_prob : 0.22f,
                       bi ? bi->mlp_min_active_score : 0.0f,
                       bi ? bi->mlp_unstarve_thresh : 0.0f);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int ocast_hc_cast_add_hip(const RadArgs* a, RadStream stream) {
    const RadTensor* h         = opt_t(a, 0);
    const RadTensor* v         = opt_t(a, 1);
    const RadTensor* on        = opt_t(a, 2);
    const RadTensor* seq_route = opt_t(a, 3);
    const RadTensor* rmap      = opt_t(a, 4);
    const RadTensor* ecfg      = opt_t(a, 5);
    const RadTensor* lr_u       = opt_t(a, 6);
    const RadTensor* lr_v       = opt_t(a, 7);
    const RadTensor* lr_b       = opt_t(a, 8);
    const RadTensor* exp_rho_t  = opt_t(a, 9);
    const RadTensor* exp_ss_t   = opt_t(a, 10);
    if (!h || !v || !on || !seq_route || !rmap) return RAD_E_INVAL;
    if (h->dtype != RAD_BF16 || v->dtype != RAD_F32 ||
        on->dtype != RAD_I32 || seq_route->dtype != RAD_I32 || rmap->dtype != RAD_I32)
        return RAD_E_INVAL;
    if ((ecfg && ecfg->dtype != RAD_F32) || (lr_u && lr_u->dtype != RAD_F32) ||
        (lr_v && lr_v->dtype != RAD_F32) || (lr_b && lr_b->dtype != RAD_F32) ||
        (exp_rho_t && exp_rho_t->dtype != RAD_F32) || (exp_ss_t && exp_ss_t->dtype != RAD_F32))
        return RAD_E_INVAL;

    const auto* bi = static_cast<const ocast::BoundOpInstance*>(a->instance);
    int phase_allow = 7;
    if (bi) {
        if (bi->skip_think)  phase_allow &= ~3;
        if (bi->skip_answer) phase_allow &= ~4;
    }
    if (phase_allow == 0) return RAD_OK;

    const int64_t n             = p_int(a, "n", 0);
    const int64_t hc            = p_int(a, "hc", 0);
    const int64_t n_routes_i64  = p_int(a, "n_routes", 0);
    const int64_t n_experts_i64 = p_int(a, "n_experts", 0);
    const int64_t max_slots_i64 = p_int(a, "max_slots", 0);
    const auto*   lv            = resolve_hip_cast_layer_view(bi, a, v->data, rmap->data);
    const bool    lv_has_cast   = (lv && lv->d_v != nullptr);
    const bool    bi_has_cast   = (bi && bi->d_v != nullptr);
    const int64_t lr_rank_i64   = (lv_has_cast || bi_has_cast) ? (int64_t)bi->lr_rank : p_int(a, "lr_rank", 0);
    float         scale         = (float)p_f64(a, "scale", 1.0);
    if (bi) {
        scale *= bi->alpha_scale;
    }
    if (n <= 0 || hc < 1 || hc > std::numeric_limits<int>::max() ||
        n_routes_i64 < 1 || n_routes_i64 > 16 ||
        n_experts_i64 < 1 || n_experts_i64 > 16 ||
        max_slots_i64 < 1 || max_slots_i64 > std::numeric_limits<int>::max() ||
        lr_rank_i64 < 0 || lr_rank_i64 > kCastLowRankMax)
        return RAD_E_INVAL;
    const int n_routes  = (int)n_routes_i64;
    const int n_experts = (int)n_experts_i64;
    const int max_slots = (int)max_slots_i64;
    const int lr_rank   = (int)lr_rank_i64;
    if (bi && (lv_has_cast || bi_has_cast || bi->d_exp_rho || bi->d_exp_sscale || bi->d_exp_guard_mask)) {
        if (bi->n_experts > 0 && n_experts > bi->n_experts) return RAD_E_SHAPE;
        if (bi->n_routes > 0 && n_routes > bi->n_routes) return RAD_E_SHAPE;
    }

    int64_t hn = 0, v_req = 0, er_req = 0;
    if (!mul_i64_ok(hc, n, &hn) ||
        !mul_i64_ok(n_experts_i64, hn, &v_req) ||
        !mul_i64_ok(n_experts_i64, hc, &er_req))
        return RAD_E_SHAPE;
    const int64_t rows = rows_of(h, hn);
    const int64_t hrow = row_pitch(h, hn);
    if (rows <= 0 || rad_tensor_numel(on) < rows || rad_tensor_numel(seq_route) < max_slots_i64 ||
        rad_tensor_numel(rmap) < n_routes_i64 * 3)
        return RAD_E_STRIDE;
    if (!lv_has_cast && !bi_has_cast) {
        if (rad_tensor_numel(v) < v_req) return RAD_E_STRIDE;
        if (ecfg && rad_tensor_numel(ecfg) < n_experts_i64 * 4) return RAD_E_STRIDE;
        if (lr_rank > 0 && (lr_u || lr_v || lr_b)) {
            int64_t lrb = 0, lruv = 0;
            if (!mul_i64_ok(n_experts_i64, hc, &lrb) ||
                !mul_i64_ok(lrb, lr_rank_i64, &lrb) ||
                !mul_i64_ok(lrb, n, &lruv))
                return RAD_E_SHAPE;
            if (lr_u && rad_tensor_numel(lr_u) < lruv) return RAD_E_STRIDE;
            if (lr_v && rad_tensor_numel(lr_v) < lruv) return RAD_E_STRIDE;
            if (lr_b && rad_tensor_numel(lr_b) < lrb)  return RAD_E_STRIDE;
        }
    }
    if ((!bi || !bi->d_exp_rho) && exp_rho_t && rad_tensor_numel(exp_rho_t) < er_req)
        return RAD_E_STRIDE;
    if ((!bi || !bi->d_exp_sscale) && exp_ss_t && rad_tensor_numel(exp_ss_t) < er_req)
        return RAD_E_STRIDE;

    const float* d_v      = lv_has_cast ? lv->d_v    : (bi_has_cast ? bi->d_v    : (const float*)v->data);
    const float* d_ecfg   = lv_has_cast ? lv->d_ecfg : (bi_has_cast ? bi->d_ecfg : (ecfg ? (const float*)ecfg->data : nullptr));
    const float* d_lru    = lv_has_cast ? lv->d_lr_u : (bi_has_cast ? bi->d_lr_u : (lr_u ? (const float*)lr_u->data : nullptr));
    const float* d_lrv    = lv_has_cast ? lv->d_lr_v : (bi_has_cast ? bi->d_lr_v : (lr_v ? (const float*)lr_v->data : nullptr));
    const float* d_lrb    = lv_has_cast ? lv->d_lr_b : (bi_has_cast ? bi->d_lr_b : (lr_b ? (const float*)lr_b->data : nullptr));
    const float* d_erho   = lv_has_cast ? lv->d_exp_rho : ((bi && bi->d_exp_rho) ? bi->d_exp_rho : (exp_rho_t ? (const float*)exp_rho_t->data : nullptr));
    const float* d_ess    = lv_has_cast ? lv->d_exp_sscale : ((bi && bi->d_exp_sscale) ? bi->d_exp_sscale : (exp_ss_t ? (const float*)exp_ss_t->data : nullptr));

    hipLaunchKernelGGL(ocast_cast_add_kernel, dim3((unsigned)hc, (unsigned)rows), dim3(kThreads),
                       0, (hipStream_t)stream,
                       (uint16_t*)h->data, d_v,
                       (const int32_t*)on->data, (const int32_t*)seq_route->data,
                       bi ? bi->d_slot_think_route : nullptr,
                       (const int32_t*)rmap->data, d_ecfg, d_lru, d_lrv, d_lrb,
                       d_erho, d_ess,
                       bi ? bi->d_slot_pos : nullptr,
                       bi ? bi->d_slot_ood_scale : nullptr,
                       bi ? bi->d_slot_skip_answer : nullptr,
                       bi ? bi->d_slot_cond_latch : nullptr,
                       bi ? bi->d_slot_guard_flags : nullptr,
                       bi ? bi->d_exp_guard_mask : nullptr,
                       bi ? bi->d_slot_blend_route2 : nullptr,
                       bi ? bi->d_slot_blend_w2 : nullptr,
                       bi ? bi->d_slot_difficulty : nullptr,
                       (long)rows, (long)n, (int)hc, (long)hrow,
                       n_routes, n_experts, max_slots, lr_rank, scale, phase_allow,
                       bi ? bi->has_think_router : 0,
                       bi ? bi->cond_probe_mask : 0u,
                       bi ? bi->require_cond_experts : 0,
                       bi ? bi->cond_mode_and : 0,
                       bi ? bi->mlp_unstarve_thresh : 0.0f);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int ocast_hc_token_gate_eval_hip(const RadArgs* a, RadStream stream) {
    const RadTensor* h         = opt_t(a, 0);
    const RadTensor* gtbl      = opt_t(a, 1);
    const RadTensor* gcfg      = opt_t(a, 2);
    const RadTensor* on        = opt_t(a, 3);
    const RadTensor* row_gates = opt_t(a, 4);
    if (!h || !gtbl || !gcfg || !on || !row_gates) return RAD_E_INVAL;
    if (h->dtype != RAD_BF16 || gtbl->dtype != RAD_F32 ||
        gcfg->dtype != RAD_F32 || on->dtype != RAD_I32 || row_gates->dtype != RAD_F32)
        return RAD_E_INVAL;

    const auto* bi = static_cast<const ocast::BoundOpInstance*>(a->instance);
    const int64_t n                   = p_int(a, "n", 0);
    const int64_t hc                  = p_int(a, "hc", 0);
    const int64_t n_gates_i64         = p_int(a, "n_gates", 0);
    const int64_t eval_mask_i64       = p_int(a, "eval_mask", -1);
    const int64_t raw_mode_i64        = p_int(a, "raw_mode", 0);
    const int64_t k_protos_i64        = (bi && bi->d_gtbl) ? (int64_t)bi->k_protos : p_int(a, "k_protos", 1);
    const int64_t stream_mean_cos_i64 = (bi && bi->d_gtbl) ? (int64_t)bi->stream_mean_cos : p_int(a, "stream_mean_cos", 0);
    if (n <= 0 || hc < 1 || hc > std::numeric_limits<int>::max() ||
        n_gates_i64 < 1 || n_gates_i64 > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES ||
        k_protos_i64 < 1 || k_protos_i64 > kMaxProtos ||
        !mask_i64_ok(eval_mask_i64))
        return RAD_E_INVAL;
    const int n_gates         = (int)n_gates_i64;
    const int eval_mask       = (int)(uint32_t)eval_mask_i64;
    const int raw_mode        = (raw_mode_i64 != 0) ? 1 : 0;
    const int k_protos        = (int)k_protos_i64;
    const int stream_mean_cos = (stream_mean_cos_i64 != 0) ? 1 : 0;
    if (bi && bi->n_gates > 0) {
        if (bi->d_gtbl && n_gates != bi->n_gates) return RAD_E_SHAPE;
        if ((bi->d_gcfg || bi->d_gate_guard_mask) && n_gates > bi->n_gates)
            return RAD_E_SHAPE;
    }

    int64_t hn = 0, rg_req = 0;
    if (!mul_i64_ok(hc, n, &hn)) return RAD_E_SHAPE;
    const int64_t rows  = rows_of(h, hn);
    const int64_t hrow  = row_pitch(h, hn);
    const int64_t rgrow = row_pitch(row_gates, n_gates_i64);
    if (rows <= 0 || !mul_i64_ok(rows, n_gates_i64, &rg_req)) return RAD_E_SHAPE;
    if (rad_tensor_numel(on) < rows || rad_tensor_numel(row_gates) < rg_req)
        return RAD_E_STRIDE;
    if (!bi || !bi->d_gtbl) {
        int64_t gtbl_req = 0;
        if (!mul_i64_ok((1 + k_protos_i64) * n_gates_i64, hn, &gtbl_req))
            return RAD_E_SHAPE;
        if (rad_tensor_numel(gtbl) < gtbl_req)
            return RAD_E_STRIDE;
    }
    if (!bi || !bi->d_gcfg) {
        if (rad_tensor_numel(gcfg) < n_gates_i64 * 5)
            return RAD_E_STRIDE;
    }

    if (bi && bi->layer_table) {
        bi->layer_table->calibrate_tgate_from_gcfg(gcfg->data, n_gates);
    }
    const float* d_gtbl = (bi && bi->d_gtbl) ? bi->d_gtbl : (const float*)gtbl->data;
    const float* d_gcfg = (bi && bi->d_gcfg) ? bi->d_gcfg : (const float*)gcfg->data;

    hipLaunchKernelGGL(ocast_token_gate_eval_kernel, dim3((unsigned)n_gates, (unsigned)rows),
                       dim3(kThreads), 0, (hipStream_t)stream,
                       (const uint16_t*)h->data, d_gtbl, d_gcfg,
                       (const int32_t*)on->data, (float*)row_gates->data,
                       bi ? bi->d_row_fp : nullptr,
                       bi ? bi->d_slot_cond_latch : nullptr,
                       bi ? bi->d_slot_guard_flags : nullptr,
                       bi ? bi->d_gate_guard_mask : nullptr,
                       bi ? bi->d_early_rtbl : nullptr,
                       bi ? bi->d_slot_early_proj : nullptr,
                       bi ? bi->d_slot_has_early : nullptr,
                       (long)rows, (long)n, (int)hc, (long)hrow, n_gates, (long)rgrow,
                       eval_mask, raw_mode, k_protos, stream_mean_cos,
                       bi ? bi->loop_pid_gate : 0,
                       bi ? bi->cond_probe_mask : 0u,
                       bi ? bi->require_cond_gmask : 0u,
                       bi ? bi->cond_mode_and : 0,
                       bi ? bi->has_early_router : 0,
                       bi ? bi->early_probe_gate : -1,
                       bi ? bi->mlp_d_proj : 0);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int ocast_hc_token_gate_pid_hip(const RadArgs* a, RadStream stream) {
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

    const auto*   bi            = static_cast<const ocast::BoundOpInstance*>(a->instance);
    const int64_t n_gates_i64   = p_int(a, "n_gates", 0);
    const int64_t max_slots_i64 = p_int(a, "max_slots", 0);
    const int64_t pid_hist_i64  = p_int(a, "pid_hist", 65);
    const int64_t eval_mask_i64 = p_int(a, "eval_mask", -1);
    if (n_gates_i64 < 1 || n_gates_i64 > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES ||
        max_slots_i64 < 1 || max_slots_i64 > std::numeric_limits<int>::max() ||
        pid_hist_i64 < 1 || pid_hist_i64 > std::numeric_limits<int>::max() ||
        !mask_i64_ok(eval_mask_i64))
        return RAD_E_INVAL;
    const int n_gates   = (int)n_gates_i64;
    const int max_slots = (int)max_slots_i64;
    const int pid_hist  = (int)pid_hist_i64;
    const int eval_mask = (int)(uint32_t)eval_mask_i64;
    if (bi && (bi->d_gcfg || bi->d_gate_ema_cfg || bi->d_gate_guard_mask) &&
        bi->n_gates > 0 && n_gates > bi->n_gates)
        return RAD_E_SHAPE;

    const int64_t rows  = rows_of(row_gates, n_gates_i64);
    const int64_t rgrow = row_pitch(row_gates, n_gates_i64);
    const int64_t cu_n  = rad_tensor_numel(cu);
    if (rows <= 0 || cu_n < 2) return RAD_E_STRIDE;
    if (cu_n - 1 > std::numeric_limits<int>::max()) return RAD_E_SHAPE;
    const int n_seq = (int)(cu_n - 1);
    int64_t pst_req = 0;
    if (!mul_i64_ok(max_slots_i64, n_gates_i64, &pst_req) ||
        !mul_i64_ok(pst_req, pid_hist_i64, &pst_req) ||
        !mul_i64_ok(pst_req, 2, &pst_req))
        return RAD_E_SHAPE;
    if (rad_tensor_numel(pid_cfg) < n_gates_i64 * 5 ||
        rad_tensor_numel(gcfg) < n_gates_i64 * 5 ||
        rad_tensor_numel(on) < rows ||
        (num_acc && rad_tensor_numel(num_acc) < cu_n - 1) ||
        rad_tensor_numel(pid_state) < pst_req)
        return RAD_E_STRIDE;

    const float* d_gcfg = (bi && bi->d_gcfg) ? bi->d_gcfg : (const float*)gcfg->data;
    const int primary_g = bi ? bi->primary_pid_gate : 0;
    auto launch_pid = [&](unsigned grid_x, int mask, int gate_offset, int prefill_mode) {
        hipLaunchKernelGGL(ocast_token_gate_pid_kernel, dim3(grid_x, (unsigned)n_seq),
                           dim3(1), 0, (hipStream_t)stream,
                           (float*)row_gates->data, (const float*)pid_cfg->data, d_gcfg,
                           (const int32_t*)on->data, (const int32_t*)cu->data,
                           num_acc ? (const int32_t*)num_acc->data : nullptr,
                           (float*)pid_state->data,
                           bi ? bi->d_slot_ood_scale : nullptr,
                           bi ? bi->d_slot_pos : nullptr,
                           bi ? bi->d_slot_proposed : nullptr,
                           bi ? bi->d_row_fp : nullptr,
                           bi ? bi->d_slot_fp_ring : nullptr,
                           bi ? bi->d_slot_fp_len : nullptr,
                           bi ? bi->d_slot_fp_proposed : nullptr,
                           bi ? bi->d_slot_route : nullptr,
                           bi ? bi->d_slot_think_route : nullptr,
                           bi ? bi->d_slot_true_pid : nullptr,
                           bi ? bi->d_route_te_cfg : nullptr,
                           bi ? bi->d_slot_cond_latch : nullptr,
                           bi ? bi->d_slot_guard_flags : nullptr,
                           bi ? bi->d_gate_guard_mask : nullptr,
                           bi ? bi->d_gate_ema_cfg : nullptr,
                           bi ? bi->d_slot_ema_hist : nullptr,
                           bi ? bi->d_slot_difficulty : nullptr,
                           (long)rows, (long)rgrow, n_seq,
                           n_gates, max_slots, pid_hist, mask,
                           primary_g,
                           bi ? bi->loop_pid_gate : 0,
                           bi ? bi->has_route_te : 0,
                           bi ? bi->base_te_min : 256,
                           bi ? bi->base_te_max : 0,
                           bi ? bi->base_te_ramp : 256,
                           bi ? bi->base_te_thresh : 1.35f,
                           bi ? bi->base_te_full : 1.40f,
                           bi ? bi->has_think_router : 0,
                           bi ? bi->has_gate_ema : 0,
                           bi ? bi->cond_probe_mask : 0u,
                           bi ? bi->require_cond_gmask : 0u,
                           bi ? bi->cond_mode_and : 0,
                           bi ? bi->mlp_unstarve_thresh : 0.0f,
                           gate_offset, prefill_mode);
        return hipGetLastError();
    };
    /* Run primary_pid_gate first in a separate kernel launch so same-call non-primary gates
     * observe the updated slot_pos for decode across a stream-ordered boundary. On prefill
     * chunks, defer primary slot_pos commit to a commit-only pass (prefill_mode=3) so every
     * non-primary gate observes the pre-chunk start_pos and computes identical per-row scaling. */
    const bool primary_active = (primary_g >= 0 && primary_g < n_gates && ((eval_mask >> primary_g) & 1) != 0);
    if (primary_active) {
        const int rem_mask = eval_mask & ~(1 << primary_g);
        const uint32_t valid_bits = (n_gates >= 32) ? 0xFFFFFFFFu : ((1u << n_gates) - 1u);
        const bool rem_active = (((uint32_t)rem_mask & valid_bits) != 0u);
        if (!rem_active) {
            return launch_pid(1u, (1 << primary_g), primary_g, 0) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
        }
        if (launch_pid(1u, (1 << primary_g), primary_g, 1) != hipSuccess) return RAD_E_DEVICE;
        if (launch_pid((unsigned)n_gates, rem_mask, 0, 2) != hipSuccess) return RAD_E_DEVICE;
        if (launch_pid(1u, (1 << primary_g), primary_g, 3) != hipSuccess) return RAD_E_DEVICE;
        return RAD_OK;
    }
    return launch_pid((unsigned)n_gates, eval_mask, 0, 0) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int ocast_hc_token_gate_add_hip(const RadArgs* a, RadStream stream) {
    const RadTensor* h          = opt_t(a, 0);
    const RadTensor* tv         = opt_t(a, 1);
    const RadTensor* row_gates  = opt_t(a, 2);
    const RadTensor* gsteer     = opt_t(a, 3);
    const RadTensor* gate_rho_t = opt_t(a, 4);
    const RadTensor* gate_ss_t  = opt_t(a, 5);
    if (!h || !tv || !row_gates) return RAD_E_INVAL;
    if (h->dtype != RAD_BF16 || tv->dtype != RAD_F32 || row_gates->dtype != RAD_F32)
        return RAD_E_INVAL;
    if ((gsteer && gsteer->dtype != RAD_F32) ||
        (gate_rho_t && gate_rho_t->dtype != RAD_F32) || (gate_ss_t && gate_ss_t->dtype != RAD_F32))
        return RAD_E_INVAL;

    const auto* bi = static_cast<const ocast::BoundOpInstance*>(a->instance);
    const int64_t n             = p_int(a, "n", 0);
    const int64_t hc            = p_int(a, "hc", 0);
    const int64_t n_gates_i64   = p_int(a, "n_gates", 0);
    const int64_t gate_mask_i64 = p_int(a, "gate_mask", -1);
    float         scale         = (float)p_f64(a, "scale", 1.0);
    if (bi) {
        scale *= bi->alpha_scale;
    }
    if (n <= 0 || hc < 1 || hc > std::numeric_limits<int>::max() ||
        n_gates_i64 < 1 || n_gates_i64 > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES ||
        !mask_i64_ok(gate_mask_i64))
        return RAD_E_INVAL;
    const int n_gates   = (int)n_gates_i64;
    const int gate_mask = (int)(uint32_t)gate_mask_i64;

    const auto* lv = resolve_hip_tgate_layer_view(bi, a, tv->data);
    const bool lv_has_tg = (lv && lv->d_tv != nullptr);
    const bool bi_has_tg = (bi && bi->d_tv != nullptr);
    if (bi && (lv_has_tg || bi_has_tg || bi->d_gate_rho || bi->d_gate_sscale || bi->d_gate_inhibit)) {
        if (bi->d_gate_inhibit && bi->n_gates > 0 && n_gates != bi->n_gates)
            return RAD_E_SHAPE;
        if (bi->n_gates > 0 && n_gates > bi->n_gates)
            return RAD_E_SHAPE;
    }

    int64_t hn = 0, tv_req = 0, rg_req = 0, gr_req = 0;
    if (!mul_i64_ok(hc, n, &hn) ||
        !mul_i64_ok(n_gates_i64, hn, &tv_req) ||
        !mul_i64_ok(n_gates_i64, hc, &gr_req))
        return RAD_E_SHAPE;
    const int64_t rows  = rows_of(h, hn);
    const int64_t hrow  = row_pitch(h, hn);
    const int64_t rgrow = row_pitch(row_gates, n_gates_i64);
    if (rows <= 0 || !mul_i64_ok(rows, n_gates_i64, &rg_req)) return RAD_E_SHAPE;
    if (rad_tensor_numel(row_gates) < rg_req) return RAD_E_STRIDE;
    if (!lv_has_tg && !bi_has_tg) {
        if (rad_tensor_numel(tv) < tv_req) return RAD_E_STRIDE;
        if (gsteer && rad_tensor_numel(gsteer) < n_gates_i64 * 4) return RAD_E_STRIDE;
    }
    if ((!bi || !bi->d_gate_rho) && gate_rho_t && rad_tensor_numel(gate_rho_t) < gr_req)
        return RAD_E_STRIDE;
    if ((!bi || !bi->d_gate_sscale) && gate_ss_t && rad_tensor_numel(gate_ss_t) < gr_req)
        return RAD_E_STRIDE;

    const float* d_tv     = lv_has_tg ? lv->d_tv     : (bi_has_tg ? bi->d_tv     : (const float*)tv->data);
    const float* d_tv2    = lv_has_tg ? lv->d_tv2    : (bi_has_tg ? bi->d_tv2    : nullptr);
    const float* d_gsteer = lv_has_tg ? lv->d_gsteer : (bi_has_tg ? bi->d_gsteer : (gsteer ? (const float*)gsteer->data : nullptr));
    const float* d_grho   = (bi && bi->d_gate_rho) ? bi->d_gate_rho : (gate_rho_t ? (const float*)gate_rho_t->data : nullptr);
    const float* d_gss    = (bi && bi->d_gate_sscale) ? bi->d_gate_sscale : (gate_ss_t ? (const float*)gate_ss_t->data : nullptr);

    hipLaunchKernelGGL(ocast_token_gate_add_kernel, dim3((unsigned)hc, (unsigned)rows),
                       dim3(kThreads), 0, (hipStream_t)stream,
                       (uint16_t*)h->data, d_tv, d_tv2, (const float*)row_gates->data, d_gsteer,
                       d_grho, d_gss,
                       bi ? bi->d_gate_inhibit : nullptr,
                       (long)rows, (long)n, (int)hc, (long)hrow, n_gates, (long)rgrow,
                       scale, gate_mask);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int ocast_hc_cast_tgate_add_hip(const RadArgs* a, RadStream stream) {
    const RadTensor* h          = opt_t(a, 0);
    const RadTensor* v          = opt_t(a, 1);
    const RadTensor* on         = opt_t(a, 2);
    const RadTensor* seq_route  = opt_t(a, 3);
    const RadTensor* rmap       = opt_t(a, 4);
    const RadTensor* tv         = opt_t(a, 5);
    const RadTensor* row_gates  = opt_t(a, 6);
    const RadTensor* ecfg       = opt_t(a, 7);
    const RadTensor* gsteer     = opt_t(a, 8);
    const RadTensor* lr_u       = opt_t(a, 9);
    const RadTensor* lr_v       = opt_t(a, 10);
    const RadTensor* lr_b       = opt_t(a, 11);
    const RadTensor* exp_rho_t  = opt_t(a, 12);
    const RadTensor* exp_ss_t   = opt_t(a, 13);
    const RadTensor* gate_rho_t = opt_t(a, 14);
    const RadTensor* gate_ss_t  = opt_t(a, 15);
    if (!h || !v || !on || !seq_route || !rmap || !tv || !row_gates) return RAD_E_INVAL;
    if (h->dtype != RAD_BF16 || v->dtype != RAD_F32 || on->dtype != RAD_I32 ||
        seq_route->dtype != RAD_I32 || rmap->dtype != RAD_I32 ||
        tv->dtype != RAD_F32 || row_gates->dtype != RAD_F32)
        return RAD_E_INVAL;
    if ((ecfg && ecfg->dtype != RAD_F32) || (gsteer && gsteer->dtype != RAD_F32) ||
        (lr_u && lr_u->dtype != RAD_F32) || (lr_v && lr_v->dtype != RAD_F32) ||
        (lr_b && lr_b->dtype != RAD_F32) ||
        (exp_rho_t && exp_rho_t->dtype != RAD_F32) || (exp_ss_t && exp_ss_t->dtype != RAD_F32) ||
        (gate_rho_t && gate_rho_t->dtype != RAD_F32) || (gate_ss_t && gate_ss_t->dtype != RAD_F32))
        return RAD_E_INVAL;

    const auto* bi = static_cast<const ocast::BoundOpInstance*>(a->instance);
    int phase_allow = 7;
    if (bi) {
        if (bi->skip_think)  phase_allow &= ~3;
        if (bi->skip_answer) phase_allow &= ~4;
    }

    const int64_t n             = p_int(a, "n", 0);
    const int64_t hc            = p_int(a, "hc", 0);
    const int64_t n_routes_i64  = p_int(a, "n_routes", 0);
    const int64_t n_experts_i64 = p_int(a, "n_experts", 0);
    const int64_t max_slots_i64 = p_int(a, "max_slots", 0);
    const int64_t n_gates_i64   = p_int(a, "n_gates", 0);
    const int64_t gate_mask_i64 = p_int(a, "gate_mask", -1);
    const auto* lv = resolve_hip_cast_layer_view(bi, a, v->data, rmap->data);
    const bool lv_has_cast      = (lv && lv->d_v != nullptr);
    const bool bi_has_cast      = (bi && bi->d_v != nullptr);
    const bool lv_has_tg        = (lv && lv->d_tv != nullptr);
    const bool bi_has_tg        = (bi && bi->d_tv != nullptr);
    const int64_t lr_rank_i64   = (lv_has_cast || bi_has_cast) ? (int64_t)bi->lr_rank : p_int(a, "lr_rank", 0);
    float         scale         = (float)p_f64(a, "scale", 1.0);
    float         tscale        = (float)p_f64(a, "tscale", 1.0);
    if (bi) {
        scale  *= bi->alpha_scale;
        tscale *= bi->alpha_scale;
    }
    if (n <= 0 || hc < 1 || hc > std::numeric_limits<int>::max() ||
        n_routes_i64 < 1 || n_routes_i64 > 16 ||
        n_experts_i64 < 1 || n_experts_i64 > 16 ||
        max_slots_i64 < 1 || max_slots_i64 > std::numeric_limits<int>::max() ||
        n_gates_i64 < 1 || n_gates_i64 > RAD_CONTROL_VECTOR_MAX_TOKEN_GATES ||
        lr_rank_i64 < 0 || lr_rank_i64 > kCastLowRankMax ||
        !mask_i64_ok(gate_mask_i64))
        return RAD_E_INVAL;
    const int n_routes  = (int)n_routes_i64;
    const int n_experts = (int)n_experts_i64;
    const int max_slots = (int)max_slots_i64;
    const int n_gates   = (int)n_gates_i64;
    const int gate_mask = (int)(uint32_t)gate_mask_i64;
    const int lr_rank   = (int)lr_rank_i64;
    if (bi && (lv_has_cast || bi_has_cast || bi->d_exp_rho || bi->d_exp_sscale || bi->d_exp_guard_mask)) {
        if (bi->n_experts > 0 && n_experts > bi->n_experts) return RAD_E_SHAPE;
        if (bi->n_routes > 0 && n_routes > bi->n_routes) return RAD_E_SHAPE;
    }
    if (bi && (lv_has_tg || bi_has_tg || bi->d_gate_rho || bi->d_gate_sscale || bi->d_gate_inhibit)) {
        if (bi->d_gate_inhibit && bi->n_gates > 0 && n_gates != bi->n_gates)
            return RAD_E_SHAPE;
        if (bi->n_gates > 0 && n_gates > bi->n_gates)
            return RAD_E_SHAPE;
    }

    int64_t hn = 0, v_req = 0, tv_req = 0, rg_req = 0, er_req = 0, gr_req = 0;
    if (!mul_i64_ok(hc, n, &hn) ||
        !mul_i64_ok(n_experts_i64, hn, &v_req) ||
        !mul_i64_ok(n_gates_i64, hn, &tv_req) ||
        !mul_i64_ok(n_experts_i64, hc, &er_req) ||
        !mul_i64_ok(n_gates_i64, hc, &gr_req))
        return RAD_E_SHAPE;
    const int64_t rows  = rows_of(h, hn);
    const int64_t hrow  = row_pitch(h, hn);
    const int64_t rgrow = row_pitch(row_gates, n_gates_i64);
    if (rows <= 0 || !mul_i64_ok(rows, n_gates_i64, &rg_req)) return RAD_E_SHAPE;
    if (rad_tensor_numel(on) < rows || rad_tensor_numel(seq_route) < max_slots_i64 ||
        rad_tensor_numel(rmap) < n_routes_i64 * 3 ||
        rad_tensor_numel(row_gates) < rg_req)
        return RAD_E_STRIDE;
    if (!lv_has_cast && !bi_has_cast) {
        if (rad_tensor_numel(v) < v_req) return RAD_E_STRIDE;
        if (ecfg && rad_tensor_numel(ecfg) < n_experts_i64 * 4) return RAD_E_STRIDE;
        if (lr_rank > 0 && (lr_u || lr_v || lr_b)) {
            int64_t lrb = 0, lruv = 0;
            if (!mul_i64_ok(n_experts_i64, hc, &lrb) ||
                !mul_i64_ok(lrb, lr_rank_i64, &lrb) ||
                !mul_i64_ok(lrb, n, &lruv))
                return RAD_E_SHAPE;
            if (lr_u && rad_tensor_numel(lr_u) < lruv) return RAD_E_STRIDE;
            if (lr_v && rad_tensor_numel(lr_v) < lruv) return RAD_E_STRIDE;
            if (lr_b && rad_tensor_numel(lr_b) < lrb)  return RAD_E_STRIDE;
        }
    }
    if (!lv_has_tg && !bi_has_tg) {
        if (rad_tensor_numel(tv) < tv_req) return RAD_E_STRIDE;
        if (gsteer && rad_tensor_numel(gsteer) < n_gates_i64 * 4) return RAD_E_STRIDE;
    }
    if ((!bi || !bi->d_exp_rho) && exp_rho_t && rad_tensor_numel(exp_rho_t) < er_req)
        return RAD_E_STRIDE;
    if ((!bi || !bi->d_exp_sscale) && exp_ss_t && rad_tensor_numel(exp_ss_t) < er_req)
        return RAD_E_STRIDE;
    if ((!bi || !bi->d_gate_rho) && gate_rho_t && rad_tensor_numel(gate_rho_t) < gr_req)
        return RAD_E_STRIDE;
    if ((!bi || !bi->d_gate_sscale) && gate_ss_t && rad_tensor_numel(gate_ss_t) < gr_req)
        return RAD_E_STRIDE;

    const float* d_v      = lv_has_cast ? lv->d_v      : (bi_has_cast ? bi->d_v      : (const float*)v->data);
    const float* d_ecfg   = lv_has_cast ? lv->d_ecfg   : (bi_has_cast ? bi->d_ecfg   : (ecfg ? (const float*)ecfg->data : nullptr));
    const float* d_lru    = lv_has_cast ? lv->d_lr_u   : (bi_has_cast ? bi->d_lr_u   : (lr_u ? (const float*)lr_u->data : nullptr));
    const float* d_lrv    = lv_has_cast ? lv->d_lr_v   : (bi_has_cast ? bi->d_lr_v   : (lr_v ? (const float*)lr_v->data : nullptr));
    const float* d_lrb    = lv_has_cast ? lv->d_lr_b   : (bi_has_cast ? bi->d_lr_b   : (lr_b ? (const float*)lr_b->data : nullptr));
    const float* d_tv     = lv_has_tg   ? lv->d_tv     : (bi_has_tg   ? bi->d_tv     : (const float*)tv->data);
    const float* d_tv2    = lv_has_tg   ? lv->d_tv2    : (bi_has_tg   ? bi->d_tv2    : nullptr);
    const float* d_gsteer = lv_has_tg   ? lv->d_gsteer : (bi_has_tg   ? bi->d_gsteer : (gsteer ? (const float*)gsteer->data : nullptr));
    const float* d_erho   = lv_has_cast ? lv->d_exp_rho : ((bi && bi->d_exp_rho) ? bi->d_exp_rho : (exp_rho_t ? (const float*)exp_rho_t->data : nullptr));
    const float* d_ess    = lv_has_cast ? lv->d_exp_sscale : ((bi && bi->d_exp_sscale) ? bi->d_exp_sscale : (exp_ss_t ? (const float*)exp_ss_t->data : nullptr));
    const float* d_grho   = (bi && bi->d_gate_rho) ? bi->d_gate_rho : (gate_rho_t ? (const float*)gate_rho_t->data : nullptr);
    const float* d_gss    = (bi && bi->d_gate_sscale) ? bi->d_gate_sscale : (gate_ss_t ? (const float*)gate_ss_t->data : nullptr);

    hipLaunchKernelGGL(ocast_cast_tgate_add_kernel, dim3((unsigned)hc, (unsigned)rows),
                       dim3(kThreads), 0, (hipStream_t)stream,
                       (uint16_t*)h->data, d_v,
                       (const int32_t*)on->data, (const int32_t*)seq_route->data,
                       bi ? bi->d_slot_think_route : nullptr,
                       (const int32_t*)rmap->data, d_tv, d_tv2,
                       (const float*)row_gates->data, d_ecfg, d_gsteer,
                       d_lru, d_lrv, d_lrb,
                       d_erho, d_ess, d_grho, d_gss,
                       bi ? bi->d_slot_pos : nullptr,
                       bi ? bi->d_slot_ood_scale : nullptr,
                       bi ? bi->d_slot_skip_answer : nullptr,
                       bi ? bi->d_slot_cond_latch : nullptr,
                       bi ? bi->d_slot_guard_flags : nullptr,
                       bi ? bi->d_exp_guard_mask : nullptr,
                       bi ? bi->d_gate_inhibit : nullptr,
                       bi ? bi->d_slot_blend_route2 : nullptr,
                       bi ? bi->d_slot_blend_w2 : nullptr,
                       bi ? bi->d_slot_difficulty : nullptr,
                       (long)rows, (long)n, (int)hc, (long)hrow,
                       n_routes, n_experts, max_slots, n_gates, (long)rgrow, lr_rank,
                       scale, tscale, gate_mask, phase_allow,
                       bi ? bi->has_think_router : 0,
                       bi ? bi->cond_probe_mask : 0u,
                       bi ? bi->require_cond_experts : 0,
                       bi ? bi->cond_mode_and : 0,
                       bi ? bi->mlp_unstarve_thresh : 0.0f);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" __attribute__((visibility("default")))
int ocast_think_exit_bias_hip(float* logits, int64_t width,
                              const int32_t* rows, const int32_t* cols,
                              const float* boosts, int32_t count,
                              RadStream stream) {
    if (count <= 0) return RAD_OK;
    if (!logits || width <= 0 || !rows || !cols || !boosts) return RAD_E_INVAL;
    for (int32_t off = 0; off < count; off += kThinkExitBiasChunk) {
        const int32_t n = (count - off < kThinkExitBiasChunk) ? (count - off) : kThinkExitBiasChunk;
        ThinkExitBiasBatch batch{};
        for (int32_t i = 0; i < n; ++i) {
            batch.row[i]   = rows[off + i];
            batch.col[i]   = cols[off + i];
            batch.boost[i] = boosts[off + i];
        }
        hipLaunchKernelGGL(ocast_think_exit_bias_kernel, dim3(1), dim3(kThinkExitBiasChunk), 0,
                           (hipStream_t)stream, logits, width, batch, n);
        if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;
    }
    return RAD_OK;
}

/* ================================================================ Aliases */

extern "C" int ocast_hip_hc_cast_route(const RadArgs* a, RadStream s) {
    return ocast_hc_cast_route_hip(a, s);
}
extern "C" int ocast_hip_hc_cast_add(const RadArgs* a, RadStream s) {
    return ocast_hc_cast_add_hip(a, s);
}
extern "C" int ocast_hip_hc_token_gate_eval(const RadArgs* a, RadStream s) {
    return ocast_hc_token_gate_eval_hip(a, s);
}
extern "C" int ocast_hip_hc_cast_tgate_add(const RadArgs* a, RadStream s) {
    return ocast_hc_cast_tgate_add_hip(a, s);
}
extern "C" __attribute__((visibility("default")))
int ocast_think_exit_bias(float* logits, int64_t width,
                          const int32_t* rows, const int32_t* cols,
                          const float* boosts, int32_t count,
                          RadStream stream) {
    return ocast_think_exit_bias_hip(logits, width, rows, cols, boosts, count, stream);
}
