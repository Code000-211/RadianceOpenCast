/* opencast_kernels.h -- Public C ABI for RadianceOpenCast CAST v4 kernels.
 *
 * Self-contained: depends only on <stdint.h> and Radiance public "rad_abi.h".
 * Provides identical CAST v4 math across Host (F32/BF16/F16) and HIP (BF16) backends:
 *   - Deterministic last-row-wins hc_cast_route (OOD whitening + subspace + margin)
 *   - Scale-invariant geodesic cosine clamp (mode == 3)
 *   - Low-Rank Geodesic Steering (mode == 4, r <= 8, per-stream hc >= 1)
 *   - Multi-Prototype Token-Gate Eval (K <= 8, stream_mean_cos)
 *   - Fused hc_cast_tgate_add (supporting mode == 4 low-rank experts)
 *   - Zero-sync per-row logit-bias kernel (ocast_think_exit_bias)
 */
#pragma once

#include "rad_abi.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Host-reference RadABI launchers (src/opencast_host.cpp) */
int ocast_hc_cast_route_host(const RadArgs* a, RadStream stream);
int ocast_hc_cast_add_host(const RadArgs* a, RadStream stream);
int ocast_hc_token_gate_eval_host(const RadArgs* a, RadStream stream);
int ocast_hc_token_gate_pid_host(const RadArgs* a, RadStream stream);
int ocast_hc_token_gate_add_host(const RadArgs* a, RadStream stream);
int ocast_hc_cast_tgate_add_host(const RadArgs* a, RadStream stream);
int ocast_think_exit_bias_host(float* logits, int64_t width,
                               const int32_t* rows, const int32_t* cols,
                               const float* boosts, int32_t count,
                               RadStream stream);

/* Alternate naming aliases + direct host helpers for tests / standalone calls */
int ocast_host_hc_cast_route(const RadArgs* a, RadStream stream);
int ocast_host_hc_cast_add(const RadArgs* a, RadStream stream);
int ocast_host_hc_token_gate_eval(const RadArgs* a, RadStream stream);
int ocast_host_hc_token_gate_pid(const RadArgs* a, RadStream stream);
int ocast_host_hc_cast_tgate_add(const RadArgs* a, RadStream stream);
void ocast_host_reset_plugin_state(void);
int ocast_host_think_exit_bias(float* logits, int64_t width,
                               const int32_t* rows, const int32_t* cols,
                               const float* boosts, int32_t count);
int ocast_host_lowrank_steer_f32(float* h, const float* lr_u, const float* lr_v,
                                 const float* lr_b, int64_t n, int64_t hc,
                                 int64_t lr_rank, float alpha_eff);
int ocast_host_lowrank_steer_v2_f32(float* h, const float* lr_u, const float* lr_v,
                                    const float* lr_b, const float* rho_per_stream,
                                    const float* stream_scale, int64_t n, int64_t hc,
                                    int64_t lr_rank, float alpha_eff);
int ocast_host_mp_tgate_eval_f32(const float* h, const float* mu, const float* c_mp,
                                 int64_t n, int64_t hc, int64_t k_protos,
                                 int stream_mean_cos, float* out_score);
int ocast_host_subspace_project_f32(float* h, const float* basis_u, int64_t n, int64_t hc,
                                    int64_t rank, float lambda, int norm_preserve,
                                    const float* rho_per_stream);

/* HIP device launchers (src/opencast_hip.hip, compiled when OCAST_WITH_HIP=1 or OPENCAST_HAVE_HIP=1) */
#if defined(OCAST_WITH_HIP) || defined(OPENCAST_HAVE_HIP)
int ocast_hc_cast_route_hip(const RadArgs* a, RadStream stream);
int ocast_hc_cast_add_hip(const RadArgs* a, RadStream stream);
int ocast_hc_token_gate_eval_hip(const RadArgs* a, RadStream stream);
int ocast_hc_token_gate_pid_hip(const RadArgs* a, RadStream stream);
int ocast_hc_token_gate_add_hip(const RadArgs* a, RadStream stream);
int ocast_hc_cast_tgate_add_hip(const RadArgs* a, RadStream stream);
int ocast_think_exit_bias_hip(float* logits, int64_t width,
                              const int32_t* rows, const int32_t* cols,
                              const float* boosts, int32_t count,
                              RadStream stream);

int ocast_hip_hc_cast_route(const RadArgs* a, RadStream stream);
int ocast_hip_hc_cast_add(const RadArgs* a, RadStream stream);
int ocast_hip_hc_token_gate_eval(const RadArgs* a, RadStream stream);
int ocast_hip_hc_cast_tgate_add(const RadArgs* a, RadStream stream);
#endif

/* Exported zero-sync logit-bias entrypoint (dispatches to HIP when built with HIP, else host). */
int ocast_think_exit_bias(float* logits, int64_t width,
                          const int32_t* rows, const int32_t* cols,
                          const float* boosts, int32_t count,
                          RadStream stream);

#ifdef __cplusplus
}
#endif
