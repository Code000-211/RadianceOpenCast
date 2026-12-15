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

int                  opencast_schema_count();
const RadOpSchema*   opencast_schema_at(int i);
int                  opencast_option_count();
const RadOptionSpec* opencast_option_at(int i);
RadKernelInfo        opencast_make_row(int op, RadLaunchFn launch, int domain, int priority,
                                       const char* name);

/* Out-of-tree runtime `.ocast` bundle cache & per-op GPU-bound instance (via RadArgs::instance). */
namespace ocast {

struct RuntimeBundle {
    bool          attempted = false;
    bool          loaded    = false;
    std::string   path;
    std::string   active_profile;
    ProfilePolicy profile;
    BundleFile    file;
};

/* Per-op, per-layer GPU pointer table passed through RadArgs::instance on stock Radiance 2.7.0. */
struct BoundOpInstance {
    int32_t op_kind          = -1;   /* 0=route, 1=cast_add, 2=tgate_eval, 3=tgate_add, 4=cast_tgate_add, 5=tgate_pid */
    int32_t device_id        = -1;
    int32_t layer            = -1;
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
    const float* d_rtbl        = nullptr;
    const float* d_ood_basis   = nullptr;
    const float* d_ood_inv_std = nullptr;
    const float* d_gtbl        = nullptr;
    const float* d_gcfg        = nullptr;
    const float* d_v           = nullptr;
    const float* d_ecfg        = nullptr;
    const float* d_lr_u        = nullptr;
    const float* d_lr_v        = nullptr;
    const float* d_lr_b        = nullptr;
    const float* d_tv          = nullptr;
    const float* d_gsteer      = nullptr;
    /* .ocast v2 optional per-stream Angle-Norm `rho` & `stream_scale` tables. */
    const float* d_exp_rho     = nullptr;   /* [n_experts, hc] for this layer */
    const float* d_exp_sscale  = nullptr;   /* [n_experts, hc] for this layer */
    const float* d_gate_rho    = nullptr;   /* [n_gates, hc] */
    const float* d_gate_sscale = nullptr;   /* [n_gates, hc] */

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
};

const RuntimeBundle& runtime_bundle();
int                  plugin_open();
void                 plugin_close();

}  /* namespace ocast */
