/* opencast_plugin.h -- Radiance ABI-49 kernel plugin registry & out-of-tree `.ocast` runtime. */
#pragma once

#include "ocast_format.h"
#include "opencast_kernels.h"
#include "rad_abi.h"

#define OPENCAST_N_OPS 5

int                  opencast_schema_count();
const RadOpSchema*   opencast_schema_at(int i);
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
    int32_t op_kind         = -1;   /* 0=route, 1=cast_add, 2=tgate_eval, 3=tgate_add, 4=cast_tgate_add */
    int32_t device_id       = -1;
    int32_t layer           = -1;
    int32_t lr_rank         = 0;
    int32_t k_protos        = 1;
    int32_t stream_mean_cos = 0;
    int32_t ood_rank        = 0;
    float   ood_max_dist    = -1.0f;
    float   min_margin      = 0.0f;
    float   alpha_scale     = 1.0f;
    int32_t skip_answer     = 0;
    int32_t skip_think      = 0;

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
};

const RuntimeBundle& runtime_bundle();
int                  plugin_open();
void                 plugin_close();

}  /* namespace ocast */
