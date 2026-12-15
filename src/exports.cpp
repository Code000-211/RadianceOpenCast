/* exports.cpp -- Official Radiance ABI-49 kernel plugin exports for RadianceOpenCast. */
#include "opencast_plugin.h"
#include "rad_abi_layout.h"

#ifndef OPENCAST_BUILD_TARGET
#ifdef OCAST_WITH_HIP
#define OPENCAST_BUILD_TARGET "gfx1201"
#else
#define OPENCAST_BUILD_TARGET "host"
#endif
#endif

namespace {
const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "opencast",
    "6.4.0",
    "CAST v6.4 out-of-tree plugin: Subspace Project, Dual-Probe Latch, Rollback EMA/Hysteresis, Gate Inhibition, Dual Think/Answer Router, TTC Gateway",
    OPENCAST_BUILD_TARGET,
};
}  /* namespace */

extern "C" __attribute__((visibility("default")))
uint32_t rad_plugin_abi_version(void) {
    return RAD_ABI_VERSION;
}

RAD_PLUGIN_ABI_LAYOUT_EXPORT

extern "C" __attribute__((visibility("default")))
const RadPluginInfo* rad_plugin_info(void) {
    return &kInfo;
}

extern "C" __attribute__((visibility("default")))
int rad_plugin_option_count(void) {
    return opencast_option_count();
}

extern "C" __attribute__((visibility("default")))
const RadOptionSpec* rad_plugin_option_at(int i) {
    return opencast_option_at(i);
}

extern "C" __attribute__((visibility("default")))
int rad_plugin_open(void) {
    return ocast::plugin_open();
}

extern "C" __attribute__((visibility("default")))
void rad_plugin_close(void) {
    ocast::plugin_close();
}

/* Mixed device + host-reference plugin: 0 at plugin level, classified per row below. */
extern "C" __attribute__((visibility("default")))
int rad_plugin_reference(void) {
    return 0;
}

extern "C" __attribute__((visibility("default")))
int rad_kernel_reference(int i) {
#ifdef OCAST_WITH_HIP
    return (i >= 0 && i < OPENCAST_N_OPS) ? 0 : 1;
#else
    (void)i;
    return 1;
#endif
}

extern "C" __attribute__((visibility("default")))
int rad_kernel_chain(int i) {
    (void)i;
    return 0;
}

extern "C" __attribute__((visibility("default")))
int rad_kernel_schema_count(void) {
    return opencast_schema_count();
}

extern "C" __attribute__((visibility("default")))
const RadOpSchema* rad_kernel_schema_at(int i) {
    return opencast_schema_at(i);
}

extern "C" __attribute__((visibility("default")))
int rad_kernel_count(void) {
#ifdef OCAST_WITH_HIP
    return 2 * OPENCAST_N_OPS;
#else
    return OPENCAST_N_OPS;
#endif
}

extern "C" __attribute__((visibility("default")))
const RadKernelInfo* rad_kernel_at(int i) {
#ifdef OCAST_WITH_HIP
    static const RadKernelInfo dev[OPENCAST_N_OPS] = {
        opencast_make_row(0, ocast_hc_cast_route_hip,      RAD_DOMAIN_DEVICE, 200, "opencast_hc_cast_route_hip"),
        opencast_make_row(1, ocast_hc_cast_add_hip,        RAD_DOMAIN_DEVICE, 200, "opencast_hc_cast_add_hip"),
        opencast_make_row(2, ocast_hc_token_gate_eval_hip, RAD_DOMAIN_DEVICE, 200, "opencast_hc_token_gate_eval_hip"),
        opencast_make_row(3, ocast_hc_token_gate_add_hip,  RAD_DOMAIN_DEVICE, 200, "opencast_hc_token_gate_add_hip"),
        opencast_make_row(4, ocast_hc_cast_tgate_add_hip,  RAD_DOMAIN_DEVICE, 200, "opencast_hc_cast_tgate_add_hip"),
        opencast_make_row(5, ocast_hc_token_gate_pid_hip,  RAD_DOMAIN_DEVICE, 200, "opencast_hc_token_gate_pid_hip"),
    };
    if (i >= 0 && i < OPENCAST_N_OPS) return &dev[i];
    i -= OPENCAST_N_OPS;
#endif
    static const RadKernelInfo host[OPENCAST_N_OPS] = {
        opencast_make_row(0, ocast_hc_cast_route_host,      RAD_DOMAIN_HOST, 200, "opencast_hc_cast_route_host"),
        opencast_make_row(1, ocast_hc_cast_add_host,        RAD_DOMAIN_HOST, 200, "opencast_hc_cast_add_host"),
        opencast_make_row(2, ocast_hc_token_gate_eval_host, RAD_DOMAIN_HOST, 200, "opencast_hc_token_gate_eval_host"),
        opencast_make_row(3, ocast_hc_token_gate_add_host,  RAD_DOMAIN_HOST, 200, "opencast_hc_token_gate_add_host"),
        opencast_make_row(4, ocast_hc_cast_tgate_add_host,  RAD_DOMAIN_HOST, 200, "opencast_hc_cast_tgate_add_host"),
        opencast_make_row(5, ocast_hc_token_gate_pid_host,  RAD_DOMAIN_HOST, 200, "opencast_hc_token_gate_pid_host"),
    };
    return (i >= 0 && i < OPENCAST_N_OPS) ? &host[i] : nullptr;
}

/* Re-export `r4d_cast_think_exit_bias` ONLY for HIP device builds so a host-only plugin
 * loaded ahead of a device plugin cannot bind a CPU function to device-memory logits. */
#if defined(OCAST_WITH_HIP) || defined(OPENCAST_HAVE_HIP)
extern "C" __attribute__((visibility("default")))
int r4d_cast_think_exit_bias(float* logits, int64_t width,
                             const int32_t* rows, const int32_t* cols,
                             const float* boosts, int32_t count,
                             RadStream stream) {
    return ocast_think_exit_bias(logits, width, rows, cols, boosts, count, stream);
}
#endif
