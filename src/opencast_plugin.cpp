/* opencast_plugin.cpp -- Stock Radiance 2.7.0-2.9.0+ (ABI-49/50) op schemas, plugin-options,
 * shape hooks, embedded Multi-Stream TTC gateway, and GPU-wired `.ocast` runtime. */
#include "opencast_plugin.h"
#include "ocast_ttc_gateway.h"

#if defined(__has_include)
#if __has_include("rad_op_schemas.h")
#include "rad_op_schemas.h"
#define OPENCAST_HAVE_RAD_OP_SCHEMAS 1
#endif
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#ifdef OCAST_WITH_HIP
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP_PLATFORM_NVIDIA__)
#define __HIP_PLATFORM_AMD__ 1
#endif
#include <hip/hip_runtime_api.h>
#endif

namespace {

#define PI(k)  { k, RAD_P_INT, RAD_REQUIRED, 0 }
#define PIO(k) { k, RAD_P_INT, RAD_OPTIONAL, 0 }
#define PF(k)  { k, RAD_P_F64, RAD_REQUIRED, 0 }
#define PFO(k) { k, RAD_P_F64, RAD_OPTIONAL, 0 }
#define PS(k)  { k, RAD_P_STR, RAD_REQUIRED, 0 }

/* Exact Stock Radiance 2.7.0 (d6be929:abi/rad_op_schemas.h kRadSp_290..295) parameter specs. */
const RadParamSpec kRouteParams[] = {
    PI("M"), PI("n"), PI("hc"), PI("n_routes"), PI("max_slots"),
    PF("min_margin"), PS("dtype"),
    PIO("ood_rank"), PFO("ood_max_dist"), PIO("ood_norm"),
};

const RadParamSpec kCastAddParams[] = {
    PI("M"), PI("n"), PI("hc"), PI("n_routes"), PI("n_experts"),
    PI("max_slots"), PF("scale"), PS("dtype"),
};

const RadParamSpec kTgateEvalParams[] = {
    PI("M"), PI("n"), PI("hc"), PI("n_gates"), PS("dtype"),
    PIO("eval_mask"), PIO("raw_mode"),
};

const RadParamSpec kTgateAddParams[] = {
    PI("M"), PI("n"), PI("hc"), PI("n_gates"), PF("scale"), PS("dtype"),
    PIO("gate_mask"),
};

const RadParamSpec kCastTgateAddParams[] = {
    PI("M"), PI("n"), PI("hc"), PI("n_routes"), PI("n_experts"),
    PI("max_slots"), PI("n_gates"), PF("scale"), PF("tscale"), PS("dtype"),
    PIO("gate_mask"),
};

const RadParamSpec kTgatePidParams[] = {
    PI("M"), PI("n_gates"), PI("max_slots"), PI("pid_hist"),
    PIO("eval_mask"),
};

#undef PI
#undef PIO
#undef PF
#undef PFO
#undef PS

/* Exact Stock Radiance 2.7.0 (d6be929:abi/rad_op_schemas.h kRadSo_326..331) operand specs. */
const RadOperandSpec kRouteOperands[] = {
    { "h",           RAD_OPD_IN,   0 },
    { "rtbl",        RAD_OPD_IN,   0 },
    { "on",          RAD_OPD_IN,   0 },
    { "seq_route",   RAD_OPD_OUT,  0 },
    { "ood_basis",   RAD_OPD_IN,   1 },
    { "ood_inv_std", RAD_OPD_IN,   1 },
    { "trace_out",   RAD_OPD_OUT,  1 },
};

const RadOperandSpec kCastAddOperands[] = {
    { "h",         RAD_OPD_INOUT, 0 },
    { "v",         RAD_OPD_IN,    0 },
    { "on",        RAD_OPD_IN,    0 },
    { "seq_route", RAD_OPD_IN,    0 },
    { "rmap",      RAD_OPD_IN,    0 },
    { "ecfg",      RAD_OPD_IN,    1 },
};

const RadOperandSpec kTgateEvalOperands[] = {
    { "h",         RAD_OPD_IN,  0 },
    { "gtbl",      RAD_OPD_IN,  0 },
    { "gcfg",      RAD_OPD_IN,  0 },
    { "on",        RAD_OPD_IN,  0 },
    { "row_gates", RAD_OPD_OUT, 0 },
};

const RadOperandSpec kTgateAddOperands[] = {
    { "h",         RAD_OPD_INOUT, 0 },
    { "v",         RAD_OPD_IN,    0 },
    { "row_gates", RAD_OPD_IN,    0 },
    { "gsteer",    RAD_OPD_IN,    1 },
};

const RadOperandSpec kCastTgateAddOperands[] = {
    { "h",         RAD_OPD_INOUT, 0 },
    { "v",         RAD_OPD_IN,    0 },
    { "on",        RAD_OPD_IN,    0 },
    { "seq_route", RAD_OPD_IN,    0 },
    { "rmap",      RAD_OPD_IN,    0 },
    { "tv",        RAD_OPD_IN,    0 },
    { "row_gates", RAD_OPD_IN,    0 },
    { "ecfg",      RAD_OPD_IN,    1 },
    { "gsteer",    RAD_OPD_IN,    1 },
};

const RadOperandSpec kTgatePidOperands[] = {
    { "row_gates",    RAD_OPD_INOUT, 0 },
    { "pid_cfg",      RAD_OPD_IN,    0 },
    { "gcfg",         RAD_OPD_IN,    0 },
    { "on",           RAD_OPD_IN,    0 },
    { "cu_seqlens",   RAD_OPD_IN,    0 },
    { "num_accepted", RAD_OPD_IN,    1 },
    { "pid_state",    RAD_OPD_INOUT, 0 },
};

const RadOpSchema kSchemas[OPENCAST_N_OPS] = {
    { "hc_cast_route", kRouteParams, (int)(sizeof(kRouteParams)/sizeof(kRouteParams[0])),
      kRouteOperands, (int)(sizeof(kRouteOperands)/sizeof(kRouteOperands[0])),
      "CAST v4 deterministic last-row-wins sequence router with optional OOD whitening and subspace guard." },
    { "hc_cast_add", kCastAddParams, (int)(sizeof(kCastAddParams)/sizeof(kCastAddParams[0])),
      kCastAddOperands, (int)(sizeof(kCastAddOperands)/sizeof(kCastAddOperands[0])),
      "CAST v4 sequence-latched steering supporting additive, norm-preserving, geodesic cosine clamp (mode 3), and low-rank geodesic (mode 4, r<=8)." },
    { "hc_token_gate_eval", kTgateEvalParams, (int)(sizeof(kTgateEvalParams)/sizeof(kTgateEvalParams[0])),
      kTgateEvalOperands, (int)(sizeof(kTgateEvalOperands)/sizeof(kTgateEvalOperands[0])),
      "CAST v4 multi-prototype (K<=8) per-stream-mean cosine token-gate evaluator." },
    { "hc_token_gate_add", kTgateAddParams, (int)(sizeof(kTgateAddParams)/sizeof(kTgateAddParams[0])),
      kTgateAddOperands, (int)(sizeof(kTgateAddOperands)/sizeof(kTgateAddOperands[0])),
      "CAST v4 per-token multi-gate steering." },
    { "hc_cast_tgate_add", kCastTgateAddParams, (int)(sizeof(kCastTgateAddParams)/sizeof(kCastTgateAddParams[0])),
      kCastTgateAddOperands, (int)(sizeof(kCastTgateAddOperands)/sizeof(kCastTgateAddOperands[0])),
      "CAST v4 fused sequence-latched (incl. mode 4 low-rank) and per-token multi-gate steering." },
    { "hc_token_gate_pid", kTgatePidParams, (int)(sizeof(kTgatePidParams)/sizeof(kTgatePidParams[0])),
      kTgatePidOperands, (int)(sizeof(kTgatePidOperands)/sizeof(kTgatePidOperands[0])),
      "CAST v6.2 rollback-exact leaky-PID controller with >64k long-context attenuation and periodic residual loop-breaker." },
};

int64_t param_i(const RadParam* p, int n, const char* key, int64_t def = 0) {
    if (!p || !key) return def;
    for (int i = 0; i < n; ++i) {
        if (p[i].key && std::strcmp(p[i].key, key) == 0) {
            if (p[i].kind == RAD_P_INT) return p[i].ival;
            if (p[i].kind == RAD_P_RANGE) return p[i].ihi;
        }
    }
    return def;
}

const char* param_s(const RadParam* p, int n, const char* key) {
    if (!p || !key) return nullptr;
    for (int i = 0; i < n; ++i) {
        if (p[i].key && p[i].kind == RAD_P_STR && std::strcmp(p[i].key, key) == 0)
            return p[i].sval;
    }
    return nullptr;
}

uint32_t parse_dtype(const RadParam* p, int n) {
    const char* s = param_s(p, n, "dtype");
    if (!s || std::strcmp(s, "bf16") == 0) return RAD_BF16;
    if (std::strcmp(s, "f32") == 0) return RAD_F32;
    if (std::strcmp(s, "f16") == 0) return RAD_F16;
    return RAD_DT_INVALID;
}

int set_opd(RadOpdDesc* out, uint32_t dt, int64_t d0, int64_t d1 = 0,
            uint32_t fill = RAD_FILL_UNIT_ROW, int64_t idx_max = 0, int64_t idx_const = -1) {
    *out = RadOpdDesc{};
    out->dtype     = dt;
    out->fill      = fill;
    out->idx_max   = idx_max;
    out->idx_const = idx_const;
    if (d1 > 0) {
        out->rank = 2; out->shape[0] = d0; out->shape[1] = d1;
    } else {
        out->rank = 1; out->shape[0] = d0;
    }
    return RAD_OK;
}

int set_absent(RadOpdDesc* out) {
    *out = RadOpdDesc{};
    out->flags = RAD_OPD_F_ABSENT;
    return RAD_OK;
}

int shape_route(const RadParam* p, int np, int opd, RadOpdDesc* out) {
    const int64_t M = param_i(p, np, "M"), n = param_i(p, np, "n"), hc = param_i(p, np, "hc", 1);
    const int64_t nr = param_i(p, np, "n_routes"), ms = param_i(p, np, "max_slots");
    const int64_t ood_rank = param_i(p, np, "ood_rank", 0);
    const uint32_t dt = parse_dtype(p, np);
    if (M < 1 || n < 1 || hc < 1 || nr < 1 || ms < 1 || dt == RAD_DT_INVALID) return RAD_E_UNSUPPORTED;
    switch (opd) {
        case 0: return set_opd(out, dt, M, hc * n);
        case 1: return set_opd(out, RAD_F32, (1 + nr) * hc * n + nr);
        case 2: return set_opd(out, RAD_I32, M, 0, RAD_FILL_INDEX, 1, 0);
        case 3: return set_opd(out, RAD_I32, ms, 0, RAD_FILL_INDEX, nr, -1);
        case 4: return ood_rank > 0 ? set_opd(out, RAD_F32, ood_rank, hc * n) : set_absent(out);
        case 5: return set_absent(out);
        case 6: return set_absent(out);
        default: return RAD_E_UNSUPPORTED;
    }
}

int shape_cast_add(const RadParam* p, int np, int opd, RadOpdDesc* out) {
    const int64_t M = param_i(p, np, "M"), n = param_i(p, np, "n"), hc = param_i(p, np, "hc", 1);
    const int64_t nr = param_i(p, np, "n_routes"), ne = param_i(p, np, "n_experts");
    const int64_t ms = param_i(p, np, "max_slots");
    const uint32_t dt = parse_dtype(p, np);
    if (M < 1 || n < 1 || hc < 1 || nr < 1 || ne < 1 || ms < 1 || dt == RAD_DT_INVALID)
        return RAD_E_UNSUPPORTED;
    switch (opd) {
        case 0: return set_opd(out, dt, M, hc * n);
        case 1: return set_opd(out, RAD_F32, ne * hc, n);
        case 2: return set_opd(out, RAD_I32, M, 0, RAD_FILL_INDEX, 1, 0);
        case 3: return set_opd(out, RAD_I32, ms, 0, RAD_FILL_INDEX, nr, -1);
        case 4: return set_opd(out, RAD_I32, nr * 3, 0, RAD_FILL_INDEX, ne, -1);
        case 5:
        case 6:
        case 7:
        case 8:
        case 9:
        case 10: return set_absent(out);
        default: return RAD_E_UNSUPPORTED;
    }
}

int shape_tgate_eval(const RadParam* p, int np, int opd, RadOpdDesc* out) {
    const int64_t M = param_i(p, np, "M"), n = param_i(p, np, "n"), hc = param_i(p, np, "hc", 1);
    const int64_t ng = param_i(p, np, "n_gates");
    const uint32_t dt = parse_dtype(p, np);
    if (M < 1 || n < 1 || hc < 1 || ng < 1 || ng > 8 || dt == RAD_DT_INVALID)
        return RAD_E_UNSUPPORTED;
    switch (opd) {
        case 0: return set_opd(out, dt, M, hc * n);
        case 1: return set_opd(out, RAD_F32, 2 * ng * hc * n);
        case 2: return set_opd(out, RAD_F32, ng, 5);
        case 3: return set_opd(out, RAD_I32, M, 0, RAD_FILL_INDEX, 1, 0);
        case 4: return set_opd(out, RAD_F32, M, ng);
        default: return RAD_E_UNSUPPORTED;
    }
}

int shape_tgate_add(const RadParam* p, int np, int opd, RadOpdDesc* out) {
    const int64_t M = param_i(p, np, "M"), n = param_i(p, np, "n"), hc = param_i(p, np, "hc", 1);
    const int64_t ng = param_i(p, np, "n_gates");
    const uint32_t dt = parse_dtype(p, np);
    if (M < 1 || n < 1 || hc < 1 || ng < 1 || ng > 8 || dt == RAD_DT_INVALID)
        return RAD_E_UNSUPPORTED;
    switch (opd) {
        case 0: return set_opd(out, dt, M, hc * n);
        case 1: return set_opd(out, RAD_F32, ng * hc, n);
        case 2: return set_opd(out, RAD_F32, M, ng);
        case 3:
        case 4:
        case 5: return set_absent(out);
        default: return RAD_E_UNSUPPORTED;
    }
}

int shape_cast_tgate_add(const RadParam* p, int np, int opd, RadOpdDesc* out) {
    const int64_t M = param_i(p, np, "M"), n = param_i(p, np, "n"), hc = param_i(p, np, "hc", 1);
    const int64_t nr = param_i(p, np, "n_routes"), ne = param_i(p, np, "n_experts");
    const int64_t ms = param_i(p, np, "max_slots"), ng = param_i(p, np, "n_gates");
    const uint32_t dt = parse_dtype(p, np);
    if (M < 1 || n < 1 || hc < 1 || nr < 1 || ne < 1 || ms < 1 || ng < 1 || ng > 8 ||
        dt == RAD_DT_INVALID)
        return RAD_E_UNSUPPORTED;
    switch (opd) {
        case 0: return set_opd(out, dt, M, hc * n);
        case 1: return set_opd(out, RAD_F32, ne * hc, n);
        case 2: return set_opd(out, RAD_I32, M, 0, RAD_FILL_INDEX, 1, 0);
        case 3: return set_opd(out, RAD_I32, ms, 0, RAD_FILL_INDEX, nr, -1);
        case 4: return set_opd(out, RAD_I32, nr * 3, 0, RAD_FILL_INDEX, ne, -1);
        case 5: return set_opd(out, RAD_F32, ng * hc, n);
        case 6: return set_opd(out, RAD_F32, M, ng);
        case 7:
        case 8:
        case 9:
        case 10:
        case 11:
        case 12:
        case 13:
        case 14:
        case 15: return set_absent(out);
        default: return RAD_E_UNSUPPORTED;
    }
}

int shape_tgate_pid(const RadParam* p, int np, int opd, RadOpdDesc* out) {
    const int64_t M = param_i(p, np, "M"), ng = param_i(p, np, "n_gates");
    const int64_t ms = param_i(p, np, "max_slots"), ph = param_i(p, np, "pid_hist", 65);
    if (M < 1 || ng < 1 || ng > 8 || ms < 1 || ph < 1) return RAD_E_UNSUPPORTED;
    switch (opd) {
        case 0: return set_opd(out, RAD_F32, M, ng);
        case 1: return set_opd(out, RAD_F32, ng, 5);
        case 2: return set_opd(out, RAD_F32, ng, 5);
        case 3: return set_opd(out, RAD_I32, M, 0, RAD_FILL_INDEX, 1, 0);
        case 4: {
            *out = RadOpdDesc{};
            out->dtype     = RAD_I32;
            out->rank      = 1;
            out->shape[0]  = 2;
            out->fill      = RAD_FILL_INDEX;
            out->idx_max   = M;
            out->idx_const = -1;
            out->flags     = RAD_OPD_F_IDX_CU;
            return RAD_OK;
        }
        case 5: return set_opd(out, RAD_I32, 1, 0, RAD_FILL_INDEX, ph, 1);
        case 6: {
            *out = RadOpdDesc{};
            out->dtype    = RAD_F32;
            out->rank     = 4;
            out->shape[0] = ms;
            out->shape[1] = ng;
            out->shape[2] = ph;
            out->shape[3] = 2;
            out->fill     = RAD_FILL_UNIT_ROW;
            return RAD_OK;
        }
        default: return RAD_E_UNSUPPORTED;
    }
}

const RadConstraint kDevBf16Constraints[] = {
    RAD_CIN("dtype", "bf16"),
};

const RadOptionSpec kPluginOptions[] = {
    { "bundle",   RAD_OPT_STRING, "",               nullptr, 0,
      "Path to .ocast control-vector bundle (fallback: $OPENCAST_BUNDLE)" },
    { "profile",  RAD_OPT_STRING, "auto",           nullptr, 0,
      "Active steering profile name or 'auto' (fallback: $OPENCAST_PROFILE)" },
    { "ttc-port", RAD_OPT_INT,    "0",              nullptr, 0,
      "Embedded Multi-Stream TTC gateway listen port (0 = disabled; fallback: $OPENCAST_TTC_PORT)" },
    { "ttc-host", RAD_OPT_STRING, "127.0.0.1",      nullptr, 0,
      "Embedded Multi-Stream TTC gateway listen host (fallback: $OPENCAST_TTC_HOST)" },
    { "backend",  RAD_OPT_STRING, "127.0.0.1:8080", nullptr, 0,
      "Radiance HTTP server host:port used by embedded TTC gateway (fallback: $OPENCAST_BACKEND)" },
};
constexpr int kNumPluginOptions = (int)(sizeof(kPluginOptions) / sizeof(kPluginOptions[0]));

/* ================================================================ Per-Device GPU Bundle State */

std::mutex            g_rt_mu;
ocast::RuntimeBundle  g_rt_bundle;
ocast::TtcGateway     g_ttc_gateway;

std::string str_to_lower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

#ifdef OCAST_WITH_HIP
bool build_route_te_table(const ocast::BundlePolicy& pol,
                          const ocast::ThinkExitPolicy& base_te,
                          std::vector<float>* out) {
    out->assign((size_t)OPENCAST_MAX_ROUTES * 4u, 0.0f);
    for (int32_t r = 0; r < OPENCAST_MAX_ROUTES; ++r) {
        int32_t rt_min  = base_te.min_think_tokens;
        int32_t rt_max  = base_te.max_think_tokens;
        float   rt_th   = base_te.pid_threshold;
        float   rt_full = base_te.pid_full;
        if (r < (int32_t)pol.route_names.size()) {
            if (const auto* tr = pol.resolve_think_exit_route(pol.route_names[(size_t)r])) {
                rt_min  = tr->min_think_tokens;
                rt_max  = tr->max_think_tokens;
                rt_th   = tr->pid_threshold;
                rt_full = tr->pid_full;
            }
        }
        (*out)[(size_t)r * 4u + 0u] = (float)rt_min;
        (*out)[(size_t)r * 4u + 1u] = (float)rt_max;
        (*out)[(size_t)r * 4u + 2u] = rt_th;
        (*out)[(size_t)r * 4u + 3u] = rt_full;
    }
    return base_te.enabled && !pol.think_exit_by_route.empty();
}
#endif

void ensure_bundle_loaded_locked(const char* opt_bundle, const char* opt_profile) {
    if (!g_rt_bundle.loaded) {
        const char* env_b = std::getenv("OPENCAST_BUNDLE");
        const std::string cand = (env_b && *env_b) ? std::string(env_b)
                               : ((opt_bundle && *opt_bundle) ? std::string(opt_bundle) : std::string());
        if (cand.empty()) return;
        if (g_rt_bundle.attempted && g_rt_bundle.path == cand) return;
        g_rt_bundle.attempted = true;
        g_rt_bundle.path      = cand;
        std::string err;
        if (ocast::load_file(g_rt_bundle.path, &g_rt_bundle.file, &err) != 0) {
            std::fprintf(stderr, "opencast: failed to load bundle '%s': %s\n",
                         g_rt_bundle.path.c_str(), err.c_str());
            return;
        }
        g_rt_bundle.loaded = true;
        const char* eff_env = std::getenv("OPENCAST_EFFORT");
        g_rt_bundle.active_effort = (eff_env && *eff_env) ? str_to_lower(eff_env) : std::string();
        g_rt_bundle.think_exit = ocast::resolve_runtime_think_exit(g_rt_bundle.file.policy,
                                                                   g_rt_bundle.active_effort);
        const char* prof_env = std::getenv("OPENCAST_PROFILE");
        std::string req_prof = (prof_env && *prof_env) ? std::string(prof_env) : std::string();
        if (req_prof.empty() && opt_profile && *opt_profile && str_to_lower(opt_profile) != "auto") {
            req_prof = opt_profile;
        }
        const ocast::ProfilePolicy* pp =
            g_rt_bundle.file.policy.resolve_profile(req_prof, false, g_rt_bundle.active_effort);
        if (pp) {
            g_rt_bundle.profile        = *pp;
            g_rt_bundle.active_profile = pp->name;
        } else {
            g_rt_bundle.active_profile = g_rt_bundle.file.policy.default_profile;
        }
        std::fprintf(stderr,
                     "opencast: loaded bundle %s (%zu tensors, low_rank_rank=%d, k_protos=%d, "
                     "route_te=%d, ttc=%d, profile=%s, effort=%s)\n",
                     g_rt_bundle.path.c_str(), g_rt_bundle.file.tensors.size(),
                     g_rt_bundle.file.policy.low_rank_rank, g_rt_bundle.file.policy.k_protos,
                     (int)(!g_rt_bundle.file.policy.think_exit_by_route.empty()),
                     (int)g_rt_bundle.file.policy.multi_stream_ttc.enabled,
                     g_rt_bundle.active_profile.c_str(),
                     g_rt_bundle.active_effort.empty() ? "default" : g_rt_bundle.active_effort.c_str());
    } else if (opt_profile && *opt_profile && str_to_lower(opt_profile) != "auto") {
        const char* prof_env = std::getenv("OPENCAST_PROFILE");
        if (!prof_env || !*prof_env) {
            if (const auto* pp = g_rt_bundle.file.policy.resolve_profile(opt_profile, false, g_rt_bundle.active_effort)) {
                g_rt_bundle.profile        = *pp;
                g_rt_bundle.active_profile = pp->name;
            }
        }
    }
}

void ensure_ttc_gateway_started_locked(const RadParam* p, int np, int rank) {
    if (rank != 0 || g_ttc_gateway.running() || !g_rt_bundle.loaded) return;
    int64_t ttc_port = 0;
    if (const char* ep = std::getenv("OPENCAST_TTC_PORT"); ep && *ep) {
        ttc_port = std::strtoll(ep, nullptr, 10);
    } else if (p && np > 0) {
        ttc_port = param_i(p, np, "option.ttc-port", 0);
    }
    if (ttc_port <= 0 || ttc_port > 65535) return;

    std::string ttc_host = "127.0.0.1";
    if (const char* eh = std::getenv("OPENCAST_TTC_HOST"); eh && *eh) {
        ttc_host = eh;
    } else if (const char* oh = param_s(p, np, "option.ttc-host"); oh && *oh) {
        ttc_host = oh;
    }

    std::string backend_spec = "127.0.0.1:8080";
    if (const char* eb = std::getenv("OPENCAST_BACKEND"); eb && *eb) {
        backend_spec = eb;
    } else if (const char* ob = param_s(p, np, "option.backend"); ob && *ob) {
        backend_spec = ob;
    }

    ocast::TtcGatewayConfig cfg;
    cfg.listen_host          = ttc_host;
    cfg.listen_port          = (int)ttc_port;
    cfg.in_process_telemetry = true;
    if (!ocast::parse_host_port_endpoint(backend_spec, "127.0.0.1",
                                         &cfg.backend_host, &cfg.backend_port)) {
        std::fprintf(stderr, "opencast: invalid backend endpoint '%s' for embedded TTC gateway\n",
                     backend_spec.c_str());
        return;
    }

    std::string err;
    if (!g_ttc_gateway.start(cfg, g_rt_bundle.file.policy, &err)) {
        std::fprintf(stderr, "opencast: failed to start embedded TTC gateway on %s:%d: %s\n",
                     cfg.listen_host.c_str(), cfg.listen_port, err.c_str());
        return;
    }
    std::fprintf(stderr,
                 "opencast: started embedded Multi-Stream TTC gateway on http://%s:%d -> backend http://%s:%d "
                 "(n_streams=%d, routes=%zu)\n",
                 cfg.listen_host.c_str(), g_ttc_gateway.bound_port(),
                 cfg.backend_host.c_str(), cfg.backend_port,
                 g_rt_bundle.file.policy.multi_stream_ttc.n_streams,
                 g_rt_bundle.file.policy.multi_stream_ttc.routes.size());
}

#ifdef OCAST_WITH_HIP
struct LayerGpuBuffers {
    float* d_v          = nullptr;
    float* d_ecfg       = nullptr;
    float* d_lr_u       = nullptr;
    float* d_lr_v       = nullptr;
    float* d_lr_b       = nullptr;
    float* d_exp_rho    = nullptr;
    float* d_exp_sscale = nullptr;
    float* d_tv         = nullptr;
    float* d_tv2        = nullptr;
    float* d_gsteer     = nullptr;
};

struct DeviceBundle {
    int                             device_id     = -1;
    int64_t                         n             = 0;
    int64_t                         hc            = 1;
    int32_t                         n_routes      = 0;
    int32_t                         n_experts     = 0;
    int32_t                         n_gates       = 0;
    int32_t                         lr_rank       = 0;
    int32_t                         k_protos      = 1;
    int32_t                         ood_rank         = 0;
    int32_t                         primary_pid_gate = 0;
    int32_t                         loop_pid_gate    = 0;
    float                           ood_max          = -1.0f;
    float                           min_margin       = 0.0f;
    float*                          d_rtbl           = nullptr;
    float*                          d_ood_b          = nullptr;
    float*                          d_ood_is         = nullptr;
    float*                          d_gtbl           = nullptr;
    float*                          d_gcfg           = nullptr;
    float*                          d_gate_rho       = nullptr;
    float*                          d_gate_sscale    = nullptr;
    /* v6.2 per-slot long-context / OOD attenuation & residual loop-breaker buffers. */
    float*                          d_slot_ood_scale   = nullptr;
    int32_t*                        d_slot_pos         = nullptr;
    int32_t*                        d_slot_proposed    = nullptr;
    float*                          d_row_fp           = nullptr;
    float*                          d_slot_fp_ring     = nullptr;
    int32_t*                        d_slot_fp_len      = nullptr;
    int32_t*                        d_slot_fp_proposed = nullptr;
    /* v6.3 out-of-tree think_exit_by_route, route telemetry, and TTC judge pinning. */
    int32_t                         has_route_te       = 0;
    float*                          d_route_te_cfg     = nullptr;
    int32_t*                        d_slot_route       = nullptr;
    int32_t*                        d_slot_skip_answer = nullptr;
    float*                          d_slot_true_pid    = nullptr;
    ocast::RouteTelemetryShared*    d_telem            = nullptr;
    /* v6.4 deterministic layer stride table, dual-probe latch, EMA/hysteresis, guards, inhibition, dual router. */
    ocast::LayerStrideTable         layer_table;
    uint32_t                        cond_probe_mask      = 0;
    uint32_t                        require_cond_gmask   = 0;
    int32_t                         require_cond_experts = 0;
    int32_t                         cond_mode_and        = 0;
    uint32_t*                       d_slot_cond_latch    = nullptr;
    int32_t                         has_gate_ema         = 0;
    float*                          d_gate_ema_cfg       = nullptr;
    float*                          d_slot_ema_hist      = nullptr;
    uint32_t*                       d_exp_guard_mask     = nullptr;
    uint32_t*                       d_gate_guard_mask    = nullptr;
    uint32_t*                       d_slot_guard_flags   = nullptr;
    float*                          d_gate_inhibit       = nullptr;
    int32_t                         has_think_router     = 0;
    float*                          d_think_rtbl         = nullptr;
    int32_t*                        d_slot_think_route   = nullptr;
    /* v6.5 Multi-View SiLU Residual-MLP router, Top-2 geodesic soft-blending, and Difficulty Value-Head. */
    int32_t                         has_ml_router        = 0;
    int32_t                         mlp_d_proj           = 0;
    int32_t                         mlp_d_hid            = 0;
    int32_t                         mlp_ctx_samples      = 16;
    int32_t                         mlp_has_val_head     = 0;
    int32_t                         mlp_soft_topk        = 1;
    int32_t                         mlp_has_min_active   = 0;
    float                           mlp_scale            = 1.0f;
    float                           mlp_soft_temp        = 1.0f;
    float                           mlp_soft_min_prob    = 0.22f;
    float                           mlp_min_active_score = 0.0f;
    float                           mlp_unstarve_thresh  = 0.0f;
    float*                          d_mlp_tbl            = nullptr;
    int32_t*                        d_slot_blend_route2  = nullptr;
    float*                          d_slot_blend_w2      = nullptr;
    float*                          d_slot_difficulty    = nullptr;
    int32_t                         has_early_router     = 0;
    int32_t                         early_probe_gate     = -1;
    float*                          d_early_rtbl         = nullptr;
    float*                          d_slot_early_proj    = nullptr;
    int32_t*                        d_slot_has_early     = nullptr;
    std::map<int32_t, LayerGpuBuffers> layers;
    /* Ascending layer schedules per op kind (exact match to Radiance HcProject::declare). */
    std::vector<int32_t>            op_layers[OPENCAST_N_OPS];
    /* Per-op layer cursor fallback when explicit layer_idx & device stride are absent. */
    int32_t                         next_layer_idx[OPENCAST_N_OPS] = { 0, 0, 0, 0, 0, 0 };
    int64_t                         last_M[OPENCAST_N_OPS]         = { -1, -1, -1, -1, -1, -1 };
    int                             refcount   = 0;
};

std::map<int, DeviceBundle*> g_dev_bundles;
ocast::RouteTelemetryShared* g_telem_host = nullptr;

float* hip_upload_f32(const std::vector<float>& host) {
    if (host.empty()) return nullptr;
    float* d = nullptr;
    const size_t bytes = host.size() * sizeof(float);
    if (hipMalloc(&d, bytes) != hipSuccess) return nullptr;
    if (hipMemcpy(d, host.data(), bytes, hipMemcpyHostToDevice) != hipSuccess) {
        (void)hipFree(d);
        return nullptr;
    }
    return d;
}

uint32_t* hip_upload_u32(const std::vector<uint32_t>& host) {
    if (host.empty()) return nullptr;
    uint32_t* d = nullptr;
    const size_t bytes = host.size() * sizeof(uint32_t);
    if (hipMalloc(&d, bytes) != hipSuccess) return nullptr;
    if (hipMemcpy(d, host.data(), bytes, hipMemcpyHostToDevice) != hipSuccess) {
        (void)hipFree(d);
        return nullptr;
    }
    return d;
}

void free_device_bundle(DeviceBundle* db) {
    if (!db) return;
    int prev = -1;
    (void)hipGetDevice(&prev);
    if (db->device_id >= 0) (void)hipSetDevice(db->device_id);
    if (db->d_rtbl)        (void)hipFree(db->d_rtbl);
    if (db->d_ood_b)       (void)hipFree(db->d_ood_b);
    if (db->d_ood_is)      (void)hipFree(db->d_ood_is);
    if (db->d_gtbl)        (void)hipFree(db->d_gtbl);
    if (db->d_gcfg)        (void)hipFree(db->d_gcfg);
    if (db->d_gate_rho)         (void)hipFree(db->d_gate_rho);
    if (db->d_gate_sscale)      (void)hipFree(db->d_gate_sscale);
    if (db->d_slot_ood_scale)   (void)hipFree(db->d_slot_ood_scale);
    if (db->d_slot_pos)         (void)hipFree(db->d_slot_pos);
    if (db->d_slot_proposed)    (void)hipFree(db->d_slot_proposed);
    if (db->d_row_fp)           (void)hipFree(db->d_row_fp);
    if (db->d_slot_fp_ring)     (void)hipFree(db->d_slot_fp_ring);
    if (db->d_slot_fp_len)      (void)hipFree(db->d_slot_fp_len);
    if (db->d_slot_fp_proposed) (void)hipFree(db->d_slot_fp_proposed);
    if (db->d_route_te_cfg)     (void)hipFree(db->d_route_te_cfg);
    if (db->d_slot_route)       (void)hipFree(db->d_slot_route);
    if (db->d_slot_skip_answer) (void)hipFree(db->d_slot_skip_answer);
    if (db->d_slot_true_pid)    (void)hipFree(db->d_slot_true_pid);
    if (db->d_slot_cond_latch)  (void)hipFree(db->d_slot_cond_latch);
    if (db->d_gate_ema_cfg)     (void)hipFree(db->d_gate_ema_cfg);
    if (db->d_slot_ema_hist)    (void)hipFree(db->d_slot_ema_hist);
    if (db->d_exp_guard_mask)   (void)hipFree(db->d_exp_guard_mask);
    if (db->d_gate_guard_mask)  (void)hipFree(db->d_gate_guard_mask);
    if (db->d_slot_guard_flags) (void)hipFree(db->d_slot_guard_flags);
    if (db->d_gate_inhibit)     (void)hipFree(db->d_gate_inhibit);
    if (db->d_think_rtbl)        (void)hipFree(db->d_think_rtbl);
    if (db->d_slot_think_route)  (void)hipFree(db->d_slot_think_route);
    if (db->d_mlp_tbl)           (void)hipFree(db->d_mlp_tbl);
    if (db->d_slot_blend_route2) (void)hipFree(db->d_slot_blend_route2);
    if (db->d_slot_blend_w2)     (void)hipFree(db->d_slot_blend_w2);
    if (db->d_slot_difficulty)   (void)hipFree(db->d_slot_difficulty);
    if (db->d_early_rtbl)        (void)hipFree(db->d_early_rtbl);
    if (db->d_slot_early_proj)   (void)hipFree(db->d_slot_early_proj);
    if (db->d_slot_has_early)    (void)hipFree(db->d_slot_has_early);
    for (auto& kv : db->layers) {
        auto& lb = kv.second;
        if (lb.d_v)          (void)hipFree(lb.d_v);
        if (lb.d_ecfg)       (void)hipFree(lb.d_ecfg);
        if (lb.d_lr_u)       (void)hipFree(lb.d_lr_u);
        if (lb.d_lr_v)       (void)hipFree(lb.d_lr_v);
        if (lb.d_lr_b)       (void)hipFree(lb.d_lr_b);
        if (lb.d_exp_rho)    (void)hipFree(lb.d_exp_rho);
        if (lb.d_exp_sscale) (void)hipFree(lb.d_exp_sscale);
        if (lb.d_tv)         (void)hipFree(lb.d_tv);
        if (lb.d_tv2)        (void)hipFree(lb.d_tv2);
        if (lb.d_gsteer)     (void)hipFree(lb.d_gsteer);
    }
    if (prev >= 0 && prev != db->device_id) (void)hipSetDevice(prev);
    delete db;
}

using ocast::parse_inject_mode_code;

inline bool mul_u64_ok(uint64_t a, uint64_t b, uint64_t* out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    *out = a * b;
    return true;
}

inline bool add_u64_ok(uint64_t a, uint64_t b, uint64_t* out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    *out = a + b;
    return true;
}

inline bool checked_tensor_numel(const ocast::TensorEntry& t, uint64_t* out) {
    if (t.ndim < 1 || t.ndim > 4) return false;
    uint64_t total = 1;
    for (uint8_t i = 0; i < t.ndim; ++i) {
        if (t.dims[i] == 0) return false;
        if (!mul_u64_ok(total, (uint64_t)t.dims[i], &total)) return false;
    }
    *out = total;
    return true;
}

inline bool read_tensor_exact_f32(const ocast::BundleFile& bf,
                                  const ocast::TensorEntry& t,
                                  uint64_t expected_elems,
                                  std::vector<float>* out,
                                  std::string* err) {
    uint64_t actual = 0;
    if (expected_elems == 0 ||
        !checked_tensor_numel(t, &actual) ||
        actual != expected_elems ||
        expected_elems > (uint64_t)std::numeric_limits<size_t>::max() / sizeof(float)) {
        return false;
    }
    if (ocast::read_tensor_f32(bf, t, out, err) != 0) return false;
    return out->size() == (size_t)expected_elems;
}

DeviceBundle* get_or_upload_device_bundle(int dev) {
    auto it = g_dev_bundles.find(dev);
    if (it != g_dev_bundles.end()) {
        it->second->refcount++;
        return it->second;
    }
    if (!g_rt_bundle.loaded) return nullptr;
    const ocast::BundleFile& bf = g_rt_bundle.file;
    const ocast::BundlePolicy& pol = bf.policy;
    const ocast::TensorEntry* r_mu_t = bf.find("router.mu");
    const ocast::TensorEntry* ref_t  = r_mu_t ? r_mu_t : bf.find("tgate.mu");
    if (!ref_t || ref_t->ndim < 1) return nullptr;
    const int64_t hc = pol.hc > 0 ? pol.hc : 1;
    const int64_t n  = (int64_t)ref_t->dims[ref_t->ndim - 1];
    uint64_t hn_u64 = 0;
    if (hc <= 0 || n <= 0 ||
        !mul_u64_ok((uint64_t)hc, (uint64_t)n, &hn_u64) ||
        hn_u64 > (uint64_t)std::numeric_limits<int64_t>::max() ||
        hn_u64 > (uint64_t)std::numeric_limits<size_t>::max() / sizeof(float)) {
        return nullptr;
    }
    const int64_t hn = (int64_t)hn_u64;

    auto* db = new DeviceBundle();
    db->device_id  = dev;
    db->n          = n;
    db->hc         = hc;
    db->n_routes   = pol.n_routes;
    db->n_experts  = pol.n_experts;
    db->n_gates    = (int32_t)pol.token_gates.size();
    db->lr_rank    = pol.low_rank_rank;
    db->k_protos   = pol.k_protos > 0 ? pol.k_protos : 1;
    db->ood_rank   = pol.ood_rank;
    db->ood_max    = pol.ood_max_dist;
    db->min_margin = pol.min_margin;
    db->refcount   = 1;

    std::string err;
    /* 1. Upload router table: [mu (hn), w (n_routes * hn), bias (n_routes)] */
    if (const auto* r_w_t = bf.find("router.w"); r_mu_t && r_w_t && db->n_routes > 0) {
        uint64_t w_elems = 0, rtbl_elems = 0;
        const bool dims_ok =
            mul_u64_ok((uint64_t)db->n_routes, hn_u64, &w_elems) &&
            add_u64_ok(hn_u64, w_elems, &rtbl_elems) &&
            add_u64_ok(rtbl_elems, (uint64_t)db->n_routes, &rtbl_elems) &&
            rtbl_elems <= (uint64_t)std::numeric_limits<size_t>::max() / sizeof(float);
        std::vector<float> mu_v, w_v;
        if (dims_ok &&
            read_tensor_exact_f32(bf, *r_mu_t, hn_u64, &mu_v, &err) &&
            read_tensor_exact_f32(bf, *r_w_t, w_elems, &w_v, &err)) {
            std::vector<float> rtbl;
            rtbl.reserve((size_t)rtbl_elems);
            rtbl.insert(rtbl.end(), mu_v.begin(), mu_v.end());
            rtbl.insert(rtbl.end(), w_v.begin(), w_v.end());
            for (int32_t r = 0; r < db->n_routes; ++r) {
                rtbl.push_back(r < (int32_t)pol.router_bias.size() ? pol.router_bias[r] : 0.0f);
            }
            db->d_rtbl = hip_upload_f32(rtbl);
        } else {
            std::fprintf(stderr, "opencast: rejecting malformed router.mu/router.w (expected %llu and %llu floats)\n",
                         (unsigned long long)hn_u64, (unsigned long long)w_elems);
        }
    }
    /* v6.4 optional factorized thinking-phase router table: [think_mu (hn), think_w (n_routes*hn), think_bias (n_routes)] */
    if (const auto* r_tw_t = bf.find("router.think_w"); r_tw_t && db->n_routes > 0) {
        const auto* r_tmu_t = bf.find("router.think_mu");
        if (!r_tmu_t) r_tmu_t = r_mu_t;
        uint64_t tw_elems = 0, trtbl_elems = 0;
        const bool dims_ok =
            mul_u64_ok((uint64_t)db->n_routes, hn_u64, &tw_elems) &&
            add_u64_ok(hn_u64, tw_elems, &trtbl_elems) &&
            add_u64_ok(trtbl_elems, (uint64_t)db->n_routes, &trtbl_elems) &&
            trtbl_elems <= (uint64_t)std::numeric_limits<size_t>::max() / sizeof(float);
        std::vector<float> tmu_v, tw_v;
        if (r_tmu_t && dims_ok &&
            read_tensor_exact_f32(bf, *r_tmu_t, hn_u64, &tmu_v, &err) &&
            read_tensor_exact_f32(bf, *r_tw_t, tw_elems, &tw_v, &err)) {
            std::vector<float> trtbl;
            trtbl.reserve((size_t)trtbl_elems);
            trtbl.insert(trtbl.end(), tmu_v.begin(), tmu_v.end());
            trtbl.insert(trtbl.end(), tw_v.begin(), tw_v.end());
            const auto& tb_src = !pol.think_router_bias.empty() ? pol.think_router_bias : pol.router_bias;
            for (int32_t r = 0; r < db->n_routes; ++r) {
                trtbl.push_back(r < (int32_t)tb_src.size() ? tb_src[r] : 0.0f);
            }
            db->d_think_rtbl     = hip_upload_f32(trtbl);
            db->has_think_router = (db->d_think_rtbl != nullptr) ? 1 : 0;
        }
    }
    if (const auto* ob = bf.find("router.ood_basis"); ob && db->ood_rank > 0) {
        uint64_t ood_elems = 0;
        std::vector<float> v;
        if (mul_u64_ok((uint64_t)db->ood_rank, hn_u64, &ood_elems) &&
            read_tensor_exact_f32(bf, *ob, ood_elems, &v, &err)) {
            db->d_ood_b = hip_upload_f32(v);
        } else {
            std::fprintf(stderr, "opencast: rejecting malformed router.ood_basis (expected %llu floats)\n",
                         (unsigned long long)ood_elems);
        }
    }
    const auto* ois = bf.find("router.ood_inv_std");
    if (!ois) ois = bf.find("router.ood_whiten");
    if (ois) {
        std::vector<float> v;
        if (read_tensor_exact_f32(bf, *ois, hn_u64, &v, &err)) {
            db->d_ood_is = hip_upload_f32(v);
        } else {
            std::fprintf(stderr, "opencast: rejecting malformed %s (expected %llu floats)\n",
                         ois->name.c_str(), (unsigned long long)hn_u64);
        }
    }
    /* v6.5 Multi-View SiLU Residual-MLP router + Top-2 Soft-Blending + Difficulty Value-Head. */
    const bool ml_router_explicitly_disabled = pol.ml_router.has_enabled_field && !pol.ml_router.enabled;
    if (!ml_router_explicitly_disabled && (pol.ml_router.enabled || bf.find("router.mlp_p") != nullptr)) {
        std::vector<float> mlp_tbl;
        int32_t dp = 0, dh = 0;
        bool has_val = false;
        if (ocast::pack_ml_router_table(bf, hn, &mlp_tbl, &dp, &dh, &has_val)) {
            db->d_mlp_tbl = hip_upload_f32(mlp_tbl);
            if (db->d_mlp_tbl != nullptr) {
                db->has_ml_router        = 1;
                db->mlp_d_proj           = dp;
                db->mlp_d_hid            = dh;
                db->mlp_ctx_samples      = std::max<int32_t>(1, std::min<int32_t>(OPENCAST_MLP_MAX_CTX, pol.ml_router.ctx_samples));
                db->mlp_has_val_head     = has_val ? 1 : 0;
                db->mlp_soft_topk        = pol.ml_router.soft_topk;
                db->mlp_has_min_active   = pol.ml_router.has_min_active_score ? 1 : 0;
                db->mlp_scale            = pol.ml_router.mlp_scale;
                db->mlp_soft_temp        = pol.ml_router.soft_temp > 0.0f ? pol.ml_router.soft_temp : 1.0f;
                db->mlp_soft_min_prob    = pol.ml_router.soft_min_prob;
                db->mlp_min_active_score = pol.ml_router.min_active_score;
                db->mlp_unstarve_thresh  = pol.ml_router.unstarve_hard_threshold;
                if (pol.ml_router.early_probe_gate >= 0 &&
                    pol.ml_router.early_probe_gate < db->n_gates) {
                    std::vector<float> early_tbl;
                    if (ocast::pack_early_router_table(bf, hn, dp, &early_tbl)) {
                        db->d_early_rtbl = hip_upload_f32(early_tbl);
                        const size_t ep_elems =
                            (size_t)OPENCAST_MAX_PLUGIN_SLOTS * (size_t)OPENCAST_MLP_MAX_PROJ;
                        if (db->d_early_rtbl != nullptr &&
                            hipMalloc(&db->d_slot_early_proj, ep_elems * sizeof(float)) == hipSuccess &&
                            hipMalloc(&db->d_slot_has_early,
                                      (size_t)OPENCAST_MAX_PLUGIN_SLOTS * sizeof(int32_t)) == hipSuccess) {
                            (void)hipMemset(db->d_slot_early_proj, 0, ep_elems * sizeof(float));
                            (void)hipMemset(db->d_slot_has_early, 0,
                                            (size_t)OPENCAST_MAX_PLUGIN_SLOTS * sizeof(int32_t));
                            db->has_early_router = 1;
                            db->early_probe_gate = pol.ml_router.early_probe_gate;
                        }
                    }
                }
            }
        } else if (pol.ml_router.soft_topk >= 2 || pol.ml_router.has_min_active_score) {
            /* Allow Top-2 soft-blending / min_active_score even without MLP weights if requested. */
            db->mlp_soft_topk        = pol.ml_router.soft_topk;
            db->mlp_has_min_active   = pol.ml_router.has_min_active_score ? 1 : 0;
            db->mlp_soft_temp        = pol.ml_router.soft_temp > 0.0f ? pol.ml_router.soft_temp : 1.0f;
            db->mlp_soft_min_prob    = pol.ml_router.soft_min_prob;
            db->mlp_min_active_score = pol.ml_router.min_active_score;
        }
    }

    /* 2. Upload multi-prototype token-gate table: [mu (G, hn), c_mp (G, K, hn)] + gcfg (G, 5) */
    if (db->n_gates > 0) {
        const auto* tmu_t = bf.find("tgate.mu");
        const auto* cmp_t = bf.find("tgate.c_mp");
        if (!cmp_t) cmp_t = bf.find("tgate.c");
        if (tmu_t && cmp_t) {
            const int32_t G = db->n_gates;
            const int32_t K = db->k_protos;
            uint64_t g_hn = 0, cmp_elems = 0, gtbl_elems = 0;
            uint64_t tmu_actual = 0, cmp_actual = 0;
            const bool shape_ok =
                mul_u64_ok((uint64_t)G, hn_u64, &g_hn) &&
                mul_u64_ok((uint64_t)K, g_hn, &cmp_elems) &&
                add_u64_ok(g_hn, cmp_elems, &gtbl_elems) &&
                gtbl_elems <= (uint64_t)std::numeric_limits<size_t>::max() / sizeof(float) &&
                checked_tensor_numel(*tmu_t, &tmu_actual) &&
                checked_tensor_numel(*cmp_t, &cmp_actual) &&
                (tmu_actual == g_hn || tmu_actual == hn_u64) &&
                (cmp_actual == cmp_elems);
            std::vector<float> tmu_v, cmp_v;
            if (shape_ok &&
                ocast::read_tensor_f32(bf, *tmu_t, &tmu_v, &err) == 0 &&
                ocast::read_tensor_f32(bf, *cmp_t, &cmp_v, &err) == 0 &&
                tmu_v.size() == (size_t)tmu_actual &&
                cmp_v.size() == (size_t)cmp_elems) {
                /* tgate.c_mp in .ocast is stored [G, K, hc, n]; kernel indexes:
                 *   mu[g]       at gtbl + g * hn
                 *   proto[g,kp] at gtbl + (G + g * K + kp) * hn  (i.e. [mu (G, hn), c_mp (G, K, hn)]). */
                std::vector<float> gtbl((size_t)gtbl_elems, 0.0f);
                if (tmu_v.size() == (size_t)g_hn) {
                    std::memcpy(gtbl.data(), tmu_v.data(), (size_t)g_hn * sizeof(float));
                } else {
                    for (int32_t g = 0; g < G; ++g) {
                        std::memcpy(gtbl.data() + (size_t)g * (size_t)hn_u64, tmu_v.data(),
                                    (size_t)hn_u64 * sizeof(float));
                    }
                }
                std::memcpy(gtbl.data() + (size_t)g_hn, cmp_v.data(),
                            cmp_v.size() * sizeof(float));
                db->d_gtbl = hip_upload_f32(gtbl);
            } else {
                std::fprintf(stderr,
                             "opencast: rejecting malformed tgate.mu/tgate.c_mp "
                             "(expected %llu or %llu, and %llu floats)\n",
                             (unsigned long long)g_hn, (unsigned long long)hn_u64,
                             (unsigned long long)cmp_elems);
            }
        }
        std::vector<float> gcfg((size_t)db->n_gates * 5, 0.0f);
        for (int32_t g = 0; g < db->n_gates; ++g) {
            const auto& gp = pol.token_gates[g];
            gcfg[g * 5 + 0] = gp.tau_lo;
            gcfg[g * 5 + 1] = gp.tau_hi;
            gcfg[g * 5 + 2] = gp.scale;
            gcfg[g * 5 + 3] = gp.sign;
            gcfg[g * 5 + 4] = (float)gp.phase_mask;
        }
        db->d_gcfg = hip_upload_f32(gcfg);
        /* Optional .ocast v2 per-gate [G, hc] rho & stream_scale tables. */
        auto load_gate_v2 = [&](const char* tname) -> float* {
            const auto* t = bf.find(tname);
            if (!t || t->ndim != 2 || (int64_t)t->dims[0] != db->n_gates || (int64_t)t->dims[1] != hc)
                return nullptr;
            std::vector<float> v;
            if (ocast::read_tensor_f32(bf, *t, &v, &err) != 0 ||
                v.size() != (size_t)db->n_gates * (size_t)hc)
                return nullptr;
            return hip_upload_f32(v);
        };
        db->d_gate_rho    = load_gate_v2("gate.rho");
        db->d_gate_sscale = load_gate_v2("gate.stream_scale");

        /* Determine lowest-layer gate (primary_pid_gate) so position tracking runs once/step before any add op. */
        int32_t best_gl = 1000000;
        int32_t best_g  = 0;
        for (int32_t g = 0; g < db->n_gates; ++g) {
            const int32_t gl = pol.token_gates[g].gate_layer >= 0 ? pol.token_gates[g].gate_layer : pol.tgate_gate_layer;
            if (gl >= 0 && gl < best_gl) {
                best_gl = gl;
                best_g  = g;
            }
        }
        db->primary_pid_gate = best_g;
        const auto& base_te  = g_rt_bundle.think_exit;
        db->loop_pid_gate    = (base_te.pid_gate_index >= 0 &&
                                base_te.pid_gate_index < db->n_gates)
                                   ? base_te.pid_gate_index
                                   : 0;

        /* v6.4 gate EMA + hysteresis config, guard masks, and cross-gate inhibition matrix. */
        if (pol.any_gate_ema_or_hysteresis()) {
            std::vector<float> ema_cfg((size_t)db->n_gates * 4u, 0.0f);
            for (int32_t g = 0; g < db->n_gates; ++g) {
                const auto& gp = pol.token_gates[(size_t)g];
                ema_cfg[(size_t)g * 4u + 0u] = gp.ema_alpha;
                ema_cfg[(size_t)g * 4u + 1u] = gp.has_hysteresis ? 1.0f : 0.0f;
                ema_cfg[(size_t)g * 4u + 2u] = gp.hyst_tau_on;
                ema_cfg[(size_t)g * 4u + 3u] = gp.hyst_tau_off;
            }
            db->d_gate_ema_cfg = hip_upload_f32(ema_cfg);
            const size_t ema_elems = (size_t)OPENCAST_MAX_PLUGIN_SLOTS *
                                     (size_t)RAD_CONTROL_VECTOR_MAX_TOKEN_GATES *
                                     (size_t)OPENCAST_PID_HIST_CAP * 2u;
            if (hipMalloc(&db->d_slot_ema_hist, ema_elems * sizeof(float)) == hipSuccess) {
                (void)hipMemset(db->d_slot_ema_hist, 0, ema_elems * sizeof(float));
            }
            db->has_gate_ema = (db->d_gate_ema_cfg != nullptr && db->d_slot_ema_hist != nullptr) ? 1 : 0;
        }

        bool any_gate_guard = false;
        std::vector<uint32_t> gguard((size_t)db->n_gates, 0u);
        for (int32_t g = 0; g < db->n_gates; ++g) {
            gguard[(size_t)g] = pol.token_gates[(size_t)g].guard_suspend_mask;
            if (gguard[(size_t)g] != 0u) any_gate_guard = true;
        }
        if (any_gate_guard) db->d_gate_guard_mask = hip_upload_u32(gguard);

        std::vector<float> inh_mat = pol.resolved_gate_inhibit_matrix();
        bool any_inh = false;
        for (size_t src = 0; src < (size_t)db->n_gates; ++src) {
            const float denom = std::max(std::fabs(pol.token_gates[src].scale), 1e-6f);
            for (size_t dst = 0; dst < (size_t)db->n_gates; ++dst) {
                float& w = inh_mat[src * (size_t)db->n_gates + dst];
                if (w > 0.0f) {
                    w /= denom;
                    any_inh = true;
                }
            }
        }
        if (any_inh) db->d_gate_inhibit = hip_upload_f32(inh_mat);
    }

    if (db->n_experts > 0 && !pol.expert_guard_suspend_mask.empty()) {
        std::vector<uint32_t> eguard((size_t)db->n_experts, 0u);
        bool any_exp_guard = false;
        for (int32_t e = 0; e < db->n_experts && (size_t)e < pol.expert_guard_suspend_mask.size(); ++e) {
            eguard[(size_t)e] = pol.expert_guard_suspend_mask[(size_t)e];
            if (eguard[(size_t)e] != 0u) any_exp_guard = true;
        }
        if (any_exp_guard) db->d_exp_guard_mask = hip_upload_u32(eguard);
    }
    db->cond_probe_mask      = pol.cond_probe_gate_mask();
    db->require_cond_gmask   = pol.require_cond_gate_mask();
    db->require_cond_experts = pol.require_cond_latch ? 1 : 0;
    db->cond_mode_and        = (pol.cond_mode == "and") ? 1 : 0;

    /* Allocate zero-copy mapped telemetry ring once per process for embedded TTC gateway. */
    if (!g_telem_host) {
        void* hptr = nullptr;
        if (hipHostMalloc(&hptr, sizeof(ocast::RouteTelemetryShared), hipHostMallocMapped) == hipSuccess &&
            hptr != nullptr) {
            g_telem_host = static_cast<ocast::RouteTelemetryShared*>(hptr);
            ocast::reset_route_telemetry(g_telem_host);
            ocast::set_active_route_telemetry(g_telem_host);
        }
    }
    if (g_telem_host) {
        void* dptr = nullptr;
        if (hipHostGetDevicePointer(&dptr, g_telem_host, 0) == hipSuccess) {
            db->d_telem = static_cast<ocast::RouteTelemetryShared*>(dptr);
        }
    }

    /* Allocate v6.2/v6.3 per-slot >64k/OOD attenuation, loop-breaker, and think_exit_by_route buffers. */
    {
        auto hip_alloc_zero_i32 = [](size_t cnt) -> int32_t* {
            int32_t* d = nullptr;
            if (hipMalloc(&d, cnt * sizeof(int32_t)) != hipSuccess) return nullptr;
            if (hipMemset(d, 0, cnt * sizeof(int32_t)) != hipSuccess) { (void)hipFree(d); return nullptr; }
            return d;
        };
        auto hip_alloc_zero_u32 = [](size_t cnt) -> uint32_t* {
            uint32_t* d = nullptr;
            if (hipMalloc(&d, cnt * sizeof(uint32_t)) != hipSuccess) return nullptr;
            if (hipMemset(d, 0, cnt * sizeof(uint32_t)) != hipSuccess) { (void)hipFree(d); return nullptr; }
            return d;
        };
        std::vector<float> ones((size_t)OPENCAST_MAX_PLUGIN_SLOTS, 1.0f);
        db->d_slot_ood_scale   = hip_upload_f32(ones);
        db->d_slot_pos         = hip_alloc_zero_i32((size_t)OPENCAST_MAX_PLUGIN_SLOTS);
        db->d_slot_proposed    = hip_alloc_zero_i32((size_t)OPENCAST_MAX_PLUGIN_SLOTS);
        db->d_slot_fp_len      = hip_alloc_zero_i32((size_t)OPENCAST_MAX_PLUGIN_SLOTS);
        db->d_slot_fp_proposed = hip_alloc_zero_i32((size_t)OPENCAST_MAX_PLUGIN_SLOTS);
        db->d_slot_skip_answer = hip_alloc_zero_i32((size_t)OPENCAST_MAX_PLUGIN_SLOTS);
        db->d_slot_cond_latch  = hip_alloc_zero_u32((size_t)OPENCAST_MAX_PLUGIN_SLOTS);
        db->d_slot_guard_flags = hip_alloc_zero_u32((size_t)OPENCAST_MAX_PLUGIN_SLOTS);
        {
            std::vector<int32_t> neg_ones((size_t)OPENCAST_MAX_PLUGIN_SLOTS, -1);
            if (hipMalloc(&db->d_slot_route, neg_ones.size() * sizeof(int32_t)) == hipSuccess) {
                (void)hipMemcpy(db->d_slot_route, neg_ones.data(),
                                neg_ones.size() * sizeof(int32_t), hipMemcpyHostToDevice);
            }
            if (hipMalloc(&db->d_slot_think_route, neg_ones.size() * sizeof(int32_t)) == hipSuccess) {
                (void)hipMemcpy(db->d_slot_think_route, neg_ones.data(),
                                neg_ones.size() * sizeof(int32_t), hipMemcpyHostToDevice);
            }
            if (hipMalloc(&db->d_slot_blend_route2, neg_ones.size() * sizeof(int32_t)) == hipSuccess) {
                (void)hipMemcpy(db->d_slot_blend_route2, neg_ones.data(),
                                neg_ones.size() * sizeof(int32_t), hipMemcpyHostToDevice);
            }
        }
        if (hipMalloc(&db->d_slot_blend_w2, (size_t)OPENCAST_MAX_PLUGIN_SLOTS * sizeof(float)) == hipSuccess) {
            (void)hipMemset(db->d_slot_blend_w2, 0, (size_t)OPENCAST_MAX_PLUGIN_SLOTS * sizeof(float));
        }
        if (hipMalloc(&db->d_slot_difficulty, (size_t)OPENCAST_MAX_PLUGIN_SLOTS * sizeof(float)) == hipSuccess) {
            (void)hipMemset(db->d_slot_difficulty, 0, (size_t)OPENCAST_MAX_PLUGIN_SLOTS * sizeof(float));
        }
        const size_t true_pid_elems = (size_t)OPENCAST_MAX_PLUGIN_SLOTS * (size_t)OPENCAST_PID_HIST_CAP * 2u;
        if (hipMalloc(&db->d_slot_true_pid, true_pid_elems * sizeof(float)) == hipSuccess) {
            (void)hipMemset(db->d_slot_true_pid, 0, true_pid_elems * sizeof(float));
        }
        std::vector<float> route_te;
        if (build_route_te_table(pol, g_rt_bundle.think_exit, &route_te)) {
            db->d_route_te_cfg = hip_upload_f32(route_te);
            db->has_route_te   = (db->d_route_te_cfg != nullptr) ? 1 : 0;
        }
        if (hipMalloc(&db->d_row_fp, (size_t)OPENCAST_MAX_ROW_FP * sizeof(float)) == hipSuccess) {
            (void)hipMemset(db->d_row_fp, 0, (size_t)OPENCAST_MAX_ROW_FP * sizeof(float));
        }
        const size_t ring_elems = (size_t)OPENCAST_MAX_PLUGIN_SLOTS * (size_t)OPENCAST_LOOP_RING_LEN;
        if (hipMalloc(&db->d_slot_fp_ring, ring_elems * sizeof(float)) == hipSuccess) {
            (void)hipMemset(db->d_slot_fp_ring, 0, ring_elems * sizeof(float));
        }
    }

    /* Optional .ocast v2 expert [L, X, hc] or [X, hc] rho & stream_scale tensors (sliced per layer below). */
    std::vector<float> exp_rho_all, exp_ss_all;
    const ocast::TensorEntry* exp_rho_t = bf.find("exp.rho");
    const ocast::TensorEntry* exp_ss_t  = bf.find("exp.stream_scale");
    if (exp_rho_t && ocast::read_tensor_f32(bf, *exp_rho_t, &exp_rho_all, &err) != 0) exp_rho_all.clear();
    if (exp_ss_t  && ocast::read_tensor_f32(bf, *exp_ss_t,  &exp_ss_all,  &err) != 0) exp_ss_all.clear();
    const int64_t cast_span_i64 =
        (pol.layer_last >= pol.layer_first)
            ? ((int64_t)pol.layer_last - (int64_t)pol.layer_first + 1)
            : 0;
    const int32_t cast_span = (cast_span_i64 > 0 && cast_span_i64 <= 1025)
                                  ? (int32_t)cast_span_i64
                                  : 0;
    auto upload_exp_v2_slice = [&](const ocast::TensorEntry* t, const std::vector<float>& all,
                                   int32_t lid, int32_t cast_li) -> float* {
        if (!t || all.empty() || db->n_experts <= 0) return nullptr;
        const size_t slice_elems = (size_t)db->n_experts * (size_t)hc;
        if (t->ndim == 2 && (int64_t)t->dims[0] == db->n_experts && (int64_t)t->dims[1] == hc &&
            all.size() == slice_elems) {
            return hip_upload_f32(all);
        }
        if (t->ndim == 3 && (int64_t)t->dims[1] == db->n_experts && (int64_t)t->dims[2] == hc) {
            const int32_t L = (int32_t)t->dims[0];
            int32_t li = -1;
            if (L == cast_span && cast_li >= 0 && cast_li < L) li = cast_li;
            else if (lid >= 0 && lid < L) li = lid;
            else if (cast_li >= 0 && cast_li < L) li = cast_li;
            if (li >= 0 && (size_t)(li + 1) * slice_elems <= all.size()) {
                std::vector<float> slice(all.begin() + (ptrdiff_t)((size_t)li * slice_elems),
                                         all.begin() + (ptrdiff_t)((size_t)(li + 1) * slice_elems));
                return hip_upload_f32(slice);
            }
        }
        return nullptr;
    };

    /* 3. Upload per-layer expert directions, low-rank U/V/b, ecfg, and Multi-Band token-gate dirs
     *    across the full union of CAST layers and per-gate layer ranges. */
    int32_t min_lid = 0, max_lid = -1;
    auto expand_range = [&](int32_t lo, int32_t hi) {
        if (hi < lo) return;
        if (max_lid < min_lid) { min_lid = lo; max_lid = hi; }
        else { min_lid = std::min(min_lid, lo); max_lid = std::max(max_lid, hi); }
    };
    if (pol.n_routes > 0 && pol.n_experts > 0) expand_range(pol.layer_first, pol.layer_last);
    int32_t tg_min = 0, tg_max = -1;
    for (int32_t g = 0; g < db->n_gates; ++g) {
        int32_t gf = 0, gl = -1;
        pol.resolve_gate_bounds(g, &gf, &gl);
        expand_range(gf, gl);
        if (gl >= gf) {
            if (tg_max < tg_min) { tg_min = gf; tg_max = gl; }
            else { tg_min = std::min(tg_min, gf); tg_max = std::max(tg_max, gl); }
        }
    }

    for (int64_t lid64 = std::max<int64_t>(0, min_lid);
         lid64 <= std::min<int64_t>(1024, max_lid); ++lid64) {
        const int32_t lid = (int32_t)lid64;
        const bool has_cast = pol.cast_active_for_layer(lid);
        const int32_t gmask = pol.gate_mask_for_layer(lid);
        const bool has_tg   = (gmask != 0);
        if (!has_cast && !has_tg) continue;

        LayerGpuBuffers lb;
        if (has_cast) {
            const int32_t cast_li = (int32_t)((int64_t)lid - (int64_t)pol.layer_first);
            uint64_t dir_elems = 0;
            const bool dir_dims_ok =
                db->n_experts > 0 &&
                mul_u64_ok((uint64_t)db->n_experts, hn_u64, &dir_elems);
            if (const auto* vt = bf.find("direction." + std::to_string(lid))) {
                std::vector<float> v;
                if (dir_dims_ok && read_tensor_exact_f32(bf, *vt, dir_elems, &v, &err)) {
                    lb.d_v = hip_upload_f32(v);
                } else {
                    std::fprintf(stderr, "opencast: rejecting malformed %s (expected %llu floats)\n",
                                 vt->name.c_str(), (unsigned long long)dir_elems);
                }
            }
            if (db->lr_rank > 0 && db->n_experts > 0) {
                uint64_t lrb_elems = 0, lruv_elems = 0;
                const bool lr_dims_ok =
                    mul_u64_ok((uint64_t)db->n_experts, (uint64_t)hc, &lrb_elems) &&
                    mul_u64_ok(lrb_elems, (uint64_t)db->lr_rank, &lrb_elems) &&
                    mul_u64_ok(lrb_elems, (uint64_t)n, &lruv_elems);
                if (const auto* ut = bf.find("lowrank.u." + std::to_string(lid))) {
                    std::vector<float> v;
                    if (lr_dims_ok && read_tensor_exact_f32(bf, *ut, lruv_elems, &v, &err)) {
                        lb.d_lr_u = hip_upload_f32(v);
                    } else {
                        std::fprintf(stderr, "opencast: rejecting malformed %s (expected %llu floats)\n",
                                     ut->name.c_str(), (unsigned long long)lruv_elems);
                    }
                }
                if (const auto* vt = bf.find("lowrank.v." + std::to_string(lid))) {
                    std::vector<float> v;
                    if (lr_dims_ok && read_tensor_exact_f32(bf, *vt, lruv_elems, &v, &err)) {
                        lb.d_lr_v = hip_upload_f32(v);
                    } else {
                        std::fprintf(stderr, "opencast: rejecting malformed %s (expected %llu floats)\n",
                                     vt->name.c_str(), (unsigned long long)lruv_elems);
                    }
                }
                if (const auto* bt = bf.find("lowrank.b." + std::to_string(lid))) {
                    std::vector<float> v;
                    if (lr_dims_ok && read_tensor_exact_f32(bf, *bt, lrb_elems, &v, &err)) {
                        lb.d_lr_b = hip_upload_f32(v);
                    } else {
                        std::fprintf(stderr, "opencast: rejecting malformed %s (expected %llu floats)\n",
                                     bt->name.c_str(), (unsigned long long)lrb_elems);
                    }
                }
            }
            if (db->n_experts > 0) {
                std::vector<float> ecfg((size_t)db->n_experts * 4, 0.0f);
                for (int32_t e = 0; e < db->n_experts; ++e) {
                    ocast::fill_expert_ecfg_row(pol, e, cast_li, &ecfg[(size_t)e * 4u]);
                }
                lb.d_ecfg = hip_upload_f32(ecfg);
                lb.d_exp_rho    = upload_exp_v2_slice(exp_rho_t, exp_rho_all, lid, cast_li);
                lb.d_exp_sscale = upload_exp_v2_slice(exp_ss_t,  exp_ss_all,  lid, cast_li);
            }
        }
        if (has_tg && db->n_gates > 0) {
            std::vector<float> tv((size_t)db->n_gates * (size_t)hn, 0.0f);
            std::vector<float> tv2((size_t)db->n_gates * (size_t)hn, 0.0f);
            bool any_tv2 = false;
            std::vector<float> gsteer((size_t)db->n_gates * 4, 0.0f);
            std::vector<float> combined_dv;
            bool has_combined = false;
            if (const auto* cdt = bf.find("tgate.dir." + std::to_string(lid))) {
                if (ocast::read_tensor_f32(bf, *cdt, &combined_dv, &err) == 0 &&
                    combined_dv.size() == (size_t)db->n_gates * (size_t)hn) {
                    has_combined = true;
                }
            }
            for (int32_t g = 0; g < db->n_gates; ++g) {
                const auto& gp = pol.token_gates[g];
                const bool in_band = ((gmask >> g) & 1) != 0;
                const auto* dt = in_band
                                     ? bf.find("tgate.dir.g" + std::to_string(g) + "." + std::to_string(lid))
                                     : nullptr;
                bool has_dir = false;
                if (dt) {
                    std::vector<float> dv;
                    if (ocast::read_tensor_f32(bf, *dt, &dv, &err) == 0 && dv.size() == (size_t)hn) {
                        std::memcpy(tv.data() + (size_t)g * (size_t)hn, dv.data(), (size_t)hn * sizeof(float));
                        has_dir = true;
                    }
                } else if (in_band && has_combined) {
                    std::memcpy(tv.data() + (size_t)g * (size_t)hn,
                                combined_dv.data() + (size_t)g * (size_t)hn,
                                (size_t)hn * sizeof(float));
                    has_dir = true;
                }
                if (in_band) {
                    if (const auto* dt2 = bf.find("tgate.dir2.g" + std::to_string(g) + "." + std::to_string(lid))) {
                        std::vector<float> dv2;
                        if (ocast::read_tensor_f32(bf, *dt2, &dv2, &err) == 0 && dv2.size() == (size_t)hn) {
                            std::memcpy(tv2.data() + (size_t)g * (size_t)hn, dv2.data(), (size_t)hn * sizeof(float));
                            any_tv2 = true;
                        }
                    }
                }
                /* Kernel gsteer layout: [active, mode, target, is_cos]. */
                const int gmode = parse_inject_mode_code(gp.inject_mode);
                float g_tgt = 0.0f;
                float g_cos = 0.0f;
                if (gmode == 5) {
                    g_tgt = gp.has_target_cos ? gp.target_cos : (gp.has_target_proj ? gp.target_proj : 1.0f);
                    g_cos = (gp.inject_mode == "subspace_project_norm") ? 1.0f : 0.0f;
                } else {
                    const bool g_is_cos = (gmode == 2 || gmode == 3) && (gp.has_target_cos || !gp.has_target_proj);
                    g_tgt = g_is_cos ? gp.target_cos : gp.target_proj;
                    g_cos = g_is_cos ? 1.0f : 0.0f;
                }
                gsteer[g * 4 + 0] = (in_band && has_dir) ? 1.0f : 0.0f;
                gsteer[g * 4 + 1] = (float)gmode;
                gsteer[g * 4 + 2] = g_tgt;
                gsteer[g * 4 + 3] = g_cos;
            }
            lb.d_tv     = hip_upload_f32(tv);
            if (any_tv2) lb.d_tv2 = hip_upload_f32(tv2);
            lb.d_gsteer = hip_upload_f32(gsteer);
        }
        db->layers[lid] = lb;
        if (lid >= 0 && lid < OPENCAST_MAX_MODEL_LAYERS) {
            auto& lv      = db->layer_table.layers[lid];
            lv.present    = true;
            lv.d_v        = lb.d_v;
            lv.d_ecfg     = lb.d_ecfg;
            lv.d_lr_u     = lb.d_lr_u;
            lv.d_lr_v     = lb.d_lr_v;
            lv.d_lr_b     = lb.d_lr_b;
            lv.d_exp_rho  = lb.d_exp_rho;
            lv.d_exp_sscale = lb.d_exp_sscale;
            lv.d_tv       = lb.d_tv;
            lv.d_tv2      = lb.d_tv2;
            lv.d_gsteer   = lb.d_gsteer;
        }
        if (has_cast && has_tg)      db->op_layers[4].push_back(lid);
        else if (has_cast)           db->op_layers[1].push_back(lid);
        else if (has_tg)             db->op_layers[3].push_back(lid);
    }

    db->layer_table.cast_layer_first   = pol.layer_first;
    db->layer_table.tgate_layer_first  = tg_min;
    db->layer_table.cast_stride_bytes  = (db->n_experts > 0) ? ((size_t)db->n_experts * (size_t)hn * sizeof(float)) : 0;
    db->layer_table.tgate_stride_bytes = (db->n_gates > 0)   ? ((size_t)db->n_gates   * (size_t)hn * sizeof(float)) : 0;

    g_dev_bundles[dev] = db;
    std::fprintf(stderr,
                 "opencast: uploaded .ocast to GPU %d (n=%lld, hc=%lld, routes=%d, experts=%d, gates=%d, r=%d, K=%d, cast=%d..%d, tgate=%d..%d, layers=%zu, profile=%s)\n",
                 dev, (long long)n, (long long)hc, db->n_routes, db->n_experts, db->n_gates,
                 db->lr_rank, db->k_protos, pol.layer_first, pol.layer_last, tg_min, tg_max,
                 db->layers.size(), g_rt_bundle.active_profile.c_str());
    return db;
}

template <int OP_KIND>
int opencast_init_dev_op(const RadParam* p, int np, int rank, int /*world*/, void** out_inst) {
    *out_inst = nullptr;
    std::lock_guard<std::mutex> lk(g_rt_mu);
    ensure_bundle_loaded_locked(param_s(p, np, "option.bundle"),
                                param_s(p, np, "option.profile"));
    if (!g_rt_bundle.loaded) return RAD_OK;

    const int64_t M  = param_i(p, np, "M", 0);
    const int64_t n  = param_i(p, np, "n", 0);
    const int64_t hc = param_i(p, np, "hc", 1);
    const auto& pol = g_rt_bundle.file.policy;
    const auto* ref_t = g_rt_bundle.file.find("router.mu");
    if (!ref_t) ref_t = g_rt_bundle.file.find("tgate.mu");
    if (!ref_t || ref_t->ndim < 1) return RAD_OK;
    const int64_t bn = (int64_t)ref_t->dims[ref_t->ndim - 1];
    if (OP_KIND == 5) {
        const int64_t ng = param_i(p, np, "n_gates", 0);
        if (ng != (int64_t)pol.token_gates.size()) return RAD_OK;
    } else {
        if (n != bn || hc != pol.hc) return RAD_OK;  /* Different model/test: fall back to RadArgs::t[]. */
        if ((OP_KIND == 0 || OP_KIND == 1 || OP_KIND == 4) &&
            param_i(p, np, "n_routes", 0) != (int64_t)pol.n_routes) return RAD_OK;
        if ((OP_KIND == 1 || OP_KIND == 4) &&
            param_i(p, np, "n_experts", 0) != (int64_t)pol.n_experts) return RAD_OK;
        if ((OP_KIND == 2 || OP_KIND == 3 || OP_KIND == 4) &&
            param_i(p, np, "n_gates", 0) != (int64_t)pol.token_gates.size()) return RAD_OK;
    }

    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return RAD_OK;
    DeviceBundle* db = get_or_upload_device_bundle(dev);
    if (!db) return RAD_OK;

    /* Start embedded TTC gateway once device 0's mapped telemetry ring is registered. */
    ensure_ttc_gateway_started_locked(p, np, rank);

    auto* bi = new ocast::BoundOpInstance();
    bi->op_kind              = OP_KIND;
    bi->device_id            = dev;
    bi->explicit_layer       = (int32_t)param_i(p, np, "layer_idx", -1);
    bi->n_routes             = db->n_routes;
    bi->n_experts            = db->n_experts;
    bi->n_gates              = db->n_gates;
    bi->layer_table          = &db->layer_table;
    bi->lr_rank              = db->lr_rank;
    bi->k_protos             = db->k_protos;
    bi->stream_mean_cos      = pol.use_stream_mean_cos ? 1 : 0;
    bi->ood_rank             = db->ood_rank;
    bi->primary_pid_gate     = db->primary_pid_gate;
    bi->loop_pid_gate        = db->loop_pid_gate;
    bi->ood_max_dist         = db->ood_max;
    bi->min_margin           = db->min_margin;
    bi->alpha_scale          = g_rt_bundle.profile.alpha_scale;
    bi->skip_answer          = g_rt_bundle.profile.skip_answer ? 1 : 0;
    bi->skip_think           = g_rt_bundle.profile.skip_think_steering ? 1 : 0;
    bi->d_slot_ood_scale     = db->d_slot_ood_scale;
    bi->d_slot_pos           = db->d_slot_pos;
    bi->d_slot_proposed      = db->d_slot_proposed;
    bi->d_row_fp             = db->d_row_fp;
    bi->d_slot_fp_ring       = db->d_slot_fp_ring;
    bi->d_slot_fp_len        = db->d_slot_fp_len;
    bi->d_slot_fp_proposed   = db->d_slot_fp_proposed;
    bi->has_route_te         = db->has_route_te;
    const auto& base_te      = g_rt_bundle.think_exit;
    bi->base_te_min          = base_te.min_think_tokens;
    bi->base_te_max          = base_te.max_think_tokens;
    bi->base_te_ramp         = base_te.ramp_tokens;
    bi->base_te_thresh       = base_te.pid_threshold;
    bi->base_te_full         = base_te.pid_full;
    bi->d_route_te_cfg       = db->d_route_te_cfg;
    bi->d_slot_route         = db->d_slot_route;
    bi->d_slot_skip_answer   = db->d_slot_skip_answer;
    bi->d_slot_true_pid      = db->d_slot_true_pid;
    bi->d_telem              = db->d_telem;
    bi->cond_probe_mask      = db->cond_probe_mask;
    bi->require_cond_gmask   = db->require_cond_gmask;
    bi->require_cond_experts = db->require_cond_experts;
    bi->cond_mode_and        = db->cond_mode_and;
    bi->d_slot_cond_latch    = db->d_slot_cond_latch;
    bi->has_gate_ema         = db->has_gate_ema;
    bi->d_gate_ema_cfg       = db->d_gate_ema_cfg;
    bi->d_slot_ema_hist      = db->d_slot_ema_hist;
    bi->d_exp_guard_mask     = db->d_exp_guard_mask;
    bi->d_gate_guard_mask    = db->d_gate_guard_mask;
    bi->d_slot_guard_flags   = db->d_slot_guard_flags;
    bi->d_gate_inhibit       = db->d_gate_inhibit;
    bi->has_think_router     = db->has_think_router;
    bi->d_think_rtbl         = db->d_think_rtbl;
    bi->d_slot_think_route   = db->d_slot_think_route;
    bi->has_ml_router        = db->has_ml_router;
    bi->mlp_d_proj           = db->mlp_d_proj;
    bi->mlp_d_hid            = db->mlp_d_hid;
    bi->mlp_ctx_samples      = db->mlp_ctx_samples;
    bi->mlp_has_val_head     = db->mlp_has_val_head;
    bi->mlp_soft_topk        = db->mlp_soft_topk;
    bi->mlp_has_min_active   = db->mlp_has_min_active;
    bi->mlp_scale            = db->mlp_scale;
    bi->mlp_soft_temp        = db->mlp_soft_temp;
    bi->mlp_soft_min_prob    = db->mlp_soft_min_prob;
    bi->mlp_min_active_score = db->mlp_min_active_score;
    bi->mlp_unstarve_thresh  = db->mlp_unstarve_thresh;
    bi->d_mlp_tbl            = db->d_mlp_tbl;
    bi->d_slot_blend_route2  = db->d_slot_blend_route2;
    bi->d_slot_blend_w2      = db->d_slot_blend_w2;
    bi->d_slot_difficulty    = db->d_slot_difficulty;
    bi->has_early_router     = db->has_early_router;
    bi->early_probe_gate     = db->early_probe_gate;
    bi->d_early_rtbl         = db->d_early_rtbl;
    bi->d_slot_early_proj    = db->d_slot_early_proj;
    bi->d_slot_has_early     = db->d_slot_has_early;

    if (OP_KIND == 0) {
        bi->layer         = (bi->explicit_layer >= 0) ? bi->explicit_layer : pol.router_layer;
        bi->d_rtbl        = db->d_rtbl;
        bi->d_ood_basis   = db->d_ood_b;
        bi->d_ood_inv_std = db->d_ood_is;
    } else if (OP_KIND == 2 || OP_KIND == 5) {
        const int32_t all_mask = (db->n_gates > 0) ? ((1 << db->n_gates) - 1) : 0;
        const int32_t emask    = (int32_t)param_i(p, np, "eval_mask", all_mask);
        int32_t ev_lid = pol.tgate_gate_layer >= 0 ? pol.tgate_gate_layer : pol.layer_first;
        for (int32_t g = 0; g < db->n_gates; ++g) {
            if (((emask >> g) & 1) != 0 && pol.token_gates[g].gate_layer >= 0) {
                ev_lid = pol.token_gates[g].gate_layer;
                break;
            }
        }
        bi->layer  = (bi->explicit_layer >= 0) ? bi->explicit_layer : ev_lid;
        bi->d_gtbl = db->d_gtbl;
        bi->d_gcfg = db->d_gcfg;
    } else {
        /* Layer-wise ops (cast_add=1, tgate_add=3, cast_tgate_add=4):
         * Prefer explicit `PIO("layer_idx")` when provided; otherwise initialize fallback cursor
         * and resolve exact layer_idx deterministically at launch via `db->layer_table` device
         * pointer stride arithmetic (`cv->dir` / `cv->tgate_dir`). */
        const auto& sched = db->op_layers[OP_KIND];
        int32_t lid = pol.layer_first;
        if (bi->explicit_layer >= 0) {
            lid = bi->explicit_layer;
        } else if (!sched.empty()) {
            const int32_t n_sched = (int32_t)sched.size();
            if (db->last_M[OP_KIND] >= 0 && M <= db->last_M[OP_KIND]) {
                db->next_layer_idx[OP_KIND] = (db->next_layer_idx[OP_KIND] + 1) % n_sched;
            }
            db->last_M[OP_KIND] = M;
            int32_t idx = db->next_layer_idx[OP_KIND];
            if ((OP_KIND == 3 || OP_KIND == 4) && db->n_gates > 0) {
                const int32_t all_mask = (1 << db->n_gates) - 1;
                const int32_t req_mask = (int32_t)param_i(p, np, "gate_mask", all_mask);
                if (req_mask > 0 && pol.gate_mask_for_layer(sched[idx]) != req_mask) {
                    for (int32_t off = 1; off < n_sched; ++off) {
                        const int32_t cand = (idx + off) % n_sched;
                        if (pol.gate_mask_for_layer(sched[cand]) == req_mask) {
                            idx = cand;
                            db->next_layer_idx[OP_KIND] = idx;
                            break;
                        }
                    }
                }
            }
            lid = sched[idx];
        } else {
            const int64_t raw_span =
                (pol.layer_last >= pol.layer_first)
                    ? ((int64_t)pol.layer_last - (int64_t)pol.layer_first + 1)
                    : 1;
            const int32_t n_layers = (int32_t)std::clamp<int64_t>(raw_span, 1, 1025);
            if (db->last_M[OP_KIND] >= 0 && M <= db->last_M[OP_KIND]) {
                db->next_layer_idx[OP_KIND] = (db->next_layer_idx[OP_KIND] + 1) % n_layers;
            }
            db->last_M[OP_KIND] = M;
            lid = (int32_t)std::min<int64_t>((int64_t)pol.layer_first + db->next_layer_idx[OP_KIND],
                                             (int64_t)std::numeric_limits<int32_t>::max());
        }
        bi->layer = lid;
        const auto lit = db->layers.find(lid);
        if (lit != db->layers.end()) {
            bi->d_v          = lit->second.d_v;
            bi->d_ecfg       = lit->second.d_ecfg;
            bi->d_lr_u       = lit->second.d_lr_u;
            bi->d_lr_v       = lit->second.d_lr_v;
            bi->d_lr_b       = lit->second.d_lr_b;
            bi->d_exp_rho    = lit->second.d_exp_rho;
            bi->d_exp_sscale = lit->second.d_exp_sscale;
            bi->d_tv         = lit->second.d_tv;
            bi->d_tv2        = lit->second.d_tv2;
            bi->d_gsteer     = lit->second.d_gsteer;
        }
        bi->d_gate_rho    = db->d_gate_rho;
        bi->d_gate_sscale = db->d_gate_sscale;
    }
    *out_inst = bi;
    return RAD_OK;
}

void opencast_fini_dev_op(void* inst) {
    if (!inst) return;
    auto* bi = static_cast<ocast::BoundOpInstance*>(inst);
    std::lock_guard<std::mutex> lk(g_rt_mu);
    auto it = g_dev_bundles.find(bi->device_id);
    if (it != g_dev_bundles.end()) {
        if (--(it->second->refcount) <= 0) {
            free_device_bundle(it->second);
            g_dev_bundles.erase(it);
        }
    }
    delete bi;
}
#endif

int opencast_init_host_op(const RadParam* p, int np, int rank, int /*world*/, void** out_inst) {
    *out_inst = nullptr;
    std::lock_guard<std::mutex> lk(g_rt_mu);
    ensure_bundle_loaded_locked(param_s(p, np, "option.bundle"),
                                param_s(p, np, "option.profile"));
    ensure_ttc_gateway_started_locked(p, np, rank);
    return RAD_OK;
}

void opencast_fini_host_op(void* /*inst*/) {}

}  /* namespace */

int opencast_schema_count() { return OPENCAST_N_OPS; }

const RadOpSchema* opencast_schema_at(int i) {
    if (i < 0 || i >= OPENCAST_N_OPS) return nullptr;
#ifdef OPENCAST_HAVE_RAD_OP_SCHEMAS
    static constexpr const char* kCanonicalOpNames[OPENCAST_N_OPS] = {
        "hc_cast_route", "hc_cast_add", "hc_token_gate_eval",
        "hc_token_gate_add", "hc_cast_tgate_add", "hc_token_gate_pid"
    };
    if (const RadOpSchema* sc = rad_op_schema_find(kCanonicalOpNames[i])) {
        return sc;
    }
#endif
    return &kSchemas[i];
}

int opencast_option_count() { return kNumPluginOptions; }

const RadOptionSpec* opencast_option_at(int i) {
    return (i >= 0 && i < kNumPluginOptions) ? &kPluginOptions[i] : nullptr;
}

RadKernelInfo opencast_make_row(int op, RadLaunchFn launch, int domain, int priority,
                                const char* name) {
    static constexpr const char* kOpNames[OPENCAST_N_OPS] = {
        "hc_cast_route", "hc_cast_add", "hc_token_gate_eval",
        "hc_token_gate_add", "hc_cast_tgate_add", "hc_token_gate_pid"
    };
    static constexpr const char* kComputes[OPENCAST_N_OPS] = {
        "CAST v4 deterministic last-row-wins sequence router with OOD whitening",
        "CAST v4 sequence-latched steering (additive, geodesic mode 3, low-rank mode 4)",
        "CAST v4 multi-prototype (K<=8) per-stream-mean cosine token-gate evaluator",
        "CAST v4 per-token multi-gate steering",
        "CAST v4 fused sequence-latched (incl. mode 4 low-rank) + per-token multi-gate steering",
        "CAST v6.2 rollback-exact leaky-PID controller with >64k attenuation & residual loop-breaker",
    };
    static const RadShapeFn kShapes[OPENCAST_N_OPS] = {
        shape_route, shape_cast_add, shape_tgate_eval,
        shape_tgate_add, shape_cast_tgate_add, shape_tgate_pid
    };
    RadKernelInfo r{};
    r.name      = name;
    r.op        = kOpNames[op];
    r.family    = "norm";
    r.computes  = kComputes[op];
    r.shape     = (op == 5) ? "any M, n_gates 1..8" : "any M, any n, hc 1..8";
    r.dtypes    = (op == 5) ? "f32/i32" : ((domain == RAD_DOMAIN_DEVICE) ? "bf16" : "bf16/f32/f16");
    r.domain    = domain;
    r.priority  = priority;
    if (domain == RAD_DOMAIN_DEVICE) {
        if (op != 5) {
            r.constraints   = kDevBf16Constraints;
            r.n_constraints = 1;
        }
#ifdef OCAST_WITH_HIP
        static const RadInitFn kInits[OPENCAST_N_OPS] = {
            opencast_init_dev_op<0>, opencast_init_dev_op<1>, opencast_init_dev_op<2>,
            opencast_init_dev_op<3>, opencast_init_dev_op<4>, opencast_init_dev_op<5>,
        };
        r.init = kInits[op];
        r.fini = opencast_fini_dev_op;
#endif
    } else {
        r.init = opencast_init_host_op;
        r.fini = opencast_fini_host_op;
    }
    r.launch    = launch;
    r.opd_shape = kShapes[op];
    return r;
}

namespace ocast {

int plugin_open() {
    std::lock_guard<std::mutex> lk(g_rt_mu);
    ensure_bundle_loaded_locked(nullptr, nullptr);
#ifndef OCAST_WITH_HIP
    ensure_ttc_gateway_started_locked(nullptr, 0, 0);
#endif
    return RAD_OK;
}

void plugin_close() {
    /* Stop embedded TTC gateway before acquiring g_rt_mu / freeing telemetry memory. */
    g_ttc_gateway.stop();
    std::lock_guard<std::mutex> lk(g_rt_mu);
    ocast::set_active_route_telemetry(nullptr);
#ifdef OCAST_WITH_HIP
    for (auto& kv : g_dev_bundles) free_device_bundle(kv.second);
    g_dev_bundles.clear();
    if (g_telem_host) {
        (void)hipHostFree(g_telem_host);
        g_telem_host = nullptr;
    }
#endif
    g_rt_bundle = RuntimeBundle{};
}

RuntimeBundle runtime_bundle() {
    std::lock_guard<std::mutex> lk(g_rt_mu);
    ensure_bundle_loaded_locked(nullptr, nullptr);
#ifndef OCAST_WITH_HIP
    ensure_ttc_gateway_started_locked(nullptr, 0, 0);
#endif
    return g_rt_bundle;
}

}  /* namespace ocast */
