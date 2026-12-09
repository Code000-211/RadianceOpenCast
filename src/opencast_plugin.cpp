/* opencast_plugin.cpp -- Radiance ABI-49 op schemas, shape hooks, and out-of-tree `.ocast` runtime. */
#include "opencast_plugin.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace {

#define PI(k)  { k, RAD_P_INT, RAD_REQUIRED, 0 }
#define PIO(k) { k, RAD_P_INT, RAD_OPTIONAL, 0 }
#define PF(k)  { k, RAD_P_F64, RAD_REQUIRED, 0 }
#define PFO(k) { k, RAD_P_F64, RAD_OPTIONAL, 0 }
#define PS(k)  { k, RAD_P_STR, RAD_REQUIRED, 0 }

const RadParamSpec kRouteParams[] = {
    PI("M"), PI("n"), PI("hc"), PI("n_routes"), PI("max_slots"),
    PFO("min_margin"), PS("dtype"),
    PIO("ood_rank"), PFO("ood_max_dist"), PIO("ood_norm"),
};

const RadParamSpec kCastAddParams[] = {
    PI("M"), PI("n"), PI("hc"), PI("n_routes"), PI("n_experts"),
    PI("max_slots"), PF("scale"), PS("dtype"), PIO("lr_rank"),
};

const RadParamSpec kTgateEvalParams[] = {
    PI("M"), PI("n"), PI("hc"), PI("n_gates"), PS("dtype"),
    PIO("eval_mask"), PIO("raw_mode"), PIO("k_protos"), PIO("stream_mean_cos"),
};

const RadParamSpec kCastTgateAddParams[] = {
    PI("M"), PI("n"), PI("hc"), PI("n_routes"), PI("n_experts"),
    PI("max_slots"), PI("n_gates"), PF("scale"), PF("tscale"), PS("dtype"),
    PIO("gate_mask"), PIO("lr_rank"),
};

#undef PI
#undef PIO
#undef PF
#undef PFO
#undef PS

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
    { "lr_u",      RAD_OPD_IN,    1 },
    { "lr_v",      RAD_OPD_IN,    1 },
    { "lr_b",      RAD_OPD_IN,    1 },
};

const RadOperandSpec kTgateEvalOperands[] = {
    { "h",         RAD_OPD_IN,  0 },
    { "gtbl",      RAD_OPD_IN,  0 },
    { "gcfg",      RAD_OPD_IN,  0 },
    { "on",        RAD_OPD_IN,  0 },
    { "row_gates", RAD_OPD_OUT, 0 },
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
    { "lr_u",      RAD_OPD_IN,    1 },
    { "lr_v",      RAD_OPD_IN,    1 },
    { "lr_b",      RAD_OPD_IN,    1 },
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
    { "hc_cast_tgate_add", kCastTgateAddParams, (int)(sizeof(kCastTgateAddParams)/sizeof(kCastTgateAddParams[0])),
      kCastTgateAddOperands, (int)(sizeof(kCastTgateAddOperands)/sizeof(kCastTgateAddOperands[0])),
      "CAST v4 fused sequence-latched (incl. mode 4 low-rank) and per-token multi-gate steering." },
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
        case 4: return ood_rank > 0 ? set_opd(out, RAD_F32, ood_rank, hc * n) : RAD_E_UNSUPPORTED;
        default: return RAD_E_UNSUPPORTED;
    }
}

int shape_cast_add(const RadParam* p, int np, int opd, RadOpdDesc* out) {
    const int64_t M = param_i(p, np, "M"), n = param_i(p, np, "n"), hc = param_i(p, np, "hc", 1);
    const int64_t nr = param_i(p, np, "n_routes"), ne = param_i(p, np, "n_experts");
    const int64_t ms = param_i(p, np, "max_slots"), lrr = param_i(p, np, "lr_rank", 0);
    const uint32_t dt = parse_dtype(p, np);
    if (M < 1 || n < 1 || hc < 1 || nr < 1 || ne < 1 || ms < 1 || lrr < 0 || lrr > 8 || dt == RAD_DT_INVALID)
        return RAD_E_UNSUPPORTED;
    switch (opd) {
        case 0: return set_opd(out, dt, M, hc * n);
        case 1: return set_opd(out, RAD_F32, ne * hc, n);
        case 2: return set_opd(out, RAD_I32, M, 0, RAD_FILL_INDEX, 1, 0);
        case 3: return set_opd(out, RAD_I32, ms, 0, RAD_FILL_INDEX, nr, -1);
        case 4: return set_opd(out, RAD_I32, nr * 3, 0, RAD_FILL_INDEX, ne, -1);
        case 6: case 7: return lrr > 0 ? set_opd(out, RAD_F32, ne * hc * lrr, n) : RAD_E_UNSUPPORTED;
        case 8: return lrr > 0 ? set_opd(out, RAD_F32, ne * hc * lrr) : RAD_E_UNSUPPORTED;
        default: return RAD_E_UNSUPPORTED;
    }
}

int shape_tgate_eval(const RadParam* p, int np, int opd, RadOpdDesc* out) {
    const int64_t M = param_i(p, np, "M"), n = param_i(p, np, "n"), hc = param_i(p, np, "hc", 1);
    const int64_t ng = param_i(p, np, "n_gates"), kp = param_i(p, np, "k_protos", 1);
    const uint32_t dt = parse_dtype(p, np);
    if (M < 1 || n < 1 || hc < 1 || ng < 1 || ng > 8 || kp < 1 || kp > 8 || dt == RAD_DT_INVALID)
        return RAD_E_UNSUPPORTED;
    switch (opd) {
        case 0: return set_opd(out, dt, M, hc * n);
        case 1: return set_opd(out, RAD_F32, (1 + kp) * ng * hc * n);
        case 2: return set_opd(out, RAD_F32, ng, 5);
        case 3: return set_opd(out, RAD_I32, M, 0, RAD_FILL_INDEX, 1, 0);
        case 4: return set_opd(out, RAD_F32, M, ng);
        default: return RAD_E_UNSUPPORTED;
    }
}

int shape_cast_tgate_add(const RadParam* p, int np, int opd, RadOpdDesc* out) {
    const int64_t M = param_i(p, np, "M"), n = param_i(p, np, "n"), hc = param_i(p, np, "hc", 1);
    const int64_t nr = param_i(p, np, "n_routes"), ne = param_i(p, np, "n_experts");
    const int64_t ms = param_i(p, np, "max_slots"), ng = param_i(p, np, "n_gates");
    const int64_t lrr = param_i(p, np, "lr_rank", 0);
    const uint32_t dt = parse_dtype(p, np);
    if (M < 1 || n < 1 || hc < 1 || nr < 1 || ne < 1 || ms < 1 || ng < 1 || ng > 8 ||
        lrr < 0 || lrr > 8 || dt == RAD_DT_INVALID)
        return RAD_E_UNSUPPORTED;
    switch (opd) {
        case 0: return set_opd(out, dt, M, hc * n);
        case 1: return set_opd(out, RAD_F32, ne * hc, n);
        case 2: return set_opd(out, RAD_I32, M, 0, RAD_FILL_INDEX, 1, 0);
        case 3: return set_opd(out, RAD_I32, ms, 0, RAD_FILL_INDEX, nr, -1);
        case 4: return set_opd(out, RAD_I32, nr * 3, 0, RAD_FILL_INDEX, ne, -1);
        case 5: return set_opd(out, RAD_F32, ng * hc, n);
        case 6: return set_opd(out, RAD_F32, M, ng);
        case 9: case 10: return lrr > 0 ? set_opd(out, RAD_F32, ne * hc * lrr, n) : RAD_E_UNSUPPORTED;
        case 11: return lrr > 0 ? set_opd(out, RAD_F32, ne * hc * lrr) : RAD_E_UNSUPPORTED;
        default: return RAD_E_UNSUPPORTED;
    }
}

const RadConstraint kDevBf16Constraints[] = {
    RAD_CIN("dtype", "bf16"),
};

}  /* namespace */

int opencast_schema_count() { return OPENCAST_N_OPS; }

const RadOpSchema* opencast_schema_at(int i) {
    return (i >= 0 && i < OPENCAST_N_OPS) ? &kSchemas[i] : nullptr;
}

RadKernelInfo opencast_make_row(int op, RadLaunchFn launch, int domain, int priority,
                                const char* name) {
    static constexpr const char* kOpNames[OPENCAST_N_OPS] = {
        "hc_cast_route", "hc_cast_add", "hc_token_gate_eval", "hc_cast_tgate_add"
    };
    static constexpr const char* kComputes[OPENCAST_N_OPS] = {
        "CAST v4 deterministic last-row-wins sequence router with OOD whitening",
        "CAST v4 sequence-latched steering (additive, geodesic mode 3, low-rank mode 4)",
        "CAST v4 multi-prototype (K<=8) per-stream-mean cosine token-gate evaluator",
        "CAST v4 fused sequence-latched (incl. mode 4 low-rank) + per-token multi-gate steering",
    };
    static const RadShapeFn kShapes[OPENCAST_N_OPS] = {
        shape_route, shape_cast_add, shape_tgate_eval, shape_cast_tgate_add
    };
    RadKernelInfo r{};
    r.name      = name;
    r.op        = kOpNames[op];
    r.family    = "norm";
    r.computes  = kComputes[op];
    r.shape     = "any M, any n, hc 1..8";
    r.dtypes    = (domain == RAD_DOMAIN_DEVICE) ? "bf16" : "bf16/f32/f16";
    r.domain    = domain;
    r.priority  = priority;
    if (domain == RAD_DOMAIN_DEVICE) {
        r.constraints   = kDevBf16Constraints;
        r.n_constraints = 1;
    }
    r.launch    = launch;
    r.opd_shape = kShapes[op];
    return r;
}

namespace ocast {

const RuntimeBundle& runtime_bundle() {
    static std::once_flag once;
    static RuntimeBundle bundle;
    std::call_once(once, []() {
        bundle.attempted = true;
        const char* p = std::getenv("OPENCAST_BUNDLE");
        if (!p || !*p) return;
        bundle.path = p;
        std::string err;
        if (load_file(bundle.path, &bundle.file, &err) != 0) {
            std::fprintf(stderr, "opencast: failed to load OPENCAST_BUNDLE=%s: %s\n",
                         bundle.path.c_str(), err.c_str());
            return;
        }
        const char* prof_env = std::getenv("OPENCAST_PROFILE");
        const std::string req_prof = (prof_env && *prof_env) ? std::string(prof_env) : std::string();
        const ProfilePolicy* pp = bundle.file.policy.resolve_profile(req_prof, false, "");
        bundle.active_profile = pp ? pp->name : bundle.file.policy.default_profile;
        bundle.loaded = true;
        std::fprintf(stderr,
                     "opencast: loaded bundle %s (%zu tensors, low_rank_rank=%d, k_protos=%d, profile=%s)\n",
                     bundle.path.c_str(), bundle.file.tensors.size(),
                     bundle.file.policy.low_rank_rank, bundle.file.policy.k_protos,
                     bundle.active_profile.c_str());
    });
    return bundle;
}

}  /* namespace ocast */
