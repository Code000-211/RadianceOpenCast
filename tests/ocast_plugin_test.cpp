/* ocast_plugin_test.cpp -- Standalone tests for RadianceOpenCast (.ocast v1 loader, SHA-256,
 * Low-Rank mode==4 100x scale invariance & norm preservation, K=4 Multi-Prototype stream-mean
 * cosine, and dlopen ABI-49 verification of opencast.so). */
#include "ocast_format.h"
#include "opencast_kernels.h"
#include "opencast_plugin.h"
#include "rad_abi.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_checks = 0;
int g_fails  = 0;

#define CHECK(cond) do { \
    ++g_checks; \
    if (!(cond)) { \
        ++g_fails; \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
    } \
} while (0)

#define CHECK_NEAR(a, b, tol) do { \
    ++g_checks; \
    const double _a = (double)(a), _b = (double)(b); \
    if (!std::isfinite(_a) || !std::isfinite(_b) || std::fabs(_a - _b) > (tol)) { \
        ++g_fails; \
        std::fprintf(stderr, "FAIL %s:%d: %s (%.6g) vs %s (%.6g), tol=%.3g\n", \
                     __FILE__, __LINE__, #a, _a, #b, _b, (double)(tol)); \
    } \
} while (0)

RadTensor make_t(void* data, uint32_t dt, int64_t d0, int64_t d1 = 0) {
    RadTensor t{};
    t.data  = data;
    t.dtype = dt;
    if (d1 > 0) {
        t.rank = 2; t.shape[0] = d0; t.shape[1] = d1;
        t.stride[0] = d1; t.stride[1] = 1;
    } else {
        t.rank = 1; t.shape[0] = d0; t.stride[0] = 1;
    }
    return t;
}

RadParam pi(const char* k, int64_t v)     { RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }
RadParam pf(const char* k, double v)      { RadParam p{}; p.key = k; p.kind = RAD_P_F64; p.dval = v; return p; }
RadParam ps(const char* k, const char* v) { RadParam p{}; p.key = k; p.kind = RAD_P_STR; p.sval = v; return p; }

std::vector<uint8_t> build_ocast(
    const std::string& policy_json,
    const std::vector<std::pair<std::string, std::pair<std::vector<uint32_t>, std::vector<float>>>>& tensors,
    uint32_t version = 1,
    uint32_t flags = 0x7u) {
    auto align256 = [](uint64_t v) { return (v + 255ull) & ~255ull; };
    auto wr_u16 = [](uint8_t* p, uint16_t v) { p[0] = (uint8_t)(v & 0xFFu); p[1] = (uint8_t)(v >> 8); };
    auto wr_u32 = [](uint8_t* p, uint32_t v) { for (int i = 0; i < 4; ++i) p[i] = (uint8_t)((v >> (i * 8)) & 0xFFu); };
    auto wr_u64 = [](uint8_t* p, uint64_t v) { for (int i = 0; i < 8; ++i) p[i] = (uint8_t)((v >> (i * 8)) & 0xFFu); };

    const uint64_t pol_off = 64ull;
    const uint64_t pol_sz  = (uint64_t)policy_json.size();
    const uint64_t tt_off  = align256(pol_off + pol_sz);
    const uint32_t M       = (uint32_t)tensors.size();
    const uint64_t pay_off = align256(tt_off + (uint64_t)M * 64ull);

    std::vector<uint64_t> offs(M, 0);
    uint64_t cur = pay_off;
    for (uint32_t i = 0; i < M; ++i) {
        offs[i] = cur;
        cur = align256(cur + (uint64_t)tensors[i].second.second.size() * 4ull);
    }
    const uint64_t pay_bytes = cur - pay_off;
    std::vector<uint8_t> buf((size_t)(pay_off + pay_bytes + 32ull), 0);

    static constexpr uint8_t kMagic[8] = { 'O', 'C', 'A', 'S', 'T', 0, 0, 0 };
    std::memcpy(buf.data(), kMagic, 8);
    wr_u32(buf.data() + 8,  version);
    wr_u32(buf.data() + 12, flags);
    wr_u64(buf.data() + 16, pol_off);
    wr_u64(buf.data() + 24, pol_sz);
    wr_u64(buf.data() + 32, tt_off);
    wr_u32(buf.data() + 40, M);
    wr_u32(buf.data() + 44, 0u);
    wr_u64(buf.data() + 48, pay_off);
    wr_u64(buf.data() + 56, pay_bytes);
    std::memcpy(buf.data() + pol_off, policy_json.data(), (size_t)pol_sz);

    for (uint32_t i = 0; i < M; ++i) {
        uint8_t* ent = buf.data() + tt_off + (uint64_t)i * 64ull;
        const std::string& nm = tensors[i].first;
        std::memcpy(ent, nm.data(), std::min<size_t>(nm.size(), 27));
        ent[28] = 0;
        const auto& dims = tensors[i].second.first;
        ent[29] = (uint8_t)dims.size();
        wr_u16(ent + 30, 0);
        for (size_t d = 0; d < 4; ++d)
            wr_u32(ent + 32 + d * 4, d < dims.size() ? dims[d] : 0u);
        const uint64_t bsz = (uint64_t)tensors[i].second.second.size() * 4ull;
        wr_u64(ent + 48, offs[i]);
        wr_u64(ent + 56, bsz);
        std::memcpy(buf.data() + offs[i], tensors[i].second.second.data(), (size_t)bsz);
    }

    uint8_t sha[32];
    ocast::sha256(buf.data(), buf.size() - 32, sha);
    std::memcpy(buf.data() + buf.size() - 32, sha, 32);
    return buf;
}

void test_ocast_format_and_security() {
    const std::string pol = R"({
        "mode": "cast",
        "arch_hint": "qwen4exp",
        "hc": 4,
        "scale": 1.0,
        "layer_range": [23, 28],
        "default_profile": "quality",
        "auto_select": { "tools": "agentic-safe", "low_effort": "fast", "default": "quality" },
        "profiles": {
            "quality":      { "skip_answer": false, "skip_think_steering": false },
            "fast":         { "skip_answer": false, "think_exit": { "min_think_tokens": 256, "max_think_tokens": 1024 } },
            "agentic-safe": { "safety_only": true, "skip_answer": true, "skip_think_steering": true }
        },
        "cast": { "low_rank_rank": 4, "expert_alpha": [0.0, 0.08] },
        "token_gates": { "k_protos": 4, "use_stream_mean_cos": true }
    })";
    std::vector<std::pair<std::string, std::pair<std::vector<uint32_t>, std::vector<float>>>> ts = {
        { "router.mu", { { 4u, 8u }, std::vector<float>(32, 0.25f) } },
    };
    const auto valid = build_ocast(pol, ts);

    ocast::BundleFile bf;
    std::string err;
    CHECK(ocast::parse_bytes(valid, "mem.ocast", &bf, &err) == 0);
    CHECK(bf.version == 1);
    CHECK(bf.policy.low_rank_rank == 4);
    CHECK(bf.policy.k_protos == 4);
    CHECK(bf.policy.use_stream_mean_cos);
    CHECK(bf.policy.profiles.size() == 3);
    const auto* pa = bf.policy.resolve_profile("", true, "high");
    CHECK(pa && pa->name == "agentic-safe" && pa->safety_only && pa->skip_answer && pa->skip_think_steering);
    const auto* pf_ = bf.policy.resolve_profile("", false, "low");
    CHECK(pf_ && pf_->name == "fast" && pf_->has_think_exit && pf_->te_max_think_tokens == 1024);

    /* Tamper 1 bit -> SHA-256 rejection. */
    auto bad_sha = valid;
    bad_sha[bad_sha.size() - 40] ^= 0x80u;
    ocast::BundleFile bf2;
    err.clear();
    CHECK(ocast::parse_bytes(bad_sha, "tamper.ocast", &bf2, &err) != 0);
    CHECK(err.find("SHA-256") != std::string::npos);

    /* Truncated file -> rejection. */
    std::vector<uint8_t> trunc(valid.begin(), valid.begin() + 72);
    CHECK(ocast::parse_bytes(trunc, "trunc.ocast", &bf2, &err) != 0);

    /* Hostile header (bad version, re-signed) -> rejection. */
    auto bad_ver = valid;
    bad_ver[8] = 77;
    uint8_t sha[32];
    ocast::sha256(bad_ver.data(), bad_ver.size() - 32, sha);
    std::memcpy(bad_ver.data() + bad_ver.size() - 32, sha, 32);
    CHECK(ocast::parse_bytes(bad_ver, "badver.ocast", &bf2, &err) != 0);
}

void test_host_lowrank_mode4_scale_invariance() {
    const int64_t n = 16, hc = 2, r = 4, X = 1, R = 1, ms = 4;
    std::vector<float> h(hc * n, 0.0f);
    /* Stream 0 has norm 1.0, Stream 1 has norm 100.0 (100x disparity). */
    h[0] = 1.0f;
    h[n] = 100.0f;

    std::vector<float> dir(X * hc * n, 0.0f);
    std::vector<int32_t> on = { (1 << 20) | 4 }; /* slot 0, phase 4 */
    std::vector<int32_t> seq_route(ms, 0);
    std::vector<int32_t> rmap = { 0, 0, 0 };
    std::vector<float> ecfg = { 4.0f, 0.25f, 0.0f, 1.0f }; /* mode=4, alpha=0.25 */
    std::vector<float> lr_u(X * hc * r * n, 0.0f);
    std::vector<float> lr_v(X * hc * r * n, 0.0f);
    std::vector<float> lr_b(X * hc * r, 0.0f);
    for (int s = 0; s < hc; ++s) {
        /* k=0 activates along dim 0 and steers along dim 1. */
        lr_v[(s * r + 0) * n + 0] = 2.0f;
        lr_u[(s * r + 0) * n + 1] = 1.0f;
        lr_b[s * r + 0] = 0.0f;
    }

    RadTensor ins[9] = {
        make_t(h.data(),         RAD_F32, 1, hc * n),
        make_t(dir.data(),       RAD_F32, X * hc * n),
        make_t(on.data(),        RAD_I32, 1),
        make_t(seq_route.data(), RAD_I32, ms),
        make_t(rmap.data(),      RAD_I32, R * 3),
        make_t(ecfg.data(),      RAD_F32, X * 4),
        make_t(lr_u.data(),      RAD_F32, X * hc * r * n),
        make_t(lr_v.data(),      RAD_F32, X * hc * r * n),
        make_t(lr_b.data(),      RAD_F32, X * hc * r),
    };
    RadParam params[9] = {
        pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", R),
        pi("n_experts", X), pi("max_slots", ms), pf("scale", 1.0),
        ps("dtype", "f32"), pi("lr_rank", r),
    };
    RadArgs a{};
    a.t = ins; a.n_t = 9;
    a.p = params; a.n_p = 9;
    CHECK(ocast_hc_cast_add_host(&a, nullptr) == RAD_OK);

    /* Exact norm preservation on both streams. */
    double n0 = 0.0, n1 = 0.0;
    for (int i = 0; i < n; ++i) {
        n0 += (double)h[i] * h[i];
        n1 += (double)h[n + i] * h[n + i];
    }
    CHECK_NEAR(std::sqrt(n0), 1.0, 1e-5);
    CHECK_NEAR(std::sqrt(n1), 100.0, 1e-3);
    /* Exact 100x scale invariance: normalized directions match identically. */
    CHECK(h[1] > 0.1f);
    CHECK_NEAR(h[1] / 1.0, h[n + 1] / 100.0, 1e-5);
}

void test_host_mp_tgate_k4_stream_mean_cos() {
    const int64_t n = 8, hc = 2, G = 1, K = 4;
    std::vector<float> h(hc * n, 0.0f);
    /* Stream 0 norm = 1.0 along dim 0; Stream 1 norm = 100.0 along dim 1. */
    h[0] = 1.0f;
    h[n + 1] = 100.0f;

    /* gtbl = [mu (G, hc, n) | c (G, K, hc, n)] */
    std::vector<float> gtbl((1 + K) * G * hc * n, 0.0f);
    /* Prototype k=2 aligns perfectly with both streams -> stream-mean cosine = 1.0. */
    const size_t c_base = (size_t)(G * hc * n);
    gtbl[c_base + (2 * hc + 0) * n + 0] = 1.0f;
    gtbl[c_base + (2 * hc + 1) * n + 1] = 1.0f;
    /* Prototype k=0 only aligns with stream 1 -> stream-mean cosine = 0.5. */
    gtbl[c_base + (0 * hc + 1) * n + 1] = 1.0f;

    std::vector<float> gcfg = { 0.2f, 0.8f, 1.0f, 1.0f, 7.0f };
    std::vector<int32_t> on = { (1 << 20) | 3 }; /* phase 3 */
    std::vector<float> row_gates(G, -1.0f);

    RadTensor ins[5] = {
        make_t(h.data(),         RAD_F32, 1, hc * n),
        make_t(gtbl.data(),      RAD_F32, (1 + K) * G * hc * n),
        make_t(gcfg.data(),      RAD_F32, G * 5),
        make_t(on.data(),        RAD_I32, 1),
        make_t(row_gates.data(), RAD_F32, 1, G),
    };
    RadParam params[7] = {
        pi("M", 1), pi("n", n), pi("hc", hc), pi("n_gates", G),
        ps("dtype", "f32"), pi("k_protos", K), pi("stream_mean_cos", 1),
    };
    RadArgs a{};
    a.t = ins; a.n_t = 5;
    a.p = params; a.n_p = 7;
    CHECK(ocast_hc_token_gate_eval_host(&a, nullptr) == RAD_OK);
    CHECK_NEAR(row_gates[0], 1.0f, 1e-5);
}

void test_host_mp_tgate_multigate_layout() {
    /* Regression test for [mu (G, hn), c_mp (G, K, hn)] layout with G=6, K=4.
     * Ensures gate g=5 proto k=3 is indexed at (G + g*K + k)*hn without cross-gate scrambling. */
    const int64_t n = 8, hc = 2, G = 6, K = 4, hn = hc * n;
    std::vector<float> h((size_t)hn, 0.0f);
    h[0] = 1.0f;
    h[n + 2] = 1.0f;

    std::vector<float> gtbl((size_t)(1 + K) * (size_t)G * (size_t)hn, 0.0f);
    /* Only gate 5, proto 3 matches h; all other gates/protos are orthogonal (dim 7). */
    for (int64_t g = 0; g < G; ++g) {
        for (int64_t k = 0; k < K; ++k) {
            float* dst = gtbl.data() + (size_t)(G + g * K + k) * (size_t)hn;
            dst[7] = 1.0f;
            dst[n + 7] = 1.0f;
        }
    }
    float* g5k3 = gtbl.data() + (size_t)(G + 5 * K + 3) * (size_t)hn;
    std::fill(g5k3, g5k3 + hn, 0.0f);
    g5k3[0] = 1.0f;
    g5k3[n + 2] = 1.0f;

    std::vector<float> gcfg((size_t)G * 5, 0.0f);
    for (int64_t g = 0; g < G; ++g) {
        gcfg[(size_t)g * 5 + 0] = 0.2f; /* low */
        gcfg[(size_t)g * 5 + 1] = 0.8f; /* high */
        gcfg[(size_t)g * 5 + 2] = 1.0f; /* weight */
        gcfg[(size_t)g * 5 + 3] = 1.0f; /* norm_cos */
        gcfg[(size_t)g * 5 + 4] = 7.0f; /* phase_mask */
    }
    std::vector<int32_t> on = { (1 << 20) | 4 };
    std::vector<float> row_gates((size_t)G, -1.0f);

    RadTensor ins[5] = {
        make_t(h.data(),         RAD_F32, 1, hn),
        make_t(gtbl.data(),      RAD_F32, (1 + K) * G * hn),
        make_t(gcfg.data(),      RAD_F32, G * 5),
        make_t(on.data(),        RAD_I32, 1),
        make_t(row_gates.data(), RAD_F32, 1, G),
    };
    RadParam params[7] = {
        pi("M", 1), pi("n", n), pi("hc", hc), pi("n_gates", G),
        ps("dtype", "f32"), pi("k_protos", K), pi("stream_mean_cos", 1),
    };
    RadArgs a{};
    a.t = ins; a.n_t = 5;
    a.p = params; a.n_p = 7;
    CHECK(ocast_hc_token_gate_eval_host(&a, nullptr) == RAD_OK);
    for (int64_t g = 0; g < G - 1; ++g) CHECK_NEAR(row_gates[(size_t)g], 0.0f, 1e-5);
    CHECK_NEAR(row_gates[5], 1.0f, 1e-5);
}

void test_host_tgate_add_gsteer_and_nonnull() {
    /* Regression test for gsteer layout [active, mode, target, is_cos] and non-null modified
     * pointer in ocast_hc_token_gate_add_host (mode=0 additive + mode=3 geodesic + active=0). */
    const int64_t n = 8, hc = 1, G = 3, hn = hc * n;
    std::vector<float> h((size_t)hn, 0.0f);
    h[0] = 1.0f;

    std::vector<float> tv((size_t)G * (size_t)hn, 0.0f);
    tv[0 * hn + 1] = 1.0f; /* gate 0: additive along dim 1 */
    tv[1 * hn + 2] = 1.0f; /* gate 1: geodesic cosine clamp along dim 2 */
    tv[2 * hn + 3] = 1.0f; /* gate 2: inactive (active=0) along dim 3 */

    std::vector<float> row_gates = { 0.25f, 1.0f, 1.0f };
    /* gsteer = [active, mode, target, is_cos] per gate */
    std::vector<float> gsteer = {
        1.0f, 0.0f, 0.0f, 0.0f,  /* g=0: active, mode=0 additive */
        1.0f, 3.0f, 0.5f, 1.0f,  /* g=1: active, mode=3 geodesic target_cos=0.5 */
        0.0f, 0.0f, 0.0f, 0.0f,  /* g=2: inactive -> must not touch dim 3 */
    };

    RadTensor ins[4] = {
        make_t(h.data(),         RAD_F32, 1, hn),
        make_t(tv.data(),        RAD_F32, G * hn),
        make_t(row_gates.data(), RAD_F32, 1, G),
        make_t(gsteer.data(),    RAD_F32, G * 4),
    };
    RadParam params[5] = {
        pi("M", 1), pi("n", n), pi("hc", hc), pi("n_gates", G), pf("scale", 1.0),
    };
    RadArgs a{};
    a.t = ins; a.n_t = 4;
    a.p = params; a.n_p = 5;
    CHECK(ocast_hc_token_gate_add_host(&a, nullptr) == RAD_OK);
    CHECK(h[1] > 0.1f);           /* gate 0 additive fired without nullptr crash */
    CHECK(h[2] > 0.3f);           /* gate 1 geodesic cosine clamp fired */
    CHECK_NEAR(h[3], 0.0f, 1e-6); /* gate 2 skipped because active=0 */
}

void test_dlopen_plugin_abi49() {
#ifdef OPENCAST_PLUGIN_SO
    void* dl = dlopen(OPENCAST_PLUGIN_SO, RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        std::fprintf(stderr, "dlopen(%s) failed: %s\n", OPENCAST_PLUGIN_SO, dlerror());
    }
    CHECK(dl != nullptr);
    if (!dl) return;

    auto abi_fn    = reinterpret_cast<uint32_t(*)()>(dlsym(dl, "rad_plugin_abi_version"));
    auto info_fn   = reinterpret_cast<const RadPluginInfo*(*)()>(dlsym(dl, "rad_plugin_info"));
    auto scnt_fn   = reinterpret_cast<int(*)()>(dlsym(dl, "rad_kernel_schema_count"));
    auto kcnt_fn   = reinterpret_cast<int(*)()>(dlsym(dl, "rad_kernel_count"));
    auto kat_fn    = reinterpret_cast<const RadKernelInfo*(*)(int)>(dlsym(dl, "rad_kernel_at"));
    auto bias_fn   = dlsym(dl, "ocast_think_exit_bias");
    auto r4d_bias  = dlsym(dl, "r4d_cast_think_exit_bias");
    CHECK(abi_fn != nullptr && abi_fn() == RAD_ABI_VERSION);
    CHECK(info_fn != nullptr && std::strcmp(info_fn()->name, "opencast") == 0);
    CHECK(scnt_fn != nullptr && scnt_fn() == 6);
    CHECK(kcnt_fn != nullptr && kcnt_fn() >= 6);
    CHECK(kat_fn != nullptr && kat_fn(0) != nullptr && kat_fn(0)->priority == 200);
    if (kat_fn && kcnt_fn) {
        const RadKernelInfo* pid_k = nullptr;
        for (int i = 0; i < kcnt_fn(); ++i) {
            const RadKernelInfo* k = kat_fn(i);
            if (k && std::strcmp(k->op, "hc_token_gate_pid") == 0) { pid_k = k; break; }
        }
        CHECK(pid_k != nullptr && pid_k->priority == 200 && pid_k->opd_shape != nullptr);
        if (pid_k && pid_k->opd_shape) {
            RadParam pp[] = { pi("M", 4), pi("n_gates", 6), pi("max_slots", 16), pi("pid_hist", 65) };
            for (int opd = 0; opd < 7; ++opd) {
                RadOpdDesc d{};
                CHECK(pid_k->opd_shape(pp, 4, opd, &d) == RAD_OK);
                if (opd == 4) CHECK((d.flags & RAD_OPD_F_IDX_CU) != 0);
                if (opd == 6) CHECK(d.rank == 4 && d.shape[0] == 16 && d.shape[1] == 6 && d.shape[2] == 65 && d.shape[3] == 2);
            }
        }
    }
    CHECK(bias_fn != nullptr);
#if defined(OCAST_WITH_HIP) || defined(OPENCAST_HAVE_HIP)
    CHECK(r4d_bias != nullptr);
#else
    /* Host-only builds must NOT export r4d_cast_think_exit_bias (prevents CPU deref on device logits). */
    CHECK(r4d_bias == nullptr);
#endif
    dlclose(dl);
#endif
}

void test_multiband_bundle_and_device_schedule(const char* path) {
    ocast::BundleFile bf;
    std::string err;
    const int rc = ocast::load_file(path, &bf, &err);
    if (rc != 0) std::fprintf(stderr, "real .ocast load err: %s\n", err.c_str());
    CHECK(rc == 0);
    CHECK(!bf.tensors.empty());
    if (rc != 0) return;

    const auto& pol = bf.policy;
    if (pol.token_gates.size() == 8 && pol.tgate_layer_first == 14 && pol.tgate_layer_last == 34) {
        CHECK(pol.layer_first == 23 && pol.layer_last == 28);
        CHECK(pol.tgate_gate_layer == 14);
        CHECK(pol.token_gates[3].gate_layer == 14 && pol.token_gates[3].layer_first == 14 && pol.token_gates[3].layer_last == 19);
        CHECK(pol.token_gates[5].gate_layer == 29 && pol.token_gates[5].layer_first == 29 && pol.token_gates[5].layer_last == 34);

        /* Regression checks for Multi-Band op scheduling (L14..34) independent of local GPU. */
        const auto cast_only = pol.scheduled_layers_for_op(1);
        const auto tg_only   = pol.scheduled_layers_for_op(3);
        const auto fused     = pol.scheduled_layers_for_op(4);
        const std::vector<int32_t> exp_tg_only = { 14, 15, 16, 17, 18, 19, 20, 21, 22, 29, 30, 31, 32, 33, 34 };
        const std::vector<int32_t> exp_fused   = { 23, 24, 25, 26, 27, 28 };
        CHECK(cast_only.empty());
        CHECK(tg_only == exp_tg_only);
        CHECK(fused == exp_fused);
        /* Verify per-layer gate masks across bands. */
        CHECK(pol.gate_mask_for_layer(14) == ((1 << 3) | (1 << 4)));
        CHECK(pol.gate_mask_for_layer(18) == ((1 << 3) | (1 << 4) | (1 << 6)));
        CHECK(pol.gate_mask_for_layer(20) == (1 << 6));
        CHECK(pol.gate_mask_for_layer(23) == ((1 << 0) | (1 << 1) | (1 << 2) | (1 << 6)));
        CHECK(pol.gate_mask_for_layer(27) == ((1 << 0) | (1 << 1) | (1 << 2) | (1 << 7)));
        CHECK(pol.gate_mask_for_layer(29) == ((1 << 5) | (1 << 7)));
        CHECK(pol.gate_mask_for_layer(33) == (1 << 5));
        CHECK(pol.gate_mask_for_layer(13) == 0);
        CHECK(pol.gate_mask_for_layer(35) == 0);

#ifdef OPENCAST_PLUGIN_SO
        setenv("OPENCAST_BUNDLE", path, 1);
        void* dl = dlopen(OPENCAST_PLUGIN_SO, RTLD_NOW | RTLD_LOCAL);
        CHECK(dl != nullptr);
        if (dl) {
            auto open_fn = reinterpret_cast<int(*)()>(dlsym(dl, "rad_plugin_open"));
            auto kcnt_fn = reinterpret_cast<int(*)()>(dlsym(dl, "rad_kernel_count"));
            auto kat_fn  = reinterpret_cast<const RadKernelInfo*(*)(int)>(dlsym(dl, "rad_kernel_at"));
            if (open_fn) CHECK(open_fn() == RAD_OK);

            const RadKernelInfo* k_eval = nullptr;
            const RadKernelInfo* k_tadd = nullptr;
            const RadKernelInfo* k_ctadd = nullptr;
            const int nk = kcnt_fn ? kcnt_fn() : 0;
            for (int i = 0; i < nk; ++i) {
                const RadKernelInfo* k = kat_fn(i);
                if (!k || k->domain != RAD_DOMAIN_DEVICE || !k->init) continue;
                if (std::strcmp(k->op, "hc_token_gate_eval") == 0) k_eval = k;
                if (std::strcmp(k->op, "hc_token_gate_add") == 0)  k_tadd = k;
                if (std::strcmp(k->op, "hc_cast_tgate_add") == 0)  k_ctadd = k;
            }

            if (k_eval && k_tadd && k_ctadd) {
                const auto* r_mu = bf.find("router.mu");
                const int64_t n = r_mu ? (int64_t)r_mu->dims[r_mu->ndim - 1] : 2048;
                const int64_t hc = pol.hc;

                /* Verify hc_token_gate_eval binds L14 and L29 eval masks cleanly. */
                {
                    RadParam pe14[] = { pi("M", 1), pi("n", n), pi("hc", hc), pi("n_gates", 8),
                                        ps("dtype", "bf16"), pi("eval_mask", (1 << 3) | (1 << 4)) };
                    void* inst = nullptr;
                    CHECK(k_eval->init(pe14, 6, 0, 1, &inst) == RAD_OK);
                    if (inst) {
                        const auto* bi = static_cast<const ocast::BoundOpInstance*>(inst);
                        CHECK(bi->layer == 14);
                        CHECK(bi->d_gtbl != nullptr && bi->d_gcfg != nullptr);
                        k_eval->fini(inst);
                    }
                    RadParam pe29[] = { pi("M", 1), pi("n", n), pi("hc", hc), pi("n_gates", 8),
                                        ps("dtype", "bf16"), pi("eval_mask", (1 << 5)) };
                    inst = nullptr;
                    CHECK(k_eval->init(pe29, 6, 0, 1, &inst) == RAD_OK);
                    if (inst) {
                        const auto* bi = static_cast<const ocast::BoundOpInstance*>(inst);
                        CHECK(bi->layer == 29);
                        k_eval->fini(inst);
                    }
                }

                /* Verify hc_token_gate_add visits all 15 non-fused Multi-Band layers (14..22, 29..34) across M-bands. */
                const int32_t expected_tadd[] = { 14, 15, 16, 17, 18, 19, 20, 21, 22, 29, 30, 31, 32, 33, 34 };
                std::vector<void*> tadd_insts;
                for (int32_t lid : expected_tadd) {
                    int32_t gmask = 0;
                    for (int g = 0; g < 8; ++g)
                        if (lid >= pol.token_gates[g].layer_first && lid <= pol.token_gates[g].layer_last)
                            gmask |= (1 << g);
                    for (int64_t M : { 1, 16 }) {
                        RadParam pt[] = { pi("M", M), pi("n", n), pi("hc", hc), pi("n_gates", 8),
                                          pf("scale", 1.0), ps("dtype", "bf16"), pi("gate_mask", gmask) };
                        void* inst = nullptr;
                        CHECK(k_tadd->init(pt, 7, 0, 1, &inst) == RAD_OK);
                        if (inst) {
                            const auto* bi = static_cast<const ocast::BoundOpInstance*>(inst);
                            CHECK(bi->layer == lid);
                            CHECK(bi->d_tv != nullptr && bi->d_gsteer != nullptr);
                            tadd_insts.push_back(inst);
                        }
                    }
                }
                for (void* inst : tadd_insts) k_tadd->fini(inst);

                /* Verify hc_cast_tgate_add visits all 6 fused layers (23..28) across M-bands. */
                std::vector<void*> ctadd_insts;
                for (int32_t lid = 23; lid <= 28; ++lid) {
                    int32_t gmask = 0;
                    for (int g = 0; g < 8; ++g)
                        if (lid >= pol.token_gates[g].layer_first && lid <= pol.token_gates[g].layer_last)
                            gmask |= (1 << g);
                    for (int64_t M : { 1, 16 }) {
                        RadParam pc[] = { pi("M", M), pi("n", n), pi("hc", hc), pi("n_routes", 8),
                                          pi("n_experts", 8), pi("max_slots", 16), pi("n_gates", 8),
                                          pf("scale", 1.0), pf("tscale", 1.0), ps("dtype", "bf16"),
                                          pi("gate_mask", gmask) };
                        void* inst = nullptr;
                        CHECK(k_ctadd->init(pc, 11, 0, 1, &inst) == RAD_OK);
                        if (inst) {
                            const auto* bi = static_cast<const ocast::BoundOpInstance*>(inst);
                            CHECK(bi->layer == lid);
                            CHECK(bi->d_v != nullptr && bi->d_lr_u != nullptr && bi->d_tv != nullptr && bi->d_gsteer != nullptr);
                            ctadd_insts.push_back(inst);
                        }
                    }
                }
                for (void* inst : ctadd_insts) k_ctadd->fini(inst);
            }
            dlclose(dl);
        }
#endif
    }
}

void test_ocast_v2_extensions() {
    /* 1. Parse `.ocast v2` with v2 tensors + think_exit_by_route + temp_alpha_scaling + entropy_backoff */
    const std::string pol =
        "{\"mode\":\"cast\",\"hc\":4,\"layer_range\":[23,24],\"cast\":{"
        "\"router_layer\":15,\"n_routes\":2,\"n_experts\":2,\"low_rank_rank\":2,"
        "\"route_names\":[\"anti_overthink\",\"python_backend\"],"
        "\"think_exit_by_route\":{\"python_backend\":{\"max_think_tokens\":24576,\"min_think_tokens\":2048,"
        "\"reserve_output_tokens\":4096,\"pid_threshold\":0.52,\"pid_full\":0.98}},"
        "\"temp_alpha_scaling\":{\"enabled\":true,\"slope\":0.42,\"min_scale\":0.45},"
        "\"entropy_backoff\":{\"enabled\":true,\"h_lo\":1.2,\"h_hi\":3.0,\"min_scale\":0.35,\"ema_decay\":0.7},"
        "\"multi_stream_ttc\":{\"enabled\":true,\"mode\":\"synthesize\",\"routes\":[\"python_backend\",\"math_formal\"],"
        "\"n_streams\":5,\"branch_temperatures\":[0.6,0.75,0.85,0.95,1.0],\"max_synthesis_tokens\":12288,"
        "\"trigger_think_tokens\":2500,\"diverse_branches\":true,\"edge_case_synthesis\":true}"
        "}}";
    std::vector<float> exp_rho(2 * 2 * 4, 1.05f);
    std::vector<float> exp_ss(2 * 2 * 4, 1.0f);
    exp_ss[1] = 0.0f;
    std::vector<float> gate_rho(2 * 4, 0.95f);
    std::vector<float> gate_ss(2 * 4, 1.0f);
    gate_ss[2] = 0.0f;

    auto bytes = build_ocast(
        pol,
        {
            {"exp.rho", {{2, 2, 4}, exp_rho}},
            {"exp.stream_scale", {{2, 2, 4}, exp_ss}},
            {"gate.rho", {{2, 4}, gate_rho}},
            {"gate.stream_scale", {{2, 4}, gate_ss}},
        },
        ocast::kFormatVersionV2,
        0xFu);
    ocast::BundleFile bf;
    std::string err;
    CHECK(ocast::parse_bytes(bytes, "v2_test", &bf, &err) == 0);
    CHECK(bf.version == ocast::kFormatVersionV2);
    CHECK((bf.flags & ocast::kFlagV2Ext) != 0);
    CHECK(bf.find("exp.rho") != nullptr && bf.find("exp.stream_scale") != nullptr);
    CHECK(bf.find("gate.rho") != nullptr && bf.find("gate.stream_scale") != nullptr);

    /* 2. Verify think_exit_by_route parsing */
    const auto* te_py = bf.policy.resolve_think_exit_route("python_backend");
    CHECK(te_py != nullptr);
    if (te_py) {
        CHECK(te_py->max_think_tokens == 24576);
        CHECK(te_py->min_think_tokens == 2048);
        CHECK(te_py->reserve_output_tokens == 4096);
        CHECK_NEAR(te_py->pid_threshold, 0.52f, 1e-5);
        CHECK_NEAR(te_py->pid_full, 0.98f, 1e-5);
    }
    CHECK(bf.policy.resolve_think_exit_route("unknown_route") == nullptr);

    /* 3. Verify temp_alpha_scaling & entropy_backoff helpers */
    CHECK(bf.policy.temp_alpha_scaling.enabled);
    CHECK_NEAR(bf.policy.temp_alpha_scaling.compute(0.0f), 1.0f, 1e-5);
    CHECK_NEAR(bf.policy.temp_alpha_scaling.compute(1.0f), 0.58f, 1e-5);
    CHECK_NEAR(bf.policy.temp_alpha_scaling.compute(2.0f), 0.45f, 1e-5);

    CHECK(bf.policy.entropy_backoff.enabled);
    CHECK_NEAR(ocast::ocast_compute_entropy_backoff(0.8f, bf.policy.entropy_backoff), 1.0f, 1e-5);
    CHECK_NEAR(ocast::ocast_compute_entropy_backoff(2.1f, bf.policy.entropy_backoff), 0.5f, 1e-5);
    CHECK_NEAR(ocast::ocast_compute_entropy_backoff(4.0f, bf.policy.entropy_backoff), 0.35f, 1e-5);

    /* 3b. Verify multi_stream_ttc parsing (v5.8 adaptive late-forking + diverse + edge-case synthesis) */
    ocast::MultiStreamTtcPolicy def_ttc;
    CHECK(def_ttc.trigger_think_tokens == 0);
    CHECK(!def_ttc.diverse_branches);
    CHECK(!def_ttc.edge_case_synthesis);

    CHECK(bf.policy.multi_stream_ttc.enabled);
    CHECK(bf.policy.multi_stream_ttc.mode == "synthesize");
    CHECK(bf.policy.multi_stream_ttc.n_streams == 5);
    CHECK(bf.policy.multi_stream_ttc.max_synthesis_tokens == 12288);
    CHECK(bf.policy.multi_stream_ttc.trigger_think_tokens == 2500);
    CHECK(bf.policy.multi_stream_ttc.diverse_branches);
    CHECK(bf.policy.multi_stream_ttc.edge_case_synthesis);
    CHECK(bf.policy.multi_stream_ttc.branch_temperatures.size() == 5);
    CHECK_NEAR(bf.policy.multi_stream_ttc.branch_temperatures[1], 0.75f, 1e-5);
    CHECK(bf.policy.multi_stream_ttc.route_enabled("python_backend"));
    CHECK(bf.policy.multi_stream_ttc.route_enabled("math_formal"));
    CHECK(!bf.policy.multi_stream_ttc.route_enabled("concise_direct"));

    /* 4. Verify v2 Angle-Norm `rho != 1.0` AND `stream_scale` masking 1 of 4 streams */
    const int64_t n = 16, hc = 4, r = 2;
    std::vector<float> h((size_t)(hc * n), 0.0f);
    for (int64_t s = 0; s < hc; ++s)
        for (int64_t i = 0; i < n; ++i)
            h[(size_t)(s * n + i)] = 0.5f + 0.1f * (float)((i + s) % 5);
    const std::vector<float> h_orig = h;

    std::vector<float> lr_u((size_t)(hc * r * n), 0.0f);
    std::vector<float> lr_v((size_t)(hc * r * n), 0.0f);
    std::vector<float> lr_b((size_t)(hc * r), 1.5f);
    for (int64_t s = 0; s < hc; ++s) {
        for (int64_t k = 0; k < r; ++k) {
            lr_u[(size_t)((s * r + k) * n + k)] = 1.0f;
            lr_v[(size_t)((s * r + k) * n + k)] = 1.0f;
        }
    }
    const float rho_s[4] = { 1.15f, 1.0f, 0.85f, 1.0f };
    const float ss_s[4]  = { 1.0f,  0.0f, 1.0f,  1.0f };
    CHECK(ocast_host_lowrank_steer_v2_f32(h.data(), lr_u.data(), lr_v.data(), lr_b.data(),
                                          rho_s, ss_s, n, hc, r, 0.25f) == RAD_OK);

    for (int64_t s = 0; s < hc; ++s) {
        double n0 = 0.0, n1 = 0.0, max_diff = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            const double a = h_orig[(size_t)(s * n + i)];
            const double b = h[(size_t)(s * n + i)];
            n0 += a * a; n1 += b * b;
            max_diff = std::max(max_diff, std::fabs(a - b));
        }
        if (s == 1) {
            /* Stream 1 has stream_scale=0, rho=1 -> MUST be bit-identical! */
            CHECK(max_diff == 0.0);
        } else {
            CHECK(max_diff > 1e-3);
            CHECK_NEAR(std::sqrt(n1) / std::sqrt(n0), rho_s[s], 1e-4);
        }
    }
}

void test_host_v2_runtime_rho_sscale_ans_scale_and_skip_flags() {
    const int64_t n = 16, hc = 4, r = 2, X = 1, R = 1, G = 1, ms = 4;

    auto make_h = [&]() {
        std::vector<float> h((size_t)(2 * hc * n), 0.0f);
        for (int64_t row = 0; row < 2; ++row)
            for (int64_t s = 0; s < hc; ++s)
                for (int64_t i = 0; i < n; ++i)
                    h[(size_t)((row * hc + s) * n + i)] = 0.5f + 0.1f * (float)((i + s + row) % 5);
        return h;
    };

    std::vector<float> dir((size_t)(X * hc * n), 0.0f);
    std::vector<int32_t> seq_route((size_t)ms, 0);
    std::vector<int32_t> rmap = { 0, 0, 0 };
    std::vector<float> ecfg = { 4.0f, 0.25f, 0.0f, 1.0f }; /* mode=4, alpha=0.25 */
    std::vector<float> lr_u((size_t)(X * hc * r * n), 0.0f);
    std::vector<float> lr_v((size_t)(X * hc * r * n), 0.0f);
    std::vector<float> lr_b((size_t)(X * hc * r), 1.5f);
    for (int64_t s = 0; s < hc; ++s) {
        for (int64_t k = 0; k < r; ++k) {
            lr_u[(size_t)((s * r + k) * n + k)] = 1.0f;
            lr_v[(size_t)((s * r + k) * n + k)] = 1.0f;
        }
    }
    /* Stream 1 masked (sscale=0, rho=1), Stream 0 rho=1.15, Stream 2 rho=0.90, sscale=0.85 */
    std::vector<float> exp_rho = { 1.15f, 1.0f, 0.90f, 1.0f };
    std::vector<float> exp_ss  = { 1.0f,  0.0f, 0.85f, 1.0f };

    /* 1. Pass-through ocast_hc_cast_add_host with optional t[9..10] + on[r] [30:21] ans_scale */
    {
        auto h = make_h();
        const auto h0 = h;
        /* Row 0: phase=4 (Answer), q=0 (1.0x); Row 1: phase=4 (Answer), q=500 (0.5x ans_scale) */
        std::vector<int32_t> on = { 4, (500 << 21) | 4 };
        RadTensor ins[11] = {
            make_t(h.data(),         RAD_F32, 2, hc * n),
            make_t(dir.data(),       RAD_F32, X * hc * n),
            make_t(on.data(),        RAD_I32, 2),
            make_t(seq_route.data(), RAD_I32, ms),
            make_t(rmap.data(),      RAD_I32, R * 3),
            make_t(ecfg.data(),      RAD_F32, X * 4),
            make_t(lr_u.data(),      RAD_F32, X * hc * r * n),
            make_t(lr_v.data(),      RAD_F32, X * hc * r * n),
            make_t(lr_b.data(),      RAD_F32, X * hc * r),
            make_t(exp_rho.data(),   RAD_F32, X * hc),
            make_t(exp_ss.data(),    RAD_F32, X * hc),
        };
        RadParam params[9] = {
            pi("M", 2), pi("n", n), pi("hc", hc), pi("n_routes", R),
            pi("n_experts", X), pi("max_slots", ms), pf("scale", 1.0),
            ps("dtype", "f32"), pi("lr_rank", r),
        };
        RadArgs a{};
        a.t = ins; a.n_t = 11;
        a.p = params; a.n_p = 9;
        CHECK(ocast_hc_cast_add_host(&a, nullptr) == RAD_OK);

        auto stream_norm = [&](const std::vector<float>& buf, int64_t row, int64_t s) {
            double ss = 0.0;
            for (int64_t i = 0; i < n; ++i) {
                double v = buf[(size_t)((row * hc + s) * n + i)];
                ss += v * v;
            }
            return std::sqrt(ss);
        };
        auto stream_diff = [&](const std::vector<float>& a_, const std::vector<float>& b_, int64_t row, int64_t s) {
            double md = 0.0;
            for (int64_t i = 0; i < n; ++i)
                md = std::max(md, std::fabs((double)a_[(size_t)((row * hc + s) * n + i)] -
                                            (double)b_[(size_t)((row * hc + s) * n + i)]));
            return md;
        };

        /* Stream 1 MUST be bit-identical on both rows! */
        CHECK(stream_diff(h0, h, 0, 1) == 0.0);
        CHECK(stream_diff(h0, h, 1, 1) == 0.0);
        /* Stream 0 & 2 MUST scale norm by rho */
        CHECK_NEAR(stream_norm(h, 0, 0) / stream_norm(h0, 0, 0), 1.15, 1e-4);
        CHECK_NEAR(stream_norm(h, 0, 2) / stream_norm(h0, 0, 2), 0.90, 1e-4);
        /* Row 1 (0.5x ans_scale) must have smaller angular displacement on Stream 3 than Row 0 */
        CHECK(stream_diff(h0, h, 1, 3) > 1e-4);
        CHECK(stream_diff(h0, h, 1, 3) < stream_diff(h0, h, 0, 3));
    }

    /* 2. Independent skip_answer vs skip_think via BoundOpInstance ([P1-1]) */
    {
        auto run_with_skip = [&](int skip_ans, int skip_thk) {
            auto h = make_h();
            const auto h0 = h;
            /* Row 0: phase=4 (Answer); Row 1: phase=3 (Think) */
            std::vector<int32_t> on = { 4, 3 };
            ocast::BoundOpInstance bi{};
            bi.op_kind      = 1;
            bi.lr_rank      = (int32_t)r;
            bi.alpha_scale  = 1.0f;
            bi.skip_answer  = skip_ans;
            bi.skip_think   = skip_thk;
            bi.d_v          = dir.data();
            bi.d_ecfg       = ecfg.data();
            bi.d_lr_u       = lr_u.data();
            bi.d_lr_v       = lr_v.data();
            bi.d_lr_b       = lr_b.data();
            bi.d_exp_rho    = exp_rho.data();
            bi.d_exp_sscale = exp_ss.data();

            RadTensor ins[5] = {
                make_t(h.data(),         RAD_F32, 2, hc * n),
                make_t(dir.data(),       RAD_F32, X * hc * n),
                make_t(on.data(),        RAD_I32, 2),
                make_t(seq_route.data(), RAD_I32, ms),
                make_t(rmap.data(),      RAD_I32, R * 3),
            };
            RadParam params[8] = {
                pi("M", 2), pi("n", n), pi("hc", hc), pi("n_routes", R),
                pi("n_experts", X), pi("max_slots", ms), pf("scale", 1.0), ps("dtype", "f32"),
            };
            RadArgs a{};
            a.t = ins; a.n_t = 5;
            a.p = params; a.n_p = 8;
            a.instance = &bi;
            CHECK(ocast_hc_cast_add_host(&a, nullptr) == RAD_OK);

            double d_ans = 0.0, d_thk = 0.0, d_thk_s1 = 0.0;
            for (int64_t i = 0; i < n; ++i) {
                d_ans    = std::max(d_ans,    std::fabs((double)h[(size_t)i] - (double)h0[(size_t)i]));
                d_thk    = std::max(d_thk,    std::fabs((double)h[(size_t)(hc * n + i)] - (double)h0[(size_t)(hc * n + i)]));
                d_thk_s1 = std::max(d_thk_s1, std::fabs((double)h[(size_t)((hc + 1) * n + i)] - (double)h0[(size_t)((hc + 1) * n + i)]));
            }
            if (skip_ans) CHECK(d_ans == 0.0); else CHECK(d_ans > 1e-3);
            if (skip_thk) CHECK(d_thk == 0.0); else CHECK(d_thk > 1e-3);
            /* Stream 1 via bi.d_exp_sscale[1]=0.0 MUST stay bit-identical even when steered */
            CHECK(d_thk_s1 == 0.0);
        };
        run_with_skip(1, 0);
        run_with_skip(0, 1);
    }

    /* 3. ocast_hc_token_gate_add_host with v2 gate_rho & gate_sscale (t[4..5]) */
    {
        std::vector<float> h((size_t)(hc * n), 0.0f);
        for (int64_t s = 0; s < hc; ++s) h[(size_t)(s * n + 0)] = 1.0f;
        const auto h0 = h;
        std::vector<float> tv((size_t)(G * hc * n), 0.0f);
        for (int64_t s = 0; s < hc; ++s) tv[(size_t)(s * n + 1)] = 1.0f;
        std::vector<float> rg = { 1.0f };
        std::vector<float> gsteer = { 1.0f, 3.0f, 0.5f, 1.0f }; /* active, mode=3 geodesic, target_cos=0.5 */
        std::vector<float> grho = { 1.10f, 1.0f, 1.0f, 1.0f };
        std::vector<float> gss  = { 1.0f,  0.0f, 1.0f, 1.0f };

        RadTensor ins[6] = {
            make_t(h.data(),      RAD_F32, 1, hc * n),
            make_t(tv.data(),     RAD_F32, G * hc * n),
            make_t(rg.data(),     RAD_F32, 1, G),
            make_t(gsteer.data(), RAD_F32, G * 4),
            make_t(grho.data(),   RAD_F32, G * hc),
            make_t(gss.data(),    RAD_F32, G * hc),
        };
        RadParam params[6] = {
            pi("M", 1), pi("n", n), pi("hc", hc), pi("n_gates", G), pf("scale", 1.0), ps("dtype", "f32"),
        };
        RadArgs a{};
        a.t = ins; a.n_t = 6;
        a.p = params; a.n_p = 6;
        CHECK(ocast_hc_token_gate_add_host(&a, nullptr) == RAD_OK);

        double n0 = 0.0, d1 = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            n0 += (double)h[(size_t)i] * (double)h[(size_t)i];
            d1 = std::max(d1, std::fabs((double)h[(size_t)(n + i)] - (double)h0[(size_t)(n + i)]));
        }
        CHECK_NEAR(std::sqrt(n0), 1.10, 1e-4); /* Stream 0 steered & scaled by gate_rho=1.10 */
        CHECK(h[1] > 0.1f);
        CHECK(d1 == 0.0);                      /* Stream 1 masked bit-identically by gate_sscale=0.0 */
    }
}

void test_host_v62_pid_attenuation_and_loop_breaker() {
    ocast_host_reset_plugin_state();
    const int64_t n = 16, hc = 2, hn = hc * n, G = 1, ms = 4, ph = 65;

    /* Setup g0 loop_brake: kp=0.65, ki=0.25, kd=0.10, gamma=0.90, i_max=2.0 */
    std::vector<float> gtbl((size_t)(2 * G * hn), 0.0f);
    gtbl[(size_t)hn + 0] = 1.0f; /* prototype along stream 0 dim 0 */
    std::vector<float> gcfg = { 0.10f, 0.70f, 1.0f, 1.0f, 3.0f }; /* tau_lo=0.1, tau_hi=0.7, scale=1, sign=1, pmask=3 (<think>) */
    std::vector<float> pid_cfg = { 0.65f, 0.25f, 0.10f, 0.90f, 2.0f };
    std::vector<float> pid_state((size_t)(ms * G * ph * 2), 0.0f);

    auto step_eval_and_pid = [&](const std::vector<float>& h_rows,
                                 const std::vector<int32_t>& on_rows,
                                 int32_t n_acc,
                                 std::vector<float>* out_rg) {
        const int64_t M = (int64_t)on_rows.size();
        out_rg->assign((size_t)(M * G), 0.0f);
        RadTensor te[5] = {
            make_t(const_cast<float*>(h_rows.data()), RAD_F32, M, hn),
            make_t(gtbl.data(),                       RAD_F32, 2 * G * hn),
            make_t(gcfg.data(),                       RAD_F32, G, 5),
            make_t(const_cast<int32_t*>(on_rows.data()), RAD_I32, M),
            make_t(out_rg->data(),                    RAD_F32, M, G),
        };
        RadParam pe[6] = {
            pi("M", M), pi("n", n), pi("hc", hc), pi("n_gates", G),
            ps("dtype", "f32"), pi("raw_mode", 1),
        };
        RadArgs ae{}; ae.t = te; ae.n_t = 5; ae.p = pe; ae.n_p = 6;
        CHECK(ocast_hc_token_gate_eval_host(&ae, nullptr) == RAD_OK);

        int32_t cu[2] = { 0, (int32_t)M };
        int32_t acc[1] = { n_acc };
        RadTensor tp[7] = {
            make_t(out_rg->data(),                    RAD_F32, M, G),
            make_t(pid_cfg.data(),                    RAD_F32, G, 5),
            make_t(gcfg.data(),                       RAD_F32, G, 5),
            make_t(const_cast<int32_t*>(on_rows.data()), RAD_I32, M),
            make_t(cu,                                RAD_I32, 2),
            make_t(acc,                               RAD_I32, 1),
            make_t(pid_state.data(),                  RAD_F32, ms * G * ph * 2),
        };
        RadParam pp[4] = {
            pi("M", M), pi("n_gates", G), pi("max_slots", ms), pi("pid_hist", ph),
        };
        RadArgs ap{}; ap.t = tp; ap.n_t = 7; ap.p = pp; ap.n_p = 4;
        CHECK(ocast_hc_token_gate_pid_host(&ap, nullptr) == RAD_OK);
    };

    /* A. 200 non-looping <think> steps: host PID u = 0.65*e + 0.25*I + 0.10*de MUST stay <= 1.25 < 1.35. */
    float prev_e_host = 0.0f;
    for (int t = 0; t < 200; ++t) {
        std::vector<float> h((size_t)hn, 0.0f);
        const float ang = 0.173f * (float)t + 0.031f * (float)(t * t % 97);
        h[0] = std::cos(ang) * (1.0f + 0.2f * (float)(t % 7));
        h[1] = std::sin(ang) * (1.0f + 0.3f * (float)(t % 5));
        h[2] = 0.37f * (float)((t * 13) % 19);
        const int32_t flg = (1 << 20) | ((t == 0) ? 0x10 : 0) | 3; /* slot 0, phase 3 */
        std::vector<float> rg;
        step_eval_and_pid(h, { flg }, 1, &rg);
        const float I_val = pid_state[0];
        const float e_val = pid_state[1];
        const float u_host = 0.65f * e_val + 0.25f * I_val + 0.10f * (e_val - prev_e_host);
        prev_e_host = e_val;
        CHECK(I_val <= 2.0001f && e_val <= 1.0001f);
        CHECK(u_host < 1.35f);
    }

    /* B. SpecDec rollback: 14 identical p=1 tokens (like Python indentation) + rejected drafts MUST NOT trigger,
     *    whereas 20 committed identical p=1 stall tokens MUST trigger. */
    {
        std::vector<float> h_stall((size_t)hn, 0.0f);
        h_stall[0] = 0.5f; h_stall[1] = 0.866f;
        /* Reset turn (t=0) + 13 more = 14 identical tokens (< 20 min_reps for p=1). */
        for (int t = 0; t < 14; ++t) {
            const int32_t flg = (1 << 20) | ((t == 0) ? 0x10 : 0) | 3;
            std::vector<float> rg;
            step_eval_and_pid(h_stall, { flg }, 1, &rg);
            CHECK(pid_state[1] <= 1.0f);
        }
        /* Propose 8 identical draft tokens (would reach 22 if all committed!), then reject 7 (n_acc=1 -> 15 committed). */
        {
            std::vector<float> h8((size_t)(8 * hn), 0.0f);
            std::vector<int32_t> on8(8, (1 << 20) | 3);
            for (int j = 0; j < 8; ++j) { h8[(size_t)(j * hn + 0)] = 0.5f; h8[(size_t)(j * hn + 1)] = 0.866f; }
            std::vector<float> rg8;
            step_eval_and_pid(h8, on8, 1, &rg8);
            /* Next step commits only n_acc=1 from that 8-token draft and switches to a different vector -> NO loop! */
            std::vector<float> h_diff((size_t)hn, 0.0f);
            h_diff[0] = -0.8f; h_diff[3] = 1.2f;
            std::vector<float> rg1;
            step_eval_and_pid(h_diff, { (1 << 20) | 3 }, 1, &rg1);
            CHECK(pid_state[1] <= 1.0f);
        }
    }

    /* C. Periodic 8-token <think> loop ("Issuing. Going. Writing. Here." x 6 = 48 tokens) -> u = 2.25 >= 1.40! */
    {
        for (int t = 0; t < 48; ++t) {
            const int phase_k = t % 8;
            std::vector<float> h((size_t)hn, 0.0f);
            const float ang = 0.785398f * (float)phase_k;
            h[0] = std::cos(ang);
            h[1] = std::sin(ang);
            h[2 + (phase_k % 4)] = 0.5f * (float)(phase_k + 1);
            const int32_t flg = (1 << 20) | ((t == 0) ? 0x10 : 0) | 3;
            std::vector<float> rg;
            step_eval_and_pid(h, { flg }, 1, &rg);
            if (t < 47) {
                CHECK(pid_state[1] <= 1.0f);
            } else {
                /* 48th token completes 6 x 8-token loop -> pid_state spikes to (2.5, 2.5), u = 2.25 >= 1.40! */
                CHECK_NEAR(pid_state[0], 2.5f, 1e-5);
                CHECK_NEAR(pid_state[1], 2.5f, 1e-5);
                const float u_spike = 0.65f * pid_state[1] + 0.25f * pid_state[0];
                CHECK(u_spike >= 1.40f);
                /* And row_gates steering itself remains bounded in [0, 1]! */
                CHECK(rg[0] >= 0.0f && rg[0] <= 1.0001f);
            }
        }
        /* Next non-looping step must sanitize (2.5, 2.5) back to clean steering without NaN or >1 alpha. */
        std::vector<float> h_break((size_t)hn, 0.0f);
        h_break[5] = 3.0f;
        std::vector<float> rg_after;
        step_eval_and_pid(h_break, { (1 << 20) | 3 }, 1, &rg_after);
        CHECK(std::isfinite(rg_after[0]) && rg_after[0] >= 0.0f && rg_after[0] <= 1.0001f);
        CHECK(pid_state[1] <= 1.0f);
    }

    /* D. >64k long-context attenuation (1.0 at <=64k, 0.625 at 128k, 0.25 at >=192k) + OOD attenuation. */
    {
        ocast_host_reset_plugin_state();
        ocast::BoundOpInstance bi{};
        int32_t spos[OPENCAST_MAX_PLUGIN_SLOTS] = {};
        int32_t sprop[OPENCAST_MAX_PLUGIN_SLOTS] = {};
        float   sood[OPENCAST_MAX_PLUGIN_SLOTS];
        for (int i = 0; i < OPENCAST_MAX_PLUGIN_SLOTS; ++i) sood[i] = 1.0f;
        bi.primary_pid_gate = 0;
        bi.loop_pid_gate    = 0;
        bi.d_slot_pos       = spos;
        bi.d_slot_proposed  = sprop;
        bi.d_slot_ood_scale = sood;

        std::vector<float> id_pid_cfg = { 1.0f, 0.0f, 0.0f, 0.0f, 0.0f }; /* identity PID: u_t = e_t */
        auto eval_pid_at_pos = [&](int32_t pos_val, float ood_val) -> float {
            spos[0]  = pos_val;
            sprop[0] = 0;
            sood[0]  = ood_val;
            float rg_cell = 0.80f;
            int32_t on1 = (1 << 20) | 3; /* no 0x10 reset */
            int32_t cu[2] = { 0, 1 };
            int32_t acc[1] = { 1 };
            RadTensor tp[7] = {
                make_t(&rg_cell,         RAD_F32, 1, 1),
                make_t(id_pid_cfg.data(), RAD_F32, 1, 5),
                make_t(gcfg.data(),      RAD_F32, 1, 5),
                make_t(&on1,             RAD_I32, 1),
                make_t(cu,               RAD_I32, 2),
                make_t(acc,              RAD_I32, 1),
                make_t(pid_state.data(), RAD_F32, ms * 1 * ph * 2),
            };
            RadParam pp[4] = { pi("M", 1), pi("n_gates", 1), pi("max_slots", ms), pi("pid_hist", ph) };
            RadArgs ap{}; ap.t = tp; ap.n_t = 7; ap.p = pp; ap.n_p = 4; ap.instance = &bi;
            CHECK(ocast_hc_token_gate_pid_host(&ap, nullptr) == RAD_OK);
            return rg_cell;
        };

        CHECK_NEAR(eval_pid_at_pos(32768,  1.0f), 0.80f * 1.000f, 1e-5);
        CHECK_NEAR(eval_pid_at_pos(65536,  1.0f), 0.80f * 1.000f, 1e-5);
        CHECK_NEAR(eval_pid_at_pos(131072, 1.0f), 0.80f * 0.625f, 1e-5);
        CHECK_NEAR(eval_pid_at_pos(196608, 1.0f), 0.80f * 0.250f, 1e-5);
        CHECK_NEAR(eval_pid_at_pos(250000, 1.0f), 0.80f * 0.250f, 1e-5);
        CHECK_NEAR(eval_pid_at_pos(32768,  0.5f), 0.80f * 0.500f, 1e-5);

        /* Also verify expert steering in ocast_hc_cast_add_host honors d_slot_pos >64k attenuation! */
        auto run_expert_at_pos = [&](int32_t pos_val) -> float {
            spos[0] = pos_val;
            sood[0] = 1.0f;
            std::vector<float> h_exp((size_t)hn, 0.0f);
            h_exp[0] = 1.0f;
            std::vector<float> v_exp((size_t)hn, 0.0f);
            v_exp[1] = 1.0f;
            int32_t on_exp = (1 << 20) | 4;
            int32_t sr_exp[4] = { 0, 0, 0, 0 };
            int32_t rm_exp[3] = { 0, 0, 0 };
            float   ec_exp[4] = { 0.0f, 0.0f, 0.0f, 1.0f }; /* additive mode 0 */
            bi.d_v    = v_exp.data();
            bi.d_ecfg = ec_exp;
            RadTensor ta[5] = {
                make_t(h_exp.data(), RAD_F32, 1, hn),
                make_t(v_exp.data(), RAD_F32, hn),
                make_t(&on_exp,      RAD_I32, 1),
                make_t(sr_exp,       RAD_I32, 4),
                make_t(rm_exp,       RAD_I32, 3),
            };
            RadParam pa[8] = {
                pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", 1),
                pi("n_experts", 1), pi("max_slots", 4), pf("scale", 1.0), ps("dtype", "f32"),
            };
            RadArgs aa{}; aa.t = ta; aa.n_t = 5; aa.p = pa; aa.n_p = 8; aa.instance = &bi;
            CHECK(ocast_hc_cast_add_host(&aa, nullptr) == RAD_OK);
            return h_exp[1];
        };
        CHECK_NEAR(run_expert_at_pos(16384),  1.000f, 1e-5);
        CHECK_NEAR(run_expert_at_pos(131072), 0.625f, 1e-5);
        CHECK_NEAR(run_expert_at_pos(220000), 0.250f, 1e-5);

        /* Also verify ocast_hc_cast_route_host writes smooth OOD attenuation into d_slot_ood_scale! */
        std::vector<float> h_rt((size_t)hn, 0.0f);
        h_rt[0] = 3.0f; h_rt[1] = 4.0f; /* orthogonal dim 1 has norm 4, total norm 5 -> ood_dist = 4/5 = 0.80 */
        std::vector<float> rtbl((size_t)(2 * hn + 1), 0.0f);
        rtbl[(size_t)hn + 0] = 1.0f;
        std::vector<float> ood_b((size_t)hn, 0.0f);
        ood_b[0] = 1.0f; /* rank-1 in-distribution basis along dim 0 */
        int32_t on_rt = (1 << 20) | 1; /* slot 0, phase 1 (route) */
        int32_t sr_rt[4] = { -1, -1, -1, -1 };
        sood[0] = 1.0f;
        RadTensor trt[5] = {
            make_t(h_rt.data(),  RAD_F32, 1, hn),
            make_t(rtbl.data(),  RAD_F32, 2 * hn + 1),
            make_t(&on_rt,       RAD_I32, 1),
            make_t(sr_rt,        RAD_I32, 4),
            make_t(ood_b.data(), RAD_F32, 1, hn),
        };
        /* With ood_dist = 0.80 and ood_max_dist = 2.0/3.0 (~0.6667): 0.80 = 1.20 * ood_max_dist (midpoint -> 0.625)! */
        RadParam prt[9] = {
            pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", 1), pi("max_slots", 4),
            pf("min_margin", 0.0), ps("dtype", "f32"), pi("ood_rank", 1), pf("ood_max_dist", 2.0 / 3.0),
        };
        RadArgs art{}; art.t = trt; art.n_t = 5; art.p = prt; art.n_p = 9; art.instance = &bi;
        CHECK(ocast_hc_cast_route_host(&art, nullptr) == RAD_OK);
        CHECK(sr_rt[0] == -1);
        CHECK_NEAR(sood[0], 0.625f, 1e-4);
    }

    ocast_host_reset_plugin_state();
}

void test_loader_hardening_and_v1_compat() {
    /* 1. Reject overlapping tensor payloads in C++ loader (parity with ocast_cli.py verify). */
    const std::string pol = R"({"mode":"cast","hc":1,"scale":1.0,"layer_range":[1,1],"cast":{"n_routes":1,"n_experts":1}})";
    std::vector<std::pair<std::string, std::pair<std::vector<uint32_t>, std::vector<float>>>> ts = {
        { "router.mu",   { { 1u, 4u }, { 1.0f, 0.0f, 0.0f, 0.0f } } },
        { "direction.1", { { 1u, 4u }, { 0.0f, 1.0f, 0.0f, 0.0f } } },
    };
    auto valid_v1 = build_ocast(pol, ts, ocast::kFormatVersion, 0x0u); /* legacy v1 with flags=0x0 */
    ocast::BundleFile bf;
    std::string err;
    CHECK(ocast::parse_bytes(valid_v1, "legacy_v1.ocast", &bf, &err) == 0);
    CHECK(bf.version == 1 && bf.flags == 0);

    /* Point tensor 1 data_offset to tensor 0 data_offset (overlap) and re-sign SHA-256. */
    auto overlap = valid_v1;
    const uint64_t tt_off = bf.tensor_table_offset;
    std::memcpy(overlap.data() + tt_off + 64 + 48, overlap.data() + tt_off + 48, 8);
    uint8_t sha[32];
    ocast::sha256(overlap.data(), overlap.size() - 32, sha);
    std::memcpy(overlap.data() + overlap.size() - 32, sha, 32);
    ocast::BundleFile bf_bad;
    err.clear();
    CHECK(ocast::parse_bytes(overlap, "overlap.ocast", &bf_bad, &err) != 0);
    CHECK(err.find("overlapping") != std::string::npos);

    /* 2. Reject float overflow (1e300 -> Inf in F32), negative hc, malformed \uZZZZ, and 0x hex floats. */
    auto bad_scale = build_ocast(R"({"mode":"cast","hc":1,"scale":1e300})", ts);
    CHECK(ocast::parse_bytes(bad_scale, "inf_scale.ocast", &bf_bad, &err) != 0);

    auto bad_hc = build_ocast(R"({"mode":"cast","hc":-2,"scale":1.0})", ts);
    CHECK(ocast::parse_bytes(bad_hc, "neg_hc.ocast", &bf_bad, &err) != 0);

    auto bad_u = build_ocast(R"({"mode":"cast","arch_hint":"\uZZZZ","hc":1})", ts);
    CHECK(ocast::parse_bytes(bad_u, "bad_unicode.ocast", &bf_bad, &err) != 0);

    auto bad_hex = build_ocast(R"({"mode":"cast","hc":1,"scale":0x1p4})", ts);
    CHECK(ocast::parse_bytes(bad_hex, "hex_float.ocast", &bf_bad, &err) != 0);

    /* 3. Valid \u0041 decodes cleanly to 'A'. */
    auto good_u = build_ocast(R"({"mode":"cast","arch_hint":"\u0041BC","hc":1})", ts);
    CHECK(ocast::parse_bytes(good_u, "good_unicode.ocast", &bf, &err) == 0);
    CHECK(bf.policy.arch_hint == "ABC");
}

void test_host_fused_multigate_and_instance_binding() {
    /* 1. BoundOpInstance in ocast_hc_cast_route_host + ocast_hc_token_gate_eval_host. */
    const int64_t n = 8, hc = 2, hn = hc * n, R = 2, X = 1, G = 6, K = 4, ms = 4;
    std::vector<float> h((size_t)hn, 0.0f);
    h[0] = 1.0f;
    h[n + 2] = 1.0f;

    std::vector<float> rtbl((size_t)((1 + R) * hn + R), 0.0f);
    rtbl[(1 + 1) * hn + 0] = 1.0f; /* route 1 aligns with h[0] */
    std::vector<float> dummy_rtbl(4, 0.0f);
    std::vector<int32_t> on_route = { 1 }; /* slot 0, phase 1 */
    std::vector<int32_t> seq_route(ms, -1);

    ocast::BoundOpInstance bi_route{};
    bi_route.op_kind    = 0;
    bi_route.d_rtbl     = rtbl.data();
    bi_route.min_margin = 0.1f;

    RadTensor r_ins[4] = {
        make_t(h.data(),          RAD_F32, 1, hn),
        make_t(dummy_rtbl.data(), RAD_F32, 4),
        make_t(on_route.data(),   RAD_I32, 1),
        make_t(seq_route.data(),  RAD_I32, ms),
    };
    RadParam r_params[6] = {
        pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", R), pi("max_slots", ms), ps("dtype", "f32"),
    };
    RadArgs ra{};
    ra.t = r_ins; ra.n_t = 4; ra.p = r_params; ra.n_p = 6; ra.instance = &bi_route;
    CHECK(ocast_hc_cast_route_host(&ra, nullptr) == RAD_OK);
    CHECK(seq_route[0] == 1);

    /* 2. Fused ocast_hc_cast_tgate_add_host with G=6 gates + alpha_scale linear (non-squared) check. */
    std::vector<float> gtbl((size_t)(1 + K) * (size_t)G * (size_t)hn, 0.0f);
    gtbl[(size_t)(G + 4 * K + 2) * (size_t)hn + 0] = 1.0f;
    gtbl[(size_t)(G + 4 * K + 2) * (size_t)hn + n + 2] = 1.0f;
    std::vector<float> gcfg((size_t)G * 5, 0.0f);
    for (int64_t g = 0; g < G; ++g) {
        gcfg[(size_t)g * 5 + 0] = 0.2f;
        gcfg[(size_t)g * 5 + 1] = 0.8f;
        gcfg[(size_t)g * 5 + 2] = 1.0f;
        gcfg[(size_t)g * 5 + 3] = 1.0f;
        gcfg[(size_t)g * 5 + 4] = 7.0f;
    }
    std::vector<float> dummy_gtbl(4, 0.0f), dummy_gcfg(4, 0.0f);
    std::vector<int32_t> on_ans = { 4 }; /* slot 0, phase 4 */
    std::vector<float> row_gates((size_t)G, 0.0f);
    ocast::BoundOpInstance bi_eval{};
    bi_eval.op_kind         = 2;
    bi_eval.k_protos        = (int32_t)K;
    bi_eval.stream_mean_cos = 1;
    bi_eval.d_gtbl          = gtbl.data();
    bi_eval.d_gcfg          = gcfg.data();

    RadTensor e_ins[5] = {
        make_t(h.data(),          RAD_F32, 1, hn),
        make_t(dummy_gtbl.data(), RAD_F32, 4),
        make_t(dummy_gcfg.data(), RAD_F32, 4),
        make_t(on_ans.data(),     RAD_I32, 1),
        make_t(row_gates.data(),  RAD_F32, 1, G),
    };
    RadParam e_params[5] = {
        pi("M", 1), pi("n", n), pi("hc", hc), pi("n_gates", G), ps("dtype", "f32"),
    };
    RadArgs ea{};
    ea.t = e_ins; ea.n_t = 5; ea.p = e_params; ea.n_p = 5; ea.instance = &bi_eval;
    CHECK(ocast_hc_token_gate_eval_host(&ea, nullptr) == RAD_OK);
    CHECK_NEAR(row_gates[4], 1.0f, 1e-5);
    CHECK_NEAR(row_gates[0], 0.0f, 1e-5);

    /* Fused cast_tgate_add: verify gate 4 steers dim 5 while mode=4 expert respects linear alpha_scale. */
    auto run_fused = [&](float alpha_scale) {
        std::vector<float> hh = h;
        std::vector<float> dir((size_t)(X * hn), 0.0f);
        std::vector<int32_t> rmap = { -1, -1, -1, 0, 0, 0 }; /* route 1 -> expert 0 */
        std::vector<float> tv((size_t)(G * hn), 0.0f);
        tv[(size_t)(4 * hn + 5)] = 0.2f; /* gate 4 additive on dim 5 */
        std::vector<float> ecfg = { 4.0f, 0.20f, 0.0f, 1.0f }; /* raw ealpha=0.20 */
        std::vector<float> gsteer((size_t)(G * 4), 0.0f);
        gsteer[4 * 4 + 0] = 1.0f; /* gate 4 active, additive */
        std::vector<float> lr_u((size_t)(X * hc * 1 * n), 0.0f);
        std::vector<float> lr_v((size_t)(X * hc * 1 * n), 0.0f);
        std::vector<float> lr_b((size_t)(X * hc * 1), 1.0f);
        lr_u[1] = 1.0f; lr_v[0] = 1.0f; /* stream 0 dim 1 */

        ocast::BoundOpInstance bi{};
        bi.op_kind     = 4;
        bi.lr_rank     = 1;
        bi.alpha_scale = alpha_scale;
        bi.d_v         = dir.data();
        bi.d_ecfg      = ecfg.data();
        bi.d_lr_u      = lr_u.data();
        bi.d_lr_v      = lr_v.data();
        bi.d_lr_b      = lr_b.data();
        bi.d_tv        = tv.data();
        bi.d_gsteer    = gsteer.data();

        RadTensor ins[7] = {
            make_t(hh.data(),        RAD_F32, 1, hn),
            make_t(dir.data(),       RAD_F32, X * hn),
            make_t(on_ans.data(),    RAD_I32, 1),
            make_t(seq_route.data(), RAD_I32, ms),
            make_t(rmap.data(),      RAD_I32, R * 3),
            make_t(tv.data(),        RAD_F32, G * hn),
            make_t(row_gates.data(), RAD_F32, 1, G),
        };
        RadParam params[10] = {
            pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", R), pi("n_experts", X),
            pi("max_slots", ms), pi("n_gates", G), pf("scale", 1.0), pf("tscale", 1.0), ps("dtype", "f32"),
        };
        RadArgs fa{};
        fa.t = ins; fa.n_t = 7; fa.p = params; fa.n_p = 10; fa.instance = &bi;
        CHECK(ocast_hc_cast_tgate_add_host(&fa, nullptr) == RAD_OK);
        return hh;
    };
    const auto h_full = run_fused(1.0f);
    const auto h_half = run_fused(0.5f);
    CHECK_NEAR(h_full[5], 0.2f, 1e-5); /* gate 4 fired at full alpha_scale=1.0 */
    CHECK_NEAR(h_half[5], 0.1f, 1e-5); /* gate 4 also scales linearly by alpha_scale=0.5 */
    /* Linear alpha_scale=0.5 should yield ~0.5x angular displacement (not 0.25x from squaring). */
    const double th_full = std::atan2((double)h_full[1], (double)h_full[0]);
    const double th_half = std::atan2((double)h_half[1], (double)h_half[0]);
    CHECK_NEAR(th_half / th_full, 0.5, 0.02);
}

void test_fp64_orthogonal_geodesic_mode3() {
    /* Verify FP64 orthogonal-residual geodesic steering (mode == 3):
     * 1. Exact algebraic equivalence with SLERP on normal angles (alpha < 1 and alpha == 1).
     * 2. Near-antiparallel stability (sin_theta = 1e-4, c ~ -0.999999995) with zero cancellation.
     * 3. Exact identity when c0 >= c_star, 100x scale invariance, and v2 rho preservation. */
    const int64_t n = 16, hc = 2, X = 1, R = 1, ms = 4;

    auto run_mode3 = [&](std::vector<float>& h, const std::vector<float>& dir,
                         float target, int is_cos, float scale,
                         const std::vector<float>* rho_v = nullptr,
                         const std::vector<float>* ss_v = nullptr) {
        std::vector<int32_t> on = { 4 }; /* slot 0, phase 4 */
        std::vector<int32_t> seq_route(ms, 0);
        std::vector<int32_t> rmap = { 0, 0, 0 };
        std::vector<float> ecfg = { 3.0f, target, (float)is_cos, 1.0f };
        std::vector<RadTensor> ins = {
            make_t(h.data(),         RAD_F32, 1, hc * n),
            make_t(const_cast<float*>(dir.data()), RAD_F32, X * hc * n),
            make_t(on.data(),        RAD_I32, 1),
            make_t(seq_route.data(), RAD_I32, ms),
            make_t(rmap.data(),      RAD_I32, R * 3),
            make_t(ecfg.data(),      RAD_F32, X * 4),
        };
        if (rho_v || ss_v) {
            std::vector<float> dummy(1, 0.0f);
            static std::vector<float> s_dummy_u(1, 0.0f), s_dummy_v(1, 0.0f), s_dummy_b(1, 0.0f);
            ins.push_back(make_t(s_dummy_u.data(), RAD_F32, 1));
            ins.push_back(make_t(s_dummy_v.data(), RAD_F32, 1));
            ins.push_back(make_t(s_dummy_b.data(), RAD_F32, 1));
            ins.push_back(rho_v ? make_t(const_cast<float*>(rho_v->data()), RAD_F32, X * hc)
                                : RadTensor{});
            ins.push_back(ss_v  ? make_t(const_cast<float*>(ss_v->data()),  RAD_F32, X * hc)
                                : RadTensor{});
        }
        RadParam params[8] = {
            pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", R),
            pi("n_experts", X), pi("max_slots", ms), pf("scale", (double)scale), ps("dtype", "f32"),
        };
        RadArgs a{};
        a.t = ins.data(); a.n_t = (int)ins.size();
        a.p = params;     a.n_p = 8;
        CHECK(ocast_hc_cast_add_host(&a, nullptr) == RAD_OK);
    };

    /* Case A: Near-antiparallel (sin_theta = 1e-4, c0 ~ -0.999999995) + 100x scale invariance. */
    {
        std::vector<float> h((size_t)(hc * n), 0.0f);
        h[0] = -1.0f;   h[1] = 1e-4f;
        h[n] = -100.0f; h[n + 1] = 1e-2f;
        std::vector<float> dir((size_t)(X * hc * n), 0.0f);
        dir[0] = 1.0f;
        dir[n] = 1.0f;
        run_mode3(h, dir, 0.5f, 1, 1.0f);

        double n0 = 0.0, n1 = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            n0 += (double)h[(size_t)i] * h[(size_t)i];
            n1 += (double)h[(size_t)(n + i)] * h[(size_t)(n + i)];
        }
        const double L0 = std::sqrt(n0), L1 = std::sqrt(n1);
        CHECK_NEAR(L0, std::hypot(1.0, 1e-4), 1e-5);
        CHECK_NEAR(L1, std::hypot(100.0, 1e-2), 1e-3);
        /* Achieved cosine must hit c_star = 0.5 exactly without 1/sin_theta blowup! */
        CHECK_NEAR((double)h[0] / L0, 0.5, 1e-5);
        CHECK_NEAR((double)h[n] / L1, 0.5, 1e-5);
        CHECK_NEAR((double)h[1] / L0, std::sqrt(0.75), 1e-5);
        CHECK_NEAR((double)h[n + 1] / L1, std::sqrt(0.75), 1e-5);
    }

    /* Case B: Partial angular interpolation (alpha = ||d|| = 0.5) & exact SLERP equivalence. */
    {
        std::vector<float> h((size_t)(hc * n), 0.0f);
        h[0] = 0.0f; h[1] = 2.0f; /* orthogonal to dir -> theta0 = pi/2 */
        h[n] = 0.8f; h[n + 1] = 0.6f; /* c0 = 0.8 >= c_star = 0.5 -> exact identity */
        const auto h_orig = h;
        std::vector<float> dir((size_t)(X * hc * n), 0.0f);
        dir[0] = 0.5f; /* ||d|| = 0.5 -> alpha = 0.5 */
        dir[n] = 1.0f;
        run_mode3(h, dir, 0.5f, 1, 1.0f);

        /* Stream 0: theta0 = pi/2, theta1 = pi/3, alpha = 0.5 -> theta = 5*pi/12. */
        const double exp_th = (M_PI / 2.0) - 0.5 * ((M_PI / 2.0) - std::acos(0.5));
        CHECK_NEAR(h[0], 2.0 * std::cos(exp_th), 1e-5);
        CHECK_NEAR(h[1], 2.0 * std::sin(exp_th), 1e-5);
        /* Stream 1: c0 >= c_star -> bit-exact untouched. */
        CHECK(h[n] == h_orig[n] && h[n + 1] == h_orig[n + 1]);
    }

    /* Case C: .ocast v2 rho = 1.12 and stream_scale = 0.0 compatibility with mode == 3. */
    {
        std::vector<float> h((size_t)(hc * n), 0.0f);
        h[0] = 0.0f; h[1] = 1.0f;
        h[n] = 0.0f; h[n + 1] = 1.0f;
        const auto h_orig = h;
        std::vector<float> dir((size_t)(X * hc * n), 0.0f);
        dir[0] = 1.0f; dir[n] = 1.0f;
        std::vector<float> rho_v = { 1.12f, 1.0f };
        std::vector<float> ss_v  = { 1.0f,  0.0f };
        run_mode3(h, dir, 0.5f, 1, 1.0f, &rho_v, &ss_v);
        CHECK_NEAR(std::hypot((double)h[0], (double)h[1]), 1.12, 1e-5);
        CHECK_NEAR(h[0] / 1.12, 0.5, 1e-5);
        CHECK(h[n] == h_orig[n] && h[n + 1] == h_orig[n + 1]);
    }
}

}  /* namespace */

int main(int argc, char** argv) {
    test_ocast_format_and_security();
    test_host_lowrank_mode4_scale_invariance();
    test_host_mp_tgate_k4_stream_mean_cos();
    test_host_mp_tgate_multigate_layout();
    test_host_tgate_add_gsteer_and_nonnull();
    test_dlopen_plugin_abi49();
    test_ocast_v2_extensions();
    test_host_v2_runtime_rho_sscale_ans_scale_and_skip_flags();
    test_host_v62_pid_attenuation_and_loop_breaker();
    test_loader_hardening_and_v1_compat();
    test_host_fused_multigate_and_instance_binding();
    test_fp64_orthogonal_geodesic_mode3();

    if (argc > 1 && argv[1] && argv[1][0]) {
        test_multiband_bundle_and_device_schedule(argv[1]);
    }

    if (g_fails == 0) {
        std::printf("ocast_plugin_test: %d checks PASSED\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "ocast_plugin_test: %d/%d checks FAILED\n", g_fails, g_checks);
    return 1;
}
