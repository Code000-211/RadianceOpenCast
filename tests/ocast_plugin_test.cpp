/* ocast_plugin_test.cpp -- Standalone tests for RadianceOpenCast (.ocast v1 loader, SHA-256,
 * Low-Rank mode==4 100x scale invariance & norm preservation, K=4 Multi-Prototype stream-mean
 * cosine, and dlopen ABI-49 verification of opencast.so). */
#include "ocast_format.h"
#include "ocast_ttc_gateway.h"
#include "ocast_v7_gateway.h"
#include "ocrv_protocol.h"
#include "opencast_kernels.h"
#include "opencast_plugin.h"
#include "rad_abi.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <netinet/in.h>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <sstream>
#include <thread>
#include <unistd.h>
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
    const bool plugin_has_hip = (kcnt_fn != nullptr && kcnt_fn() == 12);
#ifdef OPENCAST_PLUGIN_HAS_HIP
    CHECK(plugin_has_hip == (OPENCAST_PLUGIN_HAS_HIP != 0));
#endif
    if (plugin_has_hip) {
        CHECK(r4d_bias != nullptr);
    } else {
        /* Host-only builds must NOT export r4d_cast_think_exit_bias (prevents CPU deref on device logits). */
        CHECK(r4d_bias == nullptr);
    }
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

void test_v63_plugin_options_abi() {
#ifdef OPENCAST_PLUGIN_SO
    void* dl = dlopen(OPENCAST_PLUGIN_SO, RTLD_NOW | RTLD_LOCAL);
    CHECK(dl != nullptr);
    if (!dl) return;
    auto info_fn  = reinterpret_cast<const RadPluginInfo* (*)(void)>(dlsym(dl, "rad_plugin_info"));
    auto opt_n_fn = reinterpret_cast<RadPluginOptionCountFn>(dlsym(dl, "rad_plugin_option_count"));
    auto opt_at   = reinterpret_cast<RadPluginOptionAtFn>(dlsym(dl, "rad_plugin_option_at"));
    CHECK(info_fn != nullptr && opt_n_fn != nullptr && opt_at != nullptr);
    if (info_fn) {
        const RadPluginInfo* info = info_fn();
        CHECK(info != nullptr);
        if (info) CHECK(std::strcmp(info->version, "7.0.0") == 0);
    }
    if (opt_n_fn && opt_at) {
        CHECK(opt_n_fn() == 5);
        const char* expected_keys[5] = { "bundle", "profile", "ttc-port", "ttc-host", "backend" };
        for (int i = 0; i < 5; ++i) {
            const RadOptionSpec* o = opt_at(i);
            CHECK(o != nullptr && o->key != nullptr && o->deflt != nullptr && o->help != nullptr);
            if (o && o->key) CHECK(std::strcmp(o->key, expected_keys[i]) == 0);
        }
        CHECK(opt_at(-1) == nullptr && opt_at(5) == nullptr);
    }
    dlclose(dl);
#endif
}

void test_v63_think_exit_by_route_and_judge_pin() {
    ocast_host_reset_plugin_state();

    /* 1. Verify JudgePinTicket across TP=2 (rank 0 and rank 1) + slot_skip_answer on phase==4. */
    const int64_t n = 4, hc = 1, n_routes = 4, max_slots = 8;
    std::vector<float> rtbl((size_t)((1 + n_routes) * n + n_routes), 0.0f);
    /* Route 3 naturally wins along dim 0. */
    rtbl[(size_t)(1 + 3) * n + 0] = 5.0f;

    std::vector<float> h_route = { 1.0f, 0.0f, 0.0f, 0.0f };
    std::vector<int32_t> on_route = { (1 << 20) | (2 << 8) | 1 }; /* slot = 2, phase = 1 */
    std::vector<int32_t> sr_r0((size_t)max_slots, -1);
    std::vector<int32_t> sr_r1((size_t)max_slots, -1);

    const uint32_t cur_before = ocast::telemetry_snapshot_cursor();
    const uint32_t ticket = ocast::telemetry_arm_judge_pin(/*forced_route=*/1, /*skip_answer=*/true);
    CHECK(ticket > 0);

    RadParam rp[] = { pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", n_routes),
                      pi("max_slots", max_slots), pf("min_margin", 0.0), ps("dtype", "f32") };
    {
        std::vector<RadTensor> ts = {
            make_t(h_route.data(), RAD_F32, 1, n),
            make_t(rtbl.data(), RAD_F32, (int64_t)rtbl.size()),
            make_t(on_route.data(), RAD_I32, 1),
            make_t(sr_r0.data(), RAD_I32, max_slots),
        };
        RadArgs a{};
        a.t = ts.data(); a.n_t = (int)ts.size();
        a.p = rp;        a.n_p = 7;
        a.rank = 0;      a.world_size = 2;
        CHECK(ocast_hc_cast_route_host(&a, nullptr) == RAD_OK);
    }
    {
        std::vector<RadTensor> ts = {
            make_t(h_route.data(), RAD_F32, 1, n),
            make_t(rtbl.data(), RAD_F32, (int64_t)rtbl.size()),
            make_t(on_route.data(), RAD_I32, 1),
            make_t(sr_r1.data(), RAD_I32, max_slots),
        };
        RadArgs a{};
        a.t = ts.data(); a.n_t = (int)ts.size();
        a.p = rp;        a.n_p = 7;
        a.rank = 1;      a.world_size = 2;
        CHECK(ocast_hc_cast_route_host(&a, nullptr) == RAD_OK);
    }
    /* Both TP rank 0 and TP rank 1 must latch forced_route == 1! */
    CHECK(sr_r0[2] == 1 && sr_r1[2] == 1);
    ocast::RouteTelemetryEvent ev{};
    CHECK(ocast::telemetry_read_after(cur_before, &ev));
    CHECK(ev.slot == 2 && ev.route == 1 && ev.forced == 1);

    /* Verify phase==4 answer steering is skipped on slot 2 while phase==3 think steering stays active! */
    std::vector<float> dirs((size_t)(2 * n), 0.0f);
    dirs[1] = 2.0f;     /* expert 0 */
    dirs[n + 1] = 3.0f; /* expert 1 */
    std::vector<int32_t> rmap(n_routes * 3, 1); /* all phases use expert 1 */
    RadParam ap[] = { pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", n_routes),
                      pi("n_experts", 2), pi("max_slots", max_slots), pf("scale", 1.0), ps("dtype", "f32") };
    {
        std::vector<float> h_ans = { 1.0f, 0.0f, 0.0f, 0.0f };
        std::vector<int32_t> on_ans = { (1 << 20) | (2 << 8) | 4 }; /* slot 2, phase 4 */
        std::vector<RadTensor> ts = {
            make_t(h_ans.data(), RAD_F32, 1, n),
            make_t(dirs.data(), RAD_F32, 2, n),
            make_t(on_ans.data(), RAD_I32, 1),
            make_t(sr_r0.data(), RAD_I32, max_slots),
            make_t(rmap.data(), RAD_I32, n_routes * 3),
        };
        RadArgs a{};
        a.t = ts.data(); a.n_t = (int)ts.size();
        a.p = ap;        a.n_p = 8;
        CHECK(ocast_hc_cast_add_host(&a, nullptr) == RAD_OK);
        CHECK_NEAR(h_ans[1], 0.0f, 1e-7); /* untouched on phase 4! */
    }
    {
        std::vector<float> h_th = { 1.0f, 0.0f, 0.0f, 0.0f };
        std::vector<int32_t> on_th = { (1 << 20) | (2 << 8) | 3 }; /* slot 2, phase 3 */
        std::vector<RadTensor> ts = {
            make_t(h_th.data(), RAD_F32, 1, n),
            make_t(dirs.data(), RAD_F32, 2, n),
            make_t(on_th.data(), RAD_I32, 1),
            make_t(sr_r0.data(), RAD_I32, max_slots),
            make_t(rmap.data(), RAD_I32, n_routes * 3),
        };
        RadArgs a{};
        a.t = ts.data(); a.n_t = (int)ts.size();
        a.p = ap;        a.n_p = 8;
        CHECK(ocast_hc_cast_add_host(&a, nullptr) == RAD_OK);
        CHECK_NEAR(h_th[1], 3.0f, 1e-6); /* steered on phase 3! */
    }

    /* Next normal prefill on slot 2 must clear skip_answer and latch natural route 3. */
    {
        std::vector<RadTensor> ts = {
            make_t(h_route.data(), RAD_F32, 1, n),
            make_t(rtbl.data(), RAD_F32, (int64_t)rtbl.size()),
            make_t(on_route.data(), RAD_I32, 1),
            make_t(sr_r0.data(), RAD_I32, max_slots),
        };
        RadArgs a{};
        a.t = ts.data(); a.n_t = (int)ts.size();
        a.p = rp;        a.n_p = 7;
        CHECK(ocast_hc_cast_route_host(&a, nullptr) == RAD_OK);
        CHECK(sr_r0[2] == 3);
    }

    /* 2. Verify kernel-level `think_exit_by_route` mapping & bit-exact true-PID isolation. */
    const int64_t n_gates = 1, pid_hist = 65;
    const float kp = 0.65f, ki = 0.25f, kd = 0.10f, gamma = 0.90f, i_max = 2.0f;
    std::vector<float> pid_cfg = { kp, ki, kd, gamma, i_max };
    std::vector<float> gcfg    = { 0.5f, 0.8f, 1.0f, 1.0f, 3.0f };
    std::vector<float> route_te(OPENCAST_MAX_ROUTES * 4, 0.0f);
    /* Route 0 = concise_direct: min=128, max=512, pid_thresh=0.40, pid_full=0.90 */
    route_te[0 * 4 + 0] = 128.0f; route_te[0 * 4 + 1] = 512.0f; route_te[0 * 4 + 2] = 0.40f; route_te[0 * 4 + 3] = 0.90f;
    /* Route 1 = python_backend: min=256, max=0, pid_thresh=1.35, pid_full=1.40 */
    route_te[1 * 4 + 0] = 256.0f; route_te[1 * 4 + 1] = 0.0f;   route_te[1 * 4 + 2] = 1.35f; route_te[1 * 4 + 3] = 1.40f;
    /* Route 2 = structured_format: min=1024, max=6144, pid_thresh=0.48, pid_full=0.96 */
    route_te[2 * 4 + 0] = 1024.0f; route_te[2 * 4 + 1] = 6144.0f; route_te[2 * 4 + 2] = 0.48f; route_te[2 * 4 + 3] = 0.96f;

    auto simulate_route_pid = [&](int32_t route_id, int steps, float const_et,
                                  bool enable_route_te,
                                  std::vector<float>* out_alphas,
                                  std::vector<float>* out_reconstructed_u) {
        std::vector<float> pst((size_t)(max_slots * n_gates * pid_hist * 2), 0.0f);
        std::vector<float> true_pid((size_t)OPENCAST_MAX_PLUGIN_SLOTS * OPENCAST_PID_HIST_CAP * 2u, 0.0f);
        std::vector<int32_t> slot_rt((size_t)OPENCAST_MAX_PLUGIN_SLOTS, route_id);
        std::vector<int32_t> slot_pos((size_t)OPENCAST_MAX_PLUGIN_SLOTS, 0);
        std::vector<int32_t> slot_prop((size_t)OPENCAST_MAX_PLUGIN_SLOTS, 0);
        std::vector<float> row_fp(16, 12.3f);
        std::vector<float> fp_ring((size_t)OPENCAST_MAX_PLUGIN_SLOTS * OPENCAST_LOOP_RING_LEN, 0.0f);
        std::vector<int32_t> fp_len((size_t)OPENCAST_MAX_PLUGIN_SLOTS, 0);
        std::vector<int32_t> fp_prop((size_t)OPENCAST_MAX_PLUGIN_SLOTS, 0);

        ocast::BoundOpInstance bi;
        bi.has_route_te       = enable_route_te ? 1 : 0;
        bi.base_te_min        = 256;
        bi.base_te_max        = 0;
        bi.base_te_ramp       = 256;
        bi.base_te_thresh     = 1.35f;
        bi.base_te_full       = 1.40f;
        bi.d_route_te_cfg     = enable_route_te ? route_te.data() : nullptr;
        bi.d_slot_route       = slot_rt.data();
        bi.d_slot_true_pid    = enable_route_te ? true_pid.data() : nullptr;
        bi.d_slot_pos         = slot_pos.data();
        bi.d_slot_proposed    = slot_prop.data();
        bi.d_row_fp           = row_fp.data();
        bi.d_slot_fp_ring     = fp_ring.data();
        bi.d_slot_fp_len      = fp_len.data();
        bi.d_slot_fp_proposed = fp_prop.data();

        out_alphas->clear();
        out_reconstructed_u->clear();
        float host_prev_e = 0.0f;
        RadParam pp[] = { pi("M", 1), pi("n_gates", n_gates), pi("max_slots", max_slots), pi("pid_hist", pid_hist) };
        for (int s = 0; s < steps; ++s) {
            /* Alter row_fp[0] deterministically so synthetic periodic loop detector never triggers. */
            row_fp[0] = std::sin((float)s * 1.6180339f) * 500.0f + (float)s * 0.37f;
            float rg = const_et;
            int32_t flg = (1 << 20) | (0 << 8) | (s == 0 ? 0x10 : 0) | 3;
            int32_t cu[2] = { 0, 1 };
            int32_t acc[1] = { 1 };
            std::vector<RadTensor> ts = {
                make_t(&rg, RAD_F32, 1, 1),
                make_t(pid_cfg.data(), RAD_F32, 1, 5),
                make_t(gcfg.data(), RAD_F32, 1, 5),
                make_t(&flg, RAD_I32, 1),
                make_t(cu, RAD_I32, 2),
                make_t(acc, RAD_I32, 1),
                make_t(pst.data(), RAD_F32, max_slots * n_gates * pid_hist * 2),
            };
            RadArgs a{};
            a.t = ts.data(); a.n_t = (int)ts.size();
            a.p = pp;        a.n_p = 4;
            a.instance = &bi;
            CHECK(ocast_hc_token_gate_pid_host(&a, nullptr) == RAD_OK);
            out_alphas->push_back(rg);

            /* Exact Stock Radiance 2.9.0 `Engine::collect_tgate_pid_state` formula: */
            const float I_val = pst[0];
            const float e_val = pst[1];
            const float u = kp * e_val + ki * I_val + kd * (e_val - (s > 0 ? host_prev_e : 0.0f));
            host_prev_e = e_val;
            out_reconstructed_u->push_back(u);
        }
    };

    std::vector<float> a_base, u_base, a_concise, u_concise, a_py, u_py, a_struct, u_struct;
    simulate_route_pid(0, 800, 0.15f, /*enable_route_te=*/false, &a_base, &u_base);
    simulate_route_pid(0, 800, 0.15f, /*enable_route_te=*/true,  &a_concise, &u_concise);
    simulate_route_pid(1, 1200, 0.15f, /*enable_route_te=*/true, &a_py, &u_py);
    simulate_route_pid(2, 700, 1.00f, /*enable_route_te=*/true,  &a_struct, &u_struct);

    /* True row_gates steering must stay 100% bit-identical with and without think_exit_by_route! */
    bool alphas_exact = (a_base.size() == a_concise.size());
    for (size_t i = 0; i < a_base.size() && alphas_exact; ++i) {
        if (std::fabs(a_base[i] - a_concise[i]) > 1e-7f) alphas_exact = false;
    }
    CHECK(alphas_exact);

    /* concise_direct (min=128, max=512, ramp=256) with low e_t=0.15 (u_true ~ 0.43 >= 0.40):
     * Before token 128 (idx 100 -> t_think=101): u < 1.35.
     * At token 200 (idx 199, u_true ~ 0.435 > 0.40): already above 1.35!
     * At token 640 (512 + 128 -> prog=0.5): u == 1.375!
     * At token 768+ (512 + 256 -> prog=1.0): u >= 1.40! */
    CHECK(u_concise[100] < 1.35f);
    CHECK(u_concise[199] >= 1.35f);
    CHECK_NEAR(u_concise[639], 1.375f, 1e-4f);
    CHECK(u_concise[768] >= 1.40f);

    /* python_backend (min=256, max=0, thresh=1.35) with e_t=0.15 (u_true ~ 0.435 < 1.35):
     * Never triggers think_exit even at token 1,200! */
    CHECK(u_py[300] < 1.35f && u_py[1199] < 1.35f);

    /* structured_format (min=1024) even with e_t=1.00 (u_true ~ 1.15 > 0.48):
     * Strictly gated below 1.35 at token 600 (< 1024)! */
    CHECK(u_struct[599] < 1.35f);
}

void test_v63_ttc_helpers_and_gateway_e2e() {
    /* 1. Direct unit checks on DeepConf, Python syntax filter, and canonical answer extraction. */
    const double confs[6] = { 0.9, 0.8, 0.2, 0.2, 0.9, 0.9 };
    CHECK_NEAR(ocast::ttc_deepconf_lowest_group(confs, 6, 2), 0.2, 1e-9);
    CHECK(ocast::ttc_python_code_syntax_sane("def solve(x):\n    return [i * 2 for i in x]\n"));
    CHECK(!ocast::ttc_python_code_syntax_sane("def solve(x:\n    return [i * 2 for i in x\n"));
    CHECK(!ocast::ttc_python_code_syntax_sane("def solve():\n    s = \"unterminated\n    return s\n"));
    CHECK(ocast::ttc_canonicalize_answer("Therefore $\\boxed{ 42 }$.", "math_formal") == "BOX:42");
    CHECK(ocast::ttc_canonicalize_answer("Final answer: (C)", "math_formal") == "MC:C");
    CHECK(ocast::ttc_canonicalize_answer(
              "Here is the code:\n```python\n# comment\ndef f(x):  \n    return x + 1\n```\n",
              "python_backend") == "PY:def f(x):\n    return x + 1");

    /* 2. Spin up an in-process Mock Radiance HTTP/SSE backend that exercises real RouteTelemetryShared
     *    via `ocast_hc_cast_route_host` on every request! */
    ocast_host_reset_plugin_state();

    int mock_lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    CHECK(mock_lfd >= 0);
    if (mock_lfd < 0) return;
    int one = 1;
    (void)::setsockopt(mock_lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in msin{};
    msin.sin_family      = AF_INET;
    msin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    msin.sin_port        = 0;
    CHECK(::bind(mock_lfd, reinterpret_cast<struct sockaddr*>(&msin), sizeof(msin)) == 0);
    CHECK(::listen(mock_lfd, 64) == 0);
    socklen_t mlen = sizeof(msin);
    CHECK(::getsockname(mock_lfd, reinterpret_cast<struct sockaddr*>(&msin), &mlen) == 0);
    const int mock_port = (int)ntohs(msin.sin_port);

    std::atomic<bool> mock_stop{ false };
    std::atomic<int>  mock_chat_calls{ 0 };
    std::atomic<int>  mock_judge_calls{ 0 };
    std::atomic<int>  mock_judge_forced_route{ -99 };
    std::mutex        mock_mu;
    std::string       last_judge_body;

    /* Router table with 8 routes matching v6.2/v6.3 route_names; dim c routes to route c. */
    const int64_t rn = 8, rhc = 1, r_nroutes = 8, r_mslots = 16;
    std::vector<float> mock_rtbl((size_t)((1 + r_nroutes) * rn + r_nroutes), 0.0f);
    for (int c = 0; c < 8; ++c) mock_rtbl[(size_t)(1 + c) * rn + (size_t)c] = 4.0f;

    auto run_mock_prefill_router = [&](int natural_route) -> int {
        std::vector<float> h(8, 0.0f);
        if (natural_route >= 0 && natural_route < 8) h[(size_t)natural_route] = 1.0f;
        int32_t on_v = (1 << 20) | (0 << 8) | 1;
        std::vector<int32_t> sr(r_mslots, -1);
        RadParam p[] = { pi("M", 1), pi("n", rn), pi("hc", rhc), pi("n_routes", r_nroutes),
                         pi("max_slots", r_mslots), pf("min_margin", 0.0), ps("dtype", "f32") };
        std::vector<RadTensor> ts = {
            make_t(h.data(), RAD_F32, 1, rn),
            make_t(mock_rtbl.data(), RAD_F32, (int64_t)mock_rtbl.size()),
            make_t(&on_v, RAD_I32, 1),
            make_t(sr.data(), RAD_I32, r_mslots),
        };
        RadArgs a{};
        a.t = ts.data(); a.n_t = (int)ts.size();
        a.p = p;         a.n_p = 7;
        (void)ocast_hc_cast_route_host(&a, nullptr);
        return sr[0];
    };

    std::thread mock_srv([&]() {
        while (!mock_stop.load(std::memory_order_acquire)) {
            struct pollfd pfd{ mock_lfd, POLLIN, 0 };
            if (::poll(&pfd, 1, 50) <= 0) continue;
            const int cfd = ::accept(mock_lfd, nullptr, nullptr);
            if (cfd < 0) continue;
            std::thread([&, cfd]() {
                std::string req;
                char buf[4096];
                size_t hdr_end = std::string::npos;
                size_t want_len = 0;
                while (true) {
                    const ssize_t r = ::recv(cfd, buf, sizeof(buf), 0);
                    if (r <= 0) break;
                    req.append(buf, (size_t)r);
                    if (hdr_end == std::string::npos) {
                        hdr_end = req.find("\r\n\r\n");
                        if (hdr_end != std::string::npos) {
                            const size_t clp = req.find("Content-Length:");
                            const size_t clp2 = req.find("content-length:");
                            const size_t p = (clp != std::string::npos) ? clp : clp2;
                            if (p != std::string::npos && p < hdr_end) {
                                want_len = (size_t)std::strtoull(req.c_str() + p + 15, nullptr, 10);
                            }
                        }
                    }
                    if (hdr_end != std::string::npos && req.size() >= hdr_end + 4 + want_len) break;
                }
                if (hdr_end == std::string::npos) { ::close(cfd); return; }
                const std::string body = req.substr(hdr_end + 4, want_len);

                if (req.rfind("GET /health", 0) == 0) {
                    const char* ok = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                                     "Content-Length: 15\r\nConnection: close\r\n\r\n{\"status\":\"ok\"}";
                    (void)::send(cfd, ok, std::strlen(ok), 0);
                    ::close(cfd);
                    return;
                }

                const int call_idx = mock_chat_calls.fetch_add(1) + 1;
                const bool is_judge = (body.find("### Candidate 1") != std::string::npos);
                int nat_route = 6; /* concise_direct */
                if (is_judge) {
                    nat_route = 0; /* judge prompt naturally looks like anti_overthink without pin! */
                } else if (body.find("TASK_MATH_UNANIMOUS") != std::string::npos) {
                    nat_route = 4; /* math_formal */
                } else if (body.find("TASK_PY_JUDGE") != std::string::npos) {
                    nat_route = 1; /* python_backend */
                }
                const int latched = run_mock_prefill_router(nat_route);

                std::string reasoning = "thinking step";
                std::string answer    = "Hello concise world!";
                double      neg_lp    = -0.15;
                int         comp_tok  = 12;

                if (is_judge) {
                    mock_judge_calls.fetch_add(1);
                    mock_judge_forced_route.store(latched);
                    {
                        std::lock_guard<std::mutex> lk(mock_mu);
                        last_judge_body = body;
                    }
                    reasoning = "Comparing Candidate 1 and Candidate 2.";
                    answer    = "```python\ndef solve(x):\n    return x * 2  # judge_verified\n```";
                    comp_tok  = 24;
                } else if (nat_route == 4) {
                    /* All 3 branches agree on \boxed{42} with different token lengths. */
                    if (body.find("\"temperature\":0.7") != std::string::npos &&
                        body.find("Perspective: Focus on algorithmic") != std::string::npos) {
                        answer   = "Result is $\\boxed{ 42 }$.";
                        comp_tok = 19; /* shortest branch! */
                    } else if (body.find("Perspective: Explore a genuinely") != std::string::npos) {
                        answer   = "Hence \\boxed{42}";
                        comp_tok = 45;
                    } else {
                        answer   = "We obtain \\boxed{42}.";
                        comp_tok = 31;
                    }
                } else if (nat_route == 1) {
                    /* Stream 0: valid code `x + 1` (lower DeepConf = 0.35 -> logprob = -0.35).
                     * Stream 1: broken syntax `def solve(x:` (must be filtered out!).
                     * Stream 2: valid code `x * 2` (highest DeepConf = 0.92 -> logprob = -0.08? Wait:
                     *           DeepConf uses -logprob so -(-0.92) = 0.92 > 0.35? Wait: higher uncertainty
                     *           has larger -logprob! Wait: check DeepConf sign in server.cpp:2032:
                     *           ct.push_back(-e.logprob) and sorted a.deepconf > b.deepconf!). */
                    if (body.find("Perspective: Focus on algorithmic") != std::string::npos) {
                        /* Sibling 1: broken Python syntax */
                        answer   = "```python\ndef solve(x:\n    return x * 999\n```";
                        neg_lp   = -0.95;
                        comp_tok = 20;
                    } else if (body.find("Perspective: Explore a genuinely") != std::string::npos) {
                        /* Sibling 2: valid code with score 0.85 > 0.30 */
                        answer   = "```python\ndef solve(x):\n    return x * 2\n```";
                        neg_lp   = -0.85;
                        comp_tok = 28;
                    } else {
                        /* Stream 0: valid code with score 0.50 */
                        answer   = "```python\ndef solve(x):\n    return x + 1\n```";
                        neg_lp   = -0.50;
                        comp_tok = 25;
                    }
                }

                /* Escape JSON string helper for mock SSE payload */
                auto jesc = [](const std::string& s) {
                    std::string o;
                    for (char c : s) {
                        if (c == '"') o += "\\\"";
                        else if (c == '\\') o += "\\\\";
                        else if (c == '\n') o += "\\n";
                        else o += c;
                    }
                    return o;
                };
                char lp_buf[64];
                std::snprintf(lp_buf, sizeof(lp_buf), "%.3f", neg_lp);

                std::string sse =
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                sse += "data: {\"id\":\"cmpl-" + std::to_string(call_idx) +
                       "\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"qwen4\","
                       "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
                sse += "data: {\"id\":\"cmpl-" + std::to_string(call_idx) +
                       "\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"qwen4\","
                       "\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"" + jesc(reasoning) + "\"},"
                       "\"logprobs\":{\"content\":[{\"logprob\":" + std::string(lp_buf) + "}]},\"finish_reason\":null}]}\n\n";
                sse += "data: {\"id\":\"cmpl-" + std::to_string(call_idx) +
                       "\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"qwen4\","
                       "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + jesc(answer) + "\"},"
                       "\"logprobs\":{\"content\":[{\"logprob\":" + std::string(lp_buf) + "}]},\"finish_reason\":\"stop\"}]}\n\n";
                sse += "data: {\"id\":\"cmpl-" + std::to_string(call_idx) +
                       "\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"qwen4\","
                       "\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":" +
                       std::to_string(comp_tok) + ",\"total_tokens\":" + std::to_string(10 + comp_tok) + "}}\n\n";
                sse += "data: [DONE]\n\n";
                (void)::send(cfd, sse.data(), sse.size(), 0);
                ::close(cfd);
            }).detach();
        }
    });

    ocast::BundlePolicy pol;
    pol.route_names = {
        "anti_overthink", "python_backend", "tool_calling_json", "structured_format",
        "math_formal", "translation_editing", "concise_direct", "long_context_needle"
    };
    pol.multi_stream_ttc.enabled                = true;
    pol.multi_stream_ttc.mode                   = "synthesize";
    pol.multi_stream_ttc.routes                 = { "python_backend", "math_formal" };
    pol.multi_stream_ttc.n_streams              = 3;
    pol.multi_stream_ttc.branch_temperatures    = { 0.5f, 0.7f, 0.85f };
    pol.multi_stream_ttc.diverse_branches       = true;
    pol.multi_stream_ttc.canonical_fast_exit    = true;
    pol.multi_stream_ttc.pin_parent_route       = true;
    pol.multi_stream_ttc.deepconf_rank          = true;
    pol.multi_stream_ttc.deepconf_min_ratio     = 0.50f;
    pol.multi_stream_ttc.deepconf_majority_exit = true;
    pol.multi_stream_ttc.code_syntax_filter     = true;
    pol.multi_stream_ttc.differential_synthesis = true;

    ocast::TtcGatewayConfig gcfg;
    gcfg.listen_host          = "127.0.0.1";
    gcfg.listen_port          = 0;
    gcfg.backend_host         = "127.0.0.1";
    gcfg.backend_port         = mock_port;
    gcfg.in_process_telemetry = true;

    ocast::TtcGateway gw;
    std::string gerr;
    CHECK(gw.start(gcfg, pol, &gerr));
    const int gw_port = gw.bound_port();
    CHECK(gw_port > 0);

    auto http_call = [&](const std::string& method, const std::string& path, const std::string& body) -> std::string {
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return {};
        struct sockaddr_in dst{};
        dst.sin_family      = AF_INET;
        dst.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        dst.sin_port        = htons((uint16_t)gw_port);
        if (::connect(fd, reinterpret_cast<struct sockaddr*>(&dst), sizeof(dst)) != 0) {
            ::close(fd);
            return {};
        }
        std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
        if (!body.empty()) {
            req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
        }
        req += "\r\n" + body;
        (void)::send(fd, req.data(), req.size(), 0);
        std::string resp;
        char b[4096];
        while (true) {
            const ssize_t r = ::recv(fd, b, sizeof(b), 0);
            if (r <= 0) break;
            resp.append(b, (size_t)r);
        }
        ::close(fd);
        return resp;
    };

    /* Case A: Raw pass-through GET /health */
    const std::string r_health = http_call("GET", "/health", "");
    CHECK(r_health.find("200 OK") != std::string::npos);
    CHECK(r_health.find("{\"status\":\"ok\"}") != std::string::npos);

    /* Case B: Light route (`concise_direct`) 1-stream pass-through (blocking + SSE streaming). */
    mock_chat_calls.store(0);
    const std::string r_light_json = http_call(
        "POST", "/v1/chat/completions",
        "{\"model\":\"qwen4\",\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"Hi!\"}]}");
    CHECK(mock_chat_calls.load() == 1);
    CHECK(r_light_json.find("X-OpenCast-Route: concise_direct") != std::string::npos);
    CHECK(r_light_json.find("Hello concise world!") != std::string::npos);

    const std::string r_light_sse = http_call(
        "POST", "/v1/chat/completions",
        "{\"model\":\"qwen4\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Hi!\"}]}");
    CHECK(mock_chat_calls.load() == 2);
    CHECK(r_light_sse.find("text/event-stream") != std::string::npos);
    CHECK(r_light_sse.find("Hello concise world!") != std::string::npos);
    CHECK(r_light_sse.find("\"logprobs\"") == std::string::npos); /* unsolicited logprobs stripped! */
    CHECK(r_light_sse.find("data: [DONE]") != std::string::npos);

    /* Case C: Math route (`math_formal`) 3-stream unanimous `\boxed{42}` fast-exit (0 judge calls!). */
    mock_chat_calls.store(0);
    mock_judge_calls.store(0);
    const std::string r_math = http_call(
        "POST", "/v1/chat/completions",
        "{\"model\":\"qwen4\",\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"TASK_MATH_UNANIMOUS\"}]}");
    CHECK(mock_chat_calls.load() == 3);
    CHECK(mock_judge_calls.load() == 0);
    CHECK(r_math.find("X-OpenCast-Route: math_formal") != std::string::npos);
    CHECK(r_math.find("Result is $\\\\boxed{ 42 }$.") != std::string::npos); /* shortest 19-tok branch picked! */
    CHECK(r_math.find("\"completion_tokens\":95") != std::string::npos);      /* 31 + 19 + 45 = 95 total */

    /* Case D: Python route (`python_backend`) 3-stream disagreement + broken syntax filter +
     *         4th-stream Focused Differential Judge with JudgePinTicket! */
    mock_chat_calls.store(0);
    mock_judge_calls.store(0);
    mock_judge_forced_route.store(-99);
    const std::string r_py = http_call(
        "POST", "/v1/chat/completions",
        "{\"model\":\"qwen4\",\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"TASK_PY_JUDGE\"}]}");
    CHECK(mock_chat_calls.load() == 4);
    CHECK(mock_judge_calls.load() == 1);
    CHECK(mock_judge_forced_route.load() == 1); /* JudgePinTicket pinned Judge to python_backend (1)! */
    CHECK(r_py.find("judge_verified") != std::string::npos);
    {
        std::lock_guard<std::mutex> lk(mock_mu);
        /* Broken-syntax sibling (`x * 999`) must have been filtered out before Judge! */
        CHECK(last_judge_body.find("x * 999") == std::string::npos);
        CHECK(last_judge_body.find("x * 2") != std::string::npos);
        CHECK(last_judge_body.find("x + 1") != std::string::npos);
    }

    /* Check live stats endpoint */
    const std::string r_stats = http_call("GET", "/_opencast/ttc/stats", "");
    CHECK(r_stats.find("\"ttc_synthesized\":1") != std::string::npos);
    CHECK(r_stats.find("\"ttc_fast_exit_consensus\":1") != std::string::npos);
    CHECK(r_stats.find("\"ttc_fast_exit_light\":2") != std::string::npos);
    CHECK(r_stats.find("\"judge_pins_armed\":1") != std::string::npos);

    gw.stop();
    mock_stop.store(true, std::memory_order_release);
    (void)::shutdown(mock_lfd, SHUT_RDWR);
    ::close(mock_lfd);
    if (mock_srv.joinable()) mock_srv.join();
}

void test_v631_v3_derived_hc_inference() {
    std::string err;
    ocast::BundleFile bf;

    /* 1. v3-derived qfn-style bundle: policy JSON omits `"hc"`, `router.mu` is (4, 16), `tgate.mu` is (3, 4, 16). */
    std::vector<std::pair<std::string, std::pair<std::vector<uint32_t>, std::vector<float>>>> ts_hc4 = {
        { "router.mu", { { 4u, 16u }, std::vector<float>(64, 0.25f) } },
        { "tgate.mu",  { { 3u, 4u, 16u }, std::vector<float>(192, 0.5f) } },
    };
    const char* pol_no_hc = R"({"mode":"cast","scale":1.0,"token_gates":{"scale":1.0,"gates":[{"name":"g0"},{"name":"g1"},{"name":"g2"}]}})";
    auto b_hc4 = build_ocast(pol_no_hc, ts_hc4);
    CHECK(ocast::parse_bytes(b_hc4, "v3_qfn.ocast", &bf, &err) == 0);
    CHECK(!bf.policy.has_explicit_hc);
    CHECK(bf.policy.hc == 4);

    /* 2. v3-derived 27b/inkling-style 2D `tgate.mu` (3, 16) with no `"hc"` and no `router.mu`: infers `hc == 1` (not 3!). */
    std::vector<std::pair<std::string, std::pair<std::vector<uint32_t>, std::vector<float>>>> ts_tg_hc1 = {
        { "tgate.mu", { { 3u, 16u }, std::vector<float>(48, 0.1f) } },
    };
    auto b_hc1 = build_ocast(pol_no_hc, ts_tg_hc1);
    CHECK(ocast::parse_bytes(b_hc1, "v3_27b_tg.ocast", &bf, &err) == 0);
    CHECK(!bf.policy.has_explicit_hc);
    CHECK(bf.policy.hc == 1);

    /* 3. Token-gate-only 2D `tgate.mu` (12, 16) with 3 gates and no `"hc"`: infers `hc == 4` (12 / 3). */
    std::vector<std::pair<std::string, std::pair<std::vector<uint32_t>, std::vector<float>>>> ts_tg_hc4 = {
        { "tgate.mu", { { 12u, 16u }, std::vector<float>(192, 0.1f) } },
    };
    auto b_tg_hc4 = build_ocast(pol_no_hc, ts_tg_hc4);
    CHECK(ocast::parse_bytes(b_tg_hc4, "v3_hy4_tg.ocast", &bf, &err) == 0);
    CHECK(bf.policy.hc == 4);
}

void test_v64_deterministic_layer_stride_table() {
    ocast_host_reset_plugin_state();

    /* Simulate a single-band (M == 1 on EVERY layer) Radiance build AND a single shared
     * BoundOpInstance across layers 10, 11, 12, proving zero-heuristic pointer-stride resolution
     * (including reverse-order token-gate launches calibrated from gcfg_ptr + align64(G*20)). */
    const int64_t n = 4, hc = 1, R = 1, X = 1, G = 1, ms = 4;
    ocast::LayerStrideTable tbl{};
    tbl.cast_layer_first   = 10;
    tbl.tgate_layer_first  = 10;
    tbl.cast_stride_bytes  = (size_t)(X * hc * n) * sizeof(float);
    tbl.tgate_stride_bytes = (size_t)(G * hc * n) * sizeof(float);

    /* Per-layer distinct .ocast expert directions and gate directions. */
    std::vector<float> ocast_v10 = { 1.0f, 0.0f, 0.0f, 0.0f };
    std::vector<float> ocast_v11 = { 0.0f, 2.0f, 0.0f, 0.0f };
    std::vector<float> ocast_v12 = { 0.0f, 0.0f, 3.0f, 0.0f };
    std::vector<float> ecfg_add  = { 0.0f, 0.0f, 0.0f, 1.0f };

    std::vector<float> ocast_tv10 = { 0.0f, 0.0f, 0.0f, 0.5f };
    std::vector<float> ocast_tv11 = { 0.25f, 0.0f, 0.0f, 0.0f };
    std::vector<float> gsteer_add = { 1.0f, 0.0f, 0.0f, 0.0f };

    tbl.layers[10].present = true;
    tbl.layers[10].d_v = ocast_v10.data(); tbl.layers[10].d_ecfg = ecfg_add.data();
    tbl.layers[10].d_tv = ocast_tv10.data(); tbl.layers[10].d_gsteer = gsteer_add.data();

    tbl.layers[11].present = true;
    tbl.layers[11].d_v = ocast_v11.data(); tbl.layers[11].d_ecfg = ecfg_add.data();
    tbl.layers[11].d_tv = ocast_tv11.data(); tbl.layers[11].d_gsteer = gsteer_add.data();

    tbl.layers[12].present = true;
    tbl.layers[12].d_v = ocast_v12.data(); tbl.layers[12].d_ecfg = ecfg_add.data();

    /* Contiguous simulated Radiance ControlVector allocation:
     *   [dir (16 layers * 4 floats), rmap (3 ints), ..., gcfg (5 floats -> align64 = 64 B), tgate_dir (2 layers * 4 floats)] */
    std::vector<float> shim_cv_dir((size_t)(16 * X * hc * n), 0.0f);
    std::vector<int32_t> rmap = { 0, 0, 0 };
    std::vector<int32_t> sr(ms, 0);
    int32_t on_ans = 4; /* slot 0, phase 4 */

    /* Deliberately initialize BoundOpInstance with WRONG fallback layer = 10 for ALL calls! */
    ocast::BoundOpInstance shared_bi{};
    shared_bi.op_kind     = 1;
    shared_bi.layer       = 10;
    shared_bi.layer_table = &tbl;
    shared_bi.d_v         = ocast_v10.data();
    shared_bi.d_ecfg      = ecfg_add.data();

    RadParam ap[] = {
        pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", R),
        pi("n_experts", X), pi("max_slots", ms), pf("scale", 1.0), ps("dtype", "f32"),
    };
    std::vector<float> h(4, 0.0f);
    for (int lid = 10; lid <= 12; ++lid) {
        float* layer_shim_ptr = shim_cv_dir.data() + (size_t)lid * (size_t)(X * hc * n);
        RadTensor ts[] = {
            make_t(h.data(), RAD_F32, 1, n),
            make_t(layer_shim_ptr, RAD_F32, X * hc * n),
            make_t(&on_ans, RAD_I32, 1),
            make_t(sr.data(), RAD_I32, ms),
            make_t(rmap.data(), RAD_I32, R * 3),
        };
        RadArgs a{};
        a.t = ts; a.n_t = 5; a.p = ap; a.n_p = 8; a.instance = &shared_bi;
        CHECK(ocast_hc_cast_add_host(&a, nullptr) == RAD_OK);
    }
    /* Every layer 10, 11, 12 must have applied its OWN distinct vector despite M==1 and shared_bi! */
    CHECK_NEAR(h[0], 1.0f, 1e-6);
    CHECK_NEAR(h[1], 2.0f, 1e-6);
    CHECK_NEAR(h[2], 3.0f, 1e-6);

    /* Explicit PIO("layer_idx") override must bind layer 12 directly regardless of pointer. */
    {
        std::vector<float> h_exp(4, 0.0f);
        RadParam ap_exp[] = {
            pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", R),
            pi("n_experts", X), pi("max_slots", ms), pf("scale", 1.0), ps("dtype", "f32"),
            pi("layer_idx", 12),
        };
        RadTensor ts[] = {
            make_t(h_exp.data(), RAD_F32, 1, n),
            make_t(shim_cv_dir.data() + 10 * 4, RAD_F32, 4),
            make_t(&on_ans, RAD_I32, 1),
            make_t(sr.data(), RAD_I32, ms),
            make_t(rmap.data(), RAD_I32, R * 3),
        };
        RadArgs a{};
        a.t = ts; a.n_t = 5; a.p = ap_exp; a.n_p = 9; a.instance = &shared_bi;
        CHECK(ocast_hc_cast_add_host(&a, nullptr) == RAD_OK);
        CHECK_NEAR(h_exp[0], 0.0f, 1e-6);
        CHECK_NEAR(h_exp[2], 3.0f, 1e-6);
    }

    /* Reverse-order token-gate add (L11 launched BEFORE L10) calibrated via gcfg + align64(G*20). */
    alignas(64) uint8_t raw_tgate_slab[256] = {};
    float* gcfg_slab = reinterpret_cast<float*>(raw_tgate_slab);
    float* tdir_slab = reinterpret_cast<float*>(raw_tgate_slab + 64); /* align64(1 * 20) == 64 */
    tbl.calibrate_tgate_from_gcfg(gcfg_slab, 1);

    ocast::BoundOpInstance tg_bi{};
    tg_bi.op_kind     = 3;
    tg_bi.layer       = 10; /* deliberately stuck at 10 */
    tg_bi.layer_table = &tbl;
    tg_bi.d_tv        = ocast_tv10.data();
    tg_bi.d_gsteer    = gsteer_add.data();

    std::vector<float> h_tg(4, 0.0f);
    float rg_one = 1.0f;
    RadParam tgp[] = {
        pi("M", 1), pi("n", n), pi("hc", hc), pi("n_gates", G), pf("scale", 1.0), ps("dtype", "f32"),
    };
    {
        /* Launch L11 FIRST (tdir_slab + 4 floats)! */
        RadTensor ts[] = {
            make_t(h_tg.data(), RAD_F32, 1, n),
            make_t(tdir_slab + 4, RAD_F32, 4),
            make_t(&rg_one, RAD_F32, 1, 1),
        };
        RadArgs a{};
        a.t = ts; a.n_t = 3; a.p = tgp; a.n_p = 6; a.instance = &tg_bi;
        CHECK(ocast_hc_token_gate_add_host(&a, nullptr) == RAD_OK);
        CHECK_NEAR(h_tg[0], 0.25f, 1e-6);
        CHECK_NEAR(h_tg[3], 0.0f, 1e-6);
    }
    {
        /* Now launch L10 (tdir_slab + 0)! */
        RadTensor ts[] = {
            make_t(h_tg.data(), RAD_F32, 1, n),
            make_t(tdir_slab, RAD_F32, 4),
            make_t(&rg_one, RAD_F32, 1, 1),
        };
        RadArgs a{};
        a.t = ts; a.n_t = 3; a.p = tgp; a.n_p = 6; a.instance = &tg_bi;
        CHECK(ocast_hc_token_gate_add_host(&a, nullptr) == RAD_OK);
        CHECK_NEAR(h_tg[0], 0.25f, 1e-6);
        CHECK_NEAR(h_tg[3], 0.50f, 1e-6);
    }
}

void test_v64_mode5_fp64_subspace_project() {
    /* 1. Direct helper: Rank-3 orthogonal subspace removal across hc=2 streams in FP64. */
    const int64_t n = 8, hc = 2, rank = 3;
    std::vector<float> basis((size_t)(hc * rank * n), 0.0f);
    /* Stream 0 removes dims {0, 1, 2}; Stream 1 removes dims {3, 4, 5} (non-unit norms to verify ||u||^2 normalization). */
    basis[(0 * rank + 0) * n + 0] = 2.0f;
    basis[(0 * rank + 1) * n + 1] = 0.5f;
    basis[(0 * rank + 2) * n + 2] = 3.0f;
    basis[(1 * rank + 0) * n + 3] = 1.5f;
    basis[(1 * rank + 1) * n + 4] = 4.0f;
    basis[(1 * rank + 2) * n + 5] = 0.25f;

    std::vector<float> h((size_t)(hc * n));
    for (size_t i = 0; i < h.size(); ++i) h[i] = (float)(i + 1);
    const auto h_orig = h;

    /* Linear subspace_project (norm_preserve == 0, lambda == 1.0): exact zero along basis, exact identity on complement! */
    CHECK(ocast_host_subspace_project_f32(h.data(), basis.data(), n, hc, rank, 1.0f, 0, nullptr) == RAD_OK);
    CHECK_NEAR(h[0], 0.0f, 1e-6);
    CHECK_NEAR(h[1], 0.0f, 1e-6);
    CHECK_NEAR(h[2], 0.0f, 1e-6);
    for (int64_t i = 3; i < n; ++i) CHECK_NEAR(h[(size_t)i], h_orig[(size_t)i], 1e-6);
    CHECK_NEAR(h[(size_t)(n + 3)], 0.0f, 1e-6);
    CHECK_NEAR(h[(size_t)(n + 4)], 0.0f, 1e-6);
    CHECK_NEAR(h[(size_t)(n + 5)], 0.0f, 1e-6);
    CHECK_NEAR(h[(size_t)(n + 0)], h_orig[(size_t)(n + 0)], 1e-6);
    CHECK_NEAR(h[(size_t)(n + 7)], h_orig[(size_t)(n + 7)], 1e-6);

    /* Norm-preserving subspace_project_norm (norm_preserve == 1, rho == 1.10): preserves ||h|| * rho while zeroing basis! */
    std::vector<float> h_np = h_orig;
    const float rhos[2] = { 1.10f, 1.0f };
    CHECK(ocast_host_subspace_project_f32(h_np.data(), basis.data(), n, hc, rank, 1.0f, 1, rhos) == RAD_OK);
    CHECK_NEAR(h_np[0], 0.0f, 1e-6);
    CHECK_NEAR(h_np[1], 0.0f, 1e-6);
    CHECK_NEAR(h_np[2], 0.0f, 1e-6);
    double orig_n0 = 0.0, new_n0 = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        orig_n0 += (double)h_orig[(size_t)i] * h_orig[(size_t)i];
        new_n0  += (double)h_np[(size_t)i] * h_np[(size_t)i];
    }
    CHECK_NEAR(std::sqrt(new_n0), 1.10 * std::sqrt(orig_n0), 1e-4);

    /* 2. Mode 5 through hc_cast_add (Rank-2 expert via lr_u) AND hc_token_gate_add (Rank-2 gate via tv + tv2). */
    {
        std::vector<float> hm = { 3.0f, 4.0f, 5.0f, 6.0f };
        std::vector<float> dummy_dir(4, 1.0f);
        std::vector<float> lr_u = { 1.0f, 0.0f, 0.0f, 0.0f,
                                    0.0f, 1.0f, 0.0f, 0.0f }; /* rank 2: dims 0 & 1 */
        std::vector<float> ecfg = { 5.0f, 1.0f, 0.0f, 1.0f }; /* mode=5, target=1.0, linear */
        int32_t on_v = 4, sr_v = 0, rmap_v[3] = { 0, 0, 0 };
        ocast::BoundOpInstance bi{};
        bi.op_kind = 1; bi.lr_rank = 2;
        bi.d_v = dummy_dir.data(); bi.d_ecfg = ecfg.data(); bi.d_lr_u = lr_u.data();
        RadTensor ts[] = {
            make_t(hm.data(), RAD_F32, 1, 4),
            make_t(dummy_dir.data(), RAD_F32, 4),
            make_t(&on_v, RAD_I32, 1),
            make_t(&sr_v, RAD_I32, 1),
            make_t(rmap_v, RAD_I32, 3),
        };
        RadParam p[] = {
            pi("M", 1), pi("n", 4), pi("hc", 1), pi("n_routes", 1),
            pi("n_experts", 1), pi("max_slots", 1), pf("scale", 1.0), ps("dtype", "f32"),
        };
        RadArgs a{};
        a.t = ts; a.n_t = 5; a.p = p; a.n_p = 8; a.instance = &bi;
        CHECK(ocast_hc_cast_add_host(&a, nullptr) == RAD_OK);
        CHECK_NEAR(hm[0], 0.0f, 1e-6);
        CHECK_NEAR(hm[1], 0.0f, 1e-6);
        CHECK_NEAR(hm[2], 5.0f, 1e-6);
        CHECK_NEAR(hm[3], 6.0f, 1e-6);

        /* Now Rank-2 token-gate mode 5 removing dims 2 & 3 via d_tv + d_tv2! */
        std::vector<float> tv1 = { 0.0f, 0.0f, 1.0f, 0.0f };
        std::vector<float> tv2 = { 0.0f, 0.0f, 0.0f, 1.0f };
        std::vector<float> gs  = { 1.0f, 5.0f, 1.0f, 0.0f }; /* active, mode=5, target=1.0, linear */
        float rg_v = 1.0f;
        ocast::BoundOpInstance gbi{};
        gbi.op_kind = 3; gbi.d_tv = tv1.data(); gbi.d_tv2 = tv2.data(); gbi.d_gsteer = gs.data();
        RadTensor gts[] = {
            make_t(hm.data(), RAD_F32, 1, 4),
            make_t(tv1.data(), RAD_F32, 4),
            make_t(&rg_v, RAD_F32, 1, 1),
        };
        RadParam gp[] = {
            pi("M", 1), pi("n", 4), pi("hc", 1), pi("n_gates", 1), pf("scale", 1.0), ps("dtype", "f32"),
        };
        RadArgs ga{};
        ga.t = gts; ga.n_t = 3; ga.p = gp; ga.n_p = 6; ga.instance = &gbi;
        CHECK(ocast_hc_token_gate_add_host(&ga, nullptr) == RAD_OK);
        CHECK_NEAR(hm[2], 0.0f, 1e-6);
        CHECK_NEAR(hm[3], 0.0f, 1e-6);
    }
}

void test_v64_split_layer_dual_probe_cond_latch() {
    ocast_host_reset_plugin_state();

    /* 2 gates: g0 (cond_probe at L8 along dim 0), g1 (cond_probe at L14 along dim 1),
     * plus g2 (decode gate requiring cond latch, along dim 2). CAST expert 0 also requires cond latch! */
    const int64_t n = 4, hc = 1, G = 3, ms = 4;
    std::vector<float> gtbl((size_t)(2 * G * n), 0.0f); /* mu = 0, c[g] = unit_g */
    gtbl[(size_t)(G + 0) * n + 0] = 1.0f;
    gtbl[(size_t)(G + 1) * n + 1] = 1.0f;
    gtbl[(size_t)(G + 2) * n + 2] = 1.0f;
    std::vector<float> gcfg = {
        0.5f, 0.8f, 1.0f, 1.0f, 7.0f,
        0.5f, 0.8f, 1.0f, 1.0f, 7.0f,
        0.5f, 0.8f, 1.0f, 1.0f, 7.0f,
    };
    uint32_t cond_latch[OPENCAST_MAX_PLUGIN_SLOTS] = {};

    ocast::BoundOpInstance bi{};
    bi.d_gtbl               = gtbl.data();
    bi.d_gcfg               = gcfg.data();
    bi.cond_probe_mask      = (1u << 0) | (1u << 1);
    bi.require_cond_gmask   = (1u << 2);
    bi.require_cond_experts = 1;
    bi.cond_mode_and        = 0; /* OR-latch */
    bi.d_slot_cond_latch    = cond_latch;

    auto eval_prefill_split = [&](const std::vector<float>& h_l8_last,
                                  const std::vector<float>& h_l14_last) {
        /* 2-row prefill on slot 1: row 0 would fire everything, row 1 is final prompt token (last-row-wins!). */
        std::vector<float> h8 = { 1.0f, 1.0f, 0.0f, 0.0f,
                                  h_l8_last[0], h_l8_last[1], h_l8_last[2], h_l8_last[3] };
        std::vector<float> h14 = { 1.0f, 1.0f, 0.0f, 0.0f,
                                   h_l14_last[0], h_l14_last[1], h_l14_last[2], h_l14_last[3] };
        int32_t on_pf[2] = { (1 << 8) | 1, (1 << 8) | 1 }; /* slot 1, phase 1 */
        float rg[6] = { -9.0f, -9.0f, -9.0f, -9.0f, -9.0f, -9.0f };
        RadParam p8[] = {
            pi("M", 2), pi("n", n), pi("hc", hc), pi("n_gates", G), ps("dtype", "f32"), pi("eval_mask", 1),
        };
        RadParam p14[] = {
            pi("M", 2), pi("n", n), pi("hc", hc), pi("n_gates", G), ps("dtype", "f32"), pi("eval_mask", 2),
        };
        RadTensor t8[] = {
            make_t(h8.data(), RAD_F32, 2, n), make_t(gtbl.data(), RAD_F32, 2 * G * n),
            make_t(gcfg.data(), RAD_F32, G, 5), make_t(on_pf, RAD_I32, 2), make_t(rg, RAD_F32, 2, G),
        };
        RadTensor t14[] = {
            make_t(h14.data(), RAD_F32, 2, n), make_t(gtbl.data(), RAD_F32, 2 * G * n),
            make_t(gcfg.data(), RAD_F32, G, 5), make_t(on_pf, RAD_I32, 2), make_t(rg, RAD_F32, 2, G),
        };
        RadArgs a8{};  a8.t  = t8;  a8.n_t  = 5; a8.p  = p8;  a8.n_p  = 6; a8.instance  = &bi;
        RadArgs a14{}; a14.t = t14; a14.n_t = 5; a14.p = p14; a14.n_p = 6; a14.instance = &bi;
        CHECK(ocast_hc_token_gate_eval_host(&a8, nullptr) == RAD_OK);
        CHECK(ocast_hc_token_gate_eval_host(&a14, nullptr) == RAD_OK);
        /* Prefill row_gates outputs must remain 0.0f so prefill is never steered! */
        CHECK_NEAR(rg[3 + 0], 0.0f, 1e-6);
        CHECK_NEAR(rg[3 + 1], 0.0f, 1e-6);
    };

    auto check_decode_steered = [&]() -> std::pair<float, float> {
        /* Returns (expert_delta_dim3, gate2_rg_alpha) on decode phase 4 for slot 1. */
        std::vector<float> hd = { 0.0f, 0.0f, 1.0f, 0.0f };
        int32_t on_dec = (1 << 8) | 4;
        float rg[3] = {};
        RadParam pe[] = {
            pi("M", 1), pi("n", n), pi("hc", hc), pi("n_gates", G), ps("dtype", "f32"), pi("eval_mask", 4),
        };
        RadTensor te[] = {
            make_t(hd.data(), RAD_F32, 1, n), make_t(gtbl.data(), RAD_F32, 2 * G * n),
            make_t(gcfg.data(), RAD_F32, G, 5), make_t(&on_dec, RAD_I32, 1), make_t(rg, RAD_F32, 1, G),
        };
        RadArgs ae{}; ae.t = te; ae.n_t = 5; ae.p = pe; ae.n_p = 6; ae.instance = &bi;
        CHECK(ocast_hc_token_gate_eval_host(&ae, nullptr) == RAD_OK);

        std::vector<float> dir = { 0.0f, 0.0f, 0.0f, 1.5f };
        int32_t sr[ms] = { 0, 0, 0, 0 };
        int32_t rm[3]  = { 0, 0, 0 };
        bi.d_v = dir.data();
        RadParam pa[] = {
            pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", 1),
            pi("n_experts", 1), pi("max_slots", ms), pf("scale", 1.0), ps("dtype", "f32"),
        };
        RadTensor ta[] = {
            make_t(hd.data(), RAD_F32, 1, n), make_t(dir.data(), RAD_F32, 4),
            make_t(&on_dec, RAD_I32, 1), make_t(sr, RAD_I32, ms), make_t(rm, RAD_I32, 3),
        };
        RadArgs aa{}; aa.t = ta; aa.n_t = 5; aa.p = pa; aa.n_p = 8; aa.instance = &bi;
        CHECK(ocast_hc_cast_add_host(&aa, nullptr) == RAD_OK);
        return { hd[3], rg[2] };
    };

    /* 1. Neither L8 nor L14 fires on final prefill token -> decode completely unsteered! */
    eval_prefill_split({ 0.0f, 0.0f, 1.0f, 0.0f }, { 0.0f, 0.0f, 1.0f, 0.0f });
    CHECK(cond_latch[1] == 0u);
    auto r_none = check_decode_steered();
    CHECK_NEAR(r_none.first, 0.0f, 1e-6);
    CHECK_NEAR(r_none.second, 0.0f, 1e-6);

    /* 2. Only L14 fires -> OR-latch engages decode steering, while AND-latch blocks it! */
    eval_prefill_split({ 0.0f, 0.0f, 1.0f, 0.0f }, { 0.0f, 1.0f, 0.0f, 0.0f });
    CHECK(cond_latch[1] == (1u << 1));
    auto r_or = check_decode_steered();
    CHECK_NEAR(r_or.first, 1.5f, 1e-6);
    CHECK_NEAR(r_or.second, 1.0f, 1e-6);

    bi.cond_mode_and = 1;
    auto r_and_partial = check_decode_steered();
    CHECK_NEAR(r_and_partial.first, 0.0f, 1e-6);
    CHECK_NEAR(r_and_partial.second, 0.0f, 1e-6);

    /* 3. Both L8 and L14 fire -> AND-latch engages decode steering! */
    eval_prefill_split({ 1.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f, 0.0f });
    CHECK(cond_latch[1] == ((1u << 0) | (1u << 1)));
    auto r_and_both = check_decode_steered();
    CHECK_NEAR(r_and_both.first, 1.5f, 1e-6);
    CHECK_NEAR(r_and_both.second, 1.0f, 1e-6);

    /* 4. Slot recycled with negative prompt -> bits cleared cleanly without stale latch! */
    bi.cond_mode_and = 0;
    eval_prefill_split({ -1.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, -1.0f, 0.0f, 0.0f });
    CHECK(cond_latch[1] == 0u);
    auto r_recycled = check_decode_steered();
    CHECK_NEAR(r_recycled.first, 0.0f, 1e-6);
    CHECK_NEAR(r_recycled.second, 0.0f, 1e-6);
}

void test_v64_rollback_exact_ema_and_hysteresis() {
    ocast_host_reset_plugin_state();

    /* Pure EMA + Schmitt-trigger hysteresis (kp=1, ki=0, kd=0, ema_alpha=0.5, tau_on=0.60, tau_off=0.30). */
    const int64_t G = 1, ms = 4, ph = 65;
    std::vector<float> pid_cfg  = { 1.0f, 0.0f, 0.0f, 0.0f, 1.0f };
    std::vector<float> gcfg     = { 0.0f, 1.0f, 1.0f, 1.0f, 7.0f };
    std::vector<float> ema_cfg  = { 0.5f, 1.0f, 0.60f, 0.30f };
    std::vector<float> pst((size_t)(ms * G * ph * 2), 0.0f);
    std::vector<float> ema_hist((size_t)(OPENCAST_MAX_PLUGIN_SLOTS * 8 * OPENCAST_PID_HIST_CAP * 2), 0.0f);

    ocast::BoundOpInstance bi{};
    bi.has_gate_ema    = 1;
    bi.d_gcfg          = gcfg.data();
    bi.d_gate_ema_cfg  = ema_cfg.data();
    bi.d_slot_ema_hist = ema_hist.data();

    RadParam pp[] = { pi("M", 4), pi("n_gates", G), pi("max_slots", ms), pi("pid_hist", ph) };

    /* Step 1: SpecDec batch of 4 tokens on slot 0:
     *   j=0 (seq start 0x10): raw=0.40 -> ema=0.20 (<0.60, latch=0) -> alpha=0
     *   j=1 (committed):      raw=0.60 -> ema=0.40 (<0.60, latch=0) -> alpha=0
     *   j=2 (REJECTED draft): raw=1.00 -> ema=0.70 (>=0.60, latch=1!) -> alpha=0.70
     *   j=3 (REJECTED draft): raw=1.00 -> ema=0.85 (latch=1!) -> alpha=0.85 */
    {
        float rg[4] = { 0.40f, 0.60f, 1.00f, 1.00f };
        int32_t on[4] = { 0x10 | 3, 3, 3, 3 };
        int32_t cu[2] = { 0, 4 };
        int32_t acc[1] = { 1 };
        RadTensor ts[] = {
            make_t(rg, RAD_F32, 4, 1), make_t(pid_cfg.data(), RAD_F32, 1, 5),
            make_t(gcfg.data(), RAD_F32, 1, 5), make_t(on, RAD_I32, 4),
            make_t(cu, RAD_I32, 2), make_t(acc, RAD_I32, 1),
            make_t(pst.data(), RAD_F32, ms * G * ph * 2),
        };
        RadArgs a{}; a.t = ts; a.n_t = 7; a.p = pp; a.n_p = 4; a.instance = &bi;
        CHECK(ocast_hc_token_gate_pid_host(&a, nullptr) == RAD_OK);
        CHECK_NEAR(rg[0], 0.0f, 1e-6);
        CHECK_NEAR(rg[1], 0.0f, 1e-6);
        CHECK_NEAR(rg[2], 0.70f, 1e-6);
        CHECK_NEAR(rg[3], 0.85f, 1e-6);
    }

    /* Step 2: Only n_acc = 2 tokens were accepted (j=0 and j=1; j=2,3 rejected!).
     *   Must rewind to j=1 state (ema_prev = 0.40, latch_prev = 0)!
     *   With new token raw = 0.50 -> ema = 0.45 (< tau_on=0.60, latch MUST STILL BE 0 -> alpha=0.0,
     *   whereas without rollback latch_prev=1 would have kept latch=1 since 0.45 >= tau_off=0.30!). */
    {
        RadParam pp1[] = { pi("M", 1), pi("n_gates", G), pi("max_slots", ms), pi("pid_hist", ph) };
        float rg[1] = { 0.50f };
        int32_t on[1] = { 3 };
        int32_t cu[2] = { 0, 1 };
        int32_t acc[1] = { 2 }; /* rewinds to prev_idx = 1! */
        RadTensor ts[] = {
            make_t(rg, RAD_F32, 1, 1), make_t(pid_cfg.data(), RAD_F32, 1, 5),
            make_t(gcfg.data(), RAD_F32, 1, 5), make_t(on, RAD_I32, 1),
            make_t(cu, RAD_I32, 2), make_t(acc, RAD_I32, 1),
            make_t(pst.data(), RAD_F32, ms * G * ph * 2),
        };
        RadArgs a{}; a.t = ts; a.n_t = 7; a.p = pp1; a.n_p = 4; a.instance = &bi;
        CHECK(ocast_hc_token_gate_pid_host(&a, nullptr) == RAD_OK);
        CHECK_NEAR(rg[0], 0.0f, 1e-6); /* Proves rejected draft hysteresis latch rolled back! */
    }

    /* Step 3: Committed spike raw=1.0 -> ema = 0.5*1.0 + 0.5*0.45 = 0.725 >= 0.60 -> latch turns ON!
     * Step 4: Drop into hysteresis deadband raw=0.0 -> ema = 0.3625 >= tau_off(0.30) -> STAYS ON!
     * Step 5: Further drop raw=0.0 -> ema = 0.18125 < tau_off(0.30) -> latch turns OFF (0.0)! */
    RadParam pp1[] = { pi("M", 1), pi("n_gates", G), pi("max_slots", ms), pi("pid_hist", ph) };
    auto step1 = [&](float raw_in) {
        float rg = raw_in;
        int32_t on = 3, cu[2] = { 0, 1 }, acc = 1;
        RadTensor ts[] = {
            make_t(&rg, RAD_F32, 1, 1), make_t(pid_cfg.data(), RAD_F32, 1, 5),
            make_t(gcfg.data(), RAD_F32, 1, 5), make_t(&on, RAD_I32, 1),
            make_t(cu, RAD_I32, 2), make_t(&acc, RAD_I32, 1),
            make_t(pst.data(), RAD_F32, ms * G * ph * 2),
        };
        RadArgs a{}; a.t = ts; a.n_t = 7; a.p = pp1; a.n_p = 4; a.instance = &bi;
        CHECK(ocast_hc_token_gate_pid_host(&a, nullptr) == RAD_OK);
        return rg;
    };
    CHECK_NEAR(step1(1.0f), 0.725f, 1e-5);
    CHECK_NEAR(step1(0.0f), 0.3625f, 1e-5);
    CHECK_NEAR(step1(0.0f), 0.0f, 1e-6);
}

void test_v64_dual_think_router_guards_and_gate_inhibition() {
    ocast_host_reset_plugin_state();

    /* 1. Verify v6.4 policy JSON loader extensions & cross-gate inhibition matrix resolution. */
    {
        const char* pol_v64 = R"({
            "mode": "cast", "hc": 1, "scale": 1.0, "layer_range": [10, 12],
            "cast": {
                "router_layer": 10, "n_routes": 2, "n_experts": 2,
                "router_bias": [0.1, -0.1],
                "think_router_bias": [-0.2, 0.4],
                "route_map": [[0, 0, 0], [1, 1, 1]],
                "expert_inject_mode": ["subspace_project", "geodesic_cosine_clamp"],
                "expert_guard_suspend_mask": [["has_tools", "has_grammar"], 0],
                "require_cond_latch": true,
                "cond_mode": "or"
            },
            "token_gates": {
                "scale": 1.0,
                "gates": [
                    { "name": "code_fence", "gate_layer": 10, "cond_probe": true, "inhibit": { "prose_polish": 0.8 } },
                    { "name": "prose_polish", "gate_layer": 10, "require_cond_latch": true,
                      "ema_alpha": 0.35, "hyst_tau_on": 0.65, "hyst_tau_off": 0.25,
                      "guard_suspend_mask": ["has_grammar", "turn_tool_error"] }
                ]
            }
        })";
        std::vector<std::pair<std::string, std::pair<std::vector<uint32_t>, std::vector<float>>>> ts = {
            { "router.mu", { { 1u, 4u }, { 0.0f, 0.0f, 0.0f, 0.0f } } },
        };
        std::string err;
        ocast::BundleFile bf;
        CHECK(ocast::parse_bytes(build_ocast(pol_v64, ts), "v64.ocast", &bf, &err) == 0);
        CHECK(bf.policy.think_router_bias.size() == 2);
        CHECK_NEAR(bf.policy.think_router_bias[1], 0.4f, 1e-6);
        CHECK(bf.policy.require_cond_latch);
        CHECK(bf.policy.cond_probe_gate_mask() == 1u);
        CHECK(bf.policy.require_cond_gate_mask() == 2u);
        CHECK(bf.policy.any_gate_ema_or_hysteresis());
        CHECK(bf.policy.expert_guard_suspend_mask.size() == 2);
        CHECK(bf.policy.expert_guard_suspend_mask[0] == (OCAST_GUARD_HAS_TOOLS | OCAST_GUARD_HAS_GRAMMAR));
        CHECK(bf.policy.token_gates[1].guard_suspend_mask == (OCAST_GUARD_HAS_GRAMMAR | OCAST_GUARD_TURN_TOOL_ERROR));
        const auto inh = bf.policy.resolved_gate_inhibit_matrix();
        CHECK(inh.size() == 4);
        CHECK_NEAR(inh[0 * 2 + 1], 0.8f, 1e-6);
        CHECK_NEAR(inh[1 * 2 + 0], 0.0f, 1e-6);
    }

    /* 2. Verify extract_request_guard_flags_json on multi-turn tool-error + JSON-schema payload. */
    {
        const std::string req_body = R"({
            "model": "qwen4",
            "tools": [{"type":"function","function":{"name":"exec"}}],
            "response_format": {"type":"json_schema","json_schema":{"name":"out"}},
            "messages": [
                {"role":"user","content":"Run tests"},
                {"role":"assistant","content":""},
                {"role":"tool","content":"Traceback (most recent call last):\nAssertionError: failed"},
                {"role":"user","content":"Fix it"}
            ]
        })";
        const uint32_t gf = ocast::extract_request_guard_flags_json(req_body);
        const uint32_t want = OCAST_GUARD_HAS_TOOLS | OCAST_GUARD_HAS_GRAMMAR |
                              OCAST_GUARD_TURN_MULTI | OCAST_GUARD_TURN_TOOL_RESULT |
                              OCAST_GUARD_TURN_TOOL_ERROR | OCAST_GUARD_TURN_BOUNDARY;
        CHECK(gf == want);
    }

    /* 3. Verify Dual Think-vs-Answer Routing + Structural Guard Suspension + Cross-Gate Inhibition! */
    const int64_t n = 4, hc = 1, R = 2, X = 2, G = 2, ms = 4;
    /* Primary/Answer router picks Route 0 along dim 0; Thinking router picks Route 1 along dim 0! */
    std::vector<float> rtbl((size_t)((1 + R) * n + R), 0.0f);
    std::vector<float> think_rtbl((size_t)((1 + R) * n + R), 0.0f);
    rtbl[(size_t)(1 + 0) * n + 0]       = 5.0f; /* Answer route -> 0 */
    think_rtbl[(size_t)(1 + 1) * n + 0] = 5.0f; /* Think route  -> 1 */

    int32_t slot_rt[OPENCAST_MAX_PLUGIN_SLOTS];
    int32_t slot_th_rt[OPENCAST_MAX_PLUGIN_SLOTS];
    uint32_t slot_gf[OPENCAST_MAX_PLUGIN_SLOTS] = {};
    std::fill_n(slot_rt, OPENCAST_MAX_PLUGIN_SLOTS, -1);
    std::fill_n(slot_th_rt, OPENCAST_MAX_PLUGIN_SLOTS, -1);

    uint32_t exp_gmask[2] = { OCAST_GUARD_HAS_GRAMMAR, 0u }; /* expert 0 suspended on HAS_GRAMMAR */
    float ginh[4] = { 0.0f, 0.75f, 0.0f, 0.0f };             /* gate 0 inhibits 75% of gate 1 at rg[0]=1.0 */

    ocast::BoundOpInstance bi{};
    bi.has_think_router   = 1;
    bi.d_rtbl             = rtbl.data();
    bi.d_think_rtbl       = think_rtbl.data();
    bi.d_slot_route       = slot_rt;
    bi.d_slot_think_route = slot_th_rt;
    bi.d_slot_guard_flags = slot_gf;
    bi.d_exp_guard_mask   = exp_gmask;
    bi.d_gate_inhibit     = ginh;

    /* Prefill on slot 0 (unguarded): should latch route=0 (answer) and think_route=1 (thinking)! */
    std::vector<float> h_pf = { 1.0f, 0.0f, 0.0f, 0.0f };
    int32_t on_pf = 1;
    std::vector<int32_t> sr(ms, -1);
    RadParam rp[] = { pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", R),
                      pi("max_slots", ms), pf("min_margin", 0.0), ps("dtype", "f32") };
    {
        RadTensor ts[] = {
            make_t(h_pf.data(), RAD_F32, 1, n), make_t(rtbl.data(), RAD_F32, (int64_t)rtbl.size()),
            make_t(&on_pf, RAD_I32, 1), make_t(sr.data(), RAD_I32, ms),
        };
        RadArgs a{}; a.t = ts; a.n_t = 4; a.p = rp; a.n_p = 7; a.instance = &bi;
        CHECK(ocast_hc_cast_route_host(&a, nullptr) == RAD_OK);
        CHECK(sr[0] == 0 && slot_rt[0] == 0 && slot_th_rt[0] == 1 && slot_gf[0] == 0u);
    }

    /* Expert 0 adds +1.0 to dim 1; Expert 1 adds +2.0 to dim 2.
     * Gate 0 adds +0.5 to dim 0; Gate 1 adds +1.0 to dim 3. */
    std::vector<float> dir = { 0.0f, 1.0f, 0.0f, 0.0f,
                               0.0f, 0.0f, 2.0f, 0.0f };
    std::vector<int32_t> rmap = { 0, 0, 0, 1, 1, 1 };
    std::vector<float> tv = { 0.5f, 0.0f, 0.0f, 0.0f,
                              0.0f, 0.0f, 0.0f, 1.0f };
    bi.d_v  = dir.data();
    bi.d_tv = tv.data();

    auto run_fused_phase = [&](int32_t phase_val, float rg0, float rg1) {
        std::vector<float> h(4, 0.0f);
        int32_t on_v = phase_val;
        float rg[2] = { rg0, rg1 };
        RadParam fp[] = {
            pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", R), pi("n_experts", X),
            pi("max_slots", ms), pi("n_gates", G), pf("scale", 1.0), pf("tscale", 1.0), ps("dtype", "f32"),
        };
        RadTensor ts[] = {
            make_t(h.data(), RAD_F32, 1, n), make_t(dir.data(), RAD_F32, X * n),
            make_t(&on_v, RAD_I32, 1), make_t(sr.data(), RAD_I32, ms),
            make_t(rmap.data(), RAD_I32, R * 3), make_t(tv.data(), RAD_F32, G * n),
            make_t(rg, RAD_F32, 1, G),
        };
        RadArgs a{}; a.t = ts; a.n_t = 7; a.p = fp; a.n_p = 10; a.instance = &bi;
        CHECK(ocast_hc_cast_tgate_add_host(&a, nullptr) == RAD_OK);
        return h;
    };

    /* Phase 3 (thinking) must steer with Expert 1 (dim 2 == 2.0), NOT Expert 0!
     * And with rg0=1.0, rg1=1.0, Gate 0 inhibits 75% of Gate 1 -> dim 3 == 0.25! */
    const auto h_think = run_fused_phase(3, 1.0f, 1.0f);
    CHECK_NEAR(h_think[0], 0.50f, 1e-6);
    CHECK_NEAR(h_think[1], 0.00f, 1e-6);
    CHECK_NEAR(h_think[2], 2.00f, 1e-6);
    CHECK_NEAR(h_think[3], 0.25f, 1e-6);

    /* Phase 4 (answer, unguarded) must steer with Expert 0 (dim 1 == 1.0), and with rg0=0, Gate 1 is uninhibited (1.0)! */
    const auto h_ans = run_fused_phase(4, 0.0f, 1.0f);
    CHECK_NEAR(h_ans[1], 1.00f, 1e-6);
    CHECK_NEAR(h_ans[2], 0.00f, 1e-6);
    CHECK_NEAR(h_ans[3], 1.00f, 1e-6);

    /* Now arm a RequestTicket with OCAST_GUARD_HAS_GRAMMAR and re-run prefill:
     * Phase 4 Expert 0 (prose) MUST BE SUSPENDED (dim 1 == 0.0), while Phase 3 Expert 1 remains active! */
    (void)ocast::telemetry_arm_request_ticket(-1, false, OCAST_GUARD_HAS_GRAMMAR, -1);
    {
        RadTensor ts[] = {
            make_t(h_pf.data(), RAD_F32, 1, n), make_t(rtbl.data(), RAD_F32, (int64_t)rtbl.size()),
            make_t(&on_pf, RAD_I32, 1), make_t(sr.data(), RAD_I32, ms),
        };
        RadArgs a{}; a.t = ts; a.n_t = 4; a.p = rp; a.n_p = 7; a.instance = &bi;
        CHECK(ocast_hc_cast_route_host(&a, nullptr) == RAD_OK);
        CHECK(slot_gf[0] == OCAST_GUARD_HAS_GRAMMAR);
    }
    const auto h_ans_guarded = run_fused_phase(4, 0.0f, 0.0f);
    CHECK_NEAR(h_ans_guarded[1], 0.00f, 1e-6); /* Expert 0 suspended by HAS_GRAMMAR! */
    const auto h_th_guarded = run_fused_phase(3, 0.0f, 0.0f);
    CHECK_NEAR(h_th_guarded[2], 2.00f, 1e-6);  /* Expert 1 unaffected! */
}

void test_v65_multiview_mlp_router_soft_blend_and_difficulty_head() {
    /* Verify:
     *  1. Multi-view context pooling (`z_last` + `z_ctx`) rescues long-context prompts where the
     *     final token `h[-1]` looks like generic concise QA (`dim 0`), while the prompt context
     *     `h[0..2]` carries deep math/code intent (`dim 1`).
     *  2. Top-2 Soft-Blending activates BOTH primary and secondary orthogonal experts (`w1 + w2 = 1`)
     *     in Phase 4 (`hc_cast_add` & `hc_cast_tgate_add`) instead of destructive tie-abstention!
     *  3. Difficulty Value-Head (`q_hard >= unstarve_thresh`) penalizes short-budget routes AND
     *     unstarves `<think>` token caps in `hc_token_gate_pid` + skips `<think>` `anti_overthink`.
     */
    const int64_t n = 4, hc = 1, n_routes = 3, n_experts = 3, ms = 4;
    /* Routes:
     *   0 = concise_direct (short-budget: think=0 anti_overthink, ans=-1, max_think=512)
     *   1 = python_backend (think=-1, ans=1)
     *   2 = math_formal    (think=-1, ans=2)
     */
    std::vector<float> rtbl((size_t)((1 + n_routes) * n + n_routes), 0.0f);
    /* Linear router W: route 0 looks at dim 0; route 1 at dim 1; route 2 at dim 2. */
    rtbl[1 * n + 0] = 1.0f;
    rtbl[2 * n + 1] = 1.0f;
    rtbl[3 * n + 2] = 1.0f;

    /* Packed MLP table: d_proj = 3 (projects dims 0,1,2), d_hid = 2:
     *  - Hidden unit 0 fires on context dim 1 (`p_ctx[1]`, weight +4.0) -> boosts route 1 (+2.0) & difficulty!
     *  - Hidden unit 1 fires on context dim 2 (`p_ctx[2]`, weight +4.0) -> boosts route 2 (+1.9)!
     */
    const int32_t dp = 3, dh = 2;
    std::vector<float> mlp_tbl;
    /* P [3, 4]: identity on dims 0..2 */
    std::vector<float> P = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
    };
    /* W1 [2, 6]: inputs are [p_last(0..2), p_ctx(0..2)] */
    std::vector<float> W1 = {
        0, 0, 0,   0, 6.0f, 0,   /* u0 = SiLU(6 * p_ctx[1]) */
        0, 0, 0,   0, 0, 6.0f,   /* u1 = SiLU(6 * p_ctx[2]) */
    };
    std::vector<float> b1 = { 0.0f, 0.0f };
    /* W2 [3, 2]: u0 boosts route 1, u1 boosts route 2 */
    std::vector<float> W2 = {
        0.0f,  0.0f,
        0.55f, 0.0f,
        0.0f,  0.52f,
    };
    std::vector<float> b2 = { 0.0f, 0.0f, 0.0f };
    std::vector<float> val_w = { 2.0f, 2.0f };
    float val_b = -1.0f;
    std::vector<float> short_pen = { 1.5f, 0.0f, 0.0f };

    mlp_tbl.insert(mlp_tbl.end(), P.begin(), P.end());
    mlp_tbl.insert(mlp_tbl.end(), W1.begin(), W1.end());
    mlp_tbl.insert(mlp_tbl.end(), b1.begin(), b1.end());
    mlp_tbl.insert(mlp_tbl.end(), W2.begin(), W2.end());
    mlp_tbl.insert(mlp_tbl.end(), b2.begin(), b2.end());
    mlp_tbl.insert(mlp_tbl.end(), val_w.begin(), val_w.end());
    mlp_tbl.push_back(val_b);
    mlp_tbl.insert(mlp_tbl.end(), short_pen.begin(), short_pen.end());

    ocast::RouteTelemetryShared tshm{};
    ocast::reset_route_telemetry(&tshm);
    ocast::RouteTelemetryShared* prev_telem = ocast::active_route_telemetry();
    ocast::set_active_route_telemetry(&tshm);
    std::vector<int32_t> slot_rt(OPENCAST_MAX_PLUGIN_SLOTS, -1);
    std::vector<int32_t> slot_br2(OPENCAST_MAX_PLUGIN_SLOTS, -1);
    std::vector<float>   slot_bw2(OPENCAST_MAX_PLUGIN_SLOTS, 0.0f);
    std::vector<float>   slot_diff(OPENCAST_MAX_PLUGIN_SLOTS, 0.0f);
    std::vector<float>   slot_true_pid((size_t)OPENCAST_MAX_PLUGIN_SLOTS * OPENCAST_PID_HIST_CAP * 2u, 0.0f);
    std::vector<float>   route_te_cfg(OPENCAST_MAX_ROUTES * 4, 0.0f);
    /* Route 0 has max_think = 10 tokens! */
    route_te_cfg[0 * 4 + 0] = 2.0f;
    route_te_cfg[0 * 4 + 1] = 10.0f;
    route_te_cfg[0 * 4 + 2] = 0.40f;
    route_te_cfg[0 * 4 + 3] = 0.90f;

    ocast::BoundOpInstance bi{};
    bi.d_rtbl               = rtbl.data();
    bi.min_margin           = 0.30f; /* Huge min_margin that WOULD force -1 abstention without v6.5! */
    bi.has_ml_router        = 1;
    bi.mlp_d_proj           = dp;
    bi.mlp_d_hid            = dh;
    bi.mlp_ctx_samples      = 16;
    bi.mlp_has_val_head     = 1;
    bi.mlp_soft_topk        = 2;
    bi.mlp_has_min_active   = 1;
    bi.mlp_scale            = 1.0f;
    bi.mlp_soft_temp        = 0.5f;
    bi.mlp_soft_min_prob    = 0.20f;
    bi.mlp_min_active_score = 0.15f;
    bi.mlp_unstarve_thresh  = 0.60f;
    bi.d_mlp_tbl            = mlp_tbl.data();
    bi.d_slot_route         = slot_rt.data();
    bi.d_slot_blend_route2  = slot_br2.data();
    bi.d_slot_blend_w2      = slot_bw2.data();
    bi.d_slot_difficulty    = slot_diff.data();
    bi.d_telem              = &tshm;
    bi.has_route_te         = 1;
    bi.d_route_te_cfg       = route_te_cfg.data();
    bi.d_slot_true_pid      = slot_true_pid.data();
    bi.base_te_min          = 2;
    bi.base_te_max          = 0;
    bi.base_te_ramp         = 4;
    bi.base_te_thresh       = 1.35f;
    bi.base_te_full         = 1.40f;

    /* 4-token prefill for slot 0:
     * Tokens 0, 1, 2 carry hybrid Python (dim 1) + Math (dim 2) problem statement!
     * Final Token 3 ("Please proceed.") only has dim 0 = 1.0 (which linear router alone routes to Route 0!). */
    std::vector<float> h_pf = {
        0.0f, 1.0f, 0.9f, 0.0f,
        0.0f, 1.0f, 0.95f, 0.0f,
        0.0f, 1.0f, 0.92f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
    };
    std::vector<int32_t> on_pf(4, (0 << 8) | 1);
    std::vector<int32_t> sr(ms, -2);
    RadParam rp[] = {
        pi("M", 4), pi("n", n), pi("hc", hc), pi("n_routes", n_routes),
        pi("max_slots", ms), pf("min_margin", 0.30), ps("dtype", "f32"),
    };
    {
        RadTensor ts[] = {
            make_t(h_pf.data(), RAD_F32, 4, n),
            make_t(rtbl.data(), RAD_F32, (int64_t)rtbl.size()),
            make_t(on_pf.data(), RAD_I32, 4),
            make_t(sr.data(), RAD_I32, ms),
        };
        RadArgs a{}; a.t = ts; a.n_t = 4; a.p = rp; a.n_p = 7; a.instance = &bi;
        CHECK(ocast_hc_cast_route_host(&a, nullptr) == RAD_OK);
    }
    /* Multi-View MLP + Value-Head penalty overturned deceptive final token (Route 0), picked Route 1
     * (`python_backend`), AND latched Route 2 (`math_formal`) as Top-2 soft-blend with high difficulty! */
    CHECK(sr[0] == 1);
    CHECK(slot_br2[0] == 2);
    CHECK(slot_bw2[0] > 0.25f && slot_bw2[0] <= 0.50f);
    CHECK(slot_diff[0] > 0.85f);

    ocast::RouteTelemetryEvent tev{};
    CHECK(ocast::telemetry_read_after(0u, &tev));
    CHECK(tev.route == 1 && tev.blend_route2 == 2 && tev.blend_w2_q > 250 && tev.difficulty_q > 850);
    ocast::set_active_route_telemetry(prev_telem);

    /* Verify Top-2 Soft-Blending in Phase 4 `hc_cast_add`: both Expert 1 (dim 1) and Expert 2 (dim 2)
     * contribute proportionally (`1 - w2` and `w2`)! */
    std::vector<float> v_exp = {
        1, 0, 0, 0,  /* expert 0: anti_overthink */
        0, 2, 0, 0,  /* expert 1: python_backend */
        0, 0, 2, 0,  /* expert 2: math_formal */
    };
    std::vector<int32_t> rmap = {
        -1,  0, -1,
        -1, -1,  1,
        -1, -1,  2,
    };
    bi.d_v = v_exp.data();
    std::vector<float> h_ans = { 0, 0, 0, 1 };
    int32_t on_ans = (0 << 8) | 4;
    RadParam cp[] = {
        pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", n_routes),
        pi("n_experts", n_experts), pi("max_slots", ms), pf("scale", 1.0), ps("dtype", "f32"),
    };
    {
        RadTensor ts[] = {
            make_t(h_ans.data(), RAD_F32, 1, n),
            make_t(v_exp.data(), RAD_F32, n_experts * hc, n),
            make_t(&on_ans, RAD_I32, 1),
            make_t(sr.data(), RAD_I32, ms),
            make_t(rmap.data(), RAD_I32, n_routes * 3),
        };
        RadArgs a{}; a.t = ts; a.n_t = 5; a.p = cp; a.n_p = 8; a.instance = &bi;
        CHECK(ocast_hc_cast_add_host(&a, nullptr) == RAD_OK);
    }
    const float exp_w2 = slot_bw2[0];
    const float exp_w1 = 1.0f - exp_w2;
    CHECK_NEAR(h_ans[1], 2.0f * exp_w1, 1e-5);
    CHECK_NEAR(h_ans[2], 2.0f * exp_w2, 1e-5);

    /* Verify Difficulty Value-Head unstarvation: even if slot 0 is placed on short-budget Route 0
     * (`max_think = 10` tokens, `think expert = 0`), high `slot_diff[0] > 0.60` suppresses `<think>`
     * `anti_overthink` AND prevents the 10-token PID cutoff at step 15! */
    sr[0]      = 0;
    slot_rt[0] = 0;
    std::vector<float> h_th = { 0, 0, 0, 1 };
    int32_t on_th = (0 << 8) | 3;
    {
        RadTensor ts[] = {
            make_t(h_th.data(), RAD_F32, 1, n),
            make_t(v_exp.data(), RAD_F32, n_experts * hc, n),
            make_t(&on_th, RAD_I32, 1),
            make_t(sr.data(), RAD_I32, ms),
            make_t(rmap.data(), RAD_I32, n_routes * 3),
        };
        RadArgs a{}; a.t = ts; a.n_t = 5; a.p = cp; a.n_p = 8; a.instance = &bi;
        CHECK(ocast_hc_cast_add_host(&a, nullptr) == RAD_OK);
    }
    CHECK_NEAR(h_th[0], 0.0f, 1e-6); /* `<think>` anti_overthink suppressed by high difficulty! */

    std::vector<float> pid_cfg = { 0.0f, 1.0f, 0.0f, 0.90f, 2.0f };
    std::vector<float> gcfg    = { 0.3f, 0.6f, 1.0f, 1.0f, 7.0f };
    std::vector<float> pid_st((size_t)ms * 1 * 65 * 2, 0.0f);
    std::vector<int32_t> slot_pos(OPENCAST_MAX_PLUGIN_SLOTS, 25); /* 25 tokens > Route 0's 10-tok cap! */
    std::vector<int32_t> slot_prop(OPENCAST_MAX_PLUGIN_SLOTS, 1);
    bi.d_gcfg          = gcfg.data();
    bi.d_slot_pos      = slot_pos.data();
    bi.d_slot_proposed = slot_prop.data();
    float rg_val = 0.0f;
    int32_t cu[2] = { 0, 1 };
    int32_t nacc = 1;
    RadParam pp[] = { pi("M", 1), pi("n_gates", 1), pi("max_slots", ms), pi("pid_hist", 65) };
    {
        RadTensor ts[] = {
            make_t(&rg_val, RAD_F32, 1, 1), make_t(pid_cfg.data(), RAD_F32, 1, 5),
            make_t(gcfg.data(), RAD_F32, 1, 5), make_t(&on_th, RAD_I32, 1),
            make_t(cu, RAD_I32, 2), make_t(&nacc, RAD_I32, 1),
            make_t(pid_st.data(), RAD_F32, (int64_t)pid_st.size()),
        };
        RadArgs a{}; a.t = ts; a.n_t = 7; a.p = pp; a.n_p = 4; a.instance = &bi;
        CHECK(ocast_hc_token_gate_pid_host(&a, nullptr) == RAD_OK);
    }
    /* Because `slot_diff[0] = 0.9+ >= 0.60`, `pid_st[0]` was NOT spiked past `base_te_thresh (1.35)`! */
    CHECK(pid_st[0] < 0.80f);
}

void test_v651_dual_depth_early_layer_router_probe() {
    /* Verify v6.5.1 Dual-Depth `[L_early -> L_late]` prefill router probe:
     *  1. Policy JSON auto-resolves `ml_router.early_layer = 14` -> `early_probe_gate = 1` (gate at L14).
     *  2. `ocast_hc_token_gate_eval_host` at L14 (`phase == 1`) projects the last non-superseded
     *     prefill row of slot 0 into `slot_early_proj[0, 0..dp-1]` and sets `slot_has_early[0] = 1`.
     *  3. `ocast_hc_cast_route_host` at L18 (`phase == 1`) consumes `p_ctx = slot_early_proj[0]`
     *     alongside `p_last` from L18, rescuing a constrained essay into `structured_format` (Route 1)
     *     instead of abstaining (`< 0.0`), and resets `slot_has_early[0] = 0` after consumption!
     */
    const std::string pjson = R"({
      "mode": "cast",
      "hc": 1,
      "layer_range": [23, 28],
      "cast": {
        "router_layer": 18,
        "n_routes": 2,
        "n_experts": 2,
        "route_names": ["anti_overthink", "structured_format"],
        "route_map": [[-1, 0, -1], [-1, 0, 1]],
        "router_bias": [-2.0, -0.20],
        "ml_router": {
          "enabled": true,
          "d_proj": 2,
          "d_hid": 2,
          "ctx_samples": 1,
          "mlp_scale": 1.0,
          "soft_topk": 1,
          "min_active_score": 0.0,
          "early_layer": 14
        }
      },
      "token_gates": {
        "gate_layer": 23,
        "k_protos": 1,
        "gates": [
          {"name": "loop_brake", "gate_layer": 23, "layer_range": [23, 28], "tau_lo": 0.5, "tau_hi": 0.8, "phase_mask": 3},
          {"name": "tool_irrelevance_abstain", "gate_layer": 14, "layer_range": [14, 19], "tau_lo": 0.8, "tau_hi": 0.9, "phase_mask": 4}
        ]
      }
    })";
    ocast::BundleFile bf_dual{};
    std::string err;
    std::vector<uint8_t> raw_dual = build_ocast(
        pjson,
        {
            { "router.mu",       { { 4 },    { 0, 0, 0, 0 } } },
            { "router.w",        { { 2, 4 }, { 0, 0, 0, 0,  0, 0, 0, 0 } } },
            { "router.early_mu", { { 4 },    { 0, 0, 0, 0 } } },
            { "router.early_p",  { { 2, 4 }, { 0, 0, 1, 0,  0, 0, 0, 1 } } },
        },
        2u,
        0x27u);
    CHECK(ocast::parse_bytes(std::move(raw_dual), "dual_depth_test", &bf_dual, &err) == 0);
    CHECK(bf_dual.policy.ml_router.early_layer == 14);
    CHECK(bf_dual.policy.ml_router.early_probe_gate == 1);

    const int64_t n = 4, hc = 1, n_routes = 2, n_gates = 2, ms = 4;
    const int32_t dp = 2, dh = 2;

    std::vector<float> early_t;
    CHECK(ocast::pack_early_router_table(bf_dual, n * hc, dp, &early_t));
    CHECK(early_t.size() == (size_t)((1 + dp) * n));

    std::vector<float> rtbl((size_t)((1 + n_routes) * n + n_routes), 0.0f);
    /* Linear bias at L18 starts slightly negative (-0.20 < 0.0 -> would ABSTAIN without L14 probe!). */
    rtbl[(1 + n_routes) * n + 0] = -2.0f;
    rtbl[(1 + n_routes) * n + 1] = -0.20f;

    /* Late P_L18 [2, 4] reads dims (0, 1); Early P_L14 [2, 4] reads dims (2, 3)! */
    std::vector<float> P_late  = { 1, 0, 0, 0,   0, 1, 0, 0 };
    /* W1 [2, 4] over [p_last(0..1), p_early(0..1)]: u0 = SiLU(4 * p_early[0])! */
    std::vector<float> W1 = {
        0, 0,   4.0f, 0,
        0, 0,   0,    0,
    };
    std::vector<float> b1 = { 0.0f, 0.0f };
    std::vector<float> W2 = {
        0.0f, 0.0f,
        0.5f, 0.0f,              /* +0.5 * u0 lifts Route 1 well above 0.0! */
    };
    std::vector<float> b2 = { 0.0f, 0.0f };
    std::vector<float> val_w = { 0.0f, 0.0f };
    float val_b = 0.0f;
    std::vector<float> short_pen = { 0.0f, 0.0f };

    std::vector<float> mlp_tbl;
    mlp_tbl.insert(mlp_tbl.end(), P_late.begin(), P_late.end());
    mlp_tbl.insert(mlp_tbl.end(), W1.begin(), W1.end());
    mlp_tbl.insert(mlp_tbl.end(), b1.begin(), b1.end());
    mlp_tbl.insert(mlp_tbl.end(), W2.begin(), W2.end());
    mlp_tbl.insert(mlp_tbl.end(), b2.begin(), b2.end());
    mlp_tbl.insert(mlp_tbl.end(), val_w.begin(), val_w.end());
    mlp_tbl.push_back(val_b);
    mlp_tbl.insert(mlp_tbl.end(), short_pen.begin(), short_pen.end());

    std::vector<float>   gtbl((size_t)(2 * n_gates * n), 0.0f);
    std::vector<float>   gcfg = { 0.5f, 0.8f, 1.0f, 1.0f, 3.0f,  0.8f, 0.9f, 1.0f, 1.0f, 4.0f };
    std::vector<float>   slot_eproj((size_t)OPENCAST_MAX_PLUGIN_SLOTS * OPENCAST_MLP_MAX_PROJ, 0.0f);
    std::vector<int32_t> slot_hearly(OPENCAST_MAX_PLUGIN_SLOTS, 0);
    std::vector<int32_t> slot_rt(OPENCAST_MAX_PLUGIN_SLOTS, -1);

    ocast::BoundOpInstance bi{};
    bi.d_rtbl               = rtbl.data();
    bi.d_gtbl               = gtbl.data();
    bi.d_gcfg               = gcfg.data();
    bi.has_ml_router        = 1;
    bi.mlp_d_proj           = dp;
    bi.mlp_d_hid            = dh;
    bi.mlp_ctx_samples      = 1;
    bi.mlp_soft_topk        = 1;
    bi.mlp_has_min_active   = 1;
    bi.mlp_min_active_score = 0.0f;
    bi.mlp_scale            = 1.0f;
    bi.d_mlp_tbl            = mlp_tbl.data();
    bi.d_slot_route         = slot_rt.data();
    bi.has_early_router     = 1;
    bi.early_probe_gate     = 1;
    bi.d_early_rtbl         = early_t.data();
    bi.d_slot_early_proj    = slot_eproj.data();
    bi.d_slot_has_early     = slot_hearly.data();

    /* Step 1: L14 `hc_token_gate_eval` on 2-row prefill for slot 0 (row 0 superseded, row 1 has dim 2 = 1.0!). */
    std::vector<float> h_l14 = {
        0.0f, 0.0f, -1.0f, 0.0f,  /* superseded earlier token */
        0.0f, 0.0f,  1.0f, 0.0f,  /* final prefill token at L14 carrying constraint signal! */
    };
    std::vector<int32_t> on_pf(2, (0 << 8) | 1);
    std::vector<float> rg_out(2 * n_gates, -9.0f);
    RadParam ep[] = {
        pi("M", 2), pi("n", n), pi("hc", hc), pi("n_gates", n_gates),
        pi("eval_mask", (1 << 1)), pi("raw_mode", 1), ps("dtype", "f32"),
    };
    {
        RadTensor ts[] = {
            make_t(h_l14.data(), RAD_F32, 2, n),
            make_t(gtbl.data(), RAD_F32, (int64_t)gtbl.size()),
            make_t(gcfg.data(), RAD_F32, n_gates, 5),
            make_t(on_pf.data(), RAD_I32, 2),
            make_t(rg_out.data(), RAD_F32, 2, n_gates),
        };
        RadArgs a{}; a.t = ts; a.n_t = 5; a.p = ep; a.n_p = 7; a.instance = &bi;
        CHECK(ocast_hc_token_gate_eval_host(&a, nullptr) == RAD_OK);
    }
    CHECK(slot_hearly[0] == 1);
    CHECK_NEAR(slot_eproj[0], 1.0f, 1e-5);
    CHECK_NEAR(rg_out[1 * n_gates + 1], 0.0f, 1e-6);

    /* Step 2: L18 `hc_cast_route` where L18 hidden state ONLY has dim 0 = 1.0 (zero dim 2!).
     * Dual-depth L14 projection lifts Route 1 (`structured_format`) from -0.20 to +1.76 > 0.0! */
    std::vector<float> h_l18 = {
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
    };
    std::vector<int32_t> sr(ms, -2);
    RadParam rp[] = {
        pi("M", 2), pi("n", n), pi("hc", hc), pi("n_routes", n_routes),
        pi("max_slots", ms), pf("min_margin", 0.0), ps("dtype", "f32"),
    };
    {
        RadTensor ts[] = {
            make_t(h_l18.data(), RAD_F32, 2, n),
            make_t(rtbl.data(), RAD_F32, (int64_t)rtbl.size()),
            make_t(on_pf.data(), RAD_I32, 2),
            make_t(sr.data(), RAD_I32, ms),
        };
        RadArgs a{}; a.t = ts; a.n_t = 4; a.p = rp; a.n_p = 7; a.instance = &bi;
        CHECK(ocast_hc_cast_route_host(&a, nullptr) == RAD_OK);
    }
    CHECK(sr[0] == 1);
    CHECK(slot_hearly[0] == 0); /* Consumed & cleared! */

    /* Step 3: Calling L18 `hc_cast_route` AGAIN without a preceding L14 probe falls back to L18-only
     * (`p_ctx = p_last`), yielding score -0.20 < 0.0 -> ABSTAIN (`-1`), proving zero stale state leak! */
    {
        RadTensor ts[] = {
            make_t(h_l18.data(), RAD_F32, 2, n),
            make_t(rtbl.data(), RAD_F32, (int64_t)rtbl.size()),
            make_t(on_pf.data(), RAD_I32, 2),
            make_t(sr.data(), RAD_I32, ms),
        };
        RadArgs a{}; a.t = ts; a.n_t = 4; a.p = rp; a.n_p = 7; a.instance = &bi;
        CHECK(ocast_hc_cast_route_host(&a, nullptr) == RAD_OK);
    }
    CHECK(sr[0] == -1);
}

void test_v70_ocrv_protocol_and_live_gateway_e2e() {
    using namespace ocast::v4;
    using namespace ocast::v7;

    /* 1. Protocol v4 POD struct size invariants + synthetic OCRV header inspection */
    CHECK(sizeof(OcrvHeader) == 60);
    CHECK(sizeof(RoutePolicy) == 176);
    CHECK(sizeof(RequestPolicySlot) == 192);
    CHECK(sizeof(PromptLogEntry) == 448);
    CHECK(sizeof(LiveCtrlBlock) == 32768);
    CHECK(sizeof(LiveTelemBlock) == 32768);

    const std::string pid_tag = std::to_string(static_cast<long>(::getpid()));
    const std::string tmp_ocrv = "/tmp/ocast_v7_test_" + pid_tag + ".ocrv";
    {
        /* Match real NemoChonk-Nano-95B 18-bank OCRV geometry (dp=36, dh=72, ood_rank=16 -> 50,456,364 B) */
        OcrvHeader h{};
        std::memcpy(h.magic, "OCRV", 4);
        h.R = 18; h.L = 72; h.D = 9216; h.router_layer = 22; h.d_proj = 36; h.d_hid = 72; h.ood_rank = 16;
        FILE* f = std::fopen(tmp_ocrv.c_str(), "wb");
        CHECK(f != nullptr);
        CHECK(std::fwrite(&h, 1, sizeof(h), f) == sizeof(h));
        std::fclose(f);
        OcrvHeader got{};
        std::string err;
        CHECK(inspect_ocrv_header(tmp_ocrv, &got, &err));
        CHECK(got.R == 18 && got.L == 72 && got.D == 9216 && got.router_layer == 22 &&
              got.d_proj == 36 && got.d_hid == 72 && got.ood_rank == 16);
        CHECK(calc_ocrv_file_bytes(got) == 50456364ULL);
        /* Full size check must reject header-only truncated file */
        CHECK(!inspect_ocrv_header(tmp_ocrv, &got, &err, true));
        std::remove(tmp_ocrv.c_str());

        /* Full payload verification on a tiny valid OCRV file */
        OcrvHeader small{};
        std::memcpy(small.magic, "OCRV", 4);
        small.R = 2; small.L = 4; small.D = 8; small.router_layer = 1;
        small.d_proj = 4; small.d_hid = 6; small.ood_rank = 2;
        const std::vector<float> payload(static_cast<size_t>(calc_ocrv_payload_floats(small)), 0.0f);
        FILE* fs = std::fopen(tmp_ocrv.c_str(), "wb");
        CHECK(fs != nullptr);
        CHECK(std::fwrite(&small, 1, sizeof(small), fs) == sizeof(small));
        CHECK(std::fwrite(payload.data(), sizeof(float), payload.size(), fs) == payload.size());
        std::fclose(fs);
        CHECK(inspect_ocrv_header(tmp_ocrv, &got, &err, true));
        std::remove(tmp_ocrv.c_str());
    }

    /* 2. Atomic LiveCtrlBlock save/load + monotonic >16 RequestPolicyQueue[16] wrap test */
    const std::string tmp_ctrl = "/tmp/ocast_v7_test_live_ctrl_" + pid_tag + ".bin";
    {
        LiveCtrlBlock blk{};
        blk.magic       = kCtrlMagic;
        blk.version     = kProtoVer;
        blk.ctrl_seq    = 7;
        blk.router_mode = kRouterContinuous;
        blk.flags       = kFlagMasterEnable | kFlagDynamicDecode | kFlagHydraMudecOod;
        blk.policies[0].bank_alpha[4] = 0.025f;
        blk.policies[0].bank_alpha[5] = 0.105f;
        blk.policies[0].gen_start     = 8200;
        blk.policies[0].gen_full      = 13200;
        blk.policies[0].rep_cos_thr   = 0.94f;
        blk.policies[0].rep_streak_thr = 56;
        std::string err;
        CHECK(save_live_ctrl_atomic(tmp_ctrl, blk, &err));
        LiveCtrlBlock loaded{};
        CHECK(load_live_ctrl_file(tmp_ctrl, &loaded, &err));
        CHECK(loaded.ctrl_seq == 7);
        CHECK(std::fabs(loaded.policies[0].bank_alpha[5] - 0.105f) < 1e-6f);

        /* Verify req_queue_head increments monotonically past kReqQueueCap (16) without wrapping to 0 */
        LiveCtrlBlock wrap_blk = blk;
        for (uint32_t i = 1; i <= 25; ++i) {
            uint64_t seq = enqueue_live_ctrl_request(&wrap_blk, blk.policies[0], true, true, true, 1);
            CHECK(seq == i);
            CHECK(wrap_blk.req_queue_head == i);
        }
        CHECK(wrap_blk.req_queue_head == 25u);
        CHECK(wrap_blk.req_queue[24 % kReqQueueCap].req_seq == 25u);
    }

    /* 3. Pure v7 helpers: split_think_close, snap_to_line_boundary, DEER+EAT entropy, classifier */
    {
        auto sp = split_think_close("wrap-up reasoning [/THINK]  FINAL_ANSWER");
        CHECK(sp.first == "wrap-up reasoning");
        CHECK(sp.second == "FINAL_ANSWER");
        CHECK(snap_to_line_boundary("line one\nline two\npartial") == "line one\nline two");

        /* High-confidence low-entropy -> passes EAT; high-entropy -> fails EAT */
        std::vector<TokenLogprobInfo> good_lps = {
            {-0.01, {-0.01, -5.0, -6.0}},
            {-0.02, {-0.02, -4.5, -5.5}},
        };
        auto [c_good, h_good] = compute_conf_and_eat_entropy(good_lps);
        CHECK(c_good > -0.18 && h_good < 0.12);

        std::vector<TokenLogprobInfo> noisy_lps = {
            {-0.69, {-0.69, -0.70, -1.50}},
            {-0.80, {-0.80, -0.85, -1.20}},
        };
        auto [c_bad, h_bad] = compute_conf_and_eat_entropy(noisy_lps);
        CHECK(c_bad < -0.18 && h_bad > 0.12);

        V7GatewayConfig cfg{};
        RoutePolicy base{};
        base.gen_start = 8200; base.gen_full = 13200;
        base.cap_decay_start = 45000; base.cap_decay_end = 55000;
        auto d_cre = classify_and_build_policy("Write an acrostic poem without using the letter e.", 50, base, -1, cfg);
        CHECK(!d_cre.master_enable && d_cre.hint_route == kRouteBypass);

        /* Word-boundary check: "trust" must NOT match "rust", "search" must NOT match "arc"! */
        auto d_cre_wb = classify_and_build_policy("Write a poem about trust and search in winter.", 46, base, -1, cfg);
        CHECK(!d_cre_wb.master_enable && d_cre_wb.hint_route == kRouteBypass);

        auto d_unlim = classify_and_build_policy("Implement a Rust compiler pass.", 32, base, -1, cfg);
        CHECK(d_unlim.master_enable && d_unlim.hint_route == 1);
        CHECK(d_unlim.policy.gen_start >= 40000 && d_unlim.policy.cap_decay_start >= 120000);
    }

    /* 4. Live loopback HTTP/SSE E2E test: mock upstream verifying --no-cap, Creative Stock-Bypass
     * atomic live_ctrl.bin enqueue, AND Cost-Aware DEER+EAT early exit! */
    int mock_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    CHECK(mock_fd >= 0);
    int one = 1;
    ::setsockopt(mock_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in maddr{};
    maddr.sin_family      = AF_INET;
    maddr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    maddr.sin_port        = 0;
    CHECK(::bind(mock_fd, reinterpret_cast<struct sockaddr*>(&maddr), sizeof(maddr)) == 0);
    CHECK(::listen(mock_fd, 8) == 0);
    socklen_t mlen = sizeof(maddr);
    ::getsockname(mock_fd, reinterpret_cast<struct sockaddr*>(&maddr), &mlen);
    const int mock_port = static_cast<int>(ntohs(maddr.sin_port));

    std::atomic<bool> mock_stop{ false };
    std::atomic<bool> saw_no_max_tokens{ false };
    std::atomic<bool> saw_deer_probe_prefill{ false };
    std::thread mock_thr([&]() {
        while (!mock_stop.load(std::memory_order_acquire)) {
            struct pollfd pfd{};
            pfd.fd = mock_fd; pfd.events = POLLIN;
            if (::poll(&pfd, 1, 50) <= 0) continue;
            int cfd = ::accept(mock_fd, nullptr, nullptr);
            if (cfd < 0) continue;
            std::string req;
            char buf[4096];
            size_t hend = std::string::npos, clen = 0;
            while (true) {
                ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
                if (n <= 0) break;
                req.append(buf, static_cast<size_t>(n));
                if (hend == std::string::npos) {
                    hend = req.find("\r\n\r\n");
                    if (hend != std::string::npos) {
                        size_t p = req.find("Content-Length:");
                        if (p == std::string::npos) p = req.find("content-length:");
                        if (p != std::string::npos) clen = static_cast<size_t>(std::strtoull(req.c_str() + p + 15, nullptr, 10));
                    }
                }
                if (hend != std::string::npos && req.size() >= hend + 4 + clen) break;
            }
            std::string body = (hend != std::string::npos) ? req.substr(hend + 4, clen) : "";
            if (body.find("\"max_tokens\"") == std::string::npos) {
                saw_no_max_tokens.store(true, std::memory_order_release);
            }
            std::string sse;
            if (body.find("I have enough to give the final answer now.") != std::string::npos) {
                saw_deer_probe_prefill.store(true, std::memory_order_release);
                sse = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"[/THINK] FINAL_DEER_42\"},"
                      "\"logprobs\":{\"content\":[{\"logprob\":-0.01,\"top_logprobs\":[{\"logprob\":-0.01},{\"logprob\":-6.0}]}]},"
                      "\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":6}}\n\n"
                      "data: [DONE]\n\n";
            } else if (body.find("I have reached my thinking budget") != std::string::npos) {
                sse = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"[/THINK] S1_FORCED_OK\"},\"finish_reason\":\"stop\"}],"
                      "\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":8}}\n\n"
                      "data: [DONE]\n\n";
            } else if (body.find("TRIGGER_S1") != std::string::npos) {
                /* Emit >3000 thinking tokens (estimated by len/4) so s1_think_cap triggers */
                std::string big(10000, 't');
                sse = "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"" + big + "\"},\"finish_reason\":null}]}\n\n"
                      "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"NEVER\"},\"finish_reason\":\"stop\"}]}\n\n"
                      "data: [DONE]\n\n";
            } else if (body.find("TRIGGER_UTF8") != std::string::npos) {
                /* Repeat 2-byte German umlauts (>1500 bytes) to verify UTF-8 safe 1024-byte SSE chunking */
                std::string u;
                for (int k = 0; k < 250; ++k) u += "\xC3\xA4\xC3\xB6\xC3\xBC\xC3\x9F";
                sse = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + u + "\"},\"finish_reason\":\"loop_guard\"}],"
                      "\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":20}}\n\n"
                      "data: [DONE]\n\n";
            } else if (body.find("TRIGGER_DEER") != std::string::npos) {
                std::string pad(200, 'x');
                sse = "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"" + pad + "\\nWait let me check\"},\"finish_reason\":null}]}\n\n"
                      "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"LATE_ANS\"},\"finish_reason\":\"stop\"}]}\n\n"
                      "data: [DONE]\n\n";
            } else {
                sse = "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"short thought\"},\"finish_reason\":null}]}\n\n"
                      "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"POEM_OK\"},\"finish_reason\":\"stop\"}],"
                      "\"usage\":{\"prompt_tokens\":8,\"completion_tokens\":4}}\n\n"
                      "data: [DONE]\n\n";
            }
            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\nContent-Length: "
                               + std::to_string(sse.size()) + "\r\n\r\n" + sse;
            (void)::send(cfd, resp.data(), resp.size(), 0);
            ::close(cfd);
        }
    });

    V7GatewayConfig gw_cfg{};
    gw_cfg.listen_host        = "127.0.0.1";
    gw_cfg.listen_port        = 0;
    gw_cfg.backend_host       = "127.0.0.1";
    gw_cfg.backend_port       = mock_port;
    gw_cfg.live_ctrl_path     = tmp_ctrl;
    gw_cfg.deer_min_think_tok = 10; /* low threshold for fast unit test */

    V7LiveGateway gw;
    std::string gw_err;
    CHECK(gw.start(gw_cfg, &gw_err));
    const int gw_port = gw.bound_port();
    CHECK(gw_port > 0);

    auto http_raw = [&](const std::string& raw_req) -> std::string {
        int s = ::socket(AF_INET, SOCK_STREAM, 0);
        struct sockaddr_in a{};
        a.sin_family = AF_INET; a.sin_addr.s_addr = htonl(INADDR_LOOPBACK); a.sin_port = htons(static_cast<uint16_t>(gw_port));
        if (::connect(s, reinterpret_cast<struct sockaddr*>(&a), sizeof(a)) != 0) { ::close(s); return ""; }
        (void)::send(s, raw_req.data(), raw_req.size(), 0);
        std::string out;
        char b[4096];
        for (;;) {
            ssize_t n = ::recv(s, b, sizeof(b), 0);
            if (n <= 0) break;
            out.append(b, static_cast<size_t>(n));
        }
        ::close(s);
        return out;
    };

    auto http_post = [&](const std::string& json_req) -> std::string {
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                          "Connection: close\r\nContent-Length: " + std::to_string(json_req.size()) + "\r\n\r\n" + json_req;
        return http_raw(req);
    };

    /* Test A: Creative Stock-Bypass + --no-cap + SSE streaming */
    std::string r_cre = http_post("{\"model\":\"nemochonk-nano-95b-v1-next\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a haiku poem\"}],\"stream\":true}");
    CHECK(r_cre.find("POEM_OK") != std::string::npos);
    CHECK(r_cre.find("\"role\":\"assistant\"") != std::string::npos);
    CHECK(r_cre.find("[DONE]") != std::string::npos);
    CHECK(saw_no_max_tokens.load(std::memory_order_acquire));
    {
        LiveCtrlBlock after_cre{};
        CHECK(load_live_ctrl_file(tmp_ctrl, &after_cre));
        CHECK(after_cre.req_queue_mode == 1u);
        CHECK((after_cre.req_queue[0].flags_override & kReqFlagMaster) == 0u);
        CHECK(after_cre.req_queue[0].hint_route == kRouteBypass);
    }

    /* Test B: Live Cost-Aware DEER+EAT early exit (probe re-enqueues GPU policy & returns FINAL_DEER_42!) */
    std::string r_deer = http_post("{\"model\":\"nemochonk-nano-95b-v1-next\",\"messages\":[{\"role\":\"user\",\"content\":\"Solve integral TRIGGER_DEER\"}],\"stream\":false}");
    CHECK(saw_deer_probe_prefill.load(std::memory_order_acquire));
    CHECK(r_deer.find("FINAL_DEER_42") != std::string::npos);

    /* Test C: s1 Budget Forcing E2E (capped 4096 -> forced continuation -> S1_FORCED_OK) */
    std::string r_s1 = http_post("{\"model\":\"nemochonk-nano-95b-v1-next\",\"messages\":[{\"role\":\"user\",\"content\":\"Solve TRIGGER_S1\"}],\"max_tokens\":4096,\"stream\":false}");
    CHECK(r_s1.find("S1_FORCED_OK") != std::string::npos);

    /* Test D: UTF-8 multi-byte SSE slicing + loop_guard -> length finish_reason + inbound chunked request */
    std::string utf8_body = "{\"model\":\"nemochonk-nano-95b-v1-next\",\"messages\":[{\"role\":\"user\",\"content\":\"TRIGGER_UTF8\"}],\"stream\":true}";
    std::ostringstream ch_req;
    ch_req << "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
           << "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
           << std::hex << utf8_body.size() << "\r\n" << utf8_body << "\r\n0\r\n\r\n";
    std::string r_utf8 = http_raw(ch_req.str());
    CHECK(r_utf8.find("\"finish_reason\":\"length\"") != std::string::npos);
    /* Verify no SSE delta ends on a lone UTF-8 lead byte (0xC3 without trailing byte) */
    CHECK(r_utf8.find("\xC3\"") == std::string::npos);

    /* Test E: GET /health, GET /v1/models, and negative max_tokens rejection (400) */
    std::string r_health = http_raw("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    CHECK(r_health.find("200 OK") != std::string::npos && r_health.find("\"s1_forced_total\":1") != std::string::npos);
    std::string r_models = http_raw("GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    CHECK(r_models.find("nemochonk-nano-95b-v1-next") != std::string::npos);
    std::string r_bad_mt = http_post("{\"model\":\"nemochonk-nano-95b-v1-next\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":-5}");
    CHECK(r_bad_mt.find("400 Bad Request") != std::string::npos);

    auto st = gw.stats();
    CHECK(st.requests_total == 4);
    CHECK(st.creative_bypass_total == 1);
    CHECK(st.deer_probes_total == 1);
    CHECK(st.deer_accepted_total == 1);
    CHECK(st.s1_forced_total == 1);
    /* 1 (creative) + 2 (deer init+probe) + 2 (s1 init+cont) + 1 (utf8) = 6 GPU enqueues */
    CHECK(st.gpu_enqueues_total == 6);

    gw.stop();
    mock_stop.store(true, std::memory_order_release);
    ::shutdown(mock_fd, SHUT_RDWR);
    ::close(mock_fd);
    if (mock_thr.joinable()) mock_thr.join();
    std::remove(tmp_ctrl.c_str());
}

void test_v71_deepconf_and_struct_guard() {
    using namespace ocast::v4;
    using namespace ocast::v7;

    /* 1. Pure DeepConfTracker unit tests */
    {
        auto make_lps = [](int n, double lp) {
            return std::vector<TokenLogprobInfo>(static_cast<size_t>(n), TokenLogprobInfo{lp, {}});
        };
        DeepConfConfig cfg{};
        cfg.window        = 4;
        cfg.min_think_tok = 20;
        cfg.max_think_tok = 100;
        cfg.conf_thr      = -1.15;
        cfg.streak        = 3;

        DeepConfTracker tr(cfg);
        /* Good window before min_think_tok records safe_reasoning_len */
        CHECK(!tr.feed(make_lps(4, -0.2), 100, 10));
        CHECK(tr.has_safe() && tr.safe_reasoning_len() == 100 && tr.bad_streak() == 0);
        /* Bad windows outside [min, max] neither increment streak nor overwrite safe_len */
        CHECK(!tr.feed(make_lps(4, -2.0), 150, 14));
        CHECK(!tr.feed(make_lps(4, -2.0), 180, 18));
        CHECK(tr.bad_streak() == 0 && tr.safe_reasoning_len() == 100);
        /* Bad windows inside [min, max] increment streak; good window resets streak & advances safe_len */
        CHECK(!tr.feed(make_lps(4, -2.0), 220, 24));
        CHECK(tr.bad_streak() == 1 && tr.safe_reasoning_len() == 100);
        CHECK(!tr.feed(make_lps(4, -0.5), 260, 28));
        CHECK(tr.bad_streak() == 0 && tr.safe_reasoning_len() == 260);
        /* NaN/Inf logprobs ignored cleanly */
        std::vector<TokenLogprobInfo> nan_lps = {
            {std::numeric_limits<double>::quiet_NaN(), {}},
            {std::numeric_limits<double>::infinity(), {}},
            {-std::numeric_limits<double>::infinity(), {}}
        };
        CHECK(!tr.feed(nan_lps, 270, 30));
        CHECK(tr.pending_window_size() == 0);
        /* Bad windows after max_think_tok do NOT trigger */
        CHECK(!tr.feed(make_lps(12, -3.0), 300, 120));
        CHECK(!tr.triggered() && tr.bad_streak() == 0);
        /* max_abort_tok prevents trigger when budget is tight */
        CHECK(!tr.feed(make_lps(12, -2.0), 340, 50, 40));
        CHECK(!tr.triggered() && tr.bad_streak() == 3);
        /* New tracker: 3 consecutive bad windows inside [min, max] trigger & preserve pre-collapse safe_len */
        DeepConfTracker tr2(cfg);
        CHECK(!tr2.feed(make_lps(4, -0.1), 50, 12));
        CHECK(!tr2.feed(make_lps(4, -1.5), 90, 24));
        CHECK(!tr2.feed(make_lps(4, -1.5), 130, 28));
        CHECK(tr2.feed(make_lps(4, -1.5), 170, 32));
        CHECK(tr2.triggered());
        CHECK(tr2.has_safe() && tr2.safe_reasoning_len() == 50);
    }

    /* 2. Pure is_strict_json_requested unit tests */
    {
        CHECK(is_strict_json_requested("{\"model\":\"m\",\"response_format\":{\"type\":\"json_object\"},\"messages\":[]}"));
        CHECK(is_strict_json_requested("{\"model\":\"m\",\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"x\"}},\"messages\":[]}"));
        CHECK(!is_strict_json_requested("{\"model\":\"m\",\"response_format\":{\"type\":\"text\"},\"messages\":[]}"));
        CHECK(!is_strict_json_requested("{\"model\":\"m\",\"response_format\":null,\"messages\":[]}"));
        CHECK(!is_strict_json_requested("{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"\\\"response_format\\\":{\\\"type\\\":\\\"json_object\\\"}\"}]}"));
        CHECK(!is_strict_json_requested("not json at all"));
    }

    /* 3. Pure is_valid_json_document strict RFC 8259 unit tests */
    {
        std::string err;
        CHECK(is_valid_json_document("{\"a\":1,\"b\":[true,false,null,-0.5e+2,\"hi\\n\\\"\\\\/\\b\\f\\r\\t\\u0041\"]}", &err));
        CHECK(err.empty());
        CHECK(is_valid_json_document("[1, 2, 3]", &err));
        CHECK(is_valid_json_document("\"hello\"", &err));
        CHECK(is_valid_json_document("0", &err));
        CHECK(is_valid_json_document("-0", &err));
        CHECK(is_valid_json_document("```json\n{\"ok\":true}\n```", &err));
        CHECK(is_valid_json_document("```JSON\n[1,2]\n```", &err));
        CHECK(is_valid_json_document("```\n{\"x\":1}\n```", &err));
        CHECK(is_valid_json_document("```json\n{\"md\":\"```code```\"}\n```", &err));

        CHECK(!is_valid_json_document("", &err) && !err.empty());
        CHECK(!is_valid_json_document("   \n\t ", &err));
        CHECK(!is_valid_json_document("{\"a\":1} extra", &err));
        CHECK(!is_valid_json_document("```json\n{\"a\":1}\n``` trailing", &err));
        CHECK(!is_valid_json_document("```json\n{\"a\":1}", &err));
        CHECK(!is_valid_json_document("```python\nprint(1)\n```", &err));
        CHECK(!is_valid_json_document("{\"a\":1,}", &err));
        CHECK(!is_valid_json_document("[1,2,]", &err));
        CHECK(!is_valid_json_document("{a:1}", &err));
        CHECK(!is_valid_json_document("{'a':1}", &err));
        CHECK(!is_valid_json_document("01", &err));
        CHECK(!is_valid_json_document("-01", &err));
        CHECK(!is_valid_json_document("1.", &err));
        CHECK(!is_valid_json_document("1e", &err));
        CHECK(!is_valid_json_document("1e+", &err));
        CHECK(!is_valid_json_document("{\"s\":\"raw\nnewline\"}", &err));
        CHECK(!is_valid_json_document("\"\\x20\"", &err));
        CHECK(!is_valid_json_document("\"\\u123g\"", &err));
        CHECK(!is_valid_json_document("\"\\u12\"", &err));
        CHECK(!is_valid_json_document("NaN", &err));
        CHECK(!is_valid_json_document("Infinity", &err));
        CHECK(!is_valid_json_document("True", &err));
        CHECK(!is_valid_json_document("{\"a\":1", &err));
        CHECK(!is_valid_json_document("{\f\"a\":1}", &err));
        /* Nesting depth cap (>64 rejected) */
        std::string deep(80, '[');
        deep.append(80, ']');
        CHECK(!is_valid_json_document(deep, &err));
    }

    /* 4. Live mock-upstream E2E tests for DeepConf 1x Rewind & Structural Guard */
    const std::string pid_tag = std::to_string(static_cast<long>(::getpid()));
    const std::string tmp_ctrl = "/tmp/ocast_v71_test_live_ctrl_" + pid_tag + ".bin";
    {
        LiveCtrlBlock blk{};
        blk.magic       = kCtrlMagic;
        blk.version     = kProtoVer;
        blk.ctrl_seq    = 1;
        blk.router_mode = kRouterContinuous;
        blk.flags       = kFlagMasterEnable;
        std::string err;
        CHECK(save_live_ctrl_atomic(tmp_ctrl, blk, &err));
    }

    int mock_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    CHECK(mock_fd >= 0);
    int one = 1;
    ::setsockopt(mock_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in maddr{};
    maddr.sin_family      = AF_INET;
    maddr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    maddr.sin_port        = 0;
    CHECK(::bind(mock_fd, reinterpret_cast<struct sockaddr*>(&maddr), sizeof(maddr)) == 0);
    CHECK(::listen(mock_fd, 16) == 0);
    socklen_t mlen = sizeof(maddr);
    ::getsockname(mock_fd, reinterpret_cast<struct sockaddr*>(&maddr), &mlen);
    const int mock_port = static_cast<int>(ntohs(maddr.sin_port));

    auto make_lp_sse = [](const std::string& rtok, int n_lp, double lp) -> std::string {
        std::string arr = "[";
        for (int k = 0; k < n_lp; ++k) {
            if (k > 0) arr += ",";
            arr += "{\"logprob\":" + std::to_string(lp) + "}";
        }
        arr += "]";
        return "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"" + rtok +
               "\"},\"logprobs\":{\"content\":" + arr + "},\"finish_reason\":null}]}\n\n";
    };

    std::atomic<bool> mock_stop{ false };
    std::atomic<bool> dc_pass1_saw_lp{ false };
    std::atomic<bool> dc_pass2_saw_safe{ false };
    std::atomic<bool> dc_pass2_saw_bad{ false };
    std::atomic<bool> dc_pass2_saw_pivot{ false };
    std::atomic<bool> creative_saw_lp{ false };
    std::atomic<bool> json_repair_saw_rf{ false };
    std::atomic<int>  json_repair_calls{ 0 };
    std::atomic<int>  json_always_bad_repairs{ 0 };

    std::thread mock_thr([&]() {
        while (!mock_stop.load(std::memory_order_acquire)) {
            struct pollfd pfd{};
            pfd.fd = mock_fd; pfd.events = POLLIN;
            if (::poll(&pfd, 1, 50) <= 0) continue;
            int cfd = ::accept(mock_fd, nullptr, nullptr);
            if (cfd < 0) continue;
            std::string req;
            char buf[4096];
            size_t hend = std::string::npos, clen = 0;
            while (true) {
                ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
                if (n <= 0) break;
                req.append(buf, static_cast<size_t>(n));
                if (hend == std::string::npos) {
                    hend = req.find("\r\n\r\n");
                    if (hend != std::string::npos) {
                        size_t p = req.find("Content-Length:");
                        if (p == std::string::npos) p = req.find("content-length:");
                        if (p != std::string::npos) clen = static_cast<size_t>(std::strtoull(req.c_str() + p + 15, nullptr, 10));
                    }
                }
                if (hend != std::string::npos && req.size() >= hend + 4 + clen) break;
            }
            std::string body = (hend != std::string::npos) ? req.substr(hend + 4, clen) : "";
            std::string sse;

            if (body.find("TRIGGER_DEEPCONF") != std::string::npos) {
                if (body.find("low confidence and may be looping") != std::string::npos) {
                    if (body.find("SAFE_LINE_2") != std::string::npos) dc_pass2_saw_safe.store(true);
                    if (body.find("BAD_LOOP_LINE") != std::string::npos) dc_pass2_saw_bad.store(true);
                    dc_pass2_saw_pivot.store(true);
                    /* Emit bad logprobs again to confirm max_rewinds=1 prevents a 2nd rewind! */
                    sse += make_lp_sse("STILL_OK\\n", 8, -2.5);
                    sse += make_lp_sse("STILL_OK2\\n", 8, -2.5);
                    sse += "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"[/THINK] REWOUND_FINAL_OK\"},\"finish_reason\":\"stop\"}],"
                           "\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":20}}\n\n"
                           "data: [DONE]\n\n";
                } else {
                    if (body.find("\"logprobs\":true") != std::string::npos &&
                        body.find("\"top_logprobs\":5") != std::string::npos) {
                        dc_pass1_saw_lp.store(true);
                    }
                    sse += make_lp_sse("SAFE_LINE_1\\nSAFE_LINE_2\\n", 8, -0.10);
                    sse += make_lp_sse("BAD_LOOP_LINE_1\\n", 4, -2.0);
                    sse += make_lp_sse("BAD_LOOP_LINE_2\\n", 4, -2.0);
                    sse += make_lp_sse("BAD_LOOP_LINE_3\\n", 4, -2.0);
                    sse += "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"NEVER_BAD\"},\"finish_reason\":\"stop\"}]}\n\n"
                           "data: [DONE]\n\n";
                }
            } else if (body.find("CREATIVE_DC_TEST") != std::string::npos) {
                if (body.find("\"logprobs\":true") != std::string::npos) creative_saw_lp.store(true);
                sse += make_lp_sse("poem thought\\n", 16, -3.0);
                sse += "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"HAIKU_DC_OK\"},\"finish_reason\":\"stop\"}],"
                       "\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":20}}\n\n"
                       "data: [DONE]\n\n";
            } else if (body.find("SG_EMPTY_ANS") != std::string::npos) {
                if (body.find("I have finished thinking and must now output") != std::string::npos) {
                    sse = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"[/THINK] SG_WRAPUP_OK\"},\"finish_reason\":\"stop\"}],"
                          "\"usage\":{\"prompt_tokens\":8,\"completion_tokens\":6}}\n\n"
                          "data: [DONE]\n\n";
                } else {
                    sse = "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"Computed x = 42 cleanly.\"},\"finish_reason\":null}]}\n\n"
                          "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\"},\"finish_reason\":\"stop\"}],"
                          "\"usage\":{\"prompt_tokens\":8,\"completion_tokens\":10}}\n\n"
                          "data: [DONE]\n\n";
                }
            } else if (body.find("SG_UNCLOSED_TAG") != std::string::npos) {
                if (body.find("I have finished thinking and must now output") != std::string::npos) {
                    sse = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"[/THINK] SG_UNCLOSED_OK\"},\"finish_reason\":\"stop\"}],"
                          "\"usage\":{\"prompt_tokens\":8,\"completion_tokens\":6}}\n\n"
                          "data: [DONE]\n\n";
                } else {
                    sse = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"<think>unfinished chain\"},\"finish_reason\":\"stop\"}],"
                          "\"usage\":{\"prompt_tokens\":8,\"completion_tokens\":10}}\n\n"
                          "data: [DONE]\n\n";
                }
            } else if (body.find("SG_LOW_BUDGET") != std::string::npos) {
                sse = "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"Almost out of budget.\"},\"finish_reason\":null}]}\n\n"
                      "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\"},\"finish_reason\":\"stop\"}],"
                      "\"usage\":{\"prompt_tokens\":8,\"completion_tokens\":3900}}\n\n"
                      "data: [DONE]\n\n";
            } else if (body.find("SG_JSON_FIX") != std::string::npos) {
                if (body.find("Return ONLY valid JSON preserving your verified answer") != std::string::npos) {
                    json_repair_calls.fetch_add(1);
                    if (body.find("\"response_format\"") != std::string::npos) json_repair_saw_rf.store(true);
                    sse = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"{\\\"answer\\\": 42}\"},\"finish_reason\":\"stop\"}],"
                          "\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":6}}\n\n"
                          "data: [DONE]\n\n";
                } else {
                    sse = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"{\\\"answer\\\": 42,}\"},\"finish_reason\":\"stop\"}],"
                          "\"usage\":{\"prompt_tokens\":8,\"completion_tokens\":8}}\n\n"
                          "data: [DONE]\n\n";
                }
            } else if (body.find("SG_JSON_ALWAYS_BAD") != std::string::npos) {
                if (body.find("Return ONLY valid JSON preserving your verified answer") != std::string::npos) {
                    json_always_bad_repairs.fetch_add(1);
                }
                sse = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"{bad json}\"},\"finish_reason\":\"stop\"}],"
                      "\"usage\":{\"prompt_tokens\":8,\"completion_tokens\":5}}\n\n"
                      "data: [DONE]\n\n";
            } else if (body.find("SG_FENCED_OK") != std::string::npos) {
                sse = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"```json\\n{\\\"ok\\\":true}\\n```\"},\"finish_reason\":\"stop\"}],"
                      "\"usage\":{\"prompt_tokens\":8,\"completion_tokens\":8}}\n\n"
                      "data: [DONE]\n\n";
            } else if (body.find("CACHE_USAGE_TEST") != std::string::npos) {
                sse = "data: {\"id\":\"up-live-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"CACHED_OK\"},\"finish_reason\":\"stop\"}],"
                      "\"usage\":{\"prompt_tokens\":70000,\"completion_tokens\":200,\"total_tokens\":70200,"
                      "\"prompt_tokens_details\":{\"cached_tokens\":60000},"
                      "\"completion_tokens_details\":{\"reasoning_tokens\":120}}}\n\n"
                      "data: [DONE]\n\n";
            } else {
                sse = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"PLAIN_PROSE_OK\"},\"finish_reason\":\"stop\"}],"
                      "\"usage\":{\"prompt_tokens\":8,\"completion_tokens\":5}}\n\n"
                      "data: [DONE]\n\n";
            }

            std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\nContent-Length: "
                               + std::to_string(sse.size()) + "\r\n\r\n" + sse;
            (void)::send(cfd, resp.data(), resp.size(), 0);
            ::close(cfd);
        }
    });

    V7GatewayConfig gw_cfg{};
    gw_cfg.listen_host            = "127.0.0.1";
    gw_cfg.listen_port            = 0;
    gw_cfg.backend_host           = "127.0.0.1";
    gw_cfg.backend_port           = mock_port;
    gw_cfg.live_ctrl_path         = tmp_ctrl;
    gw_cfg.deer_early_exit        = false;
    gw_cfg.cost_aware_deer_eat    = false;
    gw_cfg.s1_budget_forcing      = false;
    gw_cfg.deepconf_backtrack     = true;
    gw_cfg.deepconf_window        = 4;
    gw_cfg.deepconf_min_think_tok = 8;
    gw_cfg.deepconf_max_think_tok = 200;
    gw_cfg.deepconf_conf_thr      = -1.15;
    gw_cfg.deepconf_streak        = 3;
    gw_cfg.deepconf_max_rewinds   = 1;
    gw_cfg.struct_guard           = true;
    gw_cfg.struct_guard_max_repairs = 1;

    V7LiveGateway gw;
    std::string gw_err;
    CHECK(gw.start(gw_cfg, &gw_err));
    const int gw_port = gw.bound_port();
    CHECK(gw_port > 0);

    auto http_raw = [&](const std::string& raw_req) -> std::string {
        int s = ::socket(AF_INET, SOCK_STREAM, 0);
        struct sockaddr_in a{};
        a.sin_family = AF_INET; a.sin_addr.s_addr = htonl(INADDR_LOOPBACK); a.sin_port = htons(static_cast<uint16_t>(gw_port));
        if (::connect(s, reinterpret_cast<struct sockaddr*>(&a), sizeof(a)) != 0) { ::close(s); return ""; }
        (void)::send(s, raw_req.data(), raw_req.size(), 0);
        std::string out;
        char b[4096];
        for (;;) {
            ssize_t n = ::recv(s, b, sizeof(b), 0);
            if (n <= 0) break;
            out.append(b, static_cast<size_t>(n));
        }
        ::close(s);
        return out;
    };
    auto http_post = [&](const std::string& json_req) -> std::string {
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                          "Connection: close\r\nContent-Length: " + std::to_string(json_req.size()) + "\r\n\r\n" + json_req;
        return http_raw(req);
    };

    /* Test 1: DeepConf 1x rewind on non-creative reasoning collapse */
    std::string r_dc = http_post("{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Prove theorem TRIGGER_DEEPCONF\"}],\"stream\":false}");
    CHECK(dc_pass1_saw_lp.load());
    CHECK(dc_pass2_saw_safe.load());
    CHECK(!dc_pass2_saw_bad.load());
    CHECK(dc_pass2_saw_pivot.load());
    CHECK(r_dc.find("REWOUND_FINAL_OK") != std::string::npos);

    /* Test 2: DeepConf never sends logprobs or fires on creative stock bypass */
    std::string r_cre = http_post("{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a poem CREATIVE_DC_TEST\"}],\"stream\":false}");
    CHECK(r_cre.find("HAIKU_DC_OK") != std::string::npos);
    CHECK(!creative_saw_lp.load());

    /* Test 3: Structural Guard Case A (empty answer after non-empty reasoning) */
    std::string r_empty = http_post("{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Solve integral SG_EMPTY_ANS\"}],\"stream\":false}");
    CHECK(r_empty.find("SG_WRAPUP_OK") != std::string::npos);

    /* Test 4: Structural Guard Case A (unclosed <think> tag in final content) */
    std::string r_uncl = http_post("{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Solve integral SG_UNCLOSED_TAG\"}],\"stream\":false}");
    CHECK(r_uncl.find("SG_UNCLOSED_OK") != std::string::npos);

    /* Test 5: Structural Guard Case A skipped when remaining budget < 256 */
    std::string r_lowb = http_post("{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Solve integral SG_LOW_BUDGET\"}],\"max_tokens\":4096,\"stream\":false}");
    CHECK(r_lowb.find("SG_WRAPUP_OK") == std::string::npos);

    /* Test 6: Structural Guard Case B (strict JSON repair over SSE — no broken JSON leaked!) */
    std::string r_jfix = http_post("{\"model\":\"m\",\"tools\":[ ],\"response_format\":{\"type\":\"JSON_OBJECT\"},\"messages\":[{\"role\":\"user\",\"content\":\"Solve SG_JSON_FIX\"}],\"stream\":true,\"stream_options\":{\"include_usage\":true}}");
    CHECK(json_repair_calls.load() == 1);
    CHECK(json_repair_saw_rf.load());
    CHECK(r_jfix.find("{\\\"answer\\\": 42}") != std::string::npos);
    CHECK(r_jfix.find("42,}") == std::string::npos);
    CHECK(r_jfix.find("data: [DONE]") != std::string::npos);
    CHECK(r_jfix.find("\"usage\":") != std::string::npos);

    /* Test 7: Structural Guard Case B capped at max 1x repair per request */
    std::string r_jbad = http_post("{\"model\":\"m\",\"response_format\":{\"type\":\"json_object\"},\"messages\":[{\"role\":\"user\",\"content\":\"Solve SG_JSON_ALWAYS_BAD\"}],\"stream\":false}");
    CHECK(json_always_bad_repairs.load() == 1);
    CHECK(r_jbad.find("{bad json}") != std::string::npos);

    /* Test 8: No false trigger on prompt mention OR valid fenced JSON */
    std::string r_fp = http_post("{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Mention \\\"response_format\\\":{\\\"type\\\":\\\"json_object\\\"} in prose\"}],\"stream\":false}");
    CHECK(r_fp.find("PLAIN_PROSE_OK") != std::string::npos);
    std::string r_fenced = http_post("{\"model\":\"m\",\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"s\"}},\"messages\":[{\"role\":\"user\",\"content\":\"Solve SG_FENCED_OK\"}],\"stream\":false}");
    CHECK(r_fenced.find("```json") != std::string::npos);

    /* Regression: DeepConfTracker::feed() returns false on subsequent calls after trigger */
    {
        ocast::v7::DeepConfConfig dcfg_once{};
        dcfg_once.window = 2; dcfg_once.streak = 1; dcfg_once.min_think_tok = 0; dcfg_once.max_think_tok = 100;
        dcfg_once.conf_thr = -1.0;
        ocast::v7::DeepConfTracker dt_once(dcfg_once);
        std::vector<ocast::v7::TokenLogprobInfo> bad_lps(2);
        bad_lps[0].logprob = -2.0; bad_lps[1].logprob = -2.0;
        CHECK(dt_once.feed(bad_lps, 10, 10, -1) == true);
        CHECK(dt_once.feed(bad_lps, 20, 20, -1) == false);
        CHECK(ocast::v7::is_strict_json_requested("{\"response_format\":{\"type\":\"JSON_SCHEMA\"}}"));
        /* Tool-calling requests must NEVER trigger creative_stock_bypass even with words like "summarize"/"chat"! */
        ocast::v7::V7GatewayConfig tc_cfg{};
        ocast::v4::RoutePolicy bp{};
        auto dec_notools = ocast::v7::classify_and_build_policy("Please summarize this chat story.", 40, bp, -1, tc_cfg, false, false);
        auto dec_tools   = ocast::v7::classify_and_build_policy("Please summarize this chat story.", 40, bp, -1, tc_cfg, false, true);
        CHECK(dec_notools.master_enable == false);
        CHECK(dec_tools.master_enable == true);
    }

    /* Test 9: Stats & GET /health JSON */
    auto st = gw.stats();
    CHECK(st.requests_total == 9);
    CHECK(st.creative_bypass_total == 1);
    CHECK(st.deepconf_rewinds_total == 1);
    CHECK(st.struct_guard_repairs_total == 4); /* empty + unclosed + jfix + jbad */
    /* 2 (dc) + 1 (cre) + 2 (empty) + 2 (uncl) + 1 (lowb) + 2 (jfix) + 2 (jbad) + 1 (fp) + 1 (fenced) = 14 */
    CHECK(st.gpu_enqueues_total == 14);

    /* Test 10: cached_tokens + reasoning_tokens preserved on non-stream AND live SSE tool-agent passthrough! */
    std::string r_cache_ns = http_post("{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Solve CACHE_USAGE_TEST\"}],\"stream\":false}");
    CHECK(r_cache_ns.find("CACHED_OK") != std::string::npos);
    CHECK(r_cache_ns.find("\"cached_tokens\":60000") != std::string::npos);
    CHECK(r_cache_ns.find("\"reasoning_tokens\":120") != std::string::npos);

    std::string r_tool_sse = http_post("{\"model\":\"m\",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"run_cmd\",\"parameters\":{}}}],"
                                       "\"messages\":[{\"role\":\"user\",\"content\":\"Please summarize CACHE_USAGE_TEST\"}],\"stream\":true}");
    CHECK(r_tool_sse.find("up-live-1") != std::string::npos); /* verifies true live zero-buffer SSE passthrough! */
    CHECK(r_tool_sse.find("\"cached_tokens\":60000") != std::string::npos);
    CHECK(r_tool_sse.find("\"reasoning_tokens\":120") != std::string::npos);
    CHECK(r_tool_sse.find("data: [DONE]") != std::string::npos);
    auto st2 = gw.stats();
    CHECK(st2.creative_bypass_total == 1); /* tool request with "summarize" MUST NOT creative-bypass! */

    std::string r_health = http_raw("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    CHECK(r_health.find("200 OK") != std::string::npos);
    CHECK(r_health.find("\"deepconf_rewinds_total\":1") != std::string::npos);
    CHECK(r_health.find("\"struct_guard_repairs_total\":4") != std::string::npos);

    gw.stop();
    mock_stop.store(true, std::memory_order_release);
    ::shutdown(mock_fd, SHUT_RDWR);
    ::close(mock_fd);
    if (mock_thr.joinable()) mock_thr.join();
    std::remove(tmp_ctrl.c_str());
}

void test_round1_audit_fixes() {
    /* #48: mode==5 subspace_project with explicit target==0.0 must be a no-op (not flip to 1.0). */
    {
        const int64_t n = 8, hc = 1, R = 1, X = 1, ms = 2, G = 1, hn = hc * n;
        std::vector<float> h_cast = { 3.0f, 4.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        std::vector<float> h_orig = h_cast;
        std::vector<float> dir = { 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        std::vector<int32_t> on = { (1 << 20) | 4 };
        std::vector<int32_t> seq_route(ms, 0);
        std::vector<int32_t> rmap = { 0, 0, 0 };
        /* [mode=5, target=0.0, is_cos=0, active=1] */
        std::vector<float> ecfg = { 5.0f, 0.0f, 0.0f, 1.0f };
        RadTensor ins[6] = {
            make_t(h_cast.data(),    RAD_F32, 1, hn),
            make_t(dir.data(),       RAD_F32, X * hn),
            make_t(on.data(),        RAD_I32, 1),
            make_t(seq_route.data(), RAD_I32, ms),
            make_t(rmap.data(),      RAD_I32, R * 3),
            make_t(ecfg.data(),      RAD_F32, X * 4),
        };
        RadParam params[8] = {
            pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", R),
            pi("n_experts", X), pi("max_slots", ms), pf("scale", 1.0), ps("dtype", "f32"),
        };
        RadArgs a{};
        a.t = ins; a.n_t = 6; a.p = params; a.n_p = 8;
        CHECK(ocast_hc_cast_add_host(&a, nullptr) == RAD_OK);
        CHECK_NEAR(h_cast[0], h_orig[0], 1e-6);
        CHECK_NEAR(h_cast[1], h_orig[1], 1e-6);

        /* Also verify mode==5 target==0.0 on token_gate_add_host. */
        std::vector<float> h_tg = h_orig;
        std::vector<float> row_gates = { 1.0f };
        std::vector<float> gsteer = { 1.0f, 5.0f, 0.0f, 0.0f };
        RadTensor tg_ins[4] = {
            make_t(h_tg.data(),      RAD_F32, 1, hn),
            make_t(dir.data(),       RAD_F32, G * hn),
            make_t(row_gates.data(), RAD_F32, 1, G),
            make_t(gsteer.data(),    RAD_F32, G * 4),
        };
        RadParam tg_params[5] = {
            pi("M", 1), pi("n", n), pi("hc", hc), pi("n_gates", G), pf("scale", 1.0),
        };
        RadArgs ta{};
        ta.t = tg_ins; ta.n_t = 4; ta.p = tg_params; ta.n_p = 5;
        CHECK(ocast_hc_token_gate_add_host(&ta, nullptr) == RAD_OK);
        CHECK_NEAR(h_tg[0], h_orig[0], 1e-6);

        /* Verify negative target also produces no-op, and positive target=0.5 projects by 50%. */
        gsteer[2] = -0.5f;
        CHECK(ocast_hc_token_gate_add_host(&ta, nullptr) == RAD_OK);
        CHECK_NEAR(h_tg[0], h_orig[0], 1e-6);
        gsteer[2] = 0.5f;
        CHECK(ocast_hc_token_gate_add_host(&ta, nullptr) == RAD_OK);
        CHECK_NEAR(h_tg[0], 1.5f, 1e-5);
        CHECK_NEAR(h_tg[1], 4.0f, 1e-5);
    }

    /* #50: ml_router.enabled == false MUST be respected even when router.mlp_p exists. */
    {
        const uint32_t hn = 4, dp = 2, dh = 2, nr = 2;
        std::vector<std::pair<std::string, std::pair<std::vector<uint32_t>, std::vector<float>>>> ts = {
            { "router.mu",     { { 1u, hn },           std::vector<float>(hn, 0.1f) } },
            { "router.mlp_p",  { { dp, hn },           std::vector<float>(dp * hn, 0.1f) } },
            { "router.mlp_w1", { { dh, 2 * dp },       std::vector<float>(dh * 2 * dp, 0.1f) } },
            { "router.mlp_b1", { { dh },               std::vector<float>(dh, 0.0f) } },
            { "router.mlp_w2", { { nr, dh },           std::vector<float>(nr * dh, 0.1f) } },
            { "router.mlp_b2", { { nr },               std::vector<float>(nr, 0.0f) } },
        };
        const std::string pol_disabled = R"({
            "mode": "cast", "hc": 1, "layer_range": [1, 2],
            "cast": { "n_routes": 2, "n_experts": 1, "ml_router": { "enabled": false, "d_proj": 2, "d_hid": 2 } }
        })";
        const std::string pol_legacy = R"({
            "mode": "cast", "hc": 1, "layer_range": [1, 2],
            "cast": { "n_routes": 2, "n_experts": 1 }
        })";
        ocast::BundleFile bf_dis, bf_leg;
        std::string err;
        CHECK(ocast::parse_bytes(build_ocast(pol_disabled, ts), "ml_dis.ocast", &bf_dis, &err) == 0);
        CHECK(bf_dis.policy.ml_router.has_enabled_field && !bf_dis.policy.ml_router.enabled);
        std::vector<float> tbl;
        int32_t odp = 0, odh = 0;
        bool oval = false;
        CHECK(!ocast::pack_ml_router_table(bf_dis, hn, &tbl, &odp, &odh, &oval));

        CHECK(ocast::parse_bytes(build_ocast(pol_legacy, ts), "ml_leg.ocast", &bf_leg, &err) == 0);
        CHECK(!bf_leg.policy.ml_router.has_enabled_field);
        CHECK(ocast::pack_ml_router_table(bf_leg, hn, &tbl, &odp, &odh, &oval));
        CHECK(odp == 2 && odh == 2);
    }

    /* #52: ocast_hc_token_gate_add_host rejects truncated gsteer tensor with RAD_E_SHAPE. */
    {
        const int64_t n = 8, hc = 1, G = 2, hn = hc * n;
        std::vector<float> h(hn, 1.0f);
        std::vector<float> tv(G * hn, 0.1f);
        std::vector<float> row_gates(G, 1.0f);
        std::vector<float> bad_gsteer(G * 4 - 1, 1.0f); /* truncated by 1 float */
        RadTensor ins[4] = {
            make_t(h.data(),          RAD_F32, 1, hn),
            make_t(tv.data(),         RAD_F32, G * hn),
            make_t(row_gates.data(),  RAD_F32, 1, G),
            make_t(bad_gsteer.data(), RAD_F32, G * 4 - 1),
        };
        RadParam params[5] = {
            pi("M", 1), pi("n", n), pi("hc", hc), pi("n_gates", G), pf("scale", 1.0),
        };
        RadArgs a{};
        a.t = ins; a.n_t = 4; a.p = params; a.n_p = 5;
        CHECK(ocast_hc_token_gate_add_host(&a, nullptr) == RAD_E_SHAPE);
    }

    /* #54: gate_layer==0 sentinel, >8 gates cap, double->float overflow, tgate-only lv ecfg, LayerStrideTable race. */
    {
        std::string err;
        ocast::BundleFile bf;
        const std::vector<std::pair<std::string, std::pair<std::vector<uint32_t>, std::vector<float>>>> ts = {
            { "router.mu", { { 1u, 4u }, std::vector<float>(4, 0.1f) } },
        };
        /* gate_layer == 0 must be preserved and auto-bind early_layer == 0. */
        const std::string pol_gl0 = R"({
            "mode": "cast", "hc": 1, "layer_range": [0, 2],
            "cast": { "n_routes": 1, "n_experts": 1, "ml_router": { "early_layer": 0 } },
            "token_gates": {
                "gate_layer": 5,
                "gates": [
                    { "name": "g0", "gate_layer": 0, "layer_range": [0, 1] },
                    { "name": "g1" }
                ]
            }
        })";
        CHECK(ocast::parse_bytes(build_ocast(pol_gl0, ts), "gl0.ocast", &bf, &err) == 0);
        CHECK(bf.policy.token_gates[0].gate_layer == 0);
        CHECK(bf.policy.token_gates[1].gate_layer == -1);
        CHECK(bf.policy.ml_router.early_probe_gate == 0);

        /* >8 token_gates.gates rejected. */
        const std::string pol_9gates = R"({
            "mode": "cast", "hc": 1,
            "token_gates": { "gates": [
                {"name":"g0"},{"name":"g1"},{"name":"g2"},{"name":"g3"},{"name":"g4"},
                {"name":"g5"},{"name":"g6"},{"name":"g7"},{"name":"g8"}
            ]}
        })";
        CHECK(ocast::parse_bytes(build_ocast(pol_9gates, ts), "g9.ocast", &bf, &err) != 0);

        /* Double->float overflow (1e300 -> Inf in float32) rejected in think_exit, think_exit_by_route,
         * entropy_backoff, temp_alpha_scaling, multi_stream_ttc, pid, and think_exit_by_effort. */
        const char* overflow_policies[] = {
            R"({"mode":"cast","hc":1,"cast":{"think_exit":{"pid_threshold":1e300}}})",
            R"({"mode":"cast","hc":1,"cast":{"think_exit_by_route":{"r0":{"pid_full":1e300}}}})",
            R"({"mode":"cast","hc":1,"cast":{"think_exit_by_effort":{"high":{"bias_max":1e300}}}})",
            R"({"mode":"cast","hc":1,"cast":{"entropy_backoff":{"h_hi":1e300}}})",
            R"({"mode":"cast","hc":1,"temp_alpha_scaling":{"slope":1e300}})",
            R"({"mode":"cast","hc":1,"multi_stream_ttc":{"synth_temperature":1e300}})",
            R"({"mode":"cast","hc":1,"token_gates":{"gates":[{"name":"g0","pid":{"kp":1e300}}]}})",
        };
        for (const char* jp : overflow_policies) {
            err.clear();
            CHECK(ocast::parse_bytes(build_ocast(jp, ts), "ovf.ocast", &bf, &err) != 0);
        }

        /* Tgate-only lv (lv->present=true, lv->d_v=nullptr) must NOT null out bi->d_ecfg in cast_add_host! */
        const int64_t n = 8, hc = 1, R = 1, X = 1, ms = 2, hn = hc * n;
        std::vector<float> h(hn, 0.0f); h[0] = 3.0f; h[1] = 4.0f;
        std::vector<float> bi_v(X * hn, 0.0f); bi_v[0] = 1.0f;
        std::vector<float> tg_only_tv(hn, 0.0f); tg_only_tv[2] = 1.0f;
        std::vector<float> ecfg_noop = { 5.0f, 0.0f, 0.0f, 1.0f }; /* mode=5 target=0 => MUST be no-op! */
        std::vector<int32_t> on = { (1 << 20) | 4 };
        std::vector<int32_t> seq_route(ms, 0);
        std::vector<int32_t> rmap = { 0, 0, 0 };
        ocast::LayerStrideTable tbl{};
        tbl.cast_layer_first  = 10;
        tbl.cast_stride_bytes = (size_t)X * (size_t)hn * sizeof(float);
        tbl.layers[10].present = true;
        tbl.layers[10].d_v     = nullptr;          /* tgate-only! */
        tbl.layers[10].d_tv    = tg_only_tv.data();
        ocast::BoundOpInstance bi{};
        bi.layer_table = &tbl;
        bi.d_v         = bi_v.data();
        bi.d_ecfg      = ecfg_noop.data();
        bi.alpha_scale = 1.0f;
        RadTensor ins[5] = {
            make_t(h.data(),         RAD_F32, 1, hn),
            make_t(bi_v.data(),      RAD_F32, X * hn),
            make_t(on.data(),        RAD_I32, 1),
            make_t(seq_route.data(), RAD_I32, ms),
            make_t(rmap.data(),      RAD_I32, R * 3),
        };
        RadParam params[8] = {
            pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", R),
            pi("n_experts", X), pi("max_slots", ms), pf("scale", 1.0), ps("dtype", "f32"),
        };
        RadArgs a{};
        a.instance = &bi; a.t = ins; a.n_t = 5; a.p = params; a.n_p = 8;
        CHECK(ocast_hc_cast_add_host(&a, nullptr) == RAD_OK);
        /* If bi->d_ecfg was wrongly nulled out, mode=0 additive would have added 1.0 to h[0] -> 4.0! */
        CHECK_NEAR(h[0], 3.0f, 1e-6);

        /* Multi-threaded stress on LayerStrideTable::resolve_cast_layer (no torn reset / clobber). */
        ocast::LayerStrideTable stbl{};
        stbl.cast_layer_first  = 20;
        stbl.cast_stride_bytes = 64u;
        for (int lid = 20; lid <= 27; ++lid) stbl.layers[lid].present = true;
        alignas(64) uint8_t buf[8 * 64];
        alignas(64) uint8_t rm1 = 1, rm2 = 2;
        std::atomic<int> bad_cnt{0};
        std::vector<std::thread> threads;
        for (int tid = 0; tid < 4; ++tid) {
            threads.emplace_back([&, tid]() {
                const void* rm = (tid & 1) ? &rm2 : &rm1;
                for (int it = 0; it < 2000; ++it) {
                    const int idx = (tid + it) & 7;
                    const int32_t res = stbl.resolve_cast_layer(buf + idx * 64, rm, -1, -99);
                    if (res != -99 && (res < 20 || res > 27)) bad_cnt.fetch_add(1);
                }
            });
        }
        for (auto& th : threads) th.join();
        CHECK(bad_cnt.load() == 0);
        /* After settling on one rmap owner, all 8 layers resolve deterministically. */
        for (int idx = 7; idx >= 0; --idx) {
            (void)stbl.resolve_cast_layer(buf + idx * 64, &rm1, -1, -99);
        }
        for (int idx = 0; idx < 8; ++idx) {
            CHECK(stbl.resolve_cast_layer(buf + idx * 64, &rm1, -1, -99) == 20 + idx);
        }
    }

    /* #68 (C++ side): parse cast.think_exit_by_effort & inherit think_exit defaults. */
    {
        const std::vector<std::pair<std::string, std::pair<std::vector<uint32_t>, std::vector<float>>>> ts = {
            { "router.mu", { { 1u, 4u }, std::vector<float>(4, 0.1f) } },
        };
        const std::string pol = R"({
            "mode": "cast", "hc": 1, "layer_range": [1, 2],
            "cast": {
                "n_routes": 1, "n_experts": 1,
                "think_exit": {
                    "enabled": true, "min_think_tokens": 512, "max_think_tokens": 4096,
                    "pid_gate_index": 2, "pid_threshold": 0.45, "pid_full": 1.25,
                    "ramp_tokens": 384, "reserve_output_tokens": 2048,
                    "bias_start": 3.5, "bias_max": 20.0
                },
                "think_exit_by_effort": {
                    "low":  { "max_think_tokens": 768 },
                    "High": { "min_think_tokens": 1024, "max_think_tokens": 8192, "pid_threshold": 0.60 }
                }
            }
        })";
        ocast::BundleFile bf;
        std::string err;
        CHECK(ocast::parse_bytes(build_ocast(pol, ts), "tebe.ocast", &bf, &err) == 0);
        const auto* te_low = bf.policy.resolve_think_exit_effort("low");
        CHECK(te_low != nullptr && te_low->enabled && te_low->min_think_tokens == 512 &&
              te_low->max_think_tokens == 768 && te_low->pid_gate_index == 2);
        CHECK_NEAR(te_low->pid_threshold, 0.45f, 1e-6);
        const auto* te_high = bf.policy.resolve_think_exit_effort("HIGH");
        CHECK(te_high != nullptr && te_high->min_think_tokens == 1024 &&
              te_high->max_think_tokens == 8192 && te_high->reserve_output_tokens == 2048);
        CHECK_NEAR(te_high->pid_threshold, 0.60f, 1e-6);
        CHECK_NEAR(te_high->bias_max, 20.0f, 1e-6);
        CHECK(bf.policy.resolve_think_exit_effort("unknown") == nullptr);
    }
}

void test_round2_audit_fixes() {
    /* #77 (P1): mode==5 expert ecfg preserves explicit target_cos==0.0 when expert_alpha is omitted. */
    {
        ocast::BundlePolicy pol;
        pol.n_experts = 4;
        pol.expert_inject_mode = {
            "subspace_project",
            "subspace_project_norm",
            "subspace_project",
            "subspace_project",
        };
        /* expert 0: explicit 0.0 -> must stay 0.0 (disabled, NOT 1.0!)
         * expert 1: explicit 0.0 norm-preserving -> must stay 0.0 with is_cos=1.0
         * expert 2: explicit 0.45 -> 0.45
         * expert 3: omitted/empty target_cos -> default 1.0 */
        pol.expert_target_cos = { { 0.0f }, { 0.0f }, { 0.45f }, {} };
        float ecfg[4] = {};
        ocast::fill_expert_ecfg_row(pol, 0, 0, ecfg);
        CHECK_NEAR(ecfg[0], 5.0f, 1e-6);
        CHECK_NEAR(ecfg[1], 0.0f, 1e-6);
        CHECK_NEAR(ecfg[2], 0.0f, 1e-6);
        CHECK_NEAR(ecfg[3], 1.0f, 1e-6);

        ocast::fill_expert_ecfg_row(pol, 1, 0, ecfg);
        CHECK_NEAR(ecfg[0], 5.0f, 1e-6);
        CHECK_NEAR(ecfg[1], 0.0f, 1e-6);
        CHECK_NEAR(ecfg[2], 1.0f, 1e-6);

        ocast::fill_expert_ecfg_row(pol, 2, 0, ecfg);
        CHECK_NEAR(ecfg[0], 5.0f, 1e-6);
        CHECK_NEAR(ecfg[1], 0.45f, 1e-6);

        ocast::fill_expert_ecfg_row(pol, 3, 0, ecfg);
        CHECK_NEAR(ecfg[0], 5.0f, 1e-6);
        CHECK_NEAR(ecfg[1], 1.0f, 1e-6);

        /* Shorter expert_alpha covers only expert 0; expert 1 still honors explicit target_cos==0.0. */
        pol.expert_alpha = { 0.30f };
        ocast::fill_expert_ecfg_row(pol, 0, 0, ecfg);
        CHECK_NEAR(ecfg[1], 0.30f, 1e-6);
        ocast::fill_expert_ecfg_row(pol, 1, 0, ecfg);
        CHECK_NEAR(ecfg[1], 0.0f, 1e-6);
        CHECK_NEAR(ecfg[2], 1.0f, 1e-6);
    }

    /* #78 (P2): primary_pid_gate-first ordering on >65536-token prefill chunks
     * must feed pre-chunk slot_pos (and per-row pos progression) to non-primary gates. */
    {
        const int32_t q_len = 100000;
        const int32_t ng = 2;
        const int32_t ms = 4;
        const int32_t ph = 4;
        ocast::BoundOpInstance bi{};
        std::vector<int32_t> spos(OPENCAST_MAX_PLUGIN_SLOTS, 0);
        std::vector<int32_t> sprop(OPENCAST_MAX_PLUGIN_SLOTS, 0);
        std::vector<float>   sood(OPENCAST_MAX_PLUGIN_SLOTS, 1.0f);
        bi.primary_pid_gate = 0;
        bi.loop_pid_gate    = 0;
        bi.d_slot_pos       = spos.data();
        bi.d_slot_proposed  = sprop.data();
        bi.d_slot_ood_scale = sood.data();

        std::vector<float> rg((size_t)q_len * ng, 0.80f);
        std::vector<float> id_pid_cfg = {
            1.0f, 0.0f, 0.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        };
        std::vector<float> gcfg = {
            0.0f, 1.0f, 1.0f, 1.0f, 7.0f,
            0.0f, 1.0f, 1.0f, 1.0f, 7.0f,
        };
        /* Slot 0 prefill chunk crossing 65536. */
        std::vector<int32_t> on((size_t)q_len, (0 << 8) | 0x20 | 3);
        int32_t cu[2] = { 0, q_len };
        int32_t acc[1] = { 1 };
        std::vector<float> pid_state((size_t)ms * ng * ph * 2, 0.0f);

        RadTensor tp[7] = {
            make_t(rg.data(),         RAD_F32, q_len, ng),
            make_t(id_pid_cfg.data(), RAD_F32, ng, 5),
            make_t(gcfg.data(),       RAD_F32, ng, 5),
            make_t(on.data(),         RAD_I32, q_len),
            make_t(cu,                RAD_I32, 2),
            make_t(acc,               RAD_I32, 1),
            make_t(pid_state.data(),  RAD_F32, ms * ng * ph * 2),
        };
        RadParam pp[4] = { pi("M", q_len), pi("n_gates", ng), pi("max_slots", ms), pi("pid_hist", ph) };
        RadArgs ap{}; ap.t = tp; ap.n_t = 7; ap.p = pp; ap.n_p = 4; ap.instance = &bi;
        CHECK(ocast_hc_token_gate_pid_host(&ap, nullptr) == RAD_OK);

        /* Both gates must get 1.0x at rows 0 and 65536, and identical ramp-down after 65536! */
        CHECK_NEAR(rg[0 * ng + 0],     0.80f, 1e-5);
        CHECK_NEAR(rg[0 * ng + 1],     0.80f, 1e-5);
        CHECK_NEAR(rg[65536 * ng + 0], 0.80f, 1e-5);
        CHECK_NEAR(rg[65536 * ng + 1], 0.80f, 1e-5);
        const float expected_last = 0.80f * (1.0f - 0.75f * ((float)(99999 - 65536) / 131072.0f));
        CHECK_NEAR(rg[99999 * ng + 0], expected_last, 1e-5);
        CHECK_NEAR(rg[99999 * ng + 1], expected_last, 1e-5);
        CHECK(spos[0] == q_len && sprop[0] == 0);

        /* Mixed batch: seq 0 = prefill crossing 65536 (slot 1, starts at 60000),
         *              seq 1 = decode (slot 2, starts at 100, prev_prop=2, n_acc=2). */
        const int32_t q0 = 10000;
        const int32_t q1 = 1;
        const int32_t tot = q0 + q1;
        spos[1] = 60000; sprop[1] = 0;
        spos[2] = 100;   sprop[2] = 2;
        std::vector<float> rg2((size_t)tot * ng, 0.80f);
        std::vector<int32_t> on2((size_t)tot, (1 << 8) | 0x20 | 3);
        on2[q0] = (2 << 8) | 3; /* decode row (no 0x20, no 0x10) */
        on2[q0 - 1] |= 0;
        int32_t cu2[3] = { 0, q0, tot };
        int32_t acc2[2] = { 1, 2 };
        std::fill(pid_state.begin(), pid_state.end(), 0.0f);
        RadTensor tp2[7] = {
            make_t(rg2.data(),        RAD_F32, tot, ng),
            make_t(id_pid_cfg.data(), RAD_F32, ng, 5),
            make_t(gcfg.data(),       RAD_F32, ng, 5),
            make_t(on2.data(),        RAD_I32, tot),
            make_t(cu2,               RAD_I32, 3),
            make_t(acc2,              RAD_I32, 2),
            make_t(pid_state.data(),  RAD_F32, ms * ng * ph * 2),
        };
        RadParam pp2[4] = { pi("M", tot), pi("n_gates", ng), pi("max_slots", ms), pi("pid_hist", ph) };
        RadArgs ap2{}; ap2.t = tp2; ap2.n_t = 7; ap2.p = pp2; ap2.n_p = 4; ap2.instance = &bi;
        CHECK(ocast_hc_token_gate_pid_host(&ap2, nullptr) == RAD_OK);

        /* Seq 0 starts at 60000: row 0 -> 60000 (1.0x), row 9999 -> 69999 (<1.0x), both gates equal. */
        CHECK_NEAR(rg2[0 * ng + 0], 0.80f, 1e-5);
        CHECK_NEAR(rg2[0 * ng + 1], 0.80f, 1e-5);
        const float exp_69999 = 0.80f * (1.0f - 0.75f * ((float)(69999 - 65536) / 131072.0f));
        CHECK_NEAR(rg2[9999 * ng + 0], exp_69999, 1e-5);
        CHECK_NEAR(rg2[9999 * ng + 1], exp_69999, 1e-5);
        CHECK(spos[1] == 70000 && sprop[1] == 0);
        /* Seq 1 decode advances 100 + 2 = 102 and stays 1.0x on both gates. */
        CHECK(spos[2] == 102 && sprop[2] == 1);
        CHECK_NEAR(rg2[q0 * ng + 0], 0.80f, 1e-5);
        CHECK_NEAR(rg2[q0 * ng + 1], 0.80f, 1e-5);
    }

    /* #79 (P2): runtime think_exit resolution wires resolve_think_exit_effort() & think_close_token_id. */
    {
        const std::string pol = R"({
            "mode": "cast", "hc": 1, "layer_range": [1, 2],
            "cast": {
                "n_routes": 1, "n_experts": 1,
                "think_exit": {
                    "enabled": true, "min_think_tokens": 256, "max_think_tokens": 4096,
                    "pid_gate_index": 1, "think_close_token_id": 151668
                },
                "think_exit_by_effort": {
                    "low":  { "max_think_tokens": 512 },
                    "high": { "max_think_tokens": 16384, "think_close_token_id": 151669 }
                }
            }
        })";
        const auto bytes = build_ocast(pol, {
            { "router.mu", { { 1u, 4u }, std::vector<float>(4, 0.1f) } },
        });
        ocast::BundleFile bf;
        std::string err;
        CHECK(ocast::parse_bytes(bytes, "rt_tebe.ocast", &bf, &err) == 0);

        const auto te_def = ocast::resolve_runtime_think_exit(bf.policy, "");
        CHECK(te_def.enabled && te_def.max_think_tokens == 4096 && te_def.think_close_token_id == 151668);

        const auto te_low = ocast::resolve_runtime_think_exit(bf.policy, "low");
        CHECK(te_low.enabled && te_low.min_think_tokens == 256 &&
              te_low.max_think_tokens == 512 && te_low.think_close_token_id == 151668);

        const auto te_high = ocast::resolve_runtime_think_exit(bf.policy, "HIGH");
        CHECK(te_high.enabled && te_high.max_think_tokens == 16384 && te_high.think_close_token_id == 151669);

        const auto te_unk = ocast::resolve_runtime_think_exit(bf.policy, "unknown");
        CHECK(te_unk.max_think_tokens == 4096 && te_unk.think_close_token_id == 151668);
    }
}

void test_round3_audit_fixes() {
    /* [R3 P2] Short lr_u alone with mode==5 (and short lr_v / lr_b / overflow) must return RAD_E_SHAPE. */
    {
        const int64_t n = 4, hc = 1, n_routes = 1, n_experts = 1, max_slots = 1, lr_rank = 2;
        std::vector<float> h_init = { 3.0f, 4.0f, 5.0f, 6.0f };
        std::vector<float> dir(4, 1.0f);
        std::vector<float> ecfg = { 5.0f, 1.0f, 0.0f, 1.0f }; /* mode=5, target=1.0, linear */
        std::vector<float> lr_u_short(4, 1.0f);               /* needs n_experts*hc*lr_rank*n = 8 */
        std::vector<float> lr_u_valid = { 1.0f, 0.0f, 0.0f, 0.0f,
                                          0.0f, 1.0f, 0.0f, 0.0f };
        std::vector<float> lr_v_short(7, 0.0f);
        std::vector<float> lr_b_short(1, 0.0f);               /* needs n_experts*hc*lr_rank = 2 */
        int32_t on_v = 4, sr_v = 0, rmap_v[3] = { 0, 0, 0 };

        RadParam p[] = {
            pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", n_routes),
            pi("n_experts", n_experts), pi("max_slots", max_slots),
            pi("lr_rank", lr_rank), pf("scale", 1.0), ps("dtype", "f32"),
        };

        /* 1a. ocast_hc_cast_add_host: short lr_u alone (lr_v/lr_b null). */
        {
            std::vector<float> hm = h_init;
            RadTensor ts[7] = {
                make_t(hm.data(), RAD_F32, 1, n),
                make_t(dir.data(), RAD_F32, n),
                make_t(&on_v, RAD_I32, 1),
                make_t(&sr_v, RAD_I32, 1),
                make_t(rmap_v, RAD_I32, 3),
                make_t(ecfg.data(), RAD_F32, 4),
                make_t(lr_u_short.data(), RAD_F32, 4),
            };
            RadArgs a{}; a.t = ts; a.n_t = 7; a.p = p; a.n_p = 9;
            CHECK(ocast_hc_cast_add_host(&a, nullptr) == RAD_E_SHAPE);
            for (int64_t i = 0; i < n; ++i) CHECK_NEAR(hm[(size_t)i], h_init[(size_t)i], 1e-6);

            /* Valid lr_u alone succeeds and projects out dims 0 and 1. */
            ts[6] = make_t(lr_u_valid.data(), RAD_F32, 8);
            CHECK(ocast_hc_cast_add_host(&a, nullptr) == RAD_OK);
            CHECK_NEAR(hm[0], 0.0f, 1e-6);
            CHECK_NEAR(hm[1], 0.0f, 1e-6);
            CHECK_NEAR(hm[2], 5.0f, 1e-6);
            CHECK_NEAR(hm[3], 6.0f, 1e-6);
        }

        /* 1b. ocast_hc_cast_add_host: short lr_v or short lr_b alone. */
        {
            std::vector<float> hm = h_init;
            RadTensor ts[9] = {
                make_t(hm.data(), RAD_F32, 1, n),
                make_t(dir.data(), RAD_F32, n),
                make_t(&on_v, RAD_I32, 1),
                make_t(&sr_v, RAD_I32, 1),
                make_t(rmap_v, RAD_I32, 3),
                make_t(ecfg.data(), RAD_F32, 4),
                {},
                make_t(lr_v_short.data(), RAD_F32, 7),
                {},
            };
            RadArgs a{}; a.t = ts; a.n_t = 9; a.p = p; a.n_p = 9;
            CHECK(ocast_hc_cast_add_host(&a, nullptr) == RAD_E_SHAPE);
            ts[7] = {};
            ts[8] = make_t(lr_b_short.data(), RAD_F32, 1);
            CHECK(ocast_hc_cast_add_host(&a, nullptr) == RAD_E_SHAPE);
        }

        /* 1c. ocast_hc_cast_tgate_add_host: short lr_u alone (lr_v/lr_b null), valid lr_u, short lr_v/lr_b. */
        {
            std::vector<float> hm = h_init;
            std::vector<float> tv(4, 0.0f);
            std::vector<float> rg(1, 0.0f);
            std::vector<float> gs = { 0.0f, 0.0f, 0.0f, 0.0f };
            RadParam pt[] = {
                pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", n_routes),
                pi("n_experts", n_experts), pi("max_slots", max_slots),
                pi("n_gates", 1), pi("lr_rank", lr_rank),
                pf("scale", 1.0), pf("tscale", 1.0), ps("dtype", "f32"),
            };
            RadTensor ts[12] = {
                make_t(hm.data(), RAD_F32, 1, n),
                make_t(dir.data(), RAD_F32, n),
                make_t(&on_v, RAD_I32, 1),
                make_t(&sr_v, RAD_I32, 1),
                make_t(rmap_v, RAD_I32, 3),
                make_t(tv.data(), RAD_F32, n),
                make_t(rg.data(), RAD_F32, 1, 1),
                make_t(ecfg.data(), RAD_F32, 4),
                make_t(gs.data(), RAD_F32, 4),
                make_t(lr_u_short.data(), RAD_F32, 4),
                {},
                {},
            };
            RadArgs a{}; a.t = ts; a.n_t = 12; a.p = pt; a.n_p = 11;
            CHECK(ocast_hc_cast_tgate_add_host(&a, nullptr) == RAD_E_SHAPE);
            for (int64_t i = 0; i < n; ++i) CHECK_NEAR(hm[(size_t)i], h_init[(size_t)i], 1e-6);

            /* Valid lr_u alone succeeds and projects out dims 0 and 1. */
            ts[9] = make_t(lr_u_valid.data(), RAD_F32, 8);
            CHECK(ocast_hc_cast_tgate_add_host(&a, nullptr) == RAD_OK);
            CHECK_NEAR(hm[0], 0.0f, 1e-6);
            CHECK_NEAR(hm[1], 0.0f, 1e-6);
            CHECK_NEAR(hm[2], 5.0f, 1e-6);
            CHECK_NEAR(hm[3], 6.0f, 1e-6);

            /* Short lr_v or lr_b alone rejected. */
            ts[9] = {};
            ts[10] = make_t(lr_v_short.data(), RAD_F32, 7);
            CHECK(ocast_hc_cast_tgate_add_host(&a, nullptr) == RAD_E_SHAPE);
            ts[10] = {};
            ts[11] = make_t(lr_b_short.data(), RAD_F32, 1);
            CHECK(ocast_hc_cast_tgate_add_host(&a, nullptr) == RAD_E_SHAPE);
        }
    }

    /* [R3 P2] Malformed router/ood/direction/lowrank tensor sizes in route host & .ocast bundle parser. */
    {
        std::vector<float> h(4, 1.0f);
        std::vector<float> rtbl_ok(10, 0.0f);     /* (1+2)*4 + 2 = 14 -> intentionally short */
        std::vector<float> rtbl_good(14, 0.0f);
        std::vector<float> ood_b_short(7, 0.0f);  /* ood_rank=2, hn=4 -> needs 8 */
        std::vector<float> ood_is_short(3, 0.0f); /* hn=4 -> needs 4 */
        int32_t on_v = 1, sr_v = -1;
        RadParam pr[] = {
            pi("M", 1), pi("n", 4), pi("hc", 1), pi("n_routes", 2),
            pi("max_slots", 1), pf("min_margin", 0.0), ps("dtype", "f32"),
            pi("ood_rank", 2), pf("ood_max_dist", 1.0),
        };
        RadTensor tr[6] = {
            make_t(h.data(), RAD_F32, 1, 4),
            make_t(rtbl_ok.data(), RAD_F32, 10),
            make_t(&on_v, RAD_I32, 1),
            make_t(&sr_v, RAD_I32, 1),
            {},
            {},
        };
        RadArgs ar{}; ar.t = tr; ar.n_t = 6; ar.p = pr; ar.n_p = 9;
        CHECK(ocast_hc_cast_route_host(&ar, nullptr) == RAD_E_SHAPE);

        tr[1] = make_t(rtbl_good.data(), RAD_F32, 14);
        tr[4] = make_t(ood_b_short.data(), RAD_F32, 7);
        CHECK(ocast_hc_cast_route_host(&ar, nullptr) == RAD_E_SHAPE);

        tr[4] = {};
        tr[5] = make_t(ood_is_short.data(), RAD_F32, 3);
        CHECK(ocast_hc_cast_route_host(&ar, nullptr) == RAD_E_SHAPE);

        /* Verify malformed .ocast bundle tensor metadata parses cleanly and exposes mismatched numel. */
        const std::string pol = R"({
            "mode": "cast", "hc": 1, "layer_range": [1, 1],
            "cast": {
                "n_routes": 2, "n_experts": 2, "ood_rank": 2, "low_rank_rank": 2
            }
        })";
        const auto bytes = build_ocast(pol, {
            { "router.mu",          { { 1u, 4u }, std::vector<float>(4, 0.0f) } },
            { "router.w",           { { 1u, 4u }, std::vector<float>(4, 0.0f) } },   /* expects 8 */
            { "router.ood_basis",   { { 1u, 4u }, std::vector<float>(4, 0.0f) } },   /* expects 8 */
            { "router.ood_inv_std", { { 3u },     std::vector<float>(3, 1.0f) } },   /* expects 4 */
            { "direction.1",        { { 1u, 4u }, std::vector<float>(4, 0.0f) } },   /* expects 8 */
            { "lowrank.u.1",        { { 1u, 4u }, std::vector<float>(4, 0.0f) } },   /* expects 16 */
            { "lowrank.v.1",        { { 1u, 4u }, std::vector<float>(4, 0.0f) } },   /* expects 16 */
            { "lowrank.b.1",        { { 2u },     std::vector<float>(2, 0.0f) } },   /* expects 4 */
        });
        ocast::BundleFile bf;
        std::string err;
        CHECK(ocast::parse_bytes(bytes, "malformed_sizes.ocast", &bf, &err) == 0);
        CHECK(bf.find("router.w")->numel() != 8ull);
        CHECK(bf.find("router.ood_basis")->numel() != 8ull);
        CHECK(bf.find("router.ood_inv_std")->numel() != 4ull);
        CHECK(bf.find("direction.1")->numel() != 8ull);
        CHECK(bf.find("lowrank.u.1")->numel() != 16ull);
        CHECK(bf.find("lowrank.v.1")->numel() != 16ull);
        CHECK(bf.find("lowrank.b.1")->numel() != 4ull);
    }
}

void test_round4_audit_fixes() {
    /* [#68 R4 P1] BoundOpInstance n_routes / n_experts / n_gates bounds checking across ops 0..5. */
    {
        const int64_t n = 4, hc = 1, hn = 4, ms = 1;
        std::vector<float> h(hn, 0.5f);
        std::vector<float> rtbl((1 + 2) * hn + 2, 0.0f);
        std::vector<float> dir(2 * hn, 0.0f);
        std::vector<float> tv(2 * hn, 0.0f);
        std::vector<float> gtbl((1 + 1) * 2 * hn, 0.0f);
        std::vector<float> gcfg(2 * 5, 0.0f);
        std::vector<float> pcfg(2 * 5, 0.0f);
        std::vector<float> rg(3, 0.0f);
        std::vector<float> pstate(1 * 3 * 2 * 2, 0.0f);
        std::vector<float> ginh(2 * 2, 0.0f);
        int32_t on_v = 1, sr_v = 0, cu_v[2] = { 0, 1 };
        int32_t rmap_v[9] = { 0, 0, 0, 0, 0, 0, 0, 0, 0 };

        /* op 0: cast_route requires exact n_routes when d_rtbl is bound. */
        {
            ocast::BoundOpInstance bi{};
            bi.d_rtbl   = rtbl.data();
            bi.n_routes = 2;
            RadTensor ts[] = {
                make_t(h.data(), RAD_F32, 1, hn),
                make_t(rtbl.data(), RAD_F32, (int64_t)rtbl.size()),
                make_t(&on_v, RAD_I32, 1),
                make_t(&sr_v, RAD_I32, 1),
            };
            RadParam p_hi[] = { pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", 3), pi("max_slots", ms) };
            RadParam p_lo[] = { pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", 1), pi("max_slots", ms) };
            RadParam p_ok[] = { pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", 2), pi("max_slots", ms) };
            RadArgs a{}; a.t = ts; a.n_t = 4; a.n_p = 5; a.instance = &bi;
            a.p = p_hi; CHECK(ocast_hc_cast_route_host(&a, nullptr) == RAD_E_SHAPE);
            a.p = p_lo; CHECK(ocast_hc_cast_route_host(&a, nullptr) == RAD_E_SHAPE);
            a.p = p_ok; CHECK(ocast_hc_cast_route_host(&a, nullptr) == RAD_OK);
        }

        /* op 1: cast_add rejects n_experts > bi.n_experts and n_routes > bi.n_routes. */
        {
            ocast::BoundOpInstance bi{};
            bi.d_v       = dir.data();
            bi.n_routes  = 2;
            bi.n_experts = 2;
            std::vector<float> big_dir(3 * hn, 0.0f);
            RadTensor ts[] = {
                make_t(h.data(), RAD_F32, 1, hn),
                make_t(big_dir.data(), RAD_F32, 3 * hn),
                make_t(&on_v, RAD_I32, 1),
                make_t(&sr_v, RAD_I32, 1),
                make_t(rmap_v, RAD_I32, 9),
            };
            RadParam p_xe[] = { pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", 2), pi("n_experts", 3), pi("max_slots", ms) };
            RadParam p_nr[] = { pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", 3), pi("n_experts", 2), pi("max_slots", ms) };
            RadParam p_sub[] = { pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", 1), pi("n_experts", 1), pi("max_slots", ms) };
            RadParam p_ok[] = { pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", 2), pi("n_experts", 2), pi("max_slots", ms) };
            RadArgs a{}; a.t = ts; a.n_t = 5; a.n_p = 6; a.instance = &bi;
            a.p = p_xe;  CHECK(ocast_hc_cast_add_host(&a, nullptr) == RAD_E_SHAPE);
            a.p = p_nr;  CHECK(ocast_hc_cast_add_host(&a, nullptr) == RAD_E_SHAPE);
            a.p = p_sub; CHECK(ocast_hc_cast_add_host(&a, nullptr) == RAD_OK);
            a.p = p_ok;  CHECK(ocast_hc_cast_add_host(&a, nullptr) == RAD_OK);
        }

        /* op 2: tgate_eval requires exact n_gates when d_gtbl bound; <= bi.n_gates when only d_gcfg bound. */
        {
            ocast::BoundOpInstance bi{};
            bi.d_gtbl   = gtbl.data();
            bi.d_gcfg   = gcfg.data();
            bi.n_gates  = 2;
            bi.k_protos = 1;
            RadTensor ts[] = {
                make_t(h.data(), RAD_F32, 1, hn),
                make_t(gtbl.data(), RAD_F32, (int64_t)gtbl.size()),
                make_t(gcfg.data(), RAD_F32, (int64_t)gcfg.size()),
                make_t(&on_v, RAD_I32, 1),
                make_t(rg.data(), RAD_F32, 1, 3),
            };
            RadParam p_hi[] = { pi("M", 1), pi("n", n), pi("hc", hc), pi("n_gates", 3) };
            RadParam p_lo[] = { pi("M", 1), pi("n", n), pi("hc", hc), pi("n_gates", 1) };
            RadParam p_ok[] = { pi("M", 1), pi("n", n), pi("hc", hc), pi("n_gates", 2) };
            RadArgs a{}; a.t = ts; a.n_t = 5; a.n_p = 4; a.instance = &bi;
            a.p = p_hi; CHECK(ocast_hc_token_gate_eval_host(&a, nullptr) == RAD_E_SHAPE);
            a.p = p_lo; CHECK(ocast_hc_token_gate_eval_host(&a, nullptr) == RAD_E_SHAPE);
            a.p = p_ok; CHECK(ocast_hc_token_gate_eval_host(&a, nullptr) == RAD_OK);

            /* Only d_gcfg bound: n_gates > bi.n_gates must still fail. */
            bi.d_gtbl = nullptr;
            std::vector<float> big_gtbl((1 + 1) * 3 * hn, 0.0f);
            ts[1] = make_t(big_gtbl.data(), RAD_F32, (int64_t)big_gtbl.size());
            a.p = p_hi; CHECK(ocast_hc_token_gate_eval_host(&a, nullptr) == RAD_E_SHAPE);
        }

        /* op 5: tgate_pid rejects n_gates > bi.n_gates when d_gcfg bound. */
        {
            ocast::BoundOpInstance bi{};
            bi.d_gcfg  = gcfg.data();
            bi.n_gates = 2;
            std::vector<float> big_pcfg(3 * 5, 0.0f), big_gcfg(3 * 5, 0.0f);
            RadTensor ts[] = {
                make_t(rg.data(), RAD_F32, 1, 3),
                make_t(big_pcfg.data(), RAD_F32, (int64_t)big_pcfg.size()),
                make_t(big_gcfg.data(), RAD_F32, (int64_t)big_gcfg.size()),
                make_t(&on_v, RAD_I32, 1),
                make_t(cu_v, RAD_I32, 2),
                {},
                make_t(pstate.data(), RAD_F32, (int64_t)pstate.size()),
            };
            RadParam p_hi[] = { pi("M", 1), pi("n_gates", 3), pi("max_slots", ms), pi("pid_hist", 2) };
            RadParam p_ok[] = { pi("M", 1), pi("n_gates", 2), pi("max_slots", ms), pi("pid_hist", 2) };
            RadArgs a{}; a.t = ts; a.n_t = 7; a.n_p = 4; a.instance = &bi;
            a.p = p_hi; CHECK(ocast_hc_token_gate_pid_host(&a, nullptr) == RAD_E_SHAPE);
            ts[0] = make_t(rg.data(), RAD_F32, 1, 2);
            a.p = p_ok; CHECK(ocast_hc_token_gate_pid_host(&a, nullptr) == RAD_OK);
        }

        /* op 3: tgate_add checks n_gates against bi.n_gates (and exact match when d_gate_inhibit bound). */
        {
            ocast::BoundOpInstance bi{};
            bi.d_tv           = tv.data();
            bi.d_gate_inhibit = ginh.data();
            bi.n_gates        = 2;
            std::vector<float> big_tv(3 * hn, 0.0f);
            RadTensor ts[] = {
                make_t(h.data(), RAD_F32, 1, hn),
                make_t(big_tv.data(), RAD_F32, (int64_t)big_tv.size()),
                make_t(rg.data(), RAD_F32, 1, 3),
            };
            RadParam p_hi[] = { pi("M", 1), pi("n", n), pi("hc", hc), pi("n_gates", 3), pf("scale", 1.0) };
            RadParam p_lo[] = { pi("M", 1), pi("n", n), pi("hc", hc), pi("n_gates", 1), pf("scale", 1.0) };
            RadParam p_ok[] = { pi("M", 1), pi("n", n), pi("hc", hc), pi("n_gates", 2), pf("scale", 1.0) };
            RadArgs a{}; a.t = ts; a.n_t = 3; a.n_p = 5; a.instance = &bi;
            a.p = p_hi; CHECK(ocast_hc_token_gate_add_host(&a, nullptr) == RAD_E_SHAPE);
            a.p = p_lo; CHECK(ocast_hc_token_gate_add_host(&a, nullptr) == RAD_E_SHAPE);
            a.p = p_ok; CHECK(ocast_hc_token_gate_add_host(&a, nullptr) == RAD_OK);
        }

        /* op 4: cast_tgate_add checks n_experts, n_routes, and n_gates. */
        {
            ocast::BoundOpInstance bi{};
            bi.d_v            = dir.data();
            bi.d_tv           = tv.data();
            bi.d_gate_inhibit = ginh.data();
            bi.n_routes       = 2;
            bi.n_experts      = 2;
            bi.n_gates        = 2;
            std::vector<float> big_dir(3 * hn, 0.0f), big_tv(3 * hn, 0.0f);
            RadTensor ts[] = {
                make_t(h.data(), RAD_F32, 1, hn),
                make_t(big_dir.data(), RAD_F32, 3 * hn),
                make_t(&on_v, RAD_I32, 1),
                make_t(&sr_v, RAD_I32, 1),
                make_t(rmap_v, RAD_I32, 9),
                make_t(big_tv.data(), RAD_F32, 3 * hn),
                make_t(rg.data(), RAD_F32, 1, 3),
            };
            RadParam p_xe[] = { pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", 2), pi("n_experts", 3), pi("max_slots", ms), pi("n_gates", 2), pf("scale", 1.0), pf("tscale", 1.0) };
            RadParam p_ng[] = { pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", 2), pi("n_experts", 2), pi("max_slots", ms), pi("n_gates", 1), pf("scale", 1.0), pf("tscale", 1.0) };
            RadParam p_ok[] = { pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", 2), pi("n_experts", 2), pi("max_slots", ms), pi("n_gates", 2), pf("scale", 1.0), pf("tscale", 1.0) };
            RadArgs a{}; a.t = ts; a.n_t = 7; a.n_p = 9; a.instance = &bi;
            a.p = p_xe; CHECK(ocast_hc_cast_tgate_add_host(&a, nullptr) == RAD_E_SHAPE);
            a.p = p_ng; CHECK(ocast_hc_cast_tgate_add_host(&a, nullptr) == RAD_E_SHAPE);
            a.p = p_ok; CHECK(ocast_hc_cast_tgate_add_host(&a, nullptr) == RAD_OK);
        }
    }

    /* [#69 R4 P2] Non-RAD_F32 optional tensors in host kernels must return RAD_E_DTYPE. */
    {
        const int64_t n = 4, hc = 1, hn = 4;
        std::vector<float> h(hn, 0.5f), rtbl(14, 0.0f), dir(hn, 0.0f), tv(hn, 0.0f), rg(1, 0.0f);
        std::vector<uint16_t> bad_buf(32, 0);
        int32_t on_v = 1, sr_v = 0, rmap_v[3] = { 0, 0, 0 };

        /* cast_route: t[4..7] */
        for (int opt = 4; opt <= 7; ++opt) {
            RadTensor ts[8] = {
                make_t(h.data(), RAD_F32, 1, hn),
                make_t(rtbl.data(), RAD_F32, 14),
                make_t(&on_v, RAD_I32, 1),
                make_t(&sr_v, RAD_I32, 1),
                {}, {}, {}, {},
            };
            ts[opt] = make_t(bad_buf.data(), RAD_BF16, 16);
            RadParam p[] = { pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", 2), pi("max_slots", 1), pi("ood_rank", 1) };
            RadArgs a{}; a.t = ts; a.n_t = 8; a.p = p; a.n_p = 6;
            CHECK(ocast_hc_cast_route_host(&a, nullptr) == RAD_E_DTYPE);
        }

        /* cast_add: t[5..10] */
        for (int opt = 5; opt <= 10; ++opt) {
            RadTensor ts[11] = {
                make_t(h.data(), RAD_F32, 1, hn),
                make_t(dir.data(), RAD_F32, hn),
                make_t(&on_v, RAD_I32, 1),
                make_t(&sr_v, RAD_I32, 1),
                make_t(rmap_v, RAD_I32, 3),
                {}, {}, {}, {}, {}, {},
            };
            ts[opt] = make_t(bad_buf.data(), RAD_BF16, 16);
            RadParam p[] = { pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", 1), pi("n_experts", 1), pi("max_slots", 1), pi("lr_rank", 1) };
            RadArgs a{}; a.t = ts; a.n_t = 11; a.p = p; a.n_p = 7;
            CHECK(ocast_hc_cast_add_host(&a, nullptr) == RAD_E_DTYPE);
        }

        /* cast_tgate_add: t[7..15] */
        for (int opt = 7; opt <= 15; ++opt) {
            RadTensor ts[16] = {
                make_t(h.data(), RAD_F32, 1, hn),
                make_t(dir.data(), RAD_F32, hn),
                make_t(&on_v, RAD_I32, 1),
                make_t(&sr_v, RAD_I32, 1),
                make_t(rmap_v, RAD_I32, 3),
                make_t(tv.data(), RAD_F32, hn),
                make_t(rg.data(), RAD_F32, 1, 1),
                {}, {}, {}, {}, {}, {}, {}, {}, {},
            };
            ts[opt] = make_t(bad_buf.data(), RAD_BF16, 16);
            RadParam p[] = { pi("M", 1), pi("n", n), pi("hc", hc), pi("n_routes", 1), pi("n_experts", 1), pi("max_slots", 1), pi("n_gates", 1), pi("lr_rank", 1) };
            RadArgs a{}; a.t = ts; a.n_t = 16; a.p = p; a.n_p = 8;
            CHECK(ocast_hc_cast_tgate_add_host(&a, nullptr) == RAD_E_DTYPE);
        }
    }

    /* [#70 R4 P2] Out-of-range finite JSON numbers in parse_policy_json() must fail cleanly (no UB). */
    {
        const char* bad_policies[] = {
            R"({"mode":"cast","hc":1e30})",
            R"({"mode":"cast","layer_range":[1e20,2]})",
            R"({"mode":"cast","cast":{"router_layer":1e30}})",
            R"({"mode":"cast","cast":{"n_routes":1e30}})",
            R"({"mode":"cast","cast":{"route_map":[[1e30,0,0]]}})",
            R"({"mode":"cast","cast":{"think_exit":{"min_think_tokens":1e30}}})",
            R"({"mode":"cast","cast":{"ml_router":{"ctx_samples":1e30}}})",
            R"({"mode":"cast","multi_stream_ttc":{"n_streams":1e30}})",
            R"({"mode":"cast","token_gates":{"k_protos":1e30}})",
            R"({"mode":"cast","token_gates":{"gates":[{"name":"g0","phase_mask":-1e30}]}})",
            R"({"mode":"cast","profiles":{"fast":{"think_exit":{"max_think_tokens":1e30}}}})",
        };
        for (const char* pol : bad_policies) {
            const auto bytes = build_ocast(pol, {
                { "router.mu", { { 1u, 4u }, std::vector<float>(4, 0.0f) } },
            });
            ocast::BundleFile bf;
            std::string err;
            CHECK(ocast::parse_bytes(bytes, "r4_oob_json.ocast", &bf, &err) != 0);
        }
    }

    /* [#71 R4 P2] tgate_eval must validate gcfg numel whenever !(bi && bi->d_gcfg), even if bi->d_gtbl != nullptr. */
    {
        const int64_t n = 4, hc = 1, hn = 4, G = 2, K = 1;
        std::vector<float> h(hn, 0.5f);
        std::vector<float> gtbl((1 + K) * G * hn, 0.0f);
        std::vector<float> short_gcfg(3, 0.0f); /* needs G*5 = 10 */
        std::vector<float> good_gcfg(G * 5, 0.0f);
        std::vector<float> rg(G, 0.0f);
        int32_t on_v = 1;
        ocast::BoundOpInstance bi{};
        bi.d_gtbl   = gtbl.data();
        bi.d_gcfg   = nullptr;
        bi.n_gates  = (int32_t)G;
        bi.k_protos = (int32_t)K;

        RadTensor ts[] = {
            make_t(h.data(), RAD_F32, 1, hn),
            make_t(gtbl.data(), RAD_F32, (int64_t)gtbl.size()),
            make_t(short_gcfg.data(), RAD_F32, (int64_t)short_gcfg.size()),
            make_t(&on_v, RAD_I32, 1),
            make_t(rg.data(), RAD_F32, 1, G),
        };
        RadParam p[] = { pi("M", 1), pi("n", n), pi("hc", hc), pi("n_gates", G) };
        RadArgs a{}; a.t = ts; a.n_t = 5; a.p = p; a.n_p = 4; a.instance = &bi;
        CHECK(ocast_hc_token_gate_eval_host(&a, nullptr) == RAD_E_SHAPE);

        ts[2] = make_t(good_gcfg.data(), RAD_F32, (int64_t)good_gcfg.size());
        CHECK(ocast_hc_token_gate_eval_host(&a, nullptr) == RAD_OK);

        /* Verify malformed tgate.mu / tgate.c_mp bundle exposes mismatched numel. */
        const std::string pol = R"({
            "mode":"cast","hc":1,
            "token_gates":{"k_protos":2,"gates":[{"name":"g0"},{"name":"g1"}]}
        })";
        const auto bytes = build_ocast(pol, {
            { "tgate.mu",   { { 3u }, std::vector<float>(3, 0.0f) } },  /* expects 8 or 4 */
            { "tgate.c_mp", { { 5u }, std::vector<float>(5, 0.0f) } },  /* expects 16 */
        });
        ocast::BundleFile bf;
        std::string err;
        CHECK(ocast::parse_bytes(bytes, "r4_bad_tgate.ocast", &bf, &err) == 0);
        CHECK(bf.find("tgate.mu")->numel() != 8ull && bf.find("tgate.mu")->numel() != 4ull);
        CHECK(bf.find("tgate.c_mp")->numel() != 16ull);
    }
}

static void test_round5_audit_fixes() {
    /* [R5 P2 #1] Overflow-checked int64_t tensor-size guards in host launchers. */
    {
        /* pid_state: max_slots * n_gates * pid_hist * 2 overflows int64_t (wraps to 0). */
        std::vector<float> rg(8, 0.0f);
        std::vector<float> pcfg(8 * 5, 0.0f);
        std::vector<float> gcfg(8 * 5, 0.0f);
        int32_t on_v = 1;
        int32_t cu_v[2] = { 0, 1 };
        float pst = 0.0f;
        RadTensor ts[] = {
            make_t(rg.data(), RAD_F32, 1, 8),
            make_t(pcfg.data(), RAD_F32, 8, 5),
            make_t(gcfg.data(), RAD_F32, 8, 5),
            make_t(&on_v, RAD_I32, 1),
            make_t(cu_v, RAD_I32, 2),
            RadTensor{},
            make_t(&pst, RAD_F32, 1),
        };
        RadParam p[] = {
            pi("n_gates", 8),
            pi("max_slots", (1LL << 30)),
            pi("pid_hist", (1LL << 30)),
        };
        RadArgs a{}; a.t = ts; a.n_t = 7; a.p = p; a.n_p = 3;
        CHECK(ocast_hc_token_gate_pid_host(&a, nullptr) == RAD_E_SHAPE);
    }
    {
        /* ood_basis: ood_rank * hn overflows int64_t (wraps to 0). */
        const int64_t n = 4, hc = 4, hn = 16, R = 1;
        std::vector<float> h(hn, 0.0f);
        std::vector<float> rtbl((1 + R) * hn + R, 0.0f);
        int32_t on_v = 1, sr_v = 0;
        float ob_v = 0.0f;
        RadTensor ts[] = {
            make_t(h.data(), RAD_F32, 1, hn),
            make_t(rtbl.data(), RAD_F32, (int64_t)rtbl.size()),
            make_t(&on_v, RAD_I32, 1),
            make_t(&sr_v, RAD_I32, 1),
            make_t(&ob_v, RAD_F32, 1),
        };
        RadParam p[] = {
            pi("n", n),
            pi("hc", hc),
            pi("n_routes", R),
            pi("max_slots", 1),
            pi("ood_rank", (1LL << 60)),
        };
        RadArgs a{}; a.t = ts; a.n_t = 5; a.p = p; a.n_p = 5;
        CHECK(ocast_hc_cast_route_host(&a, nullptr) == RAD_E_SHAPE);

        /* hn = hc * n overflow check. */
        RadParam p_hn[] = {
            pi("n", 16),
            pi("hc", (1LL << 60)),
            pi("n_routes", R),
            pi("max_slots", 1),
        };
        a.n_t = 4; a.p = p_hn; a.n_p = 4;
        CHECK(ocast_hc_cast_route_host(&a, nullptr) == RAD_E_SHAPE);
    }

    /* [R5 P2 #3] layer_range bounds [0, 1024] with lo <= hi in ocast_loader.cpp. */
    {
        const char* bad_lr_policies[] = {
            R"({"mode":"cast","layer_range":[0,2147483647]})",
            R"({"mode":"cast","layer_range":[0,1025]})",
            R"({"mode":"cast","layer_range":[-1,5]})",
            R"({"mode":"cast","layer_range":[10,5]})",
            R"({"mode":"cast","token_gates":{"layer_range":[0,2147483647]}})",
            R"({"mode":"cast","token_gates":{"layer_range":[5,2]}})",
            R"({"mode":"cast","token_gates":{"layer_range":[0,"bad"]}})",
            R"({"mode":"cast","token_gates":{"gates":[{"name":"g0","layer_range":[0,2147483647]}]}})",
            R"({"mode":"cast","token_gates":{"gates":[{"name":"g0","layer_range":[-1,0]}]}})",
            R"({"mode":"cast","token_gates":{"gates":[{"name":"g0","layer_range":[4,3]}]}})",
            R"({"mode":"cast","token_gates":{"gates":[{"name":"g0","layer_range":[0,null]}]}})",
        };
        for (const char* pol : bad_lr_policies) {
            const auto bytes = build_ocast(pol, {
                { "router.mu", { { 1u, 4u }, std::vector<float>(4, 0.0f) } },
            });
            ocast::BundleFile bf;
            std::string err;
            CHECK(ocast::parse_bytes(bytes, "r5_bad_lr.ocast", &bf, &err) != 0);
        }

        /* Boundary [0, 1024] must succeed. */
        const auto ok_bytes = build_ocast(
            R"({"mode":"cast","hc":1,"layer_range":[0,1024]})", {
                { "router.mu", { { 1u, 4u }, std::vector<float>(4, 0.0f) } },
            });
        ocast::BundleFile ok_bf;
        std::string err;
        CHECK(ocast::parse_bytes(ok_bytes, "r5_ok_lr.ocast", &ok_bf, &err) == 0);
        CHECK(ok_bf.policy.layer_first == 0 && ok_bf.policy.layer_last == 1024);

        /* Direct BundlePolicy with extreme bounds must not hang or overflow scheduled_layers_for_op. */
        ocast::BundlePolicy bp;
        bp.n_routes = 1;
        bp.n_experts = 1;
        bp.layer_first = 0;
        bp.layer_last = std::numeric_limits<int32_t>::max();
        const auto layers = bp.scheduled_layers_for_op(1);
        CHECK(layers.size() == 1025u);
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
    test_v63_plugin_options_abi();
    test_v63_think_exit_by_route_and_judge_pin();
    test_v63_ttc_helpers_and_gateway_e2e();
    test_v631_v3_derived_hc_inference();
    test_v64_deterministic_layer_stride_table();
    test_v64_mode5_fp64_subspace_project();
    test_v64_split_layer_dual_probe_cond_latch();
    test_v64_rollback_exact_ema_and_hysteresis();
    test_v64_dual_think_router_guards_and_gate_inhibition();
    test_v65_multiview_mlp_router_soft_blend_and_difficulty_head();
    test_v651_dual_depth_early_layer_router_probe();
    test_v70_ocrv_protocol_and_live_gateway_e2e();
    test_v71_deepconf_and_struct_guard();
    test_round1_audit_fixes();
    test_round2_audit_fixes();
    test_round3_audit_fixes();
    test_round4_audit_fixes();
    test_round5_audit_fixes();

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
