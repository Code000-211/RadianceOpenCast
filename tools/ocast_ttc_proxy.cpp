/* ocast_ttc_proxy.cpp -- Standalone OpenCAST v7.0 Gateway sidecar for Radiance.
 * Supports BOTH:
 *   1. OpenCAST v7.0 Live Mode (`--live-ctrl <live_ctrl.bin>`): Protocol v4 per-request GPU
 *      isolation (`RequestPolicyQueue[16]`), Creative Stock-Bypass, Unlimited 40k..72k ramps,
 *      Cost-Aware DEER+EAT early exit, s1 Budget Forcing, and 15s SSE keepalives.
 *   2. Classic Multi-Stream TTC Mode (`--bundle <file.ocast>`): v6.x DeepConf W=2048 + Judge.
 */
#include "ocast_format.h"
#include "ocast_ttc_gateway.h"
#include "ocast_v7_gateway.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

namespace {

std::atomic<bool> g_quit{ false };

void on_signal(int) {
    g_quit.store(true, std::memory_order_release);
}

void print_usage(const char* prog) {
    std::fprintf(stdout,
                 "Usage:\n"
                 "  %s --live-ctrl <live_ctrl.bin> [--listen [host:]port] [--backend [host:]port] [v7 options]\n"
                 "  %s --bundle <file.ocast>       [--listen [host:]port] [--backend [host:]port]\n\n"
                 "Zero-dependency C++17 OpenCAST v7.0 Gateway for Radiance.\n"
                 "Options:\n"
                 "  -c, --live-ctrl <path>      Protocol v4 32 KB live_ctrl.bin (enables v7 System-1 mode)\n"
                 "      --live-telem <path>     Protocol v4 32 KB live_telem.bin (for p_last DeerRouter lookup)\n"
                 "      --deer-router <path>    JSON weights for p_last-guided dynamic DEER routing\n"
                 "      --preserve-base-policy  Keep live_ctrl.bin policy[0] & master flag without keyword overrides\n"
                 "      --tool-ttc              Enable tool-safe s1 & DEER+EAT on tool-calling requests (buffers SSE)\n"
                 "      --v7-proxy-only         Enable v7 DEER+EAT / s1 mode without live_ctrl.bin IPC\n"
                 "  -m, --model     <name>      Default model name for /v1/models (v7 mode)\n"
                 "      --no-deer               Disable Cost-Aware DEER+EAT early exit (v7 mode)\n"
                 "      --deer-probe-max-tokens <n>  Max tokens for DEER probe pass (default: 1024)\n"
                 "      --deer-min-think <n>    Min thinking tokens before DEER triggers (default: 6000)\n"
                 "      --no-s1                 Disable s1 Budget Forcing on capped requests (v7 mode)\n"
                 "      --s1-min-answer <n>     Min answer reserve tokens for s1 wrap-up (default: 2048)\n"
                 "      --no-deepconf           Disable DeepConf 1x rewind on reasoning collapse (v7 mode)\n"
                 "      --deepconf-thr <f>      DeepConf window mean logprob threshold (default: -1.15)\n"
                 "      --no-struct-guard       Disable deterministic Structural Guard repair (v7 mode)\n"
                 "      --no-creative-bypass    Disable Creative Stock-Bypass (v7 mode)\n"
                 "  -b, --bundle    <path>      Classic .ocast bundle (or $OPENCAST_BUNDLE)\n"
                 "  -l, --listen    <[host:]p>  Listen endpoint (default: 127.0.0.1:8200 v7 / :8081 classic)\n"
                 "  -u, --backend   <[host:]p>  Radiance HTTP backend (default: 127.0.0.1:8098 v7 / :8080 classic)\n"
                 "  -h, --help                  Show this help message and exit\n",
                 prog, prog);
}

}  /* namespace */

int main(int argc, char** argv) {
#ifdef SIGPIPE
    std::signal(SIGPIPE, SIG_IGN);
#endif
    std::string bundle_path;
    std::string live_ctrl_path;
    std::string live_telem_path;
    std::string deer_router_path;
    bool explicit_bundle = false;
    bool explicit_live_ctrl = false;
    bool v7_proxy_only = false;
    bool preserve_base_policy = false;
    bool tool_ttc_on = false;
    bool deer_on = true, s1_on = true, creative_bypass_on = true;
    bool deepconf_on = true, struct_guard_on = true;
    int deer_probe_max_tokens = 1024;
    int deer_min_think = 6000;
    int s1_min_answer = 2048;
    double deepconf_thr = -1.15;
    std::string model_name = "nemochonk-nano-95b-v1-next";
    if (const char* env_b = std::getenv("OPENCAST_BUNDLE"); env_b && *env_b) {
        bundle_path = env_b;
    }
    if (const char* env_c = std::getenv("OPENCAST_LIVE_CTRL"); env_c && *env_c) {
        live_ctrl_path = env_c;
    }
    std::string listen_spec;
    std::string backend_spec;
    if (const char* env_p = std::getenv("OPENCAST_TTC_PORT"); env_p && *env_p) {
        listen_spec = std::string("127.0.0.1:") + env_p;
    }
    if (const char* env_u = std::getenv("OPENCAST_BACKEND"); env_u && *env_u) {
        backend_spec = env_u;
    }

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (std::strcmp(a, "-h") == 0 || std::strcmp(a, "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        }
        if ((std::strcmp(a, "-c") == 0 || std::strcmp(a, "--live-ctrl") == 0) && i + 1 < argc) {
            live_ctrl_path = argv[++i];
            explicit_live_ctrl = true;
            continue;
        }
        if (std::strcmp(a, "--live-telem") == 0 && i + 1 < argc) {
            live_telem_path = argv[++i];
            continue;
        }
        if (std::strcmp(a, "--deer-router") == 0 && i + 1 < argc) {
            deer_router_path = argv[++i];
            continue;
        }
        if (std::strcmp(a, "--preserve-base-policy") == 0) {
            preserve_base_policy = true;
            continue;
        }
        if (std::strcmp(a, "--tool-ttc") == 0) {
            tool_ttc_on = true;
            continue;
        }
        if (std::strcmp(a, "--v7-proxy-only") == 0) {
            v7_proxy_only = true;
            continue;
        }
        if ((std::strcmp(a, "-m") == 0 || std::strcmp(a, "--model") == 0) && i + 1 < argc) {
            model_name = argv[++i];
            continue;
        }
        if (std::strcmp(a, "--no-deer") == 0) { deer_on = false; continue; }
        if (std::strcmp(a, "--deer-probe-max-tokens") == 0 && i + 1 < argc) {
            const char* vs = argv[++i];
            char* endp = nullptr;
            errno = 0;
            long v = std::strtol(vs, &endp, 10);
            if (errno != 0 || !endp || endp == vs || *endp != '\0' || v <= 0 || v > 65536) {
                std::fprintf(stderr, "ocast-ttc-proxy: invalid --deer-probe-max-tokens value '%s' (expected 1..65536)\n", vs);
                return 2;
            }
            deer_probe_max_tokens = static_cast<int>(v);
            continue;
        }
        if (std::strcmp(a, "--deer-min-think") == 0 && i + 1 < argc) {
            const char* vs = argv[++i];
            char* endp = nullptr;
            errno = 0;
            long v = std::strtol(vs, &endp, 10);
            if (errno != 0 || !endp || endp == vs || *endp != '\0' || v < 0 || v > 1000000) {
                std::fprintf(stderr, "ocast-ttc-proxy: invalid --deer-min-think value '%s' (expected >= 0)\n", vs);
                return 2;
            }
            deer_min_think = static_cast<int>(v);
            continue;
        }
        if (std::strcmp(a, "--no-s1") == 0) { s1_on = false; continue; }
        if (std::strcmp(a, "--s1-min-answer") == 0 && i + 1 < argc) {
            const char* vs = argv[++i];
            char* endp = nullptr;
            errno = 0;
            long v = std::strtol(vs, &endp, 10);
            if (errno != 0 || !endp || endp == vs || *endp != '\0' || v < 256 || v > 32768) {
                std::fprintf(stderr, "ocast-ttc-proxy: invalid --s1-min-answer value '%s' (expected 256..32768)\n", vs);
                return 2;
            }
            s1_min_answer = static_cast<int>(v);
            continue;
        }
        if (std::strcmp(a, "--no-deepconf") == 0) { deepconf_on = false; continue; }
        if (std::strcmp(a, "--deepconf-thr") == 0 && i + 1 < argc) {
            const char* vs = argv[++i];
            char* endp = nullptr;
            errno = 0;
            double v = std::strtod(vs, &endp);
            if (errno == ERANGE || !endp || endp == vs || *endp != '\0' || !std::isfinite(v) || v >= 0.0) {
                std::fprintf(stderr, "ocast-ttc-proxy: invalid --deepconf-thr value '%s' (expected finite < 0.0)\n", vs);
                return 2;
            }
            deepconf_thr = v;
            continue;
        }
        if (std::strcmp(a, "--no-struct-guard") == 0) { struct_guard_on = false; continue; }
        if (std::strcmp(a, "--no-creative-bypass") == 0) { creative_bypass_on = false; continue; }
        if ((std::strcmp(a, "-b") == 0 || std::strcmp(a, "--bundle") == 0) && i + 1 < argc) {
            bundle_path = argv[++i];
            explicit_bundle = true;
            continue;
        }
        if ((std::strcmp(a, "-l") == 0 || std::strcmp(a, "--listen") == 0) && i + 1 < argc) {
            listen_spec = argv[++i];
            continue;
        }
        if ((std::strcmp(a, "-u") == 0 || std::strcmp(a, "--backend") == 0) && i + 1 < argc) {
            backend_spec = argv[++i];
            continue;
        }
        std::fprintf(stderr, "ocast-ttc-proxy: unknown or incomplete argument '%s'\n", a);
        print_usage(argv[0]);
        return 2;
    }

    if (explicit_bundle && (explicit_live_ctrl || v7_proxy_only)) {
        std::fprintf(stderr, "ocast-ttc-proxy: --bundle cannot be combined with --live-ctrl or --v7-proxy-only\n");
        return 2;
    }
    if (v7_proxy_only) {
        /* Explicit --v7-proxy-only must NEVER touch OPENCAST_LIVE_CTRL from the environment. */
        live_ctrl_path.clear();
    } else if (explicit_bundle) {
        /* Explicit --bundle takes precedence over env OPENCAST_LIVE_CTRL. */
        live_ctrl_path.clear();
    }

    if (!live_ctrl_path.empty() || v7_proxy_only) {
        if (listen_spec.empty())  listen_spec  = "127.0.0.1:8200";
        if (backend_spec.empty()) backend_spec = "127.0.0.1:8098";
        ocast::v7::V7GatewayConfig cfg;
        cfg.live_ctrl_path        = live_ctrl_path;
        cfg.live_telem_path       = live_telem_path;
        cfg.deer_router_path      = deer_router_path;
        cfg.preserve_base_policy  = preserve_base_policy;
        cfg.tool_ttc_enabled      = tool_ttc_on;
        if (!deer_router_path.empty()) {
            std::string derr;
            if (!ocast::v7::load_deer_router_json(deer_router_path, &cfg.deer_router, &derr)) {
                std::fprintf(stderr, "ocast-ttc-proxy: failed loading --deer-router: %s\n", derr.c_str());
                return 2;
            }
        }
        cfg.default_model         = model_name;
        cfg.deer_early_exit       = deer_on;
        cfg.cost_aware_deer_eat   = deer_on;
        cfg.deer_probe_max_tokens = deer_probe_max_tokens;
        cfg.deer_min_think_tok    = deer_min_think;
        cfg.s1_budget_forcing     = s1_on;
        cfg.s1_min_answer_tokens  = s1_min_answer;
        cfg.deepconf_backtrack    = deepconf_on;
        cfg.deepconf_conf_thr     = deepconf_thr;
        cfg.struct_guard          = struct_guard_on;
        cfg.creative_stock_bypass = creative_bypass_on;
        if (!ocast::parse_host_port_endpoint(listen_spec, "127.0.0.1", &cfg.listen_host, &cfg.listen_port)) {
            std::fprintf(stderr, "ocast-ttc-proxy: invalid --listen endpoint '%s'\n", listen_spec.c_str());
            return 2;
        }
        if (!ocast::parse_host_port_endpoint(backend_spec, "127.0.0.1", &cfg.backend_host, &cfg.backend_port)) {
            std::fprintf(stderr, "ocast-ttc-proxy: invalid --backend endpoint '%s'\n", backend_spec.c_str());
            return 2;
        }
        ocast::v7::V7LiveGateway gw;
        std::string err;
        if (!gw.start(cfg, &err)) {
            std::fprintf(stderr, "ocast-ttc-proxy (v7): failed to start gateway: %s\n", err.c_str());
            return 1;
        }
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);
        std::fprintf(stderr,
                     "ocast-ttc-proxy v7.0: listening on http://%s:%d/v1 -> backend http://%s:%d "
                     "(live_ctrl=%s, deer_eat=%d[min=%d,probe_mt=%d], s1=%d[min_ans=%d], tool_ttc=%d, deepconf=%d[thr=%.2f], struct_guard=%d, creative_bypass=%d)\n",
                     cfg.listen_host.c_str(), gw.bound_port(),
                     cfg.backend_host.c_str(), cfg.backend_port,
                     live_ctrl_path.empty() ? "<proxy-only>" : live_ctrl_path.c_str(),
                     (int)cfg.deer_early_exit, cfg.deer_min_think_tok, cfg.deer_probe_max_tokens,
                     (int)cfg.s1_budget_forcing, cfg.s1_min_answer_tokens,
                     (int)cfg.tool_ttc_enabled,
                     (int)cfg.deepconf_backtrack, cfg.deepconf_conf_thr,
                     (int)cfg.struct_guard, (int)cfg.creative_stock_bypass);
        while (!g_quit.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
        }
        std::fprintf(stderr, "ocast-ttc-proxy v7.0: shutting down...\n");
        gw.stop();
        return 0;
    }

    if (listen_spec.empty())  listen_spec  = "127.0.0.1:8081";
    if (backend_spec.empty()) backend_spec = "127.0.0.1:8080";

    if (bundle_path.empty()) {
        std::fprintf(stderr, "ocast-ttc-proxy: --live-ctrl <live_ctrl.bin> OR --bundle <file.ocast> is required\n");
        return 2;
    }

    ocast::BundleFile bf;
    std::string err;
    if (ocast::load_file(bundle_path, &bf, &err) != 0) {
        std::fprintf(stderr, "ocast-ttc-proxy: failed to load '%s': %s\n",
                     bundle_path.c_str(), err.c_str());
        return 1;
    }

    ocast::TtcGatewayConfig cfg;
    cfg.in_process_telemetry = false;
    if (!ocast::parse_host_port_endpoint(listen_spec, "127.0.0.1", &cfg.listen_host, &cfg.listen_port)) {
        std::fprintf(stderr, "ocast-ttc-proxy: invalid --listen endpoint '%s'\n", listen_spec.c_str());
        return 2;
    }
    if (!ocast::parse_host_port_endpoint(backend_spec, "127.0.0.1", &cfg.backend_host, &cfg.backend_port)) {
        std::fprintf(stderr, "ocast-ttc-proxy: invalid --backend endpoint '%s'\n", backend_spec.c_str());
        return 2;
    }

    ocast::TtcGateway gw;
    if (!gw.start(cfg, bf.policy, &err)) {
        std::fprintf(stderr, "ocast-ttc-proxy: failed to start gateway: %s\n", err.c_str());
        return 1;
    }

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::fprintf(stderr,
                 "ocast-ttc-proxy: listening on http://%s:%d -> backend http://%s:%d "
                 "(bundle=%s, ttc_enabled=%d, n_streams=%d, mode=%s)\n",
                 cfg.listen_host.c_str(), gw.bound_port(),
                 cfg.backend_host.c_str(), cfg.backend_port,
                 bundle_path.c_str(),
                 (int)bf.policy.multi_stream_ttc.enabled,
                 (int)bf.policy.multi_stream_ttc.n_streams,
                 bf.policy.multi_stream_ttc.mode.c_str());

    while (!g_quit.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
    }

    std::fprintf(stderr, "ocast-ttc-proxy: shutting down...\n");
    gw.stop();
    return 0;
}
