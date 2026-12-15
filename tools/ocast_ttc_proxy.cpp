/* ocast_ttc_proxy.cpp -- Standalone Multi-Stream TTC Gateway sidecar for Stock Radiance. */
#include "ocast_format.h"
#include "ocast_ttc_gateway.h"

#include <atomic>
#include <chrono>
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
                 "Usage: %s --bundle <file.ocast> [--listen [host:]port] [--backend [host:]port]\n\n"
                 "Out-of-tree OpenCAST v6.3 Multi-Stream TTC Gateway for Stock Radiance.\n"
                 "Options:\n"
                 "  -b, --bundle  <path>        Path to .ocast bundle (or $OPENCAST_BUNDLE)\n"
                 "  -l, --listen  <[host:]port> Listen endpoint (default: 127.0.0.1:8081)\n"
                 "  -u, --backend <[host:]port> Radiance HTTP backend (default: 127.0.0.1:8080)\n"
                 "  -h, --help                  Show this help message and exit\n",
                 prog);
}

}  /* namespace */

int main(int argc, char** argv) {
    std::string bundle_path;
    if (const char* env_b = std::getenv("OPENCAST_BUNDLE"); env_b && *env_b) {
        bundle_path = env_b;
    }
    std::string listen_spec  = "127.0.0.1:8081";
    std::string backend_spec = "127.0.0.1:8080";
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
        if ((std::strcmp(a, "-b") == 0 || std::strcmp(a, "--bundle") == 0) && i + 1 < argc) {
            bundle_path = argv[++i];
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

    if (bundle_path.empty()) {
        std::fprintf(stderr, "ocast-ttc-proxy: --bundle <file.ocast> (or $OPENCAST_BUNDLE) is required\n");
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
