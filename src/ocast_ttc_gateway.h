/* ocast_ttc_gateway.h -- Zero-dependency C++17 Multi-Stream TTC Gateway (embedded inside
 * `opencast.so` via Radiance `plugin-options:` or standalone `ocast-ttc-proxy` binary).
 *
 * Implements 100% out-of-tree OpenCAST v6.3 Multi-Stream Test-Time Compute against unmodified
 * Stock Radiance 2.7.0 - 2.9.0+:
 *   - Stream 0 live Layer-15 route telemetry latch (zero-sync mapped ring in embedded mode,
 *     with lexical domain classifier fallback in standalone out-of-process mode)
 *   - 0% overhead single-stream SSE / JSON pass-through on light & non-TTC routes
 *   - Adaptive late-forking (`trigger_think_tokens` / `math_trigger_think_tokens`)
 *   - Parallel N-stream sibling fan-out on Radiance's shared KV prefix cache (`diverse_branches`)
 *   - Python syntax sanity filtering + DeepConf `W=2048` lowest-group confidence ranking & pruning
 *   - Canonical `\boxed{}` / MC / AST-normalized unanimous & DeepConf-weighted majority fast-exit
 *   - Focused Differential Judge (4th stream) with TP-safe kernel-level `JudgePinTicket`
 *     (`pin_parent_route` + `phase == 4` answer-steering skip) and truncation fallback
 */
#pragma once

#include "ocast_format.h"
#include "ocast_telemetry.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ocast {

/* Pure C++ TTC helpers (DeepConf W=2048, fenced code extraction, canonicalization, Python syntax). */
double      ttc_deepconf_lowest_group(const double* token_conf, size_t n, size_t window = 2048);
void        ttc_extract_token_conf_from_sse(const std::string& sse_json, std::vector<double>* out_conf);
bool        ttc_text_closed_think(const std::string& text);
bool        ttc_text_truncated_in_think(const std::string& text);
std::string ttc_extract_final_answer_text(const std::string& text);
std::string ttc_extract_last_fenced_code(const std::string& s);
std::string ttc_canonicalize_answer(const std::string& ans, const std::string& route_name);
bool        ttc_python_code_syntax_sane(const std::string& code);
std::string ttc_classify_route_fallback(const std::string& prompt_text, const BundlePolicy& pol);

/* Inspect an OpenAI chat/completions JSON request body and return its OCAST_GUARD_* bitmask
 * (HAS_TOOLS, HAS_GRAMMAR, 4-bit turn context: TURN_MULTI, TURN_TOOL_RESULT, TURN_TOOL_ERROR,
 * TURN_BOUNDARY, plus optional FORCE_CLOSE_HINT). */
uint32_t    extract_request_guard_flags_json(const std::string& json_body);

struct TtcGatewayConfig {
    std::string listen_host          = "127.0.0.1";
    int         listen_port          = 0;           /* 0 = ephemeral OS port (query bound_port()) */
    std::string backend_host         = "127.0.0.1";
    int         backend_port         = 8080;
    bool        in_process_telemetry = true;        /* true inside opencast.so, false in sidecar */
    int         upstream_timeout_sec = 1800;        /* idle timeout for backend HTTP/SSE streams (0 = unlimited) */
};

struct TtcGatewayStats {
    uint64_t requests_total          = 0;
    uint64_t passthrough_total       = 0;
    uint64_t ttc_probed              = 0;
    uint64_t ttc_fast_exit_light     = 0;
    uint64_t ttc_fast_exit_late_fork = 0;
    uint64_t ttc_fast_exit_consensus = 0;
    uint64_t ttc_synthesized         = 0;
    uint64_t judge_pins_armed        = 0;
};

class TtcGateway {
public:
    TtcGateway();
    ~TtcGateway();

    TtcGateway(const TtcGateway&)            = delete;
    TtcGateway& operator=(const TtcGateway&) = delete;

    bool            start(const TtcGatewayConfig& cfg, const BundlePolicy& policy, std::string* err);
    void            stop();
    bool            running() const;
    int             bound_port() const;
    TtcGatewayStats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/* Parse "host:port", "http://host:port", or ":port" into (host, port). Returns true on success. */
bool parse_host_port_endpoint(const std::string& spec, const std::string& default_host,
                              std::string* out_host, int* out_port);

}  /* namespace ocast */
