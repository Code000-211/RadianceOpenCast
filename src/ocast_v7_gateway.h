/* ocast_v7_gateway.h -- Zero-dependency C++17 OpenCAST v7.0 System-1 Live Gateway.
 *
 * Drop-in OpenAI-compatible HTTP/SSE proxy (`POST /v1/chat/completions`, `GET /v1/models`,
 * `GET /health`) paired with `opencast_tap.so` (Protocol v4 `LiveCtrlBlock` + `.ocrv`):
 *   - Atomic per-request `RequestPolicyQueue[16]` GPU isolation via `live_ctrl.bin`
 *   - Creative Stock-Bypass (pins `master_enable=OFF` on creative prose/poems/acrostics)
 *   - Unlimited (`--no-cap`) brake & decay ramp scaling (`40k..72k`, `cap_decay 120k..160k`)
 *   - Native C++ Cost-Aware DEER+EAT early exit (arXiv:2504.15895 + 2604.00018 + 2606.30852)
 *   - Native C++ s1 Budget Forcing (arXiv:2501.19393) when a tight `max_tokens` cap is set
 *   - 15-second SSE keepalives (`: keepalive`) preventing client timeouts on long traces
 */
#pragma once

#include "ocrv_protocol.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ocast {
namespace v7 {

struct TokenLogprobInfo {
    double              logprob = 0.0;
    std::vector<double> top_logprobs;
};

struct V7GatewayConfig {
    std::string listen_host           = "127.0.0.1";
    int         listen_port           = 8200;
    std::string backend_host          = "127.0.0.1";
    int         backend_port          = 8098;
    std::string live_ctrl_path;               /* Path to 32 KB `live_ctrl.bin` (optional if proxy-only) */
    std::string default_model         = "nemochonk-nano-95b-v1-next";

    bool        creative_stock_bypass = true;
    bool        allow_alpha_head      = true;
    bool        deer_early_exit       = true;
    bool        cost_aware_deer_eat   = true;
    int         deer_min_think_tok    = 6000;
    int         deer_probe_max_tokens = 1024;
    double      deer_conf_thr         = -0.18;
    double      deer_eat_max_entropy  = 0.12;
    int         deer_max_probes       = 2;

    bool        s1_budget_forcing      = true;
    double      s1_think_cap_ratio     = 0.84;
    int         s1_min_answer_tokens   = 2048;

    bool        deepconf_backtrack     = true;
    int         deepconf_window        = 64;
    int         deepconf_min_think_tok = 2200;
    int         deepconf_max_think_tok = 10500;
    double      deepconf_conf_thr      = -1.15;
    int         deepconf_streak        = 3;
    int         deepconf_max_rewinds   = 1;

    bool        struct_guard             = true;
    int         struct_guard_max_repairs = 1;

    int         top_logprobs           = 5;
    int         sse_keepalive_sec      = 15;
    int         client_header_timeout_sec = 30;
    int         upstream_timeout_sec   = 1800;
};

struct DeepConfConfig {
    int    window        = 64;
    int    stride        = 0; /* 0 = tumbling (stride == window); 0 < stride < window = overlapping sliding window */
    int    min_think_tok = 2200;
    int    max_think_tok = 10500;
    double conf_thr      = -1.15;
    int    streak        = 3;
};

/* Pure, unit-testable windowed DeepConf confidence tracker (arXiv:2508.15260). */
class DeepConfTracker {
public:
    explicit DeepConfTracker(const DeepConfConfig& cfg = {});

    /* Feed logprobs from a reasoning chunk. Returns true iff collapse trigger fires.
     * `reasoning_len_after`: byte length of current pass reasoning after appending this chunk.
     * `total_think_tok`: cumulative thinking token estimate (prior passes + current pass).
     * `max_abort_tok`: optional upper token bound to preserve continuation budget (<0 disables). */
    bool feed(const std::vector<TokenLogprobInfo>& lps,
              size_t reasoning_len_after,
              int total_think_tok,
              int max_abort_tok = -1);

    bool   triggered() const { return triggered_; }
    bool   has_safe() const { return has_safe_; }
    size_t safe_reasoning_len() const { return safe_reasoning_len_; }
    int    bad_streak() const { return bad_streak_; }
    size_t pending_window_size() const { return win_lps_.size(); }

private:
    DeepConfConfig      cfg_;
    std::vector<double> win_lps_;
    size_t              new_since_eval_     = 0;
    int                 bad_streak_         = 0;
    bool                has_safe_           = false;
    size_t              safe_reasoning_len_ = 0;
    bool                triggered_          = false;
};

/* Rolling boundary filter for assistant reasoning_content prefill continuations.
 * Tracks `in_think` across arbitrary SSE chunk boundaries until the FIRST `[/think]` or `</think>`
 * (case-insensitive). Pre-close bytes route to `reasoning_part`; post-close bytes to `content_part`. */
struct ThinkCloseSplit {
    std::string reasoning_part;
    std::string content_part;
    size_t      content_start_in_chunk = static_cast<size_t>(-1);
    bool        closed_now             = false;
};

class ThinkCloseStreamFilter {
public:
    explicit ThinkCloseStreamFilter(bool start_in_think = false);

    bool            in_think() const { return in_think_; }
    bool            saw_close() const { return saw_close_; }
    ThinkCloseSplit feed(const std::string& chunk);
    std::string     flush();
    void            force_exit_think();

private:
    bool        in_think_         = false;
    bool        saw_close_        = false;
    bool        strip_leading_ws_ = false;
    std::string pending_;
};

struct V7PromptDecision {
    std::string       task_type;
    bool              master_enable = true;
    int32_t           hint_route    = 0;
    v4::RoutePolicy   policy{};
};

struct V7GatewayStats {
    uint64_t requests_total             = 0;
    uint64_t creative_bypass_total      = 0;
    uint64_t deer_probes_total          = 0;
    uint64_t deer_accepted_total        = 0;
    uint64_t s1_forced_total            = 0;
    uint64_t deepconf_rewinds_total     = 0;
    uint64_t struct_guard_repairs_total = 0;
    uint64_t gpu_enqueues_total         = 0;
};

/* Pure, unit-testable v7 helpers. */
std::pair<std::string, std::string> split_think_close(const std::string& text);
std::string snap_to_line_boundary(const std::string& text, size_t max_trim = 240);
std::string utf8_snap_back_public(const std::string& s, size_t pos);
std::pair<double, double> compute_conf_and_eat_entropy(const std::vector<TokenLogprobInfo>& items);
bool is_strict_json_requested(const std::string& req_body_json);
bool is_valid_json_document(const std::string& text, std::string* err_out = nullptr);
/* Cross-process flock()-synchronized live_ctrl.bin reload + atomic enqueue (`<path>.lock`). */
bool reload_live_ctrl_locked(const std::string& path, v4::LiveCtrlBlock* out, std::string* err = nullptr);
bool enqueue_live_ctrl_locked(
    const std::string& path,
    v4::LiveCtrlBlock* mem_blk,
    const v4::RoutePolicy& pol,
    bool master_enable,
    bool pin_exact_policy,
    bool allow_alpha_head,
    int32_t hint_route,
    std::string* err = nullptr
);
V7PromptDecision classify_and_build_policy(
    const std::string& prompt_text,
    size_t full_ctx_chars,
    const v4::RoutePolicy& base_pol,
    int max_tokens, /* <0 means unlimited / --no-cap */
    const V7GatewayConfig& cfg,
    bool gpu_conditional_ablation = false,
    bool has_tools = false
);

class V7LiveGateway {
public:
    V7LiveGateway();
    ~V7LiveGateway();

    V7LiveGateway(const V7LiveGateway&)            = delete;
    V7LiveGateway& operator=(const V7LiveGateway&) = delete;

    bool           start(const V7GatewayConfig& cfg, std::string* err);
    void           stop();
    bool           running() const;
    int            bound_port() const;
    V7GatewayStats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  /* namespace v7 */
}  /* namespace ocast */
