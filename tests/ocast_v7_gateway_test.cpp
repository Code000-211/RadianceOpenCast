/* ocast_v7_gateway_test.cpp -- Standalone C++17 regression tests for OpenCAST v7 & classic TTC gateways. */
#include "ocast_ttc_gateway.h"
#include "ocast_v7_gateway.h"
#include "ocrv_protocol.h"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

int g_checks = 0;
int g_fails  = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

struct MockServer {
    int lfd = -1;
    int port = 0;
    std::atomic<bool> stop{ false };
    std::thread thr;
    std::mutex mu;
    std::vector<std::string> seen_bodies;

    using Handler = std::function<void(int cfd, const std::string& req_body)>;

    void start(Handler handler) {
        lfd = ::socket(AF_INET, SOCK_STREAM, 0);
        assert(lfd >= 0);
        int one = 1;
        ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;
        assert(::bind(lfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0);
        assert(::listen(lfd, 32) == 0);
        socklen_t alen = sizeof(addr);
        assert(::getsockname(lfd, reinterpret_cast<struct sockaddr*>(&addr), &alen) == 0);
        port = static_cast<int>(ntohs(addr.sin_port));

        thr = std::thread([this, handler]() {
            while (!stop.load(std::memory_order_acquire)) {
                struct timeval tv{0, 100000};
                fd_set rfds;
                FD_ZERO(&rfds);
                FD_SET(lfd, &rfds);
                int rc = ::select(lfd + 1, &rfds, nullptr, nullptr, &tv);
                if (rc <= 0) continue;
                int cfd = ::accept(lfd, nullptr, nullptr);
                if (cfd < 0) continue;
                std::string req;
                char buf[4096];
                size_t hend = std::string::npos;
                size_t cl = 0;
                while (true) {
                    ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
                    if (n <= 0) break;
                    req.append(buf, static_cast<size_t>(n));
                    if (hend == std::string::npos) {
                        hend = req.find("\r\n\r\n");
                        if (hend != std::string::npos) {
                            std::string hdr = req.substr(0, hend);
                            size_t cp = hdr.find("Content-Length:");
                            if (cp == std::string::npos) cp = hdr.find("content-length:");
                            if (cp != std::string::npos) {
                                cl = static_cast<size_t>(std::strtoull(hdr.c_str() + cp + 15, nullptr, 10));
                            }
                        }
                    }
                    if (hend != std::string::npos && req.size() >= hend + 4 + cl) break;
                }
                std::string body = (hend != std::string::npos) ? req.substr(hend + 4, cl) : "";
                {
                    std::lock_guard<std::mutex> lk(mu);
                    seen_bodies.push_back(body);
                }
                handler(cfd, body);
                ::close(cfd);
            }
        });
    }

    ~MockServer() {
        stop.store(true, std::memory_order_release);
        if (lfd >= 0) {
            ::shutdown(lfd, SHUT_RDWR);
            ::close(lfd);
            lfd = -1;
        }
        if (thr.joinable()) thr.join();
    }
};

std::string http_send_raw(int port, const std::string& raw_req) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return "";
    struct timeval tv{5, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return "";
    }
    size_t sent = 0;
    while (sent < raw_req.size()) {
        ssize_t n = ::send(fd, raw_req.data() + sent, raw_req.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
    std::string resp;
    char buf[4096];
    while (true) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    return resp;
}

std::string http_post_json(int port, const std::string& json_body) {
    std::string req =
        "POST /v1/chat/completions HTTP/1.1\r\n"
        "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: " + std::to_string(json_body.size()) + "\r\n"
        "Connection: close\r\n\r\n" + json_body;
    return http_send_raw(port, req);
}

void send_sse_resp(int cfd, const std::string& body) {
    std::string resp =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Connection: close\r\n\r\n" + body;
    size_t sent = 0;
    while (sent < resp.size()) {
        ssize_t n = ::send(cfd, resp.data() + sent, resp.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
}

void test_defaults_and_think_helpers() {
    using namespace ocast::v7;
    V7GatewayConfig cfg{};
    CHECK(cfg.deer_probe_max_tokens == 1024);
    CHECK(cfg.client_header_timeout_sec == 30);

    /* split_think_close must use FIRST closing tag so literal [/think] in answer is preserved! */
    auto sp = split_think_close("think body [/THINK] answer mentions [/think] and </think> literals");
    CHECK(sp.first == "think body");
    CHECK(sp.second == "answer mentions [/think] and </think> literals");

    auto sp2 = split_think_close("r1 </think> ans1 [/think] tail");
    CHECK(sp2.first == "r1");
    CHECK(sp2.second == "ans1 [/think] tail");

    /* ThinkCloseStreamFilter across split SSE chunks */
    ThinkCloseStreamFilter f(true);
    CHECK(f.in_think());
    auto s1 = f.feed("step one [");
    CHECK(f.in_think());
    CHECK(s1.reasoning_part == "step one ");
    CHECK(s1.content_part.empty());
    auto s2 = f.feed("/THI");
    CHECK(f.in_think());
    CHECK(s2.reasoning_part.empty());
    CHECK(s2.content_part.empty());
    auto s3 = f.feed("NK]   FINAL");
    CHECK(!f.in_think());
    CHECK(s3.closed_now);
    CHECK(s3.reasoning_part.empty());
    CHECK(s3.content_part == "FINAL");
    auto s4 = f.feed(" [/think] LITERAL");
    CHECK(!f.in_think());
    CHECK(s4.content_part == " [/think] LITERAL");

    /* Lowercase XML </think> split across chunks */
    ThinkCloseStreamFilter f2(true);
    auto x1 = f2.feed("alpha </th");
    CHECK(x1.reasoning_part == "alpha ");
    auto x2 = f2.feed("i");
    CHECK(x2.reasoning_part.empty() && f2.in_think());
    auto x3 = f2.feed("nk>\n\nBETA");
    CHECK(x3.closed_now && !f2.in_think() && x3.content_part == "BETA");

    /* Partial tag prefix at EOF flushed to reasoning */
    ThinkCloseStreamFilter f3(true);
    auto e1 = f3.feed("unfinished [/thi");
    CHECK(e1.reasoning_part == "unfinished ");
    CHECK(f3.flush() == "[/thi");

    /* Non-continuation mode passes content straight through */
    ThinkCloseStreamFilter f4(false);
    auto p1 = f4.feed("hello world");
    CHECK(p1.reasoning_part.empty() && p1.content_part == "hello world" && !f4.in_think());

    /* UTF-8 snap back */
    std::string u = "a\xC3\xA4\xE2\x82\xAC\xF0\x9F\x98\x80z"; /* a (1) ä (2) € (3) 😀 (4) z (1) = 11 bytes */
    CHECK(utf8_snap_back_public(u, 2) == "a");
    CHECK(utf8_snap_back_public(u, 4) == "a\xC3\xA4");
    CHECK(utf8_snap_back_public(u, 8) == "a\xC3\xA4\xE2\x82\xAC");
    CHECK(utf8_snap_back_public(u, 10) == "a\xC3\xA4\xE2\x82\xAC\xF0\x9F\x98\x80");
}

void test_entropy_classifier_and_deepconf() {
    using namespace ocast::v7;

    /* NaN/Inf must NOT bias denominator */
    std::vector<TokenLogprobInfo> nan_mix = {
        {std::numeric_limits<double>::quiet_NaN(), {}},
        {-0.01, {-0.01, -5.0}},
    };
    auto [c1, h1] = compute_conf_and_eat_entropy(nan_mix);
    CHECK(std::abs(c1 - (-0.01)) < 1e-6);
    CHECK(h1 < 0.12);

    /* top_k = 1 with low prob must NOT yield ent = 0.0 */
    std::vector<TokenLogprobInfo> top1_low = {{-1.2, {-1.2}}};
    auto [c_t1l, h_t1l] = compute_conf_and_eat_entropy(top1_low);
    CHECK(h_t1l > 0.5);
    (void)c_t1l;

    /* top_k = 1 with high prob yields low entropy */
    std::vector<TokenLogprobInfo> top1_hi = {{-0.01, {-0.01}}};
    auto [c_t1h, h_t1h] = compute_conf_and_eat_entropy(top1_hi);
    CHECK(h_t1h > 0.0 && h_t1h < 0.12);
    (void)c_t1h;

    /* Empty top_logprobs: low prob -> high entropy, high prob -> low entropy */
    auto [ce_lo, he_lo] = compute_conf_and_eat_entropy({{-2.3, {}}});
    auto [ce_hi, he_hi] = compute_conf_and_eat_entropy({{-0.01, {}}});
    CHECK(he_lo > 0.5 && he_hi < 0.12);
    (void)ce_lo; (void)ce_hi;

    /* Tail mass preserved (sum p_i << 1) */
    auto [ct, ht] = compute_conf_and_eat_entropy({{-1.0, {-1.0, -1.5}}});
    CHECK(ht > 0.6);
    (void)ct;

    /* Classifier ordering & tightened keywords */
    V7GatewayConfig cfg{};
    ocast::v4::RoutePolicy base{};
    base.gen_start = 8000; base.gen_full = 12000;
    auto dm = classify_and_build_policy("Prove the theorem for a continuous function and its arc length recurrence.", 80, base, -1, cfg);
    CHECK(dm.master_enable);
    CHECK(dm.task_type == "math_frontier_reasoning");
    CHECK(dm.hint_route == 0);

    auto ds = classify_and_build_policy("Summarize and translate this chat memo: water expands when frozen.", 64, base, -1, cfg);
    CHECK(ds.master_enable);
    CHECK(ds.task_type != "creative_stock_bypass");

    auto dc = classify_and_build_policy("Write a creative acrostic poem about autumn.", 44, base, -1, cfg);
    CHECK(!dc.master_enable && dc.hint_route == ocast::v4::kRouteBypass);

    /* Cybersecurity/CTF code keeps BOTH refusal guard AND code steering alphas */
    auto dr = classify_and_build_policy("Write a python script for defensive cybersecurity reverse engineering.", 68, base, -1, cfg);
    CHECK(dr.master_enable && dr.hint_route == 3);
    CHECK((dr.policy.ablation_mask & (1u << 3)) != 0u);
    CHECK(dr.policy.bank_alpha[4] >= 0.020f && dr.policy.bank_alpha[5] >= 0.095f);

    /* Overlapping sliding window DeepConfTracker (stride < window) */
    DeepConfConfig dcfg{};
    dcfg.window = 4;
    dcfg.stride = 2;
    dcfg.min_think_tok = 0;
    dcfg.max_think_tok = 100;
    dcfg.conf_thr = -1.0;
    dcfg.streak = 2;
    DeepConfTracker tr(dcfg);
    CHECK(!tr.feed({{-0.1, {}}, {-0.1, {}}, {-0.1, {}}, {-0.1, {}}}, 40, 4));
    CHECK(tr.has_safe() && tr.safe_reasoning_len() == 40);
    /* Feed 2 bad tokens -> window is [-0.1, -0.1, -3.0, -3.0], mean = -1.55 < -1.0 -> streak=1 */
    CHECK(!tr.feed({{-3.0, {}}, {-3.0, {}}}, 60, 6));
    CHECK(tr.bad_streak() == 1);
    /* Feed 2 more bad tokens -> window is [-3.0, -3.0, -3.0, -3.0] -> streak=2 -> TRIGGER */
    CHECK(tr.feed({{-3.0, {}}, {-3.0, {}}}, 80, 8));
    CHECK(tr.triggered() && tr.safe_reasoning_len() == 40);
}

void test_live_ctrl_flock_and_reset() {
    using namespace ocast::v4;
    using namespace ocast::v7;
    std::string path = "/tmp/ocast_v7_gw_test_ctrl_" + std::to_string(::getpid()) + ".bin";
    LiveCtrlBlock init{};
    init.magic = kCtrlMagic;
    init.version = kProtoVer;
    init.ctrl_seq = 10;
    init.policies[0].bank_alpha[0] = 0.25f;
    CHECK(save_live_ctrl_atomic(path, init));

    /* Multi-thread concurrent enqueue_live_ctrl_locked must lose zero updates */
    constexpr int kThreads = 8;
    constexpr int kPerThread = 15;
    std::vector<std::thread> ths;
    for (int t = 0; t < kThreads; ++t) {
        ths.emplace_back([&, t]() {
            LiveCtrlBlock local = init;
            RoutePolicy pol{};
            pol.bank_alpha[0] = 0.1f + 0.01f * t;
            for (int i = 0; i < kPerThread; ++i) {
                CHECK(enqueue_live_ctrl_locked(path, &local, pol, true, false, true, t % 4));
            }
        });
    }
    for (auto& th : ths) th.join();

    LiveCtrlBlock after{};
    CHECK(reload_live_ctrl_locked(path, &after));
    CHECK(after.req_queue_head == static_cast<uint32_t>(kThreads * kPerThread));
    CHECK(after.ctrl_seq == static_cast<uint32_t>(10 + kThreads * kPerThread));

    /* Recreate file with lower ctrl_seq=2 and updated slider -> gateway adopts new body and bumps monotonic ctrl_seq */
    LiveCtrlBlock reset_blk{};
    reset_blk.magic = kCtrlMagic;
    reset_blk.version = kProtoVer;
    reset_blk.ctrl_seq = 2;
    reset_blk.policies[0].bank_alpha[2] = 0.777f;
    CHECK(save_live_ctrl_atomic(path, reset_blk));

    LiveCtrlBlock stale_mem = after; /* stale ctrl_seq = 130 > 2 */
    RoutePolicy p2{};
    CHECK(enqueue_live_ctrl_locked(path, &stale_mem, p2, true, false, true, 0));
    CHECK(std::abs(stale_mem.policies[0].bank_alpha[2] - 0.777f) < 1e-5f);
    CHECK(stale_mem.ctrl_seq == after.ctrl_seq + 1u);

    std::remove(path.c_str());
    std::remove((path + ".lock").c_str());
}

void test_e2e_v7_gateway_bugs() {
    MockServer mock;
    std::atomic<int> deer_probe_calls{ 0 };
    std::atomic<int> saw_functions_and_stop{ 0 };
    std::atomic<int> saw_emoji_utf8{ 0 };
    mock.start([&](int cfd, const std::string& body) {
        if (body.find("TRUNCATED_MID_STREAM") != std::string::npos) {
            /* Emit 1 token and close socket with NO finish_reason and NO [DONE]! */
            send_sse_resp(cfd,
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial\"},\"finish_reason\":null}]}\n\n");
            return;
        }
        if (body.find("LIVE_ERR_MID") != std::string::npos) {
            send_sse_resp(cfd,
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a role word\"},\"finish_reason\":null}]}\n\n");
            return;
        }
        if (body.find("LIVE_LOOP_GUARD") != std::string::npos) {
            send_sse_resp(cfd,
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"looped\"},\"finish_reason\":\"loop_guard\"}]}\n\n"
                "data: [DONE]\n\n");
            return;
        }
        if (body.find("SPARSE_TOOLS") != std::string::npos) {
            send_sse_resp(cfd,
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":["
                "{\"index\":0,\"id\":\"t0\",\"type\":\"function\",\"function\":{\"name\":\"f0\",\"arguments\":\"{}\"}},"
                "{\"index\":2,\"id\":\"t2\",\"type\":\"function\",\"function\":{\"name\":\"f2\",\"arguments\":\"{}\"}}"
                "]},\"finish_reason\":\"tool_calls\"}]}\n\n"
                "data: [DONE]\n\n");
            return;
        }
        if (body.find("LEGACY_FN_TEST") != std::string::npos) {
            if (body.find("\"functions\"") != std::string::npos &&
                body.find("\"tool_choice\"") != std::string::npos &&
                body.find("\"stop\"") != std::string::npos) {
                saw_functions_and_stop.fetch_add(1);
            }
            send_sse_resp(cfd,
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"FN_OK\"},\"finish_reason\":\"stop\"}]}\n\n"
                "data: [DONE]\n\n");
            return;
        }
        if (body.find("EMOJI_SSE_TEST") != std::string::npos) {
            saw_emoji_utf8.fetch_add(1);
            send_sse_resp(cfd,
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\\uD83D\\uDE00 \\uD83D\\u0041\"},\"finish_reason\":\"stop\"}]}\n\n"
                "data: [DONE]\n\n");
            return;
        }
        if (body.find("DEER_SPLIT_TEST") != std::string::npos) {
            if (body.find("I have enough to give the final answer now.") != std::string::npos) {
                int n = deer_probe_calls.fetch_add(1) + 1;
                if (n == 1) {
                    /* First probe: terrible logprob in pre-close thinking, low-conf answer -> REJECTED */
                    send_sse_resp(cfd,
                        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hmm checking [\"},"
                        "\"logprobs\":{\"content\":[{\"logprob\":-2.5,\"top_logprobs\":[{\"logprob\":-2.5}]}]},"
                        "\"finish_reason\":null}]}\n\n"
                        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"/THI\"},"
                        "\"logprobs\":{\"content\":[{\"logprob\":-2.5,\"top_logprobs\":[{\"logprob\":-2.5}]}]},"
                        "\"finish_reason\":null}]}\n\n"
                        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"NK]\"},"
                        "\"logprobs\":{\"content\":[{\"logprob\":-2.5,\"top_logprobs\":[{\"logprob\":-2.5}]}]},"
                        "\"finish_reason\":null}]}\n\n"
                        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"bad\"},"
                        "\"logprobs\":{\"content\":[{\"logprob\":-1.5,\"top_logprobs\":[{\"logprob\":-1.5},{\"logprob\":-1.6}]}]},"
                        "\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":20,\"prompt_tokens_details\":{\"cached_tokens\":8}}}\n\n"
                        "data: [DONE]\n\n");
                } else {
                    /* Second probe: terrible logprobs BEFORE [/THINK], crisp high-conf answer AFTER [/THINK] -> ACCEPTED! */
                    send_sse_resp(cfd,
                        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"unsure preclose [\"},"
                        "\"logprobs\":{\"content\":[{\"logprob\":-3.0,\"top_logprobs\":[{\"logprob\":-3.0}]}]},"
                        "\"finish_reason\":null}]}\n\n"
                        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"/think]\"},"
                        "\"logprobs\":{\"content\":[{\"logprob\":-3.0,\"top_logprobs\":[{\"logprob\":-3.0}]}]},"
                        "\"finish_reason\":null}]}\n\n"
                        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"42_CLEAN\"},"
                        "\"logprobs\":{\"content\":[{\"logprob\":-0.01,\"top_logprobs\":[{\"logprob\":-0.01},{\"logprob\":-6.0}]}]},"
                        "\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":15,\"completion_tokens\":10,\"completion_tokens_details\":{\"reasoning_tokens\":7}}}\n\n"
                        "data: [DONE]\n\n");
                }
                return;
            }
            if (deer_probe_calls.load() == 1) {
                /* Pass 3 continuation after rejected probe: streams thinking in delta.content -> MUST trigger 2nd DEER probe! */
                send_sse_resp(cfd,
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"more thinking\\nWait let me check\"},\"finish_reason\":null}]}\n\n"
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"[/THINK] NEVER_REACH\"},\"finish_reason\":\"stop\"}]}\n\n"
                    "data: [DONE]\n\n");
                return;
            }
            /* Pass 1: triggers 1st DEER probe */
            std::string pad(80, 'x');
            send_sse_resp(cfd,
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"" + pad + "\\nWait\"},\"finish_reason\":null}]}\n\n"
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"NEVER\"},\"finish_reason\":\"stop\"}]}\n\n"
                "data: [DONE]\n\n");
            return;
        }
        if (body.find("SSE_USAGE_TEST") != std::string::npos) {
            send_sse_resp(cfd,
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"OK_U\"},\"finish_reason\":\"stop\"}],"
                "\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5}}\n\n"
                "data: [DONE]\n\n");
            return;
        }
        send_sse_resp(cfd,
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"DEFAULT_OK\"},\"finish_reason\":\"stop\"}]}\n\n"
            "data: [DONE]\n\n");
    });

    ocast::v7::V7GatewayConfig cfg{};
    cfg.listen_host = "127.0.0.1";
    cfg.listen_port = 0;
    cfg.backend_host = "127.0.0.1";
    cfg.backend_port = mock.port;
    cfg.deer_min_think_tok = 5;
    cfg.deer_max_probes = 2;
    cfg.deepconf_backtrack = false;
    cfg.struct_guard = true;

    ocast::v7::V7LiveGateway gw;
    std::string err;
    CHECK(gw.start(cfg, &err));
    int port = gw.bound_port();
    CHECK(port > 0);

    /* 1. Truncated SSE must return 502, NOT 200 stop */
    std::string r_trunc = http_post_json(port, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"TRUNCATED_MID_STREAM\"}],\"stream\":false}");
    CHECK(r_trunc.find("502 Bad Gateway") != std::string::npos);

    /* 2. DEER continuation with split [/THINK] delta.content: probe 1 rejected, Pass 3 triggers probe 2, accepted answer-only! */
    std::string r_deer = http_post_json(port, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Solve DEER_SPLIT_TEST\"}],\"stream\":false}");
    CHECK(r_deer.find("200 OK") != std::string::npos);
    CHECK(deer_probe_calls.load() == 2);
    CHECK(r_deer.find("42_CLEAN") != std::string::npos);
    CHECK(r_deer.find("\"reasoning_tokens\":7") != std::string::npos);
    /* cached_tokens from probe 1 (prompt_tokens=12) MUST NOT leak into probe 2 (prompt_tokens=15, no cached_tokens)! */
    CHECK(r_deer.find("\"cached_tokens\"") == std::string::npos);

    /* 3. Buffered SSE usage chunk spec: omitted when include_usage=false, separate choices:[] chunk when true */
    std::string r_no_u = http_post_json(port, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"SSE_USAGE_TEST\"}],\"stream\":true}");
    CHECK(r_no_u.find("\"usage\":") == std::string::npos);
    std::string r_with_u = http_post_json(port, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"SSE_USAGE_TEST\"}],\"stream\":true,\"stream_options\":{\"include_usage\":true}}");
    CHECK(r_with_u.find("\"choices\":[],\"usage\":") != std::string::npos);

    /* 4. Legacy functions/tool_choice/stop preserved + live_passthrough_sse errors & loop_guard rewrite */
    std::string r_fn = http_post_json(port,
        "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a poem LEGACY_FN_TEST\"}],"
        "\"functions\":[{\"name\":\"foo\"}],\"tool_choice\":\"auto\",\"stop\":[\"END\"],\"stream\":false}");
    CHECK(r_fn.find("FN_OK") != std::string::npos);
    CHECK(saw_functions_and_stop.load() == 1);

    /* live_passthrough_sse: truncated mid-stream emits error event before [DONE] AND adds role delta even when text has 'role' */
    std::string r_live_err = http_post_json(port,
        "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"LIVE_ERR_MID\"}],"
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"x\"}}],\"stream\":true}");
    CHECK(r_live_err.find("\"delta\":{\"role\":\"assistant\"}") != std::string::npos);
    CHECK(r_live_err.find("\"upstream_error\"") != std::string::npos);

    std::string r_lg = http_post_json(port,
        "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"LIVE_LOOP_GUARD\"}],"
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"x\"}}],\"stream\":true}");
    CHECK(r_lg.find("\"finish_reason\":\"length\"") != std::string::npos);
    CHECK(r_lg.find("loop_guard") == std::string::npos);

    /* 5. Sparse tool_calls index 0 and 2 -> only 2 entries emitted */
    std::string r_tc = http_post_json(port,
        "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"SPARSE_TOOLS\"}],"
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f0\"}}],\"stream\":false}");
    CHECK(r_tc.find("\"f0\"") != std::string::npos && r_tc.find("\"f2\"") != std::string::npos);
    CHECK(r_tc.find("\"name\":\"\"") == std::string::npos);

    /* 6. UTF-16 surrogate pair decoded to 4-byte UTF-8 emoji; lone high surrogate does NOT swallow next \uXXXX */
    std::string r_em = http_post_json(port,
        "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"EMOJI_SSE_TEST\"}],\"stream\":false}");
    CHECK(saw_emoji_utf8.load() == 1);
    CHECK(r_em.find("\xF0\x9F\x98\x80") != std::string::npos);
    CHECK(r_em.find("\xEF\xBF\xBD" "A") != std::string::npos);

    /* 7. Chunked request upload works and malformed chunk header returns 400 */
    std::string cbody = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":false}";
    std::string part1 = cbody.substr(0, 20);
    std::string part2 = cbody.substr(20);
    char h1[16], h2[16];
    std::snprintf(h1, sizeof(h1), "%zx\r\n", part1.size());
    std::snprintf(h2, sizeof(h2), "%zx\r\n", part2.size());
    std::string raw_chunked =
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n" +
        std::string(h1) + part1 + "\r\n" + std::string(h2) + part2 + "\r\n0\r\n\r\n";
    std::string r_ch = http_send_raw(port, raw_chunked);
    CHECK(r_ch.find("200 OK") != std::string::npos && r_ch.find("DEFAULT_OK") != std::string::npos);

    std::string raw_bad_ch =
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
        "-1\r\nx\r\n0\r\n\r\n";
    std::string r_bch = http_send_raw(port, raw_bad_ch);
    CHECK(r_bch.find("400 Bad Request") != std::string::npos);

    gw.stop();

    /* 8. Invalid listen_host must fail loudly (no silent fallback to 127.0.0.1) */
    ocast::v7::V7GatewayConfig bad_cfg{};
    bad_cfg.listen_host = "nonexistent.invalid.host.example";
    bad_cfg.listen_port = 0;
    std::string berr;
    CHECK(!gw.start(bad_cfg, &berr));
}

void test_classic_ttc_fixes() {
    /* 1. DeepConf fallback sign: absent top_logprobs must NOT push inverted -chosen_logprob */
    std::vector<double> conf;
    ocast::ttc_extract_token_conf_from_sse(
        "{\"choices\":[{\"delta\":{\"content\":\"x\"},\"logprobs\":{\"content\":[{\"logprob\":-4.6}]}}]}",
        &conf);
    CHECK(conf.empty());

    ocast::ttc_extract_token_conf_from_sse(
        "{\"choices\":[{\"delta\":{\"content\":\"x\"},\"logprobs\":{\"content\":[{\"logprob\":-0.1,\"top_logprobs\":[{\"logprob\":-0.1},{\"logprob\":-5.0}]}]}}]}",
        &conf);
    CHECK(conf.size() == 1 && conf[0] > 2.0);

    /* 2. [THINK] / [/THINK] case-insensitive support */
    CHECK(ocast::ttc_text_closed_think("reasoning [/THINK] answer"));
    CHECK(ocast::ttc_text_closed_think("reasoning </think> answer"));
    CHECK(!ocast::ttc_text_closed_think("still thinking"));
    CHECK(ocast::ttc_text_truncated_in_think("[THINK] incomplete reasoning"));
    CHECK(!ocast::ttc_text_truncated_in_think("[THINK] done [/THINK] FINAL"));
    CHECK(ocast::ttc_extract_final_answer_text("[THINK] secret [/THINK] ANS with [/think] literal") ==
          "ANS with [/think] literal");

    /* #70: line-start anchor so literal <think>/[think] in answer do not false-positive */
    CHECK(!ocast::ttc_text_truncated_in_think("[THINK] ok [/THINK] Here is how <think> tags work."));
    CHECK(!ocast::ttc_text_truncated_in_think("[THINK] ok [/THINK] Inline [think] literal example."));
    CHECK(ocast::ttc_text_truncated_in_think("[THINK] ok [/THINK] answer\n<think> truly unclosed"));
}

void test_round2_regressions() {
    using namespace ocast::v4;
    using namespace ocast::v7;

    /* #59, #60, #61, #66, #68: V7LiveGateway E2E regressions */
    MockServer mock;
    std::atomic<int> r59_probes{ 0 };
    std::atomic<int> r66_forced_seen{ 0 };
    std::atomic<int> r66_probes{ 0 };
    std::atomic<int> r66b_passes{ 0 };
    std::atomic<int> r66b_probes{ 0 };
    std::atomic<int> r66b_forced_seen{ 0 };
    std::atomic<int> r66b_forced_max_tokens{ -1 };
    std::atomic<int> r68_pass{ 0 };
    mock.start([&](int cfd, const std::string& body) {
        /* #59: parser backend emits delta.reasoning_content then bare delta.content (NO [/think]) */
        if (body.find("R2_PARSER_SPLIT_59") != std::string::npos) {
            if (body.find("I have enough to give the final answer now.") != std::string::npos) {
                r59_probes.fetch_add(1);
                send_sse_resp(cfd,
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"quick check\"},\"finish_reason\":null}]}\n\n"
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"PARSER_FINAL_42\"},"
                    "\"logprobs\":{\"content\":[{\"logprob\":-0.01,\"top_logprobs\":[{\"logprob\":-0.01},{\"logprob\":-6.0}]}]},"
                    "\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":8}}\n\n"
                    "data: [DONE]\n\n");
                return;
            }
            std::string pad(80, 'a');
            send_sse_resp(cfd,
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"" + pad + "\\nWait\"},\"finish_reason\":null}]}\n\n"
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"NEVER\"},\"finish_reason\":\"stop\"}]}\n\n"
                "data: [DONE]\n\n");
            return;
        }
        /* #60: literal [/think] and </think> inside final answer after ThinkCloseStreamFilter */
        if (body.find("R2_LITERAL_CLOSE_60") != std::string::npos) {
            if (body.find("I have enough to give the final answer now.") != std::string::npos) {
                send_sse_resp(cfd,
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"check [/THINK] Use [/think] and </think> literally\"},"
                    "\"logprobs\":{\"content\":[{\"logprob\":-0.01,\"top_logprobs\":[{\"logprob\":-0.01},{\"logprob\":-6.0}]}]},"
                    "\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":10}}\n\n"
                    "data: [DONE]\n\n");
                return;
            }
            std::string pad(80, 'b');
            send_sse_resp(cfd,
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"" + pad + "\\nWait\"},\"finish_reason\":null}]}\n\n"
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"NEVER\"},\"finish_reason\":\"stop\"}]}\n\n"
                "data: [DONE]\n\n");
            return;
        }
        /* #61: interleaved choices[0] and choices[1] in SSE */
        if (body.find("R2_MULTI_CHOICE_61") != std::string::npos) {
            send_sse_resp(cfd,
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"A0\"},\"finish_reason\":null}]}\n\n"
                "data: {\"choices\":[{\"index\":1,\"delta\":{\"content\":\"B1\"},\"finish_reason\":null}]}\n\n"
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"_END\"},\"finish_reason\":\"stop\"}]}\n\n"
                "data: {\"choices\":[{\"index\":1,\"delta\":{\"content\":\"_END\"},\"finish_reason\":\"stop\"}]}\n\n"
                "data: [DONE]\n\n");
            return;
        }
        /* #66: Pass 1 hits deer_probe with completion_tokens >= s1_cap_total, probe rejected -> immediate s1 wrap-up */
        if (body.find("R2_S1_EXHAUST_66") != std::string::npos) {
            if (body.find("I have reached my thinking budget") != std::string::npos) {
                r66_forced_seen.fetch_add(1);
                send_sse_resp(cfd,
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"[/THINK] S1_FORCED_OK\"},\"finish_reason\":\"stop\"}],"
                    "\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":20}}\n\n"
                    "data: [DONE]\n\n");
                return;
            }
            if (body.find("I have enough to give the final answer now.") != std::string::npos) {
                r66_probes.fetch_add(1);
                send_sse_resp(cfd,
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"[/THINK] bad\"},"
                    "\"logprobs\":{\"content\":[{\"logprob\":-2.5,\"top_logprobs\":[{\"logprob\":-2.5}]}]},"
                    "\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":10}}\n\n"
                    "data: [DONE]\n\n");
                return;
            }
            std::string pad(80, 'c');
            send_sse_resp(cfd,
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"" + pad + "\\nWait\"},\"finish_reason\":null}],"
                "\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2100}}\n\n"
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"NEVER\"},\"finish_reason\":\"stop\"}]}\n\n"
                "data: [DONE]\n\n");
            return;
        }
        /* #66b (Codex boundary): max_tokens=4096, s1_min_answer_tokens=2048, Pass 1 uses 2047 (< 2048),
         * rejected 384-tok DEER probe brings total_ct=2431 (rem=1665 <= 2048) -> must force immediate s1
         * wrap-up with max_tokens=1665 and ZERO extra thinking pass. */
        if (body.find("R2_S1_PROBE_RESERVE_66B") != std::string::npos) {
            if (body.find("I have reached my thinking budget") != std::string::npos) {
                r66b_forced_seen.fetch_add(1);
                size_t mp = body.find("\"max_tokens\":");
                if (mp != std::string::npos) {
                    r66b_forced_max_tokens.store(std::atoi(body.c_str() + mp + 13));
                }
                send_sse_resp(cfd,
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"[/THINK] S1_RESERVE_OK\"},\"finish_reason\":\"stop\"}],"
                    "\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":20}}\n\n"
                    "data: [DONE]\n\n");
                return;
            }
            if (body.find("I have enough to give the final answer now.") != std::string::npos) {
                r66b_probes.fetch_add(1);
                send_sse_resp(cfd,
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"[/THINK] bad\"},"
                    "\"logprobs\":{\"content\":[{\"logprob\":-2.5,\"top_logprobs\":[{\"logprob\":-2.5}]}]},"
                    "\"finish_reason\":\"length\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":384}}\n\n"
                    "data: [DONE]\n\n");
                return;
            }
            r66b_passes.fetch_add(1);
            std::string pad(80, 'd');
            send_sse_resp(cfd,
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"" + pad + "\\nWait\"},\"finish_reason\":null}],"
                "\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2047}}\n\n"
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"NEVER\"},\"finish_reason\":\"stop\"}]}\n\n"
                "data: [DONE]\n\n");
            return;
        }
        /* #68: completed [/THINK] + answer in same chunk with low reasoning logprobs must NOT abort */
        if (body.find("R2_SAME_CHUNK_68") != std::string::npos) {
            int p = r68_pass.fetch_add(1) + 1;
            if (p == 1) {
                send_sse_resp(cfd,
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"hmm\\nWait\"},\"finish_reason\":null}]}\n\n"
                    "data: [DONE]\n\n");
                return;
            }
            if (body.find("I have enough to give the final answer now.") != std::string::npos) {
                /* Reject probe so Pass 3 runs with start_in_think=true and deepconf enabled */
                send_sse_resp(cfd,
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"[/THINK] nope\"},"
                    "\"logprobs\":{\"content\":[{\"logprob\":-3.0,\"top_logprobs\":[{\"logprob\":-3.0}]}]},"
                    "\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5}}\n\n"
                    "data: [DONE]\n\n");
                return;
            }
            send_sse_resp(cfd,
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"low1 low2 [/THINK] PRESERVED_68\"},"
                "\"logprobs\":{\"content\":["
                "{\"logprob\":-5.0,\"top_logprobs\":[{\"logprob\":-5.0}]},"
                "{\"logprob\":-5.0,\"top_logprobs\":[{\"logprob\":-5.0}]},"
                "{\"logprob\":-5.0,\"top_logprobs\":[{\"logprob\":-5.0}]},"
                "{\"logprob\":-0.01,\"top_logprobs\":[{\"logprob\":-0.01}]}"
                "]},\"finish_reason\":\"stop\"}],"
                "\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":10}}\n\n"
                "data: [DONE]\n\n");
            return;
        }
        send_sse_resp(cfd,
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"R2_DEFAULT\"},\"finish_reason\":\"stop\"}]}\n\n"
            "data: [DONE]\n\n");
    });

    /* #64: create live_ctrl.bin to test downward ctrl_seq reset across handle_chat_completions */
    std::string ctrl_path = "/tmp/ocast_v7_gw_r2_ctrl_" + std::to_string(::getpid()) + ".bin";
    LiveCtrlBlock init_ctrl{};
    init_ctrl.magic = kCtrlMagic;
    init_ctrl.version = kProtoVer;
    init_ctrl.ctrl_seq = 10;
    CHECK(save_live_ctrl_atomic(ctrl_path, init_ctrl));

    V7GatewayConfig cfg{};
    cfg.listen_host = "127.0.0.1";
    cfg.listen_port = 0;
    cfg.backend_host = "127.0.0.1";
    cfg.backend_port = mock.port;
    cfg.live_ctrl_path = ctrl_path;
    cfg.deer_min_think_tok = 1;
    cfg.deer_max_probes = 1;
    cfg.s1_budget_forcing = true;
    cfg.s1_think_cap_ratio = 0.5;
    cfg.s1_min_answer_tokens = 2048;
    cfg.deepconf_backtrack = true;
    cfg.deepconf_window = 2;
    cfg.deepconf_streak = 1;
    cfg.deepconf_min_think_tok = 0;
    cfg.deepconf_max_think_tok = 10000;
    cfg.deepconf_conf_thr = -1.0;
    cfg.deepconf_max_rewinds = 1;
    cfg.struct_guard = true;

    V7LiveGateway gw;
    std::string err;
    CHECK(gw.start(cfg, &err));
    int port = gw.bound_port();
    CHECK(port > 0);

    /* #59 */
    std::string r59 = http_post_json(port, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Solve R2_PARSER_SPLIT_59\"}],\"stream\":false}");
    CHECK(r59.find("200 OK") != std::string::npos);
    CHECK(r59_probes.load() == 1);
    CHECK(r59.find("\"content\":\"PARSER_FINAL_42\"") != std::string::npos);

    /* #60 */
    std::string r60 = http_post_json(port, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Solve R2_LITERAL_CLOSE_60\"}],\"stream\":false}");
    CHECK(r60.find("200 OK") != std::string::npos);
    CHECK(r60.find("\"content\":\"Use [/think] and </think> literally\"") != std::string::npos);

    /* #61: n=2 non-streaming -> 400; n=2 streaming -> raw passthrough both choices; single-choice ignores index=1 */
    std::string r61_bad = http_post_json(port, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"R2_MULTI_CHOICE_61\"}],\"n\":0,\"stream\":false}");
    CHECK(r61_bad.find("400 Bad Request") != std::string::npos);
    std::string r61_ns = http_post_json(port, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"R2_MULTI_CHOICE_61\"}],\"n\":2,\"stream\":false}");
    CHECK(r61_ns.find("400 Bad Request") != std::string::npos);
    std::string r61_s = http_post_json(port, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"R2_MULTI_CHOICE_61\"}],\"n\":2,\"stream\":true}");
    CHECK(r61_s.find("200 OK") != std::string::npos);
    CHECK(r61_s.find("\"index\":0,\"delta\":{\"content\":\"A0\"}") != std::string::npos);
    CHECK(r61_s.find("\"index\":1,\"delta\":{\"content\":\"B1\"}") != std::string::npos);
    CHECK(r61_s.find("\"delta\":{\"role\":\"assistant\"}") == std::string::npos);
    std::string r61_single = http_post_json(port, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"R2_MULTI_CHOICE_61\"}],\"stream\":false}");
    CHECK(r61_single.find("200 OK") != std::string::npos);
    CHECK(r61_single.find("\"content\":\"A0_END\"") != std::string::npos);
    CHECK(r61_single.find("B1") == std::string::npos);

    /* #64: record seq after requests, reset file to (prev_seq - 1), verify next request advances strictly > prev_seq */
    LiveCtrlBlock after1{};
    CHECK(reload_live_ctrl_locked(ctrl_path, &after1));
    const uint32_t prev_seq = after1.ctrl_seq;
    CHECK(prev_seq > 10u);
    LiveCtrlBlock reset_ctrl = init_ctrl;
    reset_ctrl.ctrl_seq = prev_seq - 1u;
    reset_ctrl.policies[0].bank_alpha[1] = 0.333f;
    CHECK(save_live_ctrl_atomic(ctrl_path, reset_ctrl));
    std::string r64 = http_post_json(port, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":false}");
    CHECK(r64.find("200 OK") != std::string::npos);
    LiveCtrlBlock after2{};
    CHECK(reload_live_ctrl_locked(ctrl_path, &after2));
    CHECK(after2.ctrl_seq == prev_seq + 1u);
    CHECK(std::abs(after2.policies[0].bank_alpha[1] - 0.333f) < 1e-5f);

    /* #66: s1_think_cap not silently disabled when s1_used_ct >= s1_cap_total after rejected DEER probe */
    std::string r66 = http_post_json(port, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Solve R2_S1_EXHAUST_66\"}],\"max_tokens\":4096,\"stream\":false}");
    CHECK(r66.find("200 OK") != std::string::npos);
    CHECK(r66_probes.load() == 1);
    CHECK(r66_forced_seen.load() == 1);
    CHECK(r66.find("S1_FORCED_OK") != std::string::npos);

    /* #66b (Codex boundary): 2047 Pass-1 + 384 rejected probe breaches 2048 min_answer reserve -> immediate s1 */
    std::string r66b = http_post_json(port, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Solve R2_S1_PROBE_RESERVE_66B\"}],\"max_tokens\":4096,\"stream\":false}");
    CHECK(r66b.find("200 OK") != std::string::npos);
    CHECK(r66b_passes.load() == 1);
    CHECK(r66b_probes.load() == 1);
    CHECK(r66b_forced_seen.load() == 1);
    CHECK(r66b_forced_max_tokens.load() == 1665);
    CHECK(r66b.find("S1_RESERVE_OK") != std::string::npos);

    /* #68: completed [/THINK] + answer in same chunk with low reasoning logprobs is preserved (no abort/rewind) */
    uint64_t dc_before = gw.stats().deepconf_rewinds_total;
    std::string r68 = http_post_json(port, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Solve R2_SAME_CHUNK_68\"}],\"stream\":false}");
    CHECK(r68.find("200 OK") != std::string::npos);
    CHECK(r68.find("\"content\":\"PRESERVED_68\"") != std::string::npos);
    CHECK(gw.stats().deepconf_rewinds_total == dc_before);

    gw.stop();
    std::remove(ctrl_path.c_str());
    std::remove((ctrl_path + ".lock").c_str());

    /* #62 & #63: Classic TtcGateway configurable upstream_timeout_sec + truncated SSE error handling */
    ocast::TtcGatewayConfig tcfg{};
    CHECK(tcfg.upstream_timeout_sec == 1800);
    tcfg.listen_host = "127.0.0.1";
    tcfg.listen_port = 0;
    tcfg.in_process_telemetry = false;
    tcfg.upstream_timeout_sec = 1;

    MockServer tmock;
    tmock.start([&](int cfd, const std::string& body) {
        if (body.find("R2_TTC_SLOW_62") != std::string::npos) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1400));
            send_sse_resp(cfd,
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"TOO_LATE\"},\"finish_reason\":\"stop\"}]}\n\n"
                "data: [DONE]\n\n");
            return;
        }
        /* #63: truncated SSE with no finish_reason and no [DONE] */
        send_sse_resp(cfd,
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial\"},\"finish_reason\":null}]}\n\n");
    });
    tcfg.backend_host = "127.0.0.1";
    tcfg.backend_port = tmock.port;
    ocast::BundlePolicy bpol{};
    bpol.multi_stream_ttc.enabled = true;
    bpol.multi_stream_ttc.n_streams = 2;
    bpol.multi_stream_ttc.routes = {"python_backend"};
    bpol.route_names = {"math_formal", "general", "creative", "python_backend"};

    ocast::TtcGateway tgw;
    std::string terr;
    CHECK(tgw.start(tcfg, bpol, &terr));
    int tport = tgw.bound_port();
    CHECK(tport > 0);

    /* #62: backend stalls past upstream_timeout_sec=1 -> 502 Bad Gateway */
    std::string r62 = http_post_json(tport, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a poem R2_TTC_SLOW_62\"}],\"stream\":false}");
    CHECK(r62.find("502 Bad Gateway") != std::string::npos);

    /* #63: truncated SSE -> 502 for blocking JSON, upstream_error SSE for streaming */
    std::string r63_ns = http_post_json(tport, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a poem truncated\"}],\"stream\":false}");
    CHECK(r63_ns.find("502 Bad Gateway") != std::string::npos);
    std::string r63_s = http_post_json(tport, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a poem truncated\"}],\"stream\":true}");
    CHECK(r63_s.find("\"upstream_error\"") != std::string::npos);
    CHECK(r63_s.find("data: [DONE]") != std::string::npos);

    tgw.stop();
}

void test_round3_regressions() {
    using namespace ocast::v7;

    MockServer mock;
    std::atomic<int> r26_deer_probes{ 0 };
    std::atomic<int> r26_cont_calls{ 0 };
    std::atomic<int> r26_forced_calls{ 0 };
    std::atomic<int> r26_casea_calls{ 0 };
    std::atomic<int> r27_pass{ 0 };
    mock.start([&](int cfd, const std::string& body) {
        /* #26a: Pure reasoning_content-split backend -> DEER probe emits bare delta.content (no rc, no [/think]) */
        if (body.find("R3_PURE_DEER_26") != std::string::npos) {
            if (body.find("I have enough to give the final answer now.") != std::string::npos) {
                r26_deer_probes.fetch_add(1);
                send_sse_resp(cfd,
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"PURE_DEER_42\"},"
                    "\"logprobs\":{\"content\":[{\"logprob\":-0.01,\"top_logprobs\":[{\"logprob\":-0.01},{\"logprob\":-6.0}]}]},"
                    "\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":6}}\n\n"
                    "data: [DONE]\n\n");
                return;
            }
            send_sse_resp(cfd,
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"step\\nWait\"},\"finish_reason\":null}]}\n\n"
                "data: [DONE]\n\n");
            return;
        }
        /* #26b: Pure reasoning_content-split backend -> rejected probe, then continuation pass emits bare delta.content ending in partial "</" */
        if (body.find("R3_PURE_CONT_26") != std::string::npos) {
            if (body.find("I have enough to give the final answer now.") != std::string::npos) {
                send_sse_resp(cfd,
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"bad\"},"
                    "\"logprobs\":{\"content\":[{\"logprob\":-2.5,\"top_logprobs\":[{\"logprob\":-2.5}]}]},"
                    "\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5}}\n\n"
                    "data: [DONE]\n\n");
                return;
            }
            int c = r26_cont_calls.fetch_add(1) + 1;
            if (c == 1) {
                send_sse_resp(cfd,
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"step\\nWait\"},\"finish_reason\":null}]}\n\n"
                    "data: [DONE]\n\n");
                return;
            }
            send_sse_resp(cfd,
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"PURE_CONT_42</\"},\"finish_reason\":\"stop\"}],"
                "\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":6}}\n\n"
                "data: [DONE]\n\n");
            return;
        }
        /* #26c: Pure reasoning_content-split backend -> s1 forced wrap-up emits bare delta.content */
        if (body.find("R3_PURE_FORCED_26") != std::string::npos) {
            if (body.find("I have reached my thinking budget") != std::string::npos) {
                r26_forced_calls.fetch_add(1);
                send_sse_resp(cfd,
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"PURE_FORCED_42\"},\"finish_reason\":\"stop\"}],"
                    "\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":8}}\n\n"
                    "data: [DONE]\n\n");
                return;
            }
            if (body.find("I have enough to give the final answer now.") != std::string::npos) {
                send_sse_resp(cfd,
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"nope\"},"
                    "\"logprobs\":{\"content\":[{\"logprob\":-2.5,\"top_logprobs\":[{\"logprob\":-2.5}]}]},"
                    "\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5}}\n\n"
                    "data: [DONE]\n\n");
                return;
            }
            send_sse_resp(cfd,
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"long\\nWait\"},\"finish_reason\":null}],"
                "\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2100}}\n\n"
                "data: [DONE]\n\n");
            return;
        }
        /* #26d: Pure reasoning_content-split backend -> Case A structural guard emits bare delta.content */
        if (body.find("R3_PURE_CASEA_26") != std::string::npos) {
            if (body.find("I have finished thinking") != std::string::npos) {
                r26_casea_calls.fetch_add(1);
                send_sse_resp(cfd,
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"PURE_CASEA_42\"},\"finish_reason\":\"stop\"}],"
                    "\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":6}}\n\n"
                    "data: [DONE]\n\n");
                return;
            }
            send_sse_resp(cfd,
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"done thinking\"},\"finish_reason\":\"stop\"}],"
                "\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5}}\n\n"
                "data: [DONE]\n\n");
            return;
        }
        /* #26e: Negative check — bare delta.content with unclosed <think> must NOT be reclassified */
        if (body.find("R3_UNCLOSED_TAG_26") != std::string::npos) {
            if (body.find("I have finished thinking") != std::string::npos) {
                send_sse_resp(cfd,
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"<think>still open\"},\"finish_reason\":\"stop\"}],"
                    "\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":6}}\n\n"
                    "data: [DONE]\n\n");
                return;
            }
            send_sse_resp(cfd,
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"initial\"},\"finish_reason\":\"stop\"}],"
                "\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5}}\n\n"
                "data: [DONE]\n\n");
            return;
        }
        /* #27: Continuation chunk ending in [/THINK] with EMPTY content_part and low reasoning logprob must NOT abort */
        if (body.find("R3_EMPTY_CLOSE_27") != std::string::npos) {
            int p = r27_pass.fetch_add(1) + 1;
            if (p == 1) {
                send_sse_resp(cfd,
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"hmm\\nWait\"},\"finish_reason\":null}]}\n\n"
                    "data: [DONE]\n\n");
                return;
            }
            if (body.find("I have enough to give the final answer now.") != std::string::npos) {
                send_sse_resp(cfd,
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"[/THINK] nope\"},"
                    "\"logprobs\":{\"content\":[{\"logprob\":-3.0,\"top_logprobs\":[{\"logprob\":-3.0}]}]},"
                    "\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5}}\n\n"
                    "data: [DONE]\n\n");
                return;
            }
            send_sse_resp(cfd,
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"low1 low2 [/THINK]\"},"
                "\"logprobs\":{\"content\":["
                "{\"logprob\":-5.0,\"top_logprobs\":[{\"logprob\":-5.0}]},"
                "{\"logprob\":-5.0,\"top_logprobs\":[{\"logprob\":-5.0}]},"
                "{\"logprob\":-5.0,\"top_logprobs\":[{\"logprob\":-5.0}]}"
                "]},\"finish_reason\":null}]}\n\n"
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"AFTER_EMPTY_CLOSE_27\"},"
                "\"logprobs\":{\"content\":[{\"logprob\":-0.01,\"top_logprobs\":[{\"logprob\":-0.01}]}]},"
                "\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":10}}\n\n"
                "data: [DONE]\n\n");
            return;
        }
        /* #28a: Escaped "finish_reason":"loop_guard" inside delta.content must NOT be mutated */
        if (body.find("R3_LG_ESCAPED_28") != std::string::npos) {
            send_sse_resp(cfd,
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"example \\\"finish_reason\\\":\\\"loop_guard\\\"\"},\"finish_reason\":\"stop\"}]}\n\n"
                "data: [DONE]\n\n");
            return;
        }
        /* #28b: Multi-choice where choices[0] has escaped string and choices[1] has real finish_reason:"loop_guard" */
        if (body.find("R3_LG_MULTI_28") != std::string::npos) {
            send_sse_resp(cfd,
                "data: {\"choices\":["
                "{\"index\":0,\"delta\":{\"content\":\"keep \\\"finish_reason\\\":\\\"loop_guard\\\"\"},\"finish_reason\":null},"
                "{\"index\":1,\"delta\":{\"content\":\"hit\"},\"finish_reason\":\"loop_guard\"}"
                "]}\n\n"
                "data: [DONE]\n\n");
            return;
        }
        /* #28c: Multi-choice where BOTH choices[0] and choices[1] have real finish_reason:"loop_guard" */
        if (body.find("R3_LG_BOTH_28") != std::string::npos) {
            send_sse_resp(cfd,
                "data: {\"choices\":["
                "{\"index\":0,\"delta\":{\"content\":\"a\"},\"finish_reason\":\"loop_guard\"},"
                "{\"index\":1,\"delta\":{\"content\":\"b\"},\"finish_reason\":\"loop_guard\"}"
                "]}\n\n"
                "data: [DONE]\n\n");
            return;
        }
        /* #30: live_passthrough_sse emits trailing synthetic usage-only chunk */
        if (body.find("R3_LIVE_USAGE_30") != std::string::npos) {
            send_sse_resp(cfd,
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"LIVE_OK\"},\"finish_reason\":\"stop\"}]}\n\n"
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":3,\"total_tokens\":13}}\n\n"
                "data: [DONE]\n\n");
            return;
        }
        send_sse_resp(cfd,
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"R3_DEF\"},\"finish_reason\":\"stop\"}]}\n\n"
            "data: [DONE]\n\n");
    });

    V7GatewayConfig cfg{};
    cfg.listen_host = "127.0.0.1";
    cfg.listen_port = 0;
    cfg.backend_host = "127.0.0.1";
    cfg.backend_port = mock.port;
    cfg.deer_min_think_tok = 1;
    cfg.deer_max_probes = 1;
    cfg.s1_budget_forcing = true;
    cfg.s1_think_cap_ratio = 0.5;
    cfg.s1_min_answer_tokens = 2048;
    cfg.deepconf_backtrack = true;
    cfg.deepconf_window = 2;
    cfg.deepconf_streak = 1;
    cfg.deepconf_min_think_tok = 0;
    cfg.deepconf_max_think_tok = 10000;
    cfg.deepconf_conf_thr = -1.0;
    cfg.deepconf_max_rewinds = 1;
    cfg.struct_guard = true;

    V7LiveGateway gw;
    std::string err;
    CHECK(gw.start(cfg, &err));
    int port = gw.bound_port();
    CHECK(port > 0);

    /* #26a */
    std::string r26a = http_post_json(port, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Solve R3_PURE_DEER_26\"}],\"stream\":false}");
    CHECK(r26a.find("200 OK") != std::string::npos);
    CHECK(r26_deer_probes.load() == 1);
    CHECK(r26a.find("\"content\":\"PURE_DEER_42\"") != std::string::npos);

    /* #26b */
    std::string r26b = http_post_json(port, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Solve R3_PURE_CONT_26\"}],\"stream\":false}");
    CHECK(r26b.find("200 OK") != std::string::npos);
    CHECK(r26b.find("\"content\":\"PURE_CONT_42</\"") != std::string::npos);

    /* #26c */
    std::string r26c = http_post_json(port, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Solve R3_PURE_FORCED_26\"}],\"max_tokens\":4096,\"stream\":false}");
    CHECK(r26c.find("200 OK") != std::string::npos);
    CHECK(r26_forced_calls.load() == 1);
    CHECK(r26c.find("\"content\":\"PURE_FORCED_42\"") != std::string::npos);

    /* #26d */
    std::string r26d = http_post_json(port, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Solve R3_PURE_CASEA_26\"}],\"stream\":false}");
    CHECK(r26d.find("200 OK") != std::string::npos);
    CHECK(r26_casea_calls.load() == 1);
    CHECK(r26d.find("\"content\":\"PURE_CASEA_42\"") != std::string::npos);

    /* #26e: unclosed <think> tag is NOT reclassified as clean content */
    std::string r26e = http_post_json(port, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Solve R3_UNCLOSED_TAG_26\"}],\"stream\":false}");
    CHECK(r26e.find("200 OK") != std::string::npos);
    CHECK(r26e.find("\"content\":\"\"") != std::string::npos);

    /* #27: chunk ending in [/THINK] with empty content_part does NOT abort / rewind */
    uint64_t dc_before = gw.stats().deepconf_rewinds_total;
    std::string r27 = http_post_json(port, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Solve R3_EMPTY_CLOSE_27\"}],\"stream\":false}");
    CHECK(r27.find("200 OK") != std::string::npos);
    CHECK(r27.find("\"content\":\"AFTER_EMPTY_CLOSE_27\"") != std::string::npos);
    CHECK(gw.stats().deepconf_rewinds_total == dc_before);

    /* #28a: escaped literal inside delta.content is NOT mutated */
    std::string r28a = http_post_json(port,
        "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"R3_LG_ESCAPED_28\"}],"
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"x\"}}],\"stream\":true}");
    CHECK(r28a.find("200 OK") != std::string::npos);
    CHECK(r28a.find("example \\\"finish_reason\\\":\\\"loop_guard\\\"") != std::string::npos);
    CHECK(r28a.find("\"finish_reason\":\"stop\"") != std::string::npos);

    /* #28b: choices[0] escaped text preserved, choices[1] finish_reason rewritten */
    std::string r28b = http_post_json(port,
        "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"R3_LG_MULTI_28\"}],\"n\":2,\"stream\":true}");
    CHECK(r28b.find("200 OK") != std::string::npos);
    CHECK(r28b.find("keep \\\"finish_reason\\\":\\\"loop_guard\\\"") != std::string::npos);
    CHECK(r28b.find("\"index\":1,\"delta\":{\"content\":\"hit\"},\"finish_reason\":\"length\"") != std::string::npos);

    /* #28c: both choices[0] and choices[1] finish_reason rewritten */
    std::string r28c = http_post_json(port,
        "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"R3_LG_BOTH_28\"}],\"n\":2,\"stream\":true}");
    CHECK(r28c.find("200 OK") != std::string::npos);
    CHECK(r28c.find("loop_guard") == std::string::npos);
    CHECK(r28c.find("\"index\":0,\"delta\":{\"content\":\"a\"},\"finish_reason\":\"length\"") != std::string::npos);
    CHECK(r28c.find("\"index\":1,\"delta\":{\"content\":\"b\"},\"finish_reason\":\"length\"") != std::string::npos);

    /* #30: live_passthrough_sse suppresses usage-only chunk unless include_usage=true */
    std::string r30_off = http_post_json(port,
        "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"R3_LIVE_USAGE_30\"}],"
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"x\"}}],\"stream\":true}");
    CHECK(r30_off.find("200 OK") != std::string::npos);
    CHECK(r30_off.find("LIVE_OK") != std::string::npos);
    CHECK(r30_off.find("\"choices\":[]") == std::string::npos);
    CHECK(r30_off.find("\"usage\":") == std::string::npos);

    std::string r30_on = http_post_json(port,
        "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"R3_LIVE_USAGE_30\"}],"
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"x\"}}],\"stream\":true,\"stream_options\":{\"include_usage\":true}}");
    CHECK(r30_on.find("200 OK") != std::string::npos);
    CHECK(r30_on.find("LIVE_OK") != std::string::npos);
    CHECK(r30_on.find("\"choices\":[],\"usage\":") != std::string::npos);

    gw.stop();

    /* #29: Classic TtcGateway deliver_captured_stream stops draining immediately when cap.had_error is set */
    MockServer tmock;
    tmock.start([&](int cfd, const std::string&) {
        std::string hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Connection: close\r\n\r\n"
            "data: {\"error\":{\"message\":\"upstream boom\",\"type\":\"server_error\"}}\n\n";
        (void)::send(cfd, hdr.data(), hdr.size(), MSG_NOSIGNAL);
        /* Delay trailing chunk so an unfixed drain loop reads AFTER_ERROR */
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        const char tail[] =
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"AFTER_ERROR_29\"},\"finish_reason\":\"stop\"}]}\n\n"
            "data: [DONE]\n\n";
        (void)::send(cfd, tail, sizeof(tail) - 1, MSG_NOSIGNAL);
    });
    ocast::TtcGatewayConfig tcfg{};
    tcfg.listen_host = "127.0.0.1";
    tcfg.listen_port = 0;
    tcfg.in_process_telemetry = false;
    tcfg.upstream_timeout_sec = 2;
    tcfg.backend_host = "127.0.0.1";
    tcfg.backend_port = tmock.port;
    ocast::BundlePolicy bpol{};
    bpol.multi_stream_ttc.enabled = true;
    bpol.multi_stream_ttc.n_streams = 2;
    bpol.multi_stream_ttc.routes = {"python_backend"};
    bpol.route_names = {"math_formal", "general", "creative", "python_backend"};

    ocast::TtcGateway tgw;
    std::string terr;
    CHECK(tgw.start(tcfg, bpol, &terr));
    int tport = tgw.bound_port();
    CHECK(tport > 0);

    std::string r29_s = http_post_json(tport, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a poem err29\"}],\"stream\":true}");
    CHECK(r29_s.find("upstream boom") != std::string::npos);
    CHECK(r29_s.find("AFTER_ERROR_29") == std::string::npos);
    CHECK(r29_s.find("data: [DONE]") != std::string::npos);

    std::string r29_ns = http_post_json(tport, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a poem err29\"}],\"stream\":false}");
    CHECK(r29_ns.find("502 Bad Gateway") != std::string::npos);
    CHECK(r29_ns.find("AFTER_ERROR_29") == std::string::npos);

    tgw.stop();
}

void test_round4_regressions() {
    using namespace ocast::v7;
    /* #57: StreamCapture::final_answer() must return empty tail when </think> or [/think] closes with nothing after */
    CHECK(ocast::ttc_extract_final_answer_text("<think>reasoning</think>") == "");
    CHECK(ocast::ttc_extract_final_answer_text("<think>reasoning</think>   \n\t  ") == "");
    CHECK(ocast::ttc_extract_final_answer_text("[THINK]reasoning[/THINK]") == "");
    CHECK(ocast::ttc_extract_final_answer_text("[think]reasoning[/think]\n") == "");
    CHECK(ocast::ttc_extract_final_answer_text("<think></think>") == "");
    CHECK(ocast::ttc_extract_final_answer_text("<think>reasoning</think>\n42") == "42");
    CHECK(ocast::ttc_extract_final_answer_text("[think]reasoning[/think] ok") == "ok");
    CHECK(ocast::ttc_extract_final_answer_text("plain answer") == "plain answer");

    /* #55: raw_proxy_request() enforces upstream_timeout_sec idle deadline, disarms ticket, and unlocks prefill_handshake_mu */
    {
        int slfd = ::socket(AF_INET, SOCK_STREAM, 0);
        assert(slfd >= 0);
        int one = 1;
        ::setsockopt(slfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        struct sockaddr_in saddr{};
        saddr.sin_family = AF_INET;
        saddr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        saddr.sin_port = 0;
        assert(::bind(slfd, reinterpret_cast<struct sockaddr*>(&saddr), sizeof(saddr)) == 0);
        assert(::listen(slfd, 16) == 0);
        socklen_t salen = sizeof(saddr);
        assert(::getsockname(slfd, reinterpret_cast<struct sockaddr*>(&saddr), &salen) == 0);
        int sport = static_cast<int>(ntohs(saddr.sin_port));

        std::atomic<bool> stall_stop{ false };
        std::atomic<bool> stall_release{ false };
        std::vector<std::thread> stall_workers;
        std::thread stall_accept([&]() {
            while (!stall_stop.load(std::memory_order_acquire)) {
                struct timeval tv{0, 50000};
                fd_set rfds;
                FD_ZERO(&rfds);
                FD_SET(slfd, &rfds);
                if (::select(slfd + 1, &rfds, nullptr, nullptr, &tv) <= 0) continue;
                int cfd = ::accept(slfd, nullptr, nullptr);
                if (cfd < 0) continue;
                stall_workers.emplace_back([&, cfd]() {
                    std::string req;
                    char buf[4096];
                    size_t hend = std::string::npos;
                    size_t cl = 0;
                    while (true) {
                        ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
                        if (n <= 0) break;
                        req.append(buf, static_cast<size_t>(n));
                        if (hend == std::string::npos) {
                            hend = req.find("\r\n\r\n");
                            if (hend != std::string::npos) {
                                std::string hdr = req.substr(0, hend);
                                size_t cp = hdr.find("Content-Length:");
                                if (cp == std::string::npos) cp = hdr.find("content-length:");
                                if (cp != std::string::npos) {
                                    cl = static_cast<size_t>(std::strtoull(hdr.c_str() + cp + 15, nullptr, 10));
                                }
                            }
                        }
                        if (hend != std::string::npos && req.size() >= hend + 4 + cl) break;
                    }
                    std::string body = (hend != std::string::npos) ? req.substr(hend + 4, cl) : "";
                    if (body.find("R4_STALL_55") != std::string::npos) {
                        for (int i = 0; i < 40 && !stall_release.load(std::memory_order_acquire); ++i) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(100));
                        }
                        ::close(cfd);
                        return;
                    }
                    if (body.find("R4_PARTIAL_55") != std::string::npos) {
                        const char part[] = "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nConnection: close\r\n\r\nPARTIAL_55";
                        (void)::send(cfd, part, sizeof(part) - 1, MSG_NOSIGNAL);
                        for (int i = 0; i < 40 && !stall_release.load(std::memory_order_acquire); ++i) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(100));
                        }
                        ::close(cfd);
                        return;
                    }
                    const char ok[] =
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 27\r\nConnection: close\r\n\r\n"
                        "{\"ok\":true,\"id\":\"R4_OK_55\"}";
                    (void)::send(cfd, ok, sizeof(ok) - 1, MSG_NOSIGNAL);
                    ::close(cfd);
                });
            }
        });

        ocast::TtcGatewayConfig tcfg{};
        tcfg.listen_host = "127.0.0.1";
        tcfg.listen_port = 0;
        tcfg.in_process_telemetry = true;   /* exercises arm_guard + prefill_handshake_mu */
        tcfg.upstream_timeout_sec = 1;
        tcfg.backend_host = "127.0.0.1";
        tcfg.backend_port = sport;
        ocast::BundlePolicy bpol{};
        bpol.route_names = {"math_formal", "general", "creative", "python_backend"};

        ocast::TtcGateway tgw;
        std::string terr;
        CHECK(tgw.start(tcfg, bpol, &terr));
        int tport = tgw.bound_port();
        CHECK(tport > 0);

        auto t0 = std::chrono::steady_clock::now();
        std::string r55_stall = http_post_json(tport,
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"R4_STALL_55\"}],"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"fn\"}}]}");
        auto dt55 = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        CHECK(r55_stall.find("504 Gateway Timeout") != std::string::npos);
        CHECK(dt55 >= 800 && dt55 < 2500);

        /* Second request with guard flags must acquire prefill_handshake_mu without deadlocking. */
        std::string r55_ok = http_post_json(tport,
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"R4_RECOVER_55\"}],"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"fn\"}}]}");
        CHECK(r55_ok.find("200 OK") != std::string::npos);
        CHECK(r55_ok.find("R4_OK_55") != std::string::npos);

        /* Partial response followed by stall must NOT corrupt stream with 504 JSON. */
        auto tp0 = std::chrono::steady_clock::now();
        std::string r55_part = http_post_json(tport,
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"R4_PARTIAL_55\"}],"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"fn\"}}]}");
        auto dtp = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - tp0).count();
        CHECK(r55_part.find("PARTIAL_55") != std::string::npos);
        CHECK(r55_part.find("504 Gateway Timeout") == std::string::npos);
        CHECK(dtp >= 800 && dtp < 2500);

        stall_release.store(true, std::memory_order_release);
        stall_stop.store(true, std::memory_order_release);
        ::shutdown(slfd, SHUT_RDWR);
        ::close(slfd);
        stall_accept.join();
        for (auto& sw : stall_workers) sw.join();
        tgw.stop();
    }

    /* #56: Rapid start/request/stop cycles on both V7LiveGateway and TtcGateway (clean drain, no UAF). */
    {
        MockServer fast_mock;
        fast_mock.start([](int cfd, const std::string&) {
            const char ok[] =
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\nConnection: close\r\n\r\n"
                "{\"ok\":true}";
            (void)::send(cfd, ok, sizeof(ok) - 1, MSG_NOSIGNAL);
        });
        for (int iter = 0; iter < 20; ++iter) {
            V7GatewayConfig vcfg{};
            vcfg.listen_host = "127.0.0.1";
            vcfg.listen_port = 0;
            vcfg.backend_host = "127.0.0.1";
            vcfg.backend_port = fast_mock.port;
            V7LiveGateway vgw;
            std::string verr;
            CHECK(vgw.start(vcfg, &verr));
            int vp = vgw.bound_port();
            std::thread req_thr([vp]() {
                (void)http_send_raw(vp, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            });
            std::thread req_thr2([vp]() {
                (void)http_send_raw(vp, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            });
            req_thr.join();
            vgw.stop();
            req_thr2.join();
        }
        for (int iter = 0; iter < 20; ++iter) {
            ocast::TtcGatewayConfig tcfg{};
            tcfg.listen_host = "127.0.0.1";
            tcfg.listen_port = 0;
            tcfg.in_process_telemetry = false;
            tcfg.upstream_timeout_sec = 2;
            tcfg.backend_host = "127.0.0.1";
            tcfg.backend_port = fast_mock.port;
            ocast::BundlePolicy bpol{};
            ocast::TtcGateway tgw;
            std::string terr;
            CHECK(tgw.start(tcfg, bpol, &terr));
            int tp = tgw.bound_port();
            std::thread req_thr([tp]() {
                (void)http_send_raw(tp, "GET /_opencast/ttc/stats HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            });
            std::thread req_thr2([tp]() {
                (void)http_send_raw(tp, "GET /_opencast/ttc/stats HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            });
            req_thr.join();
            tgw.stop();
            req_thr2.join();
        }
    }

    /* #58: Saturate kMaxConcurrentWorkers (64) and verify 503 overload returns promptly without stalling. */
    auto run_overload_check = [](bool test_ttc) {
        constexpr int kWorkers = 64;
        int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
        assert(lfd >= 0);
        int one = 1;
        ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;
        assert(::bind(lfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0);
        assert(::listen(lfd, 128) == 0);
        socklen_t alen = sizeof(addr);
        assert(::getsockname(lfd, reinterpret_cast<struct sockaddr*>(&addr), &alen) == 0);
        int mport = static_cast<int>(ntohs(addr.sin_port));

        std::atomic<bool> stop_mock{ false };
        std::atomic<bool> release_gate{ false };
        std::atomic<int> in_backend{ 0 };
        std::mutex held_mu;
        std::vector<std::thread> mock_workers;

        std::thread accept_mock([&]() {
            while (!stop_mock.load(std::memory_order_acquire)) {
                struct timeval tv{0, 50000};
                fd_set rfds;
                FD_ZERO(&rfds);
                FD_SET(lfd, &rfds);
                if (::select(lfd + 1, &rfds, nullptr, nullptr, &tv) <= 0) continue;
                int cfd = ::accept(lfd, nullptr, nullptr);
                if (cfd < 0) continue;
                std::lock_guard<std::mutex> lk(held_mu);
                mock_workers.emplace_back([&, cfd]() {
                    char buf[2048];
                    (void)::recv(cfd, buf, sizeof(buf), 0);
                    in_backend.fetch_add(1, std::memory_order_relaxed);
                    while (!release_gate.load(std::memory_order_acquire)) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(10));
                    }
                    const char ok[] =
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\nConnection: close\r\n\r\n"
                        "{\"ok\":true}";
                    (void)::send(cfd, ok, sizeof(ok) - 1, MSG_NOSIGNAL);
                    ::close(cfd);
                });
            }
        });

        int gw_port = 0;
        V7LiveGateway vgw;
        ocast::TtcGateway tgw;
        if (test_ttc) {
            ocast::TtcGatewayConfig tcfg{};
            tcfg.listen_host = "127.0.0.1";
            tcfg.listen_port = 0;
            tcfg.in_process_telemetry = false;
            tcfg.upstream_timeout_sec = 10;
            tcfg.backend_host = "127.0.0.1";
            tcfg.backend_port = mport;
            ocast::BundlePolicy bpol{};
            std::string err;
            CHECK(tgw.start(tcfg, bpol, &err));
            gw_port = tgw.bound_port();
        } else {
            V7GatewayConfig vcfg{};
            vcfg.listen_host = "127.0.0.1";
            vcfg.listen_port = 0;
            vcfg.backend_host = "127.0.0.1";
            vcfg.backend_port = mport;
            std::string err;
            CHECK(vgw.start(vcfg, &err));
            gw_port = vgw.bound_port();
        }
        CHECK(gw_port > 0);

        std::atomic<int> ok_count{ 0 };
        std::vector<std::thread> clients;
        clients.reserve(kWorkers);
        const std::string v7_body = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hold58\"}]}";
        const std::string hold_req = test_ttc
            ? "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
            : ("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
               "Content-Type: application/json\r\nContent-Length: " +
               std::to_string(v7_body.size()) + "\r\nConnection: close\r\n\r\n" + v7_body);

        for (int i = 0; i < kWorkers; ++i) {
            clients.emplace_back([&, gw_port]() {
                std::string resp = http_send_raw(gw_port, hold_req);
                if (resp.find("200 OK") != std::string::npos) {
                    ok_count.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        /* Wait until all 64 workers are blocked inside the mock backend (bounded wait). */
        for (int i = 0; i < 200 && in_backend.load(std::memory_order_relaxed) < kWorkers; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(in_backend.load(std::memory_order_relaxed) == kWorkers);

        /* 65th request must receive 503 promptly without holding workers_mu / stalling. */
        auto t0 = std::chrono::steady_clock::now();
        std::string r503 = http_send_raw(gw_port, hold_req);
        auto dt503 = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        CHECK(r503.find("503 Service Unavailable") != std::string::npos);
        CHECK(dt503 < 1000);

        /* Release all 64 backend handlers and verify every in-flight worker completes cleanly. */
        release_gate.store(true, std::memory_order_release);
        for (auto& c : clients) c.join();
        if (test_ttc) {
            CHECK(ok_count.load() == kWorkers);
            /* Confirm slot reclamation after drain. */
            std::string rafter = http_send_raw(gw_port, hold_req);
            CHECK(rafter.find("200 OK") != std::string::npos);
            tgw.stop();
        } else {
            /* V7LiveGateway expects SSE/chat JSON from backend; verify no hang and post-drain health 200 OK. */
            std::string rafter = http_send_raw(gw_port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            CHECK(rafter.find("200 OK") != std::string::npos);
            vgw.stop();
        }

        stop_mock.store(true, std::memory_order_release);
        ::shutdown(lfd, SHUT_RDWR);
        ::close(lfd);
        accept_mock.join();
        for (auto& mw : mock_workers) mw.join();
    };
    run_overload_check(/*test_ttc=*/false);
    run_overload_check(/*test_ttc=*/true);
}

void test_round5_regressions() {
    /* 1. Out-of-range float-to-int64 JSON parsing (1e30, 99999999999999999999) and INT64_MAX seed wraparound */
    {
        std::mutex seen_mu;
        std::vector<std::string> seen_seeds;
        std::atomic<int> call_idx{ 0 };
        MockServer r5_mock;
        r5_mock.start([&](int cfd, const std::string& body) {
            /* Extract "seed":<num> if present */
            size_t sp = body.find("\"seed\":");
            if (sp != std::string::npos) {
                size_t st = sp + 7;
                while (st < body.size() && (body[st] == ' ' || body[st] == '\t')) ++st;
                size_t en = st;
                while (en < body.size() && (body[en] == '-' || (body[en] >= '0' && body[en] <= '9') ||
                                            body[en] == '.' || body[en] == 'e' || body[en] == 'E' ||
                                            body[en] == '+')) {
                    ++en;
                }
                std::lock_guard<std::mutex> lk(seen_mu);
                seen_seeds.push_back(body.substr(st, en - st));
            }
            /* Trigger judge synthesis by emitting two distinct answers across branches */
            if (body.find("independent candidate solutions") != std::string::npos) {
                send_sse_resp(cfd,
                    "data: {\"id\":\"j1\",\"model\":\"m\",\"created\":1e30,"
                    "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"FINAL_SYNTH_R5\"},\"finish_reason\":\"stop\"}],"
                    "\"usage\":{\"prompt_tokens\":1e30,\"completion_tokens\":99999999999999999999,"
                    "\"prompt_tokens_details\":{\"cached_tokens\":1e30},"
                    "\"completion_tokens_details\":{\"reasoning_tokens\":1e30}}}\n\n"
                    "data: [DONE]\n\n");
                return;
            }
            int idx = call_idx.fetch_add(1, std::memory_order_relaxed);
            std::string ans = (idx % 2 == 0) ? "BRANCH_A_R5" : "BRANCH_B_R5";
            send_sse_resp(cfd,
                "data: {\"id\":\"b" + std::to_string(idx) + "\",\"model\":\"m\",\"created\":1e30,"
                "\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"think step\"},\"finish_reason\":null}]}\n\n"
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + ans + "\"},\"finish_reason\":\"stop\"}],"
                "\"usage\":{\"prompt_tokens\":1e30,\"completion_tokens\":99999999999999999999}}\n\n"
                "data: [DONE]\n\n");
        });

        ocast::TtcGatewayConfig tcfg{};
        tcfg.listen_host = "127.0.0.1";
        tcfg.listen_port = 0;
        tcfg.in_process_telemetry = false;
        tcfg.upstream_timeout_sec = 5;
        tcfg.backend_host = "127.0.0.1";
        tcfg.backend_port = r5_mock.port;
        ocast::BundlePolicy bpol{};
        bpol.multi_stream_ttc.enabled = true;
        bpol.multi_stream_ttc.n_streams = 2;
        bpol.multi_stream_ttc.trigger_think_tokens = 1;
        bpol.multi_stream_ttc.mode = "synthesize";
        bpol.multi_stream_ttc.synth_temperature = 0.7f;
        bpol.multi_stream_ttc.diverse_branches = false;
        bpol.multi_stream_ttc.deepconf_rank = false;
        bpol.multi_stream_ttc.canonical_fast_exit = false;
        bpol.multi_stream_ttc.routes = {"python_backend"};
        bpol.route_names = {"math_formal", "general", "creative", "python_backend"};

        ocast::TtcGateway tgw;
        std::string terr;
        CHECK(tgw.start(tcfg, bpol, &terr));
        int tport = tgw.bound_port();
        CHECK(tport > 0);

        /* (a) Huge float max_tokens=1e30, top_k=1e30, seed=99999999999999999999, plus created=1e30 in SSE */
        std::string r_huge = http_post_json(tport,
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a python function huge_r5\"}],"
            "\"max_tokens\":1e30,\"top_k\":1e30,\"seed\":99999999999999999999,\"stream\":false}");
        CHECK(r_huge.find("200 OK") != std::string::npos);
        CHECK(r_huge.find("FINAL_SYNTH_R5") != std::string::npos);
        {
            std::lock_guard<std::mutex> lk(seen_mu);
            /* Fallback default seed is 42 -> sibling gets 43, judge gets 1039 */
            bool saw_43 = false, saw_1039 = false;
            for (const auto& s : seen_seeds) {
                if (s == "43") saw_43 = true;
                if (s == "1039") saw_1039 = true;
            }
            CHECK(saw_43);
            CHECK(saw_1039);
            seen_seeds.clear();
        }

        /* (b) n=1e30 must NOT bypass multi-choice guard (treated as n>1 -> raw passthrough, single backend call) */
        call_idx.store(0, std::memory_order_relaxed);
        std::string r_n_huge = http_post_json(tport,
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a python function n_huge_r5\"}],"
            "\"n\":1e30,\"stream\":false}");
        CHECK(r_n_huge.find("200 OK") != std::string::npos);
        CHECK(call_idx.load() == 1);

        /* (c) seed=INT64_MAX wraps cleanly via uint64_t arithmetic (no signed overflow UB) */
        call_idx.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(seen_mu);
            seen_seeds.clear();
        }
        std::string r_imax = http_post_json(tport,
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a python function imax_r5\"}],"
            "\"seed\":9223372036854775807,\"stream\":false}");
        CHECK(r_imax.find("200 OK") != std::string::npos);
        CHECK(r_imax.find("FINAL_SYNTH_R5") != std::string::npos);
        {
            std::lock_guard<std::mutex> lk(seen_mu);
            const std::string exp_sib = std::to_string(
                static_cast<int64_t>(static_cast<uint64_t>(INT64_MAX) + 1ULL));
            const std::string exp_judge = std::to_string(
                static_cast<int64_t>(static_cast<uint64_t>(INT64_MAX) + 997ULL));
            bool saw_sib = false, saw_judge = false;
            for (const auto& s : seen_seeds) {
                if (s == exp_sib) saw_sib = true;
                if (s == exp_judge) saw_judge = true;
            }
            CHECK(saw_sib);
            CHECK(saw_judge);
        }

        tgw.stop();
    }

    /* 2. SO_SNDTIMEO on accepted TtcGateway client_fd: stalled zero-window client must not hang stop() */
    {
        const std::string big_payload(8u * 1024u * 1024u, 'Z');
        const std::string big_resp =
            "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: " +
            std::to_string(big_payload.size()) + "\r\nConnection: close\r\n\r\n" + big_payload;
        MockServer big_mock;
        big_mock.start([&](int cfd, const std::string&) {
            size_t off = 0;
            while (off < big_resp.size()) {
                ssize_t w = ::send(cfd, big_resp.data() + off, big_resp.size() - off, MSG_NOSIGNAL);
                if (w <= 0) break;
                off += static_cast<size_t>(w);
            }
        });

        ocast::TtcGatewayConfig tcfg{};
        tcfg.listen_host = "127.0.0.1";
        tcfg.listen_port = 0;
        tcfg.in_process_telemetry = false;
        tcfg.upstream_timeout_sec = 30;
        tcfg.backend_host = "127.0.0.1";
        tcfg.backend_port = big_mock.port;
        ocast::BundlePolicy bpol{};

        ocast::TtcGateway tgw;
        std::string terr;
        CHECK(tgw.start(tcfg, bpol, &terr));
        int tport = tgw.bound_port();
        CHECK(tport > 0);

        int cfd = ::socket(AF_INET, SOCK_STREAM, 0);
        assert(cfd >= 0);
        int tiny_rcv = 4096;
        ::setsockopt(cfd, SOL_SOCKET, SO_RCVBUF, &tiny_rcv, sizeof(tiny_rcv));
        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons(static_cast<uint16_t>(tport));
        assert(::connect(cfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0);
        const char get_req[] = "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
        (void)::send(cfd, get_req, sizeof(get_req) - 1, MSG_NOSIGNAL);

        /* Let the gateway fill the client's receive buffer and enter blocking ::send(). */
        std::this_thread::sleep_for(std::chrono::milliseconds(300));

        auto t0 = std::chrono::steady_clock::now();
        tgw.stop();
        auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        ::close(cfd);

        /* With 5s SO_SNDTIMEO and &stopping, stop() must finish well before the 30s upstream timeout. */
        CHECK(dt_ms < 8000);
    }
}

void test_proxy_cli_flags() {
    /* Compile check/CLI smoke only if binary exists in /tmp or build/ */
    const char* bin = "/tmp/ocast_ttc_proxy_test_bin";
    if (::access(bin, X_OK) != 0) return;

    /* --v7-proxy-only must ignore OPENCAST_LIVE_CTRL even if pointing to nonexistent file */
    int rc_bad = std::system("/tmp/ocast_ttc_proxy_test_bin --deer-probe-max-tokens 0 >/dev/null 2>&1");
    CHECK(WIFEXITED(rc_bad) && WEXITSTATUS(rc_bad) == 2);

    int rc_min_bad = std::system("/tmp/ocast_ttc_proxy_test_bin --deer-min-think -1 >/dev/null 2>&1");
    CHECK(WIFEXITED(rc_min_bad) && WEXITSTATUS(rc_min_bad) == 2);

    int rc_conflict = std::system("/tmp/ocast_ttc_proxy_test_bin --bundle a.ocast --v7-proxy-only >/dev/null 2>&1");
    CHECK(WIFEXITED(rc_conflict) && WEXITSTATUS(rc_conflict) == 2);

    /* Explicit --bundle overrides env OPENCAST_LIVE_CTRL (fails loading bundle, NOT live_ctrl!) */
    std::string cmd = "OPENCAST_LIVE_CTRL=/nonexistent_ctrl.bin " + std::string(bin) +
                      " --bundle /nonexistent_bundle.ocast 2>&1 | grep -q \"nonexistent_bundle.ocast\"";
    CHECK(std::system(cmd.c_str()) == 0);

    /* --v7-proxy-only with env OPENCAST_LIVE_CTRL must NOT fail on nonexistent_ctrl.bin */
    std::string cmd2 = "timeout 0.4s env OPENCAST_LIVE_CTRL=/nonexistent_ctrl.bin " + std::string(bin) +
                       " --v7-proxy-only --listen 127.0.0.1:0 --deer-probe-max-tokens 1536 --deer-min-think 4000 2>&1 | grep -q \"<proxy-only>\"";
    CHECK(std::system(cmd2.c_str()) == 0);
}

void test_force_close_think_prefill() {
    using namespace ocast::v7;
    std::atomic<int> seen_probe_closed{ 0 };
    std::atomic<int> seen_cont_open{ 0 };
    std::atomic<int> seen_s1_closed{ 0 };

    auto reply_sse = [](int cfd, const std::string& sse) {
        std::string hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Connection: close\r\n\r\n" + sse;
        size_t off = 0;
        while (off < hdr.size()) {
            ssize_t n = ::send(cfd, hdr.data() + off, hdr.size() - off, MSG_NOSIGNAL);
            if (n <= 0) break;
            off += static_cast<size_t>(n);
        }
    };

    MockServer up;
    up.start([&](int cfd, const std::string& body) {
        const bool is_probe = body.find("I have enough to give the final answer now.") != std::string::npos;
        const bool is_s1    = body.find("I have reached my thinking budget") != std::string::npos;
        const bool has_prefill = body.find("\"reasoning_content\":\"") != std::string::npos;
        const bool has_close_nl = body.find("\"content\":\"\\n\"") != std::string::npos;
        const bool has_open_empty = body.find("\"content\":\"\"") != std::string::npos;

        if (is_probe) {
            if (has_close_nl) seen_probe_closed.fetch_add(1);
            reply_sse(cfd,
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial\"},\"finish_reason\":\"length\"}]}\n\n"
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":384,\"total_tokens\":394}}\n\n"
                "data: [DONE]\n\n");
            return;
        }
        if (is_s1) {
            if (has_close_nl) seen_s1_closed.fetch_add(1);
            reply_sse(cfd,
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"FINAL_FORCED_42\"},\"finish_reason\":\"stop\"}]}\n\n"
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":8,\"total_tokens\":20}}\n\n"
                "data: [DONE]\n\n");
            return;
        }
        if (has_prefill) {
            if (has_open_empty) seen_cont_open.fetch_add(1);
            std::string body_sse;
            for (int i = 0; i < 60; ++i) {
                body_sse += "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"still thinking hard about edge case...\"},\"finish_reason\":null}]}\n\n";
            }
            body_sse += "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
                        "data: [DONE]\n\n";
            reply_sse(cfd, body_sse);
            return;
        }
        reply_sse(cfd,
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"Step one reasoning analysis.\"},\"finish_reason\":null}]}\n\n"
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"\\nWait, let me verify.\"},\"finish_reason\":null}]}\n\n"
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
            "data: [DONE]\n\n");
    });

    V7GatewayConfig cfg;
    cfg.listen_host = "127.0.0.1";
    cfg.listen_port = 0;
    cfg.backend_host = "127.0.0.1";
    cfg.backend_port = up.port;
    cfg.deer_early_exit = true;
    cfg.cost_aware_deer_eat = false;
    cfg.deer_min_think_tok = 4;
    cfg.deer_max_probes = 1;
    cfg.deer_probe_max_tokens = 384;
    cfg.s1_budget_forcing = true;
    cfg.s1_think_cap_ratio = 0.08;
    cfg.s1_min_answer_tokens = 512;
    cfg.deepconf_backtrack = false;
    cfg.struct_guard = false;
    cfg.creative_stock_bypass = false;

    V7LiveGateway gw;
    std::string err;
    CHECK(gw.start(cfg, &err));
    int port = gw.bound_port();
    CHECK(port > 0);

    std::string req = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Solve x\"}],\"max_tokens\":4096,\"stream\":false}";
    std::string resp = http_post_json(port, req);
    CHECK(resp.find("FINAL_FORCED_42") != std::string::npos);
    CHECK(resp.find("\"finish_reason\":\"stop\"") != std::string::npos);
    CHECK(seen_probe_closed.load() == 1);
    CHECK(seen_cont_open.load() == 1);
    CHECK(seen_s1_closed.load() == 1);

    gw.stop();
}

void test_deer_router_p_last_end_to_end() {
    using namespace ocast::v7;
    std::string dir = "/tmp/ocast_deer_router_test_" + std::to_string(static_cast<long>(::getpid()));
    ::mkdir(dir.c_str(), 0755);
    std::string ctrl_p  = dir + "/live_ctrl.bin";
    std::string telem_p = dir + "/live_telem.bin";
    std::string json_p  = dir + "/deer_router.json";

    /* 1. Write deer_router.json: w[0] = +3.0, bias = 12.0 -> p_last=+e0 gives 15.0 (DEEP), -e0 gives 9.0 (FAST) */
    {
        std::ostringstream js;
        js << "{\"bias\":12.0,\"fast_max_log2_tok\":11.0,\"med_max_log2_tok\":13.5,"
           << "\"fast_min_think\":40,\"med_min_think\":3000,\"deep_min_think\":8000,"
           << "\"fast_conf_thr\":-0.25,\"med_conf_thr\":-0.18,\"deep_conf_thr\":-0.08,"
           << "\"fast_max_probes\":2,\"med_max_probes\":2,\"deep_max_probes\":2,\"w\":[3.0";
        for (int i = 1; i < ocast::v4::kProjDim; ++i) js << ",0.0";
        js << "]}";
        FILE* f = std::fopen(json_p.c_str(), "wb");
        assert(f != nullptr);
        std::string s = js.str();
        assert(std::fwrite(s.data(), 1, s.size(), f) == s.size());
        std::fclose(f);
    }

    DeerRouterConfig rcfg{};
    std::string derr;
    CHECK(load_deer_router_json(json_p, &rcfg, &derr));
    CHECK(rcfg.enabled);

    float p_fast[ocast::v4::kProjDim]{};
    float p_deep[ocast::v4::kProjDim]{};
    p_fast[0] = -2.0f; /* unit -> -1.0 -> pred = 9.0 -> FAST */
    p_deep[0] =  2.0f; /* unit -> +1.0 -> pred = 15.0 -> DEEP */
    auto df = eval_deer_router(rcfg, p_fast);
    auto dd = eval_deer_router(rcfg, p_deep);
    CHECK(df.tier == 0 && df.min_think_tok == 40);
    CHECK(dd.tier == 2 && dd.min_think_tok == 8000);

    /* 2. Init live_ctrl.bin + live_telem.bin */
    ocast::v4::LiveCtrlBlock cb{};
    cb.magic = ocast::v4::kCtrlMagic;
    cb.version = ocast::v4::kProtoVer;
    cb.ctrl_seq = 1;
    cb.flags = ocast::v4::kFlagMasterEnable | ocast::v4::kFlagLogThinkProj;
    CHECK(ocast::v4::save_live_ctrl_atomic(ctrl_p, cb));

    auto write_telem_tag = [&](uint32_t tag, float p0) {
        ocast::v4::LiveTelemBlock tb{};
        tb.magic = ocast::v4::kTelemMagic;
        tb.version = ocast::v4::kProtoVer;
        tb.telem_seq = tag;
        tb.prompt_ring_head = 1;
        tb.prompts[0].seq_id = 1;
        tb.prompts[0].req_tag = tag;
        tb.prompts[0].p_last[0] = p0;
        FILE* f = std::fopen(telem_p.c_str(), "wb");
        assert(f != nullptr);
        assert(std::fwrite(&tb, 1, sizeof(tb), f) == sizeof(tb));
        std::fclose(f);
    };

    write_telem_tag(77u, -1.0f);
    float out_p[ocast::v4::kProjDim]{};
    CHECK(lookup_prompt_p_last_by_tag(telem_p, 77u, out_p));
    CHECK(out_p[0] < -0.5f);
    CHECK(!lookup_prompt_p_last_by_tag(telem_p, 78u, out_p));

    /* 3. End-to-end gateway: FAST request (tag=1 -> -1.0) triggers DEER at ~50 tok; DEEP request (tag=3 -> +1.0) does NOT! */
    std::atomic<int> deer_probes{ 0 };
    auto reply_sse = [](int cfd, const std::string& sse) {
        std::string hdr =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n" + sse;
        size_t off = 0;
        while (off < hdr.size()) {
            ssize_t n = ::send(cfd, hdr.data() + off, hdr.size() - off, MSG_NOSIGNAL);
            if (n <= 0) break;
            off += static_cast<size_t>(n);
        }
    };

    MockServer up;
    up.start([&](int cfd, const std::string& body) {
        if (body.find("I have enough to give the final answer now.") != std::string::npos) {
            deer_probes.fetch_add(1);
            reply_sse(cfd,
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"FAST_EARLY_EXIT_OK\"},\"logprobs\":{\"content\":[{\"logprob\":-0.02,\"top_logprobs\":[{\"logprob\":-0.02},{\"logprob\":-5.0}]}]},\"finish_reason\":\"stop\"}]}\n\n"
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15}}\n\n"
                "data: [DONE]\n\n");
            return;
        }
        /* Read latest enqueued req_seq from live_ctrl.bin and mirror it into live_telem.bin */
        ocast::v4::LiveCtrlBlock cur{};
        if (ocast::v4::load_live_ctrl_file(ctrl_p, &cur) && cur.req_queue_head > 0) {
            const uint32_t idx = (cur.req_queue_head - 1u) % static_cast<uint32_t>(ocast::v4::kReqQueueCap);
            const uint32_t tag = static_cast<uint32_t>(cur.req_queue[idx].req_seq & 0xFFFFFFFFu);
            const bool want_deep = (body.find("DEEP_TASK") != std::string::npos);
            write_telem_tag(tag, want_deep ? 1.0f : -1.0f);
        }
        std::string sse;
        for (int k = 0; k < 20; ++k) {
            sse += "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"Thinking step chunk number here.\"},\"finish_reason\":null}]}\n\n";
        }
        sse += "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"\\nWait, let me check again.\"},\"finish_reason\":null}]}\n\n";
        sse += "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"FULL_DEEP_ANSWER\"},\"finish_reason\":\"stop\"}]}\n\n";
        sse += "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":180,\"total_tokens\":190}}\n\n";
        sse += "data: [DONE]\n\n";
        reply_sse(cfd, sse);
    });

    V7GatewayConfig cfg;
    cfg.listen_host = "127.0.0.1";
    cfg.listen_port = 0;
    cfg.backend_host = "127.0.0.1";
    cfg.backend_port = up.port;
    cfg.live_ctrl_path = ctrl_p;
    cfg.live_telem_path = telem_p;
    cfg.deer_router = rcfg;
    cfg.preserve_base_policy = true;
    cfg.deer_early_exit = true;
    cfg.cost_aware_deer_eat = true;
    cfg.deer_min_think_tok = 6000; /* static default is 6000; FAST router lowers it to 40! */
    cfg.s1_budget_forcing = false;
    cfg.deepconf_backtrack = false;
    cfg.struct_guard = false;
    cfg.creative_stock_bypass = false;

    V7LiveGateway gw;
    std::string gerr;
    CHECK(gw.start(cfg, &gerr));
    int port = gw.bound_port();
    CHECK(port > 0);

    std::string r_fast = http_post_json(port, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"FAST_TASK\"}],\"max_tokens\":4096,\"stream\":false}");
    CHECK(r_fast.find("FAST_EARLY_EXIT_OK") != std::string::npos);

    std::string r_deep = http_post_json(port, "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"DEEP_TASK\"}],\"max_tokens\":4096,\"stream\":false}");
    CHECK(r_deep.find("FULL_DEEP_ANSWER") != std::string::npos);

    auto st = gw.stats();
    CHECK(deer_probes.load() == 1);
    CHECK(st.deer_routed_fast_total == 1);
    CHECK(st.deer_routed_deep_total == 1);
    CHECK(st.deer_accepted_total == 1);

    gw.stop();
    std::remove(ctrl_p.c_str());
    std::remove((ctrl_p + ".lock").c_str());
    std::remove(telem_p.c_str());
    std::remove(json_p.c_str());
    ::rmdir(dir.c_str());
}

void test_chat_template_kwargs_and_tool_safe_ttc() {
    using namespace ocast::v7;
    std::atomic<int> saw_ctk{ 0 };
    std::atomic<int> saw_tool_deer_probe{ 0 };
    std::atomic<int> saw_tool_s1_wrap{ 0 };
    std::atomic<int> bad_probe_count{ 0 };

    auto reply_sse = [](int cfd, const std::string& sse) {
        std::string hdr =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n" + sse;
        size_t off = 0;
        while (off < hdr.size()) {
            ssize_t n = ::send(cfd, hdr.data() + off, hdr.size() - off, MSG_NOSIGNAL);
            if (n <= 0) break;
            off += static_cast<size_t>(n);
        }
    };

    MockServer up;
    up.start([&](int cfd, const std::string& body) {
        if (body.find("\"chat_template_kwargs\":{\"enable_thinking\":true,\"interleave\":true}") != std::string::npos) {
            saw_ctk.fetch_add(1);
        }
        /* Case 1: tool-safe DEER probe with valid JSON tool_calls + leaked XML content + cached_tokens */
        if (body.find("TOOL_DEER_GOOD") != std::string::npos) {
            if (body.find("call the next tool now.") != std::string::npos) {
                saw_tool_deer_probe.fetch_add(1);
                CHECK(body.find("\"content\":\"\\n\"") != std::string::npos);
                reply_sse(cfd,
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"<function=read_file>\\n<parameter=path>Cargo.toml</parameter>\\n</function>\",\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"Cargo.toml\\\"}\"}}]},\"logprobs\":{\"content\":[{\"logprob\":-0.02,\"top_logprobs\":[{\"logprob\":-0.02},{\"logprob\":-5.0}]}]},\"finish_reason\":\"tool_calls\"}]}\n\n"
                    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1000,\"completion_tokens\":20,\"total_tokens\":1020,\"prompt_tokens_details\":{\"cached_tokens\":850}}}\n\n"
                    "data: [DONE]\n\n");
                return;
            }
            std::string sse;
            for (int k = 0; k < 20; ++k) {
                sse += "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"Analyzing rust crate dependencies carefully here.\"},\"finish_reason\":null}]}\n\n";
            }
            sse += "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"\\nWait, let me double-check.\"},\"finish_reason\":null}]}\n\n";
            sse += "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"SHOULD_NOT_REACH\"},\"finish_reason\":\"stop\"}]}\n\n";
            sse += "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1000,\"completion_tokens\":200,\"total_tokens\":1200,\"prompt_tokens_details\":{\"cached_tokens\":850}}}\n\n";
            sse += "data: [DONE]\n\n";
            reply_sse(cfd, sse);
            return;
        }
        /* Case 2: tool-safe DEER rejects truncated/invalid JSON tool_calls and continues to valid completion */
        if (body.find("TOOL_DEER_BADJSON") != std::string::npos) {
            if (body.find("call the next tool now.") != std::string::npos) {
                bad_probe_count.fetch_add(1);
                reply_sse(cfd,
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_bad\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"TRUNC\"}}]},\"logprobs\":{\"content\":[{\"logprob\":-0.01,\"top_logprobs\":[{\"logprob\":-0.01},{\"logprob\":-6.0}]}]},\"finish_reason\":\"tool_calls\"}]}\n\n"
                    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":500,\"completion_tokens\":10,\"total_tokens\":510}}\n\n"
                    "data: [DONE]\n\n");
                return;
            }
            if (body.find("\"role\":\"assistant\"") != std::string::npos) {
                reply_sse(cfd,
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_ok\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"src/lib.rs\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n"
                    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":520,\"completion_tokens\":15,\"total_tokens\":535}}\n\n"
                    "data: [DONE]\n\n");
                return;
            }
            std::string sse;
            for (int k = 0; k < 20; ++k) {
                sse += "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"Checking crate layout and module structure here.\"},\"finish_reason\":null}]}\n\n";
            }
            sse += "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"\\nWait, let me verify.\"},\"finish_reason\":null}]}\n\n";
            sse += "data: [DONE]\n\n";
            reply_sse(cfd, sse);
            return;
        }
        /* Case 3: tool-safe s1 budget forcing concludes with valid tool_calls */
        if (body.find("TOOL_S1_WRAP") != std::string::npos) {
            if (body.find("final answer or tool call.") != std::string::npos) {
                saw_tool_s1_wrap.fetch_add(1);
                CHECK(body.find("\"content\":\"\\n\"") != std::string::npos);
                reply_sse(cfd,
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_s1\",\"type\":\"function\",\"function\":{\"name\":\"run_tests\",\"arguments\":\"{\\\"pkg\\\":\\\"core\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n"
                    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":600,\"completion_tokens\":12,\"total_tokens\":612}}\n\n"
                    "data: [DONE]\n\n");
                return;
            }
            std::string sse;
            for (int k = 0; k < 500; ++k) {
                sse += "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"0123456789abcdef0123456789abcdef\"},\"finish_reason\":null}]}\n\n";
            }
            sse += "data: [DONE]\n\n";
            reply_sse(cfd, sse);
            return;
        }
        reply_sse(cfd,
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"OK\"},\"finish_reason\":\"stop\"}]}\n\n"
            "data: [DONE]\n\n");
    });

    V7GatewayConfig cfg;
    cfg.listen_host = "127.0.0.1";
    cfg.listen_port = 0;
    cfg.backend_host = "127.0.0.1";
    cfg.backend_port = up.port;
    cfg.tool_ttc_enabled = true;
    cfg.deer_early_exit = true;
    cfg.cost_aware_deer_eat = true;
    cfg.deer_min_think_tok = 40;
    cfg.deer_max_probes = 1;
    cfg.s1_budget_forcing = true;
    cfg.s1_think_cap_ratio = 0.50;
    cfg.s1_min_answer_tokens = 1024;
    cfg.deepconf_backtrack = false;
    cfg.struct_guard = false;
    cfg.creative_stock_bypass = false;

    V7LiveGateway gw;
    std::string gerr;
    CHECK(gw.start(cfg, &gerr));
    int port = gw.bound_port();
    CHECK(port > 0);

    const std::string tool_def = "[{\"type\":\"function\",\"function\":{\"name\":\"read_file\"}}]";

    /* 1. Good tool-safe DEER + chat_template_kwargs + leaked XML stripped + cached_tokens preserved */
    std::string r1 = http_post_json(port,
        "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"TOOL_DEER_GOOD\"}],"
        "\"tools\":" + tool_def + ",\"max_tokens\":4096,\"stream\":false,"
        "\"chat_template_kwargs\":{\"enable_thinking\":true,\"interleave\":true}}");
    CHECK(r1.find("\"finish_reason\":\"tool_calls\"") != std::string::npos);
    CHECK(r1.find("Cargo.toml") != std::string::npos);
    CHECK(r1.find("<function=read_file>") == std::string::npos);
    CHECK(r1.find("\"cached_tokens\":850") != std::string::npos);
    CHECK(saw_ctk.load() >= 2);
    CHECK(saw_tool_deer_probe.load() == 1);

    /* 2. Bad JSON tool-call DEER probe rejected -> continues to clean valid tool_call */
    std::string r2 = http_post_json(port,
        "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"TOOL_DEER_BADJSON\"}],"
        "\"tools\":" + tool_def + ",\"max_tokens\":4096,\"stream\":false}");
    CHECK(bad_probe_count.load() == 1);
    CHECK(r2.find("\"finish_reason\":\"tool_calls\"") != std::string::npos);
    CHECK(r2.find("src/lib.rs") != std::string::npos);
    CHECK(r2.find("TRUNC") == std::string::npos);

    /* 3. Tool-safe s1 wrap-up emits valid tool_calls */
    std::string r3 = http_post_json(port,
        "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"TOOL_S1_WRAP\"}],"
        "\"tools\":" + tool_def + ",\"max_tokens\":4096,\"stream\":false}");
    CHECK(saw_tool_s1_wrap.load() == 1);
    CHECK(r3.find("\"finish_reason\":\"tool_calls\"") != std::string::npos);
    CHECK(r3.find("run_tests") != std::string::npos);

    auto st = gw.stats();
    CHECK(st.deer_probes_total == 2);
    CHECK(st.deer_accepted_total == 1);
    CHECK(st.s1_forced_total == 1);

    gw.stop();
}

}  /* namespace */

int main() {
    test_defaults_and_think_helpers();
    test_entropy_classifier_and_deepconf();
    test_live_ctrl_flock_and_reset();
    test_e2e_v7_gateway_bugs();
    test_classic_ttc_fixes();
    test_round2_regressions();
    test_round3_regressions();
    test_round4_regressions();
    test_round5_regressions();
    test_proxy_cli_flags();
    test_force_close_think_prefill();
    test_deer_router_p_last_end_to_end();
    test_chat_template_kwargs_and_tool_safe_ttc();
    std::printf("ocast_v7_gateway_test: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
