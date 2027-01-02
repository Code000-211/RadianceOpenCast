/* ocast_ttc_gateway.cpp -- Zero-dependency C++17 Multi-Stream TTC Gateway & Telemetry Runtime. */
#include "ocast_ttc_gateway.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

namespace ocast {

/* ================================================================ 1. Process-Wide Telemetry Ring */

namespace {

RouteTelemetryShared                      g_default_telem{};
std::atomic<RouteTelemetryShared*>        g_active_telem{ &g_default_telem };

#ifdef MSG_NOSIGNAL
constexpr int kSendFlags = MSG_NOSIGNAL;
#else
constexpr int kSendFlags = 0;
#endif

std::string trim_sv(std::string_view sv) {
    size_t a = 0, b = sv.size();
    while (a < b && std::isspace((unsigned char)sv[a])) ++a;
    while (b > a && std::isspace((unsigned char)sv[b - 1])) --b;
    return std::string(sv.substr(a, b - a));
}

std::string ascii_lower(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) out.push_back((char)std::tolower((unsigned char)c));
    return out;
}

/* Strictly parse unsigned decimal (base 10) or hex (base 16) integer.
 * Rejects empty strings, signs (+/-), 0x prefix, whitespace, trailing chars, and overflow. */
bool parse_strict_uint64_ttc(std::string_view sv, int base, unsigned long long* out) {
    if (sv.empty() || (base != 10 && base != 16)) return false;
    unsigned long long acc = 0;
    const unsigned long long limit = std::numeric_limits<unsigned long long>::max();
    const unsigned long long b = static_cast<unsigned long long>(base);
    for (char ch : sv) {
        unsigned digit = 0;
        if (ch >= '0' && ch <= '9') digit = static_cast<unsigned>(ch - '0');
        else if (base == 16 && ch >= 'a' && ch <= 'f') digit = static_cast<unsigned>(10 + ch - 'a');
        else if (base == 16 && ch >= 'A' && ch <= 'F') digit = static_cast<unsigned>(10 + ch - 'A');
        else return false;
        if (acc > (limit - digit) / b) return false;
        acc = acc * b + digit;
    }
    if (out) *out = acc;
    return true;
}

size_t find_first_think_close_ci(std::string_view low, size_t from = 0) {
    const size_t p1 = low.find("</think>", from);
    const size_t p2 = low.find("[/think]", from);
    if (p1 != std::string_view::npos && (p2 == std::string_view::npos || p1 < p2)) return p1;
    return p2;
}

size_t find_first_think_open_ci(std::string_view low, size_t from = 0) {
    const size_t p1 = low.find("<think>", from);
    const size_t p2 = low.find("[think]", from);
    if (p1 != std::string_view::npos && (p2 == std::string_view::npos || p1 < p2)) return p1;
    return p2;
}

size_t find_last_think_close_ci(std::string_view low) {
    const size_t p1 = low.rfind("</think>");
    const size_t p2 = low.rfind("[/think]");
    if (p1 != std::string_view::npos && (p2 == std::string_view::npos || p1 > p2)) return p1;
    return p2;
}

size_t find_last_think_open_ci(std::string_view low) {
    /* Anchor open tags to start-of-string or line start (ignoring spaces/tabs/\r)
     * so literal `<think>` / `[think]` inside final answers do not false-positive. */
    size_t last_open = std::string_view::npos;
    size_t pos = 0;
    while (pos < low.size()) {
        size_t s = pos;
        while (s < low.size() && (low[s] == ' ' || low[s] == '\t' || low[s] == '\r')) ++s;
        if ((low.size() - s >= 7) &&
            (low.compare(s, 7, "<think>") == 0 || low.compare(s, 7, "[think]") == 0)) {
            last_open = s;
        }
        const size_t nl = low.find('\n', pos);
        if (nl == std::string_view::npos) break;
        pos = nl + 1;
    }
    return last_open;
}

struct JudgePinDisarmGuard {
    uint32_t armed_seq = 0;
    explicit JudgePinDisarmGuard(uint32_t seq = 0) : armed_seq(seq) {}
    void reset(uint32_t seq = 0) {
        disarm();
        armed_seq = seq;
    }
    void disarm() {
        if (armed_seq != 0u) {
            telemetry_disarm_judge_pin(armed_seq);
            armed_seq = 0u;
        }
    }
    ~JudgePinDisarmGuard() { disarm(); }
    JudgePinDisarmGuard(const JudgePinDisarmGuard&) = delete;
    JudgePinDisarmGuard& operator=(const JudgePinDisarmGuard&) = delete;
};

std::string utf8_safe_head(const std::string& s, size_t max_bytes) {
    if (s.size() <= max_bytes) return s;
    size_t end = max_bytes;
    while (end > 0 && ((unsigned char)s[end] & 0xC0) == 0x80) --end;
    return s.substr(0, end);
}

std::string utf8_safe_tail(const std::string& s, size_t max_bytes) {
    if (s.size() <= max_bytes) return s;
    size_t start = s.size() - max_bytes;
    while (start < s.size() && ((unsigned char)s[start] & 0xC0) == 0x80) ++start;
    return s.substr(start);
}

}  /* namespace */

RouteTelemetryShared* active_route_telemetry() {
    RouteTelemetryShared* p = g_active_telem.load(std::memory_order_acquire);
    return p ? p : &g_default_telem;
}

void set_active_route_telemetry(RouteTelemetryShared* ptr) {
    g_active_telem.store(ptr ? ptr : &g_default_telem, std::memory_order_release);
}

void reset_route_telemetry(RouteTelemetryShared* ptr) {
    if (!ptr) return;
    std::memset(ptr, 0, sizeof(RouteTelemetryShared));
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
}

uint32_t telemetry_snapshot_cursor() {
    RouteTelemetryShared* t = active_route_telemetry();
    return __atomic_load_n(&t->write_cursor, __ATOMIC_ACQUIRE);
}

bool telemetry_read_after(uint32_t prev_cursor, RouteTelemetryEvent* out_ev) {
    RouteTelemetryShared* t = active_route_telemetry();
    const uint32_t cur = __atomic_load_n(&t->write_cursor, __ATOMIC_ACQUIRE);
    if (cur == prev_cursor) return false;
    /* Prefer the immediate next event after prev_cursor; fall back to latest if ring wrapped. */
    const uint32_t want_idx = prev_cursor & (OPENCAST_ROUTE_RING_CAP - 1);
    const uint32_t seq0 = __atomic_load_n(&t->ring[want_idx].seq, __ATOMIC_ACQUIRE);
    if (seq0 == prev_cursor + 1u) {
        if (out_ev) *out_ev = t->ring[want_idx];
        return true;
    }
    const uint32_t last_idx = (cur - 1u) & (OPENCAST_ROUTE_RING_CAP - 1);
    const uint32_t seq1 = __atomic_load_n(&t->ring[last_idx].seq, __ATOMIC_ACQUIRE);
    if (seq1 == cur) {
        if (out_ev) *out_ev = t->ring[last_idx];
        return true;
    }
    return false;
}

uint32_t telemetry_arm_request_ticket(int32_t forced_route, bool skip_answer,
                                      uint32_t guard_flags, int32_t forced_think_route) {
    RouteTelemetryShared* t = active_route_telemetry();
    const uint32_t cur_req = __atomic_load_n(&t->judge_req_seq, __ATOMIC_ACQUIRE);
    for (int rk = 0; rk < OPENCAST_MAX_TP_RANKS; ++rk) {
        __atomic_store_n(&t->judge_ack_seq[rk], cur_req, __ATOMIC_RELAXED);
    }
    __atomic_store_n(&t->judge_forced_route, forced_route, __ATOMIC_RELAXED);
    __atomic_store_n(&t->judge_forced_think_route, forced_think_route, __ATOMIC_RELAXED);
    __atomic_store_n(&t->judge_skip_answer, skip_answer ? 1 : 0, __ATOMIC_RELAXED);
    __atomic_store_n(&t->judge_guard_flags, guard_flags, __ATOMIC_RELAXED);
    const uint32_t next_req = cur_req + 1u;
    __atomic_store_n(&t->judge_req_seq, next_req, __ATOMIC_RELEASE);
    return next_req;
}

uint32_t telemetry_arm_judge_pin(int32_t forced_route, bool skip_answer) {
    return telemetry_arm_request_ticket(forced_route, skip_answer, 0u, -1);
}

void telemetry_disarm_judge_pin(uint32_t armed_seq) {
    if (armed_seq == 0) return;
    RouteTelemetryShared* t = active_route_telemetry();
    for (int rk = 0; rk < OPENCAST_MAX_TP_RANKS; ++rk) {
        uint32_t expected = armed_seq - 1u;
        (void)__atomic_compare_exchange_n(&t->judge_ack_seq[rk], &expected, armed_seq,
                                          false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
    }
}

/* ================================================================ 2. Pure C++ TTC Helpers */

double ttc_deepconf_lowest_group(const double* token_conf, size_t n, size_t window) {
    if (!token_conf || n == 0) return 0.0;
    const size_t W = std::min(n, std::max<size_t>(1, window));
    double win_sum = 0.0;
    for (size_t i = 0; i < W; ++i) win_sum += token_conf[i];
    double best_min = win_sum / (double)W;
    for (size_t i = W; i < n; ++i) {
        win_sum += token_conf[i] - token_conf[i - W];
        const double g_score = win_sum / (double)W;
        if (g_score < best_min) best_min = g_score;
    }
    return best_min;
}

std::string ttc_extract_last_fenced_code(const std::string& s) {
    size_t pos = 0;
    std::string last_block;
    while (true) {
        const size_t open = s.find("```", pos);
        if (open == std::string::npos) break;
        const size_t nl = s.find('\n', open + 3);
        if (nl == std::string::npos) break;
        const size_t close = s.find("```", nl + 1);
        if (close == std::string::npos) break;
        last_block = trim_sv(std::string_view(s).substr(nl + 1, close - (nl + 1)));
        pos = close + 3;
    }
    return last_block;
}

std::string ttc_canonicalize_answer(const std::string& ans, const std::string& route_name) {
    if (ans.empty()) return {};
    if (route_name == "python_backend") {
        std::string code = ttc_extract_last_fenced_code(ans);
        if (code.empty()) code = trim_sv(ans);
        std::string norm;
        norm.reserve(code.size());
        size_t i = 0;
        while (i < code.size()) {
            size_t eol = code.find('\n', i);
            if (eol == std::string::npos) eol = code.size();
            std::string_view line(code.data() + i, eol - i);
            while (!line.empty() && (line.back() == ' ' || line.back() == '\r' || line.back() == '\t'))
                line.remove_suffix(1);
            size_t first_ns = 0;
            while (first_ns < line.size() && (line[first_ns] == ' ' || line[first_ns] == '\t'))
                ++first_ns;
            if (first_ns < line.size() && line[first_ns] != '#') {
                if (!norm.empty()) norm += '\n';
                norm.append(line.data(), line.size());
            }
            i = eol + 1;
        }
        return norm.empty() ? std::string() : ("PY:" + norm);
    }

    /* 1. Extract last \boxed{...} with balanced brace matching. */
    const size_t bpos = ans.rfind("\\boxed{");
    if (bpos != std::string::npos) {
        const size_t start = bpos + 7;
        int depth = 1;
        size_t cur = start;
        while (cur < ans.size() && depth > 0) {
            if (ans[cur] == '{') ++depth;
            else if (ans[cur] == '}') --depth;
            ++cur;
        }
        if (depth == 0 && cur > start + 1) {
            const std::string inner = trim_sv(std::string_view(ans).substr(start, cur - start - 1));
            std::string clean;
            for (char ch : inner) {
                if (!std::isspace((unsigned char)ch) && ch != '$' && ch != '*') clean += ch;
            }
            if (clean.size() == 3 && clean[0] == '(' && clean[2] == ')' &&
                clean[1] >= 'A' && clean[1] <= 'J')
                return std::string("MC:") + clean[1];
            if (clean.size() == 1 && clean[0] >= 'A' && clean[0] <= 'J')
                return std::string("MC:") + clean[0];
            if (!clean.empty()) return "BOX:" + clean;
        }
    }

    /* 2. Scan tail 320 chars for explicit multiple-choice final answer. */
    const std::string tail = utf8_safe_tail(ans, 320);
    const std::string low_tail = ascii_lower(tail);
    auto match_mc_after = [&](std::string_view kw) -> char {
        const size_t p = low_tail.rfind(kw);
        if (p == std::string::npos) return 0;
        size_t k = p + kw.size();
        while (k < tail.size() &&
               (std::isspace((unsigned char)tail[k]) || tail[k] == ':' || tail[k] == '*' ||
                tail[k] == '(' || tail[k] == '$' || tail[k] == '['))
            ++k;
        if (k < tail.size() && tail[k] >= 'A' && tail[k] <= 'J') {
            const size_t nxt = k + 1;
            if (nxt == tail.size() || !std::isalnum((unsigned char)tail[nxt]))
                return tail[k];
        }
        return 0;
    };
    for (std::string_view kw : { std::string_view("correct answer is"),
                                 std::string_view("final answer is"),
                                 std::string_view("final answer"),
                                 std::string_view("correct option is"),
                                 std::string_view("correct choice is"),
                                 std::string_view("answer is"),
                                 std::string_view("answer:") }) {
        if (char mc = match_mc_after(kw)) return std::string("MC:") + mc;
    }

    const size_t last_nl = tail.rfind('\n');
    const std::string last_line = trim_sv(
        last_nl == std::string::npos ? std::string_view(tail)
                                     : std::string_view(tail).substr(last_nl + 1));
    std::string stripped;
    for (char c : last_line) {
        if (c != '*' && c != '(' && c != ')' && c != '.' && c != '$' && !std::isspace((unsigned char)c))
            stripped += c;
    }
    if (stripped.size() == 1 && stripped[0] >= 'A' && stripped[0] <= 'J')
        return std::string("MC:") + stripped[0];

    if (ans.size() <= 96) {
        std::string compact;
        for (char c : ans) {
            if (!std::isspace((unsigned char)c) && c != '*' && c != '$')
                compact += (char)std::tolower((unsigned char)c);
        }
        if (!compact.empty()) return "SHORT:" + compact;
    }
    return {};
}

bool ttc_python_code_syntax_sane(const std::string& code) {
    if (code.size() < 8) return false;
    std::vector<char> stk;
    size_t i = 0;
    const size_t n = code.size();
    while (i < n) {
        const char c = code[i];
        if (c == '#') {
            while (i < n && code[i] != '\n') ++i;
            continue;
        }
        if (c == '\'' || c == '"') {
            const bool triple = (i + 2 < n && code[i + 1] == c && code[i + 2] == c);
            i += triple ? 3 : 1;
            bool closed = false;
            while (i < n) {
                if (code[i] == '\\') { i += 2; continue; }
                if (triple) {
                    if (i + 2 < n && code[i] == c && code[i + 1] == c && code[i + 2] == c) {
                        i += 3;
                        closed = true;
                        break;
                    }
                    ++i;
                } else {
                    if (code[i] == '\n') return false;
                    if (code[i] == c) { ++i; closed = true; break; }
                    ++i;
                }
            }
            if (!closed) return false;
            continue;
        }
        if (c == '(' || c == '[' || c == '{') {
            stk.push_back(c);
        } else if (c == ')' || c == ']' || c == '}') {
            const char want = (c == ')') ? '(' : (c == ']' ? '[' : '{');
            if (stk.empty() || stk.back() != want) return false;
            stk.pop_back();
        }
        ++i;
    }
    if (!stk.empty()) return false;
    return (code.find("def ") != std::string::npos) ||
           (code.find("class ") != std::string::npos) ||
           (code.find("import ") != std::string::npos) ||
           (code.find("print(") != std::string::npos) ||
           (code.find("for ") != std::string::npos) ||
           (code.find("return ") != std::string::npos);
}

std::string ttc_classify_route_fallback(const std::string& prompt_text, const BundlePolicy& pol) {
    const std::string low = ascii_lower(prompt_text);
    int py_score   = 0;
    int math_score = 0;

    for (std::string_view kw : { std::string_view("```python"), std::string_view("def "),
                                 std::string_view("class solution"), std::string_view("stdin"),
                                 std::string_view("stdout"), std::string_view("python 3"),
                                 std::string_view("python3"), std::string_view("implement a function"),
                                 std::string_view("write a python"), std::string_view("time limit"),
                                 std::string_view("leetcode"), std::string_view("codeforces") }) {
        if (low.find(kw) != std::string::npos) py_score += 2;
    }
    for (std::string_view kw : { std::string_view("algorithm"), std::string_view("complexity"),
                                 std::string_view("array"), std::string_view("subarray"),
                                 std::string_view("graph"), std::string_view("dynamic programming") }) {
        if (low.find(kw) != std::string::npos) py_score += 1;
    }

    for (std::string_view kw : { std::string_view("\\boxed"), std::string_view("\\frac"),
                                 std::string_view("\\sum"), std::string_view("\\int"),
                                 std::string_view("prove that"), std::string_view("beweise"),
                                 std::string_view("verluststellung"), std::string_view("mathematische"),
                                 std::string_view("theorem"), std::string_view("modulo "),
                                 std::string_view("find all "), std::string_view("eigenvalue"),
                                 std::string_view("polynomial"), std::string_view("probability that") }) {
        if (low.find(kw) != std::string::npos) math_score += 2;
    }

    auto has_route = [&](const char* name) {
        for (const auto& r : pol.route_names) if (r == name) return true;
        return pol.multi_stream_ttc.route_enabled(name);
    };
    if (py_score >= 2 && py_score >= math_score && has_route("python_backend"))
        return "python_backend";
    if (math_score >= 2 && has_route("math_formal"))
        return "math_formal";
    return "concise_direct";
}

bool parse_host_port_endpoint(const std::string& spec, const std::string& default_host,
                              std::string* out_host, int* out_port) {
    std::string s = trim_sv(spec);
    if (s.empty()) return false;
    if (s.rfind("http://", 0) == 0) s.erase(0, 7);
    else if (s.rfind("https://", 0) == 0) return false; /* plain HTTP backend only */
    const size_t slash = s.find('/');
    if (slash != std::string::npos) s.erase(slash);

    std::string host;
    std::string port_s;
    if (!s.empty() && s.front() == '[') {
        const size_t rb = s.find(']');
        if (rb == std::string::npos) return false;
        host = s.substr(1, rb - 1);
        if (rb + 1 < s.size() && s[rb + 1] == ':') port_s = s.substr(rb + 2);
    } else {
        const size_t colon = s.rfind(':');
        if (colon == std::string::npos) {
            /* Bare port number or bare host? */
            bool all_digits = !s.empty();
            for (char c : s) if (!std::isdigit((unsigned char)c)) { all_digits = false; break; }
            if (all_digits) {
                host   = default_host;
                port_s = s;
            } else {
                return false;
            }
        } else {
            host   = colon == 0 ? default_host : s.substr(0, colon);
            port_s = s.substr(colon + 1);
        }
    }
    if (host.empty()) host = default_host;
    if (port_s.empty()) return false;
    char* endp = nullptr;
    const long p = std::strtol(port_s.c_str(), &endp, 10);
    if (!endp || *endp != '\0' || p < 0 || p > 65535) return false;
    if (out_host) *out_host = host;
    if (out_port) *out_port = (int)p;
    return true;
}

/* ================================================================ 3. Minimal RFC-8259 JSON DOM */

namespace {

/* Safe finite double -> int64_t conversion without float-cast-overflow UB.
 * Both -2^63 (-9223372036854775808.0) and +2^63 (9223372036854775808.0) are
 * exact in IEEE-754 double, so d >= -2^63 && d < +2^63 guarantees in-range cast. */
inline bool double_to_i64_checked(double d, int64_t* out) {
    if (!std::isfinite(d) || d < -9223372036854775808.0 || d >= 9223372036854775808.0) {
        return false;
    }
    *out = static_cast<int64_t>(d);
    return true;
}

inline int64_t double_to_i64_clamped(double d) {
    if (!std::isfinite(d)) return 0;
    if (d < -9223372036854775808.0) return std::numeric_limits<int64_t>::min();
    if (d >= 9223372036854775808.0) return std::numeric_limits<int64_t>::max();
    return static_cast<int64_t>(d);
}

struct JsonVal {
    enum Type { Null, Bool, Int, Float, Str, Arr, Obj } type = Null;
    bool                                         b    = false;
    int64_t                                      ival = 0;
    double                                       fval = 0.0;
    std::string                                  str;
    std::vector<JsonVal>                         arr;
    std::vector<std::pair<std::string, JsonVal>> obj;

    static JsonVal make_null() { return JsonVal{}; }
    static JsonVal make_bool(bool v) { JsonVal j; j.type = Bool; j.b = v; return j; }
    static JsonVal make_int(int64_t v) { JsonVal j; j.type = Int; j.ival = v; j.fval = (double)v; return j; }
    static JsonVal make_float(double v) {
        JsonVal j;
        j.type = Float;
        j.fval = v;
        j.ival = double_to_i64_clamped(v);
        return j;
    }
    static JsonVal make_str(std::string v) { JsonVal j; j.type = Str; j.str = std::move(v); return j; }
    static JsonVal make_arr() { JsonVal j; j.type = Arr; return j; }
    static JsonVal make_obj() { JsonVal j; j.type = Obj; return j; }

    bool is_num() const { return type == Int || type == Float; }
    double as_f64(double def = 0.0) const {
        if (type == Int) return (double)ival;
        if (type == Float) return fval;
        return def;
    }
    int64_t as_i64(int64_t def = 0) const {
        if (type == Int) return ival;
        if (type == Float) {
            int64_t iv = 0;
            return double_to_i64_checked(fval, &iv) ? iv : def;
        }
        return def;
    }

    const JsonVal* get(std::string_view k) const {
        if (type != Obj) return nullptr;
        for (const auto& kv : obj) if (kv.first == k) return &kv.second;
        return nullptr;
    }
    JsonVal* get_mut(std::string_view k) {
        if (type != Obj) return nullptr;
        for (auto& kv : obj) if (kv.first == k) return &kv.second;
        return nullptr;
    }
    void set(const std::string& k, JsonVal v) {
        if (type != Obj) { type = Obj; obj.clear(); }
        for (auto& kv : obj) {
            if (kv.first == k) { kv.second = std::move(v); return; }
        }
        obj.emplace_back(k, std::move(v));
    }
    void erase(std::string_view k) {
        if (type != Obj) return;
        obj.erase(std::remove_if(obj.begin(), obj.end(),
                                 [&](const auto& kv) { return kv.first == k; }),
                  obj.end());
    }
};

void append_utf8_cp(std::string* out, uint32_t cp) {
    if (cp < 0x80u) {
        out->push_back((char)cp);
    } else if (cp < 0x800u) {
        out->push_back((char)(0xC0u | (cp >> 6)));
        out->push_back((char)(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out->push_back((char)(0xE0u | (cp >> 12)));
        out->push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
        out->push_back((char)(0x80u | (cp & 0x3Fu)));
    } else {
        out->push_back((char)(0xF0u | (cp >> 18)));
        out->push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
        out->push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
        out->push_back((char)(0x80u | (cp & 0x3Fu)));
    }
}

struct JsonReader {
    const char* s     = nullptr;
    size_t      n     = 0;
    size_t      i     = 0;
    int         depth = 0;

    void ws() {
        while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    }
    bool parse_hex4(uint32_t* out_cp) {
        if (i + 4 > n) return false;
        uint32_t cp = 0;
        for (int k = 0; k < 4; ++k) {
            const unsigned char ch = (unsigned char)s[i + k];
            cp <<= 4;
            if (ch >= '0' && ch <= '9') cp |= (uint32_t)(ch - '0');
            else if (ch >= 'a' && ch <= 'f') cp |= (uint32_t)(ch - 'a' + 10);
            else if (ch >= 'A' && ch <= 'F') cp |= (uint32_t)(ch - 'A' + 10);
            else return false;
        }
        i += 4;
        *out_cp = cp;
        return true;
    }
    bool parse_str(std::string* out) {
        if (i >= n || s[i] != '"') return false;
        ++i;
        out->clear();
        while (i < n) {
            const char c = s[i++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i >= n) return false;
                const char e = s[i++];
                switch (e) {
                    case '"': case '\\': case '/': out->push_back(e); break;
                    case 'b': out->push_back('\b'); break;
                    case 'f': out->push_back('\f'); break;
                    case 'n': out->push_back('\n'); break;
                    case 'r': out->push_back('\r'); break;
                    case 't': out->push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(&cp)) return false;
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (i + 6 <= n && s[i] == '\\' && s[i + 1] == 'u') {
                                const size_t saved_i = i;
                                i += 2;
                                uint32_t lo = 0;
                                if (!parse_hex4(&lo)) return false;
                                if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                                } else {
                                    /* Do NOT consume the non-low-surrogate \uXXXX following a lone high surrogate! */
                                    cp = 0xFFFDu;
                                    i = saved_i;
                                }
                            } else {
                                cp = 0xFFFDu;
                            }
                        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            cp = 0xFFFDu;
                        }
                        append_utf8_cp(out, cp);
                        break;
                    }
                    default: return false;
                }
            } else {
                out->push_back(c);
            }
        }
        return false;
    }
    bool parse_val(JsonVal* out) {
        ws();
        if (i >= n || depth > 96) return false;
        const char c = s[i];
        if (c == '"') {
            out->type = JsonVal::Str;
            return parse_str(&out->str);
        }
        if (c == '{') {
            out->type = JsonVal::Obj;
            out->obj.clear();
            ++i; ++depth;
            ws();
            if (i < n && s[i] == '}') { ++i; --depth; return true; }
            while (true) {
                ws();
                std::string k;
                if (!parse_str(&k)) return false;
                ws();
                if (i >= n || s[i] != ':') return false;
                ++i;
                JsonVal v;
                if (!parse_val(&v)) return false;
                out->set(k, std::move(v));
                ws();
                if (i < n && s[i] == ',') { ++i; continue; }
                if (i < n && s[i] == '}') { ++i; --depth; return true; }
                return false;
            }
        }
        if (c == '[') {
            out->type = JsonVal::Arr;
            out->arr.clear();
            ++i; ++depth;
            ws();
            if (i < n && s[i] == ']') { ++i; --depth; return true; }
            while (true) {
                JsonVal v;
                if (!parse_val(&v)) return false;
                out->arr.push_back(std::move(v));
                ws();
                if (i < n && s[i] == ',') { ++i; continue; }
                if (i < n && s[i] == ']') { ++i; --depth; return true; }
                return false;
            }
        }
        if (i + 4 <= n && std::memcmp(s + i, "true", 4) == 0) {
            out->type = JsonVal::Bool; out->b = true; i += 4; return true;
        }
        if (i + 5 <= n && std::memcmp(s + i, "false", 5) == 0) {
            out->type = JsonVal::Bool; out->b = false; i += 5; return true;
        }
        if (i + 4 <= n && std::memcmp(s + i, "null", 4) == 0) {
            out->type = JsonVal::Null; i += 4; return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const size_t start = i;
            size_t p = i;
            if (s[p] == '-') ++p;
            if (p >= n || s[p] < '0' || s[p] > '9') return false;
            if (s[p] == '0' && p + 1 < n && (s[p + 1] == 'x' || s[p + 1] == 'X')) return false;
            while (p < n && s[p] >= '0' && s[p] <= '9') ++p;
            bool is_float = false;
            if (p < n && s[p] == '.') {
                is_float = true;
                ++p;
                while (p < n && s[p] >= '0' && s[p] <= '9') ++p;
            }
            if (p < n && (s[p] == 'e' || s[p] == 'E')) {
                is_float = true;
                ++p;
                if (p < n && (s[p] == '+' || s[p] == '-')) ++p;
                while (p < n && s[p] >= '0' && s[p] <= '9') ++p;
            }
            const std::string tok(s + start, p - start);
            if (!is_float) {
                char* endi = nullptr;
                errno = 0;
                const long long iv = std::strtoll(tok.c_str(), &endi, 10);
                if (errno == 0 && endi && *endi == '\0') {
                    out->type = JsonVal::Int;
                    out->ival = (int64_t)iv;
                    out->fval = (double)iv;
                    i = p;
                    return true;
                }
            }
            char* endf = nullptr;
            const double fv = std::strtod(tok.c_str(), &endf);
            if (!endf || *endf != '\0' || !std::isfinite(fv)) return false;
            out->type = JsonVal::Float;
            out->fval = fv;
            out->ival = double_to_i64_clamped(fv);
            i = p;
            return true;
        }
        return false;
    }
};

bool parse_json(std::string_view sv, JsonVal* out) {
    JsonReader rd{ sv.data(), sv.size(), 0, 0 };
    if (!rd.parse_val(out)) return false;
    rd.ws();
    return rd.i == rd.n;
}

void dump_json_str(const std::string& s, std::string* out) {
    out->push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out->append("\\\""); break;
            case '\\': out->append("\\\\"); break;
            case '\b': out->append("\\b");  break;
            case '\f': out->append("\\f");  break;
            case '\n': out->append("\\n");  break;
            case '\r': out->append("\\r");  break;
            case '\t': out->append("\\t");  break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out->append(buf);
                } else {
                    out->push_back((char)c);
                }
                break;
        }
    }
    out->push_back('"');
}

void dump_json_into(const JsonVal& v, std::string* out) {
    switch (v.type) {
        case JsonVal::Null:  out->append("null"); break;
        case JsonVal::Bool:  out->append(v.b ? "true" : "false"); break;
        case JsonVal::Int:   out->append(std::to_string(v.ival)); break;
        case JsonVal::Float: {
            if (!std::isfinite(v.fval)) {
                out->append("0.0");
            } else {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.9g", v.fval);
                out->append(buf);
            }
            break;
        }
        case JsonVal::Str: dump_json_str(v.str, out); break;
        case JsonVal::Arr: {
            out->push_back('[');
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i > 0) out->push_back(',');
                dump_json_into(v.arr[i], out);
            }
            out->push_back(']');
            break;
        }
        case JsonVal::Obj: {
            out->push_back('{');
            for (size_t i = 0; i < v.obj.size(); ++i) {
                if (i > 0) out->push_back(',');
                dump_json_str(v.obj[i].first, out);
                out->push_back(':');
                dump_json_into(v.obj[i].second, out);
            }
            out->push_back('}');
            break;
        }
    }
}

std::string dump_json(const JsonVal& v) {
    std::string out;
    out.reserve(256);
    dump_json_into(v, &out);
    return out;
}

/* ================================================================ 4. POSIX Socket & HTTP/1.1 Helpers */

bool send_all(int fd, const void* data, size_t len, const std::atomic<bool>* stop_flag = nullptr) {
    const char* p = static_cast<const char*>(data);
    size_t rem = len;
    while (rem > 0) {
        if (stop_flag && stop_flag->load(std::memory_order_relaxed)) return false;
        const ssize_t w = ::send(fd, p, rem, kSendFlags);
        if (w > 0) {
            p   += (size_t)w;
            rem -= (size_t)w;
            continue;
        }
        if (w < 0 && errno == EINTR) continue;
        if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            /* Blocking sockets set SO_SNDTIMEO; EAGAIN/EWOULDBLOCK means the send timeout fired. */
            return false;
        }
        return false;
    }
    return true;
}

bool send_str(int fd, std::string_view sv, const std::atomic<bool>* stop_flag = nullptr) {
    return send_all(fd, sv.data(), sv.size(), stop_flag);
}

void set_nodelay(int fd) {
    int one = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

int connect_tcp(const std::string& host, int port, std::string* err, int timeout_sec = 60) {
    struct addrinfo hints{};
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    const std::string port_s = std::to_string(port);
    struct addrinfo* res = nullptr;
    const int gai = ::getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res);
    if (gai != 0 || !res) {
        if (err) *err = "getaddrinfo(" + host + ":" + port_s + ") failed";
        return -1;
    }
    int fd = -1;
    for (struct addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
        fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        set_nodelay(fd);
        struct timeval tv{};
        tv.tv_sec = std::max(1, timeout_sec);
        (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        if (::connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) break;
        ::close(fd);
        fd = -1;
    }
    ::freeaddrinfo(res);
    if (fd < 0 && err) *err = "connect(" + host + ":" + port_s + ") failed";
    return fd;
}

struct HttpHeaderList {
    std::vector<std::pair<std::string, std::string>> items;

    std::string get(std::string_view key) const {
        const std::string lk = ascii_lower(key);
        for (const auto& kv : items) {
            if (ascii_lower(kv.first) == lk) return kv.second;
        }
        return {};
    }
};

struct BufferedSocket {
    int                      fd          = -1;
    std::string              buf;
    size_t                   pos         = 0;
    const std::atomic<bool>* stop        = nullptr;
    int                      max_idle_ms = 30000;

    explicit BufferedSocket(int f = -1, const std::atomic<bool>* st = nullptr, int idle_ms = 30000)
        : fd(f), stop(st), max_idle_ms(idle_ms) {}
    ~BufferedSocket() { close_fd(); }

    BufferedSocket(const BufferedSocket&)            = delete;
    BufferedSocket& operator=(const BufferedSocket&) = delete;

    BufferedSocket(BufferedSocket&& o) noexcept
        : fd(o.fd), buf(std::move(o.buf)), pos(o.pos), stop(o.stop), max_idle_ms(o.max_idle_ms) {
        o.fd = -1;
        o.pos = 0;
    }
    BufferedSocket& operator=(BufferedSocket&& o) noexcept {
        if (this != &o) {
            close_fd();
            fd          = o.fd;
            buf         = std::move(o.buf);
            pos         = o.pos;
            stop        = o.stop;
            max_idle_ms = o.max_idle_ms;
            o.fd        = -1;
            o.pos       = 0;
        }
        return *this;
    }

    void close_fd() {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }

    void compact() {
        if (pos > 0 && (pos >= 8192 || pos == buf.size())) {
            buf.erase(0, pos);
            pos = 0;
        }
    }

    ssize_t fill_once(int timeout_ms = 250, int max_idle_ms_override = -1) {
        const int eff_idle_ms = (max_idle_ms_override >= 0) ? max_idle_ms_override : max_idle_ms;
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds(std::max(timeout_ms, eff_idle_ms));
        while (true) {
            if (stop && stop->load(std::memory_order_relaxed)) return -1;
            if (eff_idle_ms > 0 && std::chrono::steady_clock::now() >= deadline) return -1;
            struct pollfd pfd{ fd, POLLIN, 0 };
            const int pr = ::poll(&pfd, 1, timeout_ms);
            if (pr == 0) continue;
            if (pr < 0) {
                if (errno == EINTR) continue;
                return -1;
            }
            char tmp[8192];
            const ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) return r;
            compact();
            buf.append(tmp, (size_t)r);
            return r;
        }
    }

    bool read_until(std::string_view delim, std::string* out, size_t max_bytes = 65536) {
        while (true) {
            const size_t found = buf.find(delim, pos);
            if (found != std::string::npos) {
                out->assign(buf.data() + pos, found - pos);
                pos = found + delim.size();
                compact();
                return true;
            }
            if (buf.size() - pos > max_bytes) return false;
            if (fill_once() <= 0) return false;
        }
    }

    bool read_exact(size_t n, std::string* out) {
        out->clear();
        out->reserve(n);
        while (out->size() < n) {
            const size_t avail = buf.size() - pos;
            if (avail > 0) {
                const size_t take = std::min(avail, n - out->size());
                out->append(buf.data() + pos, take);
                pos += take;
                compact();
                continue;
            }
            if (fill_once() <= 0) return false;
        }
        return true;
    }

    bool read_chunked_body(std::string* out, size_t max_body = (64ull << 20)) {
        out->clear();
        while (true) {
            std::string line;
            if (!read_until("\r\n", &line, 1024)) return false;
            const size_t semi = line.find(';');
            if (semi != std::string::npos) line.erase(semi);
            line = trim_sv(line);
            unsigned long long csz = 0;
            if (!parse_strict_uint64_ttc(line, 16, &csz)) return false;
            if (csz == 0) {
                /* Consume trailing headers up to blank line. */
                while (true) {
                    std::string tr;
                    if (!read_until("\r\n", &tr, 8192)) return false;
                    if (tr.empty()) return true;
                }
            }
            if (csz > max_body || out->size() > max_body - (size_t)csz) return false;
            std::string chunk;
            if (!read_exact((size_t)csz, &chunk)) return false;
            out->append(chunk);
            std::string crlf;
            if (!read_exact(2, &crlf) || crlf != "\r\n") return false;
        }
    }
};

struct ParsedHttpReq {
    std::string    method;
    std::string    target;
    std::string    path;
    HttpHeaderList headers;
    std::string    body;
};

bool read_http_request(BufferedSocket& sock, ParsedHttpReq* out) {
    std::string hdr_block;
    if (!sock.read_until("\r\n\r\n", &hdr_block, 131072)) return false;
    const size_t eol0 = hdr_block.find("\r\n");
    const std::string req_line = (eol0 == std::string::npos) ? hdr_block : hdr_block.substr(0, eol0);
    const size_t sp1 = req_line.find(' ');
    if (sp1 == std::string::npos) return false;
    const size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;

    out->method = req_line.substr(0, sp1);
    out->target = req_line.substr(sp1 + 1, sp2 - (sp1 + 1));
    const size_t q = out->target.find('?');
    out->path = (q == std::string::npos) ? out->target : out->target.substr(0, q);
    out->headers.items.clear();

    if (eol0 != std::string::npos) {
        size_t cur = eol0 + 2;
        while (cur < hdr_block.size()) {
            size_t nxt = hdr_block.find("\r\n", cur);
            if (nxt == std::string::npos) nxt = hdr_block.size();
            std::string_view line(hdr_block.data() + cur, nxt - cur);
            const size_t col = line.find(':');
            if (col != std::string_view::npos) {
                out->headers.items.emplace_back(
                    trim_sv(line.substr(0, col)),
                    trim_sv(line.substr(col + 1)));
            }
            cur = nxt + 2;
        }
    }

    const std::string te = ascii_lower(out->headers.get("transfer-encoding"));
    if (te.find("chunked") != std::string::npos) {
        return sock.read_chunked_body(&out->body);
    }
    const std::string cl = out->headers.get("content-length");
    if (!cl.empty()) {
        unsigned long long n = 0;
        if (!parse_strict_uint64_ttc(cl, 10, &n) || n > (64ull << 20)) return false;
        return sock.read_exact((size_t)n, &out->body);
    }
    out->body.clear();
    return true;
}

/* Incremental HTTP response + SSE event reader for backend Radiance streams. */
struct BackendHttpStream {
    BufferedSocket sock;
    int            status_code = 0;
    std::string    status_line;
    HttpHeaderList headers;
    bool           is_chunked  = false;
    bool           has_cl      = false;
    size_t         rem_cl      = 0;
    size_t         rem_chunk   = 0;
    bool           body_eof    = false;
    std::string    sse_buf;

    explicit BackendHttpStream(int fd = -1, const std::atomic<bool>* st = nullptr,
                               int upstream_timeout_ms = 1800000)
        : sock(fd, st, upstream_timeout_ms) {}

    bool read_response_headers() {
        while (true) {
            std::string hdr_block;
            if (!sock.read_until("\r\n\r\n", &hdr_block, 131072)) return false;
            const size_t eol0 = hdr_block.find("\r\n");
            status_line = (eol0 == std::string::npos) ? hdr_block : hdr_block.substr(0, eol0);
            const size_t sp1 = status_line.find(' ');
            if (sp1 == std::string::npos) return false;
            status_code = std::atoi(status_line.c_str() + sp1 + 1);
            if (status_code < 100 || status_code > 599) return false;
            if (status_code < 200) {
                continue; /* Skip 1xx interim responses (e.g. 100 Continue). */
            }

            headers.items.clear();
            if (eol0 != std::string::npos) {
                size_t cur = eol0 + 2;
                while (cur < hdr_block.size()) {
                    size_t nxt = hdr_block.find("\r\n", cur);
                    if (nxt == std::string::npos) nxt = hdr_block.size();
                    std::string_view line(hdr_block.data() + cur, nxt - cur);
                    const size_t col = line.find(':');
                    if (col != std::string_view::npos) {
                        headers.items.emplace_back(
                            trim_sv(line.substr(0, col)),
                            trim_sv(line.substr(col + 1)));
                    }
                    cur = nxt + 2;
                }
            }
            const std::string te = ascii_lower(headers.get("transfer-encoding"));
            is_chunked = (te.find("chunked") != std::string::npos);
            const std::string cl = headers.get("content-length");
            if (!is_chunked && !cl.empty()) {
                unsigned long long parsed = 0;
                if (!parse_strict_uint64_ttc(cl, 10, &parsed)) return false;
                has_cl = true;
                rem_cl = (size_t)parsed;
                if (rem_cl == 0) body_eof = true;
            }
            return true;
        }
    }

    /* Append next decoded body slice into `dst`. Returns >0 bytes, 0 on clean EOF, <0 on error. */
    ssize_t read_body_some(std::string* dst) {
        if (body_eof) return 0;
        if (is_chunked) {
            while (rem_chunk == 0) {
                std::string line;
                if (!sock.read_until("\r\n", &line, 1024)) return -1;
                const size_t semi = line.find(';');
                if (semi != std::string::npos) line.erase(semi);
                line = trim_sv(line);
                unsigned long long csz = 0;
                if (!parse_strict_uint64_ttc(line, 16, &csz) || csz > (64ull << 20)) return -1;
                if (csz == 0) {
                    while (true) {
                        std::string tr;
                        if (!sock.read_until("\r\n", &tr, 8192)) return -1;
                        if (tr.empty()) break;
                    }
                    body_eof = true;
                    return 0;
                }
                rem_chunk = (size_t)csz;
            }
            if (sock.pos == sock.buf.size()) {
                const ssize_t r = sock.fill_once();
                if (r <= 0) return -1;
            }
            const size_t avail = sock.buf.size() - sock.pos;
            const size_t take  = std::min(avail, rem_chunk);
            dst->append(sock.buf.data() + sock.pos, take);
            sock.pos  += take;
            rem_chunk -= take;
            sock.compact();
            if (rem_chunk == 0) {
                std::string crlf;
                if (!sock.read_exact(2, &crlf) || crlf != "\r\n") return -1;
            }
            return (ssize_t)take;
        }
        if (has_cl) {
            if (rem_cl == 0) { body_eof = true; return 0; }
            if (sock.pos == sock.buf.size()) {
                const ssize_t r = sock.fill_once();
                if (r <= 0) return -1;
            }
            const size_t avail = sock.buf.size() - sock.pos;
            const size_t take  = std::min(avail, rem_cl);
            dst->append(sock.buf.data() + sock.pos, take);
            sock.pos += take;
            rem_cl   -= take;
            sock.compact();
            if (rem_cl == 0) body_eof = true;
            return (ssize_t)take;
        }
        /* Connection-close delimited stream. */
        if (sock.pos < sock.buf.size()) {
            const size_t take = sock.buf.size() - sock.pos;
            dst->append(sock.buf.data() + sock.pos, take);
            sock.pos = sock.buf.size();
            sock.compact();
            return (ssize_t)take;
        }
        const ssize_t r = sock.fill_once();
        if (r == 0) { body_eof = true; return 0; }
        if (r < 0) return -1;
        const size_t take = sock.buf.size() - sock.pos;
        dst->append(sock.buf.data() + sock.pos, take);
        sock.pos = sock.buf.size();
        sock.compact();
        return (ssize_t)take;
    }

    bool read_full_body(std::string* out) {
        out->clear();
        while (!body_eof) {
            const ssize_t r = read_body_some(out);
            if (r < 0) return false;
            if (r == 0) break;
        }
        return true;
    }

    /* Read next SSE event (`data: ...` payload). Sets *out_eof = true when stream ends. */
    bool next_sse_data(std::string* out_data, bool* out_eof) {
        out_data->clear();
        *out_eof = false;
        while (true) {
            /* Find event separator: \n\n or \r\n\r\n */
            size_t sep_pos = std::string::npos;
            size_t sep_len = 0;
            for (size_t i = 0; i + 1 < sse_buf.size(); ++i) {
                if (sse_buf[i] == '\n' && sse_buf[i + 1] == '\n') {
                    sep_pos = i; sep_len = 2; break;
                }
                if (i + 3 < sse_buf.size() && sse_buf[i] == '\r' && sse_buf[i + 1] == '\n' &&
                    sse_buf[i + 2] == '\r' && sse_buf[i + 3] == '\n') {
                    sep_pos = i; sep_len = 4; break;
                }
            }
            if (sep_pos != std::string::npos) {
                const std::string frame = sse_buf.substr(0, sep_pos);
                sse_buf.erase(0, sep_pos + sep_len);
                std::string data_acc;
                bool has_data = false;
                size_t cur = 0;
                while (cur < frame.size()) {
                    size_t nl = frame.find('\n', cur);
                    if (nl == std::string::npos) nl = frame.size();
                    std::string_view line(frame.data() + cur, nl - cur);
                    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
                    if (line.rfind("data:", 0) == 0) {
                        std::string_view payload = line.substr(5);
                        if (!payload.empty() && payload.front() == ' ') payload.remove_prefix(1);
                        if (has_data) data_acc.push_back('\n');
                        data_acc.append(payload.data(), payload.size());
                        has_data = true;
                    }
                    cur = nl + 1;
                }
                if (has_data) {
                    *out_data = std::move(data_acc);
                    return true;
                }
                continue; /* comment / keep-alive frame */
            }
            if (body_eof) {
                /* Flush trailing SSE data frame that lacked a trailing blank line at EOF. */
                if (!sse_buf.empty()) {
                    std::string frame = std::move(sse_buf);
                    sse_buf.clear();
                    std::string data_acc;
                    bool has_data = false;
                    size_t cur = 0;
                    while (cur < frame.size()) {
                        size_t nl = frame.find('\n', cur);
                        if (nl == std::string::npos) nl = frame.size();
                        std::string_view line(frame.data() + cur, nl - cur);
                        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
                        if (line.rfind("data:", 0) == 0) {
                            std::string_view payload = line.substr(5);
                            if (!payload.empty() && payload.front() == ' ') payload.remove_prefix(1);
                            if (has_data) data_acc.push_back('\n');
                            data_acc.append(payload.data(), payload.size());
                            has_data = true;
                        }
                        cur = nl + 1;
                    }
                    if (has_data) {
                        *out_data = std::move(data_acc);
                        return true;
                    }
                }
                *out_eof = true;
                return true;
            }
            const ssize_t r = read_body_some(&sse_buf);
            if (r < 0) return false;
        }
    }
};

std::string build_backend_http_post(const std::string& target,
                                    const std::string& host_hdr,
                                    const HttpHeaderList& client_headers,
                                    const std::string& json_body) {
    std::string req;
    req.reserve(json_body.size() + 512);
    req += "POST " + target + " HTTP/1.1\r\n";
    req += "Host: " + host_hdr + "\r\n";
    req += "Content-Type: application/json\r\n";
    req += "Accept: text/event-stream, application/json\r\n";
    req += "Connection: close\r\n";
    req += "X-OpenCast-Internal-TTC: 1\r\n";
    for (const auto& kv : client_headers.items) {
        const std::string lk = ascii_lower(kv.first);
        if (lk == "authorization" || lk == "x-api-key" || lk == "cookie" ||
            lk.rfind("x-request-", 0) == 0) {
            req += kv.first + ": " + kv.second + "\r\n";
        }
    }
    req += "Content-Length: " + std::to_string(json_body.size()) + "\r\n\r\n";
    req += json_body;
    return req;
}

void send_http_json(int client_fd, int status, const char* reason, const std::string& body,
                    const std::string& route_hdr = {},
                    const std::atomic<bool>* stop_flag = nullptr) {
    std::string resp;
    resp.reserve(body.size() + 256);
    resp += "HTTP/1.1 " + std::to_string(status) + " " + reason + "\r\n";
    resp += "Content-Type: application/json\r\n";
    if (!route_hdr.empty()) resp += "X-OpenCast-Route: " + route_hdr + "\r\n";
    resp += "Connection: close\r\n";
    resp += "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n";
    resp += body;
    (void)send_str(client_fd, resp, stop_flag);
}

/* ================================================================ 5. SSE Stream Collector */

struct StreamCapture {
    std::string              id;
    std::string              model;
    int64_t                  created             = 0;
    std::string              reasoning_text;
    std::string              content_text;
    std::string              finish_reason       = "stop";
    bool                     saw_reasoning_field = false;
    bool                     saw_done            = false;
    bool                     saw_finish_reason   = false;
    bool                     saw_error_event     = false;
    bool                     had_error           = false;
    int64_t                  n_tokens            = 0;
    int64_t                  prompt_tokens       = 0;
    int64_t                  cached_tokens       = -1;
    int64_t                  completion_tokens   = 0;
    int64_t                  reasoning_tokens    = -1;
    std::vector<double>      token_conf;
    std::vector<std::string> raw_events;         /* raw SSE `data:` payloads for live replay */

    void ingest_event(const std::string& data, bool keep_raw_events) {
        if (keep_raw_events) raw_events.push_back(data);
        if (data == "[DONE]") {
            saw_done = true;
            return;
        }
        JsonVal j;
        if (!parse_json(data, &j) || j.type != JsonVal::Obj) return;
        if (const JsonVal* err = j.get("error"); err && err->type != JsonVal::Null) {
            had_error = true;
            saw_error_event = true;
            return;
        }
        if (id.empty()) {
            if (const JsonVal* v = j.get("id"); v && v->type == JsonVal::Str) id = v->str;
        }
        if (model.empty()) {
            if (const JsonVal* v = j.get("model"); v && v->type == JsonVal::Str) model = v->str;
        }
        if (created == 0) {
            if (const JsonVal* v = j.get("created"); v && v->is_num()) created = v->as_i64();
        }
        if (const JsonVal* u = j.get("usage"); u && u->type == JsonVal::Obj) {
            if (const JsonVal* pt = u->get("prompt_tokens"); pt && pt->is_num())
                prompt_tokens = pt->as_i64();
            if (const JsonVal* pd = u->get("prompt_tokens_details"); pd && pd->type == JsonVal::Obj) {
                if (const JsonVal* ct = pd->get("cached_tokens"); ct && ct->is_num() && ct->as_i64() >= 0)
                    cached_tokens = ct->as_i64();
            }
            if (const JsonVal* ct = u->get("completion_tokens"); ct && ct->is_num())
                completion_tokens = ct->as_i64();
            if (const JsonVal* cd = u->get("completion_tokens_details"); cd && cd->type == JsonVal::Obj) {
                if (const JsonVal* rt = cd->get("reasoning_tokens"); rt && rt->is_num())
                    reasoning_tokens = rt->as_i64();
            }
        }
        const JsonVal* choices = j.get("choices");
        if (!choices || choices->type != JsonVal::Arr || choices->arr.empty()) return;
        const JsonVal& c0 = choices->arr[0];
        if (c0.type != JsonVal::Obj) return;
        if (const JsonVal* fr = c0.get("finish_reason"); fr && fr->type == JsonVal::Str && !fr->str.empty()) {
            finish_reason = fr->str;
            saw_finish_reason = true;
        }

        size_t lp_added = 0;
        if (const JsonVal* lps = c0.get("logprobs"); lps && lps->type == JsonVal::Obj) {
            if (const JsonVal* lpc = lps->get("content"); lpc && lpc->type == JsonVal::Arr) {
                for (const JsonVal& ent : lpc->arr) {
                    if (ent.type != JsonVal::Obj) continue;
                    const JsonVal* top = ent.get("top_logprobs");
                    if (top && top->type == JsonVal::Arr && !top->arr.empty()) {
                        double acc = 0.0;
                        size_t cnt = 0;
                        for (const JsonVal& a : top->arr) {
                            if (const JsonVal* lp = a.get("logprob"); lp && lp->is_num() && std::isfinite(lp->as_f64())) {
                                acc += -lp->as_f64();
                                ++cnt;
                            }
                        }
                        if (cnt > 0) {
                            token_conf.push_back(acc / (double)cnt);
                            ++lp_added;
                            continue;
                        }
                    }
                    /* Do NOT push inverted -chosen_logprob when top_logprobs is absent!
                     * Higher = more confident; NLL (-chosen_logprob) is inverted and ranks worst branch #1. */
                    if (ent.get("logprob") && ent.get("logprob")->is_num()) {
                        ++lp_added;
                    }
                }
            }
        }

        bool text_added = false;
        if (const JsonVal* d = c0.get("delta"); d && d->type == JsonVal::Obj) {
            const JsonVal* rc = d->get("reasoning_content");
            if (!rc) rc = d->get("reasoning");
            if (rc && rc->type == JsonVal::Str && !rc->str.empty()) {
                saw_reasoning_field = true;
                reasoning_text += rc->str;
                text_added = true;
            }
            if (const JsonVal* ct = d->get("content"); ct && ct->type == JsonVal::Str && !ct->str.empty()) {
                content_text += ct->str;
                text_added = true;
            }
        } else if (const JsonVal* m = c0.get("message"); m && m->type == JsonVal::Obj) {
            const JsonVal* rc = m->get("reasoning_content");
            if (!rc) rc = m->get("reasoning");
            if (rc && rc->type == JsonVal::Str && !rc->str.empty()) {
                saw_reasoning_field = true;
                reasoning_text += rc->str;
                text_added = true;
            }
            if (const JsonVal* ct = m->get("content"); ct && ct->type == JsonVal::Str && !ct->str.empty()) {
                content_text += ct->str;
                text_added = true;
            }
        }

        if (lp_added > 0) n_tokens += (int64_t)lp_added;
        else if (text_added) ++n_tokens;
    }

    int64_t produced_tokens() const {
        return completion_tokens > 0 ? completion_tokens : n_tokens;
    }

    bool closed_think() const {
        if (saw_reasoning_field) return !content_text.empty();
        const std::string low = ascii_lower(content_text);
        return find_first_think_close_ci(low) != std::string_view::npos;
    }

    bool truncated_inside_think() const {
        if (saw_reasoning_field) return !reasoning_text.empty() && trim_sv(content_text).empty();
        const std::string low = ascii_lower(content_text);
        const size_t op = find_last_think_open_ci(low);
        if (op == std::string_view::npos) return false;
        const size_t cl = find_last_think_close_ci(low);
        return (cl == std::string_view::npos || op > cl);
    }

    std::string final_answer() const {
        if (saw_reasoning_field) return trim_sv(content_text);
        const std::string low = ascii_lower(content_text);
        const size_t pos = find_first_think_close_ci(low);
        if (pos != std::string_view::npos) {
            return trim_sv(std::string_view(content_text).substr(pos + 8));
        }
        return trim_sv(content_text);
    }

    std::string think_tail(size_t max_chars) const {
        if (max_chars == 0) return {};
        std::string th;
        if (saw_reasoning_field) {
            th = trim_sv(reasoning_text);
        } else {
            const std::string low = ascii_lower(content_text);
            const size_t cpos = find_first_think_close_ci(low);
            if (cpos != std::string_view::npos) {
                const size_t opos  = find_first_think_open_ci(low);
                const size_t start = (opos != std::string_view::npos && opos < cpos) ? (opos + 7) : 0;
                th = trim_sv(std::string_view(content_text).substr(start, cpos - start));
            }
        }
        if (th.empty()) return {};
        return trim_sv(utf8_safe_tail(th, max_chars));
    }
};

/* Strip auto-injected `logprobs` from an SSE event payload when client didn't ask for logprobs,
 * and drop auto-injected final usage-only event when client didn't request include_usage. */
bool sanitize_sse_event_for_client(const std::string& raw_data,
                                   bool strip_logprobs,
                                   bool strip_usage_chunk,
                                   std::string* out_data) {
    if (raw_data == "[DONE]") {
        *out_data = raw_data;
        return true;
    }
    if (!strip_logprobs && !strip_usage_chunk) {
        *out_data = raw_data;
        return true;
    }
    JsonVal j;
    if (!parse_json(raw_data, &j) || j.type != JsonVal::Obj) {
        *out_data = raw_data;
        return true;
    }
    JsonVal* choices = j.get_mut("choices");
    if (strip_usage_chunk && choices && choices->type == JsonVal::Arr && choices->arr.empty() &&
        j.get("usage") != nullptr) {
        return false; /* drop synthetic usage-only chunk */
    }
    if (strip_logprobs && choices && choices->type == JsonVal::Arr) {
        for (JsonVal& c : choices->arr) {
            if (c.type == JsonVal::Obj) c.erase("logprobs");
        }
    }
    *out_data = dump_json(j);
    return true;
}

std::string extract_content_text_json(const JsonVal& c) {
    if (c.type == JsonVal::Str) return c.str;
    if (c.type == JsonVal::Arr) {
        std::string out;
        for (const JsonVal& p : c.arr) {
            if (p.type != JsonVal::Obj) continue;
            const JsonVal* tp = p.get("type");
            const JsonVal* tx = p.get("text");
            if (tp && tp->type == JsonVal::Str && tp->str == "text" && tx && tx->type == JsonVal::Str) {
                if (!out.empty()) out.push_back('\n');
                out += tx->str;
            }
        }
        return out;
    }
    return {};
}

std::string extract_orig_user_prompt(const JsonVal& req_j) {
    const JsonVal* msgs = req_j.get("messages");
    if (!msgs || msgs->type != JsonVal::Arr) return {};
    std::vector<std::pair<std::string, std::string>> turns;
    for (const JsonVal& m : msgs->arr) {
        if (m.type != JsonVal::Obj) continue;
        const JsonVal* rv = m.get("role");
        const JsonVal* cv = m.get("content");
        if (!rv || rv->type != JsonVal::Str || !cv) continue;
        const std::string& role = rv->str;
        if (role != "user" && role != "system" && role != "developer" &&
            role != "assistant" && role != "tool")
            continue;
        std::string txt = extract_content_text_json(*cv);
        if (!txt.empty()) turns.emplace_back(role, std::move(txt));
    }
    if (turns.empty()) return {};
    if (turns.size() == 1 && turns[0].first == "user") return turns[0].second;
    std::string acc;
    for (const auto& kv : turns) {
        if (!acc.empty()) acc += "\n\n";
        acc += "[" + kv.first + "]\n" + kv.second;
    }
    return acc;
}

uint32_t compute_guard_flags_json(const JsonVal& j) {
    if (j.type != JsonVal::Obj) return 0u;
    uint32_t flags = 0u;
    if (const JsonVal* tl = j.get("tools"); tl && tl->type == JsonVal::Arr && !tl->arr.empty())
        flags |= OCAST_GUARD_HAS_TOOLS;
    if (const JsonVal* fn = j.get("functions"); fn && fn->type == JsonVal::Arr && !fn->arr.empty())
        flags |= OCAST_GUARD_HAS_TOOLS;
    if (const JsonVal* gr = j.get("grammar"); gr && gr->type == JsonVal::Str && !gr->str.empty())
        flags |= OCAST_GUARD_HAS_GRAMMAR;
    if (const JsonVal* js = j.get("json_schema"); js && js->type != JsonVal::Null)
        flags |= OCAST_GUARD_HAS_GRAMMAR;
    if (const JsonVal* rf = j.get("response_format"); rf && rf->type == JsonVal::Obj) {
        const JsonVal* tp = rf->get("type");
        if (tp && tp->type == JsonVal::Str && !tp->str.empty() && tp->str != "text")
            flags |= OCAST_GUARD_HAS_GRAMMAR;
    }
    if (const JsonVal* fc = j.get("opencast_force_close_hint"); fc && fc->type == JsonVal::Bool && fc->b)
        flags |= OCAST_GUARD_FORCE_CLOSE_HINT;

    if (const JsonVal* msgs = j.get("messages"); msgs && msgs->type == JsonVal::Arr && !msgs->arr.empty()) {
        int ua_turns = 0;
        std::string last_role;
        std::string latest_tool_text;
        bool latest_tool_err_bool = false;
        for (const JsonVal& m : msgs->arr) {
            if (m.type != JsonVal::Obj) continue;
            const JsonVal* rv = m.get("role");
            if (!rv || rv->type != JsonVal::Str) continue;
            last_role = rv->str;
            if (rv->str == "user" || rv->str == "assistant") {
                ++ua_turns;
            } else if (rv->str == "tool" || rv->str == "function") {
                flags |= OCAST_GUARD_TURN_TOOL_RESULT;
                latest_tool_err_bool = false;
                if (const JsonVal* ie = m.get("is_error"); ie && ie->type == JsonVal::Bool && ie->b)
                    latest_tool_err_bool = true;
                if (const JsonVal* cv = m.get("content"))
                    latest_tool_text = extract_content_text_json(*cv);
                else
                    latest_tool_text.clear();
            }
        }
        if (ua_turns > 1) flags |= OCAST_GUARD_TURN_MULTI;
        if (last_role == "user") flags |= OCAST_GUARD_TURN_BOUNDARY;
        if ((flags & OCAST_GUARD_TURN_TOOL_RESULT) != 0u) {
            if (latest_tool_err_bool) {
                flags |= OCAST_GUARD_TURN_TOOL_ERROR;
            } else if (!latest_tool_text.empty()) {
                const std::string low = ascii_lower(latest_tool_text);
                if (low.find("traceback (most recent") != std::string::npos ||
                    low.find("error:") != std::string::npos ||
                    low.find("\"error\"") != std::string::npos ||
                    low.find("exception:") != std::string::npos ||
                    low.find("non-zero exit") != std::string::npos ||
                    (low.find("exit code") != std::string::npos &&
                     low.find("exit code 0") == std::string::npos &&
                     low.find("exit code: 0") == std::string::npos)) {
                    flags |= OCAST_GUARD_TURN_TOOL_ERROR;
                }
            }
        }
    }
    return flags;
}

}  /* namespace */

uint32_t extract_request_guard_flags_json(const std::string& json_body) {
    JsonVal j;
    if (!parse_json(json_body, &j)) return 0u;
    return compute_guard_flags_json(j);
}

void ttc_extract_token_conf_from_sse(const std::string& sse_json, std::vector<double>* out_conf) {
    if (!out_conf) return;
    StreamCapture sc;
    sc.ingest_event(sse_json, false);
    *out_conf = sc.token_conf;
}

bool ttc_text_closed_think(const std::string& text) {
    StreamCapture sc;
    sc.content_text = text;
    return sc.closed_think();
}

bool ttc_text_truncated_in_think(const std::string& text) {
    StreamCapture sc;
    sc.content_text = text;
    return sc.truncated_inside_think();
}

std::string ttc_extract_final_answer_text(const std::string& text) {
    StreamCapture sc;
    sc.content_text = text;
    return sc.final_answer();
}

namespace {

bool is_ttc_eligible_chat_json(const JsonVal& j) {
    if (j.type != JsonVal::Obj) return false;
    const JsonVal* msgs = j.get("messages");
    if (!msgs || msgs->type != JsonVal::Arr || msgs->arr.empty()) return false;
    if (const JsonVal* nv = j.get("n"); nv && nv->is_num() && (nv->as_f64(1.0) > 1.0 || nv->as_i64(2) > 1)) return false;
    if (const JsonVal* tl = j.get("tools"); tl && tl->type == JsonVal::Arr && !tl->arr.empty())
        return false;
    if (const JsonVal* fn = j.get("functions"); fn && fn->type == JsonVal::Arr && !fn->arr.empty())
        return false;
    if (const JsonVal* gr = j.get("grammar"); gr && gr->type == JsonVal::Str && !gr->str.empty())
        return false;
    if (const JsonVal* js = j.get("json_schema"); js && js->type != JsonVal::Null)
        return false;
    if (const JsonVal* rf = j.get("response_format"); rf && rf->type == JsonVal::Obj) {
        const JsonVal* tp = rf->get("type");
        if (tp && tp->type == JsonVal::Str && tp->str != "text") return false;
    }
    if (const JsonVal* cv = j.get("control_vector")) {
        if (cv->type == JsonVal::Bool && !cv->b) return false;
        if (cv->type == JsonVal::Obj) {
            const JsonVal* en = cv->get("enabled");
            if (en && en->type == JsonVal::Bool && !en->b) return false;
        }
    }
    for (const JsonVal& m : msgs->arr) {
        if (m.type != JsonVal::Obj) continue;
        const JsonVal* c = m.get("content");
        if (c && c->type == JsonVal::Arr) {
            for (const JsonVal& part : c->arr) {
                if (part.type != JsonVal::Obj) return false;
                const JsonVal* tp = part.get("type");
                if (!tp || tp->type != JsonVal::Str || tp->str != "text") return false;
            }
        }
    }
    return true;
}

JsonVal build_completion_json(const StreamCapture& cap,
                              int64_t total_prompt_tok,
                              int64_t total_comp_tok) {
    const std::string id  = cap.id.empty() ? "chatcmpl-ocast-ttc" : cap.id;
    const std::string mdl = cap.model.empty() ? "opencast" : cap.model;
    const int64_t     ts  = cap.created > 0 ? cap.created : (int64_t)std::time(nullptr);

    JsonVal msg = JsonVal::make_obj();
    msg.set("role", JsonVal::make_str("assistant"));
    if (cap.saw_reasoning_field && !cap.reasoning_text.empty()) {
        msg.set("reasoning_content", JsonVal::make_str(cap.reasoning_text));
        msg.set("content", JsonVal::make_str(cap.content_text));
    } else {
        msg.set("content", JsonVal::make_str(cap.content_text));
    }

    JsonVal ch0 = JsonVal::make_obj();
    ch0.set("index", JsonVal::make_int(0));
    ch0.set("message", std::move(msg));
    ch0.set("finish_reason", JsonVal::make_str(cap.finish_reason.empty() ? "stop" : cap.finish_reason));

    JsonVal choices = JsonVal::make_arr();
    choices.arr.push_back(std::move(ch0));

    const int64_t ptok = total_prompt_tok > 0 ? total_prompt_tok : cap.prompt_tokens;
    const int64_t ctok = total_comp_tok > 0 ? total_comp_tok : cap.produced_tokens();
    JsonVal usage = JsonVal::make_obj();
    usage.set("prompt_tokens", JsonVal::make_int(ptok));
    usage.set("completion_tokens", JsonVal::make_int(ctok));
    usage.set("total_tokens", JsonVal::make_int(ptok + ctok));
    if (cap.cached_tokens >= 0) {
        JsonVal pd = JsonVal::make_obj();
        pd.set("cached_tokens", JsonVal::make_int(std::min<int64_t>(cap.cached_tokens, ptok)));
        usage.set("prompt_tokens_details", std::move(pd));
    }
    if (cap.reasoning_tokens >= 0) {
        JsonVal cd = JsonVal::make_obj();
        cd.set("reasoning_tokens", JsonVal::make_int(std::min<int64_t>(cap.reasoning_tokens, ctok)));
        usage.set("completion_tokens_details", std::move(cd));
    }

    JsonVal root = JsonVal::make_obj();
    root.set("id", JsonVal::make_str(id));
    root.set("object", JsonVal::make_str("chat.completion"));
    root.set("created", JsonVal::make_int(ts));
    root.set("model", JsonVal::make_str(mdl));
    root.set("choices", std::move(choices));
    root.set("usage", std::move(usage));
    return root;
}

void send_synthesized_sse_to_client(int client_fd,
                                    const StreamCapture& cap,
                                    int64_t total_prompt_tok,
                                    int64_t total_comp_tok,
                                    bool include_usage,
                                    const std::string& route_name,
                                    const std::atomic<bool>* stop_flag) {
    std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n";
    if (!route_name.empty()) hdr += "X-OpenCast-Route: " + route_name + "\r\n";
    hdr += "\r\n";
    if (!send_str(client_fd, hdr, stop_flag)) return;

    const std::string id  = cap.id.empty() ? "chatcmpl-ocast-ttc" : cap.id;
    const std::string mdl = cap.model.empty() ? "opencast" : cap.model;
    const int64_t     ts  = cap.created > 0 ? cap.created : (int64_t)std::time(nullptr);

    auto make_chunk = [&](JsonVal delta, const char* fin) {
        JsonVal c0 = JsonVal::make_obj();
        c0.set("index", JsonVal::make_int(0));
        c0.set("delta", std::move(delta));
        c0.set("finish_reason", fin ? JsonVal::make_str(fin) : JsonVal::make_null());
        JsonVal ch = JsonVal::make_arr();
        ch.arr.push_back(std::move(c0));
        JsonVal ev = JsonVal::make_obj();
        ev.set("id", JsonVal::make_str(id));
        ev.set("object", JsonVal::make_str("chat.completion.chunk"));
        ev.set("created", JsonVal::make_int(ts));
        ev.set("model", JsonVal::make_str(mdl));
        ev.set("choices", std::move(ch));
        return "data: " + dump_json(ev) + "\n\n";
    };

    {
        JsonVal d = JsonVal::make_obj();
        d.set("role", JsonVal::make_str("assistant"));
        if (!send_str(client_fd, make_chunk(std::move(d), nullptr), stop_flag)) return;
    }
    if (cap.saw_reasoning_field && !cap.reasoning_text.empty()) {
        JsonVal d = JsonVal::make_obj();
        d.set("reasoning_content", JsonVal::make_str(cap.reasoning_text));
        if (!send_str(client_fd, make_chunk(std::move(d), nullptr), stop_flag)) return;
    }
    if (!cap.content_text.empty()) {
        JsonVal d = JsonVal::make_obj();
        d.set("content", JsonVal::make_str(cap.content_text));
        if (!send_str(client_fd, make_chunk(std::move(d), nullptr), stop_flag)) return;
    }
    {
        JsonVal d = JsonVal::make_obj();
        const char* fr = cap.finish_reason.empty() ? "stop" : cap.finish_reason.c_str();
        if (!send_str(client_fd, make_chunk(std::move(d), fr), stop_flag)) return;
    }
    if (include_usage) {
        const int64_t ptok = total_prompt_tok > 0 ? total_prompt_tok : cap.prompt_tokens;
        const int64_t ctok = total_comp_tok > 0 ? total_comp_tok : cap.produced_tokens();
        JsonVal u = JsonVal::make_obj();
        u.set("prompt_tokens", JsonVal::make_int(ptok));
        u.set("completion_tokens", JsonVal::make_int(ctok));
        u.set("total_tokens", JsonVal::make_int(ptok + ctok));
        if (cap.cached_tokens >= 0) {
            JsonVal pd = JsonVal::make_obj();
            pd.set("cached_tokens", JsonVal::make_int(std::min<int64_t>(cap.cached_tokens, ptok)));
            u.set("prompt_tokens_details", std::move(pd));
        }
        if (cap.reasoning_tokens >= 0) {
            JsonVal cd = JsonVal::make_obj();
            cd.set("reasoning_tokens", JsonVal::make_int(std::min<int64_t>(cap.reasoning_tokens, ctok)));
            u.set("completion_tokens_details", std::move(cd));
        }
        JsonVal ev = JsonVal::make_obj();
        ev.set("id", JsonVal::make_str(id));
        ev.set("object", JsonVal::make_str("chat.completion.chunk"));
        ev.set("created", JsonVal::make_int(ts));
        ev.set("model", JsonVal::make_str(mdl));
        ev.set("choices", JsonVal::make_arr());
        ev.set("usage", std::move(u));
        if (!send_str(client_fd, "data: " + dump_json(ev) + "\n\n", stop_flag)) return;
    }
    (void)send_str(client_fd, "data: [DONE]\n\n", stop_flag);
}

}  /* namespace */

/* ================================================================ 6. TtcGateway::Impl */

struct TtcGateway::Impl {
    static constexpr size_t kMaxConcurrentWorkers = 64;
    TtcGatewayConfig      cfg;
    BundlePolicy          policy;
    std::atomic<int>      listen_fd{ -1 };
    int                   actual_port = 0;
    std::atomic<bool>     stopping{ false };
    std::atomic<bool>     is_running{ false };
    std::thread           accept_thread;
    std::mutex            workers_mu;
    std::vector<std::pair<uint64_t, std::thread>> workers;
    std::vector<std::thread> finished_workers;
    uint64_t              next_worker_id = 1;
    std::mutex            prefill_handshake_mu;

    std::atomic<uint64_t> st_requests_total{ 0 };
    std::atomic<uint64_t> st_passthrough_total{ 0 };
    std::atomic<uint64_t> st_ttc_probed{ 0 };
    std::atomic<uint64_t> st_ttc_fast_exit_light{ 0 };
    std::atomic<uint64_t> st_ttc_fast_exit_late_fork{ 0 };
    std::atomic<uint64_t> st_ttc_fast_exit_consensus{ 0 };
    std::atomic<uint64_t> st_ttc_synthesized{ 0 };
    std::atomic<uint64_t> st_judge_pins_armed{ 0 };
    std::atomic<uint64_t> st_guard_tickets_armed{ 0 };

    std::string backend_host_hdr() const {
        return cfg.backend_host + ":" + std::to_string(cfg.backend_port);
    }

    void drain_finished_workers() {
        std::vector<std::thread> to_join;
        {
            std::lock_guard<std::mutex> lk(workers_mu);
            to_join.swap(finished_workers);
        }
        for (auto& th : to_join) {
            if (th.joinable()) th.join();
        }
    }

    void reap_finished_workers_locked(uint64_t finished_id) {
        for (auto it = workers.begin(); it != workers.end(); ++it) {
            if (it->first == finished_id) {
                finished_workers.push_back(std::move(it->second));
                workers.erase(it);
                break;
            }
        }
    }

    void accept_loop() {
        while (!stopping.load(std::memory_order_acquire)) {
            drain_finished_workers();
            const int lfd = listen_fd.load(std::memory_order_acquire);
            if (lfd < 0) break;
            struct pollfd pfd{ lfd, POLLIN, 0 };
            const int pr = ::poll(&pfd, 1, 150);
            if (pr <= 0) continue;
            struct sockaddr_storage peer{};
            socklen_t plen = sizeof(peer);
            const int cfd = ::accept(lfd, reinterpret_cast<struct sockaddr*>(&peer), &plen);
            if (cfd < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
                if (stopping.load(std::memory_order_acquire)) break;
                continue;
            }
            set_nodelay(cfd);
            drain_finished_workers();
            bool should_stop = false;
            bool overloaded = false;
            {
                std::lock_guard<std::mutex> lk(workers_mu);
                if (stopping.load(std::memory_order_acquire)) {
                    should_stop = true;
                } else if (workers.size() >= kMaxConcurrentWorkers) {
                    overloaded = true;
                } else {
                    const uint64_t wid = next_worker_id++;
                    try {
                        workers.reserve(workers.size() + 1);
                        workers.emplace_back(wid, std::thread([this, cfd, wid]() {
                            handle_client(cfd);
                            std::lock_guard<std::mutex> wlk(workers_mu);
                            if (!stopping.load(std::memory_order_acquire)) {
                                reap_finished_workers_locked(wid);
                            }
                        }));
                    } catch (...) {
                        overloaded = true;
                    }
                }
            }
            if (should_stop) {
                ::close(cfd);
                break;
            }
            if (overloaded) {
                struct timeval tv{};
                tv.tv_sec = 2;
                (void)::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
                send_http_json(cfd, 503, "Service Unavailable",
                               "{\"error\":{\"message\":\"opencast ttc gateway concurrency limit reached\"}}",
                               {}, &stopping);
                ::close(cfd);
                continue;
            }
        }
    }

    void raw_proxy_request(int client_fd, const ParsedHttpReq& req, uint32_t guard_flags = 0u) {
        st_passthrough_total.fetch_add(1, std::memory_order_relaxed);
        const bool arm_guard = cfg.in_process_telemetry && (guard_flags != 0u);
        std::unique_lock<std::mutex> hlk(prefill_handshake_mu, std::defer_lock);
        uint32_t armed_seq = 0u;
        uint32_t cur0      = 0u;
        if (arm_guard) {
            hlk.lock();
            cur0 = telemetry_snapshot_cursor();
            bool skip_ans = false;
            if ((guard_flags & OCAST_GUARD_HAS_TOOLS) != 0u) {
                if (const auto* tp = policy.resolve_profile("", /*has_tools=*/true, "")) {
                    skip_ans = tp->skip_answer;
                }
            }
            armed_seq = telemetry_arm_request_ticket(-1, skip_ans, guard_flags, -1);
            st_guard_tickets_armed.fetch_add(1, std::memory_order_relaxed);
        }
        std::string cerr;
        const int bfd = connect_tcp(cfg.backend_host, cfg.backend_port, &cerr,
                                    cfg.upstream_timeout_sec > 0 ? cfg.upstream_timeout_sec : 60);
        if (bfd < 0) {
            if (armed_seq != 0u) telemetry_disarm_judge_pin(armed_seq);
            if (hlk.owns_lock()) hlk.unlock();
            send_http_json(client_fd, 502, "Bad Gateway",
                           "{\"error\":{\"message\":\"opencast ttc gateway: backend unreachable\"}}",
                           {}, &stopping);
            return;
        }
        std::string wire;
        wire.reserve(req.body.size() + 512);
        wire += req.method + " " + req.target + " HTTP/1.1\r\n";
        wire += "Host: " + backend_host_hdr() + "\r\n";
        wire += "Connection: close\r\n";
        for (const auto& kv : req.headers.items) {
            const std::string lk = ascii_lower(kv.first);
            if (lk == "host" || lk == "connection" || lk == "transfer-encoding" || lk == "content-length")
                continue;
            wire += kv.first + ": " + kv.second + "\r\n";
        }
        if (!req.body.empty() || req.method == "POST" || req.method == "PUT") {
            wire += "Content-Length: " + std::to_string(req.body.size()) + "\r\n";
        }
        wire += "\r\n";
        wire += req.body;
        if (!send_str(bfd, wire, &stopping)) {
            if (armed_seq != 0u) telemetry_disarm_judge_pin(armed_seq);
            if (hlk.owns_lock()) hlk.unlock();
            ::close(bfd);
            return;
        }
        /* Stream raw HTTP response bytes straight through to client. */
        char buf[16384];
        bool first_chunk = true;
        const int idle_ms = upstream_timeout_ms();
        auto last_activity = std::chrono::steady_clock::now();
        bool sent_any = false;
        bool timed_out = false;
        while (!stopping.load(std::memory_order_relaxed)) {
            if (hlk.owns_lock()) {
                RouteTelemetryEvent tev{};
                if (telemetry_read_after(cur0, &tev)) {
                    hlk.unlock();
                }
            }
            int poll_ms = hlk.owns_lock() ? 20 : 200;
            if (idle_ms > 0) {
                const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - last_activity).count();
                if (elapsed_ms >= idle_ms) {
                    timed_out = true;
                    break;
                }
                const int64_t rem_ms = static_cast<int64_t>(idle_ms) - elapsed_ms;
                poll_ms = static_cast<int>(std::min<int64_t>(poll_ms, std::max<int64_t>(1, rem_ms)));
            }
            struct pollfd pfd{ bfd, POLLIN, 0 };
            const int pr = ::poll(&pfd, 1, poll_ms);
            if (pr == 0) {
                if (idle_ms > 0) {
                    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - last_activity).count();
                    if (elapsed_ms >= idle_ms) {
                        timed_out = true;
                        break;
                    }
                }
                continue;
            }
            if (pr < 0) {
                if (errno == EINTR) continue;
                break;
            }
            const ssize_t r = ::recv(bfd, buf, sizeof(buf), 0);
            if (r < 0 && errno == EINTR) continue;
            if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                if (idle_ms > 0) {
                    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - last_activity).count();
                    if (elapsed_ms >= idle_ms) {
                        timed_out = true;
                        break;
                    }
                }
                continue;
            }
            if (first_chunk && hlk.owns_lock()) {
                first_chunk = false;
                if (armed_seq != 0u) telemetry_disarm_judge_pin(armed_seq);
                hlk.unlock();
            }
            if (r <= 0) break;
            last_activity = std::chrono::steady_clock::now();
            sent_any = true;
            if (!send_all(client_fd, buf, (size_t)r, &stopping)) break;
        }
        if (hlk.owns_lock()) {
            if (armed_seq != 0u) telemetry_disarm_judge_pin(armed_seq);
            hlk.unlock();
        }
        ::close(bfd);
        if (timed_out && !sent_any) {
            send_http_json(client_fd, 504, "Gateway Timeout",
                           "{\"error\":{\"message\":\"opencast ttc gateway: upstream timeout\"}}",
                           {}, &stopping);
        }
    }

    void handle_stats_endpoint(int client_fd) {
        JsonVal o = JsonVal::make_obj();
        o.set("version", JsonVal::make_str("6.5.0"));
        o.set("in_process_telemetry", JsonVal::make_bool(cfg.in_process_telemetry));
        o.set("backend", JsonVal::make_str(backend_host_hdr()));
        o.set("ttc_enabled", JsonVal::make_bool(policy.multi_stream_ttc.enabled));
        o.set("n_streams", JsonVal::make_int(policy.multi_stream_ttc.n_streams));
        o.set("requests_total", JsonVal::make_int((int64_t)st_requests_total.load()));
        o.set("passthrough_total", JsonVal::make_int((int64_t)st_passthrough_total.load()));
        o.set("ttc_probed", JsonVal::make_int((int64_t)st_ttc_probed.load()));
        o.set("ttc_fast_exit_light", JsonVal::make_int((int64_t)st_ttc_fast_exit_light.load()));
        o.set("ttc_fast_exit_late_fork", JsonVal::make_int((int64_t)st_ttc_fast_exit_late_fork.load()));
        o.set("ttc_fast_exit_consensus", JsonVal::make_int((int64_t)st_ttc_fast_exit_consensus.load()));
        o.set("ttc_synthesized", JsonVal::make_int((int64_t)st_ttc_synthesized.load()));
        o.set("judge_pins_armed", JsonVal::make_int((int64_t)st_judge_pins_armed.load()));
        o.set("guard_tickets_armed", JsonVal::make_int((int64_t)st_guard_tickets_armed.load()));
        send_http_json(client_fd, 200, "OK", dump_json(o), {}, &stopping);
    }

    void handle_client(int cfd) {
        static constexpr int kClientSendTimeoutSec = 5;
        struct timeval snd_tv{};
        snd_tv.tv_sec = kClientSendTimeoutSec;
        (void)::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &snd_tv, sizeof(snd_tv));

        BufferedSocket client_sock(cfd, &stopping);
        ParsedHttpReq req;
        if (!read_http_request(client_sock, &req)) return;
        st_requests_total.fetch_add(1, std::memory_order_relaxed);

        if (req.method == "GET" && req.path == "/_opencast/ttc/stats") {
            handle_stats_endpoint(client_sock.fd);
            return;
        }

        const bool is_chat = (req.method == "POST") &&
                             (req.path == "/v1/chat/completions" || req.path == "/chat/completions");
        if (!is_chat || !req.headers.get("x-opencast-internal-ttc").empty()) {
            raw_proxy_request(client_sock.fd, req, 0u);
            return;
        }

        JsonVal req_j;
        const bool parsed_ok = parse_json(req.body, &req_j);
        uint32_t gflags = parsed_ok ? compute_guard_flags_json(req_j) : 0u;
        const std::string fc_hdr = trim_sv(req.headers.get("x-opencast-force-close"));
        if (!fc_hdr.empty() && fc_hdr != "0" && ascii_lower(fc_hdr) != "false") {
            gflags |= OCAST_GUARD_FORCE_CLOSE_HINT;
        }

        if (!parsed_ok ||
            !policy.multi_stream_ttc.enabled ||
            policy.multi_stream_ttc.n_streams <= 1 ||
            !is_ttc_eligible_chat_json(req_j)) {
            raw_proxy_request(client_sock.fd, req, gflags);
            return;
        }

        handle_ttc_chat(client_sock.fd, req, req_j, gflags);
    }

    void deliver_captured_stream(int client_fd,
                                 BackendHttpStream* live_s0,
                                 StreamCapture& cap,
                                 bool client_wants_stream,
                                 bool strip_logprobs,
                                 bool client_include_usage,
                                 int64_t total_prompt_tok,
                                 int64_t total_comp_tok,
                                 const std::string& route_name) {
        if (client_wants_stream) {
            if (live_s0 != nullptr) {
                /* Replay buffered Stream 0 SSE frames and continue live streaming with 0 overhead. */
                std::string hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Connection: close\r\n";
                if (!route_name.empty()) hdr += "X-OpenCast-Route: " + route_name + "\r\n";
                hdr += "\r\n";
                if (!send_str(client_fd, hdr, &stopping)) return;
                const bool strip_usage = !client_include_usage;
                for (const std::string& ev : cap.raw_events) {
                    std::string out_ev;
                    if (sanitize_sse_event_for_client(ev, strip_logprobs, strip_usage, &out_ev)) {
                        if (!send_str(client_fd, "data: " + out_ev + "\n\n", &stopping)) return;
                    }
                }
                while (!cap.saw_done && !live_s0->body_eof && !cap.had_error) {
                    std::string ev;
                    bool eof = false;
                    if (!live_s0->next_sse_data(&ev, &eof)) {
                        cap.had_error = true;
                        break;
                    }
                    if (eof) break;
                    cap.ingest_event(ev, false);
                    std::string out_ev;
                    if (sanitize_sse_event_for_client(ev, strip_logprobs, strip_usage, &out_ev)) {
                        if (!send_str(client_fd, "data: " + out_ev + "\n\n", &stopping)) return;
                    }
                }
                if (!cap.saw_done && !cap.saw_finish_reason) {
                    cap.had_error = true;
                }
                if (cap.had_error && !cap.saw_error_event) {
                    (void)send_str(client_fd,
                        "data: {\"error\":{\"message\":\"upstream SSE stream truncated or failed\",\"type\":\"upstream_error\"}}\n\n",
                        &stopping);
                }
                if (!cap.saw_done) {
                    (void)send_str(client_fd, "data: [DONE]\n\n", &stopping);
                }
                return;
            }
            send_synthesized_sse_to_client(client_fd, cap, total_prompt_tok, total_comp_tok,
                                           client_include_usage, route_name, &stopping);
            return;
        }

        /* Client requested blocking JSON (`stream: false`): drain live_s0 if still open. */
        if (live_s0 != nullptr) {
            while (!cap.saw_done && !live_s0->body_eof && !cap.had_error) {
                std::string ev;
                bool eof = false;
                if (!live_s0->next_sse_data(&ev, &eof)) {
                    cap.had_error = true;
                    break;
                }
                if (eof) break;
                cap.ingest_event(ev, false);
            }
            if (!cap.saw_done && !cap.saw_finish_reason) {
                cap.had_error = true;
            }
            if (cap.had_error) {
                send_http_json(client_fd, 502, "Bad Gateway",
                               "{\"error\":{\"message\":\"upstream SSE stream truncated or failed\",\"type\":\"upstream_error\"}}",
                               route_name, &stopping);
                return;
            }
        }
        const JsonVal out = build_completion_json(cap, total_prompt_tok, total_comp_tok);
        send_http_json(client_fd, 200, "OK", dump_json(out), route_name, &stopping);
    }

    int upstream_timeout_ms() const {
        if (cfg.upstream_timeout_sec <= 0) return 0;
        const int64_t ms = static_cast<int64_t>(cfg.upstream_timeout_sec) * 1000LL;
        return static_cast<int>(std::min<int64_t>(ms, std::numeric_limits<int>::max()));
    }

    void handle_ttc_chat(int client_fd, const ParsedHttpReq& req, const JsonVal& orig_j,
                         uint32_t guard_flags = 0u) {
        const MultiStreamTtcPolicy& ttc = policy.multi_stream_ttc;
        st_ttc_probed.fetch_add(1, std::memory_order_relaxed);

        const bool client_wants_stream =
            (orig_j.get("stream") && orig_j.get("stream")->type == JsonVal::Bool && orig_j.get("stream")->b);
        bool client_wanted_logprobs =
            (orig_j.get("logprobs") && orig_j.get("logprobs")->type == JsonVal::Bool && orig_j.get("logprobs")->b) ||
            (orig_j.get("top_logprobs") && orig_j.get("top_logprobs")->is_num() &&
             orig_j.get("top_logprobs")->as_i64() > 0);
        bool client_include_usage = false;
        if (const JsonVal* so = orig_j.get("stream_options"); so && so->type == JsonVal::Obj) {
            if (const JsonVal* iu = so->get("include_usage"); iu && iu->type == JsonVal::Bool)
                client_include_usage = iu->b;
        }
        const double  req_temp   = orig_j.get("temperature") ? orig_j.get("temperature")->as_f64(0.7) : 0.7;
        const double  req_top_p  = orig_j.get("top_p")       ? orig_j.get("top_p")->as_f64(0.95)      : 0.95;
        const int64_t req_top_k  = orig_j.get("top_k")       ? orig_j.get("top_k")->as_i64(20)        : 20;
        const int64_t req_seed   = orig_j.get("seed")        ? orig_j.get("seed")->as_i64(42)         : 42;
        int64_t req_max_tok = 0;
        if (const JsonVal* mt = orig_j.get("max_tokens"); mt && mt->is_num()) req_max_tok = mt->as_i64();
        else if (const JsonVal* mct = orig_j.get("max_completion_tokens"); mct && mct->is_num())
            req_max_tok = mct->as_i64();

        /* 1. Build Stream 0 SSE probe request. */
        JsonVal s0_j = orig_j;
        s0_j.set("stream", JsonVal::make_bool(true));
        {
            JsonVal so = s0_j.get("stream_options") && s0_j.get("stream_options")->type == JsonVal::Obj
                             ? *s0_j.get("stream_options")
                             : JsonVal::make_obj();
            so.set("include_usage", JsonVal::make_bool(true));
            s0_j.set("stream_options", std::move(so));
        }
        const bool auto_injected_logprobs = (ttc.deepconf_rank && !client_wanted_logprobs);
        if (auto_injected_logprobs) {
            s0_j.set("logprobs", JsonVal::make_bool(true));
            s0_j.set("top_logprobs", JsonVal::make_int(5));
        }

        std::string cerr;
        BackendHttpStream s0_stream(-1, &stopping, upstream_timeout_ms());
        StreamCapture cap0;
        int32_t latched_route   = -1;
        float   latched_diff    = 1.0f;
        bool    latched_forced  = false;
        bool    got_telem       = false;

        {
            std::lock_guard<std::mutex> hlk(prefill_handshake_mu);
            const uint32_t cur0 = telemetry_snapshot_cursor();
            JudgePinDisarmGuard s0_pin_guard;
            if (cfg.in_process_telemetry && guard_flags != 0u) {
                s0_pin_guard.reset(telemetry_arm_request_ticket(-1, false, guard_flags, -1));
                st_guard_tickets_armed.fetch_add(1, std::memory_order_relaxed);
            }
            const int bfd = connect_tcp(cfg.backend_host, cfg.backend_port, &cerr,
                                        cfg.upstream_timeout_sec > 0 ? cfg.upstream_timeout_sec : 60);
            if (bfd < 0) {
                send_http_json(client_fd, 502, "Bad Gateway",
                               "{\"error\":{\"message\":\"opencast ttc gateway: backend unreachable\"}}",
                               {}, &stopping);
                return;
            }
            s0_stream = BackendHttpStream(bfd, &stopping, upstream_timeout_ms());
            const std::string wire = build_backend_http_post(
                req.target, backend_host_hdr(), req.headers, dump_json(s0_j));
            if (!send_str(s0_stream.sock.fd, wire, &stopping) || !s0_stream.read_response_headers()) {
                send_http_json(client_fd, 502, "Bad Gateway",
                               "{\"error\":{\"message\":\"opencast ttc gateway: backend stream 0 failed\"}}",
                               {}, &stopping);
                return;
            }
            if (s0_stream.status_code != 200) {
                std::string err_body;
                (void)s0_stream.read_full_body(&err_body);
                send_http_json(client_fd, s0_stream.status_code, "Error", err_body, {}, &stopping);
                return;
            }
            /* Read until prefill finishes (either telemetry ring advances OR 1st token arrives). */
            while (!cap0.saw_done && !s0_stream.body_eof) {
                std::string ev;
                bool eof = false;
                if (!s0_stream.next_sse_data(&ev, &eof)) {
                    cap0.had_error = true;
                    break;
                }
                if (eof) break;
                cap0.ingest_event(ev, /*keep_raw_events=*/true);
                RouteTelemetryEvent tev{};
                if (cfg.in_process_telemetry && telemetry_read_after(cur0, &tev)) {
                    latched_route  = tev.route;
                    latched_diff   = (float)tev.difficulty_q * 0.001f;
                    latched_forced = (tev.forced != 0);
                    got_telem      = true;
                    break;
                }
                if (cap0.n_tokens >= 1 || cap0.had_error) {
                    if (cfg.in_process_telemetry && telemetry_read_after(cur0, &tev)) {
                        latched_route  = tev.route;
                        latched_diff   = (float)tev.difficulty_q * 0.001f;
                        latched_forced = (tev.forced != 0);
                        got_telem      = true;
                    }
                    break;
                }
            }
        }

        const std::string orig_prompt = extract_orig_user_prompt(orig_j);
        std::string rname;
        const std::string hdr_override = trim_sv(req.headers.get("x-opencast-route"));
        if (!hdr_override.empty()) {
            rname = hdr_override;
            for (size_t ri = 0; ri < policy.route_names.size(); ++ri) {
                if (policy.route_names[ri] == rname) { latched_route = (int32_t)ri; break; }
            }
        } else if (got_telem) {
            rname = policy.route_name_at(latched_route);
        } else if (!cfg.in_process_telemetry) {
            rname = ttc_classify_route_fallback(orig_prompt, policy);
            for (size_t ri = 0; ri < policy.route_names.size(); ++ri) {
                if (policy.route_names[ri] == rname) { latched_route = (int32_t)ri; break; }
            }
        }

        /* 2. Light / non-TTC route (or v6.5 ML Value-Head easy-prompt fast-path) -> single-stream! */
        const bool easy_value_bypass =
            (got_telem && !latched_forced && hdr_override.empty() &&
             policy.ml_router.enabled && policy.ml_router.has_val_head &&
             policy.ml_router.ttc_min_difficulty > 0.0f &&
             latched_diff < policy.ml_router.ttc_min_difficulty);
        if (!ttc.matches_route(rname) || easy_value_bypass) {
            st_ttc_fast_exit_light.fetch_add(1, std::memory_order_relaxed);
            deliver_captured_stream(client_fd, &s0_stream, cap0, client_wants_stream,
                                    auto_injected_logprobs, client_include_usage,
                                    0, 0, rname);
            return;
        }

        /* 3. Adaptive Late-Forking on TTC routes (`python_backend` / `math_formal`). */
        const int32_t eff_trigger =
            (rname == "math_formal" && ttc.math_trigger_think_tokens > 0)
                ? ttc.math_trigger_think_tokens
                : ttc.trigger_think_tokens;
        if (eff_trigger > 0) {
            while (!cap0.saw_done && !s0_stream.body_eof && !cap0.had_error && cap0.n_tokens < eff_trigger) {
                if (cap0.closed_think()) break;
                std::string ev;
                bool eof = false;
                if (!s0_stream.next_sse_data(&ev, &eof)) {
                    cap0.had_error = true;
                    break;
                }
                if (eof) break;
                cap0.ingest_event(ev, /*keep_raw_events=*/client_wants_stream);
            }
            if (cap0.had_error || cap0.saw_done || s0_stream.body_eof ||
                (cap0.closed_think() && cap0.n_tokens < eff_trigger)) {
                if (s0_stream.body_eof && !cap0.saw_done && !cap0.saw_finish_reason) {
                    cap0.had_error = true;
                }
                st_ttc_fast_exit_late_fork.fetch_add(1, std::memory_order_relaxed);
                deliver_captured_stream(client_fd, &s0_stream, cap0, client_wants_stream,
                                        auto_injected_logprobs, client_include_usage,
                                        0, 0, rname);
                return;
            }
        }
        if (cap0.had_error || s0_stream.body_eof) {
            if (s0_stream.body_eof && !cap0.saw_done && !cap0.saw_finish_reason) {
                cap0.had_error = true;
            }
            deliver_captured_stream(client_fd, &s0_stream, cap0, client_wants_stream,
                                    auto_injected_logprobs, client_include_usage,
                                    0, 0, rname);
            return;
        }
        /* We are committing to multi-stream TTC; raw SSE replay of Stream 0 is no longer needed. */
        cap0.raw_events.clear();

        auto make_sibling_json = [&](int32_t k) -> JsonVal {
            static constexpr const char* kHints[4] = {
                "\n\n[Perspective: Derive the solution from first principles and verify every step on small hand-worked examples.]",
                "\n\n[Perspective: Focus on algorithmic optimality, tight data structures, and exact asymptotic time and space complexity.]",
                "\n\n[Perspective: Explore a genuinely alternative paradigm, mathematical formulation, or proof strategy.]",
                "\n\n[Perspective: Design adversarial edge cases, minimal/maximal boundaries, and counterexamples first before finalizing.]",
            };
            JsonVal sj = s0_j;
            if (ttc.diverse_branches) {
                if (JsonVal* msgs = sj.get_mut("messages"); msgs && msgs->type == JsonVal::Arr) {
                    for (int idx = (int)msgs->arr.size() - 1; idx >= 0; --idx) {
                        JsonVal& m = msgs->arr[(size_t)idx];
                        if (m.type != JsonVal::Obj) continue;
                        const JsonVal* rv = m.get("role");
                        if (!rv || rv->type != JsonVal::Str || rv->str != "user") continue;
                        if (JsonVal* cv = m.get_mut("content")) {
                            if (cv->type == JsonVal::Str) {
                                cv->str += kHints[k % 4];
                                break;
                            }
                            if (cv->type == JsonVal::Arr) {
                                JsonVal p = JsonVal::make_obj();
                                p.set("type", JsonVal::make_str("text"));
                                p.set("text", JsonVal::make_str(kHints[k % 4]));
                                cv->arr.push_back(std::move(p));
                                break;
                            }
                        }
                    }
                }
            }
            const float btemp = ttc.branch_temp(k, (float)req_temp);
            const double clean_btemp = std::round((double)btemp * 1e6) / 1e6;
            sj.set("temperature", JsonVal::make_float(clean_btemp));
            if (btemp <= 0.0f) {
                sj.set("top_k", JsonVal::make_int(1));
                sj.set("top_p", JsonVal::make_float(1.0));
            }
            sj.set("seed", JsonVal::make_int(
                static_cast<int64_t>(static_cast<uint64_t>(req_seed) + static_cast<uint64_t>(k))));
            return sj;
        };

        /* 4. Drain Stream 0 + (n_streams - 1) parallel sibling streams concurrently. */
        const int32_t n_streams = ttc.n_streams;
        std::vector<StreamCapture> caps((size_t)n_streams);
        caps[0] = std::move(cap0);

        std::thread t0([&]() {
            while (!caps[0].saw_done && !s0_stream.body_eof && !caps[0].had_error) {
                std::string ev;
                bool eof = false;
                if (!s0_stream.next_sse_data(&ev, &eof)) {
                    caps[0].had_error = true;
                    break;
                }
                if (eof) break;
                caps[0].ingest_event(ev, false);
            }
            if (!caps[0].saw_done && !caps[0].saw_finish_reason) {
                caps[0].had_error = true;
            }
        });

        std::vector<std::thread> sib_threads;
        sib_threads.reserve((size_t)(n_streams - 1));
        for (int32_t k = 1; k < n_streams; ++k) {
            sib_threads.emplace_back([&, k]() {
                const std::string body_k = dump_json(make_sibling_json(k));
                BackendHttpStream sk(-1, &stopping, upstream_timeout_ms());
                {
                    std::lock_guard<std::mutex> hlk(prefill_handshake_mu);
                    std::string serr;
                    const int bfd = connect_tcp(cfg.backend_host, cfg.backend_port, &serr,
                                                cfg.upstream_timeout_sec > 0 ? cfg.upstream_timeout_sec : 60);
                    if (bfd < 0) { caps[(size_t)k].had_error = true; return; }
                    sk = BackendHttpStream(bfd, &stopping, upstream_timeout_ms());
                    const std::string wire = build_backend_http_post(
                        req.target, backend_host_hdr(), req.headers, body_k);
                    if (!send_str(sk.sock.fd, wire, &stopping) || !sk.read_response_headers() ||
                        sk.status_code != 200) {
                        caps[(size_t)k].had_error = true;
                        return;
                    }
                    while (!caps[(size_t)k].saw_done && !sk.body_eof && caps[(size_t)k].n_tokens < 1) {
                        std::string ev;
                        bool eof = false;
                        if (!sk.next_sse_data(&ev, &eof)) {
                            caps[(size_t)k].had_error = true;
                            break;
                        }
                        if (eof) break;
                        caps[(size_t)k].ingest_event(ev, false);
                        if (caps[(size_t)k].had_error) break;
                    }
                }
                while (!caps[(size_t)k].saw_done && !sk.body_eof && !caps[(size_t)k].had_error) {
                    std::string ev;
                    bool eof = false;
                    if (!sk.next_sse_data(&ev, &eof)) {
                        caps[(size_t)k].had_error = true;
                        break;
                    }
                    if (eof) break;
                    caps[(size_t)k].ingest_event(ev, false);
                }
                if (!caps[(size_t)k].saw_done && !caps[(size_t)k].saw_finish_reason) {
                    caps[(size_t)k].had_error = true;
                }
            });
        }

        if (t0.joinable()) t0.join();
        for (auto& th : sib_threads) if (th.joinable()) th.join();

        /* 5. Candidate extraction, Python syntax sanity filter, DeepConf W=2048 ranking & consensus. */
        struct TtcCandidate {
            size_t      idx       = 0;
            int64_t     tok       = 0;
            bool        has_code  = false;
            bool        sane_code = false;
            double      deepconf  = 0.0;
            std::string ans;
            std::string think_tail;
            std::string canon;
        };

        int64_t total_branch_tok = 0;
        const int64_t base_prompt_tok = caps[0].prompt_tokens;
        std::vector<TtcCandidate> raw_cands;
        raw_cands.reserve(caps.size());
        bool any_fenced_code = false;
        bool any_sane_code   = false;

        for (size_t i = 0; i < caps.size(); ++i) {
            const StreamCapture& g = caps[i];
            const int64_t prod = g.produced_tokens();
            total_branch_tok += prod;
            if (g.had_error || g.truncated_inside_think()) continue;
            std::string ans = g.final_answer();
            if (ans.empty()) continue;

            TtcCandidate c;
            c.idx = i;
            c.tok = prod;
            const std::string fenced = ttc_extract_last_fenced_code(ans);
            c.has_code  = !fenced.empty();
            c.sane_code = c.has_code && ttc_python_code_syntax_sane(fenced);
            if (c.has_code) any_fenced_code = true;
            if (c.sane_code) any_sane_code = true;
            if (ttc.deepconf_rank && !g.token_conf.empty()) {
                c.deepconf = ttc_deepconf_lowest_group(g.token_conf.data(), g.token_conf.size(), 2048);
            }
            if (ttc.synth_think_tail_chars > 0) {
                c.think_tail = g.think_tail((size_t)ttc.synth_think_tail_chars);
            }
            if (ttc.canonical_fast_exit) {
                c.canon = ttc_canonicalize_answer(ans, rname);
            }
            c.ans = std::move(ans);
            raw_cands.push_back(std::move(c));
        }

        std::vector<TtcCandidate> cands;
        cands.reserve(raw_cands.size());
        for (auto& c : raw_cands) {
            if (rname == "python_backend" && any_fenced_code && !c.has_code) continue;
            if (rname == "python_backend" && ttc.code_syntax_filter && any_sane_code && !c.sane_code)
                continue;
            cands.push_back(std::move(c));
        }

        if (ttc.deepconf_rank && cands.size() > 1) {
            std::stable_sort(cands.begin(), cands.end(),
                             [](const TtcCandidate& a, const TtcCandidate& b) {
                                 return a.deepconf > b.deepconf;
                             });
            if (ttc.deepconf_min_ratio > 0.0f && cands.size() >= 3 && cands[0].deepconf > 0.0) {
                const double thresh = (double)ttc.deepconf_min_ratio * cands[0].deepconf;
                while (cands.size() > 2 && cands.back().deepconf > 0.0 && cands.back().deepconf < thresh) {
                    cands.pop_back();
                }
            }
        }

        auto return_branch = [&](size_t cap_idx) {
            st_ttc_fast_exit_consensus.fetch_add(1, std::memory_order_relaxed);
            deliver_captured_stream(client_fd, nullptr, caps[cap_idx], client_wants_stream,
                                    auto_injected_logprobs, client_include_usage,
                                    base_prompt_tok, total_branch_tok, rname);
        };

        if (cands.empty()) {
            if (caps[0].had_error || caps[0].truncated_inside_think() || caps[0].final_answer().empty()) {
                if (client_wants_stream) {
                    const std::string hdr =
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                        "Cache-Control: no-cache\r\nConnection: close\r\n\r\n"
                        "data: {\"error\":{\"message\":\"all TTC branches failed or truncated\",\"type\":\"upstream_error\"}}\n\n"
                        "data: [DONE]\n\n";
                    (void)send_str(client_fd, hdr, &stopping);
                } else {
                    send_http_json(client_fd, 502, "Bad Gateway",
                                   "{\"error\":{\"message\":\"all TTC branches failed or truncated\"}}",
                                   rname, &stopping);
                }
                return;
            }
            return_branch(0);
            return;
        }
        if (cands.size() == 1 || ttc.mode != "synthesize") { return_branch(cands[0].idx); return; }

        bool unanimous = true;
        for (size_t i = 1; i < cands.size(); ++i) {
            const bool eq = (!cands[0].canon.empty() && cands[i].canon == cands[0].canon) ||
                            (cands[i].ans == cands[0].ans);
            if (!eq) { unanimous = false; break; }
        }
        if (unanimous) {
            size_t best_ci = 0;
            for (size_t i = 1; i < cands.size(); ++i) {
                if (cands[i].tok > 0 && cands[i].tok < cands[best_ci].tok) best_ci = i;
            }
            return_branch(cands[best_ci].idx);
            return;
        }

        std::string consensus_note;
        if (ttc.canonical_fast_exit && cands.size() >= 3) {
            double total_w = 0.0;
            for (const auto& c : cands) total_w += (ttc.deepconf_rank && c.deepconf > 0.0) ? c.deepconf : 1.0;
            for (size_t i = 0; i < cands.size(); ++i) {
                if (cands[i].canon.empty()) continue;
                std::vector<size_t> agree_ids;
                std::vector<size_t> diff_ids;
                double agree_w = 0.0;
                size_t best_agree_ci = i;
                for (size_t j = 0; j < cands.size(); ++j) {
                    const double wj = (ttc.deepconf_rank && cands[j].deepconf > 0.0) ? cands[j].deepconf : 1.0;
                    if (cands[j].canon == cands[i].canon) {
                        agree_ids.push_back(j + 1);
                        agree_w += wj;
                        if (cands[j].deepconf > cands[best_agree_ci].deepconf) best_agree_ci = j;
                    } else {
                        diff_ids.push_back(j + 1);
                    }
                }
                if (agree_ids.size() >= 2 && agree_w * 2.0 > total_w) {
                    if (ttc.deepconf_majority_exit && cands[i].canon.rfind("PY:", 0) != 0) {
                        return_branch(cands[best_agree_ci].idx);
                        return;
                    }
                    consensus_note = "\n\n### Independent Majority Consensus Signal\nCandidates ";
                    for (size_t k = 0; k < agree_ids.size(); ++k) {
                        if (k > 0) consensus_note += (k + 1 == agree_ids.size()) ? " and " : ", ";
                        consensus_note += std::to_string(agree_ids[k]);
                    }
                    consensus_note += " independently converged on the SAME canonical answer";
                    if (cands[i].canon.size() <= 48 && cands[i].canon.rfind("PY:", 0) != 0) {
                        consensus_note += " (" + cands[i].canon + ")";
                    }
                    consensus_note += ", whereas Candidate ";
                    for (size_t k = 0; k < diff_ids.size(); ++k) {
                        if (k > 0) consensus_note += ", ";
                        consensus_note += std::to_string(diff_ids[k]);
                    }
                    consensus_note += " differed. Strongly favor the majority consensus UNLESS you prove a concrete, "
                                      "specific mathematical error, bug, or counterexample in the majority derivation.";
                    break;
                }
            }
        }

        /* 6. 4th-Stream Focused Differential Judge (with TP-safe kernel-level JudgePinTicket). */
        std::string synth_user;
        synth_user.reserve(orig_prompt.size() + 8192);
        if (ttc.differential_synthesis) {
            if (rname == "python_backend") {
                synth_user += "You are an expert competitive-programming judge evaluating ";
                synth_user += std::to_string(cands.size());
                synth_user += " independent candidate solutions (ordered by internal reasoning confidence, Candidate 1 highest).\n"
                              "IMPORTANT: Do NOT re-solve from scratch or hand-trace long loops — keep your <think> "
                              "analysis concise (under ~2,500 words) so you reach a clear verdict before answering:\n"
                              "1. Diff the candidates directly: pinpoint where their core algorithms, asymptotic time/space "
                              "complexity, or boundary checks (N=0/1, off-by-one, modulo/overflow, tie-breaking) agree or differ.\n"
                              "2. Check whether Candidate 1 has any concrete counterexample, TLE, or runtime bug exposed by another candidate.\n"
                              "3. Select the single strongest verified candidate INTACT (do NOT rewrite working code from scratch; "
                              "only apply a surgical fix if every candidate has a specific proven bug) and output ONLY the final "
                              "solution to the original problem (never mention the candidates or judging process).\n\n"
                              "### Original Problem\n";
            } else {
                synth_user += "You are an expert STEM verifier evaluating ";
                synth_user += std::to_string(cands.size());
                synth_user += " independent candidate solutions (ordered by internal reasoning confidence, Candidate 1 highest).\n"
                              "Keep your <think> verification concise and focused ONLY on the exact step where the candidates diverge:\n"
                              "1. Pinpoint the precise algebraic, logical, or physical assumption causing the disagreement.\n"
                              "2. Test that diverging step on a limiting case, symmetry/dimensional check, or small example.\n"
                              "3. Output ONLY the single verified final answer in the exact requested format "
                              "(never mention the candidates or judging process).\n\n"
                              "### Original Problem\n";
            }
        } else if (ttc.edge_case_synthesis) {
            if (rname == "python_backend") {
                synth_user += "You are given a coding problem and ";
                synth_user += std::to_string(cands.size());
                synth_user += " independent candidate solutions.\n"
                              "1. Construct 3 adversarial test cases: (a) minimal/degenerate boundary, "
                              "(b) max-constraint complexity/TLE stress case, and (c) off-by-one/tie-breaking case.\n"
                              "2. Trace each candidate against those test cases and verify its asymptotic time and space complexity.\n"
                              "3. Eliminate any buggy or suboptimal candidates and output ONLY the single best, "
                              "verified final solution to the original problem (do not mention the candidates or the comparison process).\n\n"
                              "### Original Problem\n";
            } else {
                synth_user += "You are given a problem and ";
                synth_user += std::to_string(cands.size());
                synth_user += " independent candidate solutions.\n"
                              "1. Check agreement across the candidates.\n"
                              "2. Rigorously verify every algebraic, logical, and edge-case step to catch errors or counterexamples.\n"
                              "3. Resolve any disagreements and output ONLY the single best, verified final answer "
                              "in the exact requested format (do not mention the candidates or the comparison process).\n\n"
                              "### Original Problem\n";
            }
        } else {
            synth_user += "You are given a problem and ";
            synth_user += std::to_string(cands.size());
            synth_user += " independent candidate solutions.\n"
                          "Compare their logic, edge cases, algorithmic complexity, and correctness carefully.\n"
                          "Output ONLY the single best, verified final answer to the original problem "
                          "(do not mention the candidates or the comparison process).\n\n"
                          "### Original Problem\n";
        }
        synth_user += orig_prompt;
        if (!consensus_note.empty()) synth_user += consensus_note;

        for (size_t i = 0; i < cands.size(); ++i) {
            synth_user += "\n\n### Candidate ";
            synth_user += std::to_string(i + 1);
            if (ttc.deepconf_rank && cands[i].deepconf > 0.0) {
                char cbuf[96];
                std::snprintf(cbuf, sizeof(cbuf),
                              " (Internal Confidence Stability Rank #%zu, DeepConf=%.2f)",
                              i + 1, cands[i].deepconf);
                synth_user += cbuf;
            }
            synth_user += "\n";
            if (!cands[i].think_tail.empty()) {
                synth_user += "[Key Reasoning & Verification Summary]\n";
                synth_user += cands[i].think_tail;
                synth_user += "\n\n[Proposed Answer / Code]\n";
            }
            static constexpr size_t kMaxCandChars = 16384;
            synth_user += utf8_safe_head(cands[i].ans, kMaxCandChars);
        }

        const float stemp = ttc.synth_temperature;
        const int64_t synth_max_tok =
            (req_max_tok > 0) ? std::min<int64_t>((int64_t)ttc.max_synthesis_tokens, req_max_tok)
                              : (int64_t)ttc.max_synthesis_tokens;

        JsonVal judge_j = JsonVal::make_obj();
        if (const JsonVal* mv = orig_j.get("model"); mv && mv->type == JsonVal::Str)
            judge_j.set("model", *mv);
        else if (!caps[0].model.empty())
            judge_j.set("model", JsonVal::make_str(caps[0].model));
        judge_j.set("stream", JsonVal::make_bool(true));
        {
            JsonVal so = JsonVal::make_obj();
            so.set("include_usage", JsonVal::make_bool(true));
            judge_j.set("stream_options", std::move(so));
        }
        const double clean_stemp = std::round((double)stemp * 1e6) / 1e6;
        judge_j.set("temperature", JsonVal::make_float(clean_stemp));
        judge_j.set("top_p", JsonVal::make_float(stemp > 0.0f ? req_top_p : 1.0));
        judge_j.set("top_k", JsonVal::make_int(stemp > 0.0f ? req_top_k : 1));
        if (stemp > 0.0f) {
            judge_j.set("seed", JsonVal::make_int(
                static_cast<int64_t>(static_cast<uint64_t>(req_seed) + 997ULL)));
        }
        judge_j.set("max_tokens", JsonVal::make_int(synth_max_tok));
        if (const JsonVal* cv = orig_j.get("control_vector")) judge_j.set("control_vector", *cv);
        if (const JsonVal* re = orig_j.get("reasoning_effort")) judge_j.set("reasoning_effort", *re);
        {
            JsonVal um = JsonVal::make_obj();
            um.set("role", JsonVal::make_str("user"));
            um.set("content", JsonVal::make_str(synth_user));
            JsonVal ma = JsonVal::make_arr();
            ma.arr.push_back(std::move(um));
            judge_j.set("messages", std::move(ma));
        }

        BackendHttpStream jstream(-1, &stopping, upstream_timeout_ms());
        StreamCapture jcap;
        {
            std::lock_guard<std::mutex> hlk(prefill_handshake_mu);
            JudgePinDisarmGuard judge_pin_guard;
            if (cfg.in_process_telemetry && ttc.pin_parent_route && latched_route >= 0) {
                const bool skip_ans = (rname == "python_backend" || rname == "math_formal");
                judge_pin_guard.reset(telemetry_arm_judge_pin(latched_route, skip_ans));
                st_judge_pins_armed.fetch_add(1, std::memory_order_relaxed);
            }
            std::string jerr;
            const int bfd = connect_tcp(cfg.backend_host, cfg.backend_port, &jerr,
                                        cfg.upstream_timeout_sec > 0 ? cfg.upstream_timeout_sec : 60);
            if (bfd < 0) {
                jcap.had_error = true;
            } else {
                jstream = BackendHttpStream(bfd, &stopping, upstream_timeout_ms());
                const std::string wire = build_backend_http_post(
                    req.target, backend_host_hdr(), req.headers, dump_json(judge_j));
                if (!send_str(jstream.sock.fd, wire, &stopping) || !jstream.read_response_headers() ||
                    jstream.status_code != 200) {
                    jcap.had_error = true;
                } else {
                    while (!jcap.saw_done && !jstream.body_eof && jcap.n_tokens < 1) {
                        std::string ev;
                        bool eof = false;
                        if (!jstream.next_sse_data(&ev, &eof)) {
                            jcap.had_error = true;
                            break;
                        }
                        if (eof) break;
                        jcap.ingest_event(ev, false);
                        if (jcap.had_error) break;
                    }
                }
            }
        }
        while (!jcap.saw_done && !jstream.body_eof && !jcap.had_error) {
            std::string ev;
            bool eof = false;
            if (!jstream.next_sse_data(&ev, &eof)) {
                jcap.had_error = true;
                break;
            }
            if (eof) break;
            jcap.ingest_event(ev, false);
        }
        if (!jcap.saw_done && !jcap.saw_finish_reason) {
            jcap.had_error = true;
        }

        const int64_t total_comp_tok = total_branch_tok + jcap.produced_tokens();
        const int64_t total_prompt   = base_prompt_tok + jcap.prompt_tokens;
        if (jcap.had_error || jcap.truncated_inside_think() || jcap.final_answer().empty()) {
            /* Judge truncated or failed: safely fall back to highest-confidence candidate (#0). */
            return_branch(cands[0].idx);
            return;
        }

        st_ttc_synthesized.fetch_add(1, std::memory_order_relaxed);
        deliver_captured_stream(client_fd, nullptr, jcap, client_wants_stream,
                                /*strip_logprobs=*/true, client_include_usage,
                                total_prompt, total_comp_tok, rname);
    }
};

/* ================================================================ 7. TtcGateway Public API */

TtcGateway::TtcGateway() : impl_(std::make_unique<Impl>()) {}

TtcGateway::~TtcGateway() { stop(); }

bool TtcGateway::start(const TtcGatewayConfig& cfg, const BundlePolicy& policy, std::string* err) {
    stop();
    if (cfg.listen_port < 0 || cfg.listen_port > 65535) {
        if (err) *err = "invalid listen_port";
        return false;
    }
    if (cfg.backend_port <= 0 || cfg.backend_port > 65535) {
        if (err) *err = "invalid backend_port";
        return false;
    }

    struct addrinfo hints{};
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags    = AI_PASSIVE;
    const std::string port_s = std::to_string(cfg.listen_port);
    const char* host_c = cfg.listen_host.empty() ? "127.0.0.1" : cfg.listen_host.c_str();
    struct addrinfo* res = nullptr;
    if (::getaddrinfo(host_c, port_s.c_str(), &hints, &res) != 0 || !res) {
        if (err) *err = "getaddrinfo failed for listen_host=" + cfg.listen_host;
        return false;
    }

    int lfd = -1;
    for (struct addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
        lfd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (lfd < 0) continue;
        int one = 1;
        (void)::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (::bind(lfd, ai->ai_addr, ai->ai_addrlen) == 0 && ::listen(lfd, 128) == 0) {
            break;
        }
        ::close(lfd);
        lfd = -1;
    }
    ::freeaddrinfo(res);
    if (lfd < 0) {
        if (err) *err = "bind/listen failed on " + cfg.listen_host + ":" + port_s;
        return false;
    }

    int bound_p = cfg.listen_port;
    struct sockaddr_storage sin{};
    socklen_t slen = sizeof(sin);
    if (::getsockname(lfd, reinterpret_cast<struct sockaddr*>(&sin), &slen) == 0) {
        if (sin.ss_family == AF_INET) {
            bound_p = (int)ntohs(reinterpret_cast<struct sockaddr_in*>(&sin)->sin_port);
        } else if (sin.ss_family == AF_INET6) {
            bound_p = (int)ntohs(reinterpret_cast<struct sockaddr_in6*>(&sin)->sin6_port);
        }
    }

    impl_->cfg         = cfg;
    impl_->policy      = policy;
    impl_->listen_fd.store(lfd, std::memory_order_release);
    impl_->actual_port = bound_p;
    impl_->stopping.store(false, std::memory_order_release);
    impl_->is_running.store(true, std::memory_order_release);
    impl_->accept_thread = std::thread([this]() { impl_->accept_loop(); });
    return true;
}

void TtcGateway::stop() {
    if (!impl_) return;
    impl_->stopping.store(true, std::memory_order_release);
    const int lfd = impl_->listen_fd.load(std::memory_order_acquire);
    if (lfd >= 0) {
        (void)::shutdown(lfd, SHUT_RDWR);
    }
    if (impl_->accept_thread.joinable()) {
        impl_->accept_thread.join();
    }
    const int close_fd = impl_->listen_fd.exchange(-1, std::memory_order_acq_rel);
    if (close_fd >= 0) {
        ::close(close_fd);
    }
    std::vector<std::thread> to_join;
    {
        std::lock_guard<std::mutex> lk(impl_->workers_mu);
        for (auto& kv : impl_->workers) {
            if (kv.second.joinable()) to_join.push_back(std::move(kv.second));
        }
        impl_->workers.clear();
        for (auto& th : impl_->finished_workers) {
            if (th.joinable()) to_join.push_back(std::move(th));
        }
        impl_->finished_workers.clear();
    }
    for (auto& th : to_join) {
        if (th.joinable()) th.join();
    }
    impl_->actual_port = 0;
    impl_->is_running.store(false, std::memory_order_release);
}

bool TtcGateway::running() const {
    return impl_ && impl_->is_running.load(std::memory_order_acquire);
}

int TtcGateway::bound_port() const {
    return impl_ ? impl_->actual_port : 0;
}

TtcGatewayStats TtcGateway::stats() const {
    TtcGatewayStats s{};
    if (!impl_) return s;
    s.requests_total          = impl_->st_requests_total.load(std::memory_order_relaxed);
    s.passthrough_total       = impl_->st_passthrough_total.load(std::memory_order_relaxed);
    s.ttc_probed              = impl_->st_ttc_probed.load(std::memory_order_relaxed);
    s.ttc_fast_exit_light     = impl_->st_ttc_fast_exit_light.load(std::memory_order_relaxed);
    s.ttc_fast_exit_late_fork = impl_->st_ttc_fast_exit_late_fork.load(std::memory_order_relaxed);
    s.ttc_fast_exit_consensus = impl_->st_ttc_fast_exit_consensus.load(std::memory_order_relaxed);
    s.ttc_synthesized         = impl_->st_ttc_synthesized.load(std::memory_order_relaxed);
    s.judge_pins_armed        = impl_->st_judge_pins_armed.load(std::memory_order_relaxed);
    return s;
}

}  /* namespace ocast */
